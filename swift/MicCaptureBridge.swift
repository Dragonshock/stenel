import AppKit
import AudioToolbox
import AVFoundation
import CoreAudio
import Darwin
import Dispatch
import Foundation
import Synchronization

// MARK: - Hard Real-Time Constants & Lock-Free Primitives (macOS 14.2+)

/// Fixed per-stream scratch capacity (frames) preallocated off the real-time thread.
private let kMeetingRTScratchFrameCapacity: Int = 8192

/// Near-end RMS noise floor threshold (-55 dBFS -> mean-square 3.162e-6) used by
/// the 3-condition Process Tap TCC silent-zero detector.
private let kNearNoiseFloorMeanSq: Float = 3.1622777e-6

/// Per-channel mean-square below which a capture channel counts as silent (~-90 dBFS).
/// Averaging a dead channel into a live one costs a free -6 dB (stereo) / -12 dB (4 ch) of SNR.
private let kSilentChannelMeanSq: Float = 1e-9

/// Inter-channel correlation below which in-phase downmixing would comb-filter the talker
/// (off-axis / anti-phase capsule pair): keep only the louder channel instead of summing.
private let kAntiPhaseRhoThreshold: Float = -0.5

/// Upper bound of channels tracked by the zero-allocation `UInt64` active-channel bitmask.
private let kMaxTrackedChannels: Int = 64

/// Maximum accepted skew between `inInputTime.mHostTime` and `inNow.mHostTime` (±500 ms).
/// Clockless/idle tap aggregates (Clock Domain 0) returning 0, frozen, or wildly offset
/// timestamps fall back cleanly to `inNow.mHostTime` / `AudioGetCurrentHostTime()`.
private let kMeetingMaxTimestampSkewNs: UInt64 = 500_000_000

/// Built-in 3.5 mm wired headphone output data-source FourCC (`'hdpn'`).
private let kDataSourceHeadphonesFourCC: UInt32 = 0x6864_706E

/// Minimum output scalar volume considered acoustically audible through speakers.
private let kMinAudibleOutputVolume: Float32 = 0.005

/// Zero-ARC, lock-free atomic UInt64 storage compatible with macOS 14.2+.
private struct MicRTAtomicUInt64 {
    let rawPtr: UnsafeMutableRawPointer
    let useSwiftAtomic: Bool

    static func allocate(initial: UInt64 = 0) -> MicRTAtomicUInt64 {
        if #available(macOS 15.0, *) {
            let ptr = UnsafeMutablePointer<Atomic<UInt64>>.allocate(capacity: 1)
            ptr.initialize(to: Atomic<UInt64>(initial))
            return MicRTAtomicUInt64(rawPtr: UnsafeMutableRawPointer(ptr), useSwiftAtomic: true)
        } else {
            let ptr = UnsafeMutablePointer<UInt64>.allocate(capacity: 1)
            ptr.initialize(to: initial)
            return MicRTAtomicUInt64(rawPtr: UnsafeMutableRawPointer(ptr), useSwiftAtomic: false)
        }
    }

    func deallocate() {
        if #available(macOS 15.0, *), useSwiftAtomic {
            let ptr = rawPtr.assumingMemoryBound(to: Atomic<UInt64>.self)
            ptr.deinitialize(count: 1)
            ptr.deallocate()
        } else {
            let ptr = rawPtr.assumingMemoryBound(to: UInt64.self)
            ptr.deinitialize(count: 1)
            ptr.deallocate()
        }
    }

    @inline(__always)
    nonisolated func load() -> UInt64 {
        if #available(macOS 15.0, *), useSwiftAtomic {
            return rawPtr.assumingMemoryBound(to: Atomic<UInt64>.self).pointee.load(ordering: .relaxed)
        }
        return rawPtr.assumingMemoryBound(to: UInt64.self).pointee
    }

    @inline(__always)
    nonisolated func store(_ value: UInt64) {
        if #available(macOS 15.0, *), useSwiftAtomic {
            rawPtr.assumingMemoryBound(to: Atomic<UInt64>.self).pointee.store(value, ordering: .relaxed)
        } else {
            rawPtr.assumingMemoryBound(to: UInt64.self).pointee = value
        }
    }

    @inline(__always)
    nonisolated func wrappingAdd(_ delta: UInt64) {
        if #available(macOS 15.0, *), useSwiftAtomic {
            rawPtr.assumingMemoryBound(to: Atomic<UInt64>.self).pointee.wrappingAdd(delta, ordering: .relaxed)
        } else {
            let ptr = rawPtr.assumingMemoryBound(to: UInt64.self)
            ptr.pointee &+= delta
        }
    }
}

/// Zero-ARC, lock-free atomic Bool storage compatible with macOS 14.2+.
private struct MicRTAtomicBool {
    let rawPtr: UnsafeMutableRawPointer
    let useSwiftAtomic: Bool

    static func allocate(initial: Bool = false) -> MicRTAtomicBool {
        if #available(macOS 15.0, *) {
            let ptr = UnsafeMutablePointer<Atomic<Bool>>.allocate(capacity: 1)
            ptr.initialize(to: Atomic<Bool>(initial))
            return MicRTAtomicBool(rawPtr: UnsafeMutableRawPointer(ptr), useSwiftAtomic: true)
        } else {
            let ptr = UnsafeMutablePointer<UInt8>.allocate(capacity: 1)
            ptr.initialize(to: initial ? 1 : 0)
            return MicRTAtomicBool(rawPtr: UnsafeMutableRawPointer(ptr), useSwiftAtomic: false)
        }
    }

    func deallocate() {
        if #available(macOS 15.0, *), useSwiftAtomic {
            let ptr = rawPtr.assumingMemoryBound(to: Atomic<Bool>.self)
            ptr.deinitialize(count: 1)
            ptr.deallocate()
        } else {
            let ptr = rawPtr.assumingMemoryBound(to: UInt8.self)
            ptr.deinitialize(count: 1)
            ptr.deallocate()
        }
    }

    @inline(__always)
    nonisolated func load() -> Bool {
        if #available(macOS 15.0, *), useSwiftAtomic {
            return rawPtr.assumingMemoryBound(to: Atomic<Bool>.self).pointee.load(ordering: .relaxed)
        }
        return rawPtr.assumingMemoryBound(to: UInt8.self).pointee != 0
    }

    @inline(__always)
    nonisolated func store(_ value: Bool) {
        if #available(macOS 15.0, *), useSwiftAtomic {
            rawPtr.assumingMemoryBound(to: Atomic<Bool>.self).pointee.store(value, ordering: .relaxed)
        } else {
            rawPtr.assumingMemoryBound(to: UInt8.self).pointee = value ? 1 : 0
        }
    }
}

/// Trivial value-type PCM encoding classification computed once off the RT thread.
private enum MicSampleEncoding: UInt8 {
    case float32LE = 0
    case float32BE = 1
    case float64LE = 2
    case float64BE = 3
    case int16LE = 4
    case int16BE = 5
    case int24PackedLE = 6
    case int24PackedBE = 7
    case int24In32HighLE = 8
    case int24In32HighBE = 9
    case int24In32LowLE = 10
    case int24In32LowBE = 11
    case int32LE = 12
    case int32BE = 13

    static func classify(_ asbd: AudioStreamBasicDescription)
        -> (encoding: MicSampleEncoding, bytesPerSample: Int, isNonInterleaved: Bool, channels: Int)?
    {
        guard asbd.mFormatID == kAudioFormatLinearPCM else { return nil }
        let channels = Int(asbd.mChannelsPerFrame)
        guard channels >= 1 else { return nil }

        let flags = asbd.mFormatFlags
        let isFloat = (flags & kAudioFormatFlagIsFloat) != 0
        let isSignedInt = (flags & kAudioFormatFlagIsSignedInteger) != 0
        let isBigEndian = (flags & kAudioFormatFlagIsBigEndian) != 0
        let isAlignedHigh = (flags & kAudioFormatFlagIsAlignedHigh) != 0
        let isNonInterleaved = (flags & kAudioFormatFlagIsNonInterleaved) != 0
        let bits = Int(asbd.mBitsPerChannel)

        let bytesPerSample: Int
        if asbd.mBytesPerFrame > 0 {
            bytesPerSample = isNonInterleaved
                ? Int(asbd.mBytesPerFrame)
                : max(1, Int(asbd.mBytesPerFrame) / channels)
        } else {
            bytesPerSample = max(1, (bits + 7) / 8)
        }

        if isFloat {
            if bits == 32 && bytesPerSample == 4 {
                return (isBigEndian ? .float32BE : .float32LE, 4, isNonInterleaved, channels)
            }
            if bits == 64 && bytesPerSample == 8 {
                return (isBigEndian ? .float64BE : .float64LE, 8, isNonInterleaved, channels)
            }
            return nil
        }

        if isSignedInt {
            switch (bits, bytesPerSample) {
            case (16, 2):
                return (isBigEndian ? .int16BE : .int16LE, 2, isNonInterleaved, channels)
            case (24, 3):
                return (isBigEndian ? .int24PackedBE : .int24PackedLE, 3, isNonInterleaved, channels)
            case (24, 4):
                if isAlignedHigh {
                    return (isBigEndian ? .int24In32HighBE : .int24In32HighLE, 4, isNonInterleaved, channels)
                } else {
                    return (isBigEndian ? .int24In32LowBE : .int24In32LowLE, 4, isNonInterleaved, channels)
                }
            case (32, 4):
                return (isBigEndian ? .int32BE : .int32LE, 4, isNonInterleaved, channels)
            default:
                return nil
            }
        }

        return nil
    }
}

/// Lock-free atomic telemetry & gating flags shared between RT IOProcs and `controlQueue`.
/// Allocated once for the lifetime of `MicCaptureBridge`.
private struct CaptureRTStats {
    let farCallbackCount: MicRTAtomicUInt64
    let farNonZeroBlocks: MicRTAtomicUInt64
    let nearLastAboveFloorNs: MicRTAtomicUInt64
    /// True only when the default physical output is an unmuted, non-zero-volume physical
    /// speaker (not muted, not volume 0, not headphones/headset/virtual loopback).
    /// Read lock-freely by `farProcessTapIOProc` to gate silent/headphone reference to zero.
    let farAcousticOutputAudible: MicRTAtomicBool

    static func allocate() -> UnsafeMutablePointer<CaptureRTStats> {
        let ptr = UnsafeMutablePointer<CaptureRTStats>.allocate(capacity: 1)
        ptr.initialize(
            to: CaptureRTStats(
                farCallbackCount: MicRTAtomicUInt64.allocate(initial: 0),
                farNonZeroBlocks: MicRTAtomicUInt64.allocate(initial: 0),
                nearLastAboveFloorNs: MicRTAtomicUInt64.allocate(initial: 0),
                farAcousticOutputAudible: MicRTAtomicBool.allocate(initial: false)
            )
        )
        return ptr
    }

    static func deallocate(_ ptr: UnsafeMutablePointer<CaptureRTStats>) {
        ptr.pointee.farCallbackCount.deallocate()
        ptr.pointee.farNonZeroBlocks.deallocate()
        ptr.pointee.nearLastAboveFloorNs.deallocate()
        ptr.pointee.farAcousticOutputAudible.deallocate()
        ptr.deinitialize(count: 1)
        ptr.deallocate()
    }

    nonisolated func reset() {
        farCallbackCount.store(0)
        farNonZeroBlocks.store(0)
        nearLastAboveFloorNs.store(0)
    }
}

/// Immutable per-generation C-compatible context for the physical microphone IOProc.
/// Contains only value types and raw pointers: zero ARC, zero locks, zero allocations.
private struct NearIOContext {
    let coreHandle: OpaquePointer
    let stats: UnsafeMutablePointer<CaptureRTStats>
    let monoScratch: UnsafeMutablePointer<Float>
    let scratchCapacity: Int
    let buffersByteOffset: Int
    let sampleRate: UInt32
    let generation: UInt32
    let encoding: MicSampleEncoding
    let bytesPerSample: Int
}

/// Immutable per-generation C-compatible context for the Process Tap aggregate IOProc.
/// Contains only value types and raw pointers: zero ARC, zero locks, zero allocations.
private struct FarIOContext {
    let coreHandle: OpaquePointer
    let stats: UnsafeMutablePointer<CaptureRTStats>
    let leftScratch: UnsafeMutablePointer<Float>
    let rightScratch: UnsafeMutablePointer<Float>
    /// Pre-zeroed immutable scratch buffer used when acoustic speaker output is muted/headphones.
    let zeroScratch: UnsafeMutablePointer<Float>
    let scratchCapacity: Int
    let buffersByteOffset: Int
    let sampleRate: UInt32
    let generation: UInt32
    let encoding: MicSampleEncoding
    let bytesPerSample: Int
}

// MARK: - Hard Real-Time Decoding Helpers (Zero Allocation / Zero Lock / Zero ARC)

@inline(__always)
private nonisolated func micClampUnit(_ v: Float) -> Float {
    if v >= -1.0 && v <= 1.0 {
        return v
    } else if v > 1.0 {
        return 1.0
    } else if v < -1.0 {
        return -1.0
    } else {
        return 0.0
    }
}

@inline(__always)
private nonisolated func micDecodeSample(
    _ base: UnsafeRawPointer,
    byteOffset: Int,
    encoding: MicSampleEncoding
) -> Float {
    switch encoding {
    case .float32LE:
        return micClampUnit(base.loadUnaligned(fromByteOffset: byteOffset, as: Float.self))
    case .float32BE:
        let bits = UInt32(bigEndian: base.loadUnaligned(fromByteOffset: byteOffset, as: UInt32.self))
        return micClampUnit(Float(bitPattern: bits))
    case .float64LE:
        return micClampUnit(Float(base.loadUnaligned(fromByteOffset: byteOffset, as: Double.self)))
    case .float64BE:
        let bits = UInt64(bigEndian: base.loadUnaligned(fromByteOffset: byteOffset, as: UInt64.self))
        return micClampUnit(Float(Double(bitPattern: bits)))
    case .int16LE:
        let v = base.loadUnaligned(fromByteOffset: byteOffset, as: Int16.self)
        return Float(v) * (1.0 / 32768.0)
    case .int16BE:
        let v = Int16(bigEndian: base.loadUnaligned(fromByteOffset: byteOffset, as: Int16.self))
        return Float(v) * (1.0 / 32768.0)
    case .int24PackedLE:
        let b0 = UInt32(base.load(fromByteOffset: byteOffset, as: UInt8.self))
        let b1 = UInt32(base.load(fromByteOffset: byteOffset + 1, as: UInt8.self))
        let b2 = UInt32(base.load(fromByteOffset: byteOffset + 2, as: UInt8.self))
        let signed32 = Int32(bitPattern: (b0 << 8) | (b1 << 16) | (b2 << 24))
        return Float(signed32) * (1.0 / 2_147_483_648.0)
    case .int24PackedBE:
        let b0 = UInt32(base.load(fromByteOffset: byteOffset, as: UInt8.self))
        let b1 = UInt32(base.load(fromByteOffset: byteOffset + 1, as: UInt8.self))
        let b2 = UInt32(base.load(fromByteOffset: byteOffset + 2, as: UInt8.self))
        let signed32 = Int32(bitPattern: (b0 << 24) | (b1 << 16) | (b2 << 8))
        return Float(signed32) * (1.0 / 2_147_483_648.0)
    case .int24In32HighLE, .int32LE:
        let v = base.loadUnaligned(fromByteOffset: byteOffset, as: Int32.self)
        return Float(v) * (1.0 / 2_147_483_648.0)
    case .int24In32HighBE, .int32BE:
        let v = Int32(bigEndian: base.loadUnaligned(fromByteOffset: byteOffset, as: Int32.self))
        return Float(v) * (1.0 / 2_147_483_648.0)
    case .int24In32LowLE:
        let v = base.loadUnaligned(fromByteOffset: byteOffset, as: Int32.self)
        return Float(v &<< 8) * (1.0 / 2_147_483_648.0)
    case .int24In32LowBE:
        let v = Int32(bigEndian: base.loadUnaligned(fromByteOffset: byteOffset, as: Int32.self))
        return Float(v &<< 8) * (1.0 / 2_147_483_648.0)
    }
}

/// Sum of squares of one channel inside an interleaved or planar stream (zero allocation).
@inline(__always)
private nonisolated func micChannelSumSq(
    _ src: UnsafeRawPointer,
    firstByteOffset: Int,
    stride: Int,
    frames: Int,
    encoding: MicSampleEncoding
) -> Float {
    var acc: Float = 0.0
    var off = firstByteOffset
    for _ in 0..<frames {
        let s = micDecodeSample(src, byteOffset: off, encoding: encoding)
        acc += s * s
        off += stride
    }
    return acc
}

/// Cross-correlation numerator of two channel streams (zero allocation).
@inline(__always)
private nonisolated func micChannelDot(
    _ srcA: UnsafeRawPointer,
    firstByteOffsetA: Int,
    strideA: Int,
    _ srcB: UnsafeRawPointer,
    firstByteOffsetB: Int,
    strideB: Int,
    frames: Int,
    encoding: MicSampleEncoding
) -> Float {
    var acc: Float = 0.0
    var offA = firstByteOffsetA
    var offB = firstByteOffsetB
    for _ in 0..<frames {
        let a = micDecodeSample(srcA, byteOffset: offA, encoding: encoding)
        let b = micDecodeSample(srcB, byteOffset: offB, encoding: encoding)
        acc += a * b
        offA += strideA
        offB += strideB
    }
    return acc
}

/// Normalized inter-channel correlation with a zero-denominator guard.
@inline(__always)
private nonisolated func micChannelCorrelation(
    _ sumSqA: Float,
    _ sumSqB: Float,
    _ dot: Float
) -> Float {
    let denom = (sumSqA * sumSqB).squareRoot()
    return denom > 1e-12 ? dot / denom : 0.0
}

/// Map a global channel index onto `(buffer, local channel)` inside a multi-buffer ABL.
@inline(__always)
private nonisolated func micLocateChannel(
    _ buffers: UnsafePointer<AudioBuffer>,
    _ bufCount: Int,
    globalIndex: Int
) -> (bufferIndex: Int, localChannel: Int) {
    var remaining = globalIndex
    for b in 0..<bufCount {
        let buf = buffers[b]
        guard buf.mData != nil else { continue }
        let ch = max(1, Int(buf.mNumberChannels))
        if remaining < ch {
            return (b, remaining)
        }
        remaining -= ch
    }
    return (-1, 0)
}

/// Silence-aware downmix of an interleaved multi-channel (`>= 2 ch`) buffer into `scratch`.
///
/// - exactly 2 channels: never average in a silent capsule (that would just lose 6 dB), and fall
///   back to the louder channel when both capsules carry anti-phase content (`rho < -0.5`);
/// - 3..64 channels: average ONLY the channels above `kSilentChannelMeanSq` (64-bit mask), with
///   the same anti-phase guard when exactly two channels are active.
///
/// Returns the sum of squares of the written mono frame. Zero allocation, zero ARC, zero locks.
@inline(__always)
private nonisolated func micDownmixInterleavedChannels(
    _ src: UnsafeRawPointer,
    channels: Int,
    firstFrame: Int,
    frames: Int,
    bytesPerSample: Int,
    encoding: MicSampleEncoding,
    scratch: UnsafeMutablePointer<Float>
) -> Float {
    let frameStride = channels * bytesPerSample
    let base = firstFrame * frameStride
    let invFrames = 1.0 / Float(max(frames, 1))

    if channels == 2 {
        var sum0: Float = 0.0
        var sum1: Float = 0.0
        var dot: Float = 0.0
        var off = base
        for _ in 0..<frames {
            let s0 = micDecodeSample(src, byteOffset: off, encoding: encoding)
            let s1 = micDecodeSample(src, byteOffset: off + bytesPerSample, encoding: encoding)
            sum0 += s0 * s0
            sum1 += s1 * s1
            dot += s0 * s1
            off += frameStride
        }

        let active0 = (sum0 * invFrames) >= kSilentChannelMeanSq
        let active1 = (sum1 * invFrames) >= kSilentChannelMeanSq
        // 0 -> 0.5 * (l + r), 1 -> channel 0 only, 2 -> channel 1 only.
        var mode = 0
        if active0 && !active1 {
            mode = 1
        } else if active1 && !active0 {
            mode = 2
        } else if active0 && active1
            && micChannelCorrelation(sum0, sum1, dot) < kAntiPhaseRhoThreshold
        {
            mode = sum0 >= sum1 ? 1 : 2
        }

        var sumSq: Float = 0.0
        off = base
        for i in 0..<frames {
            let s0 = micDecodeSample(src, byteOffset: off, encoding: encoding)
            let s1 = micDecodeSample(src, byteOffset: off + bytesPerSample, encoding: encoding)
            let s: Float
            if mode == 1 {
                s = s0
            } else if mode == 2 {
                s = s1
            } else {
                s = 0.5 * (s0 + s1)
            }
            scratch[i] = s
            sumSq += s * s
            off += frameStride
        }
        return sumSq
    }

    // 3..64 channels: per-channel energy pass with a zero-allocation active mask.
    var activeMask: UInt64 = 0
    var activeCount = 0
    var lowerActive = 0
    var higherActive = 0
    var lowerSumSq: Float = 0.0
    var higherSumSq: Float = 0.0
    let tracked = min(channels, kMaxTrackedChannels)
    for c in 0..<tracked {
        let sumSqC = micChannelSumSq(
            src,
            firstByteOffset: base + c * bytesPerSample,
            stride: frameStride,
            frames: frames,
            encoding: encoding
        )
        if (sumSqC * invFrames) >= kSilentChannelMeanSq {
            activeMask |= (UInt64(1) << UInt64(c))
            activeCount += 1
            if activeCount == 1 {
                lowerActive = c
                lowerSumSq = sumSqC
            } else if activeCount == 2 {
                higherActive = c
                higherSumSq = sumSqC
            }
        }
    }

    // Exactly two live capsules: anti-phase material must not be summed (comb filtering).
    var singleChannel = -1
    if activeCount == 2 {
        let dot = micChannelDot(
            src,
            firstByteOffsetA: base + lowerActive * bytesPerSample,
            strideA: frameStride,
            src,
            firstByteOffsetB: base + higherActive * bytesPerSample,
            strideB: frameStride,
            frames: frames,
            encoding: encoding
        )
        if micChannelCorrelation(lowerSumSq, higherSumSq, dot) < kAntiPhaseRhoThreshold {
            singleChannel = lowerSumSq >= higherSumSq ? lowerActive : higherActive
        }
    }

    let averageActive = activeCount > 0 && singleChannel < 0
    let invActive = activeCount > 0 ? 1.0 / Float(activeCount) : 0.0
    let invAll = 1.0 / Float(max(tracked, 1))
    var sumSq: Float = 0.0
    var rowByte = base
    for i in 0..<frames {
        let s: Float
        if singleChannel >= 0 {
            s = micDecodeSample(
                src,
                byteOffset: rowByte + singleChannel * bytesPerSample,
                encoding: encoding
            )
        } else {
            var acc: Float = 0.0
            var off = rowByte
            for c in 0..<tracked {
                if !averageActive || (activeMask & (UInt64(1) << UInt64(c))) != 0 {
                    acc += micDecodeSample(src, byteOffset: off, encoding: encoding)
                }
                off += bytesPerSample
            }
            s = acc * (averageActive ? invActive : invAll)
        }
        scratch[i] = s
        sumSq += s * s
        rowByte += frameStride
    }
    return sumSq
}

/// Silence-aware downmix of a multi-buffer (planar or multi-stream) ABL into `scratch`.
///
/// Channels are indexed globally across buffers (buffers without `mData` are ignored, exactly like
/// the frame-availability pass above). Only channels above `kSilentChannelMeanSq` are averaged, and
/// an anti-phase pair (`rho < -0.5`) collapses to its louder channel.
///
/// Returns the sum of squares of the written mono frame. Zero allocation, zero ARC, zero locks.
@inline(__always)
private nonisolated func micDownmixMultiBufferChannels(
    _ buffers: UnsafePointer<AudioBuffer>,
    _ bufCount: Int,
    firstFrame: Int,
    frames: Int,
    bytesPerSample: Int,
    encoding: MicSampleEncoding,
    scratch: UnsafeMutablePointer<Float>
) -> Float {
    let invFrames = 1.0 / Float(max(frames, 1))

    // Pass 1: per-global-channel energy with a zero-allocation active mask.
    var activeMask: UInt64 = 0
    var activeCount = 0
    var lowerActive = 0
    var higherActive = 0
    var lowerSumSq: Float = 0.0
    var higherSumSq: Float = 0.0
    var totalChannels = 0
    for b in 0..<bufCount {
        let buf = buffers[b]
        guard let rawBase = buf.mData else { continue }
        let src = UnsafeRawPointer(rawBase)
        let ch = max(1, Int(buf.mNumberChannels))
        let frameStride = ch * bytesPerSample
        let base = firstFrame * frameStride
        for c in 0..<ch {
            let globalIndex = totalChannels + c
            if globalIndex >= kMaxTrackedChannels {
                continue
            }
            let sumSqC = micChannelSumSq(
                src,
                firstByteOffset: base + c * bytesPerSample,
                stride: frameStride,
                frames: frames,
                encoding: encoding
            )
            if (sumSqC * invFrames) >= kSilentChannelMeanSq {
                activeMask |= (UInt64(1) << UInt64(globalIndex))
                activeCount += 1
                if activeCount == 1 {
                    lowerActive = globalIndex
                    lowerSumSq = sumSqC
                } else if activeCount == 2 {
                    higherActive = globalIndex
                    higherSumSq = sumSqC
                }
            }
        }
        totalChannels += ch
    }

    // Exactly two live capsules: anti-phase material must not be summed (comb filtering).
    var singleChannel = -1
    if activeCount == 2 {
        let locA = micLocateChannel(buffers, bufCount, globalIndex: lowerActive)
        let locB = micLocateChannel(buffers, bufCount, globalIndex: higherActive)
        if locA.bufferIndex >= 0 && locB.bufferIndex >= 0,
            let rawA = buffers[locA.bufferIndex].mData,
            let rawB = buffers[locB.bufferIndex].mData
        {
            let strideA = max(1, Int(buffers[locA.bufferIndex].mNumberChannels)) * bytesPerSample
            let strideB = max(1, Int(buffers[locB.bufferIndex].mNumberChannels)) * bytesPerSample
            let dot = micChannelDot(
                UnsafeRawPointer(rawA),
                firstByteOffsetA: firstFrame * strideA + locA.localChannel * bytesPerSample,
                strideA: strideA,
                UnsafeRawPointer(rawB),
                firstByteOffsetB: firstFrame * strideB + locB.localChannel * bytesPerSample,
                strideB: strideB,
                frames: frames,
                encoding: encoding
            )
            if micChannelCorrelation(lowerSumSq, higherSumSq, dot) < kAntiPhaseRhoThreshold {
                singleChannel = lowerSumSq >= higherSumSq ? lowerActive : higherActive
            }
        }
    }

    // Fast exit: a single surviving capsule is copied straight through (no averaging, no loss).
    if singleChannel >= 0 {
        let loc = micLocateChannel(buffers, bufCount, globalIndex: singleChannel)
        if loc.bufferIndex >= 0, let raw = buffers[loc.bufferIndex].mData {
            let src = UnsafeRawPointer(raw)
            let stride = max(1, Int(buffers[loc.bufferIndex].mNumberChannels)) * bytesPerSample
            var off = firstFrame * stride + loc.localChannel * bytesPerSample
            var sumSq: Float = 0.0
            for i in 0..<frames {
                let s = micDecodeSample(src, byteOffset: off, encoding: encoding)
                scratch[i] = s
                sumSq += s * s
                off += stride
            }
            return sumSq
        }
    }

    // Pass 2: average ONLY the active channels (or every channel when none is above the floor).
    let averageActive = activeCount > 0
    let invActive = activeCount > 0 ? 1.0 / Float(activeCount) : 0.0
    let invAll = 1.0 / Float(max(totalChannels, 1))
    var sumSq: Float = 0.0
    for i in 0..<frames {
        var acc: Float = 0.0
        var globalIndex = 0
        for b in 0..<bufCount {
            let buf = buffers[b]
            guard let rawBase = buf.mData else { continue }
            let src = UnsafeRawPointer(rawBase)
            let ch = max(1, Int(buf.mNumberChannels))
            let frameStride = ch * bytesPerSample
            var off = (firstFrame + i) * frameStride
            for _ in 0..<ch {
                let include: Bool
                if !averageActive {
                    include = true
                } else if globalIndex < kMaxTrackedChannels {
                    include = (activeMask & (UInt64(1) << UInt64(globalIndex))) != 0
                } else {
                    include = false
                }
                if include {
                    acc += micDecodeSample(src, byteOffset: off, encoding: encoding)
                }
                off += bytesPerSample
                globalIndex += 1
            }
        }
        let s = acc * (averageActive ? invActive : invAll)
        scratch[i] = s
        sumSq += s * s
    }
    return sumSq
}

@inline(__always)
private nonisolated func micExtractTimestamp(
    inputTime: UnsafePointer<AudioTimeStamp>,
    nowTime: UnsafePointer<AudioTimeStamp>
) -> (hostTimeNs: UInt64, sampleTime: Double) {
    let nowTicks: UInt64
    if nowTime.pointee.mFlags.contains(.hostTimeValid) && nowTime.pointee.mHostTime > 0 {
        nowTicks = nowTime.pointee.mHostTime
    } else {
        nowTicks = AudioGetCurrentHostTime()
    }
    let nowHostNs = AudioConvertHostTimeToNanos(nowTicks)

    // Bug #2: Validate `inInputTime.mHostTime > 0` AND within ±500 ms of `inNow.mHostTime`;
    // idle clockless tap aggregates (Clock Domain 0) returning 0, frozen, or wildly skewed
    // timestamps fall back cleanly to `nowHostNs` with zero allocations.
    let inFlags = inputTime.pointee.mFlags
    let hostTimeNs: UInt64
    if inFlags.contains(.hostTimeValid) && inputTime.pointee.mHostTime > 0 {
        let inHostNs = AudioConvertHostTimeToNanos(inputTime.pointee.mHostTime)
        let skewNs = (inHostNs >= nowHostNs) ? (inHostNs - nowHostNs) : (nowHostNs - inHostNs)
        hostTimeNs = (skewNs <= kMeetingMaxTimestampSkewNs) ? inHostNs : nowHostNs
    } else {
        hostTimeNs = nowHostNs
    }

    let sampleTime: Double
    if inFlags.contains(.sampleTimeValid) && inputTime.pointee.mSampleTime.isFinite {
        sampleTime = inputTime.pointee.mSampleTime
    } else if nowTime.pointee.mFlags.contains(.sampleTimeValid) && nowTime.pointee.mSampleTime.isFinite {
        sampleTime = nowTime.pointee.mSampleTime
    } else {
        sampleTime = 0.0
    }

    return (hostTimeNs, sampleTime)
}

@inline(__always)
private nonisolated func micRawAudioBuffers(
    _ list: UnsafePointer<AudioBufferList>,
    buffersByteOffset: Int
) -> (UnsafePointer<AudioBuffer>, Int) {
    let count = Int(list.pointee.mNumberBuffers)
    let ptr = UnsafeRawPointer(list)
        .advanced(by: buffersByteOffset)
        .assumingMemoryBound(to: AudioBuffer.self)
    return (ptr, count)
}

// MARK: - Hard Real-Time nonisolated HAL IOProc Callbacks

private nonisolated func nearPhysicalMicIOProc(
    _ inDevice: AudioObjectID,
    _ inNow: UnsafePointer<AudioTimeStamp>,
    _ inInputData: UnsafePointer<AudioBufferList>,
    _ inInputTime: UnsafePointer<AudioTimeStamp>,
    _ outOutputData: UnsafeMutablePointer<AudioBufferList>,
    _ inOutputTime: UnsafePointer<AudioTimeStamp>,
    _ inClientData: UnsafeMutableRawPointer?
) -> OSStatus {
    guard let clientData = inClientData else { return noErr }
    let ctx = clientData.assumingMemoryBound(to: NearIOContext.self).pointee

    let (buffers, bufCount) = micRawAudioBuffers(inInputData, buffersByteOffset: ctx.buffersByteOffset)
    guard bufCount > 0 else { return noErr }

    let bps = ctx.bytesPerSample
    guard bps > 0 else { return noErr }

    // Determine the minimum available frame count across all active input buffers
    // so we never read out of bounds even across format transitions.
    var totalFrames = Int.max
    var totalChannels = 0
    for b in 0..<bufCount {
        let buf = buffers[b]
        guard buf.mData != nil else { continue }
        let ch = max(1, Int(buf.mNumberChannels))
        let stride = ch * bps
        let avail = Int(buf.mDataByteSize) / stride
        if avail < totalFrames {
            totalFrames = avail
        }
        totalChannels += ch
    }
    guard totalFrames > 0 && totalFrames != Int.max && totalChannels > 0 else {
        return noErr
    }

    let (baseHostNs, baseSampleTime) = micExtractTimestamp(inputTime: inInputTime, nowTime: inNow)
    let scratch = ctx.monoScratch
    let capacity = ctx.scratchCapacity
    let enc = ctx.encoding
    let srDouble = Double(max(1, ctx.sampleRate))

    var frameOffset = 0
    while frameOffset < totalFrames {
        let chunkFrames = min(totalFrames - frameOffset, capacity)
        var sumSq: Float = 0.0

        if bufCount == 1, let rawBase = buffers[0].mData {
            let ch = max(1, Int(buffers[0].mNumberChannels))
            if ch == 1 && enc == .float32LE {
                let src = UnsafeRawPointer(rawBase)
                let baseByte = frameOffset * 4
                for i in 0..<chunkFrames {
                    let s = micClampUnit(src.loadUnaligned(fromByteOffset: baseByte + i * 4, as: Float.self))
                    scratch[i] = s
                    sumSq += s * s
                }
            } else if ch == 1 {
                let src = UnsafeRawPointer(rawBase)
                let baseByte = frameOffset * bps
                for i in 0..<chunkFrames {
                    let s = micDecodeSample(src, byteOffset: baseByte + i * bps, encoding: enc)
                    scratch[i] = s
                    sumSq += s * s
                }
            } else {
                // Interleaved multi-channel (>= 2 ch): never fold a silent capsule into the mix,
                // and never sum anti-phase capsules (off-axis comb filtering).
                sumSq = micDownmixInterleavedChannels(
                    UnsafeRawPointer(rawBase),
                    channels: ch,
                    firstFrame: frameOffset,
                    frames: chunkFrames,
                    bytesPerSample: bps,
                    encoding: enc,
                    scratch: scratch
                )
            }
        } else {
            // Multi-buffer (planar or multi-stream): silence-aware / anti-phase-aware downmix.
            sumSq = micDownmixMultiBufferChannels(
                buffers,
                bufCount,
                firstFrame: frameOffset,
                frames: chunkFrames,
                bytesPerSample: bps,
                encoding: enc,
                scratch: scratch
            )
        }

        let chunkHostNs: UInt64
        let chunkSampleTime: Double
        if frameOffset == 0 {
            chunkHostNs = baseHostNs
            chunkSampleTime = baseSampleTime
        } else {
            chunkHostNs = baseHostNs &+ UInt64((Double(frameOffset) * 1_000_000_000.0) / srDouble)
            chunkSampleTime = baseSampleTime + Double(frameOffset)
        }

        if (sumSq / Float(chunkFrames)) >= kNearNoiseFloorMeanSq {
            ctx.stats.pointee.nearLastAboveFloorNs.store(chunkHostNs)
        }

        stenel_audio_push_mic_near(
            ctx.coreHandle,
            scratch,
            UInt32(chunkFrames),
            chunkHostNs,
            chunkSampleTime,
            ctx.sampleRate,
            ctx.generation
        )

        frameOffset += chunkFrames
    }

    return noErr
}

private nonisolated func farProcessTapIOProc(
    _ inDevice: AudioObjectID,
    _ inNow: UnsafePointer<AudioTimeStamp>,
    _ inInputData: UnsafePointer<AudioBufferList>,
    _ inInputTime: UnsafePointer<AudioTimeStamp>,
    _ outOutputData: UnsafeMutablePointer<AudioBufferList>,
    _ inOutputTime: UnsafePointer<AudioTimeStamp>,
    _ inClientData: UnsafeMutableRawPointer?
) -> OSStatus {
    guard let clientData = inClientData else { return noErr }
    let ctx = clientData.assumingMemoryBound(to: FarIOContext.self).pointee

    let (buffers, bufCount) = micRawAudioBuffers(inInputData, buffersByteOffset: ctx.buffersByteOffset)
    guard bufCount > 0 else { return noErr }

    let bps = ctx.bytesPerSample
    guard bps > 0 else { return noErr }

    let buf0 = buffers[0]
    guard let raw0 = buf0.mData else { return noErr }
    let ch0 = max(1, Int(buf0.mNumberChannels))
    let stride0 = ch0 * bps
    var totalFrames = Int(buf0.mDataByteSize) / stride0

    let isPlanarStereo = (bufCount >= 2 && ch0 == 1 && buffers[1].mData != nil && buffers[1].mNumberChannels == 1)
    if isPlanarStereo {
        let buf1 = buffers[1]
        let ch1 = max(1, Int(buf1.mNumberChannels))
        let avail1 = Int(buf1.mDataByteSize) / (ch1 * bps)
        if avail1 < totalFrames {
            totalFrames = avail1
        }
    }
    guard totalFrames > 0 else { return noErr }

    let (baseHostNs, baseSampleTime) = micExtractTimestamp(inputTime: inInputTime, nowTime: inNow)
    let left = ctx.leftScratch
    let right = ctx.rightScratch
    let capacity = ctx.scratchCapacity
    let enc = ctx.encoding
    let srDouble = Double(max(1, ctx.sampleRate))

    // Bug #4: When physical speaker output is muted, zero-volume, or routed to headphones/virtual
    // output (no acoustic echo in the room), push all-zero reference frames directly from the
    // pre-zeroed scratch buffer (zero allocation, zero lock, zero ARC) so AEC3 never crushes
    // near-end speech and D2 never locks echo_guard.
    if !ctx.stats.pointee.farAcousticOutputAudible.load() {
        let zeroPtr = UnsafePointer(ctx.zeroScratch)
        var frameOffset = 0
        while frameOffset < totalFrames {
            let chunkFrames = min(totalFrames - frameOffset, capacity)
            let chunkHostNs: UInt64
            let chunkSampleTime: Double
            if frameOffset == 0 {
                chunkHostNs = baseHostNs
                chunkSampleTime = baseSampleTime
            } else {
                chunkHostNs = baseHostNs &+ UInt64((Double(frameOffset) * 1_000_000_000.0) / srDouble)
                chunkSampleTime = baseSampleTime + Double(frameOffset)
            }
            stenel_audio_push_mic_far(
                ctx.coreHandle,
                zeroPtr,
                zeroPtr,
                UInt32(chunkFrames),
                chunkHostNs,
                chunkSampleTime,
                ctx.sampleRate,
                ctx.generation
            )
            frameOffset += chunkFrames
        }
        ctx.stats.pointee.farCallbackCount.wrappingAdd(1)
        return noErr
    }

    var blockHasNonZero = false
    var frameOffset = 0
    while frameOffset < totalFrames {
        let chunkFrames = min(totalFrames - frameOffset, capacity)
        let rightOutPtr: UnsafePointer<Float>

        if isPlanarStereo, let raw1 = buffers[1].mData {
            let src0 = UnsafeRawPointer(raw0)
            let src1 = UnsafeRawPointer(raw1)
            if enc == .float32LE {
                let baseByte = frameOffset * 4
                for i in 0..<chunkFrames {
                    let off = baseByte + i * 4
                    let l = micClampUnit(src0.loadUnaligned(fromByteOffset: off, as: Float.self))
                    let r = micClampUnit(src1.loadUnaligned(fromByteOffset: off, as: Float.self))
                    left[i] = l
                    right[i] = r
                    if l != 0.0 || r != 0.0 { blockHasNonZero = true }
                }
            } else {
                let baseByte = frameOffset * bps
                for i in 0..<chunkFrames {
                    let off = baseByte + i * bps
                    let l = micDecodeSample(src0, byteOffset: off, encoding: enc)
                    let r = micDecodeSample(src1, byteOffset: off, encoding: enc)
                    left[i] = l
                    right[i] = r
                    if l != 0.0 || r != 0.0 { blockHasNonZero = true }
                }
            }
            rightOutPtr = UnsafePointer(right)
        } else if ch0 >= 2 {
            let src0 = UnsafeRawPointer(raw0)
            if ch0 == 2 && enc == .float32LE {
                let baseByte = frameOffset * 8
                for i in 0..<chunkFrames {
                    let off = baseByte + i * 8
                    let l = micClampUnit(src0.loadUnaligned(fromByteOffset: off, as: Float.self))
                    let r = micClampUnit(src0.loadUnaligned(fromByteOffset: off + 4, as: Float.self))
                    left[i] = l
                    right[i] = r
                    if l != 0.0 || r != 0.0 { blockHasNonZero = true }
                }
            } else {
                var rowByte = frameOffset * stride0
                for i in 0..<chunkFrames {
                    let l = micDecodeSample(src0, byteOffset: rowByte, encoding: enc)
                    let r = micDecodeSample(src0, byteOffset: rowByte + bps, encoding: enc)
                    left[i] = l
                    right[i] = r
                    if l != 0.0 || r != 0.0 { blockHasNonZero = true }
                    rowByte += stride0
                }
            }
            rightOutPtr = UnsafePointer(right)
        } else {
            // Mono tap: unpack once into `left` and alias `right` to `left` per C ABI.
            let src0 = UnsafeRawPointer(raw0)
            if enc == .float32LE {
                let baseByte = frameOffset * 4
                for i in 0..<chunkFrames {
                    let s = micClampUnit(src0.loadUnaligned(fromByteOffset: baseByte + i * 4, as: Float.self))
                    left[i] = s
                    if s != 0.0 { blockHasNonZero = true }
                }
            } else {
                let baseByte = frameOffset * bps
                for i in 0..<chunkFrames {
                    let s = micDecodeSample(src0, byteOffset: baseByte + i * bps, encoding: enc)
                    left[i] = s
                    if s != 0.0 { blockHasNonZero = true }
                }
            }
            rightOutPtr = UnsafePointer(left)
        }

        let chunkHostNs: UInt64
        let chunkSampleTime: Double
        if frameOffset == 0 {
            chunkHostNs = baseHostNs
            chunkSampleTime = baseSampleTime
        } else {
            chunkHostNs = baseHostNs &+ UInt64((Double(frameOffset) * 1_000_000_000.0) / srDouble)
            chunkSampleTime = baseSampleTime + Double(frameOffset)
        }

        stenel_audio_push_mic_far(
            ctx.coreHandle,
            UnsafePointer(left),
            rightOutPtr,
            UInt32(chunkFrames),
            chunkHostNs,
            chunkSampleTime,
            ctx.sampleRate,
            ctx.generation
        )

        frameOffset += chunkFrames
    }

    ctx.stats.pointee.farCallbackCount.wrappingAdd(1)
    if blockHasNonZero {
        ctx.stats.pointee.farNonZeroBlocks.wrappingAdd(1)
    }

    return noErr
}

// MARK: - Core Audio Property Query Helpers (Control Queue Only)

private func micMakePropertyAddress(
    _ selector: AudioObjectPropertySelector,
    scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal,
    element: AudioObjectPropertyElement = kAudioObjectPropertyElementMain
) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: element)
}

private func micReadProperty<T>(
    _ objectID: AudioObjectID,
    selector: AudioObjectPropertySelector,
    scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal,
    element: AudioObjectPropertyElement = kAudioObjectPropertyElementMain,
    defaultValue: T
) -> T? {
    var addr = micMakePropertyAddress(selector, scope: scope, element: element)
    guard AudioObjectHasProperty(objectID, &addr) else { return nil }
    var value = defaultValue
    var size = UInt32(MemoryLayout<T>.size)
    let status = withUnsafeMutableBytes(of: &value) { rawBuf in
        AudioObjectGetPropertyData(objectID, &addr, 0, nil, &size, rawBuf.baseAddress!)
    }
    return status == noErr ? value : nil
}

private func micReadPropertyArray<T>(
    _ objectID: AudioObjectID,
    selector: AudioObjectPropertySelector,
    scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal,
    element: AudioObjectPropertyElement = kAudioObjectPropertyElementMain
) -> [T] {
    var addr = micMakePropertyAddress(selector, scope: scope, element: element)
    guard AudioObjectHasProperty(objectID, &addr) else { return [] }
    var dataSize: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(objectID, &addr, 0, nil, &dataSize) == noErr,
          dataSize > 0
    else {
        return []
    }
    let count = Int(dataSize) / MemoryLayout<T>.stride
    guard count > 0 else { return [] }
    return Array<T>(unsafeUninitializedCapacity: count) { buffer, initializedCount in
        var actualSize = UInt32(count * MemoryLayout<T>.stride)
        let status = AudioObjectGetPropertyData(
            objectID,
            &addr,
            0,
            nil,
            &actualSize,
            buffer.baseAddress!
        )
        if status == noErr {
            initializedCount = Int(actualSize) / MemoryLayout<T>.stride
        } else {
            initializedCount = 0
        }
    }
}

private func micReadCFStringProperty(
    _ objectID: AudioObjectID,
    selector: AudioObjectPropertySelector,
    scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal,
    element: AudioObjectPropertyElement = kAudioObjectPropertyElementMain
) -> String? {
    var addr = micMakePropertyAddress(selector, scope: scope, element: element)
    guard AudioObjectHasProperty(objectID, &addr) else { return nil }
    var unmanagedRef: Unmanaged<CFString>?
    var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    let status = AudioObjectGetPropertyData(objectID, &addr, 0, nil, &size, &unmanagedRef)
    guard status == noErr, let cfStr = unmanagedRef?.takeRetainedValue() else {
        return nil
    }
    return cfStr as String
}

// MARK: - MicCaptureBridge (Physical Mic HAL + Process Tap Far Reference)

/// Thin macOS 14.2+ Core Audio capture bridge for Mic Mode managing:
///   1. Physical microphone HAL input (master clock, no VPIO);
///   2. System speaker Process Tap in an isolated Tap-only private aggregate device
///      (AEC3 reverse reference only, never transcribed);
///   3. Real physical output & input latency queries;
///   4. Asynchronous GCD topology listeners with 150 ms debounced hot-rebuild;
///   5. Microphone TCC authorization and 3-condition Process Tap silent-zero detection.
final class MicCaptureBridge: @unchecked Sendable {
    private enum ListenerGroup {
        case near
        case farOutput
    }

    private struct RegisteredListener {
        let objectID: AudioObjectID
        let address: AudioObjectPropertyAddress
        let block: AudioObjectPropertyListenerBlock
    }

    private static let selfBundleID: String =
        Bundle.main.bundleIdentifier ?? "com.dragonshock.stenel.helper"
    private static let rebuildDebounceInterval: DispatchTimeInterval = .milliseconds(150)
    private static let tccPollInterval: DispatchTimeInterval = .milliseconds(500)
    private static let tccSilentZeroThresholdNs: UInt64 = 3_000_000_000
    private static let nearEnergyWindowNs: UInt64 = 750_000_000

    /// Serial queue owning all Core Audio lifecycle mutations and state.
    private let controlQueue = DispatchQueue(
        label: "com.dragonshock.stenel.helper.mic-control",
        qos: .userInitiated
    )
    /// Dedicated queue receiving Core Audio HAL property listener blocks so
    /// listener removal on `controlQueue` can never deadlock against `HALB_Mutex`.
    private let listenerQueue = DispatchQueue(
        label: "com.dragonshock.stenel.helper.mic-hal-listener",
        qos: .utility
    )

    private var coreHandle: OpaquePointer?
    private let rtStats: UnsafeMutablePointer<CaptureRTStats>
    private let workspaceNotificationCenter: NotificationCenter

    // State exclusively accessed on `controlQueue`.
    private var isShuttingDown = false
    private var isCapturing = false
    private var micAuthRequestInFlight = false
    private var currentMicStatus: Int32 = STENEL_TCC_MIC_UNKNOWN
    private var generation: UInt32 = 0
    private var activityToken: NSObjectProtocol?

    // Near-end physical microphone state (master clock).
    private var nearDeviceID: AudioObjectID = kAudioObjectUnknown
    private var nearIOProcID: AudioDeviceIOProcID?
    private var nearContext: UnsafeMutablePointer<NearIOContext>?
    private var nearSampleRate: UInt32 = 0

    // Far-end Process Tap & Tap-only private aggregate device state.
    private var realOutputDeviceID: AudioObjectID = kAudioObjectUnknown
    private var tapID: AudioObjectID = kAudioObjectUnknown
    private var farAggregateID: AudioObjectID = kAudioObjectUnknown
    private var farIOProcID: AudioDeviceIOProcID?
    private var farContext: UnsafeMutablePointer<FarIOContext>?
    private var farSampleRate: UInt32 = 0

    // Topology listeners, debounced rebuild work items, wake observer, and TCC monitor.
    private var registeredNearListeners: [RegisteredListener] = []
    private var registeredFarOutputListeners: [RegisteredListener] = []
    private var pendingRebuildWorkItem: DispatchWorkItem?
    private var pendingFarRebuildWorkItem: DispatchWorkItem?
    private var wakeObserver: NSObjectProtocol?
    private var tccPollTimer: DispatchSourceTimer?

    // Property snapshots captured after AudioDeviceStart so HAL listeners trigger
    // rebuilds only when an observed property value actually changed (Bug #3).
    private var snapshotNearDeviceID: AudioObjectID = kAudioObjectUnknown
    private var snapshotNearSampleRate: Float64 = 0.0
    private var snapshotNearInputChannels: Int = 0
    private var snapshotOutDeviceID: AudioObjectID = kAudioObjectUnknown
    private var snapshotOutSampleRate: Float64 = 0.0
    private var snapshotOutOutputChannels: Int = 0
    private var snapshotFarAggSampleRate: Float64 = 0.0

    // 3-condition Process Tap silent-zero tracking (exclusively on `controlQueue`).
    private var lastObservedFarCallbacks: UInt64 = 0
    private var lastObservedFarNonZeroBlocks: UInt64 = 0
    private var silentZeroStartNs: UInt64 = 0
    private var tapSilentZeroSuspected = false

    init(coreHandle: OpaquePointer, workspaceNotificationCenter: NotificationCenter) {
        self.coreHandle = coreHandle
        self.rtStats = CaptureRTStats.allocate()
        self.workspaceNotificationCenter = workspaceNotificationCenter
    }

    deinit {
        CaptureRTStats.deallocate(rtStats)
    }

    // MARK: - Asynchronous Entry Points (Invoked from StenelAudioCoordinator)

    func requestStartCapture() {
        controlQueue.async { [weak self] in
            self?.startCaptureOnControlQueue()
        }
    }

    func requestStopCapture() {
        controlQueue.async { [weak self] in
            self?.stopCaptureOnControlQueue()
        }
    }

    /// Synchronously stops capture AND synchronously removes ALL input/output HAL property
    /// listeners and wake observer without marking the bridge permanently shut down.
    /// Enforces ADV-06: switching `mic -> audio-tap` within the 60 s warm window leaves
    /// zero microphone HAL listeners or AVCaptureDevice callbacks active.
    func stopForModeSwitchSynchronously() {
        controlQueue.sync {
            stopCaptureOnControlQueue()
        }
    }

    /// Marks the bridge as shutting down and detaches `coreHandle` inside `controlQueue`
    /// so no delayed async callback (e.g. `AVCaptureDevice.requestAccess` or HAL listener)
    /// can access a freed Rust handle (ADV-07).
    func beginShutdown() {
        controlQueue.sync {
            isShuttingDown = true
            coreHandle = nil
            stopCaptureOnControlQueue()
        }
    }

    /// Synchronously stops all Core Audio IOProcs, removes all HAL listeners, destroys
    /// Process Tap / aggregate devices, releases App Nap assertion, and detaches `coreHandle`
    /// so Rust can safely execute `stenel_core_destroy` with zero concurrent `stenel_audio_push_*`.
    func stopCaptureSynchronously() {
        controlQueue.sync {
            isShuttingDown = true
            stopCaptureOnControlQueue()
            coreHandle = nil
        }
    }

    // MARK: - App Nap Assertion

    private func acquireActivityAssertionOnControlQueue() {
        guard activityToken == nil else { return }
        activityToken = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .latencyCritical, .idleSystemSleepDisabled],
            reason: "Live microphone and echo-reference capture"
        )
    }

    private func releaseActivityAssertionOnControlQueue() {
        if let token = activityToken {
            ProcessInfo.processInfo.endActivity(token)
            activityToken = nil
        }
    }

    // MARK: - Capture Start / Stop / Rebuild (controlQueue)

    private func startCaptureOnControlQueue() {
        guard !isShuttingDown, let handle = coreHandle else { return }

        // If already capturing, tear down cleanly so each start_session creates
        // fresh Core Audio HAL & Process Tap objects (required for first-grant TCC).
        if isCapturing {
            teardownAudioPipelineOnControlQueue(keepActivityAssertion: true)
        }
        isCapturing = true
        acquireActivityAssertionOnControlQueue()

        let authStatus = AVCaptureDevice.authorizationStatus(for: .audio)
        switch authStatus {
        case .authorized:
            currentMicStatus = STENEL_TCC_MIC_GRANTED
            stenel_audio_report_tcc(handle, STENEL_TCC_MIC_GRANTED, 0, nil)
            buildAndStartAudioPipelineOnControlQueue()

        case .denied, .restricted:
            currentMicStatus = STENEL_TCC_MIC_DENIED
            isCapturing = false
            releaseActivityAssertionOnControlQueue()
            stenel_audio_report_tcc(handle, STENEL_TCC_MIC_DENIED, 0, nil)
            reportError(
                code: "tcc_mic_denied",
                fatal: true,
                message: "麦克风权限被拒绝，请在系统设置「隐私与安全性 → 麦克风」中允许 Stenel Helper"
            )

        case .notDetermined:
            currentMicStatus = STENEL_TCC_MIC_UNKNOWN
            stenel_audio_report_tcc(handle, STENEL_TCC_MIC_UNKNOWN, 0, nil)
            guard !micAuthRequestInFlight else { return }
            micAuthRequestInFlight = true
            DispatchQueue.main.async { [weak self] in
                AVCaptureDevice.requestAccess(for: .audio) { [weak self] granted in
                    guard let self else { return }
                    self.controlQueue.async { [weak self] in
                        guard let self else { return }
                        self.micAuthRequestInFlight = false
                        // ADV-07: re-check shutdown and coreHandle inside controlQueue to prevent UAF.
                        guard !self.isShuttingDown, let activeHandle = self.coreHandle else { return }
                        if granted {
                            self.currentMicStatus = STENEL_TCC_MIC_GRANTED
                            stenel_audio_report_tcc(activeHandle, STENEL_TCC_MIC_GRANTED, 0, nil)
                            if self.isCapturing {
                                self.buildAndStartAudioPipelineOnControlQueue()
                            }
                        } else {
                            self.currentMicStatus = STENEL_TCC_MIC_DENIED
                            self.isCapturing = false
                            self.releaseActivityAssertionOnControlQueue()
                            stenel_audio_report_tcc(activeHandle, STENEL_TCC_MIC_DENIED, 0, nil)
                            self.reportError(
                                code: "tcc_mic_denied",
                                fatal: true,
                                message: "麦克风权限被拒绝，请在系统设置「隐私与安全性 → 麦克风」中允许 Stenel Helper"
                            )
                        }
                    }
                }
            }

        @unknown default:
            currentMicStatus = STENEL_TCC_MIC_DENIED
            isCapturing = false
            releaseActivityAssertionOnControlQueue()
            stenel_audio_report_tcc(handle, STENEL_TCC_MIC_DENIED, 0, nil)
            reportError(
                code: "tcc_mic_denied",
                fatal: true,
                message: "未知麦克风授权状态，无法启动录音"
            )
        }
    }

    private func stopCaptureOnControlQueue() {
        isCapturing = false
        pendingRebuildWorkItem?.cancel()
        pendingRebuildWorkItem = nil
        pendingFarRebuildWorkItem?.cancel()
        pendingFarRebuildWorkItem = nil
        teardownAudioPipelineOnControlQueue(keepActivityAssertion: false)
    }

    private func scheduleDebouncedRebuild() {
        controlQueue.async { [weak self] in
            guard let self, self.isCapturing, !self.isShuttingDown, self.coreHandle != nil else { return }
            self.pendingFarRebuildWorkItem?.cancel()
            self.pendingFarRebuildWorkItem = nil
            self.pendingRebuildWorkItem?.cancel()
            let item = DispatchWorkItem { [weak self] in
                guard let self else { return }
                self.pendingRebuildWorkItem = nil
                guard self.isCapturing, !self.isShuttingDown, self.coreHandle != nil else { return }
                self.teardownAudioPipelineOnControlQueue(keepActivityAssertion: true)
                self.buildAndStartAudioPipelineOnControlQueue()
            }
            self.pendingRebuildWorkItem = item
            self.controlQueue.asyncAfter(deadline: .now() + Self.rebuildDebounceInterval, execute: item)
        }
    }

    /// Bug #3: Output-side topology/device changes rebuild ONLY the far-end Process Tap
    /// aggregate and refresh latencies while keeping the physical microphone running
    /// uninterrupted on the current generation.
    private func scheduleDebouncedFarTapRebuild() {
        controlQueue.async { [weak self] in
            guard let self, self.isCapturing, !self.isShuttingDown, self.coreHandle != nil else { return }
            guard self.pendingRebuildWorkItem == nil else { return }
            self.pendingFarRebuildWorkItem?.cancel()
            let item = DispatchWorkItem { [weak self] in
                guard let self else { return }
                self.pendingFarRebuildWorkItem = nil
                guard self.isCapturing, !self.isShuttingDown, self.coreHandle != nil else { return }
                self.rebuildFarTapOnlyOnControlQueue()
            }
            self.pendingFarRebuildWorkItem = item
            self.controlQueue.asyncAfter(deadline: .now() + Self.rebuildDebounceInterval, execute: item)
        }
    }

    private func updateOutputAudibilityOnControlQueue() {
        let audible = isDefaultPhysicalOutputAudible()
        rtStats.pointee.farAcousticOutputAudible.store(audible)
    }

    private func publishLatenciesOnControlQueue() {
        guard !isShuttingDown, let handle = coreHandle, nearDeviceID != kAudioObjectUnknown else { return }
        let outTotalNs = queryTotalLatencyNs(
            deviceID: realOutputDeviceID,
            scope: kAudioObjectPropertyScopeOutput
        )
        let inTotalNs = queryTotalLatencyNs(
            deviceID: nearDeviceID,
            scope: kAudioObjectPropertyScopeInput
        )
        stenel_audio_update_mic_latencies(
            handle,
            outTotalNs,
            inTotalNs,
            nearSampleRate,
            farSampleRate,
            generation
        )
    }

    private func rebuildFarTapOnlyOnControlQueue() {
        guard isCapturing && !isShuttingDown, let handle = coreHandle else { return }
        guard nearDeviceID != kAudioObjectUnknown else { return }

        removeFarOutputListenersOnControlQueue()
        teardownFarTapOnlyOnControlQueue()

        realOutputDeviceID = queryDefaultDevice(selector: kAudioHardwarePropertyDefaultOutputDevice)
        updateOutputAudibilityOnControlQueue()

        // Preserve `generation` so the uninterrupted physical microphone IOProc continues
        // pushing valid near-end frames without triggering a topology reset in Rust.
        setupProcessTapAggregateOnControlQueue(handle: handle, generation: generation)

        if farAggregateID != kAudioObjectUnknown, let farProcID = farIOProcID {
            let status = AudioDeviceStart(farAggregateID, farProcID)
            if status != noErr {
                reportError(
                    code: "audio_device_error",
                    fatal: false,
                    message: "系统外放参考流重建失败 (OSStatus=\(status))，将继续仅麦克风录音"
                )
                teardownFarTapOnlyOnControlQueue()
            }
        }

        publishLatenciesOnControlQueue()

        // Reset TCC silent-zero window counters for the newly rebuilt Tap stream.
        lastObservedFarCallbacks = rtStats.pointee.farCallbackCount.load()
        lastObservedFarNonZeroBlocks = rtStats.pointee.farNonZeroBlocks.load()
        silentZeroStartNs = 0
        if tapSilentZeroSuspected {
            tapSilentZeroSuspected = false
            stenel_audio_report_tcc(handle, currentMicStatus, 0, nil)
        }

        // Capture output/far snapshots and install output listeners AFTER AudioDeviceStart.
        captureFarOutputSnapshotsOnControlQueue()
        installFarOutputListenersOnControlQueue()
    }

    private func buildAndStartAudioPipelineOnControlQueue() {
        guard isCapturing && !isShuttingDown, let handle = coreHandle else { return }

        generation = (generation == UInt32.max) ? 1 : (generation + 1)
        let gen = generation

        rtStats.pointee.reset()
        lastObservedFarCallbacks = 0
        lastObservedFarNonZeroBlocks = 0
        silentZeroStartNs = 0
        if tapSilentZeroSuspected {
            tapSilentZeroSuspected = false
            stenel_audio_report_tcc(handle, currentMicStatus, 0, nil)
        }

        // 1. Physical microphone HAL input (mandatory master clock, never VPIO).
        guard setupPhysicalMicrophoneOnControlQueue(handle: handle, generation: gen) else {
            teardownAudioPipelineOnControlQueue(keepActivityAssertion: false)
            isCapturing = false
            return
        }

        // 2. Real default physical output device & initial acoustic audibility gate (Bug #4).
        realOutputDeviceID = queryDefaultDevice(selector: kAudioHardwarePropertyDefaultOutputDevice)
        updateOutputAudibilityOnControlQueue()

        // 3. System speaker Process Tap in an isolated Tap-only private aggregate device
        //    (AEC3 reverse reference only; failure is non-fatal so mic capture still runs).
        setupProcessTapAggregateOnControlQueue(handle: handle, generation: gen)

        // 4. Query real physical output & input device+stream latencies and publish to Rust.
        publishLatenciesOnControlQueue()

        // 5. Start far-end Process Tap aggregate (if created) and near-end physical mic BEFORE
        //    registering HAL topology listeners so startup property churn never triggers rebuilds.
        if farAggregateID != kAudioObjectUnknown, let farProcID = farIOProcID {
            let status = AudioDeviceStart(farAggregateID, farProcID)
            if status != noErr {
                reportError(
                    code: "audio_device_error",
                    fatal: false,
                    message: "系统外放参考流启动失败 (OSStatus=\(status))，将继续仅麦克风录音"
                )
                teardownFarTapOnlyOnControlQueue()
            }
        }

        if let nearProcID = nearIOProcID {
            let status = AudioDeviceStart(nearDeviceID, nearProcID)
            if status != noErr {
                reportError(
                    code: "audio_device_error",
                    fatal: true,
                    message: "物理麦克风音频流启动失败 (OSStatus=\(status))"
                )
                teardownAudioPipelineOnControlQueue(keepActivityAssertion: false)
                isCapturing = false
                return
            }
        }

        // 6. Bug #3: Capture post-start property snapshots and register HAL topology listeners
        //    ONLY AFTER AudioDeviceStart has succeeded.
        captureNearSnapshotsOnControlQueue()
        captureFarOutputSnapshotsOnControlQueue()
        installTopologyListenersOnControlQueue()

        // 7. Start 500 ms 3-condition TCC Process Tap silent-zero monitor & audibility refresher.
        startTCCSilentZeroMonitorOnControlQueue()
    }

    // MARK: - Physical Microphone Setup (Master Clock, No VPIO)

    private func setupPhysicalMicrophoneOnControlQueue(
        handle: OpaquePointer,
        generation: UInt32
    ) -> Bool {
        let inputDev = queryDefaultDevice(selector: kAudioHardwarePropertyDefaultInputDevice)
        guard inputDev != kAudioObjectUnknown else {
            reportError(
                code: "audio_device_error",
                fatal: true,
                message: "未找到可用的默认物理麦克风输入设备"
            )
            return false
        }

        guard let asbd = queryInputVirtualFormat(deviceID: inputDev),
              let fmt = MicSampleEncoding.classify(asbd)
        else {
            reportError(
                code: "audio_device_error",
                fatal: true,
                message: "无法解析默认麦克风音频流格式 (kAudioStreamPropertyVirtualFormat)"
            )
            return false
        }

        var nominalSR = asbd.mSampleRate
        if nominalSR <= 0 {
            nominalSR = micReadProperty(
                inputDev,
                selector: kAudioDevicePropertyNominalSampleRate,
                defaultValue: Float64(0)
            ) ?? 48_000.0
        }
        let sampleRateHz = UInt32(max(8000, Int(nominalSR.rounded())))

        let scratch = UnsafeMutablePointer<Float>.allocate(capacity: kMeetingRTScratchFrameCapacity)
        scratch.initialize(repeating: 0.0, count: kMeetingRTScratchFrameCapacity)

        let ctxPtr = UnsafeMutablePointer<NearIOContext>.allocate(capacity: 1)
        ctxPtr.initialize(
            to: NearIOContext(
                coreHandle: handle,
                stats: rtStats,
                monoScratch: scratch,
                scratchCapacity: kMeetingRTScratchFrameCapacity,
                buffersByteOffset: MemoryLayout<AudioBufferList>.offset(of: \.mBuffers)!,
                sampleRate: sampleRateHz,
                generation: generation,
                encoding: fmt.encoding,
                bytesPerSample: fmt.bytesPerSample
            )
        )

        var ioProcID: AudioDeviceIOProcID?
        let status = AudioDeviceCreateIOProcID(
            inputDev,
            nearPhysicalMicIOProc,
            UnsafeMutableRawPointer(ctxPtr),
            &ioProcID
        )
        guard status == noErr, let validProcID = ioProcID else {
            ctxPtr.deinitialize(count: 1)
            ctxPtr.deallocate()
            scratch.deinitialize(count: kMeetingRTScratchFrameCapacity)
            scratch.deallocate()
            reportError(
                code: "audio_device_error",
                fatal: true,
                message: "创建物理麦克风 HAL IOProc 失败 (OSStatus=\(status))"
            )
            return false
        }

        nearDeviceID = inputDev
        nearIOProcID = validProcID
        nearContext = ctxPtr
        nearSampleRate = sampleRateHz
        return true
    }

    // MARK: - Process Tap & Tap-Only Private Aggregate Setup (AEC3 Reference Only)

    private func resolveSelfProcessObjectIDs() -> [AudioObjectID] {
        var pid = getpid()
        var objID: AudioObjectID = kAudioObjectUnknown
        var dataSize = UInt32(MemoryLayout<AudioObjectID>.size)
        var addr = micMakePropertyAddress(kAudioHardwarePropertyTranslatePIDToProcessObject)
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            UInt32(MemoryLayout<pid_t>.size),
            &pid,
            &dataSize,
            &objID
        )
        if status == noErr && objID != kAudioObjectUnknown {
            return [objID]
        }
        return []
    }

    private func setupProcessTapAggregateOnControlQueue(
        handle: OpaquePointer,
        generation: UInt32
    ) {
        let selfObjects = resolveSelfProcessObjectIDs()
        let tapDesc = CATapDescription(stereoGlobalTapButExcludeProcesses: selfObjects)
        tapDesc.name = "StenelMicFarRef"
        if #available(macOS 26.0, *) {
            tapDesc.bundleIDs = [Self.selfBundleID]
        }
        tapDesc.isExclusive = true
        tapDesc.isMono = false
        tapDesc.isMixdown = true
        tapDesc.isPrivate = true
        tapDesc.muteBehavior = .unmuted

        var newTapID: AudioObjectID = kAudioObjectUnknown
        let tapStatus = AudioHardwareCreateProcessTap(tapDesc, &newTapID)
        guard tapStatus == noErr, newTapID != kAudioObjectUnknown else {
            reportError(
                code: "audio_device_error",
                fatal: false,
                message: "创建系统外放 Process Tap 失败 (OSStatus=\(tapStatus))，回声消除参考暂不可用"
            )
            return
        }
        tapID = newTapID

        let tapUID = micReadCFStringProperty(newTapID, selector: kAudioTapPropertyUID)
            ?? tapDesc.uuid.uuidString

        guard let tapASBD = micReadProperty(
            newTapID,
            selector: kAudioTapPropertyFormat,
            defaultValue: AudioStreamBasicDescription()
        ),
            let fmt = MicSampleEncoding.classify(tapASBD)
        else {
            reportError(
                code: "audio_device_error",
                fatal: false,
                message: "无法读取 Process Tap 流格式 (kAudioTapPropertyFormat)，回声消除参考暂不可用"
            )
            teardownFarTapOnlyOnControlQueue()
            return
        }

        // Isolated Tap-only private aggregate device (never mixes physical mic).
        let aggUID = "com.dragonshock.stenel.helper.mic-tap-agg.\(UUID().uuidString)"
        let subTapConfig: [String: Any] = [
            kAudioSubTapUIDKey: tapUID,
            kAudioSubTapDriftCompensationKey: 1,
        ]
        let aggDesc: [String: Any] = [
            kAudioAggregateDeviceNameKey: "StenelMicTapAggregate",
            kAudioAggregateDeviceUIDKey: aggUID,
            kAudioAggregateDeviceIsPrivateKey: 1,
            kAudioAggregateDeviceTapAutoStartKey: 0,
            kAudioAggregateDeviceTapListKey: [subTapConfig],
        ]

        var newAggID: AudioObjectID = kAudioObjectUnknown
        let aggStatus = AudioHardwareCreateAggregateDevice(aggDesc as CFDictionary, &newAggID)
        guard aggStatus == noErr, newAggID != kAudioObjectUnknown else {
            reportError(
                code: "audio_device_error",
                fatal: false,
                message: "创建 Process Tap 私有聚合设备失败 (OSStatus=\(aggStatus))，回声消除参考暂不可用"
            )
            teardownFarTapOnlyOnControlQueue()
            return
        }
        farAggregateID = newAggID

        var nominalSR = tapASBD.mSampleRate
        if nominalSR <= 0 {
            nominalSR = micReadProperty(
                newAggID,
                selector: kAudioDevicePropertyNominalSampleRate,
                defaultValue: Float64(0)
            ) ?? 48_000.0
        }
        let sampleRateHz = UInt32(max(8000, Int(nominalSR.rounded())))

        let leftScratch = UnsafeMutablePointer<Float>.allocate(capacity: kMeetingRTScratchFrameCapacity)
        let rightScratch = UnsafeMutablePointer<Float>.allocate(capacity: kMeetingRTScratchFrameCapacity)
        let zeroScratch = UnsafeMutablePointer<Float>.allocate(capacity: kMeetingRTScratchFrameCapacity)
        leftScratch.initialize(repeating: 0.0, count: kMeetingRTScratchFrameCapacity)
        rightScratch.initialize(repeating: 0.0, count: kMeetingRTScratchFrameCapacity)
        zeroScratch.initialize(repeating: 0.0, count: kMeetingRTScratchFrameCapacity)

        let ctxPtr = UnsafeMutablePointer<FarIOContext>.allocate(capacity: 1)
        ctxPtr.initialize(
            to: FarIOContext(
                coreHandle: handle,
                stats: rtStats,
                leftScratch: leftScratch,
                rightScratch: rightScratch,
                zeroScratch: zeroScratch,
                scratchCapacity: kMeetingRTScratchFrameCapacity,
                buffersByteOffset: MemoryLayout<AudioBufferList>.offset(of: \.mBuffers)!,
                sampleRate: sampleRateHz,
                generation: generation,
                encoding: fmt.encoding,
                bytesPerSample: fmt.bytesPerSample
            )
        )

        var ioProcID: AudioDeviceIOProcID?
        let procStatus = AudioDeviceCreateIOProcID(
            newAggID,
            farProcessTapIOProc,
            UnsafeMutableRawPointer(ctxPtr),
            &ioProcID
        )
        guard procStatus == noErr, let validProcID = ioProcID else {
            ctxPtr.deinitialize(count: 1)
            ctxPtr.deallocate()
            leftScratch.deinitialize(count: kMeetingRTScratchFrameCapacity)
            leftScratch.deallocate()
            rightScratch.deinitialize(count: kMeetingRTScratchFrameCapacity)
            rightScratch.deallocate()
            zeroScratch.deinitialize(count: kMeetingRTScratchFrameCapacity)
            zeroScratch.deallocate()
            reportError(
                code: "audio_device_error",
                fatal: false,
                message: "创建 Process Tap IOProc 失败 (OSStatus=\(procStatus))，回声消除参考暂不可用"
            )
            teardownFarTapOnlyOnControlQueue()
            return
        }

        farIOProcID = validProcID
        farContext = ctxPtr
        farSampleRate = sampleRateHz
    }

    // MARK: - Ordered Teardown (Never Called Inside HAL Listener Callbacks)

    /// Strict teardown order:
    ///   1. Stop TCC poll timer & remove wake observer
    ///   2. RemovePropertyListener (all HAL listeners — near + far)
    ///   3. AudioDeviceStop (near + far)
    ///   4. AudioDeviceDestroyIOProcID (near + far) & free RT contexts
    ///   5. AudioHardwareDestroyAggregateDevice
    ///   6. AudioHardwareDestroyProcessTap
    ///   7. Optionally release App Nap assertion
    private func teardownAudioPipelineOnControlQueue(keepActivityAssertion: Bool) {
        stopTCCSilentZeroMonitorOnControlQueue()
        removeTopologyListenersOnControlQueue()

        // Near-end physical microphone teardown.
        if nearDeviceID != kAudioObjectUnknown, let procID = nearIOProcID {
            _ = AudioDeviceStop(nearDeviceID, procID)
            _ = AudioDeviceDestroyIOProcID(nearDeviceID, procID)
        }
        nearIOProcID = nil
        if let ctxPtr = nearContext {
            let scratch = ctxPtr.pointee.monoScratch
            ctxPtr.deinitialize(count: 1)
            ctxPtr.deallocate()
            scratch.deinitialize(count: kMeetingRTScratchFrameCapacity)
            scratch.deallocate()
            nearContext = nil
        }
        nearDeviceID = kAudioObjectUnknown
        nearSampleRate = 0

        // Far-end Process Tap & Tap-only aggregate teardown.
        teardownFarTapOnlyOnControlQueue()
        realOutputDeviceID = kAudioObjectUnknown

        if !keepActivityAssertion {
            releaseActivityAssertionOnControlQueue()
        }
    }

    private func teardownFarTapOnlyOnControlQueue() {
        if farAggregateID != kAudioObjectUnknown, let procID = farIOProcID {
            _ = AudioDeviceStop(farAggregateID, procID)
            _ = AudioDeviceDestroyIOProcID(farAggregateID, procID)
        }
        farIOProcID = nil
        if let ctxPtr = farContext {
            let left = ctxPtr.pointee.leftScratch
            let right = ctxPtr.pointee.rightScratch
            let zero = ctxPtr.pointee.zeroScratch
            ctxPtr.deinitialize(count: 1)
            ctxPtr.deallocate()
            left.deinitialize(count: kMeetingRTScratchFrameCapacity)
            left.deallocate()
            right.deinitialize(count: kMeetingRTScratchFrameCapacity)
            right.deallocate()
            zero.deinitialize(count: kMeetingRTScratchFrameCapacity)
            zero.deallocate()
            farContext = nil
        }
        if farAggregateID != kAudioObjectUnknown {
            _ = AudioHardwareDestroyAggregateDevice(farAggregateID)
            farAggregateID = kAudioObjectUnknown
        }
        if tapID != kAudioObjectUnknown {
            _ = AudioHardwareDestroyProcessTap(tapID)
            tapID = kAudioObjectUnknown
        }
        farSampleRate = 0
    }

    // MARK: - Asynchronous HAL Topology Listeners & Wake Observer

    private func captureNearSnapshotsOnControlQueue() {
        snapshotNearDeviceID = nearDeviceID
        snapshotNearSampleRate = micReadProperty(
            nearDeviceID,
            selector: kAudioDevicePropertyNominalSampleRate,
            defaultValue: Float64(0)
        ) ?? Double(nearSampleRate)
        snapshotNearInputChannels = queryStreamChannelCount(
            deviceID: nearDeviceID,
            scope: kAudioObjectPropertyScopeInput
        )
    }

    private func captureFarOutputSnapshotsOnControlQueue() {
        snapshotOutDeviceID = realOutputDeviceID
        snapshotOutSampleRate = (realOutputDeviceID != kAudioObjectUnknown)
            ? (micReadProperty(
                realOutputDeviceID,
                selector: kAudioDevicePropertyNominalSampleRate,
                defaultValue: Float64(0)
            ) ?? 0.0)
            : 0.0
        snapshotOutOutputChannels = queryStreamChannelCount(
            deviceID: realOutputDeviceID,
            scope: kAudioObjectPropertyScopeOutput
        )
        snapshotFarAggSampleRate = (farAggregateID != kAudioObjectUnknown)
            ? (micReadProperty(
                farAggregateID,
                selector: kAudioDevicePropertyNominalSampleRate,
                defaultValue: Float64(0)
            ) ?? Double(farSampleRate))
            : 0.0
    }

    private func installTopologyListenersOnControlQueue() {
        installNearTopologyListenersOnControlQueue()
        installFarOutputListenersOnControlQueue()
    }

    private func installNearTopologyListenersOnControlQueue() {
        let systemObject = AudioObjectID(kAudioObjectSystemObject)

        addHALListener(
            group: .near,
            objectID: systemObject,
            selector: kAudioHardwarePropertyDefaultInputDevice
        ) { [weak self] in
            self?.handleDefaultInputChangedOnControlQueue()
        }
        addHALListener(
            group: .near,
            objectID: systemObject,
            selector: kAudioHardwarePropertyServiceRestarted
        ) { [weak self] in
            self?.scheduleDebouncedRebuild()
        }

        // Physical microphone device listeners (Bug #3: BufferFrameSize intentionally removed;
        // IOProc handles variable frame counts lock-freely without restarting the mic).
        if nearDeviceID != kAudioObjectUnknown {
            let watchedMic = nearDeviceID
            addHALListener(
                group: .near,
                objectID: watchedMic,
                selector: kAudioDevicePropertyNominalSampleRate
            ) { [weak self] in
                self?.handleNearSampleRateChangedOnControlQueue(deviceID: watchedMic)
            }
            addHALListener(
                group: .near,
                objectID: watchedMic,
                selector: kAudioDevicePropertyStreamConfiguration,
                scope: kAudioObjectPropertyScopeInput
            ) { [weak self] in
                self?.handleNearStreamConfigChangedOnControlQueue(deviceID: watchedMic)
            }
            addHALListener(
                group: .near,
                objectID: watchedMic,
                selector: kAudioDevicePropertyDeviceIsAlive
            ) { [weak self] in
                self?.handleNearAliveChangedOnControlQueue(deviceID: watchedMic)
            }
        }

        if wakeObserver == nil {
            wakeObserver = workspaceNotificationCenter.addObserver(
                forName: NSWorkspace.didWakeNotification,
                object: nil,
                queue: nil
            ) { [weak self] _ in
                self?.scheduleDebouncedRebuild()
            }
        }
    }

    private func installFarOutputListenersOnControlQueue() {
        let systemObject = AudioObjectID(kAudioObjectSystemObject)

        addHALListener(
            group: .farOutput,
            objectID: systemObject,
            selector: kAudioHardwarePropertyDefaultOutputDevice
        ) { [weak self] in
            self?.handleDefaultOutputChangedOnControlQueue()
        }

        if realOutputDeviceID != kAudioObjectUnknown {
            let watchedOut = realOutputDeviceID

            // Instantaneous acoustic audibility gate updates (mute, volume, wired headphone jack).
            addHALListener(
                group: .farOutput,
                objectID: watchedOut,
                selector: kAudioDevicePropertyMute,
                scope: kAudioObjectPropertyScopeOutput,
                element: kAudioObjectPropertyElementMain
            ) { [weak self] in
                self?.updateOutputAudibilityOnControlQueue()
            }
            addHALListener(
                group: .farOutput,
                objectID: watchedOut,
                selector: kAudioDevicePropertyMute,
                scope: kAudioObjectPropertyScopeOutput,
                element: 1
            ) { [weak self] in
                self?.updateOutputAudibilityOnControlQueue()
            }
            addHALListener(
                group: .farOutput,
                objectID: watchedOut,
                selector: kAudioDevicePropertyMute,
                scope: kAudioObjectPropertyScopeOutput,
                element: 2
            ) { [weak self] in
                self?.updateOutputAudibilityOnControlQueue()
            }
            addHALListener(
                group: .farOutput,
                objectID: watchedOut,
                selector: kAudioHardwareServiceDeviceProperty_VirtualMainVolume,
                scope: kAudioObjectPropertyScopeOutput
            ) { [weak self] in
                self?.updateOutputAudibilityOnControlQueue()
            }
            addHALListener(
                group: .farOutput,
                objectID: watchedOut,
                selector: kAudioDevicePropertyVolumeScalar,
                scope: kAudioObjectPropertyScopeOutput,
                element: kAudioObjectPropertyElementMain
            ) { [weak self] in
                self?.updateOutputAudibilityOnControlQueue()
            }
            addHALListener(
                group: .farOutput,
                objectID: watchedOut,
                selector: kAudioDevicePropertyVolumeScalar,
                scope: kAudioObjectPropertyScopeOutput,
                element: 1
            ) { [weak self] in
                self?.updateOutputAudibilityOnControlQueue()
            }
            addHALListener(
                group: .farOutput,
                objectID: watchedOut,
                selector: kAudioDevicePropertyVolumeScalar,
                scope: kAudioObjectPropertyScopeOutput,
                element: 2
            ) { [weak self] in
                self?.updateOutputAudibilityOnControlQueue()
            }
            addHALListener(
                group: .farOutput,
                objectID: watchedOut,
                selector: kAudioDevicePropertyDataSource,
                scope: kAudioObjectPropertyScopeOutput
            ) { [weak self] in
                self?.updateOutputAudibilityOnControlQueue()
            }
            addHALListener(
                group: .farOutput,
                objectID: watchedOut,
                selector: kAudioDevicePropertyJackIsConnected,
                scope: kAudioObjectPropertyScopeOutput
            ) { [weak self] in
                self?.updateOutputAudibilityOnControlQueue()
            }

            // Latency/safety-offset changes only refresh Rust latency snapshot (never restart anything).
            addHALListener(
                group: .farOutput,
                objectID: watchedOut,
                selector: kAudioDevicePropertyLatency,
                scope: kAudioObjectPropertyScopeOutput
            ) { [weak self] in
                self?.publishLatenciesOnControlQueue()
            }
            addHALListener(
                group: .farOutput,
                objectID: watchedOut,
                selector: kAudioDevicePropertySafetyOffset,
                scope: kAudioObjectPropertyScopeOutput
            ) { [weak self] in
                self?.publishLatenciesOnControlQueue()
            }

            // Output format / liveness changes only update latencies or rebuild far Tap (never stop mic).
            if watchedOut != nearDeviceID {
                addHALListener(
                    group: .farOutput,
                    objectID: watchedOut,
                    selector: kAudioDevicePropertyNominalSampleRate
                ) { [weak self] in
                    self?.handleOutputSampleRateChangedOnControlQueue(deviceID: watchedOut)
                }
                addHALListener(
                    group: .farOutput,
                    objectID: watchedOut,
                    selector: kAudioDevicePropertyDeviceIsAlive
                ) { [weak self] in
                    self?.handleOutputAliveChangedOnControlQueue(deviceID: watchedOut)
                }
            }
            addHALListener(
                group: .farOutput,
                objectID: watchedOut,
                selector: kAudioDevicePropertyStreamConfiguration,
                scope: kAudioObjectPropertyScopeOutput
            ) { [weak self] in
                self?.handleOutputStreamConfigChangedOnControlQueue(deviceID: watchedOut)
            }
        }

        // Tap-only aggregate device listeners (rebuild far Tap only, never stop physical mic).
        if farAggregateID != kAudioObjectUnknown {
            let watchedAgg = farAggregateID
            addHALListener(
                group: .farOutput,
                objectID: watchedAgg,
                selector: kAudioDevicePropertyNominalSampleRate
            ) { [weak self] in
                self?.handleFarAggSampleRateChangedOnControlQueue(deviceID: watchedAgg)
            }
            addHALListener(
                group: .farOutput,
                objectID: watchedAgg,
                selector: kAudioDevicePropertyDeviceIsAlive
            ) { [weak self] in
                self?.handleFarAggAliveChangedOnControlQueue(deviceID: watchedAgg)
            }
        }
    }

    private func handleDefaultInputChangedOnControlQueue() {
        guard isCapturing && !isShuttingDown && coreHandle != nil else { return }
        let cur = queryDefaultDevice(selector: kAudioHardwarePropertyDefaultInputDevice)
        guard cur != snapshotNearDeviceID else { return }
        scheduleDebouncedRebuild()
    }

    private func handleNearSampleRateChangedOnControlQueue(deviceID: AudioObjectID) {
        guard isCapturing && !isShuttingDown && coreHandle != nil && deviceID == nearDeviceID else { return }
        guard let cur = micReadProperty(
            deviceID,
            selector: kAudioDevicePropertyNominalSampleRate,
            defaultValue: Float64(0)
        ), cur > 0.0 else { return }
        guard abs(cur - snapshotNearSampleRate) > 0.5 else { return }
        scheduleDebouncedRebuild()
    }

    private func handleNearStreamConfigChangedOnControlQueue(deviceID: AudioObjectID) {
        guard isCapturing && !isShuttingDown && coreHandle != nil && deviceID == nearDeviceID else { return }
        let curCh = queryStreamChannelCount(deviceID: deviceID, scope: kAudioObjectPropertyScopeInput)
        guard curCh != snapshotNearInputChannels else { return }
        scheduleDebouncedRebuild()
    }

    private func handleNearAliveChangedOnControlQueue(deviceID: AudioObjectID) {
        guard isCapturing && !isShuttingDown && coreHandle != nil && deviceID == nearDeviceID else { return }
        let alive = micReadProperty(
            deviceID,
            selector: kAudioDevicePropertyDeviceIsAlive,
            defaultValue: UInt32(1)
        ) ?? 1
        guard alive == 0 else { return }
        scheduleDebouncedRebuild()
    }

    private func handleDefaultOutputChangedOnControlQueue() {
        guard isCapturing && !isShuttingDown && coreHandle != nil else { return }
        let cur = queryDefaultDevice(selector: kAudioHardwarePropertyDefaultOutputDevice)
        updateOutputAudibilityOnControlQueue()
        guard cur != snapshotOutDeviceID else { return }
        scheduleDebouncedFarTapRebuild()
    }

    private func handleOutputSampleRateChangedOnControlQueue(deviceID: AudioObjectID) {
        guard isCapturing && !isShuttingDown && coreHandle != nil && deviceID == realOutputDeviceID else { return }
        guard let cur = micReadProperty(
            deviceID,
            selector: kAudioDevicePropertyNominalSampleRate,
            defaultValue: Float64(0)
        ), cur > 0.0 else { return }
        guard abs(cur - snapshotOutSampleRate) > 0.5 else { return }
        snapshotOutSampleRate = cur
        updateOutputAudibilityOnControlQueue()
        publishLatenciesOnControlQueue()
    }

    private func handleOutputStreamConfigChangedOnControlQueue(deviceID: AudioObjectID) {
        guard isCapturing && !isShuttingDown && coreHandle != nil && deviceID == realOutputDeviceID else { return }
        let curCh = queryStreamChannelCount(deviceID: deviceID, scope: kAudioObjectPropertyScopeOutput)
        guard curCh != snapshotOutOutputChannels else { return }
        snapshotOutOutputChannels = curCh
        updateOutputAudibilityOnControlQueue()
        publishLatenciesOnControlQueue()
    }

    private func handleOutputAliveChangedOnControlQueue(deviceID: AudioObjectID) {
        guard isCapturing && !isShuttingDown && coreHandle != nil && deviceID == realOutputDeviceID else { return }
        let alive = micReadProperty(
            deviceID,
            selector: kAudioDevicePropertyDeviceIsAlive,
            defaultValue: UInt32(1)
        ) ?? 1
        guard alive == 0 else { return }
        updateOutputAudibilityOnControlQueue()
        scheduleDebouncedFarTapRebuild()
    }

    private func handleFarAggSampleRateChangedOnControlQueue(deviceID: AudioObjectID) {
        guard isCapturing && !isShuttingDown && coreHandle != nil && deviceID == farAggregateID else { return }
        guard let cur = micReadProperty(
            deviceID,
            selector: kAudioDevicePropertyNominalSampleRate,
            defaultValue: Float64(0)
        ), cur > 0.0 else { return }
        guard abs(cur - snapshotFarAggSampleRate) > 0.5 else { return }
        scheduleDebouncedFarTapRebuild()
    }

    private func handleFarAggAliveChangedOnControlQueue(deviceID: AudioObjectID) {
        guard isCapturing && !isShuttingDown && coreHandle != nil && deviceID == farAggregateID else { return }
        let alive = micReadProperty(
            deviceID,
            selector: kAudioDevicePropertyDeviceIsAlive,
            defaultValue: UInt32(1)
        ) ?? 1
        guard alive == 0 else { return }
        scheduleDebouncedFarTapRebuild()
    }

    private func addHALListener(
        group: ListenerGroup,
        objectID: AudioObjectID,
        selector: AudioObjectPropertySelector,
        scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal,
        element: AudioObjectPropertyElement = kAudioObjectPropertyElementMain,
        onControlQueue handler: @escaping @Sendable () -> Void
    ) {
        var address = micMakePropertyAddress(selector, scope: scope, element: element)
        guard AudioObjectHasProperty(objectID, &address) else { return }

        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            guard let self else { return }
            self.controlQueue.async { [weak self] in
                guard let self, !self.isShuttingDown, self.coreHandle != nil else { return }
                handler()
            }
        }
        let status = AudioObjectAddPropertyListenerBlock(objectID, &address, listenerQueue, block)
        if status == noErr {
            let entry = RegisteredListener(objectID: objectID, address: address, block: block)
            switch group {
            case .near:
                registeredNearListeners.append(entry)
            case .farOutput:
                registeredFarOutputListeners.append(entry)
            }
        }
    }

    private func removeFarOutputListenersOnControlQueue() {
        for entry in registeredFarOutputListeners {
            var addr = entry.address
            _ = AudioObjectRemovePropertyListenerBlock(
                entry.objectID,
                &addr,
                listenerQueue,
                entry.block
            )
        }
        registeredFarOutputListeners.removeAll(keepingCapacity: true)
    }

    private func removeTopologyListenersOnControlQueue() {
        for entry in registeredNearListeners {
            var addr = entry.address
            _ = AudioObjectRemovePropertyListenerBlock(
                entry.objectID,
                &addr,
                listenerQueue,
                entry.block
            )
        }
        registeredNearListeners.removeAll(keepingCapacity: true)

        removeFarOutputListenersOnControlQueue()

        if let observer = wakeObserver {
            workspaceNotificationCenter.removeObserver(observer)
            wakeObserver = nil
        }
    }

    // MARK: - Device, Format & Real Hardware+Stream Latency Queries

    private func queryDefaultDevice(selector: AudioObjectPropertySelector) -> AudioObjectID {
        micReadProperty(
            AudioObjectID(kAudioObjectSystemObject),
            selector: selector,
            defaultValue: AudioObjectID(kAudioObjectUnknown)
        ) ?? AudioObjectID(kAudioObjectUnknown)
    }

    private func queryStreamChannelCount(
        deviceID: AudioObjectID,
        scope: AudioObjectPropertyScope
    ) -> Int {
        guard deviceID != kAudioObjectUnknown else { return 0 }
        var addr = micMakePropertyAddress(kAudioDevicePropertyStreamConfiguration, scope: scope)
        guard AudioObjectHasProperty(deviceID, &addr) else { return 0 }
        var dataSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(deviceID, &addr, 0, nil, &dataSize) == noErr,
              dataSize > 0
        else {
            return 0
        }
        let rawMem = UnsafeMutableRawPointer.allocate(
            byteCount: Int(dataSize),
            alignment: MemoryLayout<AudioBufferList>.alignment
        )
        defer { rawMem.deallocate() }
        var actualSize = dataSize
        guard AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &actualSize, rawMem) == noErr else {
            return 0
        }
        let ablPtr = rawMem.assumingMemoryBound(to: AudioBufferList.self)
        let bufList = UnsafeMutableAudioBufferListPointer(ablPtr)
        var total = 0
        for buf in bufList {
            total += Int(buf.mNumberChannels)
        }
        return total
    }

    private func queryActiveStream(
        deviceID: AudioObjectID,
        scope: AudioObjectPropertyScope
    ) -> AudioObjectID? {
        let streams: [AudioObjectID] = micReadPropertyArray(
            deviceID,
            selector: kAudioDevicePropertyStreams,
            scope: scope
        )
        guard !streams.isEmpty else { return nil }
        for streamID in streams {
            let active = micReadProperty(
                streamID,
                selector: kAudioStreamPropertyIsActive,
                scope: kAudioObjectPropertyScopeGlobal,
                defaultValue: UInt32(1)
            ) ?? 1
            if active != 0 {
                return streamID
            }
        }
        return streams[0]
    }

    private func queryInputVirtualFormat(deviceID: AudioObjectID) -> AudioStreamBasicDescription? {
        if let streamID = queryActiveStream(deviceID: deviceID, scope: kAudioObjectPropertyScopeInput),
           let asbd = micReadProperty(
               streamID,
               selector: kAudioStreamPropertyVirtualFormat,
               scope: kAudioObjectPropertyScopeGlobal,
               defaultValue: AudioStreamBasicDescription()
           )
        {
            return asbd
        }
        return micReadProperty(
            deviceID,
            selector: kAudioDevicePropertyStreamFormat,
            scope: kAudioObjectPropertyScopeInput,
            defaultValue: AudioStreamBasicDescription()
        )
    }

    /// Queries `(L_dev + L_stream + S_dev)` on a REAL physical audio device
    /// (never on the Tap-only aggregate) and converts frames to nanoseconds.
    private func queryTotalLatencyNs(
        deviceID: AudioObjectID,
        scope: AudioObjectPropertyScope
    ) -> UInt64 {
        guard deviceID != kAudioObjectUnknown else { return 0 }

        let sr = micReadProperty(
            deviceID,
            selector: kAudioDevicePropertyNominalSampleRate,
            scope: kAudioObjectPropertyScopeGlobal,
            defaultValue: Float64(0)
        ) ?? 0.0
        guard sr > 0.0 else { return 0 }

        let devLatency = micReadProperty(
            deviceID,
            selector: kAudioDevicePropertyLatency,
            scope: scope,
            defaultValue: UInt32(0)
        ) ?? 0

        let safetyOffset = micReadProperty(
            deviceID,
            selector: kAudioDevicePropertySafetyOffset,
            scope: scope,
            defaultValue: UInt32(0)
        ) ?? 0

        var streamLatency: UInt32 = 0
        if let activeStream = queryActiveStream(deviceID: deviceID, scope: scope) {
            streamLatency = micReadProperty(
                activeStream,
                selector: kAudioStreamPropertyLatency,
                scope: kAudioObjectPropertyScopeGlobal,
                defaultValue: UInt32(0)
            ) ?? 0
        }

        let totalFrames = UInt64(devLatency) + UInt64(streamLatency) + UInt64(safetyOffset)
        return UInt64((Double(totalFrames) * 1_000_000_000.0 / sr).rounded())
    }

    // MARK: - 500 ms 3-Condition Process Tap TCC Silent-Zero Detector

    private func startTCCSilentZeroMonitorOnControlQueue() {
        stopTCCSilentZeroMonitorOnControlQueue()
        let timer = DispatchSource.makeTimerSource(queue: controlQueue)
        timer.schedule(
            deadline: .now() + Self.tccPollInterval,
            repeating: Self.tccPollInterval,
            leeway: .milliseconds(50)
        )
        timer.setEventHandler { [weak self] in
            self?.pollTCCSilentZeroOnControlQueue()
        }
        tccPollTimer = timer
        timer.resume()
    }

    private func stopTCCSilentZeroMonitorOnControlQueue() {
        if let timer = tccPollTimer {
            timer.setEventHandler {}
            timer.cancel()
            tccPollTimer = nil
        }
    }

    private func pollTCCSilentZeroOnControlQueue() {
        guard isCapturing && !isShuttingDown, let handle = coreHandle else { return }

        // Bug #4: Keep the lock-free acoustic audibility gate fresh even if a driver
        // omits mute/volume/jack notifications.
        let outputAudible = isDefaultPhysicalOutputAudible()
        rtStats.pointee.farAcousticOutputAudible.store(outputAudible)

        let nowNs = AudioConvertHostTimeToNanos(AudioGetCurrentHostTime())
        let farCallbacks = rtStats.pointee.farCallbackCount.load()
        let farNonZero = rtStats.pointee.farNonZeroBlocks.load()
        let nearAboveNs = rtStats.pointee.nearLastAboveFloorNs.load()

        // Immediate auto-clear as soon as any non-zero far-end sample arrives.
        if farNonZero > lastObservedFarNonZeroBlocks {
            lastObservedFarNonZeroBlocks = farNonZero
            lastObservedFarCallbacks = farCallbacks
            silentZeroStartNs = 0
            if tapSilentZeroSuspected {
                tapSilentZeroSuspected = false
                stenel_audio_report_tcc(handle, currentMicStatus, 0, nil)
            }
            return
        }

        // Condition 1: At least one non-self process is actively running output AND
        //              the real default physical output device is an unmuted audible speaker.
        let cond1OtherOutputAudible = outputAudible && hasOtherProcessRunningOutput()

        // Condition 2: Tap reference stream is delivering callbacks and every sample
        //              has been exact 0.0 across this polling window.
        let cond2TapAllZero = (farAggregateID != kAudioObjectUnknown)
            && (farCallbacks > lastObservedFarCallbacks)
            && (farNonZero == lastObservedFarNonZeroBlocks)

        // Condition 3: Near-end physical microphone energy exceeded the noise floor
        //              during this same window (avoids false positives on silent streams).
        let cond3NearAboveFloor = (nearAboveNs > 0)
            && (nowNs >= nearAboveNs)
            && ((nowNs - nearAboveNs) <= Self.nearEnergyWindowNs)

        lastObservedFarCallbacks = farCallbacks

        if cond1OtherOutputAudible && cond2TapAllZero && cond3NearAboveFloor {
            if silentZeroStartNs == 0 {
                silentZeroStartNs = nowNs
            } else if nowNs >= silentZeroStartNs
                && (nowNs - silentZeroStartNs) >= Self.tccSilentZeroThresholdNs
                && !tapSilentZeroSuspected
            {
                tapSilentZeroSuspected = true
                let reason = "系统外放参考流持续全零，请检查系统设置「录屏与系统录音 → 仅系统录音」中 Stenel Helper 的授权"
                reason.withCString { reasonPtr in
                    stenel_audio_report_tcc(handle, currentMicStatus, 1, reasonPtr)
                }
                reportError(
                    code: "tcc_tap_silent_zero",
                    fatal: false,
                    message: reason
                )
            }
        } else {
            silentZeroStartNs = 0
        }
    }

    private func hasOtherProcessRunningOutput() -> Bool {
        let processes: [AudioObjectID] = micReadPropertyArray(
            AudioObjectID(kAudioObjectSystemObject),
            selector: kAudioHardwarePropertyProcessObjectList
        )
        guard !processes.isEmpty else { return false }

        let selfPID = getpid()
        for procID in processes {
            if let pid = micReadProperty(
                procID,
                selector: kAudioProcessPropertyPID,
                defaultValue: pid_t(-1)
            ), pid == selfPID {
                continue
            }
            if let bundleID = micReadCFStringProperty(procID, selector: kAudioProcessPropertyBundleID),
               bundleID == Self.selfBundleID
            {
                continue
            }
            let runningOutput = micReadProperty(
                procID,
                selector: kAudioProcessPropertyIsRunningOutput,
                defaultValue: UInt32(0)
            ) ?? 0
            if runningOutput != 0 {
                return true
            }
        }
        return false
    }

    /// Returns true if the output device cannot produce room acoustic echo into the mic
    /// (wired/wireless headphones, earpieces, or virtual loopback devices).
    private func isOutputDeviceNonAcoustic(_ outDev: AudioObjectID) -> Bool {
        if let transport = micReadProperty(
            outDev,
            selector: kAudioDevicePropertyTransportType,
            defaultValue: UInt32(kAudioDeviceTransportTypeUnknown)
        ), transport == kAudioDeviceTransportTypeVirtual {
            return true
        }

        if let dataSource = micReadProperty(
            outDev,
            selector: kAudioDevicePropertyDataSource,
            scope: kAudioObjectPropertyScopeOutput,
            defaultValue: UInt32(0)
        ), dataSource == kDataSourceHeadphonesFourCC {
            return true
        }

        let outStreams: [AudioObjectID] = micReadPropertyArray(
            outDev,
            selector: kAudioDevicePropertyStreams,
            scope: kAudioObjectPropertyScopeOutput
        )
        var anyKnownTerminalType = false
        for streamID in outStreams {
            let active = micReadProperty(
                streamID,
                selector: kAudioStreamPropertyIsActive,
                scope: kAudioObjectPropertyScopeGlobal,
                defaultValue: UInt32(1)
            ) ?? 1
            if active == 0 {
                continue
            }
            if let termType = micReadProperty(
                streamID,
                selector: kAudioStreamPropertyTerminalType,
                scope: kAudioObjectPropertyScopeGlobal,
                defaultValue: UInt32(kAudioStreamTerminalTypeUnknown)
            ), termType != kAudioStreamTerminalTypeUnknown {
                anyKnownTerminalType = true
                if termType == kAudioStreamTerminalTypeHeadphones
                    || termType == kAudioStreamTerminalTypeReceiverSpeaker
                {
                    return true
                }
            }
        }

        if !anyKnownTerminalType,
           let name = micReadCFStringProperty(outDev, selector: kAudioObjectPropertyName)?.lowercased()
        {
            if name.contains("headphone")
                || name.contains("headset")
                || name.contains("airpod")
                || name.contains("earpod")
                || name.contains("earbud")
                || name.contains("耳机")
            {
                return true
            }
        }

        return false
    }

    private func isDefaultPhysicalOutputAudible() -> Bool {
        let outDev = queryDefaultDevice(selector: kAudioHardwarePropertyDefaultOutputDevice)
        guard outDev != kAudioObjectUnknown else { return false }

        if isOutputDeviceNonAcoustic(outDev) {
            return false
        }

        if let mainMute = micReadProperty(
            outDev,
            selector: kAudioDevicePropertyMute,
            scope: kAudioObjectPropertyScopeOutput,
            element: kAudioObjectPropertyElementMain,
            defaultValue: UInt32(0)
        ) {
            if mainMute != 0 { return false }
        } else {
            let mute1 = micReadProperty(
                outDev,
                selector: kAudioDevicePropertyMute,
                scope: kAudioObjectPropertyScopeOutput,
                element: 1,
                defaultValue: UInt32(0)
            )
            let mute2 = micReadProperty(
                outDev,
                selector: kAudioDevicePropertyMute,
                scope: kAudioObjectPropertyScopeOutput,
                element: 2,
                defaultValue: UInt32(0)
            )
            if let m1 = mute1, let m2 = mute2, m1 != 0 && m2 != 0 {
                return false
            } else if let m1 = mute1, mute2 == nil, m1 != 0 {
                return false
            }
        }

        if let virtualMain = micReadProperty(
            outDev,
            selector: kAudioHardwareServiceDeviceProperty_VirtualMainVolume,
            scope: kAudioObjectPropertyScopeOutput,
            element: kAudioObjectPropertyElementMain,
            defaultValue: Float32(0)
        ) {
            return virtualMain > kMinAudibleOutputVolume
        }
        if let mainVol = micReadProperty(
            outDev,
            selector: kAudioDevicePropertyVolumeScalar,
            scope: kAudioObjectPropertyScopeOutput,
            element: kAudioObjectPropertyElementMain,
            defaultValue: Float32(0)
        ) {
            return mainVol > kMinAudibleOutputVolume
        }
        let vol1 = micReadProperty(
            outDev,
            selector: kAudioDevicePropertyVolumeScalar,
            scope: kAudioObjectPropertyScopeOutput,
            element: 1,
            defaultValue: Float32(0)
        )
        let vol2 = micReadProperty(
            outDev,
            selector: kAudioDevicePropertyVolumeScalar,
            scope: kAudioObjectPropertyScopeOutput,
            element: 2,
            defaultValue: Float32(0)
        )
        if let v1 = vol1, let v2 = vol2 {
            return max(v1, v2) > kMinAudibleOutputVolume
        } else if let v1 = vol1 {
            return v1 > kMinAudibleOutputVolume
        } else if let v2 = vol2 {
            return v2 > kMinAudibleOutputVolume
        }

        return true
    }

    // MARK: - Error Forwarding Helper

    private func reportError(code: String, fatal: Bool, message: String) {
        guard !isShuttingDown, let handle = coreHandle else { return }
        let fatalFlag: Int32 = fatal ? 1 : 0
        code.withCString { codePtr in
            message.withCString { msgPtr in
                stenel_audio_report_error(handle, codePtr, fatalFlag, msgPtr)
            }
        }
    }
}

// MARK: - StenelAudioCoordinator (Mode Mutual Exclusion & Lazy Bridge Lifecycle)

/// Single coordinator passed as `swift_ctx` to Rust `stenel_core_start_ipc`.
/// Enforces:
///   - Lazy instantiation of `MicCaptureBridge` so pure audio-tap mode NEVER touches
///     any microphone or `AVCaptureDevice` API;
///   - Synchronous mode teardown on hot switch (`mic <-> audio-tap`) within the 60 s window;
///   - Non-blocking dispatch from Rust Tokio threads via `nonisolated` free-function trampolines;
///   - `@MainActor` dispatch for `request_process_exit`.
final class StenelAudioCoordinator: @unchecked Sendable {
    private enum ActiveMode {
        case none
        case mic
        case audioTap
    }

    private let coordinatorQueue = DispatchQueue(
        label: "com.dragonshock.stenel.helper.coordinator",
        qos: .userInitiated
    )

    private var coreHandle: OpaquePointer?
    private let workspaceNotificationCenter: NotificationCenter
    private var isShuttingDown = false
    private var activeMode: ActiveMode = .none

    // Lazily created on demand so cold-start audio-tap never touches microphone HAL / AVFoundation.
    private var micBridge: MicCaptureBridge?
    private var audioTapBridge: AudioTapBridge?

    private var onRequestProcessExit: (@MainActor @Sendable (UInt32) -> Void)?

    @MainActor
    init(coreHandle: OpaquePointer) {
        self.coreHandle = coreHandle
        self.workspaceNotificationCenter = NSWorkspace.shared.notificationCenter
    }

    /// Must be wired BEFORE `stenel_core_start_ipc` (ADV-07).
    func setRequestExitHandler(_ handler: @escaping @MainActor @Sendable (UInt32) -> Void) {
        coordinatorQueue.sync {
            onRequestProcessExit = handler
        }
    }

    func requestStartMicCapture() {
        coordinatorQueue.async { [weak self] in
            guard let self, !self.isShuttingDown, let handle = self.coreHandle else { return }
            if self.activeMode == .audioTap {
                self.audioTapBridge?.stopForModeSwitchSynchronously()
            }
            self.activeMode = .mic
            let bridge: MicCaptureBridge
            if let existing = self.micBridge {
                bridge = existing
            } else {
                let created = MicCaptureBridge(
                    coreHandle: handle,
                    workspaceNotificationCenter: self.workspaceNotificationCenter
                )
                self.micBridge = created
                bridge = created
            }
            bridge.requestStartCapture()
        }
    }

    func requestStartAudioCapture(targetMode: UInt32, targetFilterJSON: String?) {
        coordinatorQueue.async { [weak self] in
            guard let self, !self.isShuttingDown, let handle = self.coreHandle else { return }
            // ADV-06: synchronously tear down all microphone HAL listeners before entering audio-tap mode.
            if self.activeMode == .mic || self.micBridge != nil {
                self.micBridge?.stopForModeSwitchSynchronously()
            }
            self.activeMode = .audioTap
            let bridge = self.ensureAudioTapBridgeOnQueue(handle: handle)
            bridge.requestStartCapture(targetMode: targetMode, targetFilterJSON: targetFilterJSON)
        }
    }

    func requestUpdateAudioTargets(targetMode: UInt32, targetFilterJSON: String?) {
        coordinatorQueue.async { [weak self] in
            guard let self, !self.isShuttingDown, let handle = self.coreHandle else { return }
            let bridge = self.ensureAudioTapBridgeOnQueue(handle: handle)
            bridge.requestUpdateTargets(targetMode: targetMode, targetFilterJSON: targetFilterJSON)
        }
    }

    func requestStopCapture() {
        coordinatorQueue.async { [weak self] in
            guard let self else { return }
            switch self.activeMode {
            case .mic:
                self.micBridge?.requestStopCapture()
            case .audioTap:
                self.audioTapBridge?.requestStopCapture()
            case .none:
                self.micBridge?.requestStopCapture()
                self.audioTapBridge?.requestStopCapture()
            }
            self.activeMode = .none
        }
    }

    func requestListAudioProcesses() {
        coordinatorQueue.async { [weak self] in
            guard let self, !self.isShuttingDown, let handle = self.coreHandle else { return }
            let bridge = self.ensureAudioTapBridgeOnQueue(handle: handle)
            bridge.requestListAudioProcesses()
        }
    }

    func requestProcessExit(reasonCode: UInt32) {
        coordinatorQueue.async { [weak self] in
            guard let self, let handler = self.onRequestProcessExit else { return }
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    handler(reasonCode)
                }
            }
        }
    }

    /// Step 1 of ordered shutdown: prevent new captures and detach `coreHandle` inside queues.
    func beginShutdown() {
        coordinatorQueue.sync {
            isShuttingDown = true
            coreHandle = nil
            activeMode = .none
            micBridge?.beginShutdown()
            audioTapBridge?.beginShutdown()
        }
    }

    /// Step 3 of ordered shutdown: synchronously stop all Core Audio IOProcs, remove all HAL
    /// listeners, destroy Tap/aggregate devices, and release App Nap assertions.
    func stopCaptureSynchronously() {
        coordinatorQueue.sync {
            isShuttingDown = true
            activeMode = .none
            micBridge?.stopCaptureSynchronously()
            audioTapBridge?.stopCaptureSynchronously()
            coreHandle = nil
        }
    }

    private func ensureAudioTapBridgeOnQueue(handle: OpaquePointer) -> AudioTapBridge {
        if let existing = audioTapBridge {
            return existing
        }
        let created = AudioTapBridge(coreHandle: handle)
        audioTapBridge = created
        return created
    }
}

// MARK: - Non-Isolated C ABI Control Trampolines (Safe Under Swift 6 From Rust Tokio Threads)

/// All 6 C ABI control callbacks are explicit `nonisolated` top-level free functions in a
/// dedicated bridge file (NEVER top-level closures in `main.swift`), preventing Swift 6 from
/// attaching an implicit `@MainActor` executor check (`dispatch_assert_queue(main)`) that
/// would trap when invoked from Rust Tokio worker threads.

nonisolated func stenelStartMicCaptureTrampoline(_ swiftCtx: UnsafeMutableRawPointer?) {
    guard let swiftCtx else { return }
    let coordinator = Unmanaged<StenelAudioCoordinator>.fromOpaque(swiftCtx).takeUnretainedValue()
    coordinator.requestStartMicCapture()
}

nonisolated func stenelStartAudioCaptureTrampoline(
    _ swiftCtx: UnsafeMutableRawPointer?,
    _ targetMode: UInt32,
    _ targetFilterUtf8: UnsafePointer<CChar>?
) {
    guard let swiftCtx else { return }
    let filterCopy = targetFilterUtf8.map { String(cString: $0) }
    let coordinator = Unmanaged<StenelAudioCoordinator>.fromOpaque(swiftCtx).takeUnretainedValue()
    coordinator.requestStartAudioCapture(targetMode: targetMode, targetFilterJSON: filterCopy)
}

nonisolated func stenelUpdateAudioTargetsTrampoline(
    _ swiftCtx: UnsafeMutableRawPointer?,
    _ targetMode: UInt32,
    _ targetFilterUtf8: UnsafePointer<CChar>?
) {
    guard let swiftCtx else { return }
    let filterCopy = targetFilterUtf8.map { String(cString: $0) }
    let coordinator = Unmanaged<StenelAudioCoordinator>.fromOpaque(swiftCtx).takeUnretainedValue()
    coordinator.requestUpdateAudioTargets(targetMode: targetMode, targetFilterJSON: filterCopy)
}

nonisolated func stenelStopCaptureTrampoline(_ swiftCtx: UnsafeMutableRawPointer?) {
    guard let swiftCtx else { return }
    let coordinator = Unmanaged<StenelAudioCoordinator>.fromOpaque(swiftCtx).takeUnretainedValue()
    coordinator.requestStopCapture()
}

nonisolated func stenelListAudioProcessesTrampoline(_ swiftCtx: UnsafeMutableRawPointer?) {
    guard let swiftCtx else { return }
    let coordinator = Unmanaged<StenelAudioCoordinator>.fromOpaque(swiftCtx).takeUnretainedValue()
    coordinator.requestListAudioProcesses()
}

nonisolated func stenelRequestProcessExitTrampoline(
    _ swiftCtx: UnsafeMutableRawPointer?,
    _ reasonCode: UInt32
) {
    guard let swiftCtx else { return }
    let coordinator = Unmanaged<StenelAudioCoordinator>.fromOpaque(swiftCtx).takeUnretainedValue()
    coordinator.requestProcessExit(reasonCode: reasonCode)
}
