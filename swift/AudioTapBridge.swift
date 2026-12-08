import AppKit
import AudioToolbox
import CoreAudio
import Darwin
import Dispatch
import Foundation
import Synchronization

// NOTE: AudioTapBridge is strictly Tap-Only (system/host audio capture)
// and intentionally touches zero microphone capture frameworks or input devices.

// MARK: - Hard Real-Time Constants & Lock-Free Primitives (macOS 14.2+)

/// Fixed per-channel scratch capacity (4096 floats * 2 planes = 32 KB), allocated once off RT thread.
private let kVoiceRTScratchFrameCapacity: Int = 4096

/// Maximum accepted skew between `inInputTime.mHostTime` and `inNow.mHostTime` (±500 ms).
private let kVoiceMaxTimestampSkewNs: UInt64 = 500_000_000

/// FourCC `'nope'` (`kAudioHardwareUnsupportedOperationError` = 1852797029) observed on some
/// topologies when starting a pure tap-only aggregate without a main output sub-device.
private let kAudioHardwareNopeStatus: OSStatus = 1_852_797_029

/// Zero-ARC, lock-free atomic UInt64 storage compatible with macOS 14.2+ (uses Swift
/// `Synchronization.Atomic<UInt64>` on macOS 15.0+ and naturally-atomic aligned arm64
/// single-writer pointer access on macOS 14.2–14.x).
private struct AudioTapRTAtomicUInt64 {
    let rawPtr: UnsafeMutableRawPointer
    let useSwiftAtomic: Bool

    static func allocate(initial: UInt64 = 0) -> AudioTapRTAtomicUInt64 {
        if #available(macOS 15.0, *) {
            let ptr = UnsafeMutablePointer<Atomic<UInt64>>.allocate(capacity: 1)
            ptr.initialize(to: Atomic<UInt64>(initial))
            return AudioTapRTAtomicUInt64(rawPtr: UnsafeMutableRawPointer(ptr), useSwiftAtomic: true)
        } else {
            let ptr = UnsafeMutablePointer<UInt64>.allocate(capacity: 1)
            ptr.initialize(to: initial)
            return AudioTapRTAtomicUInt64(rawPtr: UnsafeMutableRawPointer(ptr), useSwiftAtomic: false)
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

/// Trivial value-type PCM encoding classification computed once off the RT thread.
private enum AudioTapSampleEncoding: UInt8 {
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
        -> (encoding: AudioTapSampleEncoding, bytesPerSample: Int, isNonInterleaved: Bool, channels: Int)?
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

/// Lock-free atomic telemetry shared between the RT `IOProc` and `controlQueue`.
/// Pure value-type storage: zero ARC, zero locks, allocated once for the lifetime of `AudioTapBridge`.
private struct TapRTStats {
    let callbackCount: AudioTapRTAtomicUInt64
    let nonZeroBlocks: AudioTapRTAtomicUInt64
    let totalFrames: AudioTapRTAtomicUInt64

    static func allocate() -> UnsafeMutablePointer<TapRTStats> {
        let ptr = UnsafeMutablePointer<TapRTStats>.allocate(capacity: 1)
        ptr.initialize(
            to: TapRTStats(
                callbackCount: AudioTapRTAtomicUInt64.allocate(initial: 0),
                nonZeroBlocks: AudioTapRTAtomicUInt64.allocate(initial: 0),
                totalFrames: AudioTapRTAtomicUInt64.allocate(initial: 0)
            )
        )
        return ptr
    }

    static func deallocate(_ ptr: UnsafeMutablePointer<TapRTStats>) {
        ptr.pointee.callbackCount.deallocate()
        ptr.pointee.nonZeroBlocks.deallocate()
        ptr.pointee.totalFrames.deallocate()
        ptr.deinitialize(count: 1)
        ptr.deallocate()
    }

    nonisolated func reset() {
        callbackCount.store(0)
        nonZeroBlocks.store(0)
        totalFrames.store(0)
    }
}

/// Immutable per-generation C-compatible context passed to the Process Tap `IOProc`.
/// Strictly trivial value types and raw pointers: zero ARC, zero locks, zero heap allocations.
private struct TapIoContext {
    let coreHandle: OpaquePointer
    let stats: UnsafeMutablePointer<TapRTStats>
    let leftScratch: UnsafeMutablePointer<Float>
    let rightScratch: UnsafeMutablePointer<Float>
    let scratchCapacity: Int
    let buffersByteOffset: Int
    let sampleRate: UInt32
    let generation: UInt32
    let encoding: AudioTapSampleEncoding
    let bytesPerSample: Int
    let timebaseNumer: UInt32
    let timebaseDenom: UInt32
}

// MARK: - Hard Real-Time Helpers (Zero Allocation / Zero Lock / Zero ARC / Zero Syscall)

@inline(__always)
private nonisolated func audioTapClampUnit(_ v: Float) -> Float {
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
private nonisolated func audioTapHostTicksToNanos(_ ticks: UInt64, numer: UInt32, denom: UInt32) -> UInt64 {
    if numer == denom || denom == 0 {
        return ticks
    }
    let full = ticks.multipliedFullWidth(by: UInt64(numer))
    let d = UInt64(denom)
    if full.high < d {
        return d.dividingFullWidth(full).quotient
    }
    return (ticks / d) &* UInt64(numer)
}

@inline(__always)
private nonisolated func audioTapExtractTimestamp(
    inputTime: UnsafePointer<AudioTimeStamp>,
    nowTime: UnsafePointer<AudioTimeStamp>,
    numer: UInt32,
    denom: UInt32
) -> (hostTimeNs: UInt64, sampleTime: Double) {
    let nowTicks: UInt64
    if nowTime.pointee.mFlags.contains(.hostTimeValid) && nowTime.pointee.mHostTime > 0 {
        nowTicks = nowTime.pointee.mHostTime
    } else {
        nowTicks = mach_absolute_time()
    }
    let nowHostNs = audioTapHostTicksToNanos(nowTicks, numer: numer, denom: denom)

    let inFlags = inputTime.pointee.mFlags
    let hostTimeNs: UInt64
    if inFlags.contains(.hostTimeValid) && inputTime.pointee.mHostTime > 0 {
        let inHostNs = audioTapHostTicksToNanos(inputTime.pointee.mHostTime, numer: numer, denom: denom)
        let skewNs = (inHostNs >= nowHostNs) ? (inHostNs - nowHostNs) : (nowHostNs - inHostNs)
        hostTimeNs = (skewNs <= kVoiceMaxTimestampSkewNs) ? inHostNs : nowHostNs
    } else {
        hostTimeNs = nowHostNs
    }

    // Per C ABI: pass IEEE-754 NaN when `kAudioTimeStampSampleTimeValid` is absent or non-finite.
    let sampleTime: Double
    if inFlags.contains(.sampleTimeValid) && inputTime.pointee.mSampleTime.isFinite {
        sampleTime = Double(inputTime.pointee.mSampleTime)
    } else {
        sampleTime = Double.nan
    }

    return (hostTimeNs, sampleTime)
}

@inline(__always)
private nonisolated func audioTapDecodeSample(
    _ base: UnsafeRawPointer,
    byteOffset: Int,
    encoding: AudioTapSampleEncoding
) -> Float {
    switch encoding {
    case .float32LE:
        return audioTapClampUnit(base.loadUnaligned(fromByteOffset: byteOffset, as: Float.self))
    case .float32BE:
        let bits = UInt32(bigEndian: base.loadUnaligned(fromByteOffset: byteOffset, as: UInt32.self))
        return audioTapClampUnit(Float(bitPattern: bits))
    case .float64LE:
        return audioTapClampUnit(Float(base.loadUnaligned(fromByteOffset: byteOffset, as: Double.self)))
    case .float64BE:
        let bits = UInt64(bigEndian: base.loadUnaligned(fromByteOffset: byteOffset, as: UInt64.self))
        return audioTapClampUnit(Float(Double(bitPattern: bits)))
    case .int16LE:
        let v = base.loadUnaligned(fromByteOffset: byteOffset, as: Int16.self)
        return Float(v) * (1.0 / 32_768.0)
    case .int16BE:
        let v = Int16(bigEndian: base.loadUnaligned(fromByteOffset: byteOffset, as: Int16.self))
        return Float(v) * (1.0 / 32_768.0)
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

@inline(__always)
private nonisolated func audioTapRawAudioBuffers(
    _ list: UnsafePointer<AudioBufferList>,
    buffersByteOffset: Int
) -> (UnsafePointer<AudioBuffer>, Int) {
    let count = Int(list.pointee.mNumberBuffers)
    let ptr = UnsafeRawPointer(list)
        .advanced(by: buffersByteOffset)
        .assumingMemoryBound(to: AudioBuffer.self)
    return (ptr, count)
}

// MARK: - Hard Real-Time nonisolated Tap-Only HAL IOProc

/// Zero-allocation, zero-lock, zero-ARC Core Audio HAL IOProc for Tap-Only digital audio capture.
/// Never gates on speaker mute or headphones: full-scale digital PCM always reaches Rust DSP.
private nonisolated func audioTapIOProc(
    _ inDevice: AudioObjectID,
    _ inNow: UnsafePointer<AudioTimeStamp>,
    _ inInputData: UnsafePointer<AudioBufferList>,
    _ inInputTime: UnsafePointer<AudioTimeStamp>,
    _ outOutputData: UnsafeMutablePointer<AudioBufferList>,
    _ inOutputTime: UnsafePointer<AudioTimeStamp>,
    _ inClientData: UnsafeMutableRawPointer?
) -> OSStatus {
    guard let clientData = inClientData else { return noErr }
    let ctx = clientData.assumingMemoryBound(to: TapIoContext.self).pointee

    let (buffers, bufCount) = audioTapRawAudioBuffers(inInputData, buffersByteOffset: ctx.buffersByteOffset)
    guard bufCount > 0 else { return noErr }

    let bps = ctx.bytesPerSample
    guard bps > 0 else { return noErr }

    let buf0 = buffers[0]
    guard let raw0 = buf0.mData else { return noErr }
    let ch0 = max(1, Int(buf0.mNumberChannels))
    let stride0 = ch0 * bps
    var totalFrames = Int(buf0.mDataByteSize) / stride0

    let isPlanarMulti = (bufCount >= 2 && ch0 == 1)
    if isPlanarMulti {
        var idx = 1
        while idx < bufCount {
            let b = buffers[idx]
            guard b.mData != nil else { return noErr }
            let ch = max(1, Int(b.mNumberChannels))
            let avail = Int(b.mDataByteSize) / (ch * bps)
            if avail < totalFrames {
                totalFrames = avail
            }
            idx += 1
        }
    }
    guard totalFrames > 0 else { return noErr }

    let (baseHostNs, baseSampleTime) = audioTapExtractTimestamp(
        inputTime: inInputTime,
        nowTime: inNow,
        numer: ctx.timebaseNumer,
        denom: ctx.timebaseDenom
    )

    let left = ctx.leftScratch
    let right = ctx.rightScratch
    let capacity = ctx.scratchCapacity
    let enc = ctx.encoding
    let srDouble = Double(max(1, ctx.sampleRate))

    var blockHasNonZero = false
    var frameOffset = 0

    while frameOffset < totalFrames {
        let chunkFrames = min(totalFrames - frameOffset, capacity)
        var rightOutPtr: UnsafePointer<Float>? = UnsafePointer(right)

        if isPlanarMulti {
            let src0 = UnsafeRawPointer(raw0)
            let src1 = UnsafeRawPointer(buffers[1].mData!)
            if bufCount == 6,
               let raw2 = buffers[2].mData,
               let raw4 = buffers[4].mData,
               let raw5 = buffers[5].mData
            {
                // ITU-R BS.775 5.1 planar (L, R, C, LFE, Ls, Rs): discard LFE, center-boosted dual plane.
                let srcC = UnsafeRawPointer(raw2)
                let srcLs = UnsafeRawPointer(raw4)
                let srcRs = UnsafeRawPointer(raw5)
                let baseByte = frameOffset * bps
                for i in 0..<chunkFrames {
                    let off = baseByte + i * bps
                    let l = audioTapDecodeSample(src0, byteOffset: off, encoding: enc)
                    let r = audioTapDecodeSample(src1, byteOffset: off, encoding: enc)
                    let c = audioTapDecodeSample(srcC, byteOffset: off, encoding: enc)
                    let ls = audioTapDecodeSample(srcLs, byteOffset: off, encoding: enc)
                    let rs = audioTapDecodeSample(srcRs, byteOffset: off, encoding: enc)
                    let lOut = audioTapClampUnit(0.60 * c + 0.50 * l + 0.16 * ls)
                    let rOut = audioTapClampUnit(0.60 * c + 0.50 * r + 0.16 * rs)
                    left[i] = lOut
                    right[i] = rOut
                    if lOut != 0.0 || rOut != 0.0 { blockHasNonZero = true }
                }
            } else if bufCount >= 8,
                      let raw2 = buffers[2].mData,
                      let raw4 = buffers[4].mData,
                      let raw5 = buffers[5].mData,
                      let raw6 = buffers[6].mData,
                      let raw7 = buffers[7].mData
            {
                // 7.1 planar (L, R, C, LFE, Ls, Rs, Lb, Rb): discard LFE, preserve exact surround weight.
                let srcC = UnsafeRawPointer(raw2)
                let srcLs = UnsafeRawPointer(raw4)
                let srcRs = UnsafeRawPointer(raw5)
                let srcLb = UnsafeRawPointer(raw6)
                let srcRb = UnsafeRawPointer(raw7)
                let baseByte = frameOffset * bps
                for i in 0..<chunkFrames {
                    let off = baseByte + i * bps
                    let l = audioTapDecodeSample(src0, byteOffset: off, encoding: enc)
                    let r = audioTapDecodeSample(src1, byteOffset: off, encoding: enc)
                    let c = audioTapDecodeSample(srcC, byteOffset: off, encoding: enc)
                    let ls = audioTapDecodeSample(srcLs, byteOffset: off, encoding: enc)
                    let rs = audioTapDecodeSample(srcRs, byteOffset: off, encoding: enc)
                    let lb = audioTapDecodeSample(srcLb, byteOffset: off, encoding: enc)
                    let rb = audioTapDecodeSample(srcRb, byteOffset: off, encoding: enc)
                    let lOut = audioTapClampUnit(0.60 * c + 0.50 * l + 0.08 * (ls + lb))
                    let rOut = audioTapClampUnit(0.60 * c + 0.50 * r + 0.08 * (rs + rb))
                    left[i] = lOut
                    right[i] = rOut
                    if lOut != 0.0 || rOut != 0.0 { blockHasNonZero = true }
                }
            } else if bufCount == 2 && enc == .float32LE {
                let baseByte = frameOffset * 4
                for i in 0..<chunkFrames {
                    let off = baseByte + i * 4
                    let l = audioTapClampUnit(src0.loadUnaligned(fromByteOffset: off, as: Float.self))
                    let r = audioTapClampUnit(src1.loadUnaligned(fromByteOffset: off, as: Float.self))
                    left[i] = l
                    right[i] = r
                    if l != 0.0 || r != 0.0 { blockHasNonZero = true }
                }
            } else {
                let rawC = (bufCount >= 3) ? buffers[2].mData : nil
                let baseByte = frameOffset * bps
                for i in 0..<chunkFrames {
                    let off = baseByte + i * bps
                    let l = audioTapDecodeSample(src0, byteOffset: off, encoding: enc)
                    let r = audioTapDecodeSample(src1, byteOffset: off, encoding: enc)
                    if let rawCPtr = rawC {
                        let c = audioTapDecodeSample(UnsafeRawPointer(rawCPtr), byteOffset: off, encoding: enc)
                        let lOut = audioTapClampUnit(0.60 * c + 0.50 * l)
                        let rOut = audioTapClampUnit(0.60 * c + 0.50 * r)
                        left[i] = lOut
                        right[i] = rOut
                        if lOut != 0.0 || rOut != 0.0 { blockHasNonZero = true }
                    } else {
                        left[i] = l
                        right[i] = r
                        if l != 0.0 || r != 0.0 { blockHasNonZero = true }
                    }
                }
            }
        } else if ch0 >= 2 {
            let src0 = UnsafeRawPointer(raw0)
            if ch0 == 2 && enc == .float32LE {
                let baseByte = frameOffset * 8
                for i in 0..<chunkFrames {
                    let off = baseByte + i * 8
                    let l = audioTapClampUnit(src0.loadUnaligned(fromByteOffset: off, as: Float.self))
                    let r = audioTapClampUnit(src0.loadUnaligned(fromByteOffset: off + 4, as: Float.self))
                    left[i] = l
                    right[i] = r
                    if l != 0.0 || r != 0.0 { blockHasNonZero = true }
                }
            } else if ch0 == 6 {
                // ITU-R BS.775 5.1 interleaved (L, R, C, LFE, Ls, Rs).
                var rowByte = frameOffset * stride0
                for i in 0..<chunkFrames {
                    let l = audioTapDecodeSample(src0, byteOffset: rowByte, encoding: enc)
                    let r = audioTapDecodeSample(src0, byteOffset: rowByte + bps, encoding: enc)
                    let c = audioTapDecodeSample(src0, byteOffset: rowByte + 2 * bps, encoding: enc)
                    let ls = audioTapDecodeSample(src0, byteOffset: rowByte + 4 * bps, encoding: enc)
                    let rs = audioTapDecodeSample(src0, byteOffset: rowByte + 5 * bps, encoding: enc)
                    let lOut = audioTapClampUnit(0.60 * c + 0.50 * l + 0.16 * ls)
                    let rOut = audioTapClampUnit(0.60 * c + 0.50 * r + 0.16 * rs)
                    left[i] = lOut
                    right[i] = rOut
                    if lOut != 0.0 || rOut != 0.0 { blockHasNonZero = true }
                    rowByte += stride0
                }
            } else if ch0 >= 8 {
                // 7.1 interleaved (L, R, C, LFE, Ls, Rs, Lb, Rb).
                var rowByte = frameOffset * stride0
                for i in 0..<chunkFrames {
                    let l = audioTapDecodeSample(src0, byteOffset: rowByte, encoding: enc)
                    let r = audioTapDecodeSample(src0, byteOffset: rowByte + bps, encoding: enc)
                    let c = audioTapDecodeSample(src0, byteOffset: rowByte + 2 * bps, encoding: enc)
                    let ls = audioTapDecodeSample(src0, byteOffset: rowByte + 4 * bps, encoding: enc)
                    let rs = audioTapDecodeSample(src0, byteOffset: rowByte + 5 * bps, encoding: enc)
                    let lb = audioTapDecodeSample(src0, byteOffset: rowByte + 6 * bps, encoding: enc)
                    let rb = audioTapDecodeSample(src0, byteOffset: rowByte + 7 * bps, encoding: enc)
                    let lOut = audioTapClampUnit(0.60 * c + 0.50 * l + 0.08 * (ls + lb))
                    let rOut = audioTapClampUnit(0.60 * c + 0.50 * r + 0.08 * (rs + rb))
                    left[i] = lOut
                    right[i] = rOut
                    if lOut != 0.0 || rOut != 0.0 { blockHasNonZero = true }
                    rowByte += stride0
                }
            } else {
                var rowByte = frameOffset * stride0
                for i in 0..<chunkFrames {
                    let l = audioTapDecodeSample(src0, byteOffset: rowByte, encoding: enc)
                    let r = audioTapDecodeSample(src0, byteOffset: rowByte + bps, encoding: enc)
                    if ch0 >= 3 {
                        let c = audioTapDecodeSample(src0, byteOffset: rowByte + 2 * bps, encoding: enc)
                        let lOut = audioTapClampUnit(0.60 * c + 0.50 * l)
                        let rOut = audioTapClampUnit(0.60 * c + 0.50 * r)
                        left[i] = lOut
                        right[i] = rOut
                        if lOut != 0.0 || rOut != 0.0 { blockHasNonZero = true }
                    } else {
                        left[i] = l
                        right[i] = r
                        if l != 0.0 || r != 0.0 { blockHasNonZero = true }
                    }
                    rowByte += stride0
                }
            }
        } else {
            // Mono tap: unpack into `leftScratch` and pass NULL for `right_samples` per C ABI.
            let src0 = UnsafeRawPointer(raw0)
            if enc == .float32LE {
                let baseByte = frameOffset * 4
                for i in 0..<chunkFrames {
                    let s = audioTapClampUnit(src0.loadUnaligned(fromByteOffset: baseByte + i * 4, as: Float.self))
                    left[i] = s
                    if s != 0.0 { blockHasNonZero = true }
                }
            } else {
                let baseByte = frameOffset * bps
                for i in 0..<chunkFrames {
                    let s = audioTapDecodeSample(src0, byteOffset: baseByte + i * bps, encoding: enc)
                    left[i] = s
                    if s != 0.0 { blockHasNonZero = true }
                }
            }
            rightOutPtr = nil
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

        stenel_audio_push_system_audio(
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

    ctx.stats.pointee.callbackCount.wrappingAdd(1)
    ctx.stats.pointee.totalFrames.wrappingAdd(UInt64(totalFrames))
    if blockHasNonZero {
        ctx.stats.pointee.nonZeroBlocks.wrappingAdd(1)
    }

    return noErr
}

// MARK: - Target Filter & Process Tree Models

private enum CaptureTargetSpec: Equatable, Sendable {
    case globalExcludeSelf
    case bundleIDs([String])
    case pids([pid_t])

    var isWhitelist: Bool {
        switch self {
        case .globalExcludeSelf:
            return false
        case .bundleIDs, .pids:
            return true
        }
    }

    static func parse(mode: UInt32, filterJSON: String?) -> CaptureTargetSpec {
        switch mode {
        case UInt32(STENEL_TARGET_BUNDLE_IDS):
            let ids = parseStringArrayJSON(filterJSON)
            return .bundleIDs(ids)
        case UInt32(STENEL_TARGET_PIDS):
            let pids = parsePIDArrayJSON(filterJSON)
            return .pids(pids)
        default:
            return .globalExcludeSelf
        }
    }

    private static func parseStringArrayJSON(_ json: String?) -> [String] {
        guard let json, !json.isEmpty, let data = json.data(using: .utf8) else { return [] }
        guard let raw = try? JSONSerialization.jsonObject(with: data) as? [Any] else { return [] }
        var seen = Set<String>()
        var result: [String] = []
        for item in raw {
            if let s = item as? String {
                let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty && seen.insert(trimmed).inserted {
                    result.append(trimmed)
                }
            }
        }
        return result
    }

    private static func parsePIDArrayJSON(_ json: String?) -> [pid_t] {
        guard let json, !json.isEmpty, let data = json.data(using: .utf8) else { return [] }
        guard let raw = try? JSONSerialization.jsonObject(with: data) as? [Any] else { return [] }
        var seen = Set<pid_t>()
        var result: [pid_t] = []
        for item in raw {
            if let n = item as? NSNumber {
                let p = pid_t(n.int32Value)
                if p > 0 && seen.insert(p).inserted {
                    result.append(p)
                }
            }
        }
        return result
    }
}

private struct RawAudioProcess {
    let objectID: AudioObjectID
    let pid: pid_t
    let bundleID: String?
    let executable: String?
    let isRunningOutput: Bool
}

// MARK: - Optional Dynamic Lookup for macOS Responsible Process Attribution

private typealias ResponsibilityFn = @convention(c) (pid_t) -> pid_t

private let responsiblePIDFunction: ResponsibilityFn? = {
    guard let sym = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "responsibility_get_pid_responsible_for_pid") else {
        return nil
    }
    return unsafeBitCast(sym, to: ResponsibilityFn.self)
}()

// MARK: - AudioTapBridge (Tap-Only Single-Source Capture Shell, Zero Microphone API)

final class AudioTapBridge: @unchecked Sendable {
    static let selfBundleID: String =
        Bundle.main.bundleIdentifier ?? "com.dragonshock.stenel.helper"

    /// Serial control queue owning all Core Audio object creation, property updates,
    /// listeners, timers, App Nap activity token, and teardown. Never blocks HAL or Rust threads.
    private let controlQueue = DispatchQueue(
        label: "com.dragonshock.stenel.helper.audio-tap-control",
        qos: .userInitiated
    )

    private var coreHandle: OpaquePointer?
    private let rtStats: UnsafeMutablePointer<TapRTStats>
    private let timebaseNumer: UInt32
    private let timebaseDenom: UInt32

    // Lifecycle & capture state (exclusively mutated on `controlQueue`)
    private var shuttingDown = false
    private var capturing = false
    private var currentTarget: CaptureTargetSpec = .globalExcludeSelf
    private var activeMatchedObjectIDs: [AudioObjectID] = []
    private var waitingForTarget = false
    private var generation: UInt32 = 0

    // Active Core Audio Process Tap & Tap-only private aggregate objects
    private var tapID: AudioObjectID = kAudioObjectUnknown
    private var currentTapUUID: UUID?
    private var aggregateID: AudioObjectID = kAudioObjectUnknown
    private var ioProcID: AudioDeviceIOProcID?
    private var tapContext: UnsafeMutablePointer<TapIoContext>?
    private var usingMainOutputSubDeviceFallback = false

    // Active property listener tokens (removed strictly BEFORE object destruction)
    private var defaultOutputListenerBlock: AudioObjectPropertyListenerBlock?
    private var processListListenerBlock: AudioObjectPropertyListenerBlock?
    private var aggSampleRateListenerBlock: AudioObjectPropertyListenerBlock?
    private var aggIsAliveListenerBlock: AudioObjectPropertyListenerBlock?
    private var listenedAggregateID: AudioObjectID = kAudioObjectUnknown

    // Debounce, retry backoff, silent-zero diagnostics, and App Nap assertion
    private var pendingRebuildWorkItem: DispatchWorkItem?
    private var consecutiveRebuildFailures: Int = 0
    private static let maxConsecutiveRebuildFailures: Int = 5
    private static let baseRebuildDebounceMs: Int = 150

    private var silentZeroMonitorTimer: DispatchSourceTimer?
    private var lastObservedCallbacks: UInt64 = 0
    private var lastObservedNonZeroBlocks: UInt64 = 0
    private var silentZeroStartNs: UInt64 = 0
    private var silentZeroSuspected = false
    private var lastSilentZeroAlarmNs: UInt64 = 0
    private static let silentZeroThresholdNs: UInt64 = 3_000_000_000
    private static let silentZeroAlarmCooldownNs: UInt64 = 30_000_000_000

    private var activityToken: NSObjectProtocol?

    /// Multi-process browser host bundle IDs where `CATapDescription.bundleIDs` alone is not trusted
    /// over explicit subprocess `AudioObjectID` resolution + process-list hot updates.
    private static let multiProcessBrowserBundles: Set<String> = [
        "com.google.Chrome",
        "com.google.Chrome.beta",
        "com.google.Chrome.canary",
        "com.microsoft.edgemac",
        "com.brave.Browser",
        "company.thebrowser.Browser",
        "org.chromium.Chromium",
        "com.apple.Safari",
        "com.apple.SafariTechnologyPreview",
        "org.mozilla.firefox",
        "org.mozilla.firefoxdeveloperedition",
        "app.zen-browser.zen",
    ]

    init(coreHandle: OpaquePointer) {
        self.coreHandle = coreHandle

        var tb = mach_timebase_info_data_t(numer: 1, denom: 1)
        if mach_timebase_info(&tb) == KERN_SUCCESS && tb.denom != 0 {
            self.timebaseNumer = tb.numer
            self.timebaseDenom = tb.denom
        } else {
            self.timebaseNumer = 1
            self.timebaseDenom = 1
        }

        self.rtStats = TapRTStats.allocate()
    }

    deinit {
        TapRTStats.deallocate(rtStats)
    }

    // MARK: - Non-Blocking Control Entry Points (Called From StenelAudioCoordinator)

    func requestStartCapture(targetMode: UInt32, targetFilterJSON: String?) {
        let spec = CaptureTargetSpec.parse(mode: targetMode, filterJSON: targetFilterJSON)
        controlQueue.async { [weak self] in
            self?.startCaptureOnControlQueue(target: spec)
        }
    }

    func requestUpdateTargets(targetMode: UInt32, targetFilterJSON: String?) {
        let spec = CaptureTargetSpec.parse(mode: targetMode, filterJSON: targetFilterJSON)
        controlQueue.async { [weak self] in
            self?.updateTargetsOnControlQueue(target: spec)
        }
    }

    func requestStopCapture() {
        controlQueue.async { [weak self] in
            self?.stopCaptureOnControlQueue()
        }
    }

    func requestListAudioProcesses() {
        controlQueue.async { [weak self] in
            self?.listActiveAudioProcessesOnControlQueue()
        }
    }

    /// Synchronously stops capture and removes all HAL listeners without marking the bridge
    /// permanently shut down, allowing seamless `audio-tap <-> mic` switching in the 60 s window.
    func stopForModeSwitchSynchronously() {
        controlQueue.sync {
            stopCaptureOnControlQueue()
        }
    }

    /// Marks the bridge as permanently shutting down and detaches `coreHandle` inside `controlQueue`
    /// so no late async callback can touch a freed handle (ADV-07).
    func beginShutdown() {
        controlQueue.sync {
            shuttingDown = true
            coreHandle = nil
            pendingRebuildWorkItem?.cancel()
            pendingRebuildWorkItem = nil
        }
    }

    /// Synchronously stops IOProc, removes all HAL listeners, destroys tap/aggregate,
    /// and releases App Nap assertion BEFORE `stenel_core_destroy` frees the Rust handle.
    func stopCaptureSynchronously() {
        controlQueue.sync {
            shuttingDown = true
            stopCaptureOnControlQueue()
            coreHandle = nil
        }
    }

    // MARK: - App Nap Assertion (Idempotent, Preserved Across Rebuilds, Always Released)

    private func acquireActivityAssertionOnControlQueue() {
        guard activityToken == nil else { return }
        activityToken = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .latencyCritical, .idleSystemSleepDisabled],
            reason: "Live system audio capture and transcription"
        )
    }

    private func releaseActivityAssertionOnControlQueue() {
        if let token = activityToken {
            ProcessInfo.processInfo.endActivity(token)
            activityToken = nil
        }
    }

    // MARK: - Start / Update / Stop State Machine (controlQueue)

    private func startCaptureOnControlQueue(target: CaptureTargetSpec) {
        guard !shuttingDown, coreHandle != nil else { return }

        teardownPipelineOnControlQueue(keepActivityAssertion: true)
        capturing = true
        currentTarget = target
        waitingForTarget = false
        activeMatchedObjectIDs = []
        consecutiveRebuildFailures = 0
        usingMainOutputSubDeviceFallback = false
        resetSilentZeroTrackingOnControlQueue(clearRemoteSuspected: true)

        acquireActivityAssertionOnControlQueue()

        if target.isWhitelist {
            installProcessListListenerOnControlQueue()
        }

        if target.isWhitelist {
            let matched = resolveWhitelistProcessObjects(target: target)
            if matched.isEmpty {
                enterWaitingForTargetOnControlQueue(
                    target: target,
                    initialStart: true
                )
                return
            }
            activeMatchedObjectIDs = matched
        }

        let ok = setupTapAndAggregateOnControlQueue(
            target: target,
            matchedWhitelistObjects: activeMatchedObjectIDs,
            emitRebuildEvent: false
        )
        if ok {
            startSilentZeroMonitorOnControlQueue()
        } else {
            scheduleRebuildOnControlQueue(reason: "initial_start_failed")
        }
    }

    private func updateTargetsOnControlQueue(target: CaptureTargetSpec) {
        guard !shuttingDown, capturing, let handle = coreHandle else { return }

        let prevTarget = currentTarget
        currentTarget = target

        if target.isWhitelist {
            installProcessListListenerOnControlQueue()
        } else {
            removeProcessListListenerOnControlQueue()
        }

        if !target.isWhitelist {
            let wasWaiting = waitingForTarget
            waitingForTarget = false
            activeMatchedObjectIDs = []
            if tapID != kAudioObjectUnknown, let uuid = currentTapUUID {
                let desc = buildTapDescription(
                    target: target,
                    matchedWhitelistObjects: [],
                    reuseUUID: uuid
                )
                if applyHotTapDescriptionUpdate(tapID: tapID, description: desc) == noErr {
                    stenel_audio_report_stream_event(handle, UInt32(STENEL_STREAM_EVENT_TARGETS_UPDATED), generation)
                    if wasWaiting {
                        stenel_audio_report_stream_event(handle, UInt32(STENEL_STREAM_EVENT_RESUMED), generation)
                    }
                    return
                }
            }
            if prevTarget != target || tapID == kAudioObjectUnknown {
                scheduleRebuildOnControlQueue(reason: "target_mode_changed")
            }
            return
        }

        reconcileWhitelistTargetsOnControlQueue(forceUpdate: prevTarget != target)
    }

    private func stopCaptureOnControlQueue() {
        capturing = false
        waitingForTarget = false
        activeMatchedObjectIDs = []
        consecutiveRebuildFailures = 0
        pendingRebuildWorkItem?.cancel()
        pendingRebuildWorkItem = nil

        teardownPipelineOnControlQueue(keepActivityAssertion: false)
        resetSilentZeroTrackingOnControlQueue(clearRemoteSuspected: false)
    }

    // MARK: - Whitelist Hot Update & Exit/Restart Recovery

    private func reconcileWhitelistTargetsOnControlQueue(forceUpdate: Bool) {
        guard !shuttingDown, capturing, currentTarget.isWhitelist, let handle = coreHandle else { return }

        let matched = resolveWhitelistProcessObjects(target: currentTarget)

        if matched.isEmpty {
            // NEVER pass an empty `[]` list into `AudioObjectSetPropertyData(kAudioTapPropertyDescription)`
            // and NEVER enter a 150 ms infinite rebuild loop when the target app exits!
            if case .pids(let targetPids) = currentTarget {
                let anyAlive = targetPids.contains { isProcessAlive($0) }
                if anyAlive && !waitingForTarget {
                    enterWaitingForTargetOnControlQueue(target: currentTarget, initialStart: false)
                    return
                }
            }
            if !waitingForTarget {
                enterWaitingForTargetOnControlQueue(target: currentTarget, initialStart: false)
            }
            return
        }

        let sameSet = !forceUpdate && Set(matched) == Set(activeMatchedObjectIDs)
        if sameSet && !waitingForTarget && tapID != kAudioObjectUnknown {
            return
        }

        let wasWaiting = waitingForTarget
        activeMatchedObjectIDs = matched

        if tapID != kAudioObjectUnknown, let uuid = currentTapUUID {
            let desc = buildTapDescription(
                target: currentTarget,
                matchedWhitelistObjects: matched,
                reuseUUID: uuid
            )
            let status = applyHotTapDescriptionUpdate(tapID: tapID, description: desc)
            if status == noErr {
                waitingForTarget = false
                resetSilentZeroTrackingOnControlQueue(clearRemoteSuspected: true)
                stenel_audio_report_stream_event(handle, UInt32(STENEL_STREAM_EVENT_TARGETS_UPDATED), generation)
                if wasWaiting {
                    stenel_audio_report_stream_event(handle, UInt32(STENEL_STREAM_EVENT_RESUMED), generation)
                }
                return
            }
        }

        waitingForTarget = false
        scheduleRebuildOnControlQueue(reason: wasWaiting ? "target_restarted" : "tap_hot_update_fallback")
    }

    private func enterWaitingForTargetOnControlQueue(target: CaptureTargetSpec, initialStart: Bool) {
        guard !shuttingDown, let handle = coreHandle else { return }
        waitingForTarget = true
        activeMatchedObjectIDs = []
        pendingRebuildWorkItem?.cancel()
        pendingRebuildWorkItem = nil
        resetSilentZeroTrackingOnControlQueue(clearRemoteSuspected: true)

        if !initialStart {
            stenel_audio_report_stream_event(handle, UInt32(STENEL_STREAM_EVENT_PAUSED), generation)
        }

        switch target {
        case .bundleIDs:
            let msg = initialStart
                ? "目标应用当前尚未输出音频，保持会话等待其发声或启动后自动热恢复"
                : "目标应用已退出，保持会话等待其重启后自动热恢复"
            reportError(code: "tap_target_exited", fatal: false, message: msg)
        case .pids(let pids):
            let allDead = pids.allSatisfy { !isProcessAlive($0) }
            let msg = allDead
                ? "目标进程 PID 已退出，请重新选择捕获目标或停止会话"
                : "目标进程当前暂无音频输出，保持会话等待其发声"
            reportError(code: "tap_target_exited", fatal: false, message: msg)
        case .globalExcludeSelf:
            break
        }
    }

    private func applyHotTapDescriptionUpdate(
        tapID: AudioObjectID,
        description: CATapDescription
    ) -> OSStatus {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyDescription,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var descRef: Unmanaged<CATapDescription>? = Unmanaged.passUnretained(description)
        let size = UInt32(MemoryLayout<Unmanaged<CATapDescription>?>.size)
        return AudioObjectSetPropertyData(tapID, &addr, 0, nil, size, &descRef)
    }

    // MARK: - CATapDescription & Tap-Only Private Aggregate Setup

    private func buildTapDescription(
        target: CaptureTargetSpec,
        matchedWhitelistObjects: [AudioObjectID],
        reuseUUID: UUID?
    ) -> CATapDescription {
        let desc: CATapDescription
        switch target {
        case .globalExcludeSelf:
            let selfObjects = resolveSelfProcessObjectIDs()
            desc = CATapDescription(stereoGlobalTapButExcludeProcesses: selfObjects)
            desc.name = "StenelAudioGlobalTap"
            desc.isExclusive = true
            desc.isMono = false
            desc.isMixdown = true
            desc.isPrivate = true
            desc.muteBehavior = .unmuted
            if #available(macOS 26.0, *) {
                desc.bundleIDs = [Self.selfBundleID]
            }
        case .bundleIDs(let bundleIDs):
            desc = CATapDescription(stereoMixdownOfProcesses: matchedWhitelistObjects)
            desc.name = "StenelAudioTargetTap"
            desc.isExclusive = false
            desc.isMono = false
            desc.isMixdown = true
            desc.isPrivate = true
            desc.muteBehavior = .unmuted
            if #available(macOS 26.0, *) {
                let hasBrowserAmbiguity = bundleIDs.contains { Self.multiProcessBrowserBundles.contains($0) }
                if !hasBrowserAmbiguity && !bundleIDs.isEmpty {
                    desc.bundleIDs = bundleIDs
                    desc.isProcessRestoreEnabled = true
                }
            }
        case .pids:
            desc = CATapDescription(stereoMixdownOfProcesses: matchedWhitelistObjects)
            desc.name = "StenelAudioPidTap"
            desc.isExclusive = false
            desc.isMono = false
            desc.isMixdown = true
            desc.isPrivate = true
            desc.muteBehavior = .unmuted
        }

        if let uuid = reuseUUID {
            desc.uuid = uuid
        }
        return desc
    }

    private func setupTapAndAggregateOnControlQueue(
        target: CaptureTargetSpec,
        matchedWhitelistObjects: [AudioObjectID],
        emitRebuildEvent: Bool
    ) -> Bool {
        guard !shuttingDown, let handle = coreHandle else { return false }

        let tapDesc = buildTapDescription(
            target: target,
            matchedWhitelistObjects: matchedWhitelistObjects,
            reuseUUID: nil
        )

        var newTapID: AudioObjectID = kAudioObjectUnknown
        let tapStatus = AudioHardwareCreateProcessTap(tapDesc, &newTapID)
        guard tapStatus == noErr, newTapID != kAudioObjectUnknown else {
            reportError(
                code: "audio_device_error",
                fatal: false,
                message: "创建系统音频 Process Tap 失败 (OSStatus=\(tapStatus))"
            )
            return false
        }
        tapID = newTapID
        currentTapUUID = tapDesc.uuid

        // Retry reading tap UID and format up to 5 x 15 ms to absorb `coreaudiod` publication races.
        guard let (tapUID, tapASBD) = readTapUIDAndFormatWithRetry(
            tapID: newTapID,
            fallbackUUID: tapDesc.uuid.uuidString
        ),
            let fmt = AudioTapSampleEncoding.classify(tapASBD)
        else {
            reportError(
                code: "audio_device_error",
                fatal: false,
                message: "读取 Process Tap 流格式失败 (kAudioTapPropertyFormat)"
            )
            teardownTapAndAggregateOnlyOnControlQueue()
            return false
        }

        let startOK = createAndStartAggregateDeviceOnControlQueue(
            handle: handle,
            tapUID: tapUID,
            tapASBD: tapASBD,
            fmt: fmt,
            includeMainOutputSubDevice: usingMainOutputSubDeviceFallback
        )

        if !startOK {
            teardownTapAndAggregateOnlyOnControlQueue()
            return false
        }

        consecutiveRebuildFailures = 0
        installTopologyListenersOnControlQueue()

        if emitRebuildEvent {
            stenel_audio_report_stream_event(handle, UInt32(STENEL_STREAM_EVENT_TOPOLOGY_REBUILD), generation)
        }
        return true
    }

    private func createAndStartAggregateDeviceOnControlQueue(
        handle: OpaquePointer,
        tapUID: String,
        tapASBD: AudioStreamBasicDescription,
        fmt: (encoding: AudioTapSampleEncoding, bytesPerSample: Int, isNonInterleaved: Bool, channels: Int),
        includeMainOutputSubDevice: Bool
    ) -> Bool {
        let aggUID = "com.dragonshock.stenel.helper.audio-tap.\(UUID().uuidString)"
        let subTapConfig: [String: Any] = [
            kAudioSubTapUIDKey: tapUID,
            kAudioSubTapDriftCompensationKey: 1,
        ]

        var aggDesc: [String: Any] = [
            kAudioAggregateDeviceNameKey: "StenelAudioTap",
            kAudioAggregateDeviceUIDKey: aggUID,
            kAudioAggregateDeviceIsPrivateKey: 1 as CFNumber,
            // CRITICAL: `tapautostart = 0` ensures IOProc runs immediately even before playback starts.
            kAudioAggregateDeviceTapAutoStartKey: 0 as CFNumber,
            kAudioAggregateDeviceTapListKey: [subTapConfig],
        ]

        if includeMainOutputSubDevice,
           let outUID = readDefaultOutputDeviceUID()
        {
            aggDesc[kAudioAggregateDeviceMainSubDeviceKey] = outUID
            aggDesc[kAudioAggregateDeviceSubDeviceListKey] = [
                [kAudioSubDeviceUIDKey: outUID]
            ]
        }

        var newAggID: AudioObjectID = kAudioObjectUnknown
        let aggStatus = AudioHardwareCreateAggregateDevice(aggDesc as CFDictionary, &newAggID)
        guard aggStatus == noErr, newAggID != kAudioObjectUnknown else {
            reportError(
                code: "audio_device_error",
                fatal: false,
                message: "创建 Tap-Only 私有聚合设备失败 (OSStatus=\(aggStatus))"
            )
            return false
        }
        aggregateID = newAggID

        let aggNominalSR = readProperty(
            newAggID,
            selector: kAudioDevicePropertyNominalSampleRate,
            defaultValue: Float64(0)
        ) ?? 0.0
        let nominalSR: Float64
        if aggNominalSR.isFinite && aggNominalSR > 0 {
            nominalSR = aggNominalSR
        } else if tapASBD.mSampleRate.isFinite && tapASBD.mSampleRate > 0 {
            nominalSR = tapASBD.mSampleRate
        } else {
            nominalSR = 48_000.0
        }
        let sampleRateHz = UInt32(max(8000, Int(nominalSR.rounded())))

        generation &+= 1
        let activeGen = generation

        let leftScratch = UnsafeMutablePointer<Float>.allocate(capacity: kVoiceRTScratchFrameCapacity)
        let rightScratch = UnsafeMutablePointer<Float>.allocate(capacity: kVoiceRTScratchFrameCapacity)
        leftScratch.initialize(repeating: 0.0, count: kVoiceRTScratchFrameCapacity)
        rightScratch.initialize(repeating: 0.0, count: kVoiceRTScratchFrameCapacity)

        let ctxPtr = UnsafeMutablePointer<TapIoContext>.allocate(capacity: 1)
        ctxPtr.initialize(
            to: TapIoContext(
                coreHandle: handle,
                stats: rtStats,
                leftScratch: leftScratch,
                rightScratch: rightScratch,
                scratchCapacity: kVoiceRTScratchFrameCapacity,
                buffersByteOffset: MemoryLayout<AudioBufferList>.offset(of: \.mBuffers)!,
                sampleRate: sampleRateHz,
                generation: activeGen,
                encoding: fmt.encoding,
                bytesPerSample: fmt.bytesPerSample,
                timebaseNumer: timebaseNumer,
                timebaseDenom: timebaseDenom
            )
        )

        var newIOProcID: AudioDeviceIOProcID?
        let procStatus = AudioDeviceCreateIOProcID(
            newAggID,
            audioTapIOProc,
            UnsafeMutableRawPointer(ctxPtr),
            &newIOProcID
        )
        guard procStatus == noErr, let validProcID = newIOProcID else {
            freeTapContext(ctxPtr)
            _ = AudioHardwareDestroyAggregateDevice(newAggID)
            aggregateID = kAudioObjectUnknown
            reportError(
                code: "audio_device_error",
                fatal: false,
                message: "创建 Process Tap IOProc 失败 (OSStatus=\(procStatus))"
            )
            return false
        }

        ioProcID = validProcID
        tapContext = ctxPtr
        rtStats.pointee.reset()
        lastObservedCallbacks = 0
        lastObservedNonZeroBlocks = 0

        let startStatus = AudioDeviceStart(newAggID, validProcID)
        if startStatus == noErr {
            return true
        }

        // Automatic same-start fallback when pure Tap-only aggregate hits OSStatus 'nope' (1852797029).
        if startStatus == kAudioHardwareNopeStatus && !includeMainOutputSubDevice {
            _ = AudioDeviceDestroyIOProcID(newAggID, validProcID)
            ioProcID = nil
            freeTapContext(ctxPtr)
            tapContext = nil
            _ = AudioHardwareDestroyAggregateDevice(newAggID)
            aggregateID = kAudioObjectUnknown

            usingMainOutputSubDeviceFallback = true
            return createAndStartAggregateDeviceOnControlQueue(
                handle: handle,
                tapUID: tapUID,
                tapASBD: tapASBD,
                fmt: fmt,
                includeMainOutputSubDevice: true
            )
        }

        _ = AudioDeviceDestroyIOProcID(newAggID, validProcID)
        ioProcID = nil
        freeTapContext(ctxPtr)
        tapContext = nil
        _ = AudioHardwareDestroyAggregateDevice(newAggID)
        aggregateID = kAudioObjectUnknown
        reportError(
            code: "audio_device_error",
            fatal: false,
            message: "启动 Process Tap 音频流失败 (OSStatus=\(startStatus))"
        )
        return false
    }

    private func readTapUIDAndFormatWithRetry(
        tapID: AudioObjectID,
        fallbackUUID: String
    ) -> (String, AudioStreamBasicDescription)? {
        for attempt in 0..<5 {
            var uidStatus: OSStatus = noErr
            let uid = readCFStringPropertyStatus(tapID, selector: kAudioTapPropertyUID, outStatus: &uidStatus)

            var fmtStatus: OSStatus = noErr
            let asbd = readPropertyStatus(
                tapID,
                selector: kAudioTapPropertyFormat,
                defaultValue: AudioStreamBasicDescription(),
                outStatus: &fmtStatus
            )

            if let validASBD = asbd, fmtStatus == noErr {
                let resolvedUID = (uidStatus == noErr ? uid : nil) ?? fallbackUUID
                return (resolvedUID, validASBD)
            }

            let isBadObjectRace = (uidStatus == kAudioHardwareBadObjectError
                || fmtStatus == kAudioHardwareBadObjectError)
            if !isBadObjectRace || attempt == 4 {
                break
            }
            usleep(15_000)
        }
        return nil
    }

    // MARK: - Debounced Topology Rebuild (Capped at 5 Exponential Retries)

    private func scheduleRebuildOnControlQueue(reason: String) {
        guard !shuttingDown, capturing else { return }

        pendingRebuildWorkItem?.cancel()
        pendingRebuildWorkItem = nil

        let shift = min(consecutiveRebuildFailures, 4)
        let delayMs = Self.baseRebuildDebounceMs * (1 << shift)

        let item = DispatchWorkItem { [weak self] in
            self?.performRebuildOnControlQueue(reason: reason)
        }
        pendingRebuildWorkItem = item
        controlQueue.asyncAfter(deadline: .now() + .milliseconds(delayMs), execute: item)
    }

    private func performRebuildOnControlQueue(reason: String) {
        pendingRebuildWorkItem = nil
        guard !shuttingDown, capturing, let handle = coreHandle else { return }

        // Strictly remove listeners & destroy objects BEFORE creating replacement tap/aggregate.
        teardownPipelineOnControlQueue(keepActivityAssertion: true)

        if currentTarget.isWhitelist {
            installProcessListListenerOnControlQueue()
            let matched = resolveWhitelistProcessObjects(target: currentTarget)
            if matched.isEmpty {
                enterWaitingForTargetOnControlQueue(target: currentTarget, initialStart: false)
                return
            }
            activeMatchedObjectIDs = matched
        }

        let ok = setupTapAndAggregateOnControlQueue(
            target: currentTarget,
            matchedWhitelistObjects: activeMatchedObjectIDs,
            emitRebuildEvent: true
        )

        if ok {
            startSilentZeroMonitorOnControlQueue()
            if reason == "target_restarted" {
                stenel_audio_report_stream_event(handle, UInt32(STENEL_STREAM_EVENT_TARGETS_UPDATED), generation)
                stenel_audio_report_stream_event(handle, UInt32(STENEL_STREAM_EVENT_RESUMED), generation)
            }
            return
        }

        consecutiveRebuildFailures += 1
        if consecutiveRebuildFailures >= Self.maxConsecutiveRebuildFailures {
            capturing = false
            releaseActivityAssertionOnControlQueue()
            reportError(
                code: "audio_device_error",
                fatal: true,
                message: "系统音频捕获拓扑连续重建失败 \(Self.maxConsecutiveRebuildFailures) 次 (\(reason))，已中止当前会话"
            )
            return
        }

        scheduleRebuildOnControlQueue(reason: reason)
    }

    // MARK: - Property Listeners & Strict Teardown Order

    private func installTopologyListenersOnControlQueue() {
        removeTopologyListenersOnControlQueue()

        let systemObj = AudioObjectID(kAudioObjectSystemObject)
        var defaultOutAddr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let outBlock: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            guard let bridge = self else { return }
            bridge.controlQueue.async { [weak bridge] in
                guard let bridge, bridge.capturing, !bridge.shuttingDown, bridge.coreHandle != nil else { return }
                bridge.scheduleRebuildOnControlQueue(reason: "default_output_changed")
            }
        }
        if AudioObjectAddPropertyListenerBlock(systemObj, &defaultOutAddr, controlQueue, outBlock) == noErr {
            defaultOutputListenerBlock = outBlock
        }

        guard aggregateID != kAudioObjectUnknown else { return }
        let targetAggID = aggregateID
        listenedAggregateID = targetAggID

        var srAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let srBlock: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            guard let bridge = self else { return }
            bridge.controlQueue.async { [weak bridge] in
                guard let bridge, bridge.capturing, !bridge.shuttingDown, bridge.coreHandle != nil else { return }
                bridge.scheduleRebuildOnControlQueue(reason: "sample_rate_changed")
            }
        }
        if AudioObjectAddPropertyListenerBlock(targetAggID, &srAddr, controlQueue, srBlock) == noErr {
            aggSampleRateListenerBlock = srBlock
        }

        var aliveAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceIsAlive,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let aliveBlock: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            guard let bridge = self else { return }
            bridge.controlQueue.async { [weak bridge] in
                guard let bridge, bridge.capturing, !bridge.shuttingDown, bridge.coreHandle != nil else { return }
                bridge.scheduleRebuildOnControlQueue(reason: "aggregate_not_alive")
            }
        }
        if AudioObjectAddPropertyListenerBlock(targetAggID, &aliveAddr, controlQueue, aliveBlock) == noErr {
            aggIsAliveListenerBlock = aliveBlock
        }
    }

    private func removeTopologyListenersOnControlQueue() {
        let systemObj = AudioObjectID(kAudioObjectSystemObject)
        if let block = defaultOutputListenerBlock {
            var addr = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyDefaultOutputDevice,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            _ = AudioObjectRemovePropertyListenerBlock(systemObj, &addr, controlQueue, block)
            defaultOutputListenerBlock = nil
        }

        if listenedAggregateID != kAudioObjectUnknown {
            if let block = aggSampleRateListenerBlock {
                var addr = AudioObjectPropertyAddress(
                    mSelector: kAudioDevicePropertyNominalSampleRate,
                    mScope: kAudioObjectPropertyScopeGlobal,
                    mElement: kAudioObjectPropertyElementMain
                )
                _ = AudioObjectRemovePropertyListenerBlock(listenedAggregateID, &addr, controlQueue, block)
                aggSampleRateListenerBlock = nil
            }
            if let block = aggIsAliveListenerBlock {
                var addr = AudioObjectPropertyAddress(
                    mSelector: kAudioDevicePropertyDeviceIsAlive,
                    mScope: kAudioObjectPropertyScopeGlobal,
                    mElement: kAudioObjectPropertyElementMain
                )
                _ = AudioObjectRemovePropertyListenerBlock(listenedAggregateID, &addr, controlQueue, block)
                aggIsAliveListenerBlock = nil
            }
            listenedAggregateID = kAudioObjectUnknown
        }
    }

    private func installProcessListListenerOnControlQueue() {
        guard processListListenerBlock == nil else { return }
        let systemObj = AudioObjectID(kAudioObjectSystemObject)
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyProcessObjectList,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            guard let bridge = self else { return }
            bridge.controlQueue.async { [weak bridge] in
                guard let bridge, !bridge.shuttingDown, bridge.coreHandle != nil else { return }
                bridge.reconcileWhitelistTargetsOnControlQueue(forceUpdate: false)
            }
        }
        if AudioObjectAddPropertyListenerBlock(systemObj, &addr, controlQueue, block) == noErr {
            processListListenerBlock = block
        }
    }

    private func removeProcessListListenerOnControlQueue() {
        guard let block = processListListenerBlock else { return }
        let systemObj = AudioObjectID(kAudioObjectSystemObject)
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyProcessObjectList,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        _ = AudioObjectRemovePropertyListenerBlock(systemObj, &addr, controlQueue, block)
        processListListenerBlock = nil
    }

    /// Strict teardown order preventing dangling callbacks or concurrent IOProc access:
    ///   1. Stop monitor timer & cancel pending rebuild debounce
    ///   2. Remove all HAL property listeners FIRST
    ///   3. AudioDeviceStop
    ///   4. AudioDeviceDestroyIOProcID & free TapIoContext
    ///   5. AudioHardwareDestroyAggregateDevice
    ///   6. AudioHardwareDestroyProcessTap
    ///   7. Optionally release App Nap assertion
    private func teardownPipelineOnControlQueue(keepActivityAssertion: Bool) {
        stopSilentZeroMonitorOnControlQueue()
        pendingRebuildWorkItem?.cancel()
        pendingRebuildWorkItem = nil

        removeTopologyListenersOnControlQueue()
        removeProcessListListenerOnControlQueue()
        teardownTapAndAggregateOnlyOnControlQueue()

        if !keepActivityAssertion {
            releaseActivityAssertionOnControlQueue()
        }
    }

    private func teardownTapAndAggregateOnlyOnControlQueue() {
        if aggregateID != kAudioObjectUnknown, let procID = ioProcID {
            _ = AudioDeviceStop(aggregateID, procID)
            _ = AudioDeviceDestroyIOProcID(aggregateID, procID)
        }
        ioProcID = nil

        if let ctxPtr = tapContext {
            freeTapContext(ctxPtr)
            tapContext = nil
        }

        if aggregateID != kAudioObjectUnknown {
            _ = AudioHardwareDestroyAggregateDevice(aggregateID)
            aggregateID = kAudioObjectUnknown
        }

        if tapID != kAudioObjectUnknown {
            _ = AudioHardwareDestroyProcessTap(tapID)
            tapID = kAudioObjectUnknown
        }
        currentTapUUID = nil
    }

    private func freeTapContext(_ ctxPtr: UnsafeMutablePointer<TapIoContext>) {
        let left = ctxPtr.pointee.leftScratch
        let right = ctxPtr.pointee.rightScratch
        ctxPtr.deinitialize(count: 1)
        ctxPtr.deallocate()
        left.deinitialize(count: kVoiceRTScratchFrameCapacity)
        left.deallocate()
        right.deinitialize(count: kVoiceRTScratchFrameCapacity)
        right.deallocate()
    }

    // MARK: - Three-Root-Cause All-Zero Silent Tap Monitor (1 s Timer, Capture-Scoped)

    private func startSilentZeroMonitorOnControlQueue() {
        stopSilentZeroMonitorOnControlQueue()
        let timer = DispatchSource.makeTimerSource(queue: controlQueue)
        timer.schedule(deadline: .now() + .seconds(1), repeating: .seconds(1), leeway: .milliseconds(100))
        timer.setEventHandler { [weak self] in
            self?.pollSilentZeroOnControlQueue()
        }
        silentZeroMonitorTimer = timer
        timer.resume()
    }

    private func stopSilentZeroMonitorOnControlQueue() {
        if let timer = silentZeroMonitorTimer {
            timer.setEventHandler {}
            timer.cancel()
            silentZeroMonitorTimer = nil
        }
    }

    private func resetSilentZeroTrackingOnControlQueue(clearRemoteSuspected: Bool) {
        silentZeroStartNs = 0
        lastObservedCallbacks = rtStats.pointee.callbackCount.load()
        lastObservedNonZeroBlocks = rtStats.pointee.nonZeroBlocks.load()
        if silentZeroSuspected {
            silentZeroSuspected = false
            if clearRemoteSuspected, !shuttingDown, let handle = coreHandle {
                stenel_audio_report_tcc(handle, STENEL_TCC_MIC_UNKNOWN, 0, nil)
            }
        }
    }

    private func pollSilentZeroOnControlQueue() {
        guard !shuttingDown, capturing, let handle = coreHandle else { return }

        // Suppress false-positive TCC/DRM alarms while waiting for an exited whitelist target.
        if waitingForTarget {
            silentZeroStartNs = 0
            return
        }

        let callbacks = rtStats.pointee.callbackCount.load()
        let nonZero = rtStats.pointee.nonZeroBlocks.load()
        let nowNs = audioTapHostTicksToNanos(mach_absolute_time(), numer: timebaseNumer, denom: timebaseDenom)

        // Immediate auto-clear upon observing any non-zero digital PCM sample.
        if nonZero > lastObservedNonZeroBlocks {
            lastObservedNonZeroBlocks = nonZero
            lastObservedCallbacks = callbacks
            silentZeroStartNs = 0
            if silentZeroSuspected {
                silentZeroSuspected = false
                stenel_audio_report_tcc(handle, STENEL_TCC_MIC_UNKNOWN, 0, nil)
            }
            return
        }

        let gotCallbacksThisTick = (aggregateID != kAudioObjectUnknown) && (callbacks > lastObservedCallbacks)
        lastObservedCallbacks = callbacks

        let targetRunningOutput = hasTargetRunningOutputOnControlQueue()
        if gotCallbacksThisTick && targetRunningOutput {
            if silentZeroStartNs == 0 {
                silentZeroStartNs = nowNs
            } else if nowNs >= silentZeroStartNs
                && (nowNs - silentZeroStartNs) >= Self.silentZeroThresholdNs
            {
                let cooldownElapsed = (lastSilentZeroAlarmNs == 0)
                    || (nowNs >= lastSilentZeroAlarmNs
                        && (nowNs - lastSilentZeroAlarmNs) >= Self.silentZeroAlarmCooldownNs)
                if !silentZeroSuspected || cooldownElapsed {
                    silentZeroSuspected = true
                    lastSilentZeroAlarmNs = nowNs
                    let reason = "检测到活跃播放进程但连续 >=3s 收到全零帧，请排查：(1) 系统设置→隐私与安全性→录屏与系统录音（仅系统录音 TCC）未授权 Stenel Helper；(2) 白名单目标未发声或未命中浏览器音频子进程（如 Chrome AudioService / Safari WebKit.GPU）；(3) 当前视频流处于受保护媒体（DRM）音频静默通道"
                    reason.withCString { ptr in
                        stenel_audio_report_tcc(handle, STENEL_TCC_MIC_UNKNOWN, 1, ptr)
                    }
                }
            }
        } else {
            silentZeroStartNs = 0
        }
    }

    private func hasTargetRunningOutputOnControlQueue() -> Bool {
        if waitingForTarget {
            return false
        }
        let all = enumerateRawAudioProcesses()
        switch currentTarget {
        case .globalExcludeSelf:
            return all.contains { $0.isRunningOutput }
        case .bundleIDs, .pids:
            let matchedSet = Set(resolveWhitelistProcessObjects(target: currentTarget, from: all))
            return all.contains { $0.isRunningOutput && matchedSet.contains($0.objectID) }
        }
    }

    // MARK: - Active Audio Process Enumeration & Browser Subprocess Grouping

    private func listActiveAudioProcessesOnControlQueue() {
        guard !shuttingDown, let handle = coreHandle else { return }

        let activeProcs = enumerateRawAudioProcesses().filter { $0.isRunningOutput }

        struct GroupedEntry {
            var pid: pid_t
            var audioObjectID: AudioObjectID
            var bundleID: String?
            var name: String
            var executable: String?
            var isRunningOutput: Bool
        }

        var groupedByKey: [String: GroupedEntry] = [:]
        var orderedKeys: [String] = []

        for proc in activeProcs {
            let attributed = attributeAudioProcess(proc)
            let groupKey: String
            if let bid = attributed.hostBundleID, !bid.isEmpty {
                groupKey = "bundle:\(bid)"
            } else {
                groupKey = "pid:\(proc.pid)"
            }

            if groupedByKey[groupKey] == nil {
                groupedByKey[groupKey] = GroupedEntry(
                    pid: proc.pid,
                    audioObjectID: proc.objectID,
                    bundleID: attributed.hostBundleID,
                    name: attributed.displayName,
                    executable: proc.executable,
                    isRunningOutput: proc.isRunningOutput
                )
                orderedKeys.append(groupKey)
            }
        }

        let sortedEntries = orderedKeys
            .compactMap { groupedByKey[$0] }
            .sorted { lhs, rhs in
                let cmp = lhs.name.localizedCaseInsensitiveCompare(rhs.name)
                if cmp != .orderedSame {
                    return cmp == .orderedAscending
                }
                return lhs.pid < rhs.pid
            }

        let jsonObjects: [[String: Any]] = sortedEntries.map { entry in
            var dict: [String: Any] = [
                "pid": Int(entry.pid),
                "audio_object_id": Int(entry.audioObjectID),
                "name": entry.name,
                "is_running_output": entry.isRunningOutput,
            ]
            dict["bundle_id"] = entry.bundleID ?? NSNull()
            dict["executable"] = entry.executable ?? NSNull()
            return dict
        }

        let jsonString: String
        if let data = try? JSONSerialization.data(withJSONObject: jsonObjects, options: [.sortedKeys]),
           let str = String(data: data, encoding: .utf8)
        {
            jsonString = str
        } else {
            jsonString = "[]"
        }

        jsonString.withCString { ptr in
            stenel_audio_report_processes(handle, ptr)
        }
    }

    private func enumerateRawAudioProcesses() -> [RawAudioProcess] {
        let objIDs: [AudioObjectID] = readPropertyArray(
            AudioObjectID(kAudioObjectSystemObject),
            selector: kAudioHardwarePropertyProcessObjectList
        )
        let selfPID = getpid()
        var results: [RawAudioProcess] = []
        results.reserveCapacity(objIDs.count)

        for objID in objIDs {
            let pid = readProperty(
                objID,
                selector: kAudioProcessPropertyPID,
                defaultValue: pid_t(-1)
            ) ?? pid_t(-1)
            if pid <= 0 || pid == selfPID {
                continue
            }

            let rawBundle = readCFStringProperty(objID, selector: kAudioProcessPropertyBundleID)
            let bundleID: String? = (rawBundle?.isEmpty == false) ? rawBundle : nil
            if bundleID == Self.selfBundleID {
                continue
            }

            let runningVal = readProperty(
                objID,
                selector: kAudioProcessPropertyIsRunningOutput,
                defaultValue: UInt32(0)
            ) ?? 0
            let execPath = readProcessExecutablePath(pid)

            results.append(
                RawAudioProcess(
                    objectID: objID,
                    pid: pid,
                    bundleID: bundleID,
                    executable: execPath,
                    isRunningOutput: runningVal != 0
                )
            )
        }
        return results
    }

    private func attributeAudioProcess(_ proc: RawAudioProcess) -> (hostBundleID: String?, displayName: String) {
        // 1. Check macOS responsible process attribution first (especially effective for WebKit.GPU XPC).
        if let respFn = responsiblePIDFunction {
            let respPID = respFn(proc.pid)
            if respPID > 1 && respPID != proc.pid,
               let hostApp = NSRunningApplication(processIdentifier: respPID),
               let hostBundle = hostApp.bundleIdentifier,
               !hostBundle.isEmpty
            {
                let baseName = hostApp.localizedName ?? hostBundle
                if proc.bundleID == "com.apple.WebKit.GPU" {
                    return (hostBundle, "\(baseName) (WebKit.GPU)")
                }
                return (hostBundle, baseName)
            }
        }

        // 2. Walk parent process chain via `proc_pidinfo(PROC_PIDTBSDINFO)` to fold browser helpers
        //    (e.g., Chrome AudioService / Electron / Firefox utility subprocesses) onto their host app.
        if let ancestor = findHostAppInParentChain(startingAt: proc.pid) {
            return (ancestor.bundleID, ancestor.name)
        }

        // 3. Direct NSRunningApplication lookup for native apps (IINA, VLC, QuickTime, etc.).
        if let app = NSRunningApplication(processIdentifier: proc.pid) {
            let bid = app.bundleIdentifier ?? proc.bundleID
            if let bid, let normalized = normalizeKnownBrowserHelperBundle(bid) {
                return normalized
            }
            let name = app.localizedName
                ?? executableDisplayName(proc.executable)
                ?? bid
                ?? "PID \(proc.pid)"
            return (bid, name)
        }

        // 4. Known browser helper bundle prefix fallback.
        if let bid = proc.bundleID, let normalized = normalizeKnownBrowserHelperBundle(bid) {
            return normalized
        }

        // 5. Headless / CLI player fallback (e.g., `mpv`, `ffplay`) with nil bundle ID.
        if let execName = executableDisplayName(proc.executable) {
            return (proc.bundleID, execName)
        }
        return (proc.bundleID, proc.bundleID ?? "PID \(proc.pid)")
    }

    private func normalizeKnownBrowserHelperBundle(_ bundleID: String) -> (hostBundleID: String?, displayName: String)? {
        if bundleID == "com.apple.WebKit.GPU" || bundleID.hasPrefix("com.apple.WebKit.") {
            return ("com.apple.WebKit.GPU", "Safari / WebKit.GPU (共享 WebKit 音频进程)")
        }
        let knownPrefixes: [(prefix: String, host: String, name: String)] = [
            ("com.google.Chrome.canary", "com.google.Chrome.canary", "Google Chrome Canary"),
            ("com.google.Chrome.beta", "com.google.Chrome.beta", "Google Chrome Beta"),
            ("com.google.Chrome", "com.google.Chrome", "Google Chrome"),
            ("com.microsoft.edgemac", "com.microsoft.edgemac", "Microsoft Edge"),
            ("com.brave.Browser", "com.brave.Browser", "Brave Browser"),
            ("company.thebrowser.Browser", "company.thebrowser.Browser", "Arc"),
            ("org.chromium.Chromium", "org.chromium.Chromium", "Chromium"),
            ("org.mozilla.firefoxdeveloperedition", "org.mozilla.firefoxdeveloperedition", "Firefox Developer Edition"),
            ("org.mozilla.firefox", "org.mozilla.firefox", "Firefox"),
            ("org.mozilla.plugincontainer", "org.mozilla.firefox", "Firefox"),
            ("app.zen-browser.zen", "app.zen-browser.zen", "Zen Browser"),
        ]
        for entry in knownPrefixes {
            if bundleID == entry.prefix || bundleID.hasPrefix(entry.prefix + ".") {
                return (entry.host, entry.name)
            }
        }
        return nil
    }

    private func resolveWhitelistProcessObjects(
        target: CaptureTargetSpec,
        from cached: [RawAudioProcess]? = nil
    ) -> [AudioObjectID] {
        let all = cached ?? enumerateRawAudioProcesses()
        var matched: [AudioObjectID] = []

        switch target {
        case .globalExcludeSelf:
            return []

        case .bundleIDs(let rawTargets):
            let targetSet = Set(rawTargets)
            guard !targetSet.isEmpty else { return [] }

            for proc in all {
                if matchesAnyBundleID(proc: proc, targets: targetSet) {
                    matched.append(proc.objectID)
                }
            }

        case .pids(let rawPids):
            let targetPids = Set(rawPids)
            guard !targetPids.isEmpty else { return [] }

            for proc in all {
                if matchesAnyPID(proc: proc, targetPids: targetPids) {
                    matched.append(proc.objectID)
                }
            }
        }

        return matched
    }

    private func matchesAnyBundleID(proc: RawAudioProcess, targets: Set<String>) -> Bool {
        if let bid = proc.bundleID {
            if targets.contains(bid) {
                return true
            }
            for t in targets where bid.hasPrefix(t + ".") {
                return true
            }
            if let norm = normalizeKnownBrowserHelperBundle(bid),
               let normHost = norm.hostBundleID,
               targets.contains(normHost)
            {
                return true
            }
        }

        if let respFn = responsiblePIDFunction {
            let respPID = respFn(proc.pid)
            if respPID > 1,
               let hostBundle = NSRunningApplication(processIdentifier: respPID)?.bundleIdentifier,
               targets.contains(hostBundle)
            {
                return true
            }
        }

        for ancestorPID in parentPIDChain(startingAt: proc.pid, maxDepth: 8) {
            if let ancBundle = NSRunningApplication(processIdentifier: ancestorPID)?.bundleIdentifier {
                if targets.contains(ancBundle) {
                    return true
                }
                for t in targets where ancBundle.hasPrefix(t + ".") {
                    return true
                }
            }
        }

        if proc.bundleID == "com.apple.WebKit.GPU"
            && (targets.contains("com.apple.Safari") || targets.contains("com.apple.SafariTechnologyPreview"))
        {
            if let respFn = responsiblePIDFunction {
                let respPID = respFn(proc.pid)
                if respPID <= 1 || respPID == proc.pid {
                    return true
                }
                if let hostBundle = NSRunningApplication(processIdentifier: respPID)?.bundleIdentifier {
                    return targets.contains(hostBundle)
                }
            }
            return true
        }

        return false
    }

    private func matchesAnyPID(proc: RawAudioProcess, targetPids: Set<pid_t>) -> Bool {
        if targetPids.contains(proc.pid) {
            return true
        }
        if let respFn = responsiblePIDFunction {
            let respPID = respFn(proc.pid)
            if respPID > 1 && targetPids.contains(respPID) {
                return true
            }
        }
        for anc in parentPIDChain(startingAt: proc.pid, maxDepth: 8) {
            if targetPids.contains(anc) {
                return true
            }
        }
        return false
    }

    private func findHostAppInParentChain(startingAt pid: pid_t) -> (bundleID: String, name: String)? {
        var deepestHost: (bundleID: String, name: String)?
        for ancPID in parentPIDChain(startingAt: pid, maxDepth: 8) {
            if let app = NSRunningApplication(processIdentifier: ancPID),
               let bid = app.bundleIdentifier,
               !bid.isEmpty
            {
                let name = app.localizedName ?? bid
                deepestHost = (bid, name)
            }
        }
        return deepestHost
    }

    private func parentPIDChain(startingAt pid: pid_t, maxDepth: Int) -> [pid_t] {
        var chain: [pid_t] = []
        var cursor = pid
        for _ in 0..<maxDepth {
            guard let ppid = readParentPID(cursor), ppid > 1, ppid != cursor else { break }
            chain.append(ppid)
            cursor = ppid
        }
        return chain
    }

    private func readParentPID(_ pid: pid_t) -> pid_t? {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        let res = proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size)
        guard res == size else { return nil }
        return pid_t(info.pbi_ppid)
    }

    private func readProcessExecutablePath(_ pid: pid_t) -> String? {
        var buf = [CChar](repeating: 0, count: Int(MAXPATHLEN) * 4)
        let len = proc_pidpath(pid, &buf, UInt32(buf.count))
        guard len > 0 else { return nil }
        return buf.withUnsafeBufferPointer { ptr -> String? in
            guard let base = ptr.baseAddress else { return nil }
            let raw = UnsafeRawBufferPointer(start: base, count: Int(len))
            return String(decoding: raw, as: UTF8.self)
        }
    }

    private func executableDisplayName(_ path: String?) -> String? {
        guard let path, !path.isEmpty else { return nil }
        let base = (path as NSString).lastPathComponent
        return base.isEmpty ? nil : base
    }

    private func isProcessAlive(_ pid: pid_t) -> Bool {
        guard pid > 0 else { return false }
        if kill(pid, 0) == 0 {
            return true
        }
        return errno != ESRCH
    }

    private func resolveSelfProcessObjectIDs() -> [AudioObjectID] {
        var pid = getpid()
        var objID: AudioObjectID = kAudioObjectUnknown
        var dataSize = UInt32(MemoryLayout<AudioObjectID>.size)
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyTranslatePIDToProcessObject,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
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

    private func readDefaultOutputDeviceUID() -> String? {
        guard let devID = readProperty(
            AudioObjectID(kAudioObjectSystemObject),
            selector: kAudioHardwarePropertyDefaultOutputDevice,
            defaultValue: AudioObjectID(kAudioObjectUnknown)
        ), devID != kAudioObjectUnknown else {
            return nil
        }
        return readCFStringProperty(devID, selector: kAudioDevicePropertyDeviceUID)
    }

    // MARK: - Core Audio Property Helpers

    private func readProperty<T>(
        _ objectID: AudioObjectID,
        selector: AudioObjectPropertySelector,
        scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal,
        element: AudioObjectPropertyElement = kAudioObjectPropertyElementMain,
        defaultValue: T
    ) -> T? {
        var status: OSStatus = noErr
        return readPropertyStatus(
            objectID,
            selector: selector,
            scope: scope,
            element: element,
            defaultValue: defaultValue,
            outStatus: &status
        )
    }

    private func readPropertyStatus<T>(
        _ objectID: AudioObjectID,
        selector: AudioObjectPropertySelector,
        scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal,
        element: AudioObjectPropertyElement = kAudioObjectPropertyElementMain,
        defaultValue: T,
        outStatus: inout OSStatus
    ) -> T? {
        var addr = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: scope,
            mElement: element
        )
        var value = defaultValue
        var dataSize = UInt32(MemoryLayout<T>.size)
        let status: OSStatus = withUnsafeMutableBytes(of: &value) { rawBuf in
            guard let base = rawBuf.baseAddress else { return kAudioHardwareUnspecifiedError }
            return AudioObjectGetPropertyData(objectID, &addr, 0, nil, &dataSize, base)
        }
        outStatus = status
        return status == noErr ? value : nil
    }

    private func readCFStringProperty(
        _ objectID: AudioObjectID,
        selector: AudioObjectPropertySelector,
        scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal,
        element: AudioObjectPropertyElement = kAudioObjectPropertyElementMain
    ) -> String? {
        var status: OSStatus = noErr
        return readCFStringPropertyStatus(
            objectID,
            selector: selector,
            scope: scope,
            element: element,
            outStatus: &status
        )
    }

    private func readCFStringPropertyStatus(
        _ objectID: AudioObjectID,
        selector: AudioObjectPropertySelector,
        scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal,
        element: AudioObjectPropertyElement = kAudioObjectPropertyElementMain,
        outStatus: inout OSStatus
    ) -> String? {
        var addr = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: scope,
            mElement: element
        )
        var ref: Unmanaged<CFString>?
        var dataSize = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        let status = AudioObjectGetPropertyData(objectID, &addr, 0, nil, &dataSize, &ref)
        outStatus = status
        guard status == noErr, let cfStr = ref?.takeRetainedValue() else { return nil }
        return cfStr as String
    }

    private func readPropertyArray<T>(
        _ objectID: AudioObjectID,
        selector: AudioObjectPropertySelector,
        scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal,
        element: AudioObjectPropertyElement = kAudioObjectPropertyElementMain
    ) -> [T] {
        var addr = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: scope,
            mElement: element
        )
        var dataSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(objectID, &addr, 0, nil, &dataSize) == noErr,
              dataSize > 0
        else {
            return []
        }
        let stride = MemoryLayout<T>.stride
        guard stride > 0 else { return [] }
        let count = Int(dataSize) / stride
        guard count > 0 else { return [] }

        let buf = UnsafeMutablePointer<T>.allocate(capacity: count)
        defer { buf.deallocate() }
        var actualSize = dataSize
        guard AudioObjectGetPropertyData(objectID, &addr, 0, nil, &actualSize, buf) == noErr else {
            return []
        }
        let actualCount = min(count, Int(actualSize) / stride)
        return Array(UnsafeBufferPointer(start: buf, count: actualCount))
    }

    // MARK: - Error Forwarding Helper

    private func reportError(code: String, fatal: Bool, message: String) {
        guard !shuttingDown, let handle = coreHandle else { return }
        let fatalFlag: Int32 = fatal ? 1 : 0
        code.withCString { codePtr in
            message.withCString { msgPtr in
                stenel_audio_report_error(handle, codePtr, fatalFlag, msgPtr)
            }
        }
    }
}
