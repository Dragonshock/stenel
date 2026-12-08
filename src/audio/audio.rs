//! D1: Tap-only single master-clock digital system audio ingress & front-end DSP.
//!
//! Architectural invariants:
//! - **Zero internal module dependencies** (no `crate::*` imports).
//! - **Tap-only single clock**: zero physical microphone ingress, zero dual-clock PLL,
//!   zero WebRTC AEC3 (`sonora`), zero speaker-audibility muting gate.
//! - **Hard real-time ingress (`AudioIngress::push_system`)**: strictly wait-free, zero heap
//!   allocations, zero locks, safe to invoke directly from Core Audio HAL `@convention(c)` IOProc.
//! - **Dedicated OS thread (`"st-audio-dsp"`, `QOS_CLASS_USER_INTERACTIVE`)**:
//!   - 200 ms stall watchdog injecting up to 90 synthetic silence frames (900 ms) + 4 s long-pause
//!     reset hint so pausing playback always flushes the final sentence cleanly without hanging;
//!   - Tolerant `mSampleTime` discontinuity / pause-resume / Seek / topology-rebuild detection
//!     with 4 ms raised-cosine anti-click fade-in;
//!   - Phase-safe stereo downmix (`rho_LR < -0.5` anti-phase hysteresis with 4 ms raised-cosine
//!     crossfade to the louder single channel; normal `0.5 * (L + R)` mid downmix);
//!   - Non-destructive level conditioning: 1st-order DC-Block HPF + `-1 dBFS` C²-smooth soft-knee
//!     peak limiter (strictly 1:1 linear below `-3 dBFS`, zero aggressive AGC pumping);
//!   - Dynamic sample-rate anti-aliasing resampling to 16 kHz mono 160 samples/10 ms
//!     (16 kHz passthrough, 48 kHz 93-tap Kaiser-windowed 3:1 FIR, any other rate via
//!     `rubato::FftFixedIn<f32>`);
//!   - Real-sample 2.5 s all-zero diagnostic isolated from synthetic watchdog silence.

use std::collections::VecDeque;
use std::f32::consts::PI as PI_F32;
use std::f64::consts::PI as PI_F64;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rtrb::{Consumer, Producer, RingBuffer};
use rubato::Resampler;

// ============================================================================
// Public Constants
// ============================================================================

/// Target internal PCM sample rate (Hz) shared across GTCRN sidechain, Silero VAD,
/// local streaming Paraformer, and cloud ASR.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Fixed 10 ms frame length emitted to D2 VAD (160 samples @ 16 kHz).
pub const VIDEO_FRAME_SAMPLES: usize = 160;

/// Exact duration of one `VideoAudioFrame` (ms).
pub const VIDEO_FRAME_MS: u64 = 10;

/// Silero VAD frame size at 16 kHz (32 ms = 512 samples).
pub const VAD_FRAME_SAMPLES: usize = 512;

/// IOProc stall watchdog threshold (ms): after 200 ms without a real audio block,
/// inject synthetic silence frames so D2 flushes the trailing sentence cleanly.
pub const PAUSE_WATCHDOG_MS: u64 = 200;

/// Maximum synthetic silence frames injected per stall: `90 * 10 ms = 900 ms`.
/// Strictly covers worst-case downstream latency: Hangover (640 ms) + GTCRN priming (16 ms)
/// + VAD 512-sample framing remainder (32 ms) + resampler buffer (<= 32 ms) = 720 ms + 180 ms margin.
pub const MAX_WATCHDOG_SILENCE_FRAMES: usize = 90;

/// Sustained stall duration (ms) at which D1 emits a single `long_pause_reset_hint` frame
/// instructing idle D2 to reset Silero LSTM + GTCRN states.
pub const WATCHDOG_LONG_PAUSE_RESET_MS: u64 = 4_000;

/// Sustained real all-zero audio window (ms) while target output is active before raising
/// the 3-root-cause `silent_zero_alarm` (TCC / subprocess mismatch / DRM).
pub const SILENT_ZERO_DIAG_MS: u64 = 2_500;

/// Minimum interval (ms) between repeated `silent_zero_alarm` edges within one session.
pub const SILENT_ZERO_REARM_MS: u64 = 30_000;

/// Anti-click raised-cosine fade duration at 16 kHz: 4 ms = 64 samples (within 3–5 ms spec).
pub const ANTI_CLICK_FADE_SAMPLES_16K: usize = 64;

/// Default per-channel SPSC ring buffer capacity (2 s @ 48 kHz = 96,000 samples/ch = 768 KB L+R).
pub const DEFAULT_RING_CAPACITY_FRAMES: usize = 48_000 * 2;

/// Default SPSC metadata ring capacity (blocks).
pub const DEFAULT_META_CAPACITY: usize = 512;

/// Default bounded output channel capacity (`VideoAudioFrame`s, 128 * 10 ms = 1.28 s).
pub const DEFAULT_OUTPUT_CHANNEL_CAPACITY: usize = 128;

// Stream event raw codes matching `include/emacs_video_sub_core.h` (zero `crate::` dependency).
const RAW_STREAM_EVENT_TOPOLOGY_REBUILD: u32 = 1;
const RAW_STREAM_EVENT_PAUSED: u32 = 2;
const RAW_STREAM_EVENT_RESUMED: u32 = 3;
const RAW_STREAM_EVENT_SEEK: u32 = 4;
const RAW_STREAM_EVENT_TARGETS_UPDATED: u32 = 5;

// 93-tap linear-phase Kaiser-windowed FIR 3:1 decimator (48 kHz -> 16 kHz).
const RATE_48K: u32 = 48_000;
const FRAME_48K_SAMPLES: usize = 480;
const DOWNSAMPLER_TAPS: usize = 93;
const DOWNSAMPLER_CUTOFF_HZ: f64 = 7_000.0;
const DOWNSAMPLER_KAISER_BETA: f64 = 7.5;

// Phase-safe downmix hysteresis parameters (blueprint §3.1.3).
const ANTI_PHASE_RHO_THRESHOLD: f64 = -0.5;
const IN_PHASE_RECOVERY_RHO_THRESHOLD: f64 = -0.2;
const ANTI_PHASE_ENTER_STREAK: u32 = 3;
const IN_PHASE_EXIT_STREAK: u32 = 5;
const PHASE_CORR_SUBBLOCK_MAX: usize = 512;
const PHASE_MIN_ENERGY: f64 = 1e-10;
const PHASE_XFADE_SECS: f64 = 0.004; // 4 ms raised-cosine crossfade

// Non-destructive conditioning constants (blueprint §3.1.3).
const DC_BLOCK_R: f32 = 0.997;
/// `-3 dBFS` soft-knee threshold (`10^(-3/20)`): strictly 1:1 linear pass-through below this level.
const LIMITER_KNEE: f32 = 0.707_945_76;
/// `-1 dBFS` asymptotic ceiling (`10^(-1/20)`): hard peak protection without AGC gain boost.
const LIMITER_CEILING: f32 = 0.891_250_9;
const LIMITER_HEADROOM: f32 = LIMITER_CEILING - LIMITER_KNEE;

// DSP thread sleep / metrics logging cadence.
const DSP_ACTIVE_WAIT_NS: i64 = 5_000_000; // 5 ms
const DSP_IDLE_SLEEP_WAIT_NS: i64 = 25_000_000; // 25 ms after long-pause sleep
const METRICS_PERIODIC_LOG_INTERVAL: Duration = Duration::from_secs(10);
const METRICS_CRITICAL_LOG_INTERVAL: Duration = Duration::from_secs(2);
const DSP_SCRATCH_CAPACITY: usize = 8_192;

// ============================================================================
// Public Types, Configuration & Metrics
// ============================================================================

/// Stream transient events emitted by the Swift Tap controller or detected by DSP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamEventKind {
    Unknown,
    TopologyRebuild,
    Paused,
    Resumed,
    Seek,
    TargetsUpdated,
}

impl From<u32> for StreamEventKind {
    fn from(raw: u32) -> Self {
        match raw {
            RAW_STREAM_EVENT_TOPOLOGY_REBUILD => Self::TopologyRebuild,
            RAW_STREAM_EVENT_PAUSED => Self::Paused,
            RAW_STREAM_EVENT_RESUMED => Self::Resumed,
            RAW_STREAM_EVENT_SEEK => Self::Seek,
            RAW_STREAM_EVENT_TARGETS_UPDATED => Self::TargetsUpdated,
            _ => Self::Unknown,
        }
    }
}

/// Configuration for Tap-only audio ingress, 16 kHz DSP conditioning, and pause watchdog.
#[derive(Debug, Clone)]
pub struct AudioConfig {
    pub target_sample_rate: u32,
    pub ring_capacity_frames: usize,
    pub meta_capacity: usize,
    pub output_channel_capacity: usize,
    pub pause_watchdog_ms: u64,
    pub max_watchdog_silence_frames: usize,
    pub long_pause_reset_ms: u64,
    pub silent_zero_diag_ms: u64,
    pub silent_zero_rearm_ms: u64,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            target_sample_rate: TARGET_SAMPLE_RATE,
            ring_capacity_frames: DEFAULT_RING_CAPACITY_FRAMES,
            meta_capacity: DEFAULT_META_CAPACITY,
            output_channel_capacity: DEFAULT_OUTPUT_CHANNEL_CAPACITY,
            pause_watchdog_ms: PAUSE_WATCHDOG_MS,
            max_watchdog_silence_frames: MAX_WATCHDOG_SILENCE_FRAMES,
            long_pause_reset_ms: WATCHDOG_LONG_PAUSE_RESET_MS,
            silent_zero_diag_ms: SILENT_ZERO_DIAG_MS,
            silent_zero_rearm_ms: SILENT_ZERO_REARM_MS,
        }
    }
}

/// Clean, artifact-free 10 ms (160-sample @ 16 kHz) mono audio frame passed from D1 to D2 VAD.
#[derive(Debug, Clone)]
pub struct VideoAudioFrame {
    /// 16 kHz mono raw PCM (phase-safe downmixed, DC-blocked, `-1 dBFS` soft-knee peak-limited).
    pub pcm_16k_f32: [f32; VIDEO_FRAME_SAMPLES],
    /// Core Audio Mach host timestamp in nanoseconds (`0` for synthetic watchdog frames).
    pub host_time_ns: u64,
    /// Short-term frame RMS in dBFS (`-200.0` for exact silence).
    pub rms_dbfs: f32,
    /// Strictly internal monotonic DSP clock in ms (`u64`, zero 2-hour overflow).
    /// NEVER emitted over IPC or rendered as a subtitle timestamp.
    pub internal_clock_ms: u64,
    /// `true` on `mSampleTime` discontinuity, `Seek`, or topology rebuild: instructs D2 to
    /// atomically seal any active utterance and reset streaming state before ingesting this frame.
    pub discontinuity: bool,
    /// `true` when injected by the 200 ms stall watchdog (isolated from real all-zero diagnostics).
    pub synthetic_silence: bool,
    /// `true` once when a stall reaches `long_pause_reset_ms` (4 s), prompting idle D2 to reset.
    pub long_pause_reset_hint: bool,
    /// Edge-triggered (rate-limited >= 30 s): `true` when target output is active yet real IOProc
    /// samples remain exact `0.0` for `>= 2,500 ms`.
    pub silent_zero_alarm: bool,
}

impl VideoAudioFrame {
    /// Borrow the 160-sample 16 kHz mono PCM slice.
    #[inline]
    pub fn samples(&self) -> &[f32; VIDEO_FRAME_SAMPLES] {
        &self.pcm_16k_f32
    }
}

/// Fixed-size `Copy` metadata pushed alongside each real-time Core Audio IOProc block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockMeta {
    pub frames: u32,
    pub has_right: bool,
    pub host_time_ns: u64,
    pub sample_time: f64,
    pub sample_rate: u32,
    pub generation: u32,
}

/// Point-in-time snapshot of all D1 real-time DSP counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AudioMetricsSnapshot {
    pub spsc_overruns: u64,
    pub dropped_output_frames: u64,
    pub processed_blocks: u64,
    pub processed_frames: u64,
    pub stale_generation_blocks: u64,
    pub discontinuities: u64,
    pub anti_phase_switches: u64,
    pub watchdog_silence_frames: u64,
    pub long_pause_resets: u64,
    pub silent_zero_alarms: u64,
    pub last_sample_rate: u32,
    pub last_generation: u32,
}

impl AudioMetricsSnapshot {
    /// Format a compact structured single-line diagnostic summary covering all D1 metrics.
    pub fn format_summary(&self) -> String {
        format!(
            "processed_blocks={} processed_frames={} spsc_overruns={} dropped_out={} stale_gen={} discontinuities={} anti_phase_switches={} watchdog_sil_frames={} long_pause_resets={} silent_zero_alarms={} sr={} gen={}",
            self.processed_blocks,
            self.processed_frames,
            self.spsc_overruns,
            self.dropped_output_frames,
            self.stale_generation_blocks,
            self.discontinuities,
            self.anti_phase_switches,
            self.watchdog_silence_frames,
            self.long_pause_resets,
            self.silent_zero_alarms,
            self.last_sample_rate,
            self.last_generation,
        )
    }

    /// Returns `true` if any fault or state-transition counter increased compared to `prev`.
    pub fn has_fault_delta(&self, prev: &Self) -> bool {
        self.spsc_overruns > prev.spsc_overruns
            || self.dropped_output_frames > prev.dropped_output_frames
            || self.stale_generation_blocks > prev.stale_generation_blocks
            || self.discontinuities > prev.discontinuities
            || self.anti_phase_switches > prev.anti_phase_switches
            || self.silent_zero_alarms > prev.silent_zero_alarms
    }

    fn has_critical_fault_delta(&self, prev: &Self) -> bool {
        self.spsc_overruns > prev.spsc_overruns
            || self.dropped_output_frames > prev.dropped_output_frames
            || self.silent_zero_alarms > prev.silent_zero_alarms
    }
}

/// Lock-free atomic metrics exported by D1 for structured logging and verification.
#[derive(Debug, Default)]
pub struct AudioMetrics {
    pub spsc_overruns: AtomicU64,
    pub dropped_output_frames: AtomicU64,
    pub processed_blocks: AtomicU64,
    pub processed_frames: AtomicU64,
    pub stale_generation_blocks: AtomicU64,
    pub discontinuities: AtomicU64,
    pub anti_phase_switches: AtomicU64,
    pub watchdog_silence_frames: AtomicU64,
    pub long_pause_resets: AtomicU64,
    pub silent_zero_alarms: AtomicU64,
    pub last_sample_rate: AtomicU32,
    pub last_generation: AtomicU32,
}

impl AudioMetrics {
    pub fn snapshot(&self) -> AudioMetricsSnapshot {
        AudioMetricsSnapshot {
            spsc_overruns: self.spsc_overruns.load(Ordering::Relaxed),
            dropped_output_frames: self.dropped_output_frames.load(Ordering::Relaxed),
            processed_blocks: self.processed_blocks.load(Ordering::Relaxed),
            processed_frames: self.processed_frames.load(Ordering::Relaxed),
            stale_generation_blocks: self.stale_generation_blocks.load(Ordering::Relaxed),
            discontinuities: self.discontinuities.load(Ordering::Relaxed),
            anti_phase_switches: self.anti_phase_switches.load(Ordering::Relaxed),
            watchdog_silence_frames: self.watchdog_silence_frames.load(Ordering::Relaxed),
            long_pause_resets: self.long_pause_resets.load(Ordering::Relaxed),
            silent_zero_alarms: self.silent_zero_alarms.load(Ordering::Relaxed),
            last_sample_rate: self.last_sample_rate.load(Ordering::Relaxed),
            last_generation: self.last_generation.load(Ordering::Relaxed),
        }
    }

    pub fn format_summary(&self) -> String {
        self.snapshot().format_summary()
    }
}

/// Allocate a standalone wait-free SPSC ring buffer pair.
pub fn create_system_ring_buffer(
    capacity_samples: usize,
) -> (rtrb::Producer<f32>, rtrb::Consumer<f32>) {
    rtrb::RingBuffer::new(capacity_samples.max(1024))
}

/// Build a fixed-ratio bandlimited FFT resampler targeting 16 kHz output (single mono channel).
pub fn build_fixed_resampler(
    input_sample_rate: usize,
    chunk_size: usize,
) -> Result<rubato::FftFixedIn<f32>, rubato::ResamplerConstructionError> {
    let sub_chunks = if chunk_size >= 256 { 2 } else { 1 };
    rubato::FftFixedIn::<f32>::new(
        input_sample_rate,
        TARGET_SAMPLE_RATE as usize,
        chunk_size.max(sub_chunks),
        sub_chunks,
        1,
    )
}

// ============================================================================
// macOS QoS Elevation & Wait-Free Darwin dispatch_semaphore Wake Signal
// ============================================================================

#[cfg(target_os = "macos")]
mod platform {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};

    const QOS_CLASS_USER_INTERACTIVE: libc::c_uint = 0x21;
    const DISPATCH_TIME_NOW: u64 = 0;

    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(
            qos_class: libc::c_uint,
            relative_priority: libc::c_int,
        ) -> libc::c_int;
        fn dispatch_semaphore_create(value: isize) -> *mut c_void;
        fn dispatch_semaphore_signal(dsema: *mut c_void) -> isize;
        fn dispatch_semaphore_wait(dsema: *mut c_void, timeout: u64) -> isize;
        fn dispatch_time(when: u64, delta: i64) -> u64;
        fn dispatch_release(object: *mut c_void);
    }

    pub(crate) fn elevate_dsp_thread_qos() {
        let _ = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
    }

    /// Wait-free IOProc -> `"st-audio-dsp"` wakeup primitive backed by Darwin `dispatch_semaphore`.
    /// When the DSP thread is active (`sleeping == false`), `notify()` executes a single atomic
    /// swap with zero syscalls and zero locks.
    pub(crate) struct WakeSignal {
        sem: *mut c_void,
        sleeping: AtomicBool,
    }

    unsafe impl Send for WakeSignal {}
    unsafe impl Sync for WakeSignal {}

    impl WakeSignal {
        pub(crate) fn new() -> Self {
            let sem = unsafe { dispatch_semaphore_create(0) };
            assert!(!sem.is_null(), "dispatch_semaphore_create returned null");
            Self {
                sem,
                sleeping: AtomicBool::new(false),
            }
        }

        #[inline]
        pub(crate) fn notify(&self) {
            if self.sleeping.swap(false, Ordering::AcqRel) {
                unsafe {
                    dispatch_semaphore_signal(self.sem);
                }
            }
        }

        #[inline]
        pub(crate) fn notify_force(&self) {
            self.sleeping.store(false, Ordering::Release);
            unsafe {
                dispatch_semaphore_signal(self.sem);
            }
        }

        #[inline]
        pub(crate) fn mark_sleeping(&self) {
            self.sleeping.store(true, Ordering::SeqCst);
        }

        #[inline]
        pub(crate) fn cancel_sleeping(&self) {
            self.sleeping.store(false, Ordering::Release);
        }

        #[inline]
        pub(crate) fn wait_timeout_ns(&self, timeout_ns: i64) {
            let deadline = unsafe { dispatch_time(DISPATCH_TIME_NOW, timeout_ns) };
            let _ = unsafe { dispatch_semaphore_wait(self.sem, deadline) };
            self.sleeping.store(false, Ordering::Release);
        }
    }

    impl Drop for WakeSignal {
        fn drop(&mut self) {
            if !self.sem.is_null() {
                unsafe {
                    dispatch_release(self.sem);
                }
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod platform {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    pub(crate) fn elevate_dsp_thread_qos() {}

    pub(crate) struct WakeSignal {
        sleeping: AtomicBool,
        mu: Mutex<bool>,
        cv: Condvar,
    }

    impl WakeSignal {
        pub(crate) fn new() -> Self {
            Self {
                sleeping: AtomicBool::new(false),
                mu: Mutex::new(false),
                cv: Condvar::new(),
            }
        }

        #[inline]
        pub(crate) fn notify(&self) {
            if self.sleeping.swap(false, Ordering::AcqRel) {
                if let Ok(mut notified) = self.mu.try_lock() {
                    *notified = true;
                    self.cv.notify_one();
                }
            }
        }

        #[inline]
        pub(crate) fn notify_force(&self) {
            self.sleeping.store(false, Ordering::Release);
            let mut notified = self.mu.lock().unwrap_or_else(|e| e.into_inner());
            *notified = true;
            self.cv.notify_one();
        }

        #[inline]
        pub(crate) fn mark_sleeping(&self) {
            self.sleeping.store(true, Ordering::SeqCst);
        }

        #[inline]
        pub(crate) fn cancel_sleeping(&self) {
            self.sleeping.store(false, Ordering::Release);
        }

        #[inline]
        pub(crate) fn wait_timeout_ns(&self, timeout_ns: i64) {
            let guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
            if !*guard {
                let (mut g, _) = self
                    .cv
                    .wait_timeout(guard, Duration::from_nanos(timeout_ns.max(0) as u64))
                    .unwrap_or_else(|e| e.into_inner());
                *g = false;
            }
            self.sleeping.store(false, Ordering::Release);
        }
    }
}

// ============================================================================
// Wait-Free SPSC Producer / Consumer Bridge (IOProc <-> "st-audio-dsp")
// ============================================================================

struct SystemProducerSlot {
    left: Producer<f32>,
    right: Producer<f32>,
    meta: Producer<BlockMeta>,
}

/// Wait-free, lock-free exclusive cell for a single real-time producer thread.
/// Never blocks or spins: if re-entered concurrently, `try_borrow_mut` returns `None` immediately.
struct WaitFreeSlot<T> {
    busy: AtomicBool,
    inner: std::cell::UnsafeCell<T>,
}

unsafe impl<T: Send> Send for WaitFreeSlot<T> {}
unsafe impl<T: Send> Sync for WaitFreeSlot<T> {}

struct WaitFreeGuard<'a, T> {
    slot: &'a WaitFreeSlot<T>,
}

impl<T> std::ops::Deref for WaitFreeGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        unsafe { &*self.slot.inner.get() }
    }
}

impl<T> std::ops::DerefMut for WaitFreeGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { &mut *self.slot.inner.get() }
    }
}

impl<T> Drop for WaitFreeGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        self.slot.busy.store(false, Ordering::Release);
    }
}

impl<T> WaitFreeSlot<T> {
    fn new(val: T) -> Self {
        Self {
            busy: AtomicBool::new(false),
            inner: std::cell::UnsafeCell::new(val),
        }
    }

    #[inline]
    fn try_borrow_mut(&self) -> Option<WaitFreeGuard<'_, T>> {
        if self.busy.swap(true, Ordering::Acquire) {
            None
        } else {
            Some(WaitFreeGuard { slot: self })
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum ControlSignal {
    StreamEvent { kind: StreamEventKind, generation: u32 },
    TccSilentZeroSuspected(bool),
}

struct AudioBridgeShared {
    capturing: AtomicBool,
    target_output_running: AtomicBool,
    has_control_signals: AtomicBool,
    control_queue: Mutex<VecDeque<ControlSignal>>,
    wake: platform::WakeSignal,
    metrics: Arc<AudioMetrics>,
}

impl AudioBridgeShared {
    fn push_control(&self, sig: ControlSignal) {
        {
            let mut q = self.control_queue.lock().unwrap_or_else(|e| e.into_inner());
            if q.len() >= 128 {
                q.pop_front();
            }
            q.push_back(sig);
            self.has_control_signals.store(true, Ordering::Release);
        }
        self.wake.notify_force();
    }

    fn drain_controls(&self, dst: &mut Vec<ControlSignal>) {
        if !self.has_control_signals.swap(false, Ordering::AcqRel) {
            return;
        }
        let mut q = self.control_queue.lock().unwrap_or_else(|e| e.into_inner());
        while let Some(sig) = q.pop_front() {
            dst.push(sig);
        }
    }
}

/// Hard real-time system audio ingress endpoint owned permanently by `EvsCoreHandle`.
///
/// [`AudioIngress::push_system`] is strictly zero-allocation, zero-lock, wait-free, and safe
/// to call directly from Core Audio HAL `@convention(c)` `IOProc` callbacks.
pub struct AudioIngress {
    system: WaitFreeSlot<SystemProducerSlot>,
    shared: Arc<AudioBridgeShared>,
}

impl AudioIngress {
    /// Enable or disable accepting samples from Core Audio `IOProc` callbacks.
    #[inline]
    pub fn set_capturing(&self, enabled: bool) {
        self.shared.capturing.store(enabled, Ordering::Release);
        if enabled {
            self.shared.wake.notify_force();
        }
    }

    #[inline]
    pub fn is_capturing(&self) -> bool {
        self.shared.capturing.load(Ordering::Acquire)
    }

    /// Update whether any targeted audio process currently has `IsRunningOutput == 1`.
    /// Must be set `false` when Swift is in `waitingForTarget` to suppress false TCC alarms.
    #[inline]
    pub fn set_target_output_running(&self, running: bool) {
        self.shared
            .target_output_running
            .store(running, Ordering::Release);
    }

    #[inline]
    pub fn is_target_output_running(&self) -> bool {
        self.shared.target_output_running.load(Ordering::Acquire)
    }

    /// Non-RT control-queue entry for reporting stream lifecycle / Seek / pause / rebuild events.
    pub fn report_stream_event(&self, kind: StreamEventKind, generation: u32) {
        self.shared
            .push_control(ControlSignal::StreamEvent { kind, generation });
    }

    /// Non-RT control-queue entry for reporting Swift-side TCC silent-zero suspicion.
    pub fn report_tcc_silent_zero(&self, suspected: bool) {
        self.shared
            .push_control(ControlSignal::TccSilentZeroSuspected(suspected));
    }

    /// Hard real-time Core Audio Process Tap push entry (zero alloc, zero lock, wait-free).
    ///
    /// - `left_samples`: non-empty normalized float32 slice.
    /// - `right_samples`: `Some` for stereo planar (must have length >= `left_samples.len()`),
    ///   or `None` for mono streams.
    /// - `sample_time`: `AudioTimeStamp.mSampleTime` (`f64::NAN` when invalid).
    #[inline]
    pub fn push_system(
        &self,
        left_samples: &[f32],
        right_samples: Option<&[f32]>,
        host_time_ns: u64,
        sample_time: f64,
        sample_rate: u32,
        generation: u32,
    ) -> bool {
        if !self.shared.capturing.load(Ordering::Acquire)
            || left_samples.is_empty()
            || sample_rate == 0
        {
            return false;
        }
        let frames = left_samples.len();
        let right_slice = match right_samples {
            Some(r) if r.len() >= frames => Some(&r[..frames]),
            Some(_) => return false,
            None => None,
        };

        let Some(mut prod) = self.system.try_borrow_mut() else {
            self.shared
                .metrics
                .spsc_overruns
                .fetch_add(1, Ordering::Relaxed);
            return false;
        };

        let meta_free = prod.meta.slots();
        let has_right = right_slice.is_some();
        if prod.left.slots() < frames
            || (has_right && prod.right.slots() < frames)
            || meta_free < 1
        {
            self.shared
                .metrics
                .spsc_overruns
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }

        let was_empty = meta_free == prod.meta.buffer().capacity();
        // Publish samples BEFORE metadata so any popped `BlockMeta` guarantees sample visibility.
        if prod.left.push_entire_slice(left_samples).is_err() {
            self.shared
                .metrics
                .spsc_overruns
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if let Some(r) = right_slice
            && prod.right.push_entire_slice(r).is_err()
        {
            self.shared
                .metrics
                .spsc_overruns
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }

        let meta = BlockMeta {
            frames: frames as u32,
            has_right,
            host_time_ns,
            sample_time,
            sample_rate,
            generation,
        };
        let _ = prod.meta.push(meta);

        if was_empty {
            self.shared.wake.notify();
        }
        true
    }

    /// Read shared atomic DSP metrics.
    pub fn metrics(&self) -> &Arc<AudioMetrics> {
        &self.shared.metrics
    }
}

/// Consumer half of the wait-free SPSC audio bridge, moved into `"st-audio-dsp"` per active session
/// and reclaimed cleanly on `AudioThreadHandle::stop_and_join`.
pub struct AudioConsumers {
    left: Consumer<f32>,
    right: Consumer<f32>,
    meta: Consumer<BlockMeta>,
    shared: Arc<AudioBridgeShared>,
}

impl AudioConsumers {
    /// Discard all buffered samples, metadata, and stale control signals (call while stopped).
    pub fn drain_stale(&mut self) {
        while self.meta.pop().is_ok() {}
        let nl = self.left.slots();
        if nl > 0
            && let Ok(chunk) = self.left.read_chunk(nl)
        {
            chunk.commit_all();
        }
        let nr = self.right.slots();
        if nr > 0
            && let Ok(chunk) = self.right.read_chunk(nr)
        {
            chunk.commit_all();
        }
        let mut discard = Vec::new();
        self.shared.drain_controls(&mut discard);
    }

    #[inline]
    fn has_data(&self) -> bool {
        !self.meta.is_empty() || self.shared.has_control_signals.load(Ordering::Acquire)
    }

    /// Borrow shared atomic DSP metrics.
    pub fn metrics(&self) -> &Arc<AudioMetrics> {
        &self.shared.metrics
    }
}

/// Create a matched pair of wait-free [`AudioIngress`] and [`AudioConsumers`] sized by `config`.
pub fn create_audio_bridge(config: &AudioConfig) -> (AudioIngress, AudioConsumers) {
    let sample_cap = config.ring_capacity_frames.max(4_096);
    let meta_cap = config.meta_capacity.max(64);
    let (l_p, l_c) = RingBuffer::<f32>::new(sample_cap);
    let (r_p, r_c) = RingBuffer::<f32>::new(sample_cap);
    let (m_p, m_c) = RingBuffer::<BlockMeta>::new(meta_cap);

    let shared = Arc::new(AudioBridgeShared {
        capturing: AtomicBool::new(false),
        target_output_running: AtomicBool::new(false),
        has_control_signals: AtomicBool::new(false),
        control_queue: Mutex::new(VecDeque::with_capacity(32)),
        wake: platform::WakeSignal::new(),
        metrics: Arc::new(AudioMetrics::default()),
    });

    let ingress = AudioIngress {
        system: WaitFreeSlot::new(SystemProducerSlot {
            left: l_p,
            right: r_p,
            meta: m_p,
        }),
        shared: Arc::clone(&shared),
    };

    let consumers = AudioConsumers {
        left: l_c,
        right: r_c,
        meta: m_c,
        shared,
    };

    (ingress, consumers)
}

/// Convenience constructor using [`AudioConfig::default`].
pub fn create_default_audio_bridge() -> (AudioIngress, AudioConsumers) {
    create_audio_bridge(&AudioConfig::default())
}

// ============================================================================
// Pure DSP Building Blocks (Zero Hot-Path Allocations)
// ============================================================================

/// Replace non-finite (`NaN`/`±Inf`) samples with `0.0` so malformed FFI input cannot poison IIR/FIR.
#[inline]
fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// Compute short-term RMS in dBFS for a 160-sample frame (`-200.0` for exact silence).
#[inline]
pub fn frame_rms_dbfs(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -200.0;
    }
    let mut sum_sq = 0.0f64;
    for &s in samples {
        let v = if s.is_finite() { s as f64 } else { 0.0 };
        sum_sq += v * v;
    }
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if rms > 1e-10 {
        (20.0 * rms.log10()) as f32
    } else {
        -200.0
    }
}

/// 1st-order DC-Block high-pass filter: `y[n] = x[n] - x[n-1] + 0.997 * y[n-1]`.
/// At 16 kHz this places `-3 dB` near `7.64 Hz`, removing Seek/transcode DC bias transparently.
#[derive(Debug, Clone, Default)]
pub struct DcBlocker {
    prev_x: f32,
    prev_y: f32,
}

impl DcBlocker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.prev_x = 0.0;
        self.prev_y = 0.0;
    }

    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let clean_x = sanitize_sample(x);
        let y = clean_x - self.prev_x + DC_BLOCK_R * self.prev_y;
        self.prev_x = clean_x;
        self.prev_y = if y.is_finite() { y } else { 0.0 };
        self.prev_y
    }

    #[inline]
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            *s = self.process_sample(*s);
        }
    }
}

/// Non-destructive `-1 dBFS` C²-smooth soft-knee peak limiter (ZERO AGC gain boost).
///
/// - `|x| <= -3 dBFS (~0.70795)`: strictly 1:1 linear pass-through (`output == x`).
/// - `|x| >  -3 dBFS`: smooth `tanh` compression asymptotically bounded at `-1 dBFS (~0.89125)`.
#[inline]
pub fn soft_knee_limit_sample(x: f32) -> f32 {
    let clean = sanitize_sample(x);
    let abs = clean.abs();
    if abs <= LIMITER_KNEE {
        clean
    } else {
        let excess = abs - LIMITER_KNEE;
        let limited = LIMITER_KNEE + LIMITER_HEADROOM * (excess / LIMITER_HEADROOM).tanh();
        limited.copysign(clean)
    }
}

/// Active channel selection mode for [`PhaseSafeDownmixer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownmixMode {
    /// Normal stereo mid downmix: `0.5 * (L + R)`.
    MidSum,
    /// Anti-phase fallback selecting left channel only.
    LeftOnly,
    /// Anti-phase fallback selecting right channel only.
    RightOnly,
}

/// Phase-safe stereo-to-mono downmixer protecting against inverted-polarity stereo cancellation.
///
/// Computes normalized L/R cross-correlation `rho_LR` per sub-block:
/// - `>= 3` active blocks with `rho_LR < -0.5`: smoothly crossfades (4 ms raised-cosine) to the
///   higher-energy single channel (`LeftOnly` or `RightOnly`).
/// - `>= 5` active blocks with `rho_LR > -0.2`: smoothly crossfades (4 ms raised-cosine) back to
///   `0.5 * (L + R)`.
#[derive(Debug, Clone)]
pub struct PhaseSafeDownmixer {
    mode: DownmixMode,
    prev_mode: DownmixMode,
    anti_phase_streak: u32,
    in_phase_streak: u32,
    xfade_pos: usize,
    xfade_len: usize,
    switches: u64,
}

impl PhaseSafeDownmixer {
    pub fn new() -> Self {
        Self {
            mode: DownmixMode::MidSum,
            prev_mode: DownmixMode::MidSum,
            anti_phase_streak: 0,
            in_phase_streak: 0,
            xfade_pos: 0,
            xfade_len: 0,
            switches: 0,
        }
    }

    pub fn reset(&mut self) {
        self.mode = DownmixMode::MidSum;
        self.prev_mode = DownmixMode::MidSum;
        self.anti_phase_streak = 0;
        self.in_phase_streak = 0;
        self.xfade_pos = 0;
        self.xfade_len = 0;
    }

    pub fn mode(&self) -> DownmixMode {
        self.mode
    }

    pub fn switches(&self) -> u64 {
        self.switches
    }

    #[inline]
    fn sample_for_mode(mode: DownmixMode, l: f32, r: f32) -> f32 {
        match mode {
            DownmixMode::MidSum => 0.5 * (l + r),
            DownmixMode::LeftOnly => l,
            DownmixMode::RightOnly => r,
        }
    }

    /// Downmix planar `(left, right)` into `out` (appends `left.len()` mono samples).
    /// Returns the number of mode switches into anti-phase single-channel fallback during this call.
    pub fn process_stereo(
        &mut self,
        left: &[f32],
        right: &[f32],
        sample_rate: u32,
        out: &mut Vec<f32>,
    ) -> u64 {
        debug_assert_eq!(left.len(), right.len());
        let before_switches = self.switches;
        out.reserve(left.len());

        let sr = sample_rate.max(8_000);
        let xfade_samples = ((sr as f64 * PHASE_XFADE_SECS).round() as usize).max(1);

        let mut offset = 0usize;
        while offset < left.len() {
            let end = (offset + PHASE_CORR_SUBBLOCK_MAX).min(left.len());
            let l_sub = &left[offset..end];
            let r_sub = &right[offset..end];

            let mut sum_lr = 0.0f64;
            let mut sum_l2 = 0.0f64;
            let mut sum_r2 = 0.0f64;
            for (&ls, &rs) in l_sub.iter().zip(r_sub.iter()) {
                let l = sanitize_sample(ls) as f64;
                let r = sanitize_sample(rs) as f64;
                sum_lr += l * r;
                sum_l2 += l * l;
                sum_r2 += r * r;
            }

            if sum_l2 + sum_r2 >= PHASE_MIN_ENERGY {
                let rho = sum_lr / ((sum_l2 * sum_r2).sqrt() + 1e-12);
                match self.mode {
                    DownmixMode::MidSum => {
                        if rho < ANTI_PHASE_RHO_THRESHOLD {
                            self.anti_phase_streak = self.anti_phase_streak.saturating_add(1);
                            if self.anti_phase_streak >= ANTI_PHASE_ENTER_STREAK {
                                let target = if sum_l2 >= sum_r2 {
                                    DownmixMode::LeftOnly
                                } else {
                                    DownmixMode::RightOnly
                                };
                                self.prev_mode = self.mode;
                                self.mode = target;
                                self.xfade_pos = 0;
                                self.xfade_len = xfade_samples;
                                self.anti_phase_streak = 0;
                                self.in_phase_streak = 0;
                                self.switches = self.switches.saturating_add(1);
                            }
                        } else {
                            self.anti_phase_streak = 0;
                        }
                    }
                    DownmixMode::LeftOnly | DownmixMode::RightOnly => {
                        if rho > IN_PHASE_RECOVERY_RHO_THRESHOLD {
                            self.in_phase_streak = self.in_phase_streak.saturating_add(1);
                            if self.in_phase_streak >= IN_PHASE_EXIT_STREAK {
                                self.prev_mode = self.mode;
                                self.mode = DownmixMode::MidSum;
                                self.xfade_pos = 0;
                                self.xfade_len = xfade_samples;
                                self.anti_phase_streak = 0;
                                self.in_phase_streak = 0;
                            }
                        } else {
                            self.in_phase_streak = 0;
                        }
                    }
                }
            }

            for (&ls, &rs) in l_sub.iter().zip(r_sub.iter()) {
                let l = sanitize_sample(ls);
                let r = sanitize_sample(rs);
                let sample = if self.xfade_pos < self.xfade_len {
                    let frac = (self.xfade_pos + 1) as f32 / self.xfade_len as f32;
                    let alpha = 0.5 * (1.0 - (PI_F32 * frac).cos());
                    self.xfade_pos += 1;
                    let old_s = Self::sample_for_mode(self.prev_mode, l, r);
                    let new_s = Self::sample_for_mode(self.mode, l, r);
                    (1.0 - alpha) * old_s + alpha * new_s
                } else {
                    Self::sample_for_mode(self.mode, l, r)
                };
                out.push(sample);
            }

            offset = end;
        }

        self.switches - before_switches
    }
}

impl Default for PhaseSafeDownmixer {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Stateful 93-Tap Kaiser-Windowed 3:1 Anti-Aliasing FIR Decimator (48k -> 16k)
// ============================================================================

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half_x = 0.5 * x;
    for k in 1..30 {
        let ratio = half_x / (k as f64);
        term *= ratio * ratio;
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }
    sum
}

fn design_kaiser_lowpass<const N: usize>(cutoff_hz: f64, sample_rate_hz: f64, beta: f64) -> [f32; N] {
    let mut coeffs = [0.0f64; N];
    let half = (N - 1) as f64 * 0.5;
    let fc = cutoff_hz / sample_rate_hz;
    let inv_i0_beta = 1.0 / bessel_i0(beta);
    let mut sum = 0.0;

    for (n, c) in coeffs.iter_mut().enumerate() {
        let k = n as f64 - half;
        let sinc = if k.abs() < 1e-12 {
            2.0 * fc
        } else {
            (2.0 * PI_F64 * fc * k).sin() / (PI_F64 * k)
        };
        let u = k / half;
        let w = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) * inv_i0_beta;
        *c = sinc * w;
        sum += *c;
    }

    let mut out = [0.0f32; N];
    let inv_sum = 1.0 / sum;
    for (o, c) in out.iter_mut().zip(coeffs.iter()) {
        *o = (*c * inv_sum) as f32;
    }
    out
}

/// Stateful 93-tap linear-phase FIR 3:1 decimator (48 kHz -> 16 kHz mono, zero heap allocation).
/// Cutoff 7.0 kHz (-6 dB), > 89 dB stopband attenuation across 8.5..24 kHz.
pub struct Downsampler3To1 {
    coeffs: [f32; DOWNSAMPLER_TAPS],
    buf: [f32; (DOWNSAMPLER_TAPS - 1) + FRAME_48K_SAMPLES],
}

impl Downsampler3To1 {
    pub fn new() -> Self {
        Self {
            coeffs: design_kaiser_lowpass::<DOWNSAMPLER_TAPS>(
                DOWNSAMPLER_CUTOFF_HZ,
                RATE_48K as f64,
                DOWNSAMPLER_KAISER_BETA,
            ),
            buf: [0.0; (DOWNSAMPLER_TAPS - 1) + FRAME_48K_SAMPLES],
        }
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
    }

    /// Filter and decimate strictly 480 samples (48 kHz) into 160 samples (16 kHz).
    #[inline]
    pub fn process_frame(
        &mut self,
        input_48k: &[f32; FRAME_48K_SAMPLES],
        output_16k: &mut [f32; VIDEO_FRAME_SAMPLES],
    ) {
        const HIST: usize = DOWNSAMPLER_TAPS - 1;
        self.buf[HIST..HIST + FRAME_48K_SAMPLES].copy_from_slice(input_48k);

        for (k, out_sample) in output_16k.iter_mut().enumerate() {
            let base = k * 3;
            let slice = &self.buf[base..base + DOWNSAMPLER_TAPS];
            let mut acc = 0.0f32;
            for (x, h) in slice.iter().zip(self.coeffs.iter()) {
                acc += *x * *h;
            }
            *out_sample = acc;
        }

        self.buf
            .copy_within(FRAME_48K_SAMPLES..HIST + FRAME_48K_SAMPLES, 0);
    }
}

impl Default for Downsampler3To1 {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Dynamic Multi-Rate Resampler Stage -> 16 kHz Mono (Zero Hot-Path Allocs)
// ============================================================================

enum ResamplerMode {
    Passthrough16k,
    Fir3To1From48k {
        fir: Box<Downsampler3To1>,
        in_buf: Vec<f32>,
        in_len: usize,
        frame_out: [f32; VIDEO_FRAME_SAMPLES],
    },
    FftFixed {
        resampler: rubato::FftFixedIn<f32>,
        chunk_size: usize,
        in_buf: Vec<f32>,
        in_len: usize,
        out_buf: Vec<Vec<f32>>,
    },
}

struct DynamicResampler {
    input_sr: u32,
    mode: ResamplerMode,
}

fn choose_fft_chunk_size(input_sr: u32) -> (usize, usize) {
    // Choose a low-latency (~10 ms) chunk size compatible with FftFixedIn across standard rates
    // (22.05, 24, 32, 44.1, 88.2, 96, 176.4, 192 kHz).
    let sr = input_sr as usize;
    match input_sr {
        44_100 => (441, 1),
        88_200 => (882, 2),
        176_400 => (1_764, 2),
        22_050 => (441, 1),
        24_000 => (240, 2),
        32_000 => (320, 2),
        96_000 => (960, 2),
        192_000 => (1_920, 2),
        _ => {
            let ten_ms = (sr / 100).max(160);
            (ten_ms, 1)
        }
    }
}

impl DynamicResampler {
    fn new(input_sr: u32) -> Self {
        let mut r = Self {
            input_sr: 0,
            mode: ResamplerMode::Passthrough16k,
        };
        r.reconfigure(input_sr);
        r
    }

    fn input_sample_rate(&self) -> u32 {
        self.input_sr
    }

    fn reconfigure(&mut self, input_sr: u32) {
        let sr = if input_sr == 0 {
            RATE_48K
        } else {
            input_sr.clamp(8_000, 192_000)
        };
        self.input_sr = sr;

        if sr == TARGET_SAMPLE_RATE {
            self.mode = ResamplerMode::Passthrough16k;
        } else if sr == RATE_48K {
            self.mode = ResamplerMode::Fir3To1From48k {
                fir: Box::new(Downsampler3To1::new()),
                in_buf: vec![0.0; FRAME_48K_SAMPLES],
                in_len: 0,
                frame_out: [0.0; VIDEO_FRAME_SAMPLES],
            };
        } else {
            let (chunk_size, sub_chunks) = choose_fft_chunk_size(sr);
            match rubato::FftFixedIn::<f32>::new(
                sr as usize,
                TARGET_SAMPLE_RATE as usize,
                chunk_size,
                sub_chunks,
                1,
            ) {
                Ok(resampler) => {
                    let out_buf = resampler.output_buffer_allocate(true);
                    self.mode = ResamplerMode::FftFixed {
                        resampler,
                        chunk_size,
                        in_buf: vec![0.0; chunk_size],
                        in_len: 0,
                        out_buf,
                    };
                }
                Err(err) => {
                    eprintln!(
                        "st-audio-dsp: FftFixedIn init failed for sr={sr}, falling back to passthrough: {err}"
                    );
                    self.mode = ResamplerMode::Passthrough16k;
                }
            }
        }
    }

    fn reset(&mut self) {
        match &mut self.mode {
            ResamplerMode::Passthrough16k => {}
            ResamplerMode::Fir3To1From48k { fir, in_len, .. } => {
                fir.reset();
                *in_len = 0;
            }
            ResamplerMode::FftFixed {
                resampler, in_len, ..
            } => {
                resampler.reset();
                *in_len = 0;
            }
        }
    }

    /// Push mono samples at `self.input_sr` and append 16 kHz output samples into `out_16k`.
    fn push(&mut self, mono_in: &[f32], out_16k: &mut Vec<f32>) {
        match &mut self.mode {
            ResamplerMode::Passthrough16k => {
                out_16k.extend_from_slice(mono_in);
            }
            ResamplerMode::Fir3To1From48k {
                fir,
                in_buf,
                in_len,
                frame_out,
            } => {
                let mut offset = 0usize;
                while offset < mono_in.len() {
                    let take = (FRAME_48K_SAMPLES - *in_len).min(mono_in.len() - offset);
                    in_buf[*in_len..*in_len + take]
                        .copy_from_slice(&mono_in[offset..offset + take]);
                    *in_len += take;
                    offset += take;
                    if *in_len == FRAME_48K_SAMPLES {
                        let arr: &[f32; FRAME_48K_SAMPLES] = in_buf
                            .as_slice()
                            .try_into()
                            .expect("exact 480-sample staging buffer");
                        fir.process_frame(arr, frame_out);
                        out_16k.extend_from_slice(frame_out);
                        *in_len = 0;
                    }
                }
            }
            ResamplerMode::FftFixed {
                resampler,
                chunk_size,
                in_buf,
                in_len,
                out_buf,
            } => {
                let mut offset = 0usize;
                while offset < mono_in.len() {
                    let take = (*chunk_size - *in_len).min(mono_in.len() - offset);
                    in_buf[*in_len..*in_len + take]
                        .copy_from_slice(&mono_in[offset..offset + take]);
                    *in_len += take;
                    offset += take;
                    if *in_len == *chunk_size {
                        let input_slice = [&in_buf[..*chunk_size]];
                        if let Ok((_in_used, out_produced)) =
                            resampler.process_into_buffer(&input_slice, out_buf, None)
                        {
                            out_16k.extend_from_slice(&out_buf[0][..out_produced]);
                        }
                        *in_len = 0;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Core Synchronous DSP Processor (Used by "st-audio-dsp" & Deterministic Unit Tests)
// ============================================================================

/// Stateful single-clock video audio DSP processor transforming raw Core Audio Process Tap blocks
/// into 16 kHz mono [`VideoAudioFrame`]s (160 samples / 10 ms).
pub struct AudioProcessor {
    config: AudioConfig,
    metrics: Arc<AudioMetrics>,
    downmixer: PhaseSafeDownmixer,
    resampler: DynamicResampler,
    dc_blocker: DcBlocker,

    // Reusable scratch buffers (zero hot-path allocations after warm-up).
    mono_scratch: Vec<f32>,
    resampled_16k: Vec<f32>,
    out_fifo_16k: VecDeque<f32>,

    // Stream timeline & discontinuity tracking (strictly u64 / f64 for > 2-hour stability).
    latest_generation: Option<u32>,
    prev_sample_time: Option<f64>,
    expected_next_sample_time: Option<f64>,
    internal_clock_ms: u64,
    last_host_time_ns: u64,
    received_any_real_block: bool,

    // Anti-click 4 ms raised-cosine fade-in state (0..=64 samples at 16 kHz).
    fade_in_pos: usize,
    fade_in_active: bool,

    // Pending one-shot frame flags.
    pending_discontinuity: bool,
    pending_silent_zero_alarm: bool,

    // Real-sample all-zero 3-root-cause diagnostic (strictly isolated from synthetic silence).
    consecutive_zero_ms: f64,
    last_zero_alarm_clock_ms: Option<u64>,
}

impl AudioProcessor {
    pub fn new(config: AudioConfig, metrics: Arc<AudioMetrics>) -> Self {
        Self {
            config,
            metrics,
            downmixer: PhaseSafeDownmixer::new(),
            resampler: DynamicResampler::new(RATE_48K),
            dc_blocker: DcBlocker::new(),
            mono_scratch: Vec::with_capacity(DSP_SCRATCH_CAPACITY),
            resampled_16k: Vec::with_capacity(DSP_SCRATCH_CAPACITY),
            out_fifo_16k: VecDeque::with_capacity(VIDEO_FRAME_SAMPLES * 16),
            latest_generation: None,
            prev_sample_time: None,
            expected_next_sample_time: None,
            internal_clock_ms: 0,
            last_host_time_ns: 0,
            received_any_real_block: false,
            fade_in_pos: 0,
            fade_in_active: false,
            pending_discontinuity: false,
            pending_silent_zero_alarm: false,
            consecutive_zero_ms: 0.0,
            last_zero_alarm_clock_ms: None,
        }
    }

    pub fn internal_clock_ms(&self) -> u64 {
        self.internal_clock_ms
    }

    pub fn downmix_mode(&self) -> DownmixMode {
        self.downmixer.mode()
    }

    pub fn has_received_real_block(&self) -> bool {
        self.received_any_real_block
    }

    /// Trigger anti-click 4 ms raised-cosine fade-in for the next 64 samples at 16 kHz.
    pub fn arm_anti_click_fade_in(&mut self) {
        self.fade_in_pos = 0;
        self.fade_in_active = true;
    }

    fn reset_signal_chain_for_discontinuity(&mut self) {
        self.resampler.reset();
        self.dc_blocker.reset();
        self.out_fifo_16k.clear();
        self.arm_anti_click_fade_in();
        self.pending_discontinuity = true;
        self.metrics.discontinuities.fetch_add(1, Ordering::Relaxed);
    }

    /// Handle an out-of-band Swift control-plane stream event.
    /// May emit an immediate discontinuity pulse frame on `Seek` so D2 seals the pre-Seek utterance
    /// even if playback pauses immediately after seeking.
    pub fn handle_stream_event(
        &mut self,
        kind: StreamEventKind,
        generation: u32,
        out_frames: &mut Vec<VideoAudioFrame>,
    ) {
        match kind {
            StreamEventKind::Seek => {
                self.prev_sample_time = None;
                self.expected_next_sample_time = None;
                self.reset_signal_chain_for_discontinuity();
                if self.received_any_real_block {
                    // Emit an immediate 10 ms synthetic discontinuity frame so D2 closes any
                    // active pre-Seek utterance without waiting for post-Seek audio.
                    self.emit_synthetic_frame(true, false, out_frames);
                    self.pending_discontinuity = false;
                }
            }
            StreamEventKind::TopologyRebuild => {
                if generation > 0 {
                    self.latest_generation = Some(
                        self.latest_generation
                            .map_or(generation, |g| g.max(generation)),
                    );
                    self.metrics
                        .last_generation
                        .store(generation, Ordering::Relaxed);
                }
                self.prev_sample_time = None;
                self.expected_next_sample_time = None;
                self.reset_signal_chain_for_discontinuity();
            }
            StreamEventKind::Resumed => {
                self.prev_sample_time = None;
                self.expected_next_sample_time = None;
                self.arm_anti_click_fade_in();
            }
            StreamEventKind::Paused
            | StreamEventKind::TargetsUpdated
            | StreamEventKind::Unknown => {}
        }
    }

    /// Handle a Swift-side TCC silent-zero diagnostic report (rate-limited).
    pub fn handle_tcc_silent_zero(&mut self, suspected: bool) {
        if suspected {
            self.maybe_raise_silent_zero_alarm();
        } else {
            self.consecutive_zero_ms = 0.0;
        }
    }

    fn maybe_raise_silent_zero_alarm(&mut self) {
        let can_emit = match self.last_zero_alarm_clock_ms {
            None => true,
            Some(prev) => {
                self.internal_clock_ms.saturating_sub(prev) >= self.config.silent_zero_rearm_ms
            }
        };
        if can_emit {
            self.pending_silent_zero_alarm = true;
            self.last_zero_alarm_clock_ms = Some(self.internal_clock_ms);
            self.metrics
                .silent_zero_alarms
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Process one real Core Audio Process Tap block and append zero or more 10 ms
    /// [`VideoAudioFrame`]s into `out_frames`.
    pub fn process_real_block(
        &mut self,
        left: &[f32],
        right: Option<&[f32]>,
        meta: BlockMeta,
        target_output_running: bool,
        out_frames: &mut Vec<VideoAudioFrame>,
    ) {
        if left.is_empty() || meta.sample_rate == 0 {
            return;
        }

        // 1. Stale generation check: drop cross-topology blocks older than `latest_generation`.
        let mut generation_bumped = false;
        if let Some(latest) = self.latest_generation {
            if meta.generation < latest {
                self.metrics
                    .stale_generation_blocks
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            if meta.generation > latest {
                self.latest_generation = Some(meta.generation);
                generation_bumped = true;
            }
        } else {
            self.latest_generation = Some(meta.generation);
        }
        self.metrics
            .last_generation
            .store(meta.generation, Ordering::Relaxed);
        self.metrics
            .processed_blocks
            .fetch_add(1, Ordering::Relaxed);
        let is_first_block = !self.received_any_real_block;
        self.received_any_real_block = true;
        self.last_host_time_ns = meta.host_time_ns;

        // 2. Real-sample all-zero 3-root-cause diagnostic (pre-downmix, strictly real blocks only).
        let mut max_abs = 0.0f32;
        for &s in left {
            let a = sanitize_sample(s).abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if let Some(r) = right {
            for &s in r {
                let a = sanitize_sample(s).abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
        if max_abs == 0.0 {
            if target_output_running {
                let block_ms = (left.len() as f64 * 1000.0) / (meta.sample_rate as f64);
                self.consecutive_zero_ms += block_ms;
                if self.consecutive_zero_ms >= self.config.silent_zero_diag_ms as f64 {
                    self.maybe_raise_silent_zero_alarm();
                }
            } else {
                self.consecutive_zero_ms = 0.0;
            }
        } else {
            self.consecutive_zero_ms = 0.0;
        }

        // 3. Tolerant `mSampleTime` discontinuity / sample-rate / generation-change detection.
        let sr_changed = self.resampler.input_sample_rate() != meta.sample_rate;
        let sample_time_discont = if !meta.sample_time.is_finite() {
            // HAL `kAudioTimeStampSampleTimeValid == 0` -> NaN indicates discontinuity.
            true
        } else if self
            .prev_sample_time
            .is_some_and(|prev| meta.sample_time < prev)
        {
            // Backward jump or counter wraparound.
            true
        } else if let Some(expected) = self.expected_next_sample_time {
            // Tolerate `SubTapDriftCompensation` and HAL scheduling jitter up to max(2048, 2.0 * frames)
            // (~42.7 ms @ 48 kHz) so single 10.67 ms HAL jitter under load never triggers SeekDiscontinuity.
            let tolerance = 2048.0f64.max(2.0 * left.len() as f64);
            (meta.sample_time - expected).abs() > tolerance
        } else {
            false
        };

        if meta.sample_time.is_finite() {
            self.prev_sample_time = Some(meta.sample_time);
            self.expected_next_sample_time = Some(meta.sample_time + left.len() as f64);
        } else {
            self.prev_sample_time = None;
            self.expected_next_sample_time = None;
        }

        if sr_changed {
            self.resampler.reconfigure(meta.sample_rate);
            self.metrics
                .last_sample_rate
                .store(meta.sample_rate, Ordering::Relaxed);
        } else if self.metrics.last_sample_rate.load(Ordering::Relaxed) == 0 {
            self.metrics
                .last_sample_rate
                .store(meta.sample_rate, Ordering::Relaxed);
        }

        if generation_bumped || (!is_first_block && sr_changed) || sample_time_discont {
            self.reset_signal_chain_for_discontinuity();
        }

        // 4. Phase-safe stereo downmix (or sanitized mono pass-through).
        self.mono_scratch.clear();
        if let Some(r) = right {
            let switches =
                self.downmixer
                    .process_stereo(left, r, meta.sample_rate, &mut self.mono_scratch);
            if switches > 0 {
                self.metrics
                    .anti_phase_switches
                    .fetch_add(switches, Ordering::Relaxed);
            }
        } else {
            self.mono_scratch.reserve(left.len());
            for &s in left {
                self.mono_scratch.push(sanitize_sample(s));
            }
        }

        // 5. Dynamic sample-rate anti-aliasing resampling to 16 kHz.
        self.resampled_16k.clear();
        self.resampler
            .push(&self.mono_scratch, &mut self.resampled_16k);

        // 6. Non-destructive 16 kHz conditioning: DC-Block + `-1 dBFS` soft-knee peak limiter
        //    + optional 4 ms raised-cosine anti-click fade-in.
        for s in &mut self.resampled_16k {
            let dc_clean = self.dc_blocker.process_sample(*s);
            let mut limited = soft_knee_limit_sample(dc_clean);
            if self.fade_in_active {
                let w = 0.5
                    * (1.0
                        - (PI_F32 * self.fade_in_pos as f32
                            / ANTI_CLICK_FADE_SAMPLES_16K as f32)
                            .cos());
                limited *= w;
                self.fade_in_pos += 1;
                if self.fade_in_pos >= ANTI_CLICK_FADE_SAMPLES_16K {
                    self.fade_in_active = false;
                }
            }
            self.out_fifo_16k.push_back(limited);
        }

        // 7. Slice strict 160-sample (10 ms) `VideoAudioFrame`s for D2.
        let mut frame_index_in_block = 0u64;
        while self.out_fifo_16k.len() >= VIDEO_FRAME_SAMPLES {
            let mut pcm = [0.0f32; VIDEO_FRAME_SAMPLES];
            for slot in &mut pcm {
                *slot = self.out_fifo_16k.pop_front().unwrap_or(0.0);
            }
            let rms_dbfs = frame_rms_dbfs(&pcm);
            let discont = std::mem::take(&mut self.pending_discontinuity);
            let zero_alarm = std::mem::take(&mut self.pending_silent_zero_alarm);
            let host_time_ns = if self.last_host_time_ns > 0 {
                self.last_host_time_ns
                    .saturating_add(frame_index_in_block * VIDEO_FRAME_MS * 1_000_000)
            } else {
                0
            };
            let clock_ms = self.internal_clock_ms;
            self.internal_clock_ms = self.internal_clock_ms.saturating_add(VIDEO_FRAME_MS);
            frame_index_in_block += 1;

            self.metrics
                .processed_frames
                .fetch_add(1, Ordering::Relaxed);
            out_frames.push(VideoAudioFrame {
                pcm_16k_f32: pcm,
                host_time_ns,
                rms_dbfs,
                internal_clock_ms: clock_ms,
                discontinuity: discont,
                synthetic_silence: false,
                long_pause_reset_hint: false,
                silent_zero_alarm: zero_alarm,
            });
        }
    }

    /// Emit one synthetic 10 ms zero frame (watchdog stall flush or long-pause reset hint).
    /// Strictly isolated from real all-zero TCC diagnostics.
    pub fn emit_synthetic_frame(
        &mut self,
        discontinuity: bool,
        long_pause_reset_hint: bool,
        out_frames: &mut Vec<VideoAudioFrame>,
    ) {
        let clock_ms = self.internal_clock_ms;
        self.internal_clock_ms = self.internal_clock_ms.saturating_add(VIDEO_FRAME_MS);
        self.metrics
            .processed_frames
            .fetch_add(1, Ordering::Relaxed);
        if !discontinuity && !long_pause_reset_hint {
            self.metrics
                .watchdog_silence_frames
                .fetch_add(1, Ordering::Relaxed);
        }
        if long_pause_reset_hint {
            self.metrics
                .long_pause_resets
                .fetch_add(1, Ordering::Relaxed);
        }
        out_frames.push(VideoAudioFrame {
            pcm_16k_f32: [0.0f32; VIDEO_FRAME_SAMPLES],
            host_time_ns: 0,
            rms_dbfs: -200.0,
            internal_clock_ms: clock_ms,
            discontinuity,
            synthetic_silence: true,
            long_pause_reset_hint,
            silent_zero_alarm: false,
        });
    }
}

// ============================================================================
// Dedicated OS Thread ("st-audio-dsp", QOS_CLASS_USER_INTERACTIVE) + Stall Watchdog
// ============================================================================

/// Handle owning the dedicated `"st-audio-dsp"` OS worker thread for an active capture session.
///
/// Consumes the single wait-free SPSC from Core Audio Process Tap, runs the 200 ms stall watchdog,
/// and forwards 16 kHz [`VideoAudioFrame`]s to D2 VAD over a bounded `std::sync::mpsc::SyncSender`.
pub struct AudioThreadHandle {
    stop_flag: Arc<AtomicBool>,
    shared: Arc<AudioBridgeShared>,
    join: Option<JoinHandle<AudioConsumers>>,
}

impl AudioThreadHandle {
    /// Spawn the dedicated `"st-audio-dsp"` OS thread consuming `consumers` and sending 10 ms
    /// [`VideoAudioFrame`]s to `frame_tx`.
    pub fn spawn(
        config: AudioConfig,
        consumers: AudioConsumers,
        frame_tx: std_mpsc::SyncSender<VideoAudioFrame>,
    ) -> std::io::Result<Self> {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop_flag);
        let shared = Arc::clone(&consumers.shared);

        let join = thread::Builder::new()
            .name("st-audio-dsp".to_owned())
            .spawn(move || run_dsp_thread(config, consumers, frame_tx, worker_stop))?;

        Ok(Self {
            stop_flag,
            shared,
            join: Some(join),
        })
    }

    /// Signal `"st-audio-dsp"` to stop watchdog injection, drain remaining SPSC blocks, close the
    /// downstream channel (triggering D2 `SessionStop`), join the OS thread, and reclaim
    /// [`AudioConsumers`] for the next session.
    pub fn stop_and_join(mut self) -> AudioConsumers {
        self.stop_flag.store(true, Ordering::Release);
        self.shared.wake.notify_force();
        self.join
            .take()
            .expect("AudioThreadHandle already joined")
            .join()
            .expect("st-audio-dsp thread panicked")
    }
}

impl Drop for AudioThreadHandle {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        self.shared.wake.notify_force();
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn send_frames_nonblocking(
    frames: &mut Vec<VideoAudioFrame>,
    frame_tx: &std_mpsc::SyncSender<VideoAudioFrame>,
    metrics: &AudioMetrics,
    last_drop_warn_at: &mut Option<Instant>,
) -> bool {
    for frame in frames.drain(..) {
        match frame_tx.try_send(frame) {
            Ok(()) => {}
            Err(std_mpsc::TrySendError::Full(_)) => {
                let total_dropped =
                    metrics.dropped_output_frames.fetch_add(1, Ordering::Relaxed) + 1;
                let now = Instant::now();
                if last_drop_warn_at
                    .is_none_or(|prev| now.saturating_duration_since(prev) >= METRICS_CRITICAL_LOG_INTERVAL)
                {
                    eprintln!(
                        "st-audio-dsp: frame_tx full, dropped output frame (total_dropped={total_dropped})"
                    );
                    *last_drop_warn_at = Some(now);
                }
            }
            Err(std_mpsc::TrySendError::Disconnected(_)) => {
                return false;
            }
        }
    }
    true
}

fn pop_block_from_consumers(
    consumers: &mut AudioConsumers,
    left_scratch: &mut Vec<f32>,
    right_scratch: &mut Vec<f32>,
) -> Option<BlockMeta> {
    let meta = consumers.meta.pop().ok()?;
    let n = meta.frames as usize;
    left_scratch.resize(n, 0.0);
    if consumers.left.pop_entire_slice(&mut left_scratch[..n]).is_err() {
        left_scratch.clear();
        return None;
    }
    if meta.has_right {
        right_scratch.resize(n, 0.0);
        if consumers
            .right
            .pop_entire_slice(&mut right_scratch[..n])
            .is_err()
        {
            right_scratch.clear();
            return None;
        }
    } else {
        right_scratch.clear();
    }
    Some(meta)
}

fn run_dsp_thread(
    config: AudioConfig,
    mut consumers: AudioConsumers,
    frame_tx: std_mpsc::SyncSender<VideoAudioFrame>,
    stop_flag: Arc<AtomicBool>,
) -> AudioConsumers {
    platform::elevate_dsp_thread_qos();

    let metrics = Arc::clone(&consumers.shared.metrics);
    let pause_watchdog_dur = Duration::from_millis(config.pause_watchdog_ms);
    let long_pause_reset_dur = Duration::from_millis(config.long_pause_reset_ms);
    let max_watchdog_frames = config.max_watchdog_silence_frames;
    let frame_step_dur = Duration::from_millis(VIDEO_FRAME_MS);

    let mut processor = AudioProcessor::new(config, Arc::clone(&metrics));
    let mut left_scratch = Vec::with_capacity(DSP_SCRATCH_CAPACITY);
    let mut right_scratch = Vec::with_capacity(DSP_SCRATCH_CAPACITY);
    let mut control_scratch = Vec::with_capacity(16);
    let mut out_frames = Vec::with_capacity(32);

    // Watchdog state.
    let mut last_real_block_at: Option<Instant> = None;
    let mut watchdog_injected_frames: usize = 0;
    let mut watchdog_next_emit_at: Option<Instant> = None;
    let mut long_pause_hint_sent: bool = false;
    let mut paused_explicitly: bool = false;

    // Structured metrics logging state.
    let mut last_logged_snap = metrics.snapshot();
    let mut last_log_at = Instant::now();
    let mut last_drop_warn_at: Option<Instant> = None;

    let mut downstream_closed = false;

    loop {
        let mut did_work = false;

        // 1. Drain out-of-band Swift control signals.
        control_scratch.clear();
        consumers.shared.drain_controls(&mut control_scratch);
        for sig in control_scratch.drain(..) {
            did_work = true;
            match sig {
                ControlSignal::StreamEvent { kind, generation } => {
                    match kind {
                        StreamEventKind::Paused => {
                            paused_explicitly = true;
                            if processor.has_received_real_block() {
                                let now = Instant::now();
                                if watchdog_next_emit_at.is_none()
                                    && watchdog_injected_frames < max_watchdog_frames
                                {
                                    watchdog_next_emit_at = Some(now);
                                }
                                if last_real_block_at.is_none() {
                                    last_real_block_at = Some(now);
                                }
                            }
                        }
                        StreamEventKind::Resumed => {
                            paused_explicitly = false;
                            watchdog_injected_frames = 0;
                            watchdog_next_emit_at = None;
                            long_pause_hint_sent = false;
                            if processor.has_received_real_block() {
                                last_real_block_at = Some(Instant::now());
                            }
                        }
                        _ => {}
                    }
                    processor.handle_stream_event(kind, generation, &mut out_frames);
                }
                ControlSignal::TccSilentZeroSuspected(suspected) => {
                    processor.handle_tcc_silent_zero(suspected);
                }
            }
        }

        // 2. Drain real audio blocks from wait-free SPSC.
        while let Some(meta) =
            pop_block_from_consumers(&mut consumers, &mut left_scratch, &mut right_scratch)
        {
            did_work = true;
            let now = Instant::now();
            if watchdog_injected_frames > 0 {
                // Returning from a watchdog-flushed pause: arm 4 ms anti-click fade-in.
                processor.arm_anti_click_fade_in();
            }
            last_real_block_at = Some(now);
            paused_explicitly = false;
            watchdog_injected_frames = 0;
            watchdog_next_emit_at = None;
            long_pause_hint_sent = false;

            let target_running = consumers
                .shared
                .target_output_running
                .load(Ordering::Acquire);
            let right_opt = if meta.has_right {
                Some(right_scratch.as_slice())
            } else {
                None
            };
            processor.process_real_block(
                &left_scratch,
                right_opt,
                meta,
                target_running,
                &mut out_frames,
            );
            if !send_frames_nonblocking(&mut out_frames, &frame_tx, &metrics, &mut last_drop_warn_at) {
                downstream_closed = true;
                break;
            }
        }

        if !out_frames.is_empty() && !downstream_closed {
            if !send_frames_nonblocking(&mut out_frames, &frame_tx, &metrics, &mut last_drop_warn_at) {
                downstream_closed = true;
            }
        }

        if downstream_closed || stop_flag.load(Ordering::Acquire) {
            break;
        }

        // 3. 200 ms stall watchdog: inject up to 90 synthetic silence frames (900 ms) at 10 ms
        //    cadence, then sleep until 4 s to emit a single `long_pause_reset_hint` frame.
        let mut watchdog_deep_sleep = false;
        let watchdog_armed = processor.has_received_real_block()
            && (consumers.shared.capturing.load(Ordering::Acquire) || paused_explicitly);
        if watchdog_armed && let Some(last_at) = last_real_block_at {
            let now = Instant::now();
            let stalled_for = now.saturating_duration_since(last_at);
            if paused_explicitly || stalled_for >= pause_watchdog_dur {
                if watchdog_injected_frames < max_watchdog_frames {
                    let next_at = watchdog_next_emit_at.unwrap_or(now);
                    if now >= next_at {
                        // Catch up smoothly if OS timer jitter delayed wakeup by >10 ms, bounded
                        // to at most 4 frames per tick to avoid burst-dropping bounded channel.
                        let overdue = now.saturating_duration_since(next_at);
                        let due_frames =
                            ((overdue.as_millis() as usize) / VIDEO_FRAME_MS as usize + 1)
                                .min(4)
                                .min(max_watchdog_frames - watchdog_injected_frames);
                        for _ in 0..due_frames {
                            processor.emit_synthetic_frame(false, false, &mut out_frames);
                            watchdog_injected_frames += 1;
                        }
                        watchdog_next_emit_at =
                            Some(next_at + frame_step_dur * (due_frames as u32));
                        if !send_frames_nonblocking(&mut out_frames, &frame_tx, &metrics, &mut last_drop_warn_at) {
                            break;
                        }
                        did_work = true;
                    }
                } else if !long_pause_hint_sent && stalled_for >= long_pause_reset_dur {
                    processor.emit_synthetic_frame(false, true, &mut out_frames);
                    long_pause_hint_sent = true;
                    if !send_frames_nonblocking(&mut out_frames, &frame_tx, &metrics, &mut last_drop_warn_at) {
                        break;
                    }
                    did_work = true;
                    watchdog_deep_sleep = true;
                } else if long_pause_hint_sent {
                    watchdog_deep_sleep = true;
                }
            }
        }

        // 4. Structured periodic / critical metrics logging.
        let now = Instant::now();
        let since_log = now.saturating_duration_since(last_log_at);
        if since_log >= METRICS_CRITICAL_LOG_INTERVAL {
            let snap = metrics.snapshot();
            let should_log = (snap.has_critical_fault_delta(&last_logged_snap)
                && since_log >= METRICS_CRITICAL_LOG_INTERVAL)
                || (snap.has_fault_delta(&last_logged_snap)
                    && since_log >= METRICS_PERIODIC_LOG_INTERVAL);
            if should_log {
                eprintln!("st-audio-dsp: {}", snap.format_summary());
                last_logged_snap = snap;
                last_log_at = now;
            }
        }

        // 5. Wait cleanly on Darwin dispatch_semaphore without busy-spinning.
        if !did_work {
            consumers.shared.wake.mark_sleeping();
            if consumers.has_data() || stop_flag.load(Ordering::Acquire) {
                consumers.shared.wake.cancel_sleeping();
                continue;
            }
            let wait_ns = if watchdog_deep_sleep {
                DSP_IDLE_SLEEP_WAIT_NS
            } else {
                DSP_ACTIVE_WAIT_NS
            };
            consumers.shared.wake.wait_timeout_ns(wait_ns);
        }
    }

    // Final drain on graceful stop (do NOT inject additional watchdog frames).
    if !downstream_closed {
        while let Some(meta) =
            pop_block_from_consumers(&mut consumers, &mut left_scratch, &mut right_scratch)
        {
            let target_running = consumers
                .shared
                .target_output_running
                .load(Ordering::Acquire);
            let right_opt = if meta.has_right {
                Some(right_scratch.as_slice())
            } else {
                None
            };
            processor.process_real_block(
                &left_scratch,
                right_opt,
                meta,
                target_running,
                &mut out_frames,
            );
            if !send_frames_nonblocking(&mut out_frames, &frame_tx, &metrics, &mut last_drop_warn_at) {
                break;
            }
        }
    }

    let final_snap = metrics.snapshot();
    if final_snap.processed_blocks > 0 || final_snap.has_fault_delta(&last_logged_snap) {
        eprintln!("st-audio-dsp: stop {}", final_snap.format_summary());
    }

    // Explicitly close `frame_tx` so D2 `"st-audio-vad"` observes channel closure and flushes SessionStop.
    drop(frame_tx);
    consumers
}

// ============================================================================
// Unit & Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_sine(sr: u32, freq_hz: f32, n: usize, amp: f32, start_idx: usize) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (2.0 * PI_F32 * freq_hz * ((start_idx + i) as f32 / sr as f32)).sin())
            .collect()
    }

    fn goertzel_mag(samples: &[f32], sr: f32, freq_hz: f32) -> f32 {
        let n = samples.len() as f32;
        let omega = 2.0 * PI_F32 * freq_hz / sr;
        let coeff = 2.0 * omega.cos();
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for &x in samples {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let re = s1 - s2 * omega.cos();
        let im = s2 * omega.sin();
        (2.0 / n) * (re * re + im * im).sqrt()
    }

    #[test]
    fn phase_safe_downmix_preserves_mid_and_rescues_anti_phase_with_hysteresis() {
        let mut dm = PhaseSafeDownmixer::new();
        let mut out = Vec::new();
        let sr = 48_000u32;

        // 1) Normal in-phase stereo: 0.5 * (L + R) == L.
        let s = make_sine(sr, 1000.0, 480, 0.5, 0);
        let sw = dm.process_stereo(&s, &s, sr, &mut out);
        assert_eq!(sw, 0);
        assert_eq!(dm.mode(), DownmixMode::MidSum);
        for (a, b) in out.iter().zip(s.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // 2) Anti-phase stereo (R = -L): after 3 blocks, switches to LeftOnly/RightOnly instead of
        //    canceling to 0.0.
        let neg_s: Vec<f32> = s.iter().map(|&x| -x).collect();
        for blk in 0..4 {
            out.clear();
            let _ = dm.process_stereo(&s, &neg_s, sr, &mut out);
            if blk < 2 {
                assert_eq!(dm.mode(), DownmixMode::MidSum);
            } else {
                assert_ne!(dm.mode(), DownmixMode::MidSum);
            }
        }
        assert_eq!(dm.switches(), 1);
        let rms_rescued = frame_rms_dbfs(&out);
        assert!(
            rms_rescued > -12.0,
            "anti-phase rescue must preserve signal amplitude (got {rms_rescued} dBFS)"
        );

        // 3) Recovery back to MidSum requires 5 consecutive in-phase blocks.
        for blk in 0..5 {
            out.clear();
            let _ = dm.process_stereo(&s, &s, sr, &mut out);
            if blk < 4 {
                assert_ne!(dm.mode(), DownmixMode::MidSum);
            } else {
                assert_eq!(dm.mode(), DownmixMode::MidSum);
            }
        }
    }

    #[test]
    fn dc_blocker_and_soft_knee_limiter_are_non_destructive_with_zero_agc() {
        // 1) Soft-knee limiter: strictly 1:1 linear below -3 dBFS (0.7079), capped below -1 dBFS (0.89125).
        for &v in &[-0.70, -0.30, -0.01, 0.0, 0.01, 0.25, 0.70] {
            assert_eq!(
                soft_knee_limit_sample(v),
                v,
                "below -3 dBFS must be exact 1:1 with zero AGC boost"
            );
        }
        for &v in &[-10.0, -2.0, -1.0, 0.95, 1.0, 3.0, 100.0] {
            let y = soft_knee_limit_sample(v);
            assert!(
                y.abs() <= LIMITER_CEILING + 1e-6,
                "limiter ceiling exceeded: input={v} output={y}"
            );
            assert_eq!(y.signum(), v.signum());
        }
        assert_eq!(soft_knee_limit_sample(f32::NAN), 0.0);
        assert_eq!(soft_knee_limit_sample(f32::INFINITY), 0.0);

        // 2) DC-Blocker removes constant +0.35 DC offset while passing 1 kHz sine cleanly.
        let mut dc = DcBlocker::new();
        let mut buf: Vec<f32> = make_sine(16_000, 1000.0, 3200, 0.3, 0)
            .into_iter()
            .map(|s| s + 0.35)
            .collect();
        dc.process_in_place(&mut buf);
        let tail = &buf[2400..];
        let mean = tail.iter().copied().sum::<f32>() / tail.len() as f32;
        assert!(mean.abs() < 0.01, "DC offset should decay near 0, got {mean}");
        let mag_1k = goertzel_mag(tail, 16_000.0, 1000.0);
        assert!(
            (mag_1k - 0.3).abs() < 0.02,
            "1 kHz passband must remain unity, got {mag_1k}"
        );
    }

    #[test]
    fn downsampler_and_multirate_resamplers_preserve_1khz_and_reject_aliases() {
        // Test all required sample rates: 16k, 24k, 44.1k, 48k, 96k.
        for &sr in &[16_000u32, 24_000, 44_100, 48_000, 96_000] {
            let metrics = Arc::new(AudioMetrics::default());
            let mut proc = AudioProcessor::new(AudioConfig::default(), metrics);
            let mut out = Vec::new();
            let block_len = (sr / 100) as usize; // 10 ms blocks
            for b in 0..40 {
                let sig = make_sine(sr, 1000.0, block_len, 0.5, b * block_len);
                let meta = BlockMeta {
                    frames: block_len as u32,
                    has_right: false,
                    host_time_ns: (b as u64) * 10_000_000,
                    sample_time: (b * block_len) as f64,
                    sample_rate: sr,
                    generation: 1,
                };
                proc.process_real_block(&sig, None, meta, true, &mut out);
            }
            assert!(
                out.len() >= 30,
                "sr={sr} should yield >= 30 10ms frames, got {}",
                out.len()
            );
            let flat: Vec<f32> = out[10..]
                .iter()
                .flat_map(|f| f.pcm_16k_f32.iter().copied())
                .collect();
            let mag_1k = goertzel_mag(&flat, 16_000.0, 1000.0);
            let mag_3k = goertzel_mag(&flat, 16_000.0, 3000.0);
            assert!(
                (mag_1k - 0.5).abs() < 0.06,
                "sr={sr}: 1 kHz tone magnitude should be ~0.5, got {mag_1k}"
            );
            assert!(
                mag_3k < 0.02,
                "sr={sr}: unexpected spurious 3 kHz tone {mag_3k}"
            );
        }

        // Anti-aliasing check on 48 kHz -> 16 kHz Kaiser 93-tap FIR: 12 kHz tone must be suppressed > 70 dB.
        let mut fir = Downsampler3To1::new();
        let mut out_flat = Vec::new();
        for b in 0..10 {
            let tone = make_sine(48_000, 12_000.0, 480, 0.8, b * 480);
            let arr: &[f32; 480] = tone.as_slice().try_into().unwrap();
            let mut dst = [0.0f32; 160];
            fir.process_frame(arr, &mut dst);
            if b >= 2 {
                out_flat.extend_from_slice(&dst);
            }
        }
        let alias_rms = frame_rms_dbfs(&out_flat);
        assert!(
            alias_rms < -75.0,
            "12 kHz tone must be strongly attenuated by 3:1 Kaiser FIR (got {alias_rms} dBFS)"
        );
    }

    #[test]
    fn sample_time_micro_jitter_is_tolerated_while_large_jump_and_nan_trigger_discontinuity() {
        let metrics = Arc::new(AudioMetrics::default());
        let mut proc = AudioProcessor::new(AudioConfig::default(), Arc::clone(&metrics));
        let mut out = Vec::new();

        // Feed 10 blocks of 480 frames @ 48 kHz with ±16 sample drift-compensation micro-jitter:
        // must produce ZERO discontinuities.
        let mut st = 0.0f64;
        for b in 0..10 {
            let sig = make_sine(48_000, 440.0, 480, 0.4, b * 480);
            let jitter = if b % 2 == 0 { 16.0 } else { -12.0 };
            let meta = BlockMeta {
                frames: 480,
                has_right: false,
                host_time_ns: (b as u64) * 10_000_000,
                sample_time: if b == 0 { 0.0 } else { st + jitter },
                sample_rate: 48_000,
                generation: 1,
            };
            st += 480.0;
            proc.process_real_block(&sig, None, meta, true, &mut out);
        }
        assert_eq!(metrics.snapshot().discontinuities, 0);
        assert!(out.iter().all(|f| !f.discontinuity));

        // Large forward jump (+24,000 samples = 0.5 s Seek): MUST trigger discontinuity + 4 ms fade-in.
        out.clear();
        let jump_sig = vec![0.5f32; 480];
        let meta_jump = BlockMeta {
            frames: 480,
            has_right: false,
            host_time_ns: 600_000_000,
            sample_time: st + 24_000.0,
            sample_rate: 48_000,
            generation: 1,
        };
        proc.process_real_block(&jump_sig, None, meta_jump, true, &mut out);
        assert_eq!(metrics.snapshot().discontinuities, 1);
        assert_eq!(out.len(), 1);
        assert!(out[0].discontinuity);
        // First sample after raised-cosine fade-in starts at 0.0 (zero click!).
        assert!(
            out[0].pcm_16k_f32[0].abs() < 1e-5,
            "first post-discontinuity sample must start near 0 for anti-click fade-in, got {}",
            out[0].pcm_16k_f32[0]
        );

        // NaN sample_time (kAudioTimeStampSampleTimeValid == 0): MUST trigger discontinuity.
        out.clear();
        let meta_nan = BlockMeta {
            frames: 480,
            has_right: false,
            host_time_ns: 610_000_000,
            sample_time: f64::NAN,
            sample_rate: 48_000,
            generation: 1,
        };
        proc.process_real_block(&jump_sig, None, meta_nan, true, &mut out);
        assert_eq!(metrics.snapshot().discontinuities, 2);
        assert!(out[0].discontinuity);

        // Stale generation (< 1 -> impossible with 1, bump to 2 first then push 1) must be dropped.
        out.clear();
        let meta_gen2 = BlockMeta {
            frames: 480,
            has_right: false,
            host_time_ns: 620_000_000,
            sample_time: 100.0,
            sample_rate: 48_000,
            generation: 2,
        };
        proc.process_real_block(&jump_sig, None, meta_gen2, true, &mut out);
        assert_eq!(out.len(), 1);
        assert!(out[0].discontinuity);

        out.clear();
        let meta_stale = BlockMeta {
            frames: 480,
            has_right: false,
            host_time_ns: 630_000_000,
            sample_time: 580.0,
            sample_rate: 48_000,
            generation: 1,
        };
        proc.process_real_block(&jump_sig, None, meta_stale, true, &mut out);
        assert!(out.is_empty());
        assert_eq!(metrics.snapshot().stale_generation_blocks, 1);
    }

    #[test]
    fn hal_10_67ms_jitter_is_tolerated_while_true_large_jump_triggers_discontinuity() {
        let metrics = Arc::new(AudioMetrics::default());
        let mut proc = AudioProcessor::new(AudioConfig::default(), Arc::clone(&metrics));
        let mut out = Vec::new();
        let sig = make_sine(48_000, 440.0, 480, 0.4, 0);

        // Baseline block at sample_time = 0.0 (480 frames -> expected next = 480.0).
        proc.process_real_block(
            &sig,
            None,
            BlockMeta {
                frames: 480,
                has_right: false,
                host_time_ns: 10_000_000,
                sample_time: 0.0,
                sample_rate: 48_000,
                generation: 1,
            },
            true,
            &mut out,
        );
        assert_eq!(metrics.snapshot().discontinuities, 0);

        // Single 10.67 ms HAL scheduling jitter (+512 samples @ 48 kHz) MUST be tolerated
        // under the relaxed max(2048, 2.0 * frames) (~42.7 ms) threshold.
        out.clear();
        proc.process_real_block(
            &sig,
            None,
            BlockMeta {
                frames: 480,
                has_right: false,
                host_time_ns: 20_670_000,
                sample_time: 480.0 + 512.0,
                sample_rate: 48_000,
                generation: 1,
            },
            true,
            &mut out,
        );
        assert_eq!(
            metrics.snapshot().discontinuities,
            0,
            "10.67 ms HAL scheduling jitter must not trigger SeekDiscontinuity"
        );
        assert!(out.iter().all(|f| !f.discontinuity));

        // True large jump (+2500 samples > 2048 tolerance) MUST still trigger discontinuity.
        out.clear();
        proc.process_real_block(
            &sig,
            None,
            BlockMeta {
                frames: 480,
                has_right: false,
                host_time_ns: 80_000_000,
                sample_time: 480.0 + 512.0 + 480.0 + 2500.0,
                sample_rate: 48_000,
                generation: 1,
            },
            true,
            &mut out,
        );
        assert_eq!(metrics.snapshot().discontinuities, 1);
        assert_eq!(out.len(), 1);
        assert!(out[0].discontinuity);
    }

    #[test]
    fn send_frames_nonblocking_records_dropped_frames_when_channel_full() {
        let metrics = Arc::new(AudioMetrics::default());
        let (tx, rx) = std_mpsc::sync_channel::<VideoAudioFrame>(1);
        let mut last_drop_warn_at: Option<Instant> = None;

        let make_frame = |clock_ms: u64| VideoAudioFrame {
            pcm_16k_f32: [0.0; VIDEO_FRAME_SAMPLES],
            rms_dbfs: -96.0,
            internal_clock_ms: clock_ms,
            host_time_ns: clock_ms * 1_000_000,
            discontinuity: false,
            synthetic_silence: false,
            long_pause_reset_hint: false,
            silent_zero_alarm: false,
        };

        let mut frames = vec![make_frame(0), make_frame(10), make_frame(20)];
        assert!(send_frames_nonblocking(
            &mut frames,
            &tx,
            &metrics,
            &mut last_drop_warn_at,
        ));
        assert!(frames.is_empty());
        assert_eq!(metrics.snapshot().dropped_output_frames, 2);
        assert!(last_drop_warn_at.is_some());

        drop(rx);
        let mut frames2 = vec![make_frame(30)];
        assert!(!send_frames_nonblocking(
            &mut frames2,
            &tx,
            &metrics,
            &mut last_drop_warn_at,
        ));
    }

    #[test]
    fn real_all_zero_diagnostic_triggers_at_2500ms_and_is_rate_limited_and_isolated() {
        let metrics = Arc::new(AudioMetrics::default());
        let mut proc = AudioProcessor::new(AudioConfig::default(), Arc::clone(&metrics));
        let zeros = vec![0.0f32; 480];
        let mut out = Vec::new();

        // 1) Target NOT running output: 300 blocks (3.0 s) of zeros -> ZERO alarms.
        for b in 0..300 {
            let meta = BlockMeta {
                frames: 480,
                has_right: false,
                host_time_ns: (b as u64) * 10_000_000,
                sample_time: (b * 480) as f64,
                sample_rate: 48_000,
                generation: 1,
            };
            proc.process_real_block(&zeros, None, meta, false, &mut out);
        }
        assert_eq!(metrics.snapshot().silent_zero_alarms, 0);
        assert!(out.iter().all(|f| !f.silent_zero_alarm));

        // 2) Target running output: 250 blocks (2.5 s) of real zeros -> triggers EXACTLY 1 alarm.
        out.clear();
        for b in 300..560 {
            let meta = BlockMeta {
                frames: 480,
                has_right: false,
                host_time_ns: (b as u64) * 10_000_000,
                sample_time: (b * 480) as f64,
                sample_rate: 48_000,
                generation: 1,
            };
            proc.process_real_block(&zeros, None, meta, true, &mut out);
        }
        assert_eq!(metrics.snapshot().silent_zero_alarms, 1);
        assert_eq!(out.iter().filter(|f| f.silent_zero_alarm).count(), 1);
    }

    #[test]
    fn pause_watchdog_200ms_injects_90_synthetic_silence_frames_and_long_pause_reset_hint() {
        // Test real 200 ms watchdog threshold and compressed long_pause_reset_ms (1,250 ms)
        // to verify full watchdog lifecycle in ~1.4 s with zero flakiness.
        let cfg = AudioConfig {
            pause_watchdog_ms: PAUSE_WATCHDOG_MS, // exact 200 ms!
            max_watchdog_silence_frames: MAX_WATCHDOG_SILENCE_FRAMES, // exact 90 frames (900 ms)!
            long_pause_reset_ms: 1_250,
            output_channel_capacity: 256,
            ..AudioConfig::default()
        };
        let (ingress, consumers) = create_audio_bridge(&cfg);
        let (tx, rx) = std_mpsc::sync_channel(cfg.output_channel_capacity);
        let handle = AudioThreadHandle::spawn(cfg, consumers, tx).expect("spawn st-audio-dsp");

        ingress.set_target_output_running(true);
        ingress.set_capturing(true);

        // Push 5 real 10 ms stereo blocks (50 ms @ 48 kHz), then stall completely (simulating video pause).
        for b in 0..5 {
            let sig = make_sine(48_000, 600.0, 480, 0.4, b * 480);
            assert!(ingress.push_system(
                &sig,
                Some(&sig),
                (b as u64 + 1) * 10_000_000,
                (b * 480) as f64,
                48_000,
                1,
            ));
        }

        let mut real_frames = 0usize;
        let mut synthetic_silence_frames = 0usize;
        let mut reset_hints = 0usize;
        let deadline = Instant::now() + Duration::from_millis(2_200);
        while Instant::now() < deadline {
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(frame) => {
                    assert!(
                        !frame.silent_zero_alarm,
                        "synthetic watchdog silence must NEVER trigger TCC silent_zero_alarm"
                    );
                    if frame.long_pause_reset_hint {
                        assert!(frame.synthetic_silence);
                        reset_hints += 1;
                        break;
                    } else if frame.synthetic_silence {
                        synthetic_silence_frames += 1;
                    } else {
                        real_frames += 1;
                    }
                }
                Err(std_mpsc::RecvTimeoutError::Timeout) => {}
                Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        let _consumers = handle.stop_and_join();
        assert_eq!(real_frames, 5);
        assert_eq!(
            synthetic_silence_frames, MAX_WATCHDOG_SILENCE_FRAMES,
            "200 ms watchdog must inject all 90 synthetic silence frames (900 ms) to flush Hangover+GTCRN"
        );
        assert_eq!(
            reset_hints, 1,
            "sustained stall must emit exactly one long_pause_reset_hint"
        );
        let snap = ingress.metrics().snapshot();
        assert_eq!(snap.silent_zero_alarms, 0);
        assert_eq!(snap.watchdog_silence_frames, MAX_WATCHDOG_SILENCE_FRAMES as u64);
        assert_eq!(snap.long_pause_resets, 1);
    }

    #[test]
    fn two_hour_equivalent_sample_time_and_u64_clock_never_overflow_or_drift() {
        // Verify blueprint V3: 2 hours @ 48 kHz = 345,600,000 samples (> f32 16.77M exact limit).
        let metrics = Arc::new(AudioMetrics::default());
        let mut proc = AudioProcessor::new(AudioConfig::default(), Arc::clone(&metrics));
        let sig = vec![0.1f32; 480];
        let mut out = Vec::new();
        let base_sample_time: f64 = 345_600_000.0;
        for b in 0..5 {
            let meta = BlockMeta {
                frames: 480,
                has_right: false,
                host_time_ns: 7_200_000_000_000u64 + (b as u64) * 10_000_000,
                sample_time: base_sample_time + (b * 480) as f64,
                sample_rate: 48_000,
                generation: 1,
            };
            proc.process_real_block(&sig, None, meta, true, &mut out);
        }
        assert_eq!(metrics.snapshot().discontinuities, 0);
        assert_eq!(out.len(), 5);
        assert_eq!(out[4].internal_clock_ms, 40);
    }

    #[test]
    fn stream_events_seek_and_spsc_reuse_across_sessions_work_cleanly() {
        let cfg = AudioConfig {
            ring_capacity_frames: 4_096,
            meta_capacity: 64,
            output_channel_capacity: 64,
            pause_watchdog_ms: 5_000,
            ..AudioConfig::default()
        };
        let (ingress, mut consumers) = create_audio_bridge(&cfg);

        // Session 1: push audio, trigger Seek control event, verify discontinuity pulse arrives.
        let (tx1, rx1) = std_mpsc::sync_channel(cfg.output_channel_capacity);
        let h1 = AudioThreadHandle::spawn(cfg.clone(), consumers, tx1).expect("spawn session 1");
        ingress.set_capturing(true);
        let sig = make_sine(48_000, 500.0, 480, 0.3, 0);
        assert!(ingress.push_system(&sig, None, 10_000_000, 0.0, 48_000, 1));
        let f0 = rx1
            .recv_timeout(Duration::from_millis(500))
            .expect("first real frame");
        assert!(!f0.discontinuity);

        ingress.report_stream_event(StreamEventKind::Seek, 1);
        let f_seek = rx1
            .recv_timeout(Duration::from_millis(500))
            .expect("seek discontinuity pulse frame");
        assert!(f_seek.discontinuity);
        assert!(f_seek.synthetic_silence);

        // Stop session 1 and reclaim consumers.
        ingress.set_capturing(false);
        consumers = h1.stop_and_join();

        // While stopped, push_system returns false and drain_stale cleanly prepares session 2.
        assert!(!ingress.push_system(&sig, None, 20_000_000, 480.0, 48_000, 1));
        consumers.drain_stale();

        // Fill SPSC to verify wait-free overrun accounting when consumer is paused.
        ingress.set_capturing(true);
        let big = vec![0.1f32; 2_048];
        assert!(ingress.push_system(&big, None, 30_000_000, 0.0, 48_000, 2));
        assert!(ingress.push_system(&big, None, 40_000_000, 2048.0, 48_000, 2));
        // Ring holds 4096 samples -> 3rd push must fail wait-free and bump spsc_overruns.
        assert!(!ingress.push_system(&big, None, 50_000_000, 4096.0, 48_000, 2));
        assert_eq!(ingress.metrics().snapshot().spsc_overruns, 1);

        // Session 2: drains queued blocks cleanly and exits.
        let (tx2, rx2) = std_mpsc::sync_channel(cfg.output_channel_capacity);
        let h2 = AudioThreadHandle::spawn(cfg, consumers, tx2).expect("spawn session 2");
        let mut received = 0usize;
        while rx2.recv_timeout(Duration::from_millis(150)).is_ok() {
            received += 1;
            if received >= 8 {
                break;
            }
        }
        assert!(received >= 8);
        ingress.set_capturing(false);
        let _reclaimed = h2.stop_and_join();
    }
}
