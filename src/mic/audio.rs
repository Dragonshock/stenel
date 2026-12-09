//! D1: Lock-free dual-SPSC audio ingress, two-stage closed-loop PLL async resampling
//! (`rubato`), causal delay controller, high-level 48 kHz WebRTC AEC3 (`sonora`),
//! and stateful 3:1 polyphase anti-aliasing downsampler (48 kHz -> 16 kHz).
//!
//! Zero internal module dependencies; owns [`CleanAudioFrame`].

use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering, fence};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rtrb::{Consumer, Producer, RingBuffer};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use sonora::config::{
    AdaptiveDigital, EchoCanceller, FixedDigital, GainController2, HighPassFilter,
    MaxProcessingRate, NoiseSuppression, NoiseSuppressionLevel, Pipeline, TransparentModeType,
};
use sonora::{AudioProcessing, Config, StreamConfig};

/// Internal AEC3 processing sample rate (Hz).
pub const INTERNAL_SAMPLE_RATE: u32 = 48_000;
/// Strict 10 ms frame length at 48 kHz (samples per channel).
pub const INTERNAL_FRAME_SAMPLES: usize = 480;
/// Output clean mono sample rate for D2 VAD / D3 ASR (Hz).
pub const OUTPUT_SAMPLE_RATE: u32 = 16_000;
/// Strict 10 ms frame length at 16 kHz (mono samples).
pub const OUTPUT_FRAME_SAMPLES: usize = 160;

/// SPSC sample capacity per channel: 32,768 samples (>= 341 ms @ 96 kHz, >= 682 ms @ 48 kHz).
const SPSC_SAMPLE_CAPACITY: usize = 32_768;
/// SPSC block-metadata capacity (>= 1.3 s even at 64-frame @ 48 kHz callbacks).
const SPSC_META_CAPACITY: usize = 1_024;
/// Fixed 48 kHz FIFO capacity per channel (samples, ~341 ms @ 48 kHz).
const FIFO_48K_CAPACITY: usize = 16_384;
/// Maximum dynamic causal absorption buffer depth (32 * 10 ms = 320 ms).
const MAX_ABSORB_FRAMES: usize = 32;
/// Maximum relative PLL resample adjustment (±0.5%).
const MAX_PLL_REL_DELTA: f64 = 0.005;
/// Maximum relative ratio configured on `rubato::SincFixedIn` (headroom beyond ±0.5%).
const RUBATO_MAX_REL_RATIO: f64 = 1.02;
/// Bounded wait duration for the dedicated DSP thread wakeup (5 ms).
const DSP_WAIT_NS: i64 = 5_000_000;
/// Preallocated per-stream DSP scratch capacity matching Swift `kRTScratchFrameCapacity`.
const DSP_SCRATCH_CAPACITY: usize = 8_192;
/// 93-tap linear-phase FIR 3:1 decimator (3 polyphase branches * 31 taps).
const DOWNSAMPLER_TAPS: usize = 93;
/// Filter cutoff frequency for 48 kHz -> 16 kHz anti-aliasing (< 7.2 kHz).
const DOWNSAMPLER_CUTOFF_HZ: f64 = 7_000.0;
/// Kaiser window beta for ~90 dB stopband attenuation at >= 8.5 kHz.
const DOWNSAMPLER_KAISER_BETA: f64 = 7.5;
/// Startup silence prefill for FarPipeline (20 ms @ 48 kHz = 2 frames) to prevent startup underrun bouncing.
const FAR_STARTUP_PREFILL_SAMPLES: usize = 2 * INTERNAL_FRAME_SAMPLES;
/// Short raised-cosine crossfade window (3.0 ms @ 48 kHz = 144 samples) applied on necessary AEC reset.
const AEC_RESET_XFADE_SAMPLES: usize = 144;
/// Maximum physically plausible timestamp skew between far and near host clocks (±500 ms).
const MAX_PLAUSIBLE_TIMESTAMP_SKEW_NS: i128 = 500_000_000;
/// Maximum plausible single-side hardware+stream latency (1.0 s) to guard against malformed FFI values.
const MAX_PLAUSIBLE_HW_LATENCY_NS: u64 = 1_000_000_000;
/// Minimum frames of recent far-end activity window (20 frames = 200 ms) for gating AEC resets.
const MIN_FAR_ACTIVE_RECENT_FRAMES: u32 = 20;
/// Periodic interval for structured AudioMetrics logging when fault counters advance.
const METRICS_PERIODIC_LOG_INTERVAL: Duration = Duration::from_secs(10);
/// Minimum interval between immediate critical-fault AudioMetrics logs to prevent log flooding.
const METRICS_CRITICAL_LOG_INTERVAL: Duration = Duration::from_secs(2);

/// 10 ms clean mono 16 kHz frame produced by D1 after WebRTC AEC3 echo cancellation.
#[derive(Debug, Clone)]
pub struct CleanAudioFrame {
    pub pcm_16k_f32: [f32; OUTPUT_FRAME_SAMPLES],
    pub host_time_ns: u64,
    pub far_active: bool,
    pub aec_converged: bool,
}

/// Fixed-size `Copy` metadata pushed alongside each IOProc block into the companion SPSC.
#[derive(Debug, Clone, Copy)]
pub struct BlockMeta {
    pub frames: u32,
    pub host_time_ns: u64,
    pub sample_time: f64,
    pub sample_rate: u32,
    pub generation: u32,
}

/// High-level 48 kHz WebRTC AEC3 processor contract (10 ms frame = 480 samples/ch).
pub trait AecProcessor: Send {
    fn process_reverse_stereo_48k(&mut self, far_left: &[f32; 480], far_right: &[f32; 480]);
    fn set_stream_delay_ms(&mut self, delay_ms: i32);
    fn process_capture_mono_48k(&mut self, near_mono: &mut [f32; 480]);
    fn is_converged(&self) -> bool;
    fn reset(&mut self);
}

/// Concrete high-level 48 kHz WebRTC AEC3 processor backed by pure-Rust `sonora`.
pub struct SonoraAec3 {
    apm: AudioProcessing,
    far_mono_in: [f32; INTERNAL_FRAME_SAMPLES],
    far_mono_out: [f32; INTERNAL_FRAME_SAMPLES],
    near_scratch: [f32; INTERNAL_FRAME_SAMPLES],
    active_far_frames: u64,
    low_residual_streak: u32,
    converged: bool,
}

impl SonoraAec3 {
    pub fn new() -> Self {
        // Mono render downmix + `multi_channel_render: false` structurally eliminates
        // WebRTC AEC3's 2-second stereo content detector re-initialization (which resets
        // delay and adaptation). `TransparentModeType::Hmm` replaces the 6-second Legacy
        // counter so non-echo scenarios recover rapidly without crushing near-end speech.
        //
        // Processing order is `HPF -> AEC3 -> NS -> AGC2`: far-field conference speech arrives at
        // -45..-60 dBFS, so moderate noise suppression followed by AGC2's RNN-VAD-gated adaptive
        // digital gain (max +28 dB, rate-limited to 5 dB/s) lifts the talker without pumping the
        // stationary room noise floor (`max_output_noise_level_dbfs = -50 dBFS`).
        let config = Config {
            pipeline: Pipeline {
                maximum_internal_processing_rate: MaxProcessingRate::Rate48kHz,
                multi_channel_render: false,
                multi_channel_capture: false,
                ..Default::default()
            },
            high_pass_filter: Some(HighPassFilter::default()),
            echo_canceller: Some(EchoCanceller {
                enforce_high_pass_filtering: true,
                transparent_mode: TransparentModeType::Hmm,
            }),
            noise_suppression: Some(NoiseSuppression {
                level: NoiseSuppressionLevel::Moderate,
                analyze_linear_aec_output_when_available: false,
            }),
            gain_controller2: Some(GainController2 {
                input_volume_controller: false,
                adaptive_digital: Some(AdaptiveDigital {
                    headroom_db: 5.0,
                    max_gain_db: 28.0,
                    initial_gain_db: 12.0,
                    max_gain_change_db_per_second: 5.0,
                    max_output_noise_level_dbfs: -50.0,
                }),
                fixed_digital: FixedDigital { gain_db: 0.0 },
            }),
            ..Default::default()
        };

        let apm = AudioProcessing::builder()
            .config(config)
            .capture_config(StreamConfig::new(INTERNAL_SAMPLE_RATE, 1))
            .render_config(StreamConfig::new(INTERNAL_SAMPLE_RATE, 1))
            .echo_detector(true)
            .build();

        Self {
            apm,
            far_mono_in: [0.0; INTERNAL_FRAME_SAMPLES],
            far_mono_out: [0.0; INTERNAL_FRAME_SAMPLES],
            near_scratch: [0.0; INTERNAL_FRAME_SAMPLES],
            active_far_frames: 0,
            low_residual_streak: 0,
            // No active far playback yet -> never falsely trigger D2 echo_guard while silent.
            converged: true,
        }
    }

    /// Expose underlying `sonora` statistics for diagnostics and acoustic verification.
    pub fn statistics(&self) -> &sonora::AudioProcessingStats {
        self.apm.statistics()
    }

    /// Update convergence estimate from `sonora`'s AEC3 and residual-echo statistics.
    ///
    /// Never mistakes `sonora`'s initial default `delay_ms` for real delay lock, and never
    /// reports unconverged while there is no active far-end playback so D2's `echo_guard`
    /// cannot get locked high during silence or pauses.
    fn update_convergence(&mut self, far_frame_active: bool) {
        if !far_frame_active {
            // When no far playback has occurred yet, remain converged so D2 never locks echo_guard.
            // During brief pauses inside active playback, preserve the established convergence state.
            if self.active_far_frames == 0 {
                self.converged = true;
            }
            return;
        }

        self.active_far_frames = self.active_far_frames.saturating_add(1);

        let stats = self.apm.statistics();
        let divergent_bad = stats
            .divergent_filter_fraction
            .is_some_and(|frac| frac > 0.25);
        let residual_high = stats
            .residual_echo_likelihood
            .is_some_and(|likelihood| likelihood > 0.55);

        if divergent_bad || residual_high {
            self.converged = false;
            self.low_residual_streak = 0;
            return;
        }

        let residual_low = stats.residual_echo_likelihood.is_none_or(|r| r < 0.45);
        if residual_low {
            self.low_residual_streak = self.low_residual_streak.saturating_add(1);
        } else {
            self.low_residual_streak = 0;
        }

        // `sonora`'s `ErlEstimator` initializes `echo_return_loss` to -30.0 dB (`MAX_ERL=1000`)
        // and updates it ONLY once an internal adaptive filter has genuinely converged.
        let filter_erl_locked = stats
            .echo_return_loss
            .is_some_and(|erl| erl.is_finite() && erl > -25.0);

        if let Some(erle) = stats.echo_return_loss_enhancement {
            // Primary convergence proof: real linear filter adaptation (ERLE >= 4 dB or locked ERL)
            // with low residual echo after >= 250 ms of active render.
            if self.active_far_frames >= 25 && (erle >= 4.0 || (filter_erl_locked && residual_low))
            {
                self.converged = true;
                return;
            }
            // Secondary convergence proof (HMM transparent / no-echo fallback):
            // NEVER mistake default non-zero `stats.delay_ms` for delay lock. Require >= 2.0 s
            // of active render with sustained non-echo residual likelihood (< 0.45).
            if self.active_far_frames >= 200 && self.low_residual_streak >= 150 {
                self.converged = true;
                return;
            }
            self.converged = false;
            return;
        }

        if self.active_far_frames >= 60 && self.low_residual_streak >= 40 {
            self.converged = true;
        } else {
            self.converged = false;
        }
    }
}

impl Default for SonoraAec3 {
    fn default() -> Self {
        Self::new()
    }
}

impl AecProcessor for SonoraAec3 {
    #[inline]
    fn process_reverse_stereo_48k(&mut self, far_left: &[f32; 480], far_right: &[f32; 480]) {
        for ((dst, &l), &r) in self
            .far_mono_in
            .iter_mut()
            .zip(far_left.iter())
            .zip(far_right.iter())
        {
            *dst = 0.5 * (l + r);
        }
        let _ = self.apm.process_render_f32(
            &[self.far_mono_in.as_slice()],
            &mut [self.far_mono_out.as_mut_slice()],
        );
    }

    #[inline]
    fn set_stream_delay_ms(&mut self, delay_ms: i32) {
        let _ = self.apm.set_stream_delay_ms(delay_ms.clamp(0, 500));
    }

    #[inline]
    fn process_capture_mono_48k(&mut self, near_mono: &mut [f32; 480]) {
        self.near_scratch.copy_from_slice(near_mono);
        let _ = self.apm.process_capture_f32(
            &[self.near_scratch.as_slice()],
            &mut [near_mono.as_mut_slice()],
        );
    }

    #[inline]
    fn is_converged(&self) -> bool {
        self.converged
    }

    fn reset(&mut self) {
        let mono_cfg = StreamConfig::new(INTERNAL_SAMPLE_RATE, 1);
        self.apm.initialize(mono_cfg, mono_cfg, mono_cfg, mono_cfg);
        self.active_far_frames = 0;
        self.low_residual_streak = 0;
        self.converged = false;
    }
}

/// Configuration parameters for the D1 real-time DSP thread.
#[derive(Debug, Clone)]
pub struct AudioConfig {
    /// Bounded output channel capacity (`CleanAudioFrame`, 10 ms each). Default: 100 (1 s).
    pub clean_channel_capacity: usize,
    /// Far-end SPSC target watermark for the closed-loop PLL (ms). Default: 50.0 ms.
    pub far_target_fill_ms: f64,
    /// Far-end high-water overflow jump threshold (ms). Default: 180.0 ms.
    pub far_max_fill_ms: f64,
    /// Initial near-end causal absorption depth in 10 ms frames. Default: 2 (20 ms).
    pub initial_causal_absorb_frames: usize,
    /// Minimum acceptable effective causal delay before expanding absorption slots (ms). Default: 15.0 ms.
    pub min_causal_effective_delay_ms: f64,
    /// Target effective causal delay when expanding absorption slots (ms). Default: 20.0 ms.
    pub target_causal_effective_delay_ms: f64,
    /// Short-term RMS threshold (dBFS) to mark `far_active = true`. Default: -55.0 dBFS.
    pub far_active_threshold_dbfs: f32,
    /// Hangover frames (10 ms each) keeping `far_active = true` for room reverberation tail. Default: 20 (200 ms).
    pub far_active_hold_frames: u32,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            clean_channel_capacity: 100,
            far_target_fill_ms: 50.0,
            far_max_fill_ms: 180.0,
            initial_causal_absorb_frames: 2,
            min_causal_effective_delay_ms: 15.0,
            target_causal_effective_delay_ms: 20.0,
            far_active_threshold_dbfs: -55.0,
            far_active_hold_frames: 20,
        }
    }
}

/// Point-in-time snapshot of all 10 D1 real-time audio DSP metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AudioMetricsSnapshot {
    pub near_overruns: u64,
    pub far_overruns: u64,
    pub far_underruns: u64,
    pub dropped_clean_frames: u64,
    pub processed_frames: u64,
    pub aec_resets: u64,
    pub current_absorb_frames: u32,
    pub last_raw_delay_ms: i32,
    pub last_effective_delay_ms: i32,
    pub last_far_rel_ratio_ppm: i32,
}

impl AudioMetricsSnapshot {
    /// Format a compact structured single-line summary covering all 10 D1 metrics.
    pub fn format_summary(&self) -> String {
        format!(
            "processed_frames={} near_overruns={} far_overruns={} far_underruns={} dropped_clean_frames={} aec_resets={} absorb_frames={} raw_delay_ms={} eff_delay_ms={} far_rel_ppm={}",
            self.processed_frames,
            self.near_overruns,
            self.far_overruns,
            self.far_underruns,
            self.dropped_clean_frames,
            self.aec_resets,
            self.current_absorb_frames,
            self.last_raw_delay_ms,
            self.last_effective_delay_ms,
            self.last_far_rel_ratio_ppm,
        )
    }

    /// Returns true if any fault or anomaly counter increased compared to `prev`.
    pub fn has_fault_delta(&self, prev: &Self) -> bool {
        self.near_overruns > prev.near_overruns
            || self.far_overruns > prev.far_overruns
            || self.far_underruns > prev.far_underruns
            || self.dropped_clean_frames > prev.dropped_clean_frames
            || self.aec_resets > prev.aec_resets
            || self.current_absorb_frames > prev.current_absorb_frames
    }

    /// Returns true if a high-impact audio discontinuity counter increased since `prev`.
    fn has_critical_fault_delta(&self, prev: &Self) -> bool {
        self.near_overruns > prev.near_overruns
            || self.dropped_clean_frames > prev.dropped_clean_frames
            || self.aec_resets > prev.aec_resets
            || self.current_absorb_frames > prev.current_absorb_frames
    }
}

/// Lock-free atomic metrics exported by D1 for diagnostics and unit/integration verification.
#[derive(Debug, Default)]
pub struct AudioMetrics {
    pub near_overruns: AtomicU64,
    pub far_overruns: AtomicU64,
    pub far_underruns: AtomicU64,
    pub dropped_clean_frames: AtomicU64,
    pub processed_frames: AtomicU64,
    pub aec_resets: AtomicU64,
    pub current_absorb_frames: AtomicU32,
    pub last_raw_delay_ms: AtomicI32,
    pub last_effective_delay_ms: AtomicI32,
    pub last_far_rel_ratio_ppm: AtomicI32,
}

impl AudioMetrics {
    /// Capture a non-blocking snapshot of all 10 atomic D1 metrics.
    pub fn snapshot(&self) -> AudioMetricsSnapshot {
        AudioMetricsSnapshot {
            near_overruns: self.near_overruns.load(Ordering::Relaxed),
            far_overruns: self.far_overruns.load(Ordering::Relaxed),
            far_underruns: self.far_underruns.load(Ordering::Relaxed),
            dropped_clean_frames: self.dropped_clean_frames.load(Ordering::Relaxed),
            processed_frames: self.processed_frames.load(Ordering::Relaxed),
            aec_resets: self.aec_resets.load(Ordering::Relaxed),
            current_absorb_frames: self.current_absorb_frames.load(Ordering::Relaxed),
            last_raw_delay_ms: self.last_raw_delay_ms.load(Ordering::Relaxed),
            last_effective_delay_ms: self.last_effective_delay_ms.load(Ordering::Relaxed),
            last_far_rel_ratio_ppm: self.last_far_rel_ratio_ppm.load(Ordering::Relaxed),
        }
    }

    /// Format all 10 current metrics as a single structured diagnostic line.
    pub fn format_summary(&self) -> String {
        self.snapshot().format_summary()
    }
}

/// Measured Core Audio hardware+stream latency snapshot published from Swift control queue.
#[derive(Debug, Clone, Copy, Default)]
pub struct LatencySnapshot {
    pub out_total_ns: u64,
    pub in_total_ns: u64,
    pub near_sr: u32,
    pub far_sr: u32,
    pub generation: u32,
}

/// Lock-free seqlock allowing Swift's control queue to publish latencies while the DSP thread reads without locks.
struct LatencySeqLock {
    write_lock: Mutex<()>,
    seq: AtomicU64,
    out_total_ns: AtomicU64,
    in_total_ns: AtomicU64,
    near_sr: AtomicU32,
    far_sr: AtomicU32,
    generation: AtomicU32,
}

impl LatencySeqLock {
    fn new() -> Self {
        Self {
            write_lock: Mutex::new(()),
            seq: AtomicU64::new(0),
            out_total_ns: AtomicU64::new(0),
            in_total_ns: AtomicU64::new(0),
            near_sr: AtomicU32::new(INTERNAL_SAMPLE_RATE),
            far_sr: AtomicU32::new(INTERNAL_SAMPLE_RATE),
            generation: AtomicU32::new(0),
        }
    }

    fn publish(&self, snap: LatencySnapshot) {
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Release);
        self.out_total_ns
            .store(snap.out_total_ns, Ordering::Relaxed);
        self.in_total_ns.store(snap.in_total_ns, Ordering::Relaxed);
        self.near_sr.store(snap.near_sr, Ordering::Relaxed);
        self.far_sr.store(snap.far_sr, Ordering::Relaxed);
        self.generation.store(snap.generation, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    fn try_read(&self) -> Option<LatencySnapshot> {
        let s1 = self.seq.load(Ordering::Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let snap = LatencySnapshot {
            out_total_ns: self.out_total_ns.load(Ordering::Relaxed),
            in_total_ns: self.in_total_ns.load(Ordering::Relaxed),
            near_sr: self.near_sr.load(Ordering::Relaxed),
            far_sr: self.far_sr.load(Ordering::Relaxed),
            generation: self.generation.load(Ordering::Relaxed),
        };
        fence(Ordering::Acquire);
        let s2 = self.seq.load(Ordering::Relaxed);
        if s1 == s2 { Some(snap) } else { None }
    }
}

// ---------------------------------------------------------------------------
// macOS libdispatch non-blocking wakeup signal & QoS elevation
// ---------------------------------------------------------------------------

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
        // Best-effort QoS elevation for dedicated audio DSP thread.
        let _ = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
    }

    /// Wait-free IOProc -> DSP thread wake signal backed by Darwin `dispatch_semaphore`.
    ///
    /// When the DSP thread is active (`sleeping == false`), `notify()` executes only a single
    /// atomic swap with zero syscalls and zero locks.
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

        /// Non-blocking, wait-free wakeup safe to call inside Core Audio IOProc callbacks.
        #[inline]
        pub(crate) fn notify(&self) {
            if self.sleeping.swap(false, Ordering::AcqRel) {
                unsafe {
                    dispatch_semaphore_signal(self.sem);
                }
            }
        }

        /// Unconditionally wake the DSP thread (used on shutdown/control transitions).
        #[inline]
        pub(crate) fn notify_force(&self) {
            self.sleeping.store(false, Ordering::Release);
            unsafe {
                dispatch_semaphore_signal(self.sem);
            }
        }

        /// Prepare to sleep; caller must re-check queue emptiness after calling this.
        #[inline]
        pub(crate) fn mark_sleeping(&self) {
            self.sleeping.store(true, Ordering::SeqCst);
        }

        /// Cancel sleep intent if new data was observed after `mark_sleeping()`.
        #[inline]
        pub(crate) fn cancel_sleeping(&self) {
            self.sleeping.store(false, Ordering::Release);
        }

        /// Bounded sleep up to `timeout_ns` nanoseconds.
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

// ---------------------------------------------------------------------------
// Wait-free SPSC Producer / Consumer Bridge (IOProc <-> DSP Thread)
// ---------------------------------------------------------------------------

struct NearProducerSlot {
    samples: Producer<f32>,
    meta: Producer<BlockMeta>,
}

struct FarProducerSlot {
    left: Producer<f32>,
    right: Producer<f32>,
    meta: Producer<BlockMeta>,
}

/// Wait-free, lock-free exclusive cell for a single real-time producer thread.
///
/// Never blocks or spins: if re-entered concurrently (which Core Audio never does for
/// a single IOProc), `try_borrow_mut` returns `None` immediately and drops the block.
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

struct AudioBridgeShared {
    capturing: AtomicBool,
    latencies: LatencySeqLock,
    wake: platform::WakeSignal,
    metrics: Arc<AudioMetrics>,
}

/// Hard real-time ingress endpoints owned permanently by `EmCoreHandle`.
///
/// `push_near` and `push_far` are strictly zero-allocation, zero-lock, wait-free,
/// and safe to call directly from macOS Core Audio HAL `@convention(c)` IOProc callbacks.
pub struct AudioIngress {
    near: WaitFreeSlot<NearProducerSlot>,
    far: WaitFreeSlot<FarProducerSlot>,
    shared: Arc<AudioBridgeShared>,
}

impl AudioIngress {
    /// Enable or disable accepting samples from Core Audio IOProc callbacks.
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

    /// Hard real-time near-end (physical microphone, master clock) push entry.
    ///
    /// Zero heap allocations, zero locks. Wakes the DSP thread only when the near
    /// metadata queue transitions from empty to non-empty.
    #[inline]
    pub fn push_near(
        &self,
        mono_samples: &[f32],
        host_time_ns: u64,
        sample_time: f64,
        sample_rate: u32,
        generation: u32,
    ) -> bool {
        if !self.shared.capturing.load(Ordering::Acquire) || mono_samples.is_empty() {
            return false;
        }
        let Some(mut prod) = self.near.try_borrow_mut() else {
            self.shared
                .metrics
                .near_overruns
                .fetch_add(1, Ordering::Relaxed);
            return false;
        };

        let frames = mono_samples.len();
        let meta_free = prod.meta.slots();
        if prod.samples.slots() < frames || meta_free < 1 {
            self.shared
                .metrics
                .near_overruns
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }

        let was_empty = meta_free == prod.meta.buffer().capacity();
        // Publish samples BEFORE metadata so any popped BlockMeta guarantees all samples are visible.
        if prod.samples.push_entire_slice(mono_samples).is_err() {
            self.shared
                .metrics
                .near_overruns
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let meta = BlockMeta {
            frames: frames as u32,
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

    /// Hard real-time far-end (Core Audio Process Tap stereo speaker reference) push entry.
    ///
    /// Zero heap allocations, zero locks. Reference samples are consumed strictly by
    /// WebRTC AEC3 and discarded immediately.
    #[inline]
    pub fn push_far(
        &self,
        left_samples: &[f32],
        right_samples: &[f32],
        host_time_ns: u64,
        sample_time: f64,
        sample_rate: u32,
        generation: u32,
    ) -> bool {
        if !self.shared.capturing.load(Ordering::Acquire)
            || left_samples.is_empty()
            || left_samples.len() != right_samples.len()
        {
            return false;
        }
        let Some(mut prod) = self.far.try_borrow_mut() else {
            self.shared
                .metrics
                .far_overruns
                .fetch_add(1, Ordering::Relaxed);
            return false;
        };

        let frames = left_samples.len();
        let meta_free = prod.meta.slots();
        if prod.left.slots() < frames || prod.right.slots() < frames || meta_free < 1 {
            self.shared
                .metrics
                .far_overruns
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }

        let was_empty = meta_free == prod.meta.buffer().capacity();
        if prod.left.push_entire_slice(left_samples).is_err()
            || prod.right.push_entire_slice(right_samples).is_err()
        {
            self.shared
                .metrics
                .far_overruns
                .fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let meta = BlockMeta {
            frames: frames as u32,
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

    /// Publish measured hardware+stream latencies and nominal sample rates from the control queue.
    pub fn update_latencies(
        &self,
        out_total_ns: u64,
        in_total_ns: u64,
        near_sr: u32,
        far_sr: u32,
        generation: u32,
    ) {
        self.shared.latencies.publish(LatencySnapshot {
            out_total_ns,
            in_total_ns,
            near_sr,
            far_sr,
            generation,
        });
        self.shared.wake.notify_force();
    }

    /// Read shared atomic DSP metrics.
    pub fn metrics(&self) -> &Arc<AudioMetrics> {
        &self.shared.metrics
    }
}

/// Consumer halves of the dual SPSC ring buffers, moved into the DSP thread for each active session
/// and reclaimed cleanly on stop.
pub struct AudioConsumers {
    near_samples: Consumer<f32>,
    near_meta: Consumer<BlockMeta>,
    far_left: Consumer<f32>,
    far_right: Consumer<f32>,
    far_meta: Consumer<BlockMeta>,
    shared: Arc<AudioBridgeShared>,
}

impl AudioConsumers {
    /// Discard all buffered samples and metadata from both SPSC pairs (call while capturing is false).
    pub fn drain_stale(&mut self) {
        while self.near_meta.pop().is_ok() {}
        let n = self.near_samples.slots();
        if n > 0 {
            if let Ok(chunk) = self.near_samples.read_chunk(n) {
                chunk.commit_all();
            }
        }
        while self.far_meta.pop().is_ok() {}
        let fl = self.far_left.slots();
        if fl > 0 {
            if let Ok(chunk) = self.far_left.read_chunk(fl) {
                chunk.commit_all();
            }
        }
        let fr = self.far_right.slots();
        if fr > 0 {
            if let Ok(chunk) = self.far_right.read_chunk(fr) {
                chunk.commit_all();
            }
        }
    }

    #[inline]
    fn has_near_data(&self) -> bool {
        !self.near_meta.is_empty()
    }

    #[inline]
    fn has_far_data(&self) -> bool {
        !self.far_meta.is_empty()
    }
}

/// Create a matched pair of wait-free [`AudioIngress`] and [`AudioConsumers`].
pub fn create_audio_bridge() -> (AudioIngress, AudioConsumers) {
    let (near_s_p, near_s_c) = RingBuffer::<f32>::new(SPSC_SAMPLE_CAPACITY);
    let (near_m_p, near_m_c) = RingBuffer::<BlockMeta>::new(SPSC_META_CAPACITY);
    let (far_l_p, far_l_c) = RingBuffer::<f32>::new(SPSC_SAMPLE_CAPACITY);
    let (far_r_p, far_r_c) = RingBuffer::<f32>::new(SPSC_SAMPLE_CAPACITY);
    let (far_m_p, far_m_c) = RingBuffer::<BlockMeta>::new(SPSC_META_CAPACITY);

    let shared = Arc::new(AudioBridgeShared {
        capturing: AtomicBool::new(false),
        latencies: LatencySeqLock::new(),
        wake: platform::WakeSignal::new(),
        metrics: Arc::new(AudioMetrics::default()),
    });

    let ingress = AudioIngress {
        near: WaitFreeSlot::new(NearProducerSlot {
            samples: near_s_p,
            meta: near_m_p,
        }),
        far: WaitFreeSlot::new(FarProducerSlot {
            left: far_l_p,
            right: far_r_p,
            meta: far_m_p,
        }),
        shared: Arc::clone(&shared),
    };

    let consumers = AudioConsumers {
        near_samples: near_s_c,
        near_meta: near_m_c,
        far_left: far_l_c,
        far_right: far_r_c,
        far_meta: far_m_c,
        shared,
    };

    (ingress, consumers)
}

// ---------------------------------------------------------------------------
// Stateful Polyphase 3:1 Anti-Aliasing FIR Downsampler (48 kHz -> 16 kHz)
// ---------------------------------------------------------------------------

/// Modified Bessel function of the first kind, order 0, for Kaiser window design.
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

/// Design a normalized linear-phase Kaiser-windowed sinc low-pass FIR filter.
fn design_kaiser_lowpass<const N: usize>(
    cutoff_hz: f64,
    sample_rate_hz: f64,
    beta: f64,
) -> [f32; N] {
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
            (2.0 * std::f64::consts::PI * fc * k).sin() / (std::f64::consts::PI * k)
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
///
/// Cutoff is 7.0 kHz (-6 dB), > 41 dB attenuation at 8.0 kHz Nyquist and > 89 dB across
/// 8.5..24 kHz, maintaining exact continuity across 10 ms frame boundaries.
pub struct Downsampler3To1 {
    coeffs: [f32; DOWNSAMPLER_TAPS],
    buf: [f32; (DOWNSAMPLER_TAPS - 1) + INTERNAL_FRAME_SAMPLES],
}

impl Downsampler3To1 {
    pub fn new() -> Self {
        Self {
            coeffs: design_kaiser_lowpass::<DOWNSAMPLER_TAPS>(
                DOWNSAMPLER_CUTOFF_HZ,
                INTERNAL_SAMPLE_RATE as f64,
                DOWNSAMPLER_KAISER_BETA,
            ),
            buf: [0.0; (DOWNSAMPLER_TAPS - 1) + INTERNAL_FRAME_SAMPLES],
        }
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
    }

    /// Filter and decimate strictly 480 samples (48 kHz) into 160 samples (16 kHz).
    #[inline]
    pub fn process_frame(
        &mut self,
        input_48k: &[f32; INTERNAL_FRAME_SAMPLES],
        output_16k: &mut [f32; OUTPUT_FRAME_SAMPLES],
    ) {
        const HIST: usize = DOWNSAMPLER_TAPS - 1;
        self.buf[HIST..HIST + INTERNAL_FRAME_SAMPLES].copy_from_slice(input_48k);

        // Linear-phase symmetric FIR: h[m] == h[N-1-m], so direct dot product equals exact convolution.
        for (k, out_sample) in output_16k.iter_mut().enumerate() {
            let base = k * 3;
            let slice = &self.buf[base..base + DOWNSAMPLER_TAPS];
            let mut acc = 0.0f32;
            for (x, h) in slice.iter().zip(self.coeffs.iter()) {
                acc += *x * *h;
            }
            *out_sample = acc;
        }

        // Preserve trailing 92 samples for exact continuity into the next 10 ms frame.
        self.buf
            .copy_within(INTERNAL_FRAME_SAMPLES..HIST + INTERNAL_FRAME_SAMPLES, 0);
    }
}

impl Default for Downsampler3To1 {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Fixed-Memory Ring FIFOs, Resampler Pipelines & Causal Absorber
// ---------------------------------------------------------------------------

/// Fixed-capacity single-channel ring FIFO (allocated once, zero hot-path allocations).
struct FixedMonoFifo {
    buf: Vec<f32>,
    head: usize,
    len: usize,
}

impl FixedMonoFifo {
    fn new(cap: usize) -> Self {
        Self {
            buf: vec![0.0; cap],
            head: 0,
            len: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    fn push_slice(&mut self, src: &[f32]) {
        let cap = self.buf.len();
        if src.len() >= cap {
            let tail = &src[src.len() - cap..];
            self.buf.copy_from_slice(tail);
            self.head = 0;
            self.len = cap;
            return;
        }
        let free = cap - self.len;
        if src.len() > free {
            let drop_n = src.len() - free;
            self.head = (self.head + drop_n) % cap;
            self.len -= drop_n;
        }
        let tail_idx = (self.head + self.len) % cap;
        let first = (cap - tail_idx).min(src.len());
        self.buf[tail_idx..tail_idx + first].copy_from_slice(&src[..first]);
        let rem = src.len() - first;
        if rem > 0 {
            self.buf[..rem].copy_from_slice(&src[first..]);
        }
        self.len += src.len();
    }

    fn pop_exact(&mut self, dst: &mut [f32]) -> bool {
        if self.len < dst.len() {
            return false;
        }
        let cap = self.buf.len();
        let first = (cap - self.head).min(dst.len());
        dst[..first].copy_from_slice(&self.buf[self.head..self.head + first]);
        let rem = dst.len() - first;
        if rem > 0 {
            dst[first..].copy_from_slice(&self.buf[..rem]);
        }
        self.head = (self.head + dst.len()) % cap;
        self.len -= dst.len();
        true
    }

    fn drop_oldest(&mut self, count: usize) -> usize {
        let n = count.min(self.len);
        self.head = (self.head + n) % self.buf.len();
        self.len -= n;
        n
    }
}

/// Fixed-capacity stereo planar ring FIFO (zero hot-path allocations).
struct FixedStereoFifo {
    left: FixedMonoFifo,
    right: FixedMonoFifo,
}

impl FixedStereoFifo {
    fn new(cap: usize) -> Self {
        Self {
            left: FixedMonoFifo::new(cap),
            right: FixedMonoFifo::new(cap),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.left.len().min(self.right.len())
    }

    fn clear(&mut self) {
        self.left.clear();
        self.right.clear();
    }

    fn push_slices(&mut self, l: &[f32], r: &[f32]) {
        debug_assert_eq!(l.len(), r.len());
        self.left.push_slice(l);
        self.right.push_slice(r);
    }

    fn pop_exact(&mut self, dst_l: &mut [f32], dst_r: &mut [f32]) -> bool {
        debug_assert_eq!(dst_l.len(), dst_r.len());
        if self.len() < dst_l.len() {
            return false;
        }
        self.left.pop_exact(dst_l);
        self.right.pop_exact(dst_r);
        true
    }

    fn drop_oldest(&mut self, count: usize) -> usize {
        let nl = self.left.drop_oldest(count);
        let nr = self.right.drop_oldest(count);
        nl.min(nr)
    }
}

/// Compute exact startup output sample deficit of `SincFixedIn` due to its symmetric sinc lookahead.
fn sinc_startup_pad_samples(input_sr: u32) -> usize {
    let ratio = INTERNAL_SAMPLE_RATE as f64 / input_sr.clamp(8_000, 192_000) as f64;
    // Matches rubato `SincFixedIn`: first chunk spans [-sinc_len/2 .. chunk_size - sinc_len - 1 - ceil(1/ratio)]
    (((64.0 * 0.5 + 1.0) * ratio) + 1.0).ceil() as usize
}

/// Replace any non-finite (`NaN`/`±Inf`) sample with `0.0` in-place so abnormal FFI input
/// can never poison stateful FIR / Sinc / AEC3 adaptive filters.
#[inline]
fn sanitize_in_place(samples: &mut [f32]) {
    for s in samples.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        }
    }
}

/// Build a low-latency `SincFixedIn` resampler targeting 48 kHz output with pre-allocated buffers.
/// Returns `None` instead of panicking if resampler construction ever fails.
fn make_sinc_resampler(
    input_sr: u32,
    channels: usize,
) -> Option<(SincFixedIn<f32>, Vec<Vec<f32>>, usize)> {
    let sr = input_sr.clamp(8_000, 192_000);
    let ratio = INTERNAL_SAMPLE_RATE as f64 / sr as f64;
    // Keep chunk_size >= 128 (>= 2 * sinc_len) across all rates 8..192 kHz.
    let chunk_size = ((sr as usize) / 200).clamp(128, 512);
    let params = SincInterpolationParameters {
        sinc_len: 64,
        f_cutoff: 0.94,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };
    let resampler =
        match SincFixedIn::<f32>::new(ratio, RUBATO_MAX_REL_RATIO, params, chunk_size, channels) {
            Ok(r) => r,
            Err(err) => {
                eprintln!(
                    "stenel-mic-dsp: SincFixedIn init failed for sr={sr} ch={channels}: {err}"
                );
                return None;
            }
        };
    let out_buf = resampler.output_buffer_allocate(true);
    Some((resampler, out_buf, chunk_size))
}

/// Coarse clock-rate estimator from consecutive `(host_time_ns, sample_time)` pairs.
struct ClockRateTracker {
    prev_host_ns: u64,
    prev_sample_time: f64,
    has_prev: bool,
    ema_rate_ratio: f64,
    valid_updates: u32,
}

impl ClockRateTracker {
    fn new() -> Self {
        Self {
            prev_host_ns: 0,
            prev_sample_time: 0.0,
            has_prev: false,
            ema_rate_ratio: 1.0,
            valid_updates: 0,
        }
    }

    fn reset(&mut self) {
        self.has_prev = false;
        self.ema_rate_ratio = 1.0;
        self.valid_updates = 0;
    }

    fn observe(&mut self, host_time_ns: u64, sample_time: f64, nominal_sr: u32) {
        if nominal_sr == 0 || !sample_time.is_finite() {
            return;
        }
        if self.has_prev {
            let dh = host_time_ns.saturating_sub(self.prev_host_ns);
            let ds = sample_time - self.prev_sample_time;
            // Require >= 5 ms baseline interval to reject tiny timestamp jitter.
            if dh >= 5_000_000 && ds > 0.0 {
                let measured_sr = ds / (dh as f64 * 1e-9);
                let ratio = measured_sr / nominal_sr as f64;
                // Accept only physically plausible clock drift (<= ±1%).
                if (0.99..=1.01).contains(&ratio) {
                    if self.valid_updates == 0 {
                        self.ema_rate_ratio = ratio;
                    } else {
                        self.ema_rate_ratio = 0.98 * self.ema_rate_ratio + 0.02 * ratio;
                    }
                    self.valid_updates = self.valid_updates.saturating_add(1);
                    self.prev_host_ns = host_time_ns;
                    self.prev_sample_time = sample_time;
                } else {
                    // Discontinuity in timestamps: re-anchor cleanly.
                    self.prev_host_ns = host_time_ns;
                    self.prev_sample_time = sample_time;
                }
            }
        } else {
            self.prev_host_ns = host_time_ns;
            self.prev_sample_time = sample_time;
            self.has_prev = true;
        }
    }

    #[inline]
    fn rate_ratio(&self) -> f64 {
        self.ema_rate_ratio
    }
}

/// Near-end 4-stage fixed-memory framing pipeline (SPSC -> gather -> optional rubato -> 48 kHz FIFO).
struct NearPipeline {
    input_sr: u32,
    resampler: Option<SincFixedIn<f32>>,
    gather: [Vec<f32>; 1],
    gather_len: usize,
    chunk_size: usize,
    out_buf: Vec<Vec<f32>>,
    fifo: FixedMonoFifo,
    startup_pad: usize,
    /// Estimated host timestamp (ns) of the head (oldest unread sample) in `fifo`.
    head_host_ns: f64,
    has_timestamp: bool,
    clock_tracker: ClockRateTracker,
}

impl NearPipeline {
    fn new(input_sr: u32) -> Self {
        let mut p = Self {
            input_sr: 0,
            resampler: None,
            gather: [Vec::new()],
            gather_len: 0,
            chunk_size: 240,
            out_buf: Vec::new(),
            fifo: FixedMonoFifo::new(FIFO_48K_CAPACITY),
            startup_pad: 0,
            head_host_ns: 0.0,
            has_timestamp: false,
            clock_tracker: ClockRateTracker::new(),
        };
        p.reconfigure(input_sr);
        p
    }

    fn reconfigure(&mut self, input_sr: u32) {
        let sr = if input_sr == 0 {
            INTERNAL_SAMPLE_RATE
        } else {
            input_sr.clamp(8_000, 192_000)
        };
        self.input_sr = sr;
        self.gather_len = 0;
        self.fifo.clear();
        self.has_timestamp = false;
        self.clock_tracker.reset();

        if sr == INTERNAL_SAMPLE_RATE {
            self.resampler = None;
            self.chunk_size = 240;
            self.out_buf.clear();
            self.startup_pad = 0;
        } else if let Some((resamp, out_buf, chunk_size)) = make_sinc_resampler(sr, 1) {
            self.gather[0].resize(chunk_size, 0.0);
            self.chunk_size = chunk_size;
            self.out_buf = out_buf;
            self.resampler = Some(resamp);
            self.startup_pad = sinc_startup_pad_samples(sr).min(INTERNAL_FRAME_SAMPLES / 2);
            self.prime_startup_pad();
        } else {
            self.resampler = None;
            self.chunk_size = 240;
            self.out_buf.clear();
            self.startup_pad = 0;
        }
    }

    fn prime_startup_pad(&mut self) {
        if self.startup_pad > 0 {
            let zeros = [0.0f32; INTERNAL_FRAME_SAMPLES / 2];
            self.fifo.push_slice(&zeros[..self.startup_pad]);
        }
    }

    fn reset(&mut self) {
        self.gather_len = 0;
        self.fifo.clear();
        self.has_timestamp = false;
        self.clock_tracker.reset();
        if let Some(r) = self.resampler.as_mut() {
            r.reset();
            self.prime_startup_pad();
        }
    }

    #[inline]
    fn group_delay_ns(&self) -> i64 {
        match &self.resampler {
            Some(r) => {
                (((r.output_delay() + self.startup_pad) as f64) * 1e9 / INTERNAL_SAMPLE_RATE as f64)
                    as i64
            }
            None => 0,
        }
    }

    fn ingest_block(&mut self, samples: &[f32], meta: BlockMeta) {
        let block_sr = if meta.sample_rate == 0 {
            self.input_sr
        } else {
            meta.sample_rate
        };
        if block_sr != self.input_sr {
            self.reconfigure(block_sr);
        }

        self.clock_tracker
            .observe(meta.host_time_ns, meta.sample_time, self.input_sr);

        // Anchor the FIFO head timestamp based on samples currently queued ahead of this new block.
        if meta.host_time_ns > 0 {
            let queued_ns = (self.gather_len as f64 / self.input_sr as f64
                + self.fifo.len() as f64 / INTERNAL_SAMPLE_RATE as f64)
                * 1e9;
            let inferred_head = meta.host_time_ns as f64 - queued_ns;
            if !self.has_timestamp || (inferred_head - self.head_host_ns).abs() > 25_000_000.0 {
                self.head_host_ns = inferred_head;
                self.has_timestamp = true;
            } else {
                // Lightly track hardware timestamp without injecting callback jitter.
                self.head_host_ns = 0.9 * self.head_host_ns + 0.1 * inferred_head;
            }
        }

        if self.resampler.is_none() {
            // 48 kHz master clock bypass: direct copy, zero group delay.
            self.fifo.push_slice(samples);
            return;
        }

        let mut offset = 0;
        while offset < samples.len() {
            let take = (self.chunk_size - self.gather_len).min(samples.len() - offset);
            self.gather[0][self.gather_len..self.gather_len + take]
                .copy_from_slice(&samples[offset..offset + take]);
            self.gather_len += take;
            offset += take;

            if self.gather_len == self.chunk_size {
                if let Some(resamp) = self.resampler.as_mut() {
                    if let Ok((_in_used, out_len)) =
                        resamp.process_into_buffer(&self.gather, &mut self.out_buf, None)
                    {
                        self.fifo.push_slice(&self.out_buf[0][..out_len]);
                    }
                }
                self.gather_len = 0;
            }
        }
    }

    fn pop_10ms_frame(&mut self, dst: &mut [f32; INTERNAL_FRAME_SAMPLES]) -> Option<u64> {
        if !self.fifo.pop_exact(dst) {
            return None;
        }
        let ts_ns = self.head_host_ns.max(0.0) as u64;
        self.head_host_ns += 10_000_000.0;
        Some(ts_ns)
    }
}

/// Far-end 4-stage fixed-memory pipeline with two-stage closed-loop PLL async resampling.
struct FarPipeline {
    input_sr: u32,
    resampler: Option<SincFixedIn<f32>>,
    gather: [Vec<f32>; 2],
    gather_len: usize,
    chunk_size: usize,
    out_buf: Vec<Vec<f32>>,
    fifo: FixedStereoFifo,
    startup_pad: usize,
    startup_prefilled: bool,
    head_host_ns: f64,
    has_timestamp: bool,
    clock_tracker: ClockRateTracker,
    /// Low-bandwidth PI controller state for fine PLL tracking.
    fill_ema_ms: f64,
    fill_ema_init: bool,
    pi_integral: f64,
    current_rel_ratio: f64,
}

impl FarPipeline {
    fn new(input_sr: u32) -> Self {
        let mut p = Self {
            input_sr: INTERNAL_SAMPLE_RATE,
            resampler: None,
            gather: [Vec::new(), Vec::new()],
            gather_len: 0,
            chunk_size: 240,
            out_buf: Vec::new(),
            fifo: FixedStereoFifo::new(FIFO_48K_CAPACITY),
            startup_pad: 0,
            startup_prefilled: false,
            head_host_ns: 0.0,
            has_timestamp: false,
            clock_tracker: ClockRateTracker::new(),
            fill_ema_ms: 0.0,
            fill_ema_init: false,
            pi_integral: 0.0,
            current_rel_ratio: 1.0,
        };
        p.reconfigure(input_sr);
        p
    }

    fn prime_startup_pad(&mut self) {
        if self.startup_pad > 0 {
            let zeros = [0.0f32; INTERNAL_FRAME_SAMPLES / 2];
            self.fifo
                .push_slices(&zeros[..self.startup_pad], &zeros[..self.startup_pad]);
        }
    }

    /// Inject 20 ms (`FAR_STARTUP_PREFILL_SAMPLES`) of silence cushion on first block arrival
    /// after initialization/reset/long pause to eliminate startup underrun bouncing.
    fn prime_startup_prefill(&mut self) {
        let zeros = [0.0f32; INTERNAL_FRAME_SAMPLES];
        let mut remaining = FAR_STARTUP_PREFILL_SAMPLES;
        while remaining > 0 {
            let n = remaining.min(INTERNAL_FRAME_SAMPLES);
            self.fifo.push_slices(&zeros[..n], &zeros[..n]);
            remaining -= n;
        }
    }

    fn mark_needs_startup_prefill(&mut self) {
        self.startup_prefilled = false;
    }

    fn reconfigure(&mut self, input_sr: u32) {
        let sr = if input_sr == 0 {
            INTERNAL_SAMPLE_RATE
        } else {
            input_sr.clamp(8_000, 192_000)
        };
        self.input_sr = sr;
        self.gather_len = 0;
        self.fifo.clear();
        self.startup_prefilled = false;
        self.has_timestamp = false;
        self.clock_tracker.reset();
        if let Some((resampler, out_buf, chunk_size)) = make_sinc_resampler(sr, 2) {
            self.resampler = Some(resampler);
            self.gather[0].resize(chunk_size, 0.0);
            self.gather[1].resize(chunk_size, 0.0);
            self.chunk_size = chunk_size;
            self.out_buf = out_buf;
            self.startup_pad = sinc_startup_pad_samples(sr).min(INTERNAL_FRAME_SAMPLES / 2);
            self.prime_startup_pad();
        } else {
            self.resampler = None;
            self.chunk_size = 240;
            self.out_buf.clear();
            self.startup_pad = 0;
        }
        self.reset_pll();
    }

    fn reset(&mut self) {
        if let Some(resamp) = self.resampler.as_mut() {
            resamp.reset();
        }
        self.gather_len = 0;
        self.fifo.clear();
        self.startup_prefilled = false;
        self.prime_startup_pad();
        self.has_timestamp = false;
        self.clock_tracker.reset();
        self.reset_pll();
    }

    fn reset_pll(&mut self) {
        self.fill_ema_init = false;
        self.fill_ema_ms = 0.0;
        self.pi_integral = 0.0;
        self.current_rel_ratio = 1.0;
        if let Some(resamp) = self.resampler.as_mut() {
            let _ = resamp.set_resample_ratio_relative(1.0, false);
        }
    }

    #[inline]
    fn group_delay_ns(&self) -> i64 {
        match &self.resampler {
            Some(r) => {
                (((r.output_delay() + self.startup_pad) as f64) * 1e9 / INTERNAL_SAMPLE_RATE as f64)
                    as i64
            }
            None => 0,
        }
    }

    #[inline]
    fn total_buffered_ms(&self, spsc_samples: usize) -> f64 {
        let in_ms = ((spsc_samples + self.gather_len) as f64 / self.input_sr as f64) * 1000.0;
        let out_ms = (self.fifo.len() as f64 / INTERNAL_SAMPLE_RATE as f64) * 1000.0;
        in_ms + out_ms
    }

    /// Update two-stage closed-loop PLL relative ratio (clamped to ±0.5%).
    ///
    /// Positive `err_ms` (buffer fuller than target midpoint) decreases `rel_ratio < 1.0`,
    /// causing `SincFixedIn` to consume input slightly faster per 480 output samples.
    fn update_pll_with_fill(
        &mut self,
        fill_ms: f64,
        target_fill_ms: f64,
        near_rate_ratio: f64,
    ) -> f64 {
        if !self.fill_ema_init {
            self.fill_ema_ms = fill_ms;
            self.fill_ema_init = true;
        } else {
            self.fill_ema_ms = 0.96 * self.fill_ema_ms + 0.04 * fill_ms;
        }

        // Stage 1 (coarse): ratio from hardware (mHostTime, mSampleTime) rates.
        let far_rate = self.clock_tracker.rate_ratio().max(0.99);
        let coarse_ratio =
            (near_rate_ratio / far_rate).clamp(1.0 - MAX_PLL_REL_DELTA, 1.0 + MAX_PLL_REL_DELTA);

        // Stage 2 (fine): low-bandwidth PI controller around target midpoint (50 ms).
        // Real quartz crystal drift is 20-50 ppm; keep fine slew tightly bounded (<= ±30 ppm)
        // inside the healthy buffer zone [10 ms, 110 ms] so AEC3's linear filter stays phase-locked,
        // while allowing full ±0.5% (±5000 ppm) authority if watermark approaches overflow/underrun.
        let err_ms = self.fill_ema_ms - target_fill_ms;
        let effective_err = if err_ms.abs() < 3.0 { 0.0 } else { err_ms };
        const KP_GENTLE: f64 = 3.0e-7; // 0.3 ppm per ms -> max ~12 ppm at 40 ms offset
        const KI_GENTLE: f64 = 5.0e-10; // ~0.05 ppm/s per ms -> smoothly tracks 20-50 ppm crystal drift
        const GENTLE_LIMIT: f64 = 8.0e-5; // ±80 ppm in healthy zone (covers all quartz crystals)

        let pi_correction = if self.fill_ema_ms > 110.0 {
            // Approaching high-water overflow: engage stronger proportional drain up to ±0.5%.
            let guard_err = self.fill_ema_ms - target_fill_ms;
            self.pi_integral = (self.pi_integral + 1.0e-8 * guard_err)
                .clamp(-MAX_PLL_REL_DELTA, MAX_PLL_REL_DELTA);
            (4.0e-5 * guard_err + self.pi_integral).clamp(-MAX_PLL_REL_DELTA, MAX_PLL_REL_DELTA)
        } else if self.fill_ema_ms < 15.0 {
            // Approaching low-water underrun: smoothly engage accelerated refill up to +0.5%
            // (negative pi_correction -> rel_ratio > 1.0 -> outputs more samples per input chunk).
            let deficit_ms = 15.0 - self.fill_ema_ms;
            let guard_err = self.fill_ema_ms - target_fill_ms; // negative
            self.pi_integral = (self.pi_integral + 1.0e-8 * guard_err)
                .clamp(-MAX_PLL_REL_DELTA, MAX_PLL_REL_DELTA);
            let low_p = -(GENTLE_LIMIT + 3.0e-4 * deficit_ms);
            (low_p + self.pi_integral).clamp(-MAX_PLL_REL_DELTA, MAX_PLL_REL_DELTA)
        } else {
            self.pi_integral =
                (self.pi_integral + KI_GENTLE * effective_err).clamp(-GENTLE_LIMIT, GENTLE_LIMIT);
            (KP_GENTLE * effective_err + self.pi_integral).clamp(-GENTLE_LIMIT, GENTLE_LIMIT)
        };

        let target_rel = (coarse_ratio * (1.0 - pi_correction))
            .clamp(1.0 - MAX_PLL_REL_DELTA, 1.0 + MAX_PLL_REL_DELTA);
        self.current_rel_ratio = target_rel;
        if let Some(resamp) = self.resampler.as_mut() {
            let _ = resamp.set_resample_ratio_relative(target_rel, true);
        }
        target_rel
    }

    fn ingest_block(&mut self, left: &[f32], right: &[f32], meta: BlockMeta) {
        let block_sr = if meta.sample_rate == 0 {
            self.input_sr
        } else {
            meta.sample_rate
        };
        if block_sr != self.input_sr {
            self.reconfigure(block_sr);
        }

        if !self.startup_prefilled {
            self.prime_startup_prefill();
            self.startup_prefilled = true;
        }

        if meta.host_time_ns > 0 {
            self.clock_tracker
                .observe(meta.host_time_ns, meta.sample_time, self.input_sr);

            let queued_ns = (self.gather_len as f64 / self.input_sr as f64
                + self.fifo.len() as f64 / INTERNAL_SAMPLE_RATE as f64)
                * 1e9;
            let inferred_head = meta.host_time_ns as f64 - queued_ns;
            if !self.has_timestamp || (inferred_head - self.head_host_ns).abs() > 25_000_000.0 {
                self.head_host_ns = inferred_head;
                self.has_timestamp = true;
            } else {
                self.head_host_ns = 0.9 * self.head_host_ns + 0.1 * inferred_head;
            }
        } else {
            // Invalid zero timestamp from idle/clockless tap: never anchor head_host_ns from 0.
            self.has_timestamp = false;
        }

        if self.resampler.is_none() {
            self.fifo.push_slices(left, right);
            return;
        }

        let mut offset = 0;
        let total = left.len();
        while offset < total {
            let take = (self.chunk_size - self.gather_len).min(total - offset);
            self.gather[0][self.gather_len..self.gather_len + take]
                .copy_from_slice(&left[offset..offset + take]);
            self.gather[1][self.gather_len..self.gather_len + take]
                .copy_from_slice(&right[offset..offset + take]);
            self.gather_len += take;
            offset += take;

            if self.gather_len == self.chunk_size {
                if let Some(resamp) = self.resampler.as_mut()
                    && let Ok((_in_used, out_len)) =
                        resamp.process_into_buffer(&self.gather, &mut self.out_buf, None)
                {
                    self.fifo
                        .push_slices(&self.out_buf[0][..out_len], &self.out_buf[1][..out_len]);
                }
                self.gather_len = 0;
            }
        }
    }

    fn pop_10ms_frame(
        &mut self,
        dst_l: &mut [f32; INTERNAL_FRAME_SAMPLES],
        dst_r: &mut [f32; INTERNAL_FRAME_SAMPLES],
    ) -> Option<u64> {
        if !self.fifo.pop_exact(dst_l, dst_r) {
            return None;
        }
        if !self.has_timestamp || self.head_host_ns <= 0.0 {
            return Some(0);
        }
        let ts_ns = self.head_host_ns as u64;
        self.head_host_ns += 10_000_000.0;
        Some(ts_ns)
    }

    /// Trim excess buffered output back toward `target_fill_ms` on high-water overflow.
    fn trim_to_target(&mut self, target_fill_ms: f64) {
        let target_samples = ((target_fill_ms / 1000.0) * INTERNAL_SAMPLE_RATE as f64) as usize;
        if self.fifo.len() > target_samples {
            let drop_n = self.fifo.len() - target_samples;
            let dropped = self.fifo.drop_oldest(drop_n);
            self.head_host_ns += (dropped as f64 / INTERNAL_SAMPLE_RATE as f64) * 1e9;
        }
        self.reset_pll();
    }
}

/// Fixed-capacity near-end causal absorption delay line (up to 320 ms, zero hot-path allocations).
#[derive(Clone)]
struct AbsorbSlot {
    pcm: [f32; INTERNAL_FRAME_SAMPLES],
    host_time_ns: u64,
}

impl Default for AbsorbSlot {
    fn default() -> Self {
        Self {
            pcm: [0.0; INTERNAL_FRAME_SAMPLES],
            host_time_ns: 0,
        }
    }
}

struct CausalAbsorbRing {
    slots: Vec<AbsorbSlot>,
    head: usize,
    len: usize,
    target_frames: usize,
}

impl CausalAbsorbRing {
    fn new(initial_frames: usize) -> Self {
        let target = initial_frames.min(MAX_ABSORB_FRAMES - 1);
        Self {
            slots: vec![AbsorbSlot::default(); MAX_ABSORB_FRAMES],
            head: 0,
            len: 0,
            target_frames: target,
        }
    }

    fn clear(&mut self, initial_frames: usize) {
        self.head = 0;
        self.len = 0;
        self.target_frames = initial_frames.min(MAX_ABSORB_FRAMES - 1);
    }

    #[inline]
    fn target_frames(&self) -> usize {
        self.target_frames
    }

    fn expand_target(&mut self, new_target: usize) -> bool {
        let clamped = new_target.min(MAX_ABSORB_FRAMES - 1);
        if clamped > self.target_frames {
            self.target_frames = clamped;
            true
        } else {
            false
        }
    }

    /// Push a newly framed 10 ms near-end frame and pop the delayed frame for AEC capture.
    ///
    /// While the ring is filling up to `target_frames` (startup or dynamic non-causal expansion),
    /// writes a silent frame into `out_pcm` with shifted timestamp `host_time_ns - target*10ms`,
    /// allowing `process_render` to advance ahead of `process_capture` and restore positive causality.
    fn push_and_pop(
        &mut self,
        in_pcm: &[f32; INTERNAL_FRAME_SAMPLES],
        in_host_ns: u64,
        out_pcm: &mut [f32; INTERNAL_FRAME_SAMPLES],
    ) -> u64 {
        if self.target_frames == 0 && self.len == 0 {
            out_pcm.copy_from_slice(in_pcm);
            return in_host_ns;
        }

        // Push incoming frame at tail.
        let tail = (self.head + self.len) % MAX_ABSORB_FRAMES;
        if self.len == MAX_ABSORB_FRAMES {
            // Overwrite oldest if saturated.
            self.head = (self.head + 1) % MAX_ABSORB_FRAMES;
            self.len -= 1;
        }
        self.slots[tail].pcm.copy_from_slice(in_pcm);
        self.slots[tail].host_time_ns = in_host_ns;
        self.len += 1;

        if self.len <= self.target_frames {
            // Still accumulating causal absorption depth: output zero capture frame so render leads.
            out_pcm.fill(0.0);
            in_host_ns.saturating_sub((self.target_frames as u64) * 10_000_000)
        } else {
            let slot = &self.slots[self.head];
            out_pcm.copy_from_slice(&slot.pcm);
            let ts = slot.host_time_ns;
            self.head = (self.head + 1) % MAX_ABSORB_FRAMES;
            self.len -= 1;
            ts
        }
    }

    /// Pop one remaining buffered frame during graceful drain.
    fn pop_remaining(&mut self, out_pcm: &mut [f32; INTERNAL_FRAME_SAMPLES]) -> Option<u64> {
        if self.len == 0 {
            return None;
        }
        let slot = &self.slots[self.head];
        out_pcm.copy_from_slice(&slot.pcm);
        let ts = slot.host_time_ns;
        self.head = (self.head + 1) % MAX_ABSORB_FRAMES;
        self.len -= 1;
        Some(ts)
    }
}

/// Core stateful D1 DSP engine (testable synchronously or hosted on the dedicated OS DSP thread).
struct DspCore<A: AecProcessor> {
    config: AudioConfig,
    aec: A,
    near: NearPipeline,
    far: FarPipeline,
    absorb: CausalAbsorbRing,
    downsampler: Downsampler3To1,
    latencies: LatencySnapshot,
    current_generation: u32,
    smoothed_raw_delay_ns: f64,
    delay_ema_init: bool,
    delay_jump_streak: u32,
    far_active_hold_rem: u32,
    /// Counts down from >= 20 frames (200 ms) after any non-zero far-end frame;
    /// AEC resets and dynamic causal absorption expansion are strictly gated on this.
    far_active_recent_frames: u32,
    far_had_data: bool,
    consecutive_far_underruns: u32,
    last_far_overruns: u64,
    // Short raised-cosine crossfade state applied after necessary AEC resets (3 ms @ 48 kHz).
    last_aec_out_sample: f32,
    aec_xfade_anchor: f32,
    aec_xfade_fadeout_active: bool,
    aec_xfade_fadeout_pos: usize,
    aec_xfade_fadein_armed: bool,
    aec_xfade_fadein_pos: usize,
    aec_xfade_wait_samples: usize,
    // Pre-allocated block & 10 ms frame scratch buffers (zero heap allocation in hot loop).
    scratch_near: Vec<f32>,
    scratch_far_l: Vec<f32>,
    scratch_far_r: Vec<f32>,
    near_raw_frame: [f32; INTERNAL_FRAME_SAMPLES],
    near_aec_frame: [f32; INTERNAL_FRAME_SAMPLES],
    far_l_frame: [f32; INTERNAL_FRAME_SAMPLES],
    far_r_frame: [f32; INTERNAL_FRAME_SAMPLES],
    out_16k_frame: [f32; OUTPUT_FRAME_SAMPLES],
    far_rms_thresh: f32,
}

impl<A: AecProcessor> DspCore<A> {
    fn new(aec: A, config: AudioConfig, initial_latencies: LatencySnapshot) -> Self {
        let near_sr = if initial_latencies.near_sr == 0 {
            INTERNAL_SAMPLE_RATE
        } else {
            initial_latencies.near_sr
        };
        let far_sr = if initial_latencies.far_sr == 0 {
            INTERNAL_SAMPLE_RATE
        } else {
            initial_latencies.far_sr
        };
        let far_rms_thresh = 10.0f32.powf(config.far_active_threshold_dbfs / 20.0);
        let initial_absorb = config.initial_causal_absorb_frames;

        Self {
            config,
            aec,
            near: NearPipeline::new(near_sr),
            far: FarPipeline::new(far_sr),
            absorb: CausalAbsorbRing::new(initial_absorb),
            downsampler: Downsampler3To1::new(),
            latencies: initial_latencies,
            current_generation: initial_latencies.generation,
            smoothed_raw_delay_ns: 0.0,
            delay_ema_init: false,
            delay_jump_streak: 0,
            far_active_hold_rem: 0,
            far_active_recent_frames: 0,
            far_had_data: false,
            consecutive_far_underruns: 0,
            last_far_overruns: 0,
            last_aec_out_sample: 0.0,
            aec_xfade_anchor: 0.0,
            aec_xfade_fadeout_active: false,
            aec_xfade_fadeout_pos: 0,
            aec_xfade_fadein_armed: false,
            aec_xfade_fadein_pos: 0,
            aec_xfade_wait_samples: 0,
            scratch_near: vec![0.0; DSP_SCRATCH_CAPACITY],
            scratch_far_l: vec![0.0; DSP_SCRATCH_CAPACITY],
            scratch_far_r: vec![0.0; DSP_SCRATCH_CAPACITY],
            near_raw_frame: [0.0; INTERNAL_FRAME_SAMPLES],
            near_aec_frame: [0.0; INTERNAL_FRAME_SAMPLES],
            far_l_frame: [0.0; INTERNAL_FRAME_SAMPLES],
            far_r_frame: [0.0; INTERNAL_FRAME_SAMPLES],
            out_16k_frame: [0.0; OUTPUT_FRAME_SAMPLES],
            far_rms_thresh,
        }
    }

    #[inline]
    fn has_recent_far_activity(&self) -> bool {
        self.far_active_recent_frames > 0 || self.far_active_hold_rem > 0
    }

    #[inline]
    fn compute_far_frame_active(&self) -> bool {
        let mut sum_sq = 0.0f32;
        for (&l, &r) in self.far_l_frame.iter().zip(self.far_r_frame.iter()) {
            sum_sq += l * l + r * r;
        }
        let rms = (sum_sq / (2 * INTERNAL_FRAME_SAMPLES) as f32).sqrt();
        rms >= self.far_rms_thresh
    }

    /// Reset AEC and arm the 3 ms raised-cosine output crossfade to prevent hard clicks/pops.
    fn reset_aec_with_crossfade(&mut self, metrics: &AudioMetrics) {
        self.aec.reset();
        self.aec_xfade_anchor = self.last_aec_out_sample;
        self.aec_xfade_fadeout_active = true;
        self.aec_xfade_fadeout_pos = 0;
        self.aec_xfade_fadein_armed = true;
        self.aec_xfade_fadein_pos = 0;
        self.aec_xfade_wait_samples = 0;
        metrics.aec_resets.fetch_add(1, Ordering::Relaxed);
    }

    /// Apply 3 ms raised-cosine crossfade across post-reset boundaries (zero allocation).
    #[inline]
    fn apply_post_reset_crossfade(&mut self) {
        if !self.aec_xfade_fadeout_active && !self.aec_xfade_fadein_armed {
            return;
        }
        let inv_len = std::f32::consts::PI / (AEC_RESET_XFADE_SAMPLES as f32);
        for s in self.near_aec_frame.iter_mut() {
            if self.aec_xfade_fadein_armed {
                if self.aec_xfade_fadein_pos == 0 {
                    if s.abs() >= 1e-4 {
                        // Signal has emerged from pipeline warmup: ramp smoothly from 0 -> 1.
                        let w_in = 0.5 * (1.0 - (inv_len * 1.0).cos());
                        *s *= w_in;
                        self.aec_xfade_fadein_pos = 1;
                    } else {
                        self.aec_xfade_wait_samples += 1;
                        // Allow up to 10 frames (100 ms) for QMF flush or absorb expansion warmup
                        // before disarming fade-in on genuinely silent capture.
                        if self.aec_xfade_wait_samples >= INTERNAL_FRAME_SAMPLES * 10 {
                            self.aec_xfade_fadein_armed = false;
                        }
                    }
                } else {
                    let p = self.aec_xfade_fadein_pos;
                    let w_in = 0.5 * (1.0 - (inv_len * ((p + 1) as f32)).cos());
                    *s *= w_in;
                    self.aec_xfade_fadein_pos += 1;
                    if self.aec_xfade_fadein_pos >= AEC_RESET_XFADE_SAMPLES {
                        self.aec_xfade_fadein_armed = false;
                    }
                }
            }

            if self.aec_xfade_fadeout_active {
                let p = self.aec_xfade_fadeout_pos;
                let w_out = 0.5 * (1.0 + (inv_len * ((p + 1) as f32)).cos());
                *s += self.aec_xfade_anchor * w_out;
                self.aec_xfade_fadeout_pos += 1;
                if self.aec_xfade_fadeout_pos >= AEC_RESET_XFADE_SAMPLES {
                    self.aec_xfade_fadeout_active = false;
                }
            }
        }
    }

    fn handle_topology_reset(
        &mut self,
        new_gen: u32,
        clean_tx: &std::sync::mpsc::SyncSender<CleanAudioFrame>,
        metrics: &AudioMetrics,
    ) {
        // Bug #3: Flush all in-flight valid near-end frames still sitting in the causal
        // absorption ring (and any complete older-generation frames already in near.fifo)
        // through the downsampler before clearing pipeline state so tail speech is never lost.
        while let Some(host_ns) = self.absorb.pop_remaining(&mut self.near_aec_frame) {
            self.last_aec_out_sample = self.near_aec_frame[INTERNAL_FRAME_SAMPLES - 1];
            self.downsampler
                .process_frame(&self.near_aec_frame, &mut self.out_16k_frame);
            let frame = CleanAudioFrame {
                pcm_16k_f32: self.out_16k_frame,
                host_time_ns: host_ns,
                far_active: false,
                aec_converged: true,
            };
            if clean_tx.try_send(frame).is_err() {
                metrics.dropped_clean_frames.fetch_add(1, Ordering::Relaxed);
            }
            metrics.processed_frames.fetch_add(1, Ordering::Relaxed);
        }
        while let Some(host_ns) = self.near.pop_10ms_frame(&mut self.near_raw_frame) {
            self.last_aec_out_sample = self.near_raw_frame[INTERNAL_FRAME_SAMPLES - 1];
            self.downsampler
                .process_frame(&self.near_raw_frame, &mut self.out_16k_frame);
            let frame = CleanAudioFrame {
                pcm_16k_f32: self.out_16k_frame,
                host_time_ns: host_ns,
                far_active: false,
                aec_converged: true,
            };
            if clean_tx.try_send(frame).is_err() {
                metrics.dropped_clean_frames.fetch_add(1, Ordering::Relaxed);
            }
            metrics.processed_frames.fetch_add(1, Ordering::Relaxed);
        }

        self.current_generation = new_gen;
        self.near.reset();
        self.far.reset();
        self.absorb.clear(self.config.initial_causal_absorb_frames);
        self.downsampler.reset();
        self.reset_aec_with_crossfade(metrics);
        self.delay_ema_init = false;
        self.smoothed_raw_delay_ns = 0.0;
        self.delay_jump_streak = 0;
        self.far_active_hold_rem = 0;
        self.far_active_recent_frames = 0;
        self.far_had_data = false;
        self.consecutive_far_underruns = 0;
        metrics
            .current_absorb_frames
            .store(self.absorb.target_frames() as u32, Ordering::Relaxed);
    }

    /// Pull latest hardware latency snapshot without blocking.
    fn sync_latencies(
        &mut self,
        consumers: &AudioConsumers,
        clean_tx: &std::sync::mpsc::SyncSender<CleanAudioFrame>,
    ) {
        if let Some(snap) = consumers.shared.latencies.try_read() {
            let gen_changed = snap.generation > self.current_generation;
            self.latencies = snap;
            if gen_changed {
                self.handle_topology_reset(snap.generation, clean_tx, &consumers.shared.metrics);
            }
            if snap.near_sr != 0 && snap.near_sr != self.near.input_sr {
                self.near.reconfigure(snap.near_sr);
            }
            if snap.far_sr != 0 && snap.far_sr != self.far.input_sr {
                self.far.reconfigure(snap.far_sr);
            }
        }
    }

    /// Pop available blocks from both SPSC ring buffers into the 4-stage framing pipelines.
    fn ingest_available(
        &mut self,
        consumers: &mut AudioConsumers,
        clean_tx: &std::sync::mpsc::SyncSender<CleanAudioFrame>,
    ) {
        // 1. Ingest near-end blocks (master clock).
        while let Ok(meta) = consumers.near_meta.pop() {
            let frames = meta.frames as usize;
            if self.scratch_near.len() < frames {
                self.scratch_near.resize(frames, 0.0);
            }
            if consumers
                .near_samples
                .pop_entire_slice(&mut self.scratch_near[..frames])
                .is_err()
            {
                break;
            }
            if meta.generation < self.current_generation {
                continue;
            }
            if meta.generation > self.current_generation {
                self.handle_topology_reset(meta.generation, clean_tx, &consumers.shared.metrics);
            }
            sanitize_in_place(&mut self.scratch_near[..frames]);
            self.near.ingest_block(&self.scratch_near[..frames], meta);
            // Stop pulling excessive backlog if FIFO is near full so we keep processing 10 ms ticks.
            if self.near.fifo.len() >= INTERNAL_FRAME_SAMPLES * 8 {
                break;
            }
        }

        // 2. Check for far-end SPSC overrun jump; trim to midpoint and reset AEC ONLY if far was active.
        let cur_far_overruns = consumers
            .shared
            .metrics
            .far_overruns
            .load(Ordering::Relaxed);
        if cur_far_overruns != self.last_far_overruns {
            self.last_far_overruns = cur_far_overruns;
            self.far.trim_to_target(self.config.far_target_fill_ms);
            if self.has_recent_far_activity() {
                self.reset_aec_with_crossfade(&consumers.shared.metrics);
            }
        }

        // 3. Ingest far-end blocks (only as needed to keep far FIFO fed while measuring SPSC level).
        while self.far.fifo.len() < INTERNAL_FRAME_SAMPLES * 8 {
            let Ok(meta) = consumers.far_meta.pop() else {
                break;
            };
            let frames = meta.frames as usize;
            if self.scratch_far_l.len() < frames {
                self.scratch_far_l.resize(frames, 0.0);
                self.scratch_far_r.resize(frames, 0.0);
            }
            if consumers
                .far_left
                .pop_entire_slice(&mut self.scratch_far_l[..frames])
                .is_err()
                || consumers
                    .far_right
                    .pop_entire_slice(&mut self.scratch_far_r[..frames])
                    .is_err()
            {
                break;
            }
            if meta.generation < self.current_generation {
                continue;
            }
            if meta.generation > self.current_generation {
                self.handle_topology_reset(meta.generation, clean_tx, &consumers.shared.metrics);
            }
            sanitize_in_place(&mut self.scratch_far_l[..frames]);
            sanitize_in_place(&mut self.scratch_far_r[..frames]);
            self.far.ingest_block(
                &self.scratch_far_l[..frames],
                &self.scratch_far_r[..frames],
                meta,
            );
        }

        // 4. Single-sided high-water overflow protection on far buffer:
        // Compare far buffered duration against near buffered duration so shared OS scheduling
        // bursts (where both near and far queue together) never falsely discard far frames.
        let near_spsc_samples = consumers.near_samples.slots();
        let near_total_ms = ((near_spsc_samples + self.near.gather_len) as f64
            / self.near.input_sr as f64)
            * 1000.0
            + (self.near.fifo.len() as f64 / INTERNAL_SAMPLE_RATE as f64) * 1000.0;
        let far_spsc_samples = consumers.far_left.slots();
        let far_total_ms = self.far.total_buffered_ms(far_spsc_samples);
        if far_total_ms - near_total_ms > self.config.far_max_fill_ms {
            // Drain excess from far SPSC first if present.
            let target_total_ms = near_total_ms + self.config.far_target_fill_ms;
            let target_spsc_samples =
                ((target_total_ms / 1000.0) * self.far.input_sr as f64) as usize;
            while consumers.far_left.slots() > target_spsc_samples {
                let Ok(meta) = consumers.far_meta.pop() else {
                    break;
                };
                let n = meta.frames as usize;
                if let Ok(cl) = consumers.far_left.read_chunk(n) {
                    cl.commit_all();
                }
                if let Ok(cr) = consumers.far_right.read_chunk(n) {
                    cr.commit_all();
                }
            }
            self.far.trim_to_target(self.config.far_target_fill_ms);
            if self.has_recent_far_activity() {
                self.reset_aec_with_crossfade(&consumers.shared.metrics);
            }
        }
    }

    /// Advance as many strict 10 ms (480-sample @ 48 kHz) near-master-clock frames as available.
    fn process_ready_frames(
        &mut self,
        consumers: &mut AudioConsumers,
        clean_tx: &std::sync::mpsc::SyncSender<CleanAudioFrame>,
    ) -> bool {
        let mut progressed = false;

        while let Some(near_raw_host_ns) = self.near.pop_10ms_frame(&mut self.near_raw_frame) {
            progressed = true;

            // Ensure far FIFO has at least 10 ms if far SPSC holds more blocks.
            if self.far.fifo.len() < INTERNAL_FRAME_SAMPLES && consumers.has_far_data() {
                self.ingest_far_until_frame(consumers, clean_tx);
            }

            // Measure far watermark BEFORE popping the 10 ms frame so healthy 10 ms arrival reads >= 10 ms.
            let near_spsc_ms = ((consumers.near_samples.slots() + self.near.gather_len) as f64
                / self.near.input_sr as f64)
                * 1000.0
                + (self.near.fifo.len() as f64 / INTERNAL_SAMPLE_RATE as f64) * 1000.0;
            let pre_pop_far_ms =
                (self.far.total_buffered_ms(consumers.far_left.slots()) - near_spsc_ms).max(0.0);

            // Pop 10 ms far reference if available; NEVER block near-end master clock!
            let (far_underrun, far_host_ns, far_frame_active) = match self
                .far
                .pop_10ms_frame(&mut self.far_l_frame, &mut self.far_r_frame)
            {
                Some(ts) => {
                    self.far_had_data = true;
                    self.consecutive_far_underruns = 0;
                    let active = self.compute_far_frame_active();
                    if active {
                        self.far_active_hold_rem = self.config.far_active_hold_frames;
                        self.far_active_recent_frames = self
                            .config
                            .far_active_hold_frames
                            .max(MIN_FAR_ACTIVE_RECENT_FRAMES);
                    } else {
                        self.far_active_hold_rem = self.far_active_hold_rem.saturating_sub(1);
                        self.far_active_recent_frames =
                            self.far_active_recent_frames.saturating_sub(1);
                    }
                    (false, (ts > 0).then_some(ts), active)
                }
                None => {
                    self.far_l_frame.fill(0.0);
                    self.far_r_frame.fill(0.0);
                    consumers
                        .shared
                        .metrics
                        .far_underruns
                        .fetch_add(1, Ordering::Relaxed);
                    self.consecutive_far_underruns =
                        self.consecutive_far_underruns.saturating_add(1);
                    let had_recent_far = self.has_recent_far_activity();
                    self.far_active_hold_rem = self.far_active_hold_rem.saturating_sub(1);
                    self.far_active_recent_frames = self.far_active_recent_frames.saturating_sub(1);
                    if self.far_had_data {
                        if had_recent_far {
                            // Genuine active->underrun transition during speaker playback:
                            // reset AEC once with smooth 3 ms crossfade.
                            self.far_had_data = false;
                            self.far.reset_pll();
                            self.reset_aec_with_crossfade(&consumers.shared.metrics);
                        } else if self.consecutive_far_underruns <= 5 {
                            // Bug #1: Silent reference underrun — NEVER call aec.reset() and
                            // do NOT zero PI integral; gently nudge PLL to rebuild buffer cushion.
                            let rel_ratio = self.far.update_pll_with_fill(
                                0.0,
                                self.config.far_target_fill_ms,
                                self.near.clock_tracker.rate_ratio(),
                            );
                            let ppm = ((rel_ratio - 1.0) * 1_000_000.0).round() as i32;
                            consumers
                                .shared
                                .metrics
                                .last_far_rel_ratio_ppm
                                .store(ppm, Ordering::Relaxed);
                        } else if self.consecutive_far_underruns >= 20 {
                            // Prolonged far pause while silent: re-arm 20 ms startup prefill.
                            self.far_had_data = false;
                            self.far.mark_needs_startup_prefill();
                        }
                    }
                    (true, None, false)
                }
            };

            let far_active = far_frame_active || self.far_active_hold_rem > 0;
            let far_active_or_recent = far_active || self.far_active_recent_frames > 0;

            // Update two-stage closed-loop PLL when far stream is flowing.
            if !far_underrun {
                let rel_ratio = self.far.update_pll_with_fill(
                    pre_pop_far_ms,
                    self.config.far_target_fill_ms,
                    self.near.clock_tracker.rate_ratio(),
                );
                let ppm = ((rel_ratio - 1.0) * 1_000_000.0).round() as i32;
                consumers
                    .shared
                    .metrics
                    .last_far_rel_ratio_ppm
                    .store(ppm, Ordering::Relaxed);
            }

            // Compute corrected causal delay formula + EMA + dynamic non-causal slot expansion
            // (strictly gated on valid timestamps AND active/recent far-end energy).
            let effective_delay_ms = self.update_causal_delay(
                near_raw_host_ns,
                far_host_ns,
                far_active_or_recent,
                &consumers.shared.metrics,
            );

            // Advance near-end causal absorption delay line.
            let near_aec_host_ns = self.absorb.push_and_pop(
                &self.near_raw_frame,
                near_raw_host_ns,
                &mut self.near_aec_frame,
            );

            self.run_aec_and_emit(
                near_aec_host_ns,
                effective_delay_ms,
                far_active,
                clean_tx,
                &consumers.shared.metrics,
            );
        }

        progressed
    }

    /// Pull far SPSC blocks until far FIFO reaches >= 480 samples or SPSC empties.
    fn ingest_far_until_frame(
        &mut self,
        consumers: &mut AudioConsumers,
        clean_tx: &std::sync::mpsc::SyncSender<CleanAudioFrame>,
    ) {
        while self.far.fifo.len() < INTERNAL_FRAME_SAMPLES {
            let Ok(meta) = consumers.far_meta.pop() else {
                break;
            };
            let frames = meta.frames as usize;
            if self.scratch_far_l.len() < frames {
                self.scratch_far_l.resize(frames, 0.0);
                self.scratch_far_r.resize(frames, 0.0);
            }
            if consumers
                .far_left
                .pop_entire_slice(&mut self.scratch_far_l[..frames])
                .is_err()
                || consumers
                    .far_right
                    .pop_entire_slice(&mut self.scratch_far_r[..frames])
                    .is_err()
            {
                break;
            }
            if meta.generation < self.current_generation {
                continue;
            }
            if meta.generation > self.current_generation {
                self.handle_topology_reset(meta.generation, clean_tx, &consumers.shared.metrics);
            }
            sanitize_in_place(&mut self.scratch_far_l[..frames]);
            sanitize_in_place(&mut self.scratch_far_r[..frames]);
            self.far.ingest_block(
                &self.scratch_far_l[..frames],
                &self.scratch_far_r[..frames],
                meta,
            );
        }
    }

    /// Corrected causal delay formula:
    /// `raw_delay_ns = (t_far_host - t_near_host) + out_total_ns + in_total_ns + (d_near_resamp - d_far_resamp)`
    ///
    /// Bug #2 guard: filters zero/out-of-range timestamps (`|t_far - t_near| > 500 ms`), and
    /// strictly gates dynamic `absorb` slot expansion and AEC resets on `far_active_or_recent`
    /// so an idle all-zero Process Tap can NEVER bloat `absorb` or trigger reset storms.
    fn update_causal_delay(
        &mut self,
        near_raw_host_ns: u64,
        far_host_ns: Option<u64>,
        far_active_or_recent: bool,
        metrics: &AudioMetrics,
    ) -> i32 {
        let d_near = self.near.group_delay_ns();
        let d_far = self.far.group_delay_ns();
        let out_ns = self.latencies.out_total_ns.min(MAX_PLAUSIBLE_HW_LATENCY_NS);
        let in_ns = self.latencies.in_total_ns.min(MAX_PLAUSIBLE_HW_LATENCY_NS);
        let hw_total_i128 = i128::from(out_ns).saturating_add(i128::from(in_ns));

        if far_active_or_recent
            && near_raw_host_ns > 0
            && let Some(t_far) = far_host_ns
            && t_far > 0
        {
            let ts_delta_ns = i128::from(t_far) - i128::from(near_raw_host_ns);
            if ts_delta_ns.abs() <= MAX_PLAUSIBLE_TIMESTAMP_SKEW_NS {
                let raw_delay_ns = ts_delta_ns
                    .saturating_add(hw_total_i128)
                    .saturating_add(i128::from(d_near) - i128::from(d_far))
                    .clamp(i128::from(i64::MIN), i128::from(i64::MAX))
                    as i64;

                if !self.delay_ema_init {
                    self.smoothed_raw_delay_ns = raw_delay_ns as f64;
                    self.delay_ema_init = true;
                    self.delay_jump_streak = 0;
                } else {
                    let diff_ns = (raw_delay_ns as f64 - self.smoothed_raw_delay_ns).abs();
                    if diff_ns > 60_000_000.0 {
                        self.delay_jump_streak += 1;
                        if self.delay_jump_streak >= 3 {
                            self.smoothed_raw_delay_ns = raw_delay_ns as f64;
                            self.delay_jump_streak = 0;
                            self.reset_aec_with_crossfade(metrics);
                        }
                    } else {
                        self.delay_jump_streak = 0;
                        self.smoothed_raw_delay_ns =
                            0.95 * self.smoothed_raw_delay_ns + 0.05 * (raw_delay_ns as f64);
                    }
                }

                let smoothed_raw_ms = self.smoothed_raw_delay_ns / 1_000_000.0;
                metrics
                    .last_raw_delay_ms
                    .store(smoothed_raw_ms.round() as i32, Ordering::Relaxed);

                let current_absorb_ms = self.absorb.target_frames() as f64 * 10.0;
                let effective_ms = smoothed_raw_ms + current_absorb_ms;

                // Non-causal / insufficient margin protection: dynamically expand near absorption slots.
                if smoothed_raw_ms < 0.0 || effective_ms < self.config.min_causal_effective_delay_ms
                {
                    let needed_ms = self.config.target_causal_effective_delay_ms - smoothed_raw_ms;
                    let needed_frames = (needed_ms / 10.0).ceil().max(0.0) as usize;
                    let prev = self.absorb.target_frames();
                    if self.absorb.expand_target(needed_frames) {
                        let expanded_by = self.absorb.target_frames().saturating_sub(prev);
                        if expanded_by >= 2 {
                            self.reset_aec_with_crossfade(metrics);
                        }
                    }
                }
            }
        } else {
            self.delay_jump_streak = 0;
        }

        let absorb_frames = self.absorb.target_frames();
        metrics
            .current_absorb_frames
            .store(absorb_frames as u32, Ordering::Relaxed);

        let effective_ms = if self.delay_ema_init {
            self.smoothed_raw_delay_ns / 1_000_000.0 + absorb_frames as f64 * 10.0
        } else {
            let fallback_ns = hw_total_i128
                .saturating_add(i128::from(d_near) - i128::from(d_far))
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX))
                as i64;
            fallback_ns as f64 / 1_000_000.0 + absorb_frames as f64 * 10.0
        };
        let delay_ms = effective_ms.round().clamp(0.0, 500.0) as i32;
        metrics
            .last_effective_delay_ms
            .store(delay_ms, Ordering::Relaxed);
        delay_ms
    }

    fn run_aec_and_emit(
        &mut self,
        near_aec_host_ns: u64,
        effective_delay_ms: i32,
        far_active: bool,
        clean_tx: &std::sync::mpsc::SyncSender<CleanAudioFrame>,
        metrics: &AudioMetrics,
    ) {
        // 1) Render reference -> AEC3 (consumed and discarded immediately; never leaves D1).
        self.aec
            .process_reverse_stereo_48k(&self.far_l_frame, &self.far_r_frame);
        // 2) Inject smoothed causal delay.
        self.aec.set_stream_delay_ms(effective_delay_ms);
        // 3) In-place echo cancellation on 48 kHz mono near-end capture frame.
        self.aec.process_capture_mono_48k(&mut self.near_aec_frame);
        // Apply smooth 3 ms raised-cosine crossfade if an active-mode AEC reset occurred.
        self.apply_post_reset_crossfade();
        self.last_aec_out_sample = self.near_aec_frame[INTERNAL_FRAME_SAMPLES - 1];

        // When no far playback is active, never falsely report unconverged to D2 echo_guard.
        let aec_converged = if far_active {
            self.aec.is_converged()
        } else {
            true
        };

        // 4) Stateful 3:1 anti-aliasing FIR downsampling (48 kHz -> 16 kHz mono, 160 samples).
        self.downsampler
            .process_frame(&self.near_aec_frame, &mut self.out_16k_frame);

        // 5) Non-blocking try_send to D2 bounded channel; drop on full to never backpressure AEC.
        let frame = CleanAudioFrame {
            pcm_16k_f32: self.out_16k_frame,
            host_time_ns: near_aec_host_ns,
            far_active,
            aec_converged,
        };
        if clean_tx.try_send(frame).is_err() {
            metrics.dropped_clean_frames.fetch_add(1, Ordering::Relaxed);
        }
        metrics.processed_frames.fetch_add(1, Ordering::Relaxed);
    }

    /// Flush frames still residing inside the causal absorption ring on graceful drain.
    fn flush_absorb_tail(
        &mut self,
        clean_tx: &std::sync::mpsc::SyncSender<CleanAudioFrame>,
        metrics: &AudioMetrics,
    ) {
        self.far_l_frame.fill(0.0);
        self.far_r_frame.fill(0.0);
        let delay_ms = metrics.last_effective_delay_ms.load(Ordering::Relaxed);
        while let Some(host_ns) = self.absorb.pop_remaining(&mut self.near_aec_frame) {
            self.run_aec_and_emit(host_ns, delay_ms, false, clean_tx, metrics);
        }
    }
}

/// Specialization hook so `SonoraAec3` updates its internal convergence state after each capture step.
struct SonoraDspAdapter {
    inner: SonoraAec3,
    last_far_active: bool,
}

impl SonoraDspAdapter {
    fn new() -> Self {
        Self {
            inner: SonoraAec3::new(),
            last_far_active: false,
        }
    }
}

impl AecProcessor for SonoraDspAdapter {
    #[inline]
    fn process_reverse_stereo_48k(&mut self, far_left: &[f32; 480], far_right: &[f32; 480]) {
        let mut sum_sq = 0.0f32;
        for (&l, &r) in far_left.iter().zip(far_right.iter()) {
            sum_sq += l * l + r * r;
        }
        let rms = (sum_sq / (2 * INTERNAL_FRAME_SAMPLES) as f32).sqrt();
        self.last_far_active = rms >= 1.78e-3; // ~ -55 dBFS
        self.inner.process_reverse_stereo_48k(far_left, far_right);
    }

    #[inline]
    fn set_stream_delay_ms(&mut self, delay_ms: i32) {
        self.inner.set_stream_delay_ms(delay_ms);
    }

    #[inline]
    fn process_capture_mono_48k(&mut self, near_mono: &mut [f32; 480]) {
        self.inner.process_capture_mono_48k(near_mono);
        // Update convergence AFTER capture processing updates sonora's AudioProcessingStats.
        self.inner.update_convergence(self.last_far_active);
    }

    #[inline]
    fn is_converged(&self) -> bool {
        self.inner.is_converged()
    }

    fn reset(&mut self) {
        self.inner.reset();
        self.last_far_active = false;
    }
}

/// Stop mode sent to the dedicated OS DSP thread.
const STOP_NONE: u32 = 0;
const STOP_IMMEDIATE: u32 = 1;
const STOP_DRAIN: u32 = 2;

/// Handle owning the dedicated high-priority OS DSP thread for one active recording session.
///
/// Stopping the handle drops `clean_tx` (closing the `audio -> vad` channel cleanly) and returns
/// the reusable [`AudioConsumers`] for subsequent sessions.
pub struct DspThreadHandle {
    stop_mode: Arc<AtomicU32>,
    shared: Arc<AudioBridgeShared>,
    join: JoinHandle<AudioConsumers>,
}

impl DspThreadHandle {
    /// Spawn the dedicated high-priority OS DSP thread with `SonoraAec3`.
    pub fn spawn(
        consumers: AudioConsumers,
        clean_tx: std::sync::mpsc::SyncSender<CleanAudioFrame>,
        config: AudioConfig,
    ) -> std::io::Result<Self> {
        Self::spawn_with_aec(consumers, clean_tx, config, SonoraDspAdapter::new())
    }

    /// Spawn the dedicated OS DSP thread with a custom [`AecProcessor`] (useful for testing/instrumentation).
    pub fn spawn_with_aec<A: AecProcessor + 'static>(
        mut consumers: AudioConsumers,
        clean_tx: std::sync::mpsc::SyncSender<CleanAudioFrame>,
        config: AudioConfig,
        aec: A,
    ) -> std::io::Result<Self> {
        let stop_mode = Arc::new(AtomicU32::new(STOP_NONE));
        let stop_flag = Arc::clone(&stop_mode);
        let shared = Arc::clone(&consumers.shared);

        let initial_latencies =
            consumers
                .shared
                .latencies
                .try_read()
                .unwrap_or_else(|| LatencySnapshot {
                    near_sr: INTERNAL_SAMPLE_RATE,
                    far_sr: INTERNAL_SAMPLE_RATE,
                    ..Default::default()
                });

        let join = thread::Builder::new()
            .name("st-mic-dsp".to_string())
            .spawn(move || {
                platform::elevate_dsp_thread_qos();
                let mut core = DspCore::new(aec, config, initial_latencies);
                consumers
                    .shared
                    .metrics
                    .current_absorb_frames
                    .store(core.absorb.target_frames() as u32, Ordering::Relaxed);

                let mut last_logged_snap = consumers.shared.metrics.snapshot();
                let mut last_periodic_log = Instant::now();
                let mut last_critical_log: Option<Instant> = None;

                loop {
                    let mode = stop_flag.load(Ordering::Acquire);
                    if mode == STOP_IMMEDIATE {
                        break;
                    }

                    core.sync_latencies(&consumers, &clean_tx);
                    core.ingest_available(&mut consumers, &clean_tx);
                    let progressed = core.process_ready_frames(&mut consumers, &clean_tx);

                    // Bug #5: Structured runtime observability in helper.log whenever fault
                    // counters grow (periodic 10 s heartbeat or rate-limited 2 s critical spike).
                    let snap = consumers.shared.metrics.snapshot();
                    let now = Instant::now();
                    let periodic_due = now.duration_since(last_periodic_log)
                        >= METRICS_PERIODIC_LOG_INTERVAL
                        && snap.has_fault_delta(&last_logged_snap);
                    let critical_due = snap.has_critical_fault_delta(&last_logged_snap)
                        && last_critical_log
                            .is_none_or(|t| now.duration_since(t) >= METRICS_CRITICAL_LOG_INTERVAL);
                    if periodic_due || critical_due {
                        let tag = if critical_due { "anomaly" } else { "periodic" };
                        eprintln!("stenel-mic-dsp: metrics({tag}) {}", snap.format_summary());
                        last_logged_snap = snap;
                        last_periodic_log = now;
                        if critical_due {
                            last_critical_log = Some(now);
                        }
                    }

                    if mode == STOP_DRAIN {
                        if !progressed && !consumers.has_near_data() {
                            core.flush_absorb_tail(&clean_tx, &consumers.shared.metrics);
                            break;
                        }
                        continue;
                    }

                    if !progressed && !consumers.has_near_data() {
                        consumers.shared.wake.mark_sleeping();
                        // Re-check after setting sleeping flag to eliminate lost wakeups.
                        if consumers.has_near_data()
                            || stop_flag.load(Ordering::Acquire) != STOP_NONE
                        {
                            consumers.shared.wake.cancel_sleeping();
                        } else {
                            consumers.shared.wake.wait_timeout_ns(DSP_WAIT_NS);
                        }
                    }
                }

                // Emit final structured summary of all 10 D1 metrics on thread exit.
                let final_snap = consumers.shared.metrics.snapshot();
                eprintln!(
                    "stenel-mic-dsp: metrics(stop) {}",
                    final_snap.format_summary()
                );

                // Drop clean_tx explicitly before returning so `audio -> vad` closes immediately.
                drop(clean_tx);
                consumers
            })?;

        Ok(Self {
            stop_mode,
            shared,
            join,
        })
    }

    /// Capture a point-in-time snapshot of all 10 D1 real-time DSP metrics.
    pub fn metrics_snapshot(&self) -> AudioMetricsSnapshot {
        self.shared.metrics.snapshot()
    }

    /// Stop the DSP thread immediately, closing `audio -> vad` and returning [`AudioConsumers`].
    pub fn stop_and_reclaim(self) -> AudioConsumers {
        self.stop_mode.store(STOP_IMMEDIATE, Ordering::Release);
        self.shared.wake.notify_force();
        self.join.join().expect("st-mic-dsp thread panicked")
    }

    /// Drain all currently queued SPSC frames (and absorption tail) before exiting and closing `audio -> vad`.
    ///
    /// Caller should set `ingress.set_capturing(false)` first so producers stop pushing new data.
    pub fn drain_and_reclaim(self) -> AudioConsumers {
        self.stop_mode.store(STOP_DRAIN, Ordering::Release);
        self.shared.wake.notify_force();
        self.join.join().expect("st-mic-dsp thread panicked")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use std::sync::mpsc;

    /// Deterministic PRNG (xorshift64*) for speech-like colored noise & excitation signals.
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_f32(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            let bits = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as u32;
            (bits as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        }
    }

    fn rms_energy(samples: &[f32]) -> f64 {
        let sum: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (sum / samples.len().max(1) as f64).sqrt()
    }

    #[test]
    fn sonora_aec3_48k_stereo_render_mono_capture_smoke() {
        let mut aec = SonoraAec3::new();
        assert_eq!(aec.apm.proc_sample_rate_hz(), 48_000);

        let far_l = [0.05f32; 480];
        let far_r = [0.04f32; 480];
        let mut near = [0.03f32; 480];

        for _ in 0..20 {
            aec.process_reverse_stereo_48k(&far_l, &far_r);
            aec.set_stream_delay_ms(20);
            aec.process_capture_mono_48k(&mut near);
        }

        let stats = aec.statistics();
        assert!(stats.residual_echo_likelihood.is_some());
        assert!(near.iter().all(|s| s.is_finite()));
    }

    /// Wave A1 acoustic contract: `NoiseSuppression (Moderate)` + `GainController2 (AGC2
    /// AdaptiveDigital)` must lift far-field conference speech (`-48 dBFS` RMS at the capsule)
    /// into a healthy level for Paraformer, while a stationary `-65 dBFS` room noise floor must
    /// NOT be pumped up into the speech band (no audible "breathing"/pumping during silence).
    #[test]
    fn sonora_ns_and_agc2_boosts_far_field_speech_without_pumping_noise_floor() {
        const SECONDS: usize = 3;
        const FRAMES: usize = SECONDS * 100;
        const SAMPLES: usize = FRAMES * INTERNAL_FRAME_SAMPLES;

        // Synthetic far-field talker: gliding 200 Hz pitch with five formant harmonics, 4 Hz
        // syllabic amplitude modulation and ~450 ms inter-phrase pauses at 1 Hz cadence.
        let mut speech = vec![0.0f32; SAMPLES];
        for (i, slot) in speech.iter_mut().enumerate() {
            let t = i as f32 / INTERNAL_SAMPLE_RATE as f32;
            let f0 = 200.0 + 30.0 * (2.0 * PI * 0.9 * t).sin();
            let harmonics = (2.0 * PI * f0 * t).sin()
                + 0.60 * (2.0 * PI * 2.0 * f0 * t + 0.4).sin()
                + 0.35 * (2.0 * PI * 3.0 * f0 * t + 1.1).sin()
                + 0.20 * (2.0 * PI * 5.0 * f0 * t + 2.2).sin()
                + 0.12 * (2.0 * PI * 8.0 * f0 * t + 2.7).sin();
            let syllable = 0.55 + 0.45 * (2.0 * PI * 4.0 * t).sin();
            let voiced = (2.0 * PI * 1.0 * t).sin() > -0.15;
            *slot = if voiced { syllable * harmonics } else { 0.0 };
        }
        // Calibrate exactly to -48 dBFS RMS (typical 1.5-4 m conference far field).
        let target_speech_rms = 10f64.powf(-48.0 / 20.0) as f32;
        let scale = target_speech_rms / rms_energy(&speech) as f32;
        for sample in speech.iter_mut() {
            *sample *= scale;
        }

        let mut aec = SonoraAec3::new();
        let mut block = [0.0f32; INTERNAL_FRAME_SAMPLES];
        let mut speech_out = Vec::with_capacity(SAMPLES);
        for frame in 0..FRAMES {
            let off = frame * INTERNAL_FRAME_SAMPLES;
            block.copy_from_slice(&speech[off..off + INTERNAL_FRAME_SAMPLES]);
            // Zero far-end echo: this talker is the only acoustic source.
            aec.process_capture_mono_48k(&mut block);
            speech_out.extend_from_slice(&block);
        }

        // Steady state = final second (AGC2 initial gain applies from frame 0, ramping after).
        let steady_start = SAMPLES - 48_000;
        let in_rms = rms_energy(&speech[steady_start..]);
        let out_rms = rms_energy(&speech_out[steady_start..]);
        let gain_db = 20.0 * (out_rms / in_rms.max(1e-12)).log10();
        let out_dbfs = 20.0 * out_rms.max(1e-12).log10();
        let peak = speech_out[steady_start..]
            .iter()
            .fold(0.0f32, |acc, s| acc.max(s.abs()));
        let in_dbfs = 20.0 * in_rms.max(1e-12).log10();
        eprintln!(
            "NS+AGC2 far-field speech: in={in_dbfs:.2} dBFS, out={out_dbfs:.2} dBFS, gain={gain_db:.2} dB, peak={peak:.4}"
        );
        assert!(
            gain_db >= 8.0,
            "far-field speech must be boosted by >= +8 dB, got {gain_db:.2} dB"
        );
        assert!(
            out_dbfs > -36.0,
            "boosted far-field speech must land above -36 dBFS, got {out_dbfs:.2} dBFS"
        );
        assert!(
            peak < 0.99,
            "far-field speech boost must never clip, got peak={peak:.4}"
        );

        // Stationary broadband room noise floor at -65 dBFS RMS (quiet office / meeting room).
        let mut rng = Rng::new(0x5EED_1234_ABCD_9876);
        let mut noise = vec![0.0f32; SAMPLES];
        for sample in noise.iter_mut() {
            *sample = rng.next_f32();
        }
        let scale = 10f64.powf(-65.0 / 20.0) as f32 / rms_energy(&noise) as f32;
        for sample in noise.iter_mut() {
            *sample *= scale;
        }

        let mut aec_noise = SonoraAec3::new();
        let mut noise_out = Vec::with_capacity(SAMPLES);
        for frame in 0..FRAMES {
            let off = frame * INTERNAL_FRAME_SAMPLES;
            block.copy_from_slice(&noise[off..off + INTERNAL_FRAME_SAMPLES]);
            aec_noise.process_capture_mono_48k(&mut block);
            noise_out.extend_from_slice(&block);
        }

        let noise_in_rms = rms_energy(&noise[steady_start..]);
        let noise_out_rms = rms_energy(&noise_out[steady_start..]);
        let noise_out_dbfs = 20.0 * noise_out_rms.max(1e-12).log10();
        let noise_in_dbfs = 20.0 * noise_in_rms.max(1e-12).log10();
        eprintln!("NS+AGC2 noise floor: in={noise_in_dbfs:.2} dBFS, out={noise_out_dbfs:.2} dBFS");
        assert!(
            noise_out_dbfs < -45.0,
            "stationary noise floor must NOT be pumped above -45 dBFS, got {noise_out_dbfs:.2} dBFS"
        );
    }

    /// Test 1: Synthetic 48 kHz loudspeaker echo (25 ms acoustic delay + attenuation mixed into
    /// near-end mic) verifies > 10 dB ERLE suppression during far-only playback AND preservation
    /// of near-end human audio energy during double-talk.
    #[test]
    fn aec3_synthetic_48k_echo_suppression_and_double_talk() {
        let total_sec = 6;
        let total_frames = total_sec * 100; // 600 frames of 10 ms @ 48 kHz
        let total_samples = total_frames * INTERNAL_FRAME_SAMPLES;
        let delay_samples = 25 * 48; // 25 ms acoustic echo path delay = 1200 samples

        // Synthesize realistic speech-cadence stereo far-end playback (broadband colored bursts
        // with natural inter-syllable pauses, independent L/R channels so stereo AEC3 engages).
        let mut rng_l = Rng::new(0xDEAD_BEEF_1234_5678);
        let mut rng_r = Rng::new(0xCAFE_BABE_8765_4321);
        let mut far_l = vec![0.0f32; total_samples];
        let mut far_r = vec![0.0f32; total_samples];
        let mut lp_l = 0.0f32;
        let mut lp_r = 0.0f32;
        for i in 0..total_samples {
            let t = i as f32 / 48_000.0;
            // Realistic speech-burst pauses (~65% active, ~35% quiet floor) so AEC3 matched-filter
            // delay estimator and stationarity estimator lock as on real human speech.
            let active = (2.0 * PI * 1.6 * t).sin() > -0.35;
            let gain = if active { 0.38 } else { 0.002 };
            let exc_l = 0.80 * rng_l.next_f32()
                + 0.12 * (2.0 * PI * 280.0 * t).sin()
                + 0.08 * (2.0 * PI * 740.0 * t).sin();
            let exc_r = 0.80 * rng_r.next_f32()
                + 0.12 * (2.0 * PI * 310.0 * t).sin()
                + 0.08 * (2.0 * PI * 820.0 * t).sin();
            lp_l = 0.45 * lp_l + 0.55 * exc_l;
            lp_r = 0.45 * lp_r + 0.55 * exc_r;
            far_l[i] = (gain * lp_l).clamp(-0.9, 0.9);
            far_r[i] = (gain * lp_r).clamp(-0.9, 0.9);
        }

        // Near-end human audio enters during the final 2 seconds (t = 4.0s .. 6.0s) for double-talk.
        let mut rng_near = Rng::new(0x1357_9BDF_2468_ACE0);
        let dt_start = 4 * 48_000;
        let mut near_voice = vec![0.0f32; total_samples];
        let mut lp_near = 0.0f32;
        for i in dt_start..total_samples {
            let t = i as f32 / 48_000.0;
            let env = if (2.0 * PI * 2.1 * t).sin() > -0.4 {
                0.35
            } else {
                0.0
            };
            let v = 0.50 * rng_near.next_f32()
                + 0.25 * (2.0 * PI * 210.0 * t).sin()
                + 0.15 * (2.0 * PI * 420.0 * t).sin()
                + 0.10 * (2.0 * PI * 1050.0 * t).sin();
            lp_near = 0.50 * lp_near + 0.50 * v;
            near_voice[i] = env * lp_near;
        }

        // Room acoustic coupling: 25 ms delayed + attenuated stereo-to-mono echo + short reflection.
        let mut near_mic = vec![0.0f32; total_samples];
        let mut echo_only = vec![0.0f32; total_samples];
        for i in 0..total_samples {
            let mut e = 0.0f32;
            if i >= delay_samples {
                let d1 = i - delay_samples;
                e += 0.35 * far_l[d1] + 0.25 * far_r[d1];
            }
            if i >= delay_samples + 48 {
                let d2 = i - (delay_samples + 48);
                e += 0.10 * far_l[d2] + 0.08 * far_r[d2];
            }
            echo_only[i] = e;
            near_mic[i] = (near_voice[i] + e).clamp(-0.99, 0.99);
        }

        // Run through the full D1 bridge + DSP thread (48 kHz -> AEC3 -> 16 kHz CleanAudioFrame).
        let (ingress, consumers) = create_audio_bridge();
        let cfg = AudioConfig {
            clean_channel_capacity: 1024,
            initial_causal_absorb_frames: 2, // 20 ms causal absorption
            ..AudioConfig::default()
        };
        let (clean_tx, clean_rx) = mpsc::sync_channel(cfg.clean_channel_capacity);
        ingress.update_latencies(25_000_000, 0, 48_000, 48_000, 1);
        let dsp = DspThreadHandle::spawn(consumers, clean_tx, cfg).expect("spawn DSP thread");
        ingress.set_capturing(true);

        // Feed synchronized 10 ms blocks, pacing against `processed_frames` so the SPSC
        // stays well below capacity regardless of debug vs release CPU speed.
        let mut host_ns = 1_000_000_000u64;
        for f in 0..total_frames {
            while (f as u64)
                .saturating_sub(ingress.metrics().processed_frames.load(Ordering::Relaxed))
                > 32
            {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let off = f * INTERNAL_FRAME_SAMPLES;
            let sample_time = off as f64;
            assert!(ingress.push_far(
                &far_l[off..off + INTERNAL_FRAME_SAMPLES],
                &far_r[off..off + INTERNAL_FRAME_SAMPLES],
                host_ns,
                sample_time,
                48_000,
                1,
            ));
            assert!(ingress.push_near(
                &near_mic[off..off + INTERNAL_FRAME_SAMPLES],
                host_ns,
                sample_time,
                48_000,
                1,
            ));
            host_ns += 10_000_000;
        }

        ingress.set_capturing(false);
        let _consumers = dsp.drain_and_reclaim();

        let frames: Vec<CleanAudioFrame> = clean_rx.iter().collect();
        assert!(
            frames.len() >= total_frames,
            "expected >= {total_frames} output frames, got {}",
            frames.len()
        );

        // Remember initial 20 ms (2 frames) are causal absorption warmup zero frames.
        // Evaluate far-only echo cancellation on steady-state window: frames 200..390 (t = 2.0s .. 3.9s).
        let mut echo_in_16k = Vec::new();
        let mut ds_ref = Downsampler3To1::new();
        let mut tmp_16k = [0.0f32; OUTPUT_FRAME_SAMPLES];
        for f in 0..total_frames {
            let off = f * INTERNAL_FRAME_SAMPLES;
            let mut block = [0.0f32; INTERNAL_FRAME_SAMPLES];
            block.copy_from_slice(&echo_only[off..off + INTERNAL_FRAME_SAMPLES]);
            ds_ref.process_frame(&block, &mut tmp_16k);
            echo_in_16k.extend_from_slice(&tmp_16k);
        }

        // Align for the 2-frame (20 ms) causal absorption offset.
        let absorb_off = 2;
        let eval_start_f = 220;
        let eval_end_f = 390;
        let echo_ref_slice = &echo_in_16k[eval_start_f * 160..eval_end_f * 160];
        let mut aec_out_far_only = Vec::new();
        let mut far_active_count = 0usize;
        let mut converged_count = 0usize;
        for f in eval_start_f..eval_end_f {
            let fr = &frames[f + absorb_off];
            aec_out_far_only.extend_from_slice(&fr.pcm_16k_f32);
            if fr.far_active {
                far_active_count += 1;
            }
            if fr.aec_converged {
                converged_count += 1;
            }
        }

        let p_in = rms_energy(echo_ref_slice);
        let p_out = rms_energy(&aec_out_far_only);
        let erle_db = 20.0 * (p_in / p_out.max(1e-9)).log10();

        eprintln!(
            "AEC3 steady-state echo test: rms_in={p_in:.5}, rms_out={p_out:.5}, ERLE={erle_db:.2} dB, far_active={far_active_count}/{}, converged={converged_count}/{}, rel_ppm={}, resets={}, far_underruns={}",
            eval_end_f - eval_start_f,
            eval_end_f - eval_start_f,
            ingress
                .metrics()
                .last_far_rel_ratio_ppm
                .load(Ordering::Relaxed),
            ingress.metrics().aec_resets.load(Ordering::Relaxed),
            ingress.metrics().far_underruns.load(Ordering::Relaxed),
        );

        assert!(
            erle_db > 10.0,
            "expected AEC3 ERLE > 10 dB, got {erle_db:.2} dB (rms_in={p_in:.5}, rms_out={p_out:.5})"
        );
        assert!(
            far_active_count > (eval_end_f - eval_start_f) * 9 / 10,
            "expected far_active to be true during playback"
        );
        assert!(
            converged_count > 0,
            "expected aec_converged to become true after adaptation"
        );

        // Double-talk check (t = 4.3s .. 5.8s): near-end human audio must retain substantial energy!
        let dt_start_f = 430;
        let dt_end_f = 580;
        let mut dt_out = Vec::new();
        for f in dt_start_f..dt_end_f {
            dt_out.extend_from_slice(&frames[f + absorb_off].pcm_16k_f32);
        }
        let mut ds_voice = Downsampler3To1::new();
        let mut audio_ref_16k = Vec::new();
        for f in 0..total_frames {
            let off = f * INTERNAL_FRAME_SAMPLES;
            let mut block = [0.0f32; INTERNAL_FRAME_SAMPLES];
            block.copy_from_slice(&near_voice[off..off + INTERNAL_FRAME_SAMPLES]);
            ds_voice.process_frame(&block, &mut tmp_16k);
            audio_ref_16k.extend_from_slice(&tmp_16k);
        }
        let audio_ref_rms = rms_energy(&audio_ref_16k[dt_start_f * 160..dt_end_f * 160]);
        let dt_out_rms = rms_energy(&dt_out);
        let retention_ratio = dt_out_rms / audio_ref_rms.max(1e-9);
        eprintln!(
            "AEC3 metrics: rel_ppm={}, resets={}, far_underruns={}, eff_delay={}ms, raw_delay={}ms, absorb={}",
            ingress
                .metrics()
                .last_far_rel_ratio_ppm
                .load(Ordering::Relaxed),
            ingress.metrics().aec_resets.load(Ordering::Relaxed),
            ingress.metrics().far_underruns.load(Ordering::Relaxed),
            ingress
                .metrics()
                .last_effective_delay_ms
                .load(Ordering::Relaxed),
            ingress.metrics().last_raw_delay_ms.load(Ordering::Relaxed),
            ingress
                .metrics()
                .current_absorb_frames
                .load(Ordering::Relaxed),
        );
        eprintln!(
            "AEC3 double-talk preservation: audio_ref_rms={audio_ref_rms:.5}, dt_out_rms={dt_out_rms:.5}, retention={retention_ratio:.2}, dt_vs_residual={:.2} dB",
            20.0 * (dt_out_rms / p_out.max(1e-9)).log10()
        );

        assert!(
            retention_ratio > 0.35,
            "near-end audio energy crushed during double-talk: retention={retention_ratio:.3}"
        );
        assert!(
            dt_out_rms > p_out * 3.0,
            "double-talk audio should clearly stand above residual echo ({dt_out_rms:.5} vs {p_out:.5})"
        );
    }

    /// Test 2: Stateful 3:1 FIR anti-aliasing downsampler frequency response & frame-boundary continuity.
    #[test]
    fn fir_downsampler_3to1_passband_stopband_and_continuity() {
        let measure_gain_db = |freq_hz: f64| -> f64 {
            let mut ds = Downsampler3To1::new();
            let mut out_all = Vec::new();
            let num_frames = 30; // 300 ms
            for f in 0..num_frames {
                let mut inp = [0.0f32; INTERNAL_FRAME_SAMPLES];
                for i in 0..INTERNAL_FRAME_SAMPLES {
                    let n = f * INTERNAL_FRAME_SAMPLES + i;
                    inp[i] =
                        (2.0 * std::f64::consts::PI * freq_hz * n as f64 / 48_000.0).sin() as f32;
                }
                let mut out = [0.0f32; OUTPUT_FRAME_SAMPLES];
                ds.process_frame(&inp, &mut out);
                out_all.extend_from_slice(&out);
            }
            // Measure steady-state RMS after filter transient settles (skip first 50 ms = 800 samples).
            let steady = &out_all[800..];
            let rms_out = rms_energy(steady);
            let rms_in = (0.5f64).sqrt();
            20.0 * (rms_out / rms_in).log10()
        };

        // Passband flatness (human speech band 300 Hz .. 5 kHz): within ±0.5 dB.
        for &f in &[300.0, 1000.0, 3000.0, 5000.0] {
            let g = measure_gain_db(f);
            assert!(
                g.abs() < 0.5,
                "passband gain at {f} Hz should be ~0 dB, got {g:.2} dB"
            );
        }

        // Cutoff strictly < 7.2 kHz (at 7.2 kHz already attenuated > 6 dB).
        let g_7200 = measure_gain_db(7200.0);
        assert!(
            g_7200 < -6.0,
            "expected attenuation > 6 dB at 7.2 kHz, got {g_7200:.2} dB"
        );

        // Stopband aliasing rejection above 16 kHz Nyquist (8.5 kHz .. 20 kHz): > 60 dB attenuation!
        for &f in &[8500.0, 10000.0, 14000.0, 20000.0] {
            let g = measure_gain_db(f);
            assert!(
                g < -60.0,
                "expected anti-alias stopband attenuation > 60 dB at {f} Hz, got {g:.2} dB"
            );
        }

        // Continuity / zero boundary truncation check: process 1 kHz sine across 10 ms frame edges
        // and verify max sample-to-sample phase error matches exact sine wave with zero boundary glitch.
        let mut ds = Downsampler3To1::new();
        let mut out_all = Vec::new();
        let freq = 1000.0f64;
        for f in 0..10 {
            let mut inp = [0.0f32; INTERNAL_FRAME_SAMPLES];
            for i in 0..INTERNAL_FRAME_SAMPLES {
                let n = f * INTERNAL_FRAME_SAMPLES + i;
                inp[i] = (2.0 * std::f64::consts::PI * freq * n as f64 / 48_000.0).sin() as f32;
            }
            let mut out = [0.0f32; OUTPUT_FRAME_SAMPLES];
            ds.process_frame(&inp, &mut out);
            out_all.extend_from_slice(&out);
        }
        assert_eq!(out_all.len(), 10 * OUTPUT_FRAME_SAMPLES);
        // Check boundary transitions at multiples of 160 samples (after settling, k = 320, 480, 640, ...).
        for boundary in [320usize, 480, 640, 800, 960, 1120] {
            let d_before = (out_all[boundary - 1] - out_all[boundary - 2]).abs();
            let d_across = (out_all[boundary] - out_all[boundary - 1]).abs();
            let d_after = (out_all[boundary + 1] - out_all[boundary]).abs();
            // For a 1 kHz sine @ 16 kHz, max step is 2*pi*1000/16000 ≈ 0.393; discontinuity would spike.
            assert!(
                d_across < 0.45 && (d_across - 0.5 * (d_before + d_after)).abs() < 0.25,
                "boundary glitch at sample {boundary}: before={d_before:.4}, across={d_across:.4}, after={d_after:.4}"
            );
        }
    }

    /// Test 3: Near-end unique master clock with zero far-end playback — must inject zero reference,
    /// record `far_underruns`, never stall, and deliver all clean near-end frames (including non-48kHz resampling).
    #[test]
    fn near_master_clock_never_stalls_without_far_playback() {
        let (ingress, consumers) = create_audio_bridge();
        let cfg = AudioConfig {
            clean_channel_capacity: 256,
            initial_causal_absorb_frames: 2,
            ..AudioConfig::default()
        };
        let (clean_tx, clean_rx) = mpsc::sync_channel(cfg.clean_channel_capacity);
        // Test 44.1 kHz mic resampling with NO far-end blocks pushed at all!
        ingress.update_latencies(15_000_000, 10_000_000, 44_100, 48_000, 1);
        let dsp = DspThreadHandle::spawn(consumers, clean_tx, cfg).expect("spawn DSP thread");
        ingress.set_capturing(true);

        let block_frames = 441usize; // 10 ms @ 44.1 kHz
        let num_blocks = 80; // 800 ms
        let mut buf = vec![0.0f32; block_frames];
        let mut host_ns = 500_000_000u64;
        for b in 0..num_blocks {
            for i in 0..block_frames {
                let n = b * block_frames + i;
                buf[i] = 0.25 * (2.0 * PI * 440.0 * n as f32 / 44_100.0).sin();
            }
            assert!(ingress.push_near(&buf, host_ns, (b * block_frames) as f64, 44_100, 1,));
            host_ns += 10_000_000;
            if b % 10 == 9 {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }

        ingress.set_capturing(false);
        let _consumers = dsp.drain_and_reclaim();

        let frames: Vec<CleanAudioFrame> = clean_rx.iter().collect();
        // ~80 frames of 10 ms (+ 2 warmup frames), allow slight resampler boundary variance.
        assert!(
            frames.len() >= 76,
            "expected >= 76 clean 10 ms frames with no far stream, got {}",
            frames.len()
        );
        assert!(
            ingress.metrics().far_underruns.load(Ordering::Relaxed) >= 75,
            "expected far_underruns counter to increment while far stream absent"
        );
        // Every frame must have far_active == false and preserve the 440 Hz mic signal.
        assert!(frames.iter().all(|f| !f.far_active));
        let mid_rms = rms_energy(&frames[40].pcm_16k_f32);
        assert!(
            mid_rms > 0.08,
            "near-end 440 Hz tone should pass cleanly through 44.1k->48k->16k pipeline, rms={mid_rms:.4}"
        );
    }

    /// Test 4: Non-causal negative raw delay triggers dynamic expansion of the near-end causal
    /// absorption buffer so effective delay stabilizes >= +15 ms.
    #[test]
    fn non_causal_negative_delay_dynamically_expands_absorption_slots() {
        let (ingress, consumers) = create_audio_bridge();
        let cfg = AudioConfig {
            clean_channel_capacity: 256,
            initial_causal_absorb_frames: 2, // starts at 20 ms
            min_causal_effective_delay_ms: 15.0,
            target_causal_effective_delay_ms: 20.0,
            ..AudioConfig::default()
        };
        let (clean_tx, clean_rx) = mpsc::sync_channel(cfg.clean_channel_capacity);
        // Hardware latencies sum to 15 ms, while far timestamps lag near by -55 ms ->
        // raw_delay_ns = -55 + 15 = -40 ms (non-causal!).
        // To restore effective delay >= +20 ms, absorption must expand from 2 slots (20 ms) to >= 6 slots (60 ms)!
        ingress.update_latencies(10_000_000, 5_000_000, 48_000, 48_000, 1);
        let dsp = DspThreadHandle::spawn(consumers, clean_tx, cfg).expect("spawn DSP thread");
        ingress.set_capturing(true);

        let far_l = [0.05f32; INTERNAL_FRAME_SAMPLES];
        let far_r = [0.05f32; INTERNAL_FRAME_SAMPLES];
        let near = [0.02f32; INTERNAL_FRAME_SAMPLES];

        let mut near_host_ns = 2_000_000_000u64;
        for f in 0..50 {
            let far_host_ns = near_host_ns - 55_000_000; // far timestamp lags near by 55 ms
            let st = (f * INTERNAL_FRAME_SAMPLES) as f64;
            assert!(ingress.push_far(&far_l, &far_r, far_host_ns, st, 48_000, 1));
            assert!(ingress.push_near(&near, near_host_ns, st, 48_000, 1));
            near_host_ns += 10_000_000;
            if f % 10 == 9 {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }

        ingress.set_capturing(false);
        let _consumers = dsp.drain_and_reclaim();
        let frames: Vec<CleanAudioFrame> = clean_rx.iter().collect();
        assert!(frames.len() >= 50);

        let raw_ms = ingress.metrics().last_raw_delay_ms.load(Ordering::Relaxed);
        let absorb_frames = ingress
            .metrics()
            .current_absorb_frames
            .load(Ordering::Relaxed);
        let eff_ms = ingress
            .metrics()
            .last_effective_delay_ms
            .load(Ordering::Relaxed);
        eprintln!(
            "Non-causal delay expansion: raw_delay={raw_ms} ms, absorb_frames={absorb_frames} ({} ms), effective_delay={eff_ms} ms",
            absorb_frames * 10
        );

        assert!(
            raw_ms < -20,
            "expected negative raw delay < -20 ms, got {raw_ms} ms"
        );
        assert!(
            absorb_frames >= 6,
            "expected dynamic causal absorption expansion to >= 6 slots (60 ms), got {absorb_frames}"
        );
        assert!(
            eff_ms >= 15,
            "expected stabilized causal effective delay >= +15 ms, got {eff_ms} ms"
        );
    }

    /// Test 5: Multi-sample-rate resampling (16 / 24 / 44.1 / 48 / 96 kHz) for both near & far,
    /// topology `generation` hot-switch with stale-generation filtering, and session consumer reuse.
    #[test]
    fn multi_sample_rate_generation_switch_and_session_reuse() {
        let (ingress, mut consumers) = create_audio_bridge();
        let rates = [16_000u32, 24_000, 44_100, 48_000, 96_000];

        for (idx, &sr) in rates.iter().enumerate() {
            let topo_gen = (idx + 1) as u32;
            consumers.drain_stale();
            let cfg = AudioConfig {
                clean_channel_capacity: 256,
                initial_causal_absorb_frames: 1,
                ..AudioConfig::default()
            };
            let (clean_tx, clean_rx) = mpsc::sync_channel(cfg.clean_channel_capacity);
            ingress.update_latencies(12_000_000, 8_000_000, sr, sr, topo_gen);
            let dsp = DspThreadHandle::spawn(consumers, clean_tx, cfg).expect("spawn DSP thread");
            ingress.set_capturing(true);

            let block_frames = (sr / 100) as usize; // 10 ms at `sr`
            let mut near_buf = vec![0.0f32; block_frames];
            let far_buf = vec![0.01f32; block_frames];
            let mut host_ns = 1_000_000_000u64;

            // Push a stale-generation block first (when topo_gen > 1) and verify it is discarded cleanly.
            if topo_gen > 1 {
                let stale = vec![0.99f32; block_frames];
                let _ = ingress.push_near(&stale, host_ns, 0.0, sr, topo_gen - 1);
            }

            for b in 0..30 {
                for (i, s) in near_buf.iter_mut().enumerate() {
                    let n = b * block_frames + i;
                    *s = 0.25 * (2.0 * PI * 440.0 * n as f32 / sr as f32).sin();
                }
                assert!(ingress.push_far(
                    &far_buf,
                    &far_buf,
                    host_ns,
                    (b * block_frames) as f64,
                    sr,
                    topo_gen,
                ));
                assert!(ingress.push_near(
                    &near_buf,
                    host_ns,
                    (b * block_frames) as f64,
                    sr,
                    topo_gen,
                ));
                host_ns += 10_000_000;
                if b % 8 == 7 {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            }

            ingress.set_capturing(false);
            consumers = dsp.drain_and_reclaim();

            let frames: Vec<CleanAudioFrame> = clean_rx.iter().collect();
            assert!(
                frames.len() >= 24,
                "sr={sr} Hz: expected >= 24 output 10 ms frames, got {}",
                frames.len()
            );
            assert!(
                frames
                    .iter()
                    .all(|fr| fr.pcm_16k_f32.iter().all(|s| s.is_finite())),
                "sr={sr} Hz produced non-finite samples"
            );
        }
    }

    /// Test 6: Bounded D1 -> D2 channel uses non-blocking `try_send` and drops cleanly on full
    /// without stalling the AEC DSP thread.
    #[test]
    fn full_clean_channel_drops_frames_without_blocking_dsp() {
        let (ingress, consumers) = create_audio_bridge();
        let cfg = AudioConfig {
            clean_channel_capacity: 4,
            initial_causal_absorb_frames: 0,
            ..AudioConfig::default()
        };
        let (clean_tx, _clean_rx_never_read) = mpsc::sync_channel(cfg.clean_channel_capacity);
        ingress.update_latencies(10_000_000, 10_000_000, 48_000, 48_000, 1);
        let dsp = DspThreadHandle::spawn(consumers, clean_tx, cfg).expect("spawn DSP thread");
        ingress.set_capturing(true);

        let near = [0.02f32; INTERNAL_FRAME_SAMPLES];
        let mut host_ns = 1_000_000_000u64;
        for f in 0..30 {
            assert!(ingress.push_near(
                &near,
                host_ns,
                (f * INTERNAL_FRAME_SAMPLES) as f64,
                48_000,
                1,
            ));
            host_ns += 10_000_000;
        }

        ingress.set_capturing(false);
        let _consumers = dsp.drain_and_reclaim();

        let processed = ingress.metrics().processed_frames.load(Ordering::Relaxed);
        let dropped = ingress
            .metrics()
            .dropped_clean_frames
            .load(Ordering::Relaxed);
        assert_eq!(
            processed, 30,
            "DSP thread must process all 30 frames without blocking"
        );
        assert_eq!(
            dropped, 26,
            "expected exactly 30 - 4 = 26 dropped frames when D2 channel full, got {dropped}"
        );
    }

    /// Test 7: Pathological audio inputs (`NaN`, `±Inf`, extreme sample rates & timestamps)
    /// must never panic the DSP thread or poison subsequent finite output frames.
    #[test]
    fn pathological_audio_inputs_never_panic_or_poison_dsp() {
        let (ingress, consumers) = create_audio_bridge();
        let cfg = AudioConfig {
            clean_channel_capacity: 128,
            initial_causal_absorb_frames: 1,
            ..AudioConfig::default()
        };
        let (clean_tx, clean_rx) = mpsc::sync_channel(cfg.clean_channel_capacity);
        ingress.update_latencies(u64::MAX, u64::MAX, 0, u32::MAX, 1);
        let dsp = DspThreadHandle::spawn(consumers, clean_tx, cfg).expect("spawn DSP thread");
        ingress.set_capturing(true);

        let mut bad = [0.0f32; INTERNAL_FRAME_SAMPLES];
        bad[0] = f32::NAN;
        bad[1] = f32::INFINITY;
        bad[2] = f32::NEG_INFINITY;
        bad[3] = 0.25;

        assert!(ingress.push_far(&bad, &bad, u64::MAX, f64::NAN, 0, 1));
        assert!(ingress.push_near(&bad, 0, f64::INFINITY, 1, 1));
        assert!(ingress.push_far(&bad, &bad, 0, -1.0, u32::MAX, 2));
        assert!(ingress.push_near(&bad, u64::MAX, f64::NEG_INFINITY, u32::MAX, 2));

        // Follow up with clean 48 kHz frames on generation 3 and verify finite recovery.
        ingress.update_latencies(10_000_000, 5_000_000, 48_000, 48_000, 3);
        let good = [0.1f32; INTERNAL_FRAME_SAMPLES];
        let mut ts = 1_000_000_000u64;
        for f in 0..10 {
            assert!(ingress.push_far(&good, &good, ts, (f * 480) as f64, 48_000, 3));
            assert!(ingress.push_near(&good, ts, (f * 480) as f64, 48_000, 3));
            ts += 10_000_000;
        }

        ingress.set_capturing(false);
        let _consumers = dsp.drain_and_reclaim();

        let frames: Vec<CleanAudioFrame> = clean_rx.iter().collect();
        assert!(frames.len() >= 10);
        assert!(
            frames
                .iter()
                .all(|fr| fr.pcm_16k_f32.iter().all(|s| s.is_finite())),
            "DSP produced non-finite output after pathological input"
        );
    }

    /// Bug #1 Regression: In silent far-reference state, intermittent far underruns,
    /// high-water bursts, and overrun counters MUST NEVER invoke `SonoraAec3::reset()`
    /// or punch 8.4 ms silence holes into near-end speech.
    #[test]
    fn bug1_silent_far_jitter_underrun_overrun_never_resets_aec_or_punches_holes() {
        let (ingress, consumers) = create_audio_bridge();
        let cfg = AudioConfig {
            clean_channel_capacity: 512,
            initial_causal_absorb_frames: 2,
            ..AudioConfig::default()
        };
        let (clean_tx, clean_rx) = mpsc::sync_channel(cfg.clean_channel_capacity);
        ingress.update_latencies(15_000_000, 10_000_000, 48_000, 48_000, 1);
        let dsp = DspThreadHandle::spawn(consumers, clean_tx, cfg).expect("spawn DSP thread");
        ingress.set_capturing(true);

        let zero_far = [0.0f32; INTERNAL_FRAME_SAMPLES];
        let mut near = [0.0f32; INTERNAL_FRAME_SAMPLES];
        let mut host_ns = 2_000_000_000u64;

        for f in 0..200 {
            while (f as u64)
                .saturating_sub(ingress.metrics().processed_frames.load(Ordering::Relaxed))
                > 24
            {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            for i in 0..INTERNAL_FRAME_SAMPLES {
                let n = f * INTERNAL_FRAME_SAMPLES + i;
                near[i] = 0.25 * (2.0 * PI * 440.0 * n as f32 / 48_000.0).sin();
            }

            // Simulate idle tap-agg jitter: intermittent bursts separated by 30-frame gaps
            // (forces multiple underrun transitions), plus a 25-frame burst (forces high-water trim),
            // plus a synthetic far_overruns increment while silent.
            if (5..12).contains(&f) || (45..52).contains(&f) || (90..97).contains(&f) {
                assert!(ingress.push_far(
                    &zero_far,
                    &zero_far,
                    host_ns,
                    (f * INTERNAL_FRAME_SAMPLES) as f64,
                    48_000,
                    1,
                ));
            } else if f == 130 {
                // Push 240 ms of all-zero far in one burst to exceed `far_max_fill_ms` (180 ms).
                for k in 0..24 {
                    let _ = ingress.push_far(
                        &zero_far,
                        &zero_far,
                        host_ns + k * 10_000_000,
                        ((f + k as usize) * INTERNAL_FRAME_SAMPLES) as f64,
                        48_000,
                        1,
                    );
                }
            } else if f == 170 {
                ingress
                    .metrics()
                    .far_overruns
                    .fetch_add(1, Ordering::Relaxed);
            }

            assert!(ingress.push_near(
                &near,
                host_ns,
                (f * INTERNAL_FRAME_SAMPLES) as f64,
                48_000,
                1,
            ));
            host_ns += 10_000_000;
        }

        ingress.set_capturing(false);
        let _consumers = dsp.drain_and_reclaim();
        let frames: Vec<CleanAudioFrame> = clean_rx.iter().collect();
        let snap = ingress.metrics().snapshot();

        assert_eq!(
            snap.aec_resets,
            0,
            "silent far reference must NEVER trigger aec.reset(); metrics: {}",
            snap.format_summary()
        );
        assert!(
            snap.far_underruns > 0,
            "expected far_underruns to be exercised in silent jitter test"
        );
        assert!(frames.len() >= 200);
        // Every steady-state frame (skipping initial 20 ms absorb warmup + 10 ms filter settle)
        // must preserve near-end tone energy with ZERO silence holes and NEVER lock echo_guard.
        let mut min_rms = f64::MAX;
        for (idx, fr) in frames.iter().enumerate().skip(10).take(185) {
            assert!(!fr.far_active, "frame {idx} unexpectedly marked far_active");
            assert!(
                fr.aec_converged,
                "frame {idx} must report aec_converged=true while far is silent"
            );
            let r = rms_energy(&fr.pcm_16k_f32);
            if r < min_rms {
                min_rms = r;
            }
        }
        // `NoiseSuppression (Moderate)` deliberately attenuates a *stationary* 440 Hz tone (it is
        // not speech), so the absolute floor is lower than the raw 0.25 sine (RMS 0.177) — a real
        // 8.4 ms silence hole would collapse one frame to ~0.0 and still trip this guard.
        assert!(
            min_rms > 0.02,
            "detected silence hole or dip in near-end speech during silent far jitter: min_rms={min_rms:.5}"
        );
    }

    /// Bug #1 Regression: Verify FarPipeline startup prefill (20 ms cushion) and
    /// low-watermark accelerated PLL refill authority (> +1000 ppm below 15 ms, <= ±80 ppm in healthy zone).
    #[test]
    fn bug1_far_pipeline_startup_prefill_and_low_water_pll_refill() {
        let mut far = FarPipeline::new(48_000);
        let block = [0.0f32; INTERNAL_FRAME_SAMPLES];
        let meta = BlockMeta {
            frames: INTERNAL_FRAME_SAMPLES as u32,
            host_time_ns: 1_000_000_000,
            sample_time: 0.0,
            sample_rate: 48_000,
            generation: 1,
        };
        far.ingest_block(&block, &block, meta);

        // 20 ms prefill (960) + 10 ms block (480) ~= 30 ms (~1440 samples) ready immediately.
        assert!(
            far.fifo.len() >= FAR_STARTUP_PREFILL_SAMPLES + INTERNAL_FRAME_SAMPLES - 64,
            "expected >= ~30 ms buffered after first block, got {} samples",
            far.fifo.len()
        );

        // Inside healthy zone [15 ms, 110 ms]: PLL remains tightly bounded within ±80 ppm.
        let rel_healthy = far.update_pll_with_fill(30.0, 50.0, 1.0);
        let ppm_healthy = (rel_healthy - 1.0) * 1_000_000.0;
        assert!(
            ppm_healthy.abs() <= 85.0,
            "healthy zone PLL slew should stay within ±80 ppm, got {ppm_healthy:.1} ppm"
        );

        // Below low-water guard (< 15 ms): PLL accelerates refill (> +1000 ppm, rel_ratio > 1.001).
        far.reset_pll();
        let rel_low = far.update_pll_with_fill(5.0, 50.0, 1.0);
        let ppm_low = (rel_low - 1.0) * 1_000_000.0;
        assert!(
            ppm_low > 1_000.0 && ppm_low <= 5_000.0,
            "low-water PLL should accelerate refill well above 80 ppm (got {ppm_low:.1} ppm)"
        );
    }

    /// Bug #1 Regression: When a genuine reset IS required during active far playback,
    /// the 3 ms raised-cosine output crossfade prevents hard step clicks at the boundary.
    #[test]
    fn bug1_active_far_reset_applies_smooth_crossfade() {
        struct PassThroughAec {
            resets: usize,
        }
        impl AecProcessor for PassThroughAec {
            fn process_reverse_stereo_48k(&mut self, _: &[f32; 480], _: &[f32; 480]) {}
            fn set_stream_delay_ms(&mut self, _: i32) {}
            fn process_capture_mono_48k(&mut self, near_mono: &mut [f32; 480]) {
                // On reset, invert polarity to simulate a worst-case phase step discontinuity
                // so any missing crossfade immediately produces a massive step spike.
                if self.resets > 0 {
                    for s in near_mono.iter_mut() {
                        *s = -*s;
                    }
                }
            }
            fn is_converged(&self) -> bool {
                true
            }
            fn reset(&mut self) {
                self.resets += 1;
            }
        }

        let (ingress, mut consumers) = create_audio_bridge();
        let cfg = AudioConfig {
            clean_channel_capacity: 128,
            initial_causal_absorb_frames: 2,
            ..AudioConfig::default()
        };
        let (clean_tx, clean_rx) = mpsc::sync_channel(cfg.clean_channel_capacity);
        let init_lat = LatencySnapshot {
            out_total_ns: 25_000_000,
            in_total_ns: 5_000_000,
            near_sr: 48_000,
            far_sr: 48_000,
            generation: 1,
        };
        let mut core = DspCore::new(PassThroughAec { resets: 0 }, cfg, init_lat);
        ingress.set_capturing(true);

        // Push DC-like near (+0.5) with active far, then trigger a 3-frame > 60 ms delay jump.
        let near = [0.5f32; INTERNAL_FRAME_SAMPLES];
        let far = [0.2f32; INTERNAL_FRAME_SAMPLES];
        let mut host_ns = 5_000_000_000u64;
        for f in 0..20 {
            let far_ts = if f >= 10 {
                host_ns + 120_000_000 // +120 ms jump (> 60 ms threshold) while far active!
            } else {
                host_ns
            };
            assert!(ingress.push_far(&far, &far, far_ts, (f * 480) as f64, 48_000, 1));
            assert!(ingress.push_near(&near, host_ns, (f * 480) as f64, 48_000, 1));
            core.ingest_available(&mut consumers, &clean_tx);
            core.process_ready_frames(&mut consumers, &clean_tx);
            host_ns += 10_000_000;
        }
        drop(clean_tx);

        assert!(
            ingress.metrics().aec_resets.load(Ordering::Relaxed) >= 1,
            "expected genuine delay jump during active far playback to trigger AEC reset"
        );
        let all_16k: Vec<f32> = clean_rx
            .iter()
            .flat_map(|fr| fr.pcm_16k_f32.into_iter())
            .collect();
        // Skip initial 20 ms absorb warmup + 20 ms downsampler settling (first 640 samples = 40 ms).
        // Without a 3 ms crossfade, +0.5 -> -0.5 polarity flip produces a ~1.0 step!
        // With 3 ms (48 samples @ 16 kHz) raised-cosine crossfade, max sample-to-sample step is ~0.035.
        let mut max_step = 0.0f32;
        for w in all_16k[640..].windows(2) {
            let d = (w[1] - w[0]).abs();
            if d > max_step {
                max_step = d;
            }
        }
        assert!(
            max_step < 0.12,
            "expected smooth 3 ms crossfade across polarity-flip reset, got sharp step max_step={max_step:.4}"
        );
    }

    /// Bug #2 Regression: Idle all-zero Process Tap returning zero (`0`), frozen, or wildly
    /// skewed timestamps MUST NEVER trigger a reset storm or bloat `absorb` beyond initial depth.
    #[test]
    fn bug2_idle_tap_zero_frozen_and_skewed_timestamps_never_reset_or_bloat_absorb() {
        let (ingress, consumers) = create_audio_bridge();
        let cfg = AudioConfig {
            clean_channel_capacity: 512,
            initial_causal_absorb_frames: 2,
            ..AudioConfig::default()
        };
        let (clean_tx, clean_rx) = mpsc::sync_channel(cfg.clean_channel_capacity);
        ingress.update_latencies(15_000_000, 10_000_000, 48_000, 48_000, 1);
        let dsp = DspThreadHandle::spawn(consumers, clean_tx, cfg).expect("spawn DSP thread");
        ingress.set_capturing(true);

        let zero_far = [0.0f32; INTERNAL_FRAME_SAMPLES];
        let mut near = [0.0f32; INTERNAL_FRAME_SAMPLES];
        let mut host_ns = 10_000_000_000u64;

        for f in 0..150 {
            while (f as u64)
                .saturating_sub(ingress.metrics().processed_frames.load(Ordering::Relaxed))
                > 24
            {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            for i in 0..INTERNAL_FRAME_SAMPLES {
                let n = f * INTERNAL_FRAME_SAMPLES + i;
                near[i] = 0.25 * (2.0 * PI * 440.0 * n as f32 / 48_000.0).sin();
            }

            let bad_far_ts = if f < 50 {
                0 // Clock Domain 0 returning mHostTime == 0
            } else if f < 100 {
                7_500_000_000 // Frozen 2.5 s in the past
            } else if f % 2 == 0 {
                host_ns - 280_000_000 // Alternating -280 ms non-causal skew
            } else {
                host_ns + 280_000_000
            };

            assert!(ingress.push_far(
                &zero_far,
                &zero_far,
                bad_far_ts,
                (f * INTERNAL_FRAME_SAMPLES) as f64,
                48_000,
                1,
            ));
            assert!(ingress.push_near(
                &near,
                host_ns,
                (f * INTERNAL_FRAME_SAMPLES) as f64,
                48_000,
                1,
            ));
            host_ns += 10_000_000;
        }

        ingress.set_capturing(false);
        let _consumers = dsp.drain_and_reclaim();
        let frames: Vec<CleanAudioFrame> = clean_rx.iter().collect();
        let snap = ingress.metrics().snapshot();

        assert_eq!(
            snap.aec_resets, 0,
            "idle tap timestamp anomalies must cause 0 AEC resets, got {}",
            snap.aec_resets
        );
        assert_eq!(
            snap.current_absorb_frames, 2,
            "idle tap timestamp anomalies must NEVER bloat absorb ring (got {})",
            snap.current_absorb_frames
        );
        assert!(frames.len() >= 150);
        let min_rms = frames[10..145]
            .iter()
            .map(|fr| rms_energy(&fr.pcm_16k_f32))
            .fold(f64::MAX, f64::min);
        // NS (Moderate) + AGC2 reshape absolute levels (a stationary 440 Hz tone is suppressed as
        // non-speech), so guard against near-zero (injected zero-frame / hole) frames instead.
        assert!(
            min_rms > 0.02,
            "zero-frame injection detected under idle tap timestamp anomalies: min_rms={min_rms:.5}"
        );

        // Also verify invalid >±500 ms timestamps are rejected even while far IS active.
        let (ingress2, mut consumers2) = create_audio_bridge();
        let cfg2 = AudioConfig {
            clean_channel_capacity: 128,
            initial_causal_absorb_frames: 2,
            ..AudioConfig::default()
        };
        let (tx2, _rx2) = mpsc::sync_channel(cfg2.clean_channel_capacity);
        let lat2 = LatencySnapshot {
            out_total_ns: 15_000_000,
            in_total_ns: 10_000_000,
            near_sr: 48_000,
            far_sr: 48_000,
            generation: 1,
        };
        let mut core2 = DspCore::new(SonoraDspAdapter::new(), cfg2, lat2);
        ingress2.set_capturing(true);
        let active_far = [0.1f32; INTERNAL_FRAME_SAMPLES];
        let mut ts2 = 20_000_000_000u64;
        for f in 0..30 {
            let bad_ts = if f % 2 == 0 { 0 } else { ts2 - 3_000_000_000 };
            assert!(ingress2.push_far(
                &active_far,
                &active_far,
                bad_ts,
                (f * 480) as f64,
                48_000,
                1
            ));
            assert!(ingress2.push_near(&near, ts2, (f * 480) as f64, 48_000, 1));
            core2.ingest_available(&mut consumers2, &tx2);
            core2.process_ready_frames(&mut consumers2, &tx2);
            ts2 += 10_000_000;
        }
        assert_eq!(
            ingress2
                .metrics()
                .current_absorb_frames
                .load(Ordering::Relaxed),
            2,
            "out-of-window (>±500 ms or 0) t_far must be rejected even when far is active"
        );
        assert_eq!(
            ingress2.metrics().aec_resets.load(Ordering::Relaxed),
            0,
            "rejected invalid t_far must not trigger AEC resets"
        );
    }

    /// Bug #3 Regression: `handle_topology_reset` flushes all in-flight valid near-end frames
    /// from the causal absorption ring through the downsampler before resetting state.
    #[test]
    fn bug3_topology_reset_flushes_inflight_absorb_frames_without_losing_tail() {
        let (ingress, mut consumers) = create_audio_bridge();
        let cfg = AudioConfig {
            clean_channel_capacity: 128,
            initial_causal_absorb_frames: 4, // 40 ms = 4 frames held in-flight inside absorb ring
            ..AudioConfig::default()
        };
        let (clean_tx, clean_rx) = mpsc::sync_channel(cfg.clean_channel_capacity);
        let lat1 = LatencySnapshot {
            out_total_ns: 15_000_000,
            in_total_ns: 10_000_000,
            near_sr: 48_000,
            far_sr: 48_000,
            generation: 1,
        };
        let mut core = DspCore::new(SonoraDspAdapter::new(), cfg, lat1);
        ingress.set_capturing(true);

        // Push 10 frames of strong 440 Hz near-end speech on generation 1.
        // Because absorb holds 4 frames, before reset only 6 speech frames (+ 4 startup zeros)
        // have exited absorb; the final 4 speech frames (40 ms tail) are still inside `absorb`.
        let mut near = [0.0f32; INTERNAL_FRAME_SAMPLES];
        let mut ts = 3_000_000_000u64;
        for f in 0..10 {
            for i in 0..INTERNAL_FRAME_SAMPLES {
                let n = f * INTERNAL_FRAME_SAMPLES + i;
                near[i] = 0.30 * (2.0 * PI * 440.0 * n as f32 / 48_000.0).sin();
            }
            assert!(ingress.push_near(&near, ts, (f * 480) as f64, 48_000, 1));
            core.ingest_available(&mut consumers, &clean_tx);
            core.process_ready_frames(&mut consumers, &clean_tx);
            ts += 10_000_000;
        }
        assert_eq!(
            core.absorb.len, 4,
            "4 tail frames should sit in absorb prior to reset"
        );

        // Trigger generation 2 topology reset via latency update.
        ingress.update_latencies(15_000_000, 10_000_000, 48_000, 48_000, 2);
        core.sync_latencies(&consumers, &clean_tx);
        drop(clean_tx);

        let frames: Vec<CleanAudioFrame> = clean_rx.iter().collect();
        // 10 frames emitted during gen 1 (4 warmup + 6 speech) + 4 flushed tail speech frames = 14!
        assert_eq!(
            frames.len(),
            14,
            "expected all 4 in-flight absorb tail frames to be flushed on topology reset, got {}",
            frames.len()
        );
        // Verify the 4 flushed tail frames (indices 10..14) carry the real 440 Hz speech tail!
        for (i, fr) in frames[10..14].iter().enumerate() {
            let r = rms_energy(&fr.pcm_16k_f32);
            assert!(
                r > 0.12,
                "flushed absorb tail frame {i} lost speech energy: rms={r:.5}"
            );
            assert!(fr.aec_converged);
            assert!(!fr.far_active);
        }
    }

    /// Bug #4 Regression: Mono-render + `TransparentModeType::Hmm` prevents 2-second stereo
    /// re-init audio crushing under uncorrelated far playback (headset fallback) and never
    /// mistakes default non-zero `delay_ms` for real convergence.
    #[test]
    fn bug4_hmm_mono_aec3_no_2s_reinit_and_convergence_truthful() {
        // Part A: Verify `update_convergence` is NOT fooled by default non-zero `delay_ms`.
        let mut aec = SonoraAec3::new();
        assert!(
            aec.is_converged(),
            "fresh SonoraAec3 with no far playback should not report unconverged"
        );
        let mut rng = Rng::new(0xABCD_1234_5678_9EF0);
        let mut far_l = [0.0f32; INTERNAL_FRAME_SAMPLES];
        let mut far_r = [0.0f32; INTERNAL_FRAME_SAMPLES];
        let mut near = [0.0f32; INTERNAL_FRAME_SAMPLES];
        for _ in 0..10 {
            for i in 0..INTERNAL_FRAME_SAMPLES {
                let s = 0.35 * rng.next_f32();
                far_l[i] = s;
                far_r[i] = s;
                near[i] = 0.30 * s; // loud immediate uncancelled echo
            }
            aec.process_reverse_stereo_48k(&far_l, &far_r);
            aec.set_stream_delay_ms(20);
            aec.process_capture_mono_48k(&mut near);
            aec.update_convergence(true);
        }
        assert!(
            aec.statistics().delay_ms.is_some_and(|d| d > 0),
            "sonora reports default delay_ms > 0 before lock"
        );
        assert!(
            !aec.is_converged(),
            "update_convergence must NOT report converged during initial 100 ms adaptation"
        );

        // Part B: 5.0 s of uncorrelated stereo far playback + continuous near-end human-like audio
        // (zero acoustic echo in mic). With mono render + HMM transparent mode, near-end audio
        // must NOT suffer 6-10 s -10..-36 dB crushing and convergence must unlock cleanly.
        let mut aec_no_echo = SonoraAec3::new();
        let mut rng_l = Rng::new(0x1111_2222_3333_4444);
        let mut rng_r = Rng::new(0x5555_6666_7777_8888);
        let mut rng_v = Rng::new(0x9999_AAAA_BBBB_CCCC);
        let mut lp_v = 0.0f32;
        let mut audio_in_2_5s = Vec::new();
        let mut audio_out_2_5s = Vec::new();
        let mut converged_in_last_2s = 0usize;

        for f in 0..500 {
            let mut fl = [0.0f32; INTERNAL_FRAME_SAMPLES];
            let mut fr = [0.0f32; INTERNAL_FRAME_SAMPLES];
            let mut nv = [0.0f32; INTERNAL_FRAME_SAMPLES];
            for i in 0..INTERNAL_FRAME_SAMPLES {
                let n = f * INTERNAL_FRAME_SAMPLES + i;
                let t = n as f32 / 48_000.0;
                // Distinct stereo L/R far content that previously triggered 2 s stereo re-init.
                fl[i] = 0.35 * rng_l.next_f32();
                fr[i] = 0.35 * rng_r.next_f32();
                // Independent near-end audio (zero echo!).
                let raw_v = 0.45 * rng_v.next_f32()
                    + 0.30 * (2.0 * PI * 240.0 * t).sin()
                    + 0.25 * (2.0 * PI * 520.0 * t).sin();
                lp_v = 0.5 * lp_v + 0.5 * raw_v;
                nv[i] = 0.30 * lp_v;
            }
            let nv_orig = nv;
            aec_no_echo.process_reverse_stereo_48k(&fl, &fr);
            aec_no_echo.set_stream_delay_ms(20);
            aec_no_echo.process_capture_mono_48k(&mut nv);
            aec_no_echo.update_convergence(true);

            if f >= 200 {
                audio_in_2_5s.extend_from_slice(&nv_orig);
                audio_out_2_5s.extend_from_slice(&nv);
            }
            if f >= 300 && aec_no_echo.is_converged() {
                converged_in_last_2s += 1;
            }
        }

        let in_rms = rms_energy(&audio_in_2_5s);
        let out_rms = rms_energy(&audio_out_2_5s);
        let gain_db = 20.0 * (out_rms / in_rms.max(1e-9)).log10();
        eprintln!(
            "Bug #4 HMM mono no-echo audio test (2.0..5.0s): in_rms={in_rms:.5}, out_rms={out_rms:.5}, gain={gain_db:.2} dB, converged_last_2s={converged_in_last_2s}/200, stats={:?}",
            aec_no_echo.statistics()
        );
        assert!(
            gain_db > -6.0,
            "near-end audio should NOT be crushed under no-echo uncorrelated far playback: gain={gain_db:.2} dB"
        );
        assert!(
            converged_in_last_2s >= 180,
            "expected convergence to unlock after HMM transparent mode (got {converged_in_last_2s}/200)"
        );
    }

    /// Bug #5 Regression: `AudioMetrics::snapshot()`, `DspThreadHandle::metrics_snapshot()`,
    /// `format_summary()`, and `has_fault_delta()` expose all 10 metrics accurately.
    #[test]
    fn bug5_audio_metrics_snapshot_and_structured_summary_cover_all_10_fields() {
        let (ingress, consumers) = create_audio_bridge();
        let cfg = AudioConfig {
            clean_channel_capacity: 2,
            initial_causal_absorb_frames: 2,
            ..AudioConfig::default()
        };
        let (clean_tx, _clean_rx_unused) = mpsc::sync_channel(cfg.clean_channel_capacity);
        ingress.update_latencies(12_000_000, 8_000_000, 48_000, 48_000, 1);
        let dsp = DspThreadHandle::spawn(consumers, clean_tx, cfg).expect("spawn DSP thread");
        ingress.set_capturing(true);

        let before = dsp.metrics_snapshot();
        let near = [0.05f32; INTERNAL_FRAME_SAMPLES];
        let mut ts = 4_000_000_000u64;
        for f in 0..10 {
            assert!(ingress.push_near(&near, ts, (f * 480) as f64, 48_000, 1));
            ts += 10_000_000;
        }
        // Wait briefly for DSP thread to process the 10 frames before snapshotting live handle.
        for _ in 0..50 {
            if dsp.metrics_snapshot().processed_frames >= 10 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let live_snap = dsp.metrics_snapshot();
        ingress.set_capturing(false);
        let _consumers = dsp.drain_and_reclaim();
        let final_snap = ingress.metrics().snapshot();

        assert!(live_snap.processed_frames >= 10);
        assert!(final_snap.dropped_clean_frames >= 8);
        assert!(final_snap.far_underruns >= 10);
        assert!(final_snap.has_fault_delta(&before));

        // Advancing only `processed_frames` must NOT flag a fault delta.
        let mut benign = before;
        benign.processed_frames += 100;
        assert!(!benign.has_fault_delta(&before));

        let summary = final_snap.format_summary();
        for key in [
            "processed_frames=",
            "near_overruns=",
            "far_overruns=",
            "far_underruns=",
            "dropped_clean_frames=",
            "aec_resets=",
            "absorb_frames=",
            "raw_delay_ms=",
            "eff_delay_ms=",
            "far_rel_ppm=",
        ] {
            assert!(
                summary.contains(key),
                "metrics summary missing required field `{key}`: {summary}"
            );
        }
    }
}
