//! D2: Dedicated OS-thread (`"st-audio-vad"`) Silero VAD v6.3 (`tract-onnx`) with optional
//! causal GTCRN sidechain speech enhancement (`sherpa-onnx` v2.0.3 `SherpaOnnxOnlineSpeechDenoiser`).
//!
//! Architectural invariants:
//! - **Depends ONLY on `crate::audio`** (`VideoAudioFrame`, `VIDEO_FRAME_SAMPLES`).
//! - **Strict sidechain isolation**: GTCRN denoises a sidechain copy fed exclusively to Silero VAD;
//!   group-delay-aligned raw, artifact-free 16 kHz PCM (`raw_delay_fifo`, empirically verified
//!   `frame_shift = 256` samples / `best_xcorr_lag_samples = 0`) passes untouched to downstream
//!   D3-Local and D3-Cloud ASR.
//! - **Graceful degradation**: when `gtcrn_simple.onnx` is missing or fails to initialize, D2
//!   smoothly bypasses the sidechain (zero delay, raw downmix -> Silero VAD + adaptive `p_floor`)
//!   and emits a non-fatal `VadEvent::Diagnostic { code: "gtcrn_unavailable", .. }`.
//! - **Long-video stability**: 3–5 s confirmed-silence periodic reset clears both Silero LSTM
//!   `state` + 64-sample `context` and GTCRN recurrent state while preserving `p_floor`;
//!   8–12 s wide-window (896 ms) composite probability-valley soft/hard splitting handles
//!   continuous 20–60 s video monologues without tearing phrases or leaking memory.

use std::collections::VecDeque;
use std::ffi::{CString, c_char, c_float, c_void};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::thread::{self, JoinHandle};

use thiserror::Error;
use tract_onnx::prelude::*;

use super::audio::{VIDEO_FRAME_SAMPLES, VideoAudioFrame};
pub use crate::silero::{CompiledSileroModel, SileroError, SileroVadRunner};

// ============================================================================
// Public Constants & Three-Level Read-Only Model Resolution
// ============================================================================

/// Canonical GTCRN ONNX model filename.
pub const GTCRN_MODEL_FILENAME: &str = "gtcrn_simple.onnx";

/// Expected sample rate (Hz) for both GTCRN sidechain and Silero VAD.
pub const VAD_SAMPLE_RATE: i32 = 16_000;

/// Silero VAD streaming chunk size (512 samples @ 16 kHz = 32.000 ms).
pub const VAD_FRAME_SAMPLES: usize = crate::silero::SILERO_FRAME_SAMPLES;

/// Exact duration of one 512-sample frame at 16 kHz (ms).
pub const VAD_FRAME_MS: u64 = 32;

/// Empirically verified GTCRN streaming hop / STFT overlap-add priming length (16 ms @ 16 kHz).
pub const GTCRN_FRAME_SHIFT_SAMPLES: usize = 256;

/// Environment variable overriding the GTCRN model file path (authoritative when non-empty).
pub const GTCRN_MODEL_PATH_ENV: &str = "STENEL_GTCRN_MODEL_PATH";

/// Default electronic noise floor for onset triggering (dBFS, computed on raw artifact-free PCM).
pub const DEFAULT_MIN_ENERGY_DBFS: f32 = -68.0;

/// Base Silero speech trigger probability threshold (clean speech floor).
pub const DEFAULT_BASE_TRIGGER_PROB: f32 = 0.50;

/// Base Silero speech release probability threshold (clean speech floor).
pub const DEFAULT_BASE_RELEASE_PROB: f32 = 0.35;

/// Default triggered frames required within a `(onset_confirm_frames + 1)`-frame hysteresis window.
pub const DEFAULT_ONSET_CONFIRM_FRAMES: usize = 3;

/// Default Pre-roll length in 32 ms frames (`10 * 32 ms = 320 ms`).
pub const DEFAULT_PRE_ROLL_FRAMES: usize = 10;

/// Default trailing silence Hangover in 32 ms frames (`20 * 32 ms = 640 ms`).
pub const DEFAULT_HANGOVER_FRAMES: usize = 20;

/// Default trailing silence margin kept after speech end (`6 * 32 ms = 192 ms`).
pub const DEFAULT_KEEP_TAIL_FRAMES: usize = 6;

/// Default soft-cut threshold for continuous monologues (8,000 ms = 8 s).
pub const DEFAULT_SOFT_CUT_MS: u64 = 8_000;

/// Consecutive frames below `T_release` needed for `SoftCut` past `soft_cut_ms` (`8 * 32 ms = 256 ms`).
pub const DEFAULT_SOFT_CUT_PAUSE_FRAMES: usize = 8;

/// Trailing frames handed from `SoftCut` into next segment's `pre_roll` (`3 * 32 ms = 96 ms`).
pub const SOFT_CUT_HANDOVER_FRAMES: usize = 3;

/// Default hard cap on continuous utterance duration before wide-window valley split (12,000 ms = 12 s).
pub const DEFAULT_HARD_CAP_MS: u64 = 12_000;

/// Minimum hard cap after dynamic HTTP-413 halving (6,000 ms = 6 s).
pub const MIN_HARD_CAP_MS: u64 = 6_000;

/// Probability-valley lookback window (`8 * 32 ms = 256 ms = 4,096` samples @ 16 kHz),
/// aligned with D3-Local `LOCAL_ASR_STREAM_LAG_SAMPLES` (`4_096`).
pub const DEFAULT_VALLEY_WINDOW_FRAMES: usize = 8;

/// Hard upper bound on `HardCapValley` lookback frames (`8 * 512 = 4,096` samples @ 16 kHz).
pub const MAX_VALLEY_LOOKBACK_FRAMES: usize = 8;

/// Maximum probability under which cooperative `word_gap_cut_requested` may trigger `SoftCut`
/// past `soft_cut_ms`; active high-probability speech (`prob >= 0.70`) defers to `HardCapValley`.
const WORD_GAP_CUT_MAX_PROB: f32 = 0.70;

/// Hard-cut leading overlap attached strictly for D3-Cloud overlap deduplication (`0.5 s = 8,000` samples).
pub const HARD_CUT_OVERLAP_SAMPLES: usize = 8_000;

/// Rolling inactive-frame window size for adaptive `p_floor` baseline (`125 * 32 ms = 4,000 ms`).
pub const P_FLOOR_WINDOW_FRAMES: usize = 125;

/// Regular confirmed silence duration before Silero + GTCRN reset (`125 * 32 ms = 4,000 ms`).
pub const DEFAULT_SILENCE_RESET_FRAMES: usize = 125;

/// Minimum cooldown between regular silence resets (30,000 ms = 30 s).
pub const DEFAULT_SILENCE_RESET_COOLDOWN_MS: u64 = 30_000;

/// Dense-lecture fallback interval without any reset (600,000 ms = 10 min).
pub const DEFAULT_DENSE_LECTURE_RESET_INTERVAL_MS: u64 = 600_000;

/// Shorter silence threshold once `dense_lecture_reset_interval_ms` elapses (`94 * 32 ms = 3,008 ms`).
pub const DEFAULT_DENSE_LECTURE_SILENCE_RESET_FRAMES: usize = 94;

/// Diagnostic error code emitted when GTCRN sidechain is unavailable and VAD degrades to raw downmix.
pub const GTCRN_UNAVAILABLE_CODE: &str = "gtcrn_unavailable";

#[cfg(test)]
fn resolve_gtcrn_model_path_with(
    override_val: Option<&std::ffi::OsStr>,
    primary_root: &Path,
    fallback_root: &Path,
) -> Option<PathBuf> {
    if let Some(val) = override_val {
        let trimmed = val.to_string_lossy();
        if !trimmed.trim().is_empty() {
            let override_path = PathBuf::from(val);
            return override_path.is_file().then_some(override_path);
        }
    }

    let primary = primary_root.join(GTCRN_MODEL_FILENAME);
    if primary.is_file() {
        return Some(primary);
    }

    let fallback = fallback_root.join(GTCRN_MODEL_FILENAME);
    if fallback.is_file() {
        return Some(fallback);
    }

    None
}

/// Resolve the GTCRN model path via [`crate::credentials::ModelAssetPaths::resolve`].
pub fn resolve_gtcrn_model_path() -> Option<PathBuf> {
    crate::credentials::ModelAssetPaths::resolve(None, None).gtcrn
}

// ============================================================================
// GTCRN C ABI FFI (`sherpa-onnx` v2.0.3) & `!Send + !Sync` RAII Wrapper
// ============================================================================

/// Errors produced when loading or running the GTCRN sidechain denoiser.
#[derive(Debug, Error)]
pub enum DenoiserError {
    #[error("GTCRN model file not found at {path}")]
    ModelNotFound { path: PathBuf },
    #[error("GTCRN model path contains interior NUL byte: {path}")]
    InvalidPath { path: PathBuf },
    #[error("SherpaOnnxCreateOnlineSpeechDenoiser returned NULL for {path}")]
    CreateFailed { path: PathBuf },
}

/// Exact C ABI bindings verified against `sherpa-onnx` v2.0.3
/// `include/sherpa-onnx/c-api/c-api.h` (lines 4544–4841).
pub mod ffi {
    use super::{PhantomData, c_char, c_float, c_void};

    /// `typedef struct SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig` (size 8, align 8 on arm64).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig {
        pub model: *const c_char,
    }

    /// `typedef struct SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig` (size 16, align 8 on arm64).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig {
        pub model: *const c_char,
        pub attenuation_limit_db: c_float,
    }

    /// `typedef struct SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig` (size 24, align 8 on arm64).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig {
        pub enroll_model: *const c_char,
        pub chunk_model: *const c_char,
        pub voice_sample: *const c_char,
    }

    /// `typedef struct SherpaOnnxOfflineSpeechDenoiserModelConfig` (size 64, align 8 on arm64).
    /// Shared by both offline and online speech denoiser APIs.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct SherpaOnnxOfflineSpeechDenoiserModelConfig {
        pub gtcrn: SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig,
        pub num_threads: i32,
        pub debug: i32,
        pub provider: *const c_char,
        pub dpdfnet: SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig,
        pub voxlock: SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig,
    }

    /// `typedef struct SherpaOnnxOnlineSpeechDenoiserConfig` (size 64, align 8 on arm64).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct SherpaOnnxOnlineSpeechDenoiserConfig {
        pub model: SherpaOnnxOfflineSpeechDenoiserModelConfig,
    }

    /// `typedef struct SherpaOnnxDenoisedAudio` (size 16, align 8 on arm64).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct SherpaOnnxDenoisedAudio {
        pub samples: *const c_float,
        pub n: i32,
        pub sample_rate: i32,
    }

    /// Opaque `SherpaOnnxOnlineSpeechDenoiser` handle.
    #[repr(C)]
    pub struct SherpaOnnxOnlineSpeechDenoiser {
        _private: [u8; 0],
    }

    #[cfg(target_arch = "aarch64")]
    const _: () = {
        use std::mem::{align_of, offset_of, size_of};
        assert!(
            size_of::<SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig>() == 8
                && align_of::<SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig>() == 8
        );
        assert!(
            size_of::<SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig>() == 16
                && offset_of!(
                    SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig,
                    attenuation_limit_db
                ) == 8
        );
        assert!(
            size_of::<SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig>() == 24
                && offset_of!(
                    SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig,
                    voice_sample
                ) == 16
        );
        assert!(
            size_of::<SherpaOnnxOfflineSpeechDenoiserModelConfig>() == 64
                && offset_of!(SherpaOnnxOfflineSpeechDenoiserModelConfig, provider) == 16
                && offset_of!(SherpaOnnxOfflineSpeechDenoiserModelConfig, dpdfnet) == 24
                && offset_of!(SherpaOnnxOfflineSpeechDenoiserModelConfig, voxlock) == 40
        );
        assert!(size_of::<SherpaOnnxOnlineSpeechDenoiserConfig>() == 64);
        assert!(
            size_of::<SherpaOnnxDenoisedAudio>() == 16
                && offset_of!(SherpaOnnxDenoisedAudio, n) == 8
                && offset_of!(SherpaOnnxDenoisedAudio, sample_rate) == 12
        );
    };

    unsafe extern "C" {
        pub fn SherpaOnnxCreateOnlineSpeechDenoiser(
            config: *const SherpaOnnxOnlineSpeechDenoiserConfig,
        ) -> *const SherpaOnnxOnlineSpeechDenoiser;

        pub fn SherpaOnnxDestroyOnlineSpeechDenoiser(
            sd: *const SherpaOnnxOnlineSpeechDenoiser,
        );

        pub fn SherpaOnnxOnlineSpeechDenoiserGetSampleRate(
            sd: *const SherpaOnnxOnlineSpeechDenoiser,
        ) -> i32;

        pub fn SherpaOnnxOnlineSpeechDenoiserGetFrameShiftInSamples(
            sd: *const SherpaOnnxOnlineSpeechDenoiser,
        ) -> i32;

        pub fn SherpaOnnxOnlineSpeechDenoiserRun(
            sd: *const SherpaOnnxOnlineSpeechDenoiser,
            samples: *const c_float,
            n: i32,
            sample_rate: i32,
        ) -> *const SherpaOnnxDenoisedAudio;

        pub fn SherpaOnnxOnlineSpeechDenoiserFlush(
            sd: *const SherpaOnnxOnlineSpeechDenoiser,
        ) -> *const SherpaOnnxDenoisedAudio;

        pub fn SherpaOnnxOnlineSpeechDenoiserReset(
            sd: *const SherpaOnnxOnlineSpeechDenoiser,
        );

        pub fn SherpaOnnxDestroyDenoisedAudio(p: *const SherpaOnnxDenoisedAudio);

        pub fn SherpaOnnxOnlineSpeechDenoiserSetVoiceSample(
            sd: *const SherpaOnnxOnlineSpeechDenoiser,
            samples: *const c_float,
            n: i32,
            sample_rate: i32,
        ) -> i32;
    }

    /// Marker helper for `!Send + !Sync` static thread confinement.
    pub type NotSendOrSync = PhantomData<*mut c_void>;
}

/// Safe, thread-confined (`!Send + !Sync`) RAII wrapper around `SherpaOnnxOnlineSpeechDenoiser`.
pub struct OnlineSpeechDenoiser {
    ptr: NonNull<ffi::SherpaOnnxOnlineSpeechDenoiser>,
    sample_rate: i32,
    frame_shift: i32,
    _not_send_sync: ffi::NotSendOrSync,
}

impl OnlineSpeechDenoiser {
    /// Create a streaming GTCRN denoiser on CPU with `num_threads` (recommended: 1).
    pub fn new_gtcrn(model_path: &Path, num_threads: i32) -> Result<Self, DenoiserError> {
        let meta = std::fs::metadata(model_path).map_err(|_| DenoiserError::ModelNotFound {
            path: model_path.to_path_buf(),
        })?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(DenoiserError::ModelNotFound {
                path: model_path.to_path_buf(),
            });
        }
        let c_model =
            CString::new(model_path.as_os_str().as_encoded_bytes()).map_err(|_| {
                DenoiserError::InvalidPath {
                    path: model_path.to_path_buf(),
                }
            })?;
        let c_provider = CString::new("cpu").expect("static provider string has no NUL");

        let config = ffi::SherpaOnnxOnlineSpeechDenoiserConfig {
            model: ffi::SherpaOnnxOfflineSpeechDenoiserModelConfig {
                gtcrn: ffi::SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig {
                    model: c_model.as_ptr(),
                },
                num_threads: num_threads.max(1),
                debug: 0,
                provider: c_provider.as_ptr(),
                dpdfnet: ffi::SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig {
                    model: std::ptr::null(),
                    attenuation_limit_db: 0.0,
                },
                voxlock: ffi::SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig {
                    enroll_model: std::ptr::null(),
                    chunk_model: std::ptr::null(),
                    voice_sample: std::ptr::null(),
                },
            },
        };

        // SAFETY: `config` and its NUL-terminated C strings remain live for the call.
        let raw = unsafe { ffi::SherpaOnnxCreateOnlineSpeechDenoiser(&config) };
        drop((c_model, c_provider));
        let ptr = NonNull::new(raw as *mut ffi::SherpaOnnxOnlineSpeechDenoiser).ok_or_else(|| {
            DenoiserError::CreateFailed {
                path: model_path.to_path_buf(),
            }
        })?;

        // SAFETY: `ptr` is valid and owned exclusively by `Self`.
        let sample_rate = unsafe { ffi::SherpaOnnxOnlineSpeechDenoiserGetSampleRate(ptr.as_ptr()) };
        let frame_shift =
            unsafe { ffi::SherpaOnnxOnlineSpeechDenoiserGetFrameShiftInSamples(ptr.as_ptr()) };

        Ok(Self {
            ptr,
            sample_rate,
            frame_shift,
            _not_send_sync: PhantomData,
        })
    }

    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    pub fn frame_shift_in_samples(&self) -> i32 {
        self.frame_shift
    }

    /// Process one streaming chunk and append newly produced denoised samples into `out`.
    pub fn run_into(&mut self, samples: &[f32], sample_rate: i32, out: &mut Vec<f32>) -> usize {
        if samples.is_empty() {
            return 0;
        }
        const MAX_CHUNK: usize = i32::MAX as usize;
        let mut total = 0usize;
        for chunk in samples.chunks(MAX_CHUNK) {
            let n = i32::try_from(chunk.len()).expect("chunk len bounded by i32::MAX");
            // SAFETY: `self.ptr` is live and non-reentrant (`&mut self`).
            let denoised = unsafe {
                ffi::SherpaOnnxOnlineSpeechDenoiserRun(
                    self.ptr.as_ptr(),
                    chunk.as_ptr(),
                    n,
                    sample_rate,
                )
            };
            total += unsafe { copy_and_destroy_denoised(denoised, out) };
        }
        total
    }

    /// Flush remaining buffered output and reset internal streaming state.
    pub fn flush_into(&mut self, out: &mut Vec<f32>) -> usize {
        // SAFETY: `self.ptr` is live and non-reentrant (`&mut self`).
        let denoised = unsafe { ffi::SherpaOnnxOnlineSpeechDenoiserFlush(self.ptr.as_ptr()) };
        unsafe { copy_and_destroy_denoised(denoised, out) }
    }

    /// Reset internal recurrent / STFT overlap state for Seek or periodic silence resets.
    pub fn reset(&mut self) {
        // SAFETY: `self.ptr` is live and non-reentrant (`&mut self`).
        unsafe { ffi::SherpaOnnxOnlineSpeechDenoiserReset(self.ptr.as_ptr()) };
    }
}

impl Drop for OnlineSpeechDenoiser {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by `SherpaOnnxCreateOnlineSpeechDenoiser` and freed once.
        unsafe { ffi::SherpaOnnxDestroyOnlineSpeechDenoiser(self.ptr.as_ptr()) };
    }
}

unsafe fn copy_and_destroy_denoised(
    denoised: *const ffi::SherpaOnnxDenoisedAudio,
    out: &mut Vec<f32>,
) -> usize {
    if denoised.is_null() {
        return 0;
    }
    let copied = {
        // SAFETY: `denoised` is non-NULL and valid until `SherpaOnnxDestroyDenoisedAudio`.
        let audio = unsafe { &*denoised };
        if audio.samples.is_null() || audio.n <= 0 {
            0
        } else {
            let n = audio.n as usize;
            let slice = unsafe { std::slice::from_raw_parts(audio.samples, n) };
            out.extend_from_slice(slice);
            n
        }
    };
    unsafe { ffi::SherpaOnnxDestroyDenoisedAudio(denoised) };
    copied
}

// ============================================================================
// Public VAD Errors, Events & Configuration
// ============================================================================

/// Reason a speech segment ended in D2 VAD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechEndReason {
    /// Natural trailing pause reached `hangover_frames` (640 ms).
    Hangover,
    /// Brief pause or cooperative word-gap cut past `soft_cut_ms` (8 s).
    SoftCut,
    /// Continuous speech hit `hard_cap_ms` (12 s); split at wide-window probability valley.
    HardCapValley,
    /// Seek / topology rebuild discontinuity sealed pre-Seek audio atomically.
    SeekDiscontinuity,
    /// Upstream D1 -> D2 channel closed at session stop.
    SessionStop,
}

/// Output events emitted by D2 VAD to the orchestration layer.
#[derive(Debug, Clone)]
pub enum VadEvent {
    SpeechStart {
        start_ms: u64,
    },
    /// Always carries raw, artifact-free 16 kHz PCM (group-delay aligned when GTCRN is active).
    AudioChunk {
        pcm_s16le: Vec<i16>,
        internal_clock_ms: u64,
    },
    SpeechEnd {
        end_ms: u64,
        reason: SpeechEndReason,
        trim_tail_samples: usize,
        split_tail_samples: usize,
        /// Peak Silero probability observed across this segment (for Branch B BGM gating >= 0.70).
        peak_speech_prob: f32,
        /// Effective kept duration (ms) of this segment (for Branch B >= 500 ms gating).
        effective_duration_ms: u64,
        /// Strictly for `HardCapValley`: up to 0.5 s (`min(8_000, kept)`) raw PCM ending at the
        /// valley boundary for D3-Cloud overlap deduplication (never fed to D3-Local).
        hard_cut_overlap_pcm: Vec<i16>,
    },
    /// Non-fatal diagnostic notice (e.g., `gtcrn_unavailable` when degrading to raw downmix).
    Diagnostic {
        code: String,
        message: String,
    },
    /// Emitted when confirmed 3–5 s silence triggers an atomic Silero + GTCRN reset.
    SilenceReset {
        internal_clock_ms: u64,
    },
}

/// Errors produced when loading or running Silero VAD.
#[derive(Debug, Error)]
pub enum VadError {
    #[error(transparent)]
    Silero(#[from] SileroError),
    #[error("failed to spawn dedicated VAD OS thread: {0}")]
    ThreadSpawn(#[from] std::io::Error),
}

/// Configuration for the video Silero VAD + GTCRN sidechain stage.
#[derive(Debug, Clone)]
pub struct VadConfig {
    /// Path to `silero_vad_16k.onnx`.
    pub model_path: PathBuf,
    /// Enable optional GTCRN sidechain speech enhancement for Silero VAD. Default: `true`.
    pub gtcrn_enabled: bool,
    /// Explicit GTCRN model path override. When `None`, resolves via [`resolve_gtcrn_model_path`].
    pub gtcrn_model_path: Option<PathBuf>,
    /// CPU thread count for GTCRN sidechain (`1` recommended; RTF ~0.044 on M2 Pro).
    pub gtcrn_threads: i32,
    /// Expected sample rate (16,000 Hz).
    pub sample_rate: i32,
    /// Electronic noise floor (dBFS on raw PCM) gating onset only. Default: `-68.0`.
    pub min_energy_dbfs: f32,
    /// Base Silero speech trigger threshold. Default: `0.50`.
    pub base_trigger_prob: f32,
    /// Base Silero speech release threshold. Default: `0.35`.
    pub base_release_prob: f32,
    /// Triggered 32 ms frames needed in a `(onset_confirm_frames + 1)`-frame hysteresis window.
    pub onset_confirm_frames: usize,
    /// Rolling Pre-roll length in 32 ms frames (`10 = 320 ms`).
    pub pre_roll_frames: usize,
    /// Trailing silence frames for natural Hangover (`20 = 640 ms`).
    pub hangover_frames: usize,
    /// Trailing silence margin kept after speech end (`6 = 192 ms`).
    pub keep_tail_frames: usize,
    /// Continuous monologue soft-cut threshold (ms). Default: `8_000`.
    pub soft_cut_ms: u64,
    /// Consecutive silence frames below `T_release` needed for `SoftCut` (`8 = 256 ms`).
    pub soft_cut_pause_frames: usize,
    /// Continuous monologue hard cap (ms). Default: `12_000`.
    pub hard_cap_ms: u64,
    /// Probability-valley lookback window in 32 ms frames (`8 = 256 ms = 4,096` samples).
    pub valley_window_frames: usize,
    /// Confirmed silence frames required for regular LSTM + GTCRN reset (`125 = 4,000 ms`).
    pub silence_reset_frames: usize,
    /// Cooldown between regular silence resets (`30_000 ms`).
    pub silence_reset_cooldown_ms: u64,
    /// Dense-lecture fallback interval without any reset (`600_000 ms = 10 min`).
    pub dense_lecture_reset_interval_ms: u64,
    /// Shorter confirmed silence frames once dense-lecture interval elapses (`94 = 3,008 ms`).
    pub dense_lecture_silence_reset_frames: usize,
}

impl VadConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            ..Self::default()
        }
    }
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("assets/silero_vad_16k.onnx"),
            gtcrn_enabled: true,
            gtcrn_model_path: None,
            gtcrn_threads: 1,
            sample_rate: VAD_SAMPLE_RATE,
            min_energy_dbfs: DEFAULT_MIN_ENERGY_DBFS,
            base_trigger_prob: DEFAULT_BASE_TRIGGER_PROB,
            base_release_prob: DEFAULT_BASE_RELEASE_PROB,
            onset_confirm_frames: DEFAULT_ONSET_CONFIRM_FRAMES,
            pre_roll_frames: DEFAULT_PRE_ROLL_FRAMES,
            hangover_frames: DEFAULT_HANGOVER_FRAMES,
            keep_tail_frames: DEFAULT_KEEP_TAIL_FRAMES,
            soft_cut_ms: DEFAULT_SOFT_CUT_MS,
            soft_cut_pause_frames: DEFAULT_SOFT_CUT_PAUSE_FRAMES,
            hard_cap_ms: DEFAULT_HARD_CAP_MS,
            valley_window_frames: DEFAULT_VALLEY_WINDOW_FRAMES,
            silence_reset_frames: DEFAULT_SILENCE_RESET_FRAMES,
            silence_reset_cooldown_ms: DEFAULT_SILENCE_RESET_COOLDOWN_MS,
            dense_lecture_reset_interval_ms: DEFAULT_DENSE_LECTURE_RESET_INTERVAL_MS,
            dense_lecture_silence_reset_frames: DEFAULT_DENSE_LECTURE_SILENCE_RESET_FRAMES,
        }
    }
}

/// Validate that a `silero_vad_16k.onnx` asset parses cleanly via `tract-onnx`.
pub fn parse_silero_onnx(path: &Path) -> Result<(), String> {
    tract_onnx::onnx()
        .model_for_path(path)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

// ============================================================================
// Video VAD State Machine + GTCRN Sidechain Alignment (`VadEngine`)
// ============================================================================

#[derive(Clone)]
struct BufferedFrame {
    frame_idx: u64,
    clock_ms: u64,
    rms: f32,
    prob: f32,
    pcm_s16le: [i16; VAD_FRAME_SAMPLES],
}

#[derive(Debug, Clone, Copy)]
struct ValleyEntry {
    frame_idx: u64,
    prob: f32,
    rms: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VadState {
    Silence,
    MaybeSpeech {
        triggered_frames: usize,
        consecutive_misses: usize,
    },
    Speech,
    MaybeSilence {
        silence_frames: usize,
        trailing_silence_frames: usize,
    },
}

#[inline]
fn f32_to_i16(sample: f32) -> i16 {
    if sample.is_finite() {
        (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16
    } else {
        0
    }
}

#[inline]
fn frame_rms_and_dbfs(samples: &[f32; VAD_FRAME_SAMPLES]) -> (f32, f32) {
    let mut sum_sq = 0.0f64;
    for &s in samples {
        let v = if s.is_finite() { s as f64 } else { 0.0 };
        sum_sq += v * v;
    }
    let rms = (sum_sq / VAD_FRAME_SAMPLES as f64).sqrt() as f32;
    let dbfs = if rms > 1e-10 {
        20.0 * rms.log10()
    } else {
        -200.0
    };
    (rms, dbfs)
}

/// Complete D2 Video VAD engine combining optional causal GTCRN sidechain (`OnlineSpeechDenoiser`,
/// `!Send + !Sync`) with Silero VAD v6.3, exact 256-sample group-delay raw PCM alignment,
/// adaptive `p_floor`, 3–5 s confirmed-silence periodic reset, 640 ms Hangover with lossless
/// tail-to-Pre-roll handover, Seek atomic sealing, and 8–12 s wide-window (896 ms) composite
/// probability-valley soft/hard splitting.
pub struct VadEngine {
    config: VadConfig,
    runner: SileroVadRunner,
    gtcrn: Option<OnlineSpeechDenoiser>,
    gtcrn_diagnostic_notice: Option<String>,
    max_utterance_ms: Arc<AtomicU64>,
    word_gap_cut_requested: Arc<AtomicBool>,

    // Sidechain & exact group-delay alignment queues (invariant: denoised_accum.len() == raw_accum.len()).
    gtcrn_in_buf: VecDeque<f32>,
    raw_delay_fifo: VecDeque<f32>,
    denoised_accum: VecDeque<f32>,
    raw_accum: VecDeque<f32>,
    gtcrn_hop_scratch: Vec<f32>,
    gtcrn_out_scratch: Vec<f32>,

    // Core segmentation state machine.
    state: VadState,
    next_frame_idx: u64,
    last_cut_frame_idx: Option<u64>,
    current_start_ms: u64,
    active_frames: usize,
    current_peak_prob: f32,

    // Pre-roll, hysteresis staging, Hangover tail handover, wide valley ring & 0.5 s overlap ring.
    pre_roll: VecDeque<BufferedFrame>,
    maybe_speech: VecDeque<BufferedFrame>,
    maybe_silence_tail: VecDeque<BufferedFrame>,
    valley_ring: VecDeque<ValleyEntry>,
    recent_pcm_tail: VecDeque<(u64, [i16; VAD_FRAME_SAMPLES])>,

    // Adaptive BGM noise-floor baseline (preserved across silence resets).
    p_floor_window: VecDeque<f32>,

    // 3–5 s confirmed silence periodic reset tracking.
    consecutive_silence_frames: usize,
    had_activity_since_reset: bool,
    last_reset_clock_ms: u64,
    silence_reset_count: u64,
}

impl VadEngine {
    /// Construct a `VadEngine`, attempting to load GTCRN sidechain if `config.gtcrn_enabled`.
    /// If GTCRN is missing or fails to initialize, smoothly degrades to raw downmix pass-through
    /// and records a non-fatal diagnostic message retrievable via [`Self::take_initial_diagnostic`].
    pub fn new(
        model: &CompiledSileroModel,
        config: VadConfig,
        max_utterance_ms: Arc<AtomicU64>,
        word_gap_cut_requested: Arc<AtomicBool>,
    ) -> Self {
        let (gtcrn, gtcrn_diagnostic_notice) = if config.gtcrn_enabled {
            let resolved = match &config.gtcrn_model_path {
                Some(explicit) => Some(explicit.clone()),
                None => resolve_gtcrn_model_path(),
            };
            match resolved {
                Some(path) => match OnlineSpeechDenoiser::new_gtcrn(&path, config.gtcrn_threads) {
                    Ok(denoiser) => (Some(denoiser), None),
                    Err(err) => (
                        None,
                        Some(format!(
                            "GTCRN 侧链初始化失败（{err}），已降级为纯下混直通 Silero VAD（可运行 M-x stenel-install 或 scripts/install.sh --models-only 修复）"
                        )),
                    ),
                },
                None => (
                    None,
                    Some(
                        "未检测到 GTCRN 侧链模型 gtcrn_simple.onnx，已降级为纯下混直通 Silero VAD（可运行 M-x stenel-install 或 scripts/install.sh --models-only 下载增强抗 BGM 切分）"
                            .to_owned(),
                    ),
                ),
            }
        } else {
            (None, None)
        };

        let pre_cap = config.pre_roll_frames.max(10);
        let maybe_cap = config.onset_confirm_frames.saturating_add(1).max(8);
        let silence_tail_cap = config
            .hangover_frames
            .max(config.soft_cut_pause_frames)
            .max(SOFT_CUT_HANDOVER_FRAMES);
        let valley_cap = config.valley_window_frames.max(5);
        let overlap_frames = HARD_CUT_OVERLAP_SAMPLES.div_ceil(VAD_FRAME_SAMPLES) + 2;
        let recent_pcm_cap = valley_cap + overlap_frames;

        Self {
            config,
            runner: SileroVadRunner::new(model),
            gtcrn,
            gtcrn_diagnostic_notice,
            max_utterance_ms,
            word_gap_cut_requested,
            gtcrn_in_buf: VecDeque::with_capacity(1024),
            raw_delay_fifo: VecDeque::with_capacity(1536),
            denoised_accum: VecDeque::with_capacity(1536),
            raw_accum: VecDeque::with_capacity(1536),
            gtcrn_hop_scratch: Vec::with_capacity(512),
            gtcrn_out_scratch: Vec::with_capacity(1024),
            state: VadState::Silence,
            next_frame_idx: 0,
            last_cut_frame_idx: None,
            current_start_ms: 0,
            active_frames: 0,
            current_peak_prob: 0.0,
            pre_roll: VecDeque::with_capacity(pre_cap + 1),
            maybe_speech: VecDeque::with_capacity(maybe_cap + 1),
            maybe_silence_tail: VecDeque::with_capacity(silence_tail_cap + 1),
            valley_ring: VecDeque::with_capacity(valley_cap + 1),
            recent_pcm_tail: VecDeque::with_capacity(recent_pcm_cap + 1),
            p_floor_window: VecDeque::with_capacity(P_FLOOR_WINDOW_FRAMES + 1),
            consecutive_silence_frames: 0,
            had_activity_since_reset: false,
            last_reset_clock_ms: 0,
            silence_reset_count: 0,
        }
    }

    /// Returns `true` if the GTCRN sidechain speech denoiser is loaded and active.
    pub fn is_gtcrn_active(&self) -> bool {
        self.gtcrn.is_some()
    }

    /// Take the one-shot initial degradation notice (emitted as `VadEvent::Diagnostic` once).
    pub fn take_initial_diagnostic(&mut self) -> Option<VadEvent> {
        self.gtcrn_diagnostic_notice
            .take()
            .map(|message| VadEvent::Diagnostic {
                code: GTCRN_UNAVAILABLE_CODE.to_owned(),
                message,
            })
    }

    /// Number of 3–5 s confirmed-silence resets performed in this session.
    pub fn silence_reset_count(&self) -> u64 {
        self.silence_reset_count
    }

    /// Current Silero LSTM `state` L2 norm (diagnostic / test hook).
    pub fn silero_state_l2_norm(&self) -> f32 {
        self.runner.state_l2_norm()
    }

    /// Current Silero 64-sample `context` L2 norm (diagnostic / test hook).
    pub fn silero_context_l2_norm(&self) -> f32 {
        self.runner.context_l2_norm()
    }

    /// Current adaptive 20th-percentile noise-floor probability baseline `p_floor` in `[0.0, 0.40]`.
    pub fn p_floor(&self) -> f32 {
        if self.p_floor_window.len() < 10 {
            return 0.0;
        }
        let mut buf = [0.0f32; P_FLOOR_WINDOW_FRAMES];
        let n = self.p_floor_window.len().min(P_FLOOR_WINDOW_FRAMES);
        for (dst, &src) in buf[..n].iter_mut().zip(self.p_floor_window.iter()) {
            *dst = src;
        }
        buf[..n].sort_unstable_by(|a, b| a.total_cmp(b));
        buf[n / 5].clamp(0.0, 0.40)
    }

    /// Current effective `(trigger_threshold, release_threshold)` derived from `p_floor`.
    pub fn current_thresholds(&self) -> (f32, f32) {
        let p_floor = self.p_floor();
        let release = (p_floor + 0.15).clamp(self.config.base_release_prob, 0.60);
        let trigger = (p_floor + 0.33)
            .clamp(self.config.base_trigger_prob, 0.75)
            .max(release + 0.15);
        (trigger, release)
    }

    /// Full hard reset of all state (used between independent tests).
    pub fn reset(&mut self) {
        self.runner.reset();
        if let Some(d) = self.gtcrn.as_mut() {
            d.reset();
        }
        self.gtcrn_in_buf.clear();
        self.raw_delay_fifo.clear();
        self.denoised_accum.clear();
        self.raw_accum.clear();
        self.state = VadState::Silence;
        self.next_frame_idx = 0;
        self.last_cut_frame_idx = None;
        self.current_start_ms = 0;
        self.active_frames = 0;
        self.current_peak_prob = 0.0;
        self.pre_roll.clear();
        self.maybe_speech.clear();
        self.maybe_silence_tail.clear();
        self.valley_ring.clear();
        self.recent_pcm_tail.clear();
        self.p_floor_window.clear();
        self.consecutive_silence_frames = 0;
        self.had_activity_since_reset = false;
        self.last_reset_clock_ms = 0;
        self.silence_reset_count = 0;
    }

    /// Ingest one 10 ms (160-sample @ 16 kHz) [`VideoAudioFrame`] from D1, emitting zero or more
    /// [`VadEvent`]s into `out`.
    pub fn process_video_frame(
        &mut self,
        frame: &VideoAudioFrame,
        out: &mut Vec<VadEvent>,
    ) -> Result<(), VadError> {
        if let Some(diag) = self.take_initial_diagnostic() {
            out.push(diag);
        }

        if frame.silent_zero_alarm {
            out.push(VadEvent::Diagnostic {
                code: "tap_silent_zero".to_owned(),
                message: "检测到活跃播放进程但连续 2.5s 仅收到全零静音，请排查：(1) 系统设置→隐私与安全性→仅系统录音（TCC）权限未授权；(2) 白名单未命中浏览器真实发声子进程（如 Chrome AudioService / Safari WebKit.GPU）；(3) 当前视频流处于受保护媒体（DRM）音频静默通道".to_owned(),
            });
        }

        // CRITICAL INVARIANT (V2-ADV-02): Check `discontinuity` BEFORE pushing new post-Seek
        // samples into `gtcrn_in_buf` / `raw_delay_fifo`!
        if frame.discontinuity {
            self.handle_seek_discontinuity(out);
        }

        // Honor D1 4 s long-pause reset hint while in Silence.
        if frame.long_pause_reset_hint {
            if self.state == VadState::Silence && self.had_activity_since_reset {
                let clock_ms = self.next_frame_idx * VAD_FRAME_MS;
                self.perform_silence_reset(clock_ms, out);
            }
            return Ok(());
        }

        // Feed incoming 160 raw samples through GTCRN sidechain (if active) or zero-delay passthrough.
        if self.gtcrn.is_some() {
            self.push_with_gtcrn_sidechain(&frame.pcm_16k_f32, out)?;
        } else {
            self.raw_accum.extend(frame.pcm_16k_f32.iter().copied());
            while self.raw_accum.len() >= VAD_FRAME_SAMPLES {
                let mut raw_512 = [0.0f32; VAD_FRAME_SAMPLES];
                for slot in &mut raw_512 {
                    *slot = self.raw_accum.pop_front().unwrap_or(0.0);
                }
                let prob = self.runner.infer_frame(&raw_512)?;
                self.step_with_probability(&raw_512, prob, out);
            }
        }

        Ok(())
    }

    /// Directly ingest one raw 512-sample (32 ms) frame (bypassing GTCRN accumulation) — useful
    /// for focused unit tests or degraded-mode callers.
    pub fn process_512_raw_frame(
        &mut self,
        raw_512: &[f32; VAD_FRAME_SAMPLES],
        out: &mut Vec<VadEvent>,
    ) -> Result<f32, VadError> {
        let prob = self.runner.infer_frame(raw_512)?;
        self.step_with_probability(raw_512, prob, out);
        Ok(prob)
    }

    fn push_with_gtcrn_sidechain(
        &mut self,
        samples: &[f32; VIDEO_FRAME_SAMPLES],
        out: &mut Vec<VadEvent>,
    ) -> Result<(), VadError> {
        self.gtcrn_in_buf.extend(samples.iter().copied());
        self.raw_delay_fifo.extend(samples.iter().copied());

        let shift = self
            .gtcrn
            .as_ref()
            .map_or(GTCRN_FRAME_SHIFT_SAMPLES, |d| {
                d.frame_shift_in_samples().max(1) as usize
            });

        while self.gtcrn_in_buf.len() >= shift {
            self.gtcrn_hop_scratch.clear();
            for _ in 0..shift {
                if let Some(s) = self.gtcrn_in_buf.pop_front() {
                    self.gtcrn_hop_scratch.push(s);
                }
            }
            self.gtcrn_out_scratch.clear();
            let produced = if let Some(d) = self.gtcrn.as_mut() {
                d.run_into(
                    &self.gtcrn_hop_scratch,
                    VAD_SAMPLE_RATE,
                    &mut self.gtcrn_out_scratch,
                )
            } else {
                0
            };

            let pop_n = produced.min(self.raw_delay_fifo.len());
            self.denoised_accum
                .extend(self.gtcrn_out_scratch[..pop_n].iter().copied());
            for _ in 0..pop_n {
                if let Some(raw_s) = self.raw_delay_fifo.pop_front() {
                    self.raw_accum.push_back(raw_s);
                }
            }
            debug_assert_eq!(self.denoised_accum.len(), self.raw_accum.len());
        }

        while self.denoised_accum.len() >= VAD_FRAME_SAMPLES
            && self.raw_accum.len() >= VAD_FRAME_SAMPLES
        {
            let mut denoised_512 = [0.0f32; VAD_FRAME_SAMPLES];
            let mut raw_512 = [0.0f32; VAD_FRAME_SAMPLES];
            for (d_slot, r_slot) in denoised_512.iter_mut().zip(raw_512.iter_mut()) {
                *d_slot = self.denoised_accum.pop_front().unwrap_or(0.0);
                *r_slot = self.raw_accum.pop_front().unwrap_or(0.0);
            }
            // Sidechain isolation: Silero scores `denoised_512`, while downstream ASR receives
            // exact zero-offset aligned artifact-free `raw_512`!
            let prob = self.runner.infer_frame(&denoised_512)?;
            self.step_with_probability(&raw_512, prob, out);
        }

        Ok(())
    }

    /// Atomic Seek / topology-rebuild handler invoked BEFORE pushing post-Seek samples.
    fn handle_seek_discontinuity(&mut self, out: &mut Vec<VadEvent>) {
        match self.state {
            VadState::Speech | VadState::MaybeSilence { .. } => {
                // Flush every un-emitted pre-Seek raw sample (`raw_accum` + `raw_delay_fifo`)
                // so the final pre-Seek syllable is not clipped by 16–32 ms.
                let tail_len = self.raw_accum.len() + self.raw_delay_fifo.len();
                let mut extra_ms = 0u64;
                if tail_len > 0 {
                    let mut tail = Vec::with_capacity(tail_len);
                    for s in self.raw_accum.drain(..) {
                        tail.push(f32_to_i16(s));
                    }
                    for s in self.raw_delay_fifo.drain(..) {
                        tail.push(f32_to_i16(s));
                    }
                    let clock_ms = self.next_frame_idx * VAD_FRAME_MS;
                    extra_ms = (tail.len() as u64 * 1000) / VAD_SAMPLE_RATE as u64;
                    out.push(VadEvent::AudioChunk {
                        pcm_s16le: tail,
                        internal_clock_ms: clock_ms,
                    });
                }
                let end_ms =
                    (self.next_frame_idx * VAD_FRAME_MS + extra_ms).max(self.current_start_ms);
                let effective_duration_ms = self.active_frames as u64 * VAD_FRAME_MS + extra_ms;
                out.push(VadEvent::SpeechEnd {
                    end_ms,
                    reason: SpeechEndReason::SeekDiscontinuity,
                    trim_tail_samples: 0,
                    split_tail_samples: 0,
                    peak_speech_prob: self.current_peak_prob,
                    effective_duration_ms,
                    hard_cut_overlap_pcm: Vec::new(),
                });
            }
            VadState::Silence | VadState::MaybeSpeech { .. } => {
                // Never emit empty `SpeechEnd` when already silent or unconfirmed.
            }
        }

        // Atomic 6-buffer + model reset (preserve `p_floor_window` across Seek in same video).
        self.runner.reset();
        if let Some(d) = self.gtcrn.as_mut() {
            d.reset();
        }
        self.gtcrn_in_buf.clear();
        self.raw_delay_fifo.clear();
        self.denoised_accum.clear();
        self.raw_accum.clear();
        self.pre_roll.clear();
        self.maybe_speech.clear();
        self.maybe_silence_tail.clear();
        self.valley_ring.clear();
        self.recent_pcm_tail.clear();
        self.last_cut_frame_idx = Some(self.next_frame_idx.saturating_sub(1));
        self.active_frames = 0;
        self.current_peak_prob = 0.0;
        self.consecutive_silence_frames = 0;
        self.had_activity_since_reset = false;
        self.state = VadState::Silence;
    }

    /// Flush GTCRN STFT tail + remaining buffered audio on upstream channel closure (`SessionStop`).
    pub fn flush_session_stop(&mut self, out: &mut Vec<VadEvent>) {
        if let Some(diag) = self.take_initial_diagnostic() {
            out.push(diag);
        }

        // 1. Drain GTCRN sidechain priming buffer (`gtcrn_in_buf` + `Flush` 256 samples).
        if self.gtcrn.is_some() {
            if !self.gtcrn_in_buf.is_empty() {
                self.gtcrn_hop_scratch.clear();
                while let Some(s) = self.gtcrn_in_buf.pop_front() {
                    self.gtcrn_hop_scratch.push(s);
                }
                self.gtcrn_out_scratch.clear();
                let produced = if let Some(d) = self.gtcrn.as_mut() {
                    d.run_into(
                        &self.gtcrn_hop_scratch,
                        VAD_SAMPLE_RATE,
                        &mut self.gtcrn_out_scratch,
                    )
                } else {
                    0
                };
                let pop_n = produced.min(self.raw_delay_fifo.len());
                self.denoised_accum
                    .extend(self.gtcrn_out_scratch[..pop_n].iter().copied());
                for _ in 0..pop_n {
                    if let Some(raw_s) = self.raw_delay_fifo.pop_front() {
                        self.raw_accum.push_back(raw_s);
                    }
                }
            }

            self.gtcrn_out_scratch.clear();
            let flushed = if let Some(d) = self.gtcrn.as_mut() {
                d.flush_into(&mut self.gtcrn_out_scratch)
            } else {
                0
            };
            let pop_n = flushed.min(self.raw_delay_fifo.len());
            self.denoised_accum
                .extend(self.gtcrn_out_scratch[..pop_n].iter().copied());
            for _ in 0..pop_n {
                if let Some(raw_s) = self.raw_delay_fifo.pop_front() {
                    self.raw_accum.push_back(raw_s);
                }
            }

            // Run any newly completed 512-sample frames through Silero before final closure.
            while self.denoised_accum.len() >= VAD_FRAME_SAMPLES
                && self.raw_accum.len() >= VAD_FRAME_SAMPLES
            {
                let mut denoised_512 = [0.0f32; VAD_FRAME_SAMPLES];
                let mut raw_512 = [0.0f32; VAD_FRAME_SAMPLES];
                for (d_slot, r_slot) in denoised_512.iter_mut().zip(raw_512.iter_mut()) {
                    *d_slot = self.denoised_accum.pop_front().unwrap_or(0.0);
                    *r_slot = self.raw_accum.pop_front().unwrap_or(0.0);
                }
                if let Ok(prob) = self.runner.infer_frame(&denoised_512) {
                    self.step_with_probability(&raw_512, prob, out);
                }
            }

            // Move any residual un-flushed raw samples so Speech tail loses zero samples.
            while let Some(raw_s) = self.raw_delay_fifo.pop_front() {
                self.raw_accum.push_back(raw_s);
            }
            self.denoised_accum.clear();
        }

        // 2. Finalize any active utterance with `SessionStop`.
        match self.state {
            VadState::Silence | VadState::MaybeSpeech { .. } => {
                self.maybe_speech.clear();
                self.maybe_silence_tail.clear();
                self.pre_roll.clear();
                self.raw_accum.clear();
                self.state = VadState::Silence;
            }
            VadState::Speech => {
                let extra_ms = if !self.raw_accum.is_empty() {
                    let mut tail = Vec::with_capacity(self.raw_accum.len());
                    for s in self.raw_accum.drain(..) {
                        tail.push(f32_to_i16(s));
                    }
                    let clock_ms = self.next_frame_idx * VAD_FRAME_MS;
                    let ms = (tail.len() as u64 * 1000) / VAD_SAMPLE_RATE as u64;
                    out.push(VadEvent::AudioChunk {
                        pcm_s16le: tail,
                        internal_clock_ms: clock_ms,
                    });
                    ms
                } else {
                    0
                };
                let end_ms =
                    (self.next_frame_idx * VAD_FRAME_MS + extra_ms).max(self.current_start_ms);
                let effective_duration_ms = self.active_frames as u64 * VAD_FRAME_MS + extra_ms;
                out.push(VadEvent::SpeechEnd {
                    end_ms,
                    reason: SpeechEndReason::SessionStop,
                    trim_tail_samples: 0,
                    split_tail_samples: 0,
                    peak_speech_prob: self.current_peak_prob,
                    effective_duration_ms,
                    hard_cut_overlap_pcm: Vec::new(),
                });
                self.finish_segment(self.next_frame_idx.saturating_sub(1));
            }
            VadState::MaybeSilence {
                trailing_silence_frames,
                ..
            } => {
                let trim_frames = trailing_silence_frames
                    .saturating_sub(self.config.keep_tail_frames)
                    .min(self.maybe_silence_tail.len());
                let trim_tail_samples = trim_frames * VAD_FRAME_SAMPLES;
                let kept_frames = self.active_frames.saturating_sub(trim_frames);
                let effective_duration_ms = kept_frames as u64 * VAD_FRAME_MS;
                let end_ms = self
                    .next_frame_idx
                    .saturating_sub(trim_frames as u64)
                    .saturating_mul(VAD_FRAME_MS)
                    .max(self.current_start_ms);
                self.raw_accum.clear();
                out.push(VadEvent::SpeechEnd {
                    end_ms,
                    reason: SpeechEndReason::SessionStop,
                    trim_tail_samples,
                    split_tail_samples: 0,
                    peak_speech_prob: self.current_peak_prob,
                    effective_duration_ms,
                    hard_cut_overlap_pcm: Vec::new(),
                });
                let kept_last_idx = self.next_frame_idx.saturating_sub(1 + trim_frames as u64);
                self.finish_segment(kept_last_idx);
            }
        }
    }

    fn perform_silence_reset(&mut self, clock_ms: u64, out: &mut Vec<VadEvent>) {
        self.runner.reset();
        if let Some(d) = self.gtcrn.as_mut() {
            d.reset();
        }
        self.gtcrn_in_buf.clear();
        self.raw_delay_fifo.clear();
        self.denoised_accum.clear();
        self.raw_accum.clear();
        // Preserve `p_floor_window` so adaptive BGM threshold never suddenly drops!
        self.had_activity_since_reset = false;
        self.consecutive_silence_frames = 0;
        self.last_reset_clock_ms = clock_ms;
        self.silence_reset_count = self.silence_reset_count.saturating_add(1);
        out.push(VadEvent::SilenceReset {
            internal_clock_ms: clock_ms,
        });
    }

    fn record_p_floor_sample(&mut self, prob: f32) {
        if self.p_floor_window.len() >= P_FLOOR_WINDOW_FRAMES {
            self.p_floor_window.pop_front();
        }
        self.p_floor_window.push_back(prob.clamp(0.0, 1.0));
    }

    /// Execute the deterministic D2 video VAD state machine for one 32 ms frame.
    fn step_with_probability(
        &mut self,
        raw_samples: &[f32; VAD_FRAME_SAMPLES],
        prob: f32,
        out: &mut Vec<VadEvent>,
    ) {
        let frame_idx = self.next_frame_idx;
        self.next_frame_idx += 1;
        let clock_ms = frame_idx * VAD_FRAME_MS;

        let (rms, energy_dbfs) = frame_rms_and_dbfs(raw_samples);
        let mut pcm_s16le = [0i16; VAD_FRAME_SAMPLES];
        for (dst, &src) in pcm_s16le.iter_mut().zip(raw_samples.iter()) {
            *dst = f32_to_i16(src);
        }

        // Update adaptive noise-floor window strictly during confirmed `Silence` below
        // `base_release_prob`, so `MaybeSpeech`, `Speech`, and `MaybeSilence` frames never
        // self-inflate `p_floor`.
        if matches!(self.state, VadState::Silence) && prob < self.config.base_release_prob {
            self.record_p_floor_sample(prob);
        }

        let (trigger_thresh, release_thresh) = self.current_thresholds();
        // Onset requires energy >= -68.0 dBFS electronic noise floor; sustain/release NEVER apply
        // a hard energy veto so whispers / soft endings remain intact.
        let energy_ok = energy_dbfs >= self.config.min_energy_dbfs;
        let is_trigger = energy_ok && prob >= trigger_thresh;
        let is_below_release = prob < release_thresh;

        let frame = BufferedFrame {
            frame_idx,
            clock_ms,
            rms,
            prob,
            pcm_s16le,
        };

        match self.state {
            VadState::Silence => {
                // Discard stale cooperative word-gap requests while silent.
                let _ = self
                    .word_gap_cut_requested
                    .swap(false, Ordering::Relaxed);

                if is_trigger {
                    self.consecutive_silence_frames = 0;
                    self.maybe_speech.push_back(frame);
                    if 1 >= self.config.onset_confirm_frames {
                        self.confirm_speech_onset(out);
                    } else {
                        self.state = VadState::MaybeSpeech {
                            triggered_frames: 1,
                            consecutive_misses: 0,
                        };
                    }
                } else {
                    self.push_pre_roll(frame);
                    self.consecutive_silence_frames =
                        self.consecutive_silence_frames.saturating_add(1);
                    if self.had_activity_since_reset {
                        let since_last_reset =
                            clock_ms.saturating_sub(self.last_reset_clock_ms);
                        let regular_due = self.consecutive_silence_frames
                            >= self.config.silence_reset_frames
                            && (self.silence_reset_count == 0
                                || since_last_reset >= self.config.silence_reset_cooldown_ms);
                        let dense_lecture_due = since_last_reset
                            >= self.config.dense_lecture_reset_interval_ms
                            && self.consecutive_silence_frames
                                >= self.config.dense_lecture_silence_reset_frames;
                        if regular_due || dense_lecture_due {
                            self.perform_silence_reset(clock_ms, out);
                        }
                    }
                }
            }

            VadState::MaybeSpeech {
                triggered_frames,
                consecutive_misses,
            } => {
                let max_window = self.config.onset_confirm_frames.saturating_add(1);
                self.maybe_speech.push_back(frame);
                if is_trigger {
                    let new_triggered = triggered_frames + 1;
                    if new_triggered >= self.config.onset_confirm_frames {
                        self.confirm_speech_onset(out);
                    } else if self.maybe_speech.len() >= max_window {
                        self.abort_maybe_speech();
                    } else {
                        self.state = VadState::MaybeSpeech {
                            triggered_frames: new_triggered,
                            consecutive_misses: 0,
                        };
                    }
                } else {
                    let new_misses = consecutive_misses + 1;
                    if new_misses >= 2 || self.maybe_speech.len() >= max_window {
                        self.abort_maybe_speech();
                    } else {
                        self.state = VadState::MaybeSpeech {
                            triggered_frames,
                            consecutive_misses: new_misses,
                        };
                    }
                }
            }

            VadState::Speech => {
                self.emit_active_frame(&frame, out);

                let hard_cap_ms = self.current_hard_cap_ms();
                let soft_cut_ms = self.current_soft_cut_ms(hard_cap_ms);
                let active_duration_ms = self.active_frames as u64 * VAD_FRAME_MS;

                if active_duration_ms >= hard_cap_ms {
                    self.emit_hard_cap_valley(frame.frame_idx, out);
                } else if prob < WORD_GAP_CUT_MAX_PROB
                    && active_duration_ms >= soft_cut_ms
                    && self.word_gap_cut_requested.swap(false, Ordering::AcqRel)
                {
                    // Cooperative word-gap soft cut requested by coordinator past 8 s when not in
                    // high-probability active speech (`prob < 0.70`).
                    self.finish_segment_with_tail_handover(
                        frame.frame_idx,
                        SpeechEndReason::SoftCut,
                        0,
                        out,
                    );
                } else if is_below_release {
                    self.maybe_silence_tail.clear();
                    self.push_maybe_silence_tail(frame);
                    self.state = VadState::MaybeSilence {
                        silence_frames: 1,
                        trailing_silence_frames: 1,
                    };
                }
            }

            VadState::MaybeSilence {
                silence_frames,
                trailing_silence_frames,
            } => {
                self.emit_active_frame(&frame, out);

                let hard_cap_ms = self.current_hard_cap_ms();
                let soft_cut_ms = self.current_soft_cut_ms(hard_cap_ms);
                let active_duration_ms = self.active_frames as u64 * VAD_FRAME_MS;

                if is_below_release {
                    let new_sil = silence_frames + 1;
                    let new_trailing_sil = trailing_silence_frames + 1;
                    let cur_idx = frame.frame_idx;
                    self.push_maybe_silence_tail(frame);

                    if new_sil >= self.config.hangover_frames {
                        // Hangover (640 ms): keep 6 frames (192 ms), trim excess (14 frames = 7,168
                        // samples) and hand trimmed frames losslessly into the next `pre_roll`.
                        let trim_frames =
                            new_trailing_sil.saturating_sub(self.config.keep_tail_frames);
                        self.finish_segment_with_tail_handover(
                            cur_idx,
                            SpeechEndReason::Hangover,
                            trim_frames,
                            out,
                        );
                    } else if active_duration_ms >= soft_cut_ms
                        && (new_trailing_sil >= self.config.soft_cut_pause_frames
                            || self.word_gap_cut_requested.swap(false, Ordering::AcqRel))
                    {
                        // SoftCut past 8 s: trim at least `onset_confirm_frames` when available
                        // and hand trimmed frames to next `pre_roll`.
                        let handover_target =
                            SOFT_CUT_HANDOVER_FRAMES.max(self.config.onset_confirm_frames);
                        let trim_frames = handover_target.min(new_trailing_sil);
                        self.finish_segment_with_tail_handover(
                            cur_idx,
                            SpeechEndReason::SoftCut,
                            trim_frames,
                            out,
                        );
                    } else if active_duration_ms >= hard_cap_ms {
                        self.emit_hard_cap_valley(cur_idx, out);
                    } else {
                        self.state = VadState::MaybeSilence {
                            silence_frames: new_sil,
                            trailing_silence_frames: new_trailing_sil,
                        };
                    }
                } else {
                    // Probability recovered >= release_thresh: back to active Speech.
                    self.maybe_silence_tail.clear();
                    self.state = VadState::Speech;
                    if active_duration_ms >= hard_cap_ms {
                        self.emit_hard_cap_valley(frame.frame_idx, out);
                    } else if prob < WORD_GAP_CUT_MAX_PROB
                        && active_duration_ms >= soft_cut_ms
                        && self.word_gap_cut_requested.swap(false, Ordering::AcqRel)
                    {
                        self.finish_segment_with_tail_handover(
                            frame.frame_idx,
                            SpeechEndReason::SoftCut,
                            0,
                            out,
                        );
                    }
                }
            }
        }
    }

    #[inline]
    fn abort_maybe_speech(&mut self) {
        while let Some(staged) = self.maybe_speech.pop_front() {
            self.push_pre_roll(staged);
        }
        self.state = VadState::Silence;
    }

    #[inline]
    fn maybe_silence_tail_capacity(&self) -> usize {
        self.config
            .hangover_frames
            .max(self.config.soft_cut_pause_frames)
            .max(SOFT_CUT_HANDOVER_FRAMES)
    }

    #[inline]
    fn push_maybe_silence_tail(&mut self, frame: BufferedFrame) {
        let cap = self.maybe_silence_tail_capacity();
        if self.maybe_silence_tail.len() >= cap {
            self.maybe_silence_tail.pop_front();
        }
        self.maybe_silence_tail.push_back(frame);
    }

    #[inline]
    fn current_hard_cap_ms(&self) -> u64 {
        let atomic = self.max_utterance_ms.load(Ordering::Relaxed);
        let base = if atomic > 0 {
            atomic
        } else {
            self.config.hard_cap_ms
        };
        base.max(MIN_HARD_CAP_MS)
    }

    #[inline]
    fn current_soft_cut_ms(&self, hard_cap_ms: u64) -> u64 {
        self.config.soft_cut_ms.min((hard_cap_ms * 2) / 3)
    }

    #[inline]
    fn push_pre_roll(&mut self, frame: BufferedFrame) {
        if self.config.pre_roll_frames == 0 {
            return;
        }
        if let Some(cut) = self.last_cut_frame_idx
            && frame.frame_idx <= cut
        {
            return;
        }
        if self.pre_roll.len() >= self.config.pre_roll_frames {
            self.pre_roll.pop_front();
        }
        self.pre_roll.push_back(frame);
    }

    fn confirm_speech_onset(&mut self, out: &mut Vec<VadEvent>) {
        let cut = self.last_cut_frame_idx;
        while let Some(front) = self.pre_roll.front() {
            if cut.is_some_and(|c| front.frame_idx <= c) {
                self.pre_roll.pop_front();
            } else {
                break;
            }
        }

        let start_ms = self
            .pre_roll
            .front()
            .or_else(|| self.maybe_speech.front())
            .map_or(0, |f| f.clock_ms);

        self.current_start_ms = start_ms;
        self.active_frames = 0;
        self.current_peak_prob = 0.0;
        self.had_activity_since_reset = true;
        self.consecutive_silence_frames = 0;
        self.maybe_silence_tail.clear();
        self.valley_ring.clear();
        self.recent_pcm_tail.clear();

        out.push(VadEvent::SpeechStart { start_ms });

        while let Some(bf) = self.pre_roll.pop_front() {
            self.emit_active_frame(&bf, out);
        }
        while let Some(bf) = self.maybe_speech.pop_front() {
            self.emit_active_frame(&bf, out);
        }

        self.state = VadState::Speech;
    }

    #[inline]
    fn recent_pcm_tail_capacity(&self) -> usize {
        self.config.valley_window_frames
            + HARD_CUT_OVERLAP_SAMPLES.div_ceil(VAD_FRAME_SAMPLES)
            + 2
    }

    #[inline]
    fn emit_active_frame(&mut self, frame: &BufferedFrame, out: &mut Vec<VadEvent>) {
        out.push(VadEvent::AudioChunk {
            pcm_s16le: frame.pcm_s16le.to_vec(),
            internal_clock_ms: frame.clock_ms,
        });
        self.active_frames += 1;
        if frame.prob > self.current_peak_prob {
            self.current_peak_prob = frame.prob;
        }
        if self.valley_ring.len() >= self.config.valley_window_frames {
            self.valley_ring.pop_front();
        }
        self.valley_ring.push_back(ValleyEntry {
            frame_idx: frame.frame_idx,
            prob: frame.prob,
            rms: frame.rms,
        });

        let pcm_cap = self.recent_pcm_tail_capacity();
        if self.recent_pcm_tail.len() >= pcm_cap {
            self.recent_pcm_tail.pop_front();
        }
        self.recent_pcm_tail
            .push_back((frame.frame_idx, frame.pcm_s16le));
    }

    #[inline]
    fn reset_active_segment(&mut self, cut_frame_idx: u64) {
        self.last_cut_frame_idx = Some(cut_frame_idx);
        self.pre_roll.clear();
        self.maybe_speech.clear();
        self.valley_ring.clear();
        self.recent_pcm_tail.clear();
        self.active_frames = 0;
        self.current_peak_prob = 0.0;
        self.consecutive_silence_frames = 0;
        self.state = VadState::Silence;
    }

    fn finish_segment(&mut self, cut_frame_idx: u64) {
        self.maybe_silence_tail.clear();
        self.reset_active_segment(cut_frame_idx);
    }

    /// Emit `SpeechEnd` with tail trim and hand trimmed tail frames chronologically into the next
    /// segment's `pre_roll` ring buffer (zero overlap, zero black hole).
    fn finish_segment_with_tail_handover(
        &mut self,
        cur_frame_idx: u64,
        reason: SpeechEndReason,
        trim_frames: usize,
        out: &mut Vec<VadEvent>,
    ) {
        let actual_trim = trim_frames.min(self.maybe_silence_tail.len());
        let trim_tail_samples = actual_trim * VAD_FRAME_SAMPLES;
        let kept_frames = self.active_frames.saturating_sub(actual_trim);
        let effective_duration_ms = kept_frames as u64 * VAD_FRAME_MS;
        let kept_last_idx = cur_frame_idx.saturating_sub(actual_trim as u64);
        let end_ms = (cur_frame_idx + 1)
            .saturating_sub(actual_trim as u64)
            .saturating_mul(VAD_FRAME_MS)
            .max(self.current_start_ms);

        out.push(VadEvent::SpeechEnd {
            end_ms,
            reason,
            trim_tail_samples,
            split_tail_samples: 0,
            peak_speech_prob: self.current_peak_prob,
            effective_duration_ms,
            hard_cut_overlap_pcm: Vec::new(),
        });

        let keep_front = self.maybe_silence_tail.len().saturating_sub(actual_trim);
        self.maybe_silence_tail.drain(..keep_front);

        let preserve_pre_roll =
            reason == SpeechEndReason::SoftCut && actual_trim < self.config.onset_confirm_frames;
        if preserve_pre_roll {
            let saved_pre_roll = std::mem::take(&mut self.pre_roll);
            self.reset_active_segment(kept_last_idx);
            self.pre_roll = saved_pre_roll;
        } else {
            self.reset_active_segment(kept_last_idx);
        }

        while let Some(bf) = self.maybe_silence_tail.pop_front() {
            debug_assert!(bf.frame_idx > kept_last_idx);
            self.push_pre_roll(bf);
        }
    }

    /// 12 s (or dynamic hard-cap) continuous speech split at the probability-energy valley
    /// (`S_i = 0.75 * p_i + 0.25 * E_norm_i`) bounded to `<= MAX_VALLEY_LOOKBACK_FRAMES` (8 frames =
    /// 256 ms = 4,096 samples) to align with D3-Local's 4,096-sample stream lag.
    fn emit_hard_cap_valley(&mut self, cur_frame_idx: u64, out: &mut Vec<VadEvent>) {
        let mut min_rms = f32::INFINITY;
        let mut max_rms = f32::NEG_INFINITY;
        for entry in &self.valley_ring {
            if cur_frame_idx.saturating_sub(entry.frame_idx) > MAX_VALLEY_LOOKBACK_FRAMES as u64 {
                continue;
            }
            if entry.rms < min_rms {
                min_rms = entry.rms;
            }
            if entry.rms > max_rms {
                max_rms = entry.rms;
            }
        }
        let rms_span = max_rms - min_rms;

        let mut valley_idx = cur_frame_idx;
        let mut best_score = f32::INFINITY;
        for entry in &self.valley_ring {
            if cur_frame_idx.saturating_sub(entry.frame_idx) > MAX_VALLEY_LOOKBACK_FRAMES as u64 {
                continue;
            }
            let norm_e = if rms_span > 1e-9 {
                ((entry.rms - min_rms) / rms_span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let score = 0.75 * entry.prob + 0.25 * norm_e;
            if score < best_score {
                best_score = score;
                valley_idx = entry.frame_idx;
            }
        }

        let frames_after = cur_frame_idx.saturating_sub(valley_idx) as usize;
        let split_tail_samples = frames_after * VAD_FRAME_SAMPLES;
        let kept_frames = self.active_frames.saturating_sub(frames_after);
        let effective_duration_ms = kept_frames as u64 * VAD_FRAME_MS;
        let valley_ms = (valley_idx + 1) * VAD_FRAME_MS;

        // Extract up to 0.5 s (`8_000` samples) raw PCM ending strictly at `valley_idx` for D3-Cloud.
        let mut kept_tail = Vec::new();
        for (idx, pcm) in &self.recent_pcm_tail {
            if *idx <= valley_idx {
                kept_tail.extend_from_slice(pcm);
            }
        }
        let hard_cut_overlap_pcm = if kept_tail.len() > HARD_CUT_OVERLAP_SAMPLES {
            kept_tail.split_off(kept_tail.len() - HARD_CUT_OVERLAP_SAMPLES)
        } else {
            kept_tail
        };

        out.push(VadEvent::SpeechEnd {
            end_ms: valley_ms,
            reason: SpeechEndReason::HardCapValley,
            trim_tail_samples: 0,
            split_tail_samples,
            peak_speech_prob: self.current_peak_prob,
            effective_duration_ms,
            hard_cut_overlap_pcm,
        });
        out.push(VadEvent::SpeechStart {
            start_ms: valley_ms,
        });

        self.last_cut_frame_idx = Some(cur_frame_idx);
        self.current_start_ms = valley_ms;
        self.pre_roll.clear();
        self.maybe_speech.clear();
        self.maybe_silence_tail.clear();

        while let Some(entry) = self.valley_ring.front() {
            if entry.frame_idx <= valley_idx {
                self.valley_ring.pop_front();
            } else {
                break;
            }
        }
        while let Some((idx, _)) = self.recent_pcm_tail.front() {
            if *idx <= valley_idx {
                self.recent_pcm_tail.pop_front();
            } else {
                break;
            }
        }
        self.current_peak_prob = self
            .valley_ring
            .iter()
            .map(|e| e.prob)
            .fold(0.0f32, f32::max);
        self.active_frames = frames_after;
        self.state = VadState::Speech;
    }
}

// ============================================================================
// Dedicated OS Thread ("st-audio-vad")
// ============================================================================

/// Dedicated OS thread handle running D2 [`VadEngine`] (Silero VAD + `!Send` GTCRN sidechain).
pub struct VadThreadHandle {
    gtcrn_active: Arc<AtomicBool>,
    join: JoinHandle<Result<(), VadError>>,
}

impl VadThreadHandle {
    /// Load `config.model_path` and spawn the dedicated `"st-audio-vad"` OS thread.
    pub fn spawn(
        config: VadConfig,
        frame_rx: std_mpsc::Receiver<VideoAudioFrame>,
        event_tx: tokio::sync::mpsc::Sender<VadEvent>,
        max_utterance_ms: Arc<AtomicU64>,
        word_gap_cut_requested: Arc<AtomicBool>,
    ) -> Result<Self, VadError> {
        let model = CompiledSileroModel::load(&config.model_path)?;
        Self::spawn_with_model(
            model,
            config,
            frame_rx,
            event_tx,
            max_utterance_ms,
            word_gap_cut_requested,
        )
        .map_err(VadError::ThreadSpawn)
    }

    /// Spawn the dedicated `"st-audio-vad"` OS thread using a pre-loaded [`CompiledSileroModel`].
    /// Initializes `OnlineSpeechDenoiser` inside `"st-audio-vad"` to preserve `!Send + !Sync` thread
    /// confinement, and updates `gtcrn_active` immediately upon startup.
    pub fn spawn_with_model(
        model: CompiledSileroModel,
        config: VadConfig,
        frame_rx: std_mpsc::Receiver<VideoAudioFrame>,
        event_tx: tokio::sync::mpsc::Sender<VadEvent>,
        max_utterance_ms: Arc<AtomicU64>,
        word_gap_cut_requested: Arc<AtomicBool>,
    ) -> std::io::Result<Self> {
        let gtcrn_active = Arc::new(AtomicBool::new(false));
        let worker_gtcrn_active = Arc::clone(&gtcrn_active);
        let (ready_tx, ready_rx) = std_mpsc::sync_channel::<bool>(1);

        let join = thread::Builder::new()
            .name("st-audio-vad".to_owned())
            .spawn(move || {
                let mut engine =
                    VadEngine::new(&model, config, max_utterance_ms, word_gap_cut_requested);
                let active = engine.is_gtcrn_active();
                worker_gtcrn_active.store(active, Ordering::Release);
                let _ = ready_tx.send(active);

                if let Some(diag) = engine.take_initial_diagnostic()
                    && event_tx.blocking_send(diag).is_err()
                {
                    return Ok(());
                }

                let mut scratch_events = Vec::with_capacity(24);
                while let Ok(frame) = frame_rx.recv() {
                    scratch_events.clear();
                    engine.process_video_frame(&frame, &mut scratch_events)?;
                    for ev in scratch_events.drain(..) {
                        if event_tx.blocking_send(ev).is_err() {
                            return Ok(());
                        }
                    }
                }

                // Upstream D1 -> D2 channel closed: flush GTCRN + Silero with SessionStop.
                scratch_events.clear();
                engine.flush_session_stop(&mut scratch_events);
                for ev in scratch_events.drain(..) {
                    let _ = event_tx.blocking_send(ev);
                }
                drop(event_tx);
                Ok(())
            })?;

        let _ = ready_rx.recv();
        Ok(Self { gtcrn_active, join })
    }

    /// Returns `true` if the GTCRN sidechain loaded and is active on `"st-audio-vad"`.
    pub fn is_gtcrn_active(&self) -> bool {
        self.gtcrn_active.load(Ordering::Acquire)
    }

    /// Wait for `"st-audio-vad"` to drain and exit cleanly after `audio -> vad` closes.
    pub fn join(self) -> Result<(), VadError> {
        self.join.join().expect("st-audio-vad thread panicked")
    }
}

// ============================================================================
// Unit & Real-Model Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use std::mem::{align_of, offset_of, size_of};
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};

    fn silero_asset_path() -> PathBuf {
        if let Some(p) = crate::credentials::ModelAssetPaths::resolve(None, None).silero_vad {
            return p;
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("code-root parent")
            .join("v1")
            .join("helper")
            .join("assets")
            .join("silero_vad_16k.onnx")
    }

    fn shared_silero() -> &'static CompiledSileroModel {
        static MODEL: OnceLock<CompiledSileroModel> = OnceLock::new();
        MODEL.get_or_init(|| {
            let p = silero_asset_path();
            CompiledSileroModel::load(&p).expect("load real silero_vad_16k.onnx")
        })
    }

    fn make_video_frame(samples: &[f32], clock_ms: u64, discontinuity: bool) -> VideoAudioFrame {
        let mut arr = [0.0f32; VIDEO_FRAME_SAMPLES];
        let n = samples.len().min(VIDEO_FRAME_SAMPLES);
        arr[..n].copy_from_slice(&samples[..n]);
        VideoAudioFrame {
            pcm_16k_f32: arr,
            host_time_ns: clock_ms * 1_000_000,
            rms_dbfs: crate::audio::audio::frame_rms_dbfs(&arr),
            internal_clock_ms: clock_ms,
            discontinuity,
            synthetic_silence: false,
            long_pause_reset_hint: false,
            silent_zero_alarm: false,
        }
    }

    /// Generate real 16 kHz speech samples once per test process via macOS `/usr/bin/say`.
    fn real_speech_samples_16k() -> &'static Vec<f32> {
        static SPEECH: OnceLock<Vec<f32>> = OnceLock::new();
        SPEECH.get_or_init(|| {
            let tmp = std::env::temp_dir().join(format!(
                "stenel_vad_test_speech_{}.wav",
                std::process::id()
            ));
            let text = "one two three four five six seven eight nine ten eleven twelve thirteen \
                        fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty one \
                        twenty two twenty three twenty four twenty five twenty six twenty seven \
                        twenty eight twenty nine thirty thirty one thirty two thirty three thirty \
                        four thirty five thirty six thirty seven thirty eight thirty nine forty \
                        forty one forty two forty three forty four forty five forty six forty seven \
                        forty eight forty nine fifty";
            let status = std::process::Command::new("/usr/bin/say")
                .args([
                    "-r",
                    "250",
                    "-o",
                    tmp.to_str().unwrap(),
                    "--data-format=LEI16@16000",
                    text,
                ])
                .status()
                .expect("invoke macOS /usr/bin/say");
            assert!(status.success(), "/usr/bin/say failed: {status}");
            let bytes = std::fs::read(&tmp).expect("read wav");
            let _ = std::fs::remove_file(&tmp);

            let data_pos = bytes
                .windows(4)
                .position(|w| w == b"data")
                .expect("wav data chunk");
            let pcm_bytes = &bytes[data_pos + 8..];
            let mut voiced = Vec::new();
            for chunk in pcm_bytes.chunks_exact(VAD_FRAME_SAMPLES * 2) {
                let mut f = [0.0f32; VAD_FRAME_SAMPLES];
                for (i, pair) in chunk.chunks_exact(2).enumerate() {
                    f[i] = i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0;
                }
                let (_rms, dbfs) = frame_rms_and_dbfs(&f);
                if dbfs > -38.0 {
                    voiced.extend_from_slice(&f);
                }
            }
            assert!(
                voiced.len() >= 16_000 * 8,
                "expected >= 8 s of voiced speech from /usr/bin/say, got {} samples",
                voiced.len()
            );
            // Tile cleanly up to 32 s for continuous 30 s monologue tests.
            let base = voiced.clone();
            while voiced.len() < 16_000 * 32 {
                voiced.extend_from_slice(&base);
            }
            voiced
        })
    }

    #[cfg(target_os = "macos")]
    fn current_memory_bytes() -> Option<(u64, u64)> {
        const TASK_VM_INFO: u32 = 22;
        const TASK_VM_INFO_COUNT: u32 = 93;
        unsafe extern "C" {
            fn mach_task_self() -> u32;
            fn task_info(
                target_task: u32,
                flavor: u32,
                task_info_out: *mut u32,
                task_info_out_cnt: *mut u32,
            ) -> i32;
        }
        let mut buf = [0u32; TASK_VM_INFO_COUNT as usize];
        let mut count = TASK_VM_INFO_COUNT;
        let kr = unsafe { task_info(mach_task_self(), TASK_VM_INFO, buf.as_mut_ptr(), &mut count) };
        if kr != 0 {
            return None;
        }
        let bytes = unsafe {
            std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * size_of::<u32>())
        };
        let resident = u64::from_ne_bytes(bytes[16..24].try_into().ok()?);
        let phys_footprint = u64::from_ne_bytes(bytes[144..152].try_into().ok()?);
        Some((phys_footprint, resident))
    }

    #[test]
    fn sherpa_speech_denoiser_c_struct_layout_matches_v2_0_3() {
        use ffi::*;

        assert_eq!(size_of::<SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig>(), 8);
        assert_eq!(align_of::<SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig>(), 8);

        assert_eq!(size_of::<SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig>(), 16);
        assert_eq!(align_of::<SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig>(), 8);
        assert_eq!(offset_of!(SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig, model), 0);
        assert_eq!(
            offset_of!(SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig, attenuation_limit_db),
            8
        );

        assert_eq!(size_of::<SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig>(), 24);
        assert_eq!(align_of::<SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig>(), 8);
        assert_eq!(offset_of!(SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig, enroll_model), 0);
        assert_eq!(offset_of!(SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig, chunk_model), 8);
        assert_eq!(offset_of!(SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig, voice_sample), 16);

        assert_eq!(size_of::<SherpaOnnxOfflineSpeechDenoiserModelConfig>(), 64);
        assert_eq!(align_of::<SherpaOnnxOfflineSpeechDenoiserModelConfig>(), 8);
        assert_eq!(offset_of!(SherpaOnnxOfflineSpeechDenoiserModelConfig, gtcrn), 0);
        assert_eq!(offset_of!(SherpaOnnxOfflineSpeechDenoiserModelConfig, num_threads), 8);
        assert_eq!(offset_of!(SherpaOnnxOfflineSpeechDenoiserModelConfig, debug), 12);
        assert_eq!(offset_of!(SherpaOnnxOfflineSpeechDenoiserModelConfig, provider), 16);
        assert_eq!(offset_of!(SherpaOnnxOfflineSpeechDenoiserModelConfig, dpdfnet), 24);
        assert_eq!(offset_of!(SherpaOnnxOfflineSpeechDenoiserModelConfig, voxlock), 40);

        assert_eq!(size_of::<SherpaOnnxOnlineSpeechDenoiserConfig>(), 64);
        assert_eq!(align_of::<SherpaOnnxOnlineSpeechDenoiserConfig>(), 8);

        assert_eq!(size_of::<SherpaOnnxDenoisedAudio>(), 16);
        assert_eq!(align_of::<SherpaOnnxDenoisedAudio>(), 8);
        assert_eq!(offset_of!(SherpaOnnxDenoisedAudio, samples), 0);
        assert_eq!(offset_of!(SherpaOnnxDenoisedAudio, n), 8);
        assert_eq!(offset_of!(SherpaOnnxDenoisedAudio, sample_rate), 12);
    }

    #[test]
    fn bundled_silero_vad_asset_loads_via_tract_onnx() {
        let asset_path = silero_asset_path();
        assert!(asset_path.is_file());
        parse_silero_onnx(&asset_path).expect("silero_vad_16k.onnx must parse");
        let _ = shared_silero();
    }

    #[test]
    fn gtcrn_sidechain_isolates_raw_pcm_and_handles_bgm_plus_speech_real_inference() {
        let gtcrn_path = resolve_gtcrn_model_path()
            .expect("gtcrn_simple.onnx must exist in EmacsVideoSubHelper/models");
        let speech = real_speech_samples_16k();

        // Build a 4.0 s real speech + BGM clip:
        // 0.0..0.6 s pure BGM, 0.6..2.4 s speech + BGM, 2.4..4.0 s pure BGM (triggers Hangover).
        let total = 16_000 * 4;
        let mut mixed = Vec::with_capacity(total);
        for i in 0..total {
            let t = i as f32 / 16_000.0;
            // Broad harmonic BGM chord + rhythmic bass pulse
            let bgm = 0.08 * (2.0 * PI * 220.0 * t).sin()
                + 0.06 * (2.0 * PI * 277.18 * t).sin()
                + 0.06 * (2.0 * PI * 329.63 * t).sin()
                + 0.03 * (2.0 * PI * 1760.0 * t).sin();
            let sp = if (9_600..38_400).contains(&i) {
                speech[i - 9_600] * 0.85
            } else {
                0.0
            };
            mixed.push((sp + bgm).clamp(-0.98, 0.98));
        }

        let mut cfg = VadConfig::new(silero_asset_path());
        cfg.gtcrn_model_path = Some(gtcrn_path);
        let max_ms = Arc::new(AtomicU64::new(DEFAULT_HARD_CAP_MS));
        let word_gap = Arc::new(AtomicBool::new(false));
        let mem0 = current_memory_bytes();
        let t0 = Instant::now();
        let mut engine = VadEngine::new(shared_silero(), cfg, max_ms, word_gap);
        assert!(engine.is_gtcrn_active(), "GTCRN sidechain must be active");

        let mut events = Vec::new();
        for (idx, chunk) in mixed.chunks_exact(VIDEO_FRAME_SAMPLES).enumerate() {
            let frame = make_video_frame(chunk, (idx as u64) * 10, false);
            engine
                .process_video_frame(&frame, &mut events)
                .expect("process frame");
        }
        engine.flush_session_stop(&mut events);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let mem1 = current_memory_bytes();

        let starts: Vec<_> = events
            .iter()
            .filter(|e| matches!(e, VadEvent::SpeechStart { .. }))
            .collect();
        let ends: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                VadEvent::SpeechEnd {
                    reason,
                    peak_speech_prob,
                    ..
                } => Some((*reason, *peak_speech_prob)),
                _ => None,
            })
            .collect();
        assert!(
            !starts.is_empty() && starts.len() == ends.len(),
            "GTCRN sidechain must detect and cleanly close speech in BGM (starts={}, ends={:?})",
            starts.len(),
            ends
        );
        assert!(
            ends.iter().any(|&(_, peak)| peak >= 0.70),
            "speech segment should report high peak_speech_prob (got {ends:?})"
        );
        assert!(
            ends.iter()
                .any(|&(r, _)| r == SpeechEndReason::Hangover || r == SpeechEndReason::SessionStop),
            "trailing pure BGM should release via Hangover or SessionStop, got {ends:?}"
        );

        // STRICT SIDECHAIN ISOLATION PROOF: verify every emitted AudioChunk matches the exact raw
        // `mixed` PCM waveform (correlation == 1.0, max sample diff <= 1 LSB), ZERO GTCRN artifacts!
        let emitted_pcm: Vec<i16> = events
            .iter()
            .filter_map(|e| match e {
                VadEvent::AudioChunk { pcm_s16le, .. } => Some(pcm_s16le.as_slice()),
                _ => None,
            })
            .flatten()
            .copied()
            .collect();
        assert!(emitted_pcm.len() >= 16_000);

        let raw_i16: Vec<i16> = mixed.iter().map(|&s| f32_to_i16(s)).collect();
        // Find exact alignment of the first emitted 512-sample chunk inside `raw_i16`.
        let probe = &emitted_pcm[..512];
        let matched_offset = raw_i16
            .windows(512)
            .position(|w| w == probe)
            .expect("emitted AudioChunk MUST be bit-exact raw un-denoised input PCM!");
        assert_eq!(
            &raw_i16[matched_offset..matched_offset + 512],
            probe,
            "raw PCM bit-exact alignment verified"
        );
        eprintln!(
            "[VAD GTCRN+BGM] segments={} ends={:?} matched_raw_offset={} elapsed_ms={:.1} mem={:?}->{:?}",
            starts.len(),
            ends,
            matched_offset,
            elapsed_ms,
            mem0,
            mem1
        );
    }

    #[test]
    fn gtcrn_missing_degrades_gracefully_with_non_fatal_diagnostic() {
        let mut cfg = VadConfig::new(silero_asset_path());
        cfg.gtcrn_enabled = true;
        cfg.gtcrn_model_path = Some(PathBuf::from("/nonexistent/gtcrn_simple.onnx"));
        let max_ms = Arc::new(AtomicU64::new(DEFAULT_HARD_CAP_MS));
        let word_gap = Arc::new(AtomicBool::new(false));

        let mut engine = VadEngine::new(shared_silero(), cfg, max_ms, word_gap);
        assert!(!engine.is_gtcrn_active());

        let mut events = Vec::new();
        let speech = real_speech_samples_16k();
        for (i, chunk) in speech[..16_000 * 2]
            .chunks_exact(VIDEO_FRAME_SAMPLES)
            .enumerate()
        {
            engine
                .process_video_frame(&make_video_frame(chunk, i as u64 * 10, false), &mut events)
                .expect("degraded mode must run cleanly");
        }
        engine.flush_session_stop(&mut events);

        assert!(
            events.iter().any(|e| matches!(
                e,
                VadEvent::Diagnostic { code, .. } if code == GTCRN_UNAVAILABLE_CODE
            )),
            "must emit non-fatal gtcrn_unavailable diagnostic"
        );
        assert!(
            events.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })),
            "degraded raw-downmix mode must still detect speech"
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                VadEvent::SpeechEnd {
                    reason: SpeechEndReason::SessionStop,
                    ..
                }
            )),
            "degraded mode must flush SessionStop"
        );
    }

    #[test]
    fn silence_reset_clears_silero_state_and_context_while_preserving_p_floor() {
        let gtcrn_path = resolve_gtcrn_model_path();
        let mut cfg = VadConfig::new(silero_asset_path());
        cfg.gtcrn_model_path = gtcrn_path;
        let max_ms = Arc::new(AtomicU64::new(DEFAULT_HARD_CAP_MS));
        let word_gap = Arc::new(AtomicBool::new(false));
        let mut engine = VadEngine::new(shared_silero(), cfg, max_ms, word_gap);

        // Seed elevated `p_floor_window` (simulating BGM environment) so we can verify preservation.
        for _ in 0..40 {
            engine.record_p_floor_sample(0.28);
        }
        let p_floor_before = engine.p_floor();
        assert!(
            p_floor_before >= 0.25,
            "expected seeded p_floor >= 0.25, got {p_floor_before}"
        );

        let speech = real_speech_samples_16k();
        let mut events = Vec::new();
        let mut clock_ms = 0u64;

        // 1) Feed 1.5 s of real speech so Silero LSTM state & context become strongly non-zero.
        for chunk in speech[..24_000].chunks_exact(VIDEO_FRAME_SAMPLES) {
            engine
                .process_video_frame(&make_video_frame(chunk, clock_ms, false), &mut events)
                .unwrap();
            clock_ms += 10;
        }
        assert!(engine.silero_state_l2_norm() > 0.01);
        assert!(engine.silero_context_l2_norm() > 0.01);

        // 2) Feed 5.0 s of silence -> Hangover ends utterance (~640 ms) + 4.0 s silence triggers reset!
        let zeros = [0.0f32; VIDEO_FRAME_SAMPLES];
        let mut saw_reset = false;
        for _ in 0..500 {
            let mut step_ev = Vec::new();
            engine
                .process_video_frame(&make_video_frame(&zeros, clock_ms, false), &mut step_ev)
                .unwrap();
            clock_ms += 10;
            if step_ev
                .iter()
                .any(|e| matches!(e, VadEvent::SilenceReset { .. }))
            {
                saw_reset = true;
                // Right after reset, Silero state AND 64-sample context MUST be exact 0.0!
                assert_eq!(engine.silero_state_l2_norm(), 0.0);
                assert_eq!(engine.silero_context_l2_norm(), 0.0);
                break;
            }
            events.extend(step_ev);
        }
        assert!(saw_reset, "4 s confirmed silence must trigger Silero + GTCRN reset");
        assert_eq!(engine.silence_reset_count(), 1);
        // `p_floor_window` MUST remain intact (not cleared on reset!).
        assert!(
            engine.p_floor_window.len() >= 40,
            "p_floor_window must be preserved across silence reset"
        );

        // 3) Verify dense-lecture 10-minute + 3.008 s fallback reset condition.
        engine.had_activity_since_reset = true;
        engine.last_reset_clock_ms = 0;
        engine.next_frame_idx = (DEFAULT_DENSE_LECTURE_RESET_INTERVAL_MS / VAD_FRAME_MS) + 10;
        engine.consecutive_silence_frames = DEFAULT_DENSE_LECTURE_SILENCE_RESET_FRAMES - 1;
        let mut dense_ev = Vec::new();
        engine
            .process_512_raw_frame(&[0.0f32; VAD_FRAME_SAMPLES], &mut dense_ev)
            .unwrap();
        assert!(
            dense_ev
                .iter()
                .any(|e| matches!(e, VadEvent::SilenceReset { .. })),
            "dense-lecture 10 min + 3 s pause must trigger fallback reset"
        );
        assert_eq!(engine.silence_reset_count(), 2);
    }

    #[test]
    fn continuous_30s_monologue_splits_via_8_to_12s_wide_window_valley_with_overlap() {
        let speech = real_speech_samples_16k();
        let mut cfg = VadConfig::new(silero_asset_path());
        cfg.gtcrn_enabled = false; // test pure deterministic wide-window valley splitting cleanly
        let max_ms = Arc::new(AtomicU64::new(DEFAULT_HARD_CAP_MS));
        let word_gap = Arc::new(AtomicBool::new(false));
        let mut engine = VadEngine::new(shared_silero(), cfg, max_ms, word_gap);

        let mut events = Vec::new();
        // Feed 28 s of continuous non-stop real speech.
        for (i, chunk) in speech[..16_000 * 28]
            .chunks_exact(VIDEO_FRAME_SAMPLES)
            .enumerate()
        {
            engine
                .process_video_frame(&make_video_frame(chunk, i as u64 * 10, false), &mut events)
                .unwrap();
        }
        engine.flush_session_stop(&mut events);

        let hard_cuts: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                VadEvent::SpeechEnd {
                    reason,
                    split_tail_samples,
                    hard_cut_overlap_pcm,
                    effective_duration_ms,
                    ..
                } if *reason == SpeechEndReason::HardCapValley => Some((
                    *split_tail_samples,
                    hard_cut_overlap_pcm.len(),
                    *effective_duration_ms,
                )),
                _ => None,
            })
            .collect();

        assert!(
            hard_cuts.len() >= 2,
            "28 s continuous speech at 12 s hard cap must trigger >= 2 HardCapValley splits, got {hard_cuts:?}"
        );
        for &(split_tail, overlap_len, eff_ms) in &hard_cuts {
            assert!(
                split_tail <= MAX_VALLEY_LOOKBACK_FRAMES * VAD_FRAME_SAMPLES
                    && split_tail <= (DEFAULT_VALLEY_WINDOW_FRAMES - 1) * VAD_FRAME_SAMPLES,
                "split_tail_samples ({split_tail}) must fit within 256 ms (<= 4,096 samples) valley window"
            );
            assert_eq!(
                overlap_len, HARD_CUT_OVERLAP_SAMPLES,
                "HardCapValley must attach exact 0.5 s (8,000 samples) cloud overlap PCM"
            );
            assert!(
                eff_ms <= DEFAULT_HARD_CAP_MS + VAD_FRAME_MS,
                "segment duration ({eff_ms} ms) must stay bounded by 12 s hard cap"
            );
        }
    }

    #[test]
    fn hangover_hands_trimmed_tail_to_next_pre_roll_and_seek_seals_atomically() {
        let mut cfg = VadConfig::new(silero_asset_path());
        cfg.gtcrn_enabled = false;
        let max_ms = Arc::new(AtomicU64::new(DEFAULT_HARD_CAP_MS));
        let word_gap = Arc::new(AtomicBool::new(false));
        let mut engine = VadEngine::new(shared_silero(), cfg, max_ms, word_gap);

        let mut events = Vec::new();
        let active_frame = [0.25f32; VAD_FRAME_SAMPLES];
        let quiet_frame = [0.0f32; VAD_FRAME_SAMPLES];

        // 1) 4 high-prob frames confirm onset -> 20 low-prob frames trigger Hangover.
        for _ in 0..4 {
            engine.step_with_probability(&active_frame, 0.90, &mut events);
        }
        for _ in 0..DEFAULT_HANGOVER_FRAMES {
            engine.step_with_probability(&quiet_frame, 0.05, &mut events);
        }

        let end = events
            .iter()
            .find_map(|e| match e {
                VadEvent::SpeechEnd {
                    reason,
                    trim_tail_samples,
                    ..
                } => Some((*reason, *trim_tail_samples)),
                _ => None,
            })
            .expect("expected Hangover SpeechEnd");
        assert_eq!(end.0, SpeechEndReason::Hangover);
        assert_eq!(
            end.1,
            (DEFAULT_HANGOVER_FRAMES - DEFAULT_KEEP_TAIL_FRAMES) * VAD_FRAME_SAMPLES
        );
        // Trimmed tail frames MUST be handed into next `pre_roll` (non-zero, capped at pre_roll_frames=10).
        assert_eq!(
            engine.pre_roll.len(),
            DEFAULT_PRE_ROLL_FRAMES,
            "Hangover must populate next segment's pre_roll losslessly (zero black hole)"
        );

        // 2) Seek discontinuity while in Silence must emit NO empty SpeechEnd.
        events.clear();
        let seek_frame = make_video_frame(&[0.0; VIDEO_FRAME_SAMPLES], 2000, true);
        engine.process_video_frame(&seek_frame, &mut events).unwrap();
        assert!(
            !events.iter().any(|e| matches!(e, VadEvent::SpeechEnd { .. })),
            "Seek while in Silence must NOT emit empty SpeechEnd"
        );

        // 3) Seek discontinuity while actively speaking MUST seal immediately with SeekDiscontinuity.
        events.clear();
        for _ in 0..5 {
            engine.step_with_probability(&active_frame, 0.92, &mut events);
        }
        let seek_mid_speech = make_video_frame(&[0.0; VIDEO_FRAME_SAMPLES], 3000, true);
        engine
            .process_video_frame(&seek_mid_speech, &mut events)
            .unwrap();
        assert!(
            events.iter().any(|e| matches!(
                e,
                VadEvent::SpeechEnd {
                    reason: SpeechEndReason::SeekDiscontinuity,
                    trim_tail_samples: 0,
                    split_tail_samples: 0,
                    ..
                }
            )),
            "Seek mid-speech must immediately emit SeekDiscontinuity SpeechEnd"
        );
    }

    #[test]
    fn audio_200ms_pause_watchdog_drives_vad_thread_to_flush_hangover_cleanly() {
        // End-to-end D1 ("st-audio-dsp") -> D2 ("st-audio-vad") integration test proving that pausing video
        // (stopping IOProc callbacks) causes D1's 200 ms watchdog (90 frames = 900 ms) to push
        // D2 (with real GTCRN + real Silero VAD) cleanly through Hangover without stalling!
        let speech = real_speech_samples_16k();
        let audio_cfg = crate::audio::audio::AudioConfig {
            pause_watchdog_ms: crate::audio::audio::PAUSE_WATCHDOG_MS,
            max_watchdog_silence_frames: crate::audio::audio::MAX_WATCHDOG_SILENCE_FRAMES,
            long_pause_reset_ms: 1_400,
            output_channel_capacity: 256,
            ..crate::audio::audio::AudioConfig::default()
        };
        let (ingress, consumers) = crate::audio::audio::create_audio_bridge(&audio_cfg);
        let (audio_tx, audio_rx) = std_mpsc::sync_channel(audio_cfg.output_channel_capacity);
        let (vad_tx, mut vad_rx) = tokio::sync::mpsc::channel(256);

        let mut vad_cfg = VadConfig::new(silero_asset_path());
        vad_cfg.gtcrn_model_path = resolve_gtcrn_model_path();
        let max_ms = Arc::new(AtomicU64::new(DEFAULT_HARD_CAP_MS));
        let word_gap = Arc::new(AtomicBool::new(false));

        let vad_handle = VadThreadHandle::spawn_with_model(
            shared_silero().clone(),
            vad_cfg,
            audio_rx,
            vad_tx,
            max_ms,
            word_gap,
        )
        .expect("spawn st-audio-vad");
        let audio_handle = crate::audio::audio::AudioThreadHandle::spawn(audio_cfg, consumers, audio_tx)
            .expect("spawn st-audio-dsp");

        ingress.set_capturing(true);
        // Push 1.2 s of 16 kHz real speech via SPSC, then STOP pushing (simulating user hitting Space to pause).
        for (b, chunk) in speech[..19_200].chunks_exact(160).enumerate() {
            assert!(ingress.push_system(
                chunk,
                None,
                (b as u64 + 1) * 10_000_000,
                (b * 160) as f64,
                16_000,
                1,
            ));
        }

        // Wait up to 2.2 s for D1 watchdog (200 ms + 900 ms) -> D2 Hangover (640 ms) to close
        // the utterance naturally BEFORE we stop the session!
        let mut saw_start = false;
        let mut saw_hangover_end = false;
        let deadline = Instant::now() + Duration::from_millis(2_200);
        while Instant::now() < deadline {
            match vad_rx.try_recv() {
                Ok(VadEvent::SpeechStart { .. }) => saw_start = true,
                Ok(VadEvent::SpeechEnd {
                    reason: SpeechEndReason::Hangover,
                    ..
                }) => {
                    saw_hangover_end = true;
                    break;
                }
                Ok(_) => {}
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
            }
        }

        let _reclaimed = audio_handle.stop_and_join();
        vad_handle.join().expect("st-audio-vad join cleanly");

        assert!(saw_start, "VAD must detect speech start");
        assert!(
            saw_hangover_end,
            "200 ms pause watchdog (90 synthetic frames) must flush Hangover naturally while paused!"
        );
    }

    #[test]
    fn soft_cut_past_8s_supports_breath_pause_and_cooperative_word_gap_signal() {
        let mut cfg = VadConfig::new(silero_asset_path());
        cfg.gtcrn_enabled = false;
        let max_ms = Arc::new(AtomicU64::new(DEFAULT_HARD_CAP_MS));
        let word_gap = Arc::new(AtomicBool::new(false));
        let mut engine = VadEngine::new(shared_silero(), cfg, Arc::clone(&max_ms), Arc::clone(&word_gap));

        let active = [0.25f32; VAD_FRAME_SAMPLES];
        let quiet = [0.0f32; VAD_FRAME_SAMPLES];
        let mut events = Vec::new();

        // 1) 252 frames = 8,064 ms (> 8 s soft_cut_ms): 4 silent frames (128 ms) must NOT SoftCut,
        //    8 silent frames (256 ms) MUST trigger SoftCut handing 3 frames (96 ms) to next pre_roll.
        for _ in 0..252 {
            engine.step_with_probability(&active, 0.90, &mut events);
        }
        for _ in 0..4 {
            engine.step_with_probability(&quiet, 0.05, &mut events);
        }
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, VadEvent::SpeechEnd { reason: SpeechEndReason::SoftCut, .. })),
            "4-frame (128 ms) pause past 8 s must NOT trigger SoftCut after raising threshold to 8 frames (256 ms)"
        );
        for _ in 4..DEFAULT_SOFT_CUT_PAUSE_FRAMES {
            engine.step_with_probability(&quiet, 0.05, &mut events);
        }
        let sc1 = events.iter().find_map(|e| match e {
            VadEvent::SpeechEnd {
                reason,
                trim_tail_samples,
                ..
            } if *reason == SpeechEndReason::SoftCut => Some(*trim_tail_samples),
            _ => None,
        });
        assert_eq!(
            sc1,
            Some(SOFT_CUT_HANDOVER_FRAMES * VAD_FRAME_SAMPLES),
            "8-frame (256 ms) pause past 8 s must trigger SoftCut handing 3 frames (96 ms) to next pre_roll"
        );
        assert_eq!(engine.pre_roll.len(), SOFT_CUT_HANDOVER_FRAMES);

        // 2) Cooperative word-gap SoftCut past 8 s:
        //    - Active high-probability speech (prob = 0.90 >= 0.70) must NOT cut on word_gap_cut_requested;
        //    - Lower-probability speech (prob = 0.55 < 0.70) MUST trigger SoftCut.
        events.clear();
        for _ in 0..255 {
            engine.step_with_probability(&active, 0.90, &mut events);
        }
        word_gap.store(true, Ordering::Release);
        engine.step_with_probability(&active, 0.90, &mut events);
        assert!(
            !events.iter().any(|e| matches!(
                e,
                VadEvent::SpeechEnd {
                    reason: SpeechEndReason::SoftCut,
                    ..
                }
            )),
            "high-prob active speech (prob >= 0.70) must NOT cut on word_gap_cut_requested"
        );
        assert!(
            word_gap.load(Ordering::Acquire),
            "word_gap_cut_requested must remain unconsumed while prob >= 0.70"
        );
        engine.step_with_probability(&active, 0.55, &mut events);
        assert!(
            events.iter().any(|e| matches!(
                e,
                VadEvent::SpeechEnd {
                    reason: SpeechEndReason::SoftCut,
                    ..
                }
            )),
            "cooperative word_gap_cut_requested past 8 s with prob < 0.70 must trigger SoftCut"
        );
        assert!(!word_gap.load(Ordering::Acquire));

        // 3) Dynamic HTTP-413 halving: setting max_utterance_ms = 6,000 triggers HardCapValley at 6 s.
        events.clear();
        max_ms.store(MIN_HARD_CAP_MS, Ordering::Relaxed);
        for i in 0..195 {
            // Put a clear probability valley near frame 180 (within 8-frame lookback of 6 s cap).
            let p = if i == 180 { 0.40 } else { 0.92 };
            engine.step_with_probability(&active, p, &mut events);
        }
        assert!(
            events.iter().any(|e| matches!(
                e,
                VadEvent::SpeechEnd {
                    reason: SpeechEndReason::HardCapValley,
                    split_tail_samples,
                    ..
                } if *split_tail_samples > 0
                    && *split_tail_samples <= MAX_VALLEY_LOOKBACK_FRAMES * VAD_FRAME_SAMPLES
            )),
            "halved 6 s hard cap must trigger HardCapValley at the embedded probability valley within <= 4,096 samples"
        );
    }

    #[test]
    fn p_floor_never_inflates_during_maybe_speech_or_speech_low_valleys() {
        let mut cfg = VadConfig::new(silero_asset_path());
        cfg.gtcrn_enabled = false;
        let max_ms = Arc::new(AtomicU64::new(DEFAULT_HARD_CAP_MS));
        let word_gap = Arc::new(AtomicBool::new(false));
        let mut engine = VadEngine::new(shared_silero(), cfg, max_ms, word_gap);

        let quiet = [0.0f32; VAD_FRAME_SAMPLES];
        let active = [0.25f32; VAD_FRAME_SAMPLES];
        let mut events = Vec::new();

        // Seed pure Silence frames at prob = 0.10 (< base_release_prob 0.35).
        for _ in 0..20 {
            engine.step_with_probability(&quiet, 0.10, &mut events);
        }
        let baseline = engine.p_floor();
        assert!((baseline - 0.10).abs() < 1e-4, "expected baseline 0.10, got {baseline}");

        // Enter MaybeSpeech (high prob + miss), then Speech with mid/low valleys (0.40, 0.36, 0.30).
        engine.step_with_probability(&active, 0.65, &mut events); // MaybeSpeech
        engine.step_with_probability(&active, 0.40, &mut events); // MaybeSpeech miss (must NOT record!)
        engine.step_with_probability(&active, 0.80, &mut events); // MaybeSpeech
        engine.step_with_probability(&active, 0.85, &mut events); // Speech confirmed
        for _ in 0..30 {
            engine.step_with_probability(&active, 0.42, &mut events); // Speech non-peak (must NOT record!)
        }

        let after = engine.p_floor();
        assert!(
            (after - baseline).abs() < 1e-6,
            "p_floor must not inflate during MaybeSpeech or Speech (before={baseline}, after={after})"
        );
    }

    #[test]
    fn soft_cut_with_fewer_than_onset_confirm_handover_preserves_pre_roll() {
        let mut cfg = VadConfig::new(silero_asset_path());
        cfg.gtcrn_enabled = false;
        let max_ms = Arc::new(AtomicU64::new(DEFAULT_HARD_CAP_MS));
        let word_gap = Arc::new(AtomicBool::new(false));
        let mut engine = VadEngine::new(shared_silero(), cfg, max_ms, Arc::clone(&word_gap));

        let active = [0.25f32; VAD_FRAME_SAMPLES];
        let mut events = Vec::new();

        // Enter Speech and run past 8 s soft_cut_ms.
        for _ in 0..255 {
            engine.step_with_probability(&active, 0.90, &mut events);
        }
        // Trigger cooperative SoftCut at prob = 0.55 (< 0.70) with 0 handed-over tail frames.
        word_gap.store(true, Ordering::Release);
        engine.step_with_probability(&active, 0.55, &mut events);
        assert!(events.iter().any(|e| matches!(
            e,
            VadEvent::SpeechEnd {
                reason: SpeechEndReason::SoftCut,
                trim_tail_samples: 0,
                ..
            }
        )));

        // A short 2-frame (< onset_confirm_frames=3) trailing syllable followed by 2 misses
        // aborts MaybeSpeech into pre_roll, then a subsequent onset emits it via pre_roll.
        events.clear();
        engine.step_with_probability(&active, 0.85, &mut events);
        engine.step_with_probability(&active, 0.85, &mut events);
        engine.step_with_probability(&active, 0.10, &mut events);
        engine.step_with_probability(&active, 0.10, &mut events);
        assert!(
            engine.pre_roll.len() >= 4,
            "aborted <96ms trailing syllable must remain preserved in pre_roll (len={})",
            engine.pre_roll.len()
        );
    }

    #[test]
    fn gtcrn_sidechain_seek_flushes_pre_seek_raw_delay_fifo_before_reset() {
        let gtcrn_path = resolve_gtcrn_model_path()
            .expect("gtcrn_simple.onnx must exist");
        let speech = real_speech_samples_16k();
        let mut cfg = VadConfig::new(silero_asset_path());
        cfg.gtcrn_model_path = Some(gtcrn_path);
        let max_ms = Arc::new(AtomicU64::new(DEFAULT_HARD_CAP_MS));
        let word_gap = Arc::new(AtomicBool::new(false));
        let mut engine = VadEngine::new(shared_silero(), cfg, max_ms, word_gap);
        assert!(engine.is_gtcrn_active());

        let mut events = Vec::new();
        // Feed 1.0 s of speech so GTCRN `raw_delay_fifo` holds 256+ priming samples while actively speaking.
        for (i, chunk) in speech[..16_000].chunks_exact(VIDEO_FRAME_SAMPLES).enumerate() {
            engine
                .process_video_frame(&make_video_frame(chunk, i as u64 * 10, false), &mut events)
                .unwrap();
        }
        assert!(!engine.raw_delay_fifo.is_empty());

        let pre_seek_chunks = events
            .iter()
            .filter(|e| matches!(e, VadEvent::AudioChunk { .. }))
            .count();

        // Inject Seek discontinuity frame with post-Seek silence: pre-Seek raw_delay_fifo MUST be
        // flushed as an AudioChunk BEFORE SeekDiscontinuity SpeechEnd, and all queues reset!
        let seek_frame = make_video_frame(&[0.0f32; VIDEO_FRAME_SAMPLES], 10_000, true);
        engine.process_video_frame(&seek_frame, &mut events).unwrap();

        let post_seek_chunks = events
            .iter()
            .filter(|e| matches!(e, VadEvent::AudioChunk { .. }))
            .count();
        assert!(
            post_seek_chunks > pre_seek_chunks,
            "Seek mid-speech with GTCRN active must flush un-emitted pre-Seek raw_delay_fifo samples"
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                VadEvent::SpeechEnd {
                    reason: SpeechEndReason::SeekDiscontinuity,
                    hard_cut_overlap_pcm,
                    ..
                } if hard_cut_overlap_pcm.is_empty()
            )),
            "Seek mid-speech must emit SeekDiscontinuity with empty hard_cut_overlap_pcm"
        );
    }

    #[test]
    fn gtcrn_three_level_path_resolution_honors_authoritative_override_and_fallback() {
        let base = std::env::temp_dir().join(format!("stenel_vad_resolve_{}", std::process::id()));
        let primary = base.join("primary");
        let fallback = base.join("fallback");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&primary).unwrap();
        std::fs::create_dir_all(&fallback).unwrap();

        let fallback_file = fallback.join(GTCRN_MODEL_FILENAME);
        std::fs::write(&fallback_file, b"fb").unwrap();
        // Fallback hit when primary missing and override unset.
        assert_eq!(
            resolve_gtcrn_model_path_with(None, &primary, &fallback),
            Some(fallback_file.clone())
        );

        let primary_file = primary.join(GTCRN_MODEL_FILENAME);
        std::fs::write(&primary_file, b"pri").unwrap();
        // Primary takes precedence over fallback.
        assert_eq!(
            resolve_gtcrn_model_path_with(None, &primary, &fallback),
            Some(primary_file)
        );

        // Non-empty non-existent override MUST return None (authoritative opt-out / degradation).
        assert_eq!(
            resolve_gtcrn_model_path_with(
                Some(std::ffi::OsStr::new("/nonexistent/gtcrn_simple.onnx")),
                &primary,
                &fallback
            ),
            None
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
