//! Shared dedicated OS-thread (`"st-local-asr"`) streaming local ASR engine backed by
//! statically linked `sherpa-onnx` v2.0.3 (`sherpa-onnx-streaming-paraformer-trilingual-zh-cantonese-en`
//! INT8, 4 CPU threads, 1000 ms tail zero-padding, parameterized per-session stream lag, on-demand
//! load, cross-mode/cross-session hot reuse with canonical model-dir verification, and
//! generation-guarded idle auto-unload).
//!
//! Architectural invariants:
//! - **Static thread confinement (`!Send + !Sync`)**: every `SherpaOnnx*` C FFI call and opaque
//!   handle lives exclusively on `"st-local-asr"`.
//! - **Strict LIFO destruction**: `OnlineResultGuard` -> `OnlineStreamGuard` -> `OnlineRecognizerGuard`.
//! - **Parameterized stream lag (ADV-09)**:
//!   - `mic` mode passes `MIC_LOCAL_ASR_STREAM_LAG_SAMPLES = 4_096` (256 ms = 8 x 32 ms VAD frames,
//!     matching the mic VAD `HardCapValley` `MAX_VALLEY_LOOKBACK_FRAMES = 8` lookback);
//!   - `audio` mode passes `AUDIO_LOCAL_ASR_STREAM_LAG_SAMPLES = 4_096` (256 ms, matching v2 VAD
//!     `HardCapValley` 8-frame lookback).
//! - **`MaybeSilence` hold buffering**: [`LocalAsrInput::SetSilenceHold`] pauses incremental feeding
//!   into the streaming recognizer so 100% of the VAD-trimmed trailing noise can be withdrawn from
//!   `pending_f32` on `SpeechEnd` before the 1,000 ms zero-padding flush.
//! - **Canonical directory check before hot reuse (ADV-09)**: when `loaded_canonical_dir == resolved_canonical_dir`,
//!   the loaded 227 MiB INT8 `OnlineRecognizer` is reused across `mic` <-> `audio` switches at 0 ms;
//!   if `models_dir` changes, the old recognizer is dropped first before loading the new weights.
//! - **Long-session ORT Arena guard (V2-ADV-18)**: only when `active_stream.is_none()` during a
//!   confirmed silence maintenance gap, inspects macOS Mach `TASK_VM_INFO.phys_footprint` and
//!   rebuilds `OnlineRecognizer` + `malloc_zone_pressure_relief` if memory exceeds 650 MiB.

use std::ffi::{CStr, CString, c_float};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use thiserror::Error;
use tokio::sync::mpsc as tokio_mpsc;

use crate::credentials::{
    ModelAssetPaths, PARAFORMER_FILE_DECODER, PARAFORMER_FILE_ENCODER, PARAFORMER_FILE_TOKENS,
    PARAFORMER_MODEL_SUBDIR,
};

// ============================================================================
// Public Constants
// ============================================================================

/// Required audio sample rate for local streaming Paraformer (Hz).
pub const LOCAL_ASR_SAMPLE_RATE: i32 = 16_000;

/// Fbank feature dimension expected by streaming Paraformer.
pub const LOCAL_ASR_FEATURE_DIM: i32 = 80;

/// Streaming push chunk size in 16 kHz samples: 160 ms = 2,560 samples (5 x 32 ms VAD frames).
pub const LOCAL_ASR_PUSH_CHUNK_SAMPLES: usize = 2_560;

/// Mic-mode streaming lag buffer: 256 ms = 4,096 samples (8 x 32 ms VAD frames, aligned with the
/// mic VAD `HardCapValley` `MAX_VALLEY_LOOKBACK_FRAMES = 8` / `4,096`-sample valley window).
pub const MIC_LOCAL_ASR_STREAM_LAG_SAMPLES: usize = 4_096;

/// Audio-mode streaming lag buffer: 256 ms = 4,096 samples (8 x 32 ms VAD frames, v2 alignment).
pub const AUDIO_LOCAL_ASR_STREAM_LAG_SAMPLES: usize = 4_096;

/// Default streaming lag buffer (audio-safe 4,096 samples).
pub const LOCAL_ASR_STREAM_LAG_SAMPLES: usize = AUDIO_LOCAL_ASR_STREAM_LAG_SAMPLES;

/// Tail zero-padding appended on `SpeechEnd` before `InputFinished`: 1000 ms = 16,000 samples.
pub const LOCAL_ASR_TAIL_ZERO_PAD_SAMPLES: usize = 16_000;

/// Bounded per-session audio input channel capacity (512 x 32 ms ~= 16.4 s, <= 512 KB).
pub const LOCAL_ASR_INPUT_QUEUE_CAPACITY: usize = 512;

/// Bounded per-session output event channel capacity.
pub const LOCAL_ASR_EVENT_QUEUE_CAPACITY: usize = 128;

/// Default idle unload timeout after a session stops (60 s).
pub const LOCAL_ASR_IDLE_UNLOAD_SECS: u64 = 60;

/// Default ONNX Runtime CPU thread count (within 2..=4 hardware budget).
pub const LOCAL_ASR_NUM_THREADS: i32 = 4;

/// Minimum allowed CPU thread count.
pub const LOCAL_ASR_MIN_THREADS: i32 = 2;

/// Maximum allowed CPU thread count.
pub const LOCAL_ASR_MAX_THREADS: i32 = 4;

/// Default macOS `phys_footprint` ceiling (650 MiB) for silence-gap ORT Arena rebuild (V2-ADV-18).
pub const DEFAULT_ARENA_REBUILD_THRESHOLD_BYTES: u64 = 650 * 1024 * 1024;

/// Default model subdirectory under external models root.
pub const DEFAULT_LOCAL_MODEL_SUBDIR: &str = PARAFORMER_MODEL_SUBDIR;

/// Required INT8 filenames.
pub const MODEL_FILE_ENCODER: &str = PARAFORMER_FILE_ENCODER;
pub const MODEL_FILE_DECODER: &str = PARAFORMER_FILE_DECODER;
pub const MODEL_FILE_TOKENS: &str = PARAFORMER_FILE_TOKENS;

/// Return the statically linked `sherpa-onnx` version string.
pub fn sherpa_onnx_version() -> String {
    // SAFETY: `SherpaOnnxGetVersionStr` returns a static NUL-terminated C string.
    unsafe {
        let ptr = ffi::SherpaOnnxGetVersionStr();
        if ptr.is_null() {
            String::new()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

fn missing_required_files(dir: &Path) -> Vec<String> {
    let mut missing = Vec::new();
    for name in [MODEL_FILE_ENCODER, MODEL_FILE_DECODER, MODEL_FILE_TOKENS] {
        let path = dir.join(name);
        let ok = std::fs::metadata(&path)
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false);
        if !ok {
            missing.push(name.to_owned());
        }
    }
    missing
}

fn resolve_dir_or_subdir(base: &Path) -> Result<ValidatedModelFiles, LocalAsrError> {
    let direct_missing = missing_required_files(base);
    if direct_missing.is_empty() {
        return build_validated_files(base);
    }

    let nested_dir = base.join(DEFAULT_LOCAL_MODEL_SUBDIR);
    let nested_missing = missing_required_files(&nested_dir);
    if nested_missing.is_empty() {
        return build_validated_files(&nested_dir);
    }

    if nested_dir.is_dir() {
        Err(LocalAsrError::ModelNotFound {
            model_dir: nested_dir,
            missing_files: nested_missing,
        })
    } else {
        Err(LocalAsrError::ModelNotFound {
            model_dir: base.to_path_buf(),
            missing_files: direct_missing,
        })
    }
}

/// Resolve the Paraformer INT8 model directory via [`ModelAssetPaths::resolve`].
pub fn resolve_local_model_dir(
    explicit_models_dir: Option<&Path>,
    executable_path: Option<&Path>,
) -> Option<PathBuf> {
    ModelAssetPaths::resolve(explicit_models_dir, executable_path).paraformer_dir
}

// ============================================================================
// Public Errors, Configuration, Session Params, Events & Metrics
// ============================================================================

/// Errors returned by local streaming ASR validation, initialization, or lifecycle management.
#[derive(Debug, Error)]
pub enum LocalAsrError {
    /// Required local model files are missing or empty; callers may fall back to cloud-only ASR.
    #[error(
        "local ASR model files not found under {model_dir} (missing or empty: {})",
        missing_files.join(", ")
    )]
    ModelNotFound {
        model_dir: PathBuf,
        missing_files: Vec<String>,
    },
    /// Model path contains an interior NUL byte and cannot cross C FFI.
    #[error("local ASR model path contains interior NUL byte: {path}")]
    InvalidModelPath { path: PathBuf },
    /// Underlying `sherpa-onnx` recognizer creation returned NULL.
    #[error("failed to initialize local sherpa-onnx recognizer at {model_dir}: {reason}")]
    RecognizerInitFailed { model_dir: PathBuf, reason: String },
    /// Failed to spawn the dedicated `"st-local-asr"` OS worker thread.
    #[error("failed to spawn dedicated local ASR OS thread: {0}")]
    ThreadSpawn(#[from] std::io::Error),
    /// The `LocalAsrManager` has already been shut down.
    #[error("local ASR manager has been shut down")]
    ManagerShutdown,
}

/// Error returned when sending a [`LocalAsrInput`] into a closed session channel.
#[derive(Debug, Error)]
#[error("local ASR session input channel is closed")]
pub struct LocalAsrSendError(pub LocalAsrInput);

/// Error returned by non-blocking [`LocalAsrInputSender::try_send`].
#[derive(Debug, Error)]
pub enum LocalAsrTrySendError {
    #[error("local ASR session input channel is full")]
    Full(LocalAsrInput),
    #[error("local ASR session input channel is closed")]
    Closed(LocalAsrInput),
}

/// Validated paths to the three required Paraformer INT8 files, keyed by canonical directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedModelFiles {
    pub canonical_dir: PathBuf,
    pub resolved_dir: PathBuf,
    pub encoder_path: PathBuf,
    pub decoder_path: PathBuf,
    pub tokens_path: PathBuf,
}

/// Per-session parameters allowing `mic` (4,096 lag) and `audio` (4,096 lag) to share one
/// `LocalAsrManager` and verify `model_dir` consistency before hot reuse (ADV-09).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalAsrSessionParams {
    /// Trailing 16 kHz samples retained unfed in `pending_f32` (`4_096` for both mic and audio).
    pub stream_lag_samples: usize,
    /// Optional explicit Paraformer directory or unified models root for this session.
    pub model_dir: Option<PathBuf>,
}

impl LocalAsrSessionParams {
    pub fn mic(model_dir: Option<PathBuf>) -> Self {
        Self {
            stream_lag_samples: MIC_LOCAL_ASR_STREAM_LAG_SAMPLES,
            model_dir,
        }
    }

    pub fn audio(model_dir: Option<PathBuf>) -> Self {
        Self {
            stream_lag_samples: AUDIO_LOCAL_ASR_STREAM_LAG_SAMPLES,
            model_dir,
        }
    }
}

/// Configuration for [`LocalAsrManager`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalAsrConfig {
    /// Optional explicit model directory (or root containing `DEFAULT_LOCAL_MODEL_SUBDIR`).
    pub model_dir: Option<PathBuf>,
    /// Optional canonical executable path for bundle fallback resolution.
    pub executable_path: Option<PathBuf>,
    /// ONNX Runtime CPU thread count (clamped strictly within `2..=4`; default `4`).
    pub num_threads: i32,
    /// Minimum accumulated 16 kHz samples before feeding & decoding an incremental chunk (`2_560`).
    pub push_chunk_samples: usize,
    /// Default trailing 16 kHz sample lag when not overridden by [`LocalAsrSessionParams`].
    pub stream_lag_samples: usize,
    /// Trailing zero-padding appended on `SpeechEnd` before `InputFinished` (`16_000`).
    pub tail_zero_pad_samples: usize,
    /// Idle window after a session ends before destroying the loaded recognizer (default `60 s`).
    pub idle_unload_timeout: Duration,
    /// Bounded per-session audio input channel capacity (default `512`).
    pub input_queue_capacity: usize,
    /// Process `phys_footprint` threshold (bytes) triggering a silence-gap recognizer rebuild (`650 MiB`).
    pub arena_rebuild_threshold_bytes: u64,
}

impl Default for LocalAsrConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            executable_path: None,
            num_threads: LOCAL_ASR_NUM_THREADS,
            push_chunk_samples: LOCAL_ASR_PUSH_CHUNK_SAMPLES,
            stream_lag_samples: LOCAL_ASR_STREAM_LAG_SAMPLES,
            tail_zero_pad_samples: LOCAL_ASR_TAIL_ZERO_PAD_SAMPLES,
            idle_unload_timeout: Duration::from_secs(LOCAL_ASR_IDLE_UNLOAD_SECS),
            input_queue_capacity: LOCAL_ASR_INPUT_QUEUE_CAPACITY,
            arena_rebuild_threshold_bytes: DEFAULT_ARENA_REBUILD_THRESHOLD_BYTES,
        }
    }
}

impl LocalAsrConfig {
    /// Construct a configuration pinned strictly to an explicit model directory.
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: Some(model_dir.into()),
            ..Self::default()
        }
    }

    pub fn auto_resolve() -> Self {
        Self::default()
    }

    pub fn effective_num_threads(&self) -> i32 {
        self.num_threads
            .clamp(LOCAL_ASR_MIN_THREADS, LOCAL_ASR_MAX_THREADS)
    }

    pub fn effective_push_chunk_samples(&self) -> usize {
        self.push_chunk_samples.max(1)
    }

    pub fn effective_input_queue_capacity(&self) -> usize {
        self.input_queue_capacity.max(1)
    }

    /// Synchronously validate required model files for an optional per-session `override_dir`.
    pub fn validate_files_for(
        &self,
        override_dir: Option<&Path>,
    ) -> Result<ValidatedModelFiles, LocalAsrError> {
        if let Some(explicit) = override_dir {
            return resolve_dir_or_subdir(explicit);
        }
        if let Some(ref pinned) = self.model_dir {
            return resolve_dir_or_subdir(pinned);
        }

        let assets = ModelAssetPaths::resolve(None, self.executable_path.as_deref());
        if let Some(ref pf_dir) = assets.paraformer_dir {
            return build_validated_files(pf_dir);
        }

        let searched_primary = assets
            .searched_dirs
            .first()
            .cloned()
            .unwrap_or_else(|| PathBuf::from(DEFAULT_LOCAL_MODEL_SUBDIR));
        let candidate = searched_primary.join(DEFAULT_LOCAL_MODEL_SUBDIR);
        Err(LocalAsrError::ModelNotFound {
            missing_files: missing_required_files(&candidate),
            model_dir: candidate,
        })
    }

    pub fn validate_files(&self) -> Result<ValidatedModelFiles, LocalAsrError> {
        self.validate_files_for(None)
    }
}

fn build_validated_files(dir: &Path) -> Result<ValidatedModelFiles, LocalAsrError> {
    let canonical_dir = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let encoder_path = dir.join(MODEL_FILE_ENCODER);
    let decoder_path = dir.join(MODEL_FILE_DECODER);
    let tokens_path = dir.join(MODEL_FILE_TOKENS);

    for path in [&encoder_path, &decoder_path, &tokens_path] {
        path_to_cstring(path)?;
    }

    Ok(ValidatedModelFiles {
        canonical_dir,
        resolved_dir: dir.to_path_buf(),
        encoder_path,
        decoder_path,
        tokens_path,
    })
}

fn path_to_cstring(path: &Path) -> Result<CString, LocalAsrError> {
    CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| LocalAsrError::InvalidModelPath {
        path: path.to_path_buf(),
    })
}

/// Decoupled streaming input events sent from orchestration into a local ASR session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalAsrInput {
    /// Start a new utterance segment. Any `carry_pcm` preserved from a prior `HardCapValley`
    /// `split_tail_samples` cut is automatically prepended to this utterance.
    SpeechStart {
        seg_seq: u64,
        segment_id: String,
        start_ms: u64,
    },
    /// Incremental 16 kHz mono signed-16-bit raw artifact-free PCM speech chunk.
    AudioChunk { pcm_s16le: Vec<i16> },
    /// Finalize the active utterance segment.
    SpeechEnd {
        end_ms: u64,
        trim_tail_samples: usize,
        split_tail_samples: usize,
    },
    /// Explicitly drop any retained `carry_pcm` (e.g., on Seek discontinuity while silent).
    ClearCarry,
    /// V2-ADV-18 maintenance hook sent on confirmed silence reset: inspects `phys_footprint`
    /// only when no `OnlineStream` is active and rebuilds `OnlineRecognizer` if > 650 MiB.
    SilenceMaintenance,
    /// Pause (`true`) or resume (`false`) incremental feeding into the streaming recognizer during
    /// VAD `MaybeSilence`, keeping all tentative trailing frames in `pending_f32` so `SpeechEnd`
    /// can withdraw 100% of trimmed tail noise before finalizing with 1,000 ms zero-padding.
    SetSilenceHold(bool),
}

/// Sequential output events emitted by a local ASR session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalAsrEvent {
    Interim {
        seg_seq: u64,
        segment_id: String,
        revision: u32,
        text: String,
    },
    Final {
        seg_seq: u64,
        segment_id: String,
        start_ms: u64,
        end_ms: u64,
        local_text: String,
        trimmed_pcm: Vec<i16>,
    },
    Warning {
        message: String,
    },
}

/// Lock-free lifecycle statistics snapshot for [`LocalAsrManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalAsrStats {
    pub is_loaded: bool,
    pub generation: u64,
    pub load_count: u64,
    pub unload_count: u64,
    pub hot_reuse_count: u64,
    pub arena_rebuild_count: u64,
}

// ============================================================================
// macOS Mach TASK_VM_INFO phys_footprint Reader (V2-ADV-18)
// ============================================================================

#[cfg(target_os = "macos")]
fn current_phys_footprint_bytes() -> Option<u64> {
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
        std::slice::from_raw_parts(
            buf.as_ptr() as *const u8,
            buf.len() * std::mem::size_of::<u32>(),
        )
    };
    Some(u64::from_ne_bytes(bytes[144..152].try_into().ok()?))
}

#[cfg(not(target_os = "macos"))]
fn current_phys_footprint_bytes() -> Option<u64> {
    None
}

#[cfg(target_os = "macos")]
fn reclaim_freed_malloc_pages() {
    unsafe extern "C" {
        fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
    }
    unsafe {
        let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
    }
}

#[cfg(not(target_os = "macos"))]
fn reclaim_freed_malloc_pages() {}

// ============================================================================
// Private sherpa-onnx v2.0.3 C API FFI & !Send/!Sync RAII Guards
// ============================================================================

mod ffi {
    use std::ffi::{c_char, c_float};

    #[repr(C)]
    pub(super) struct SherpaOnnxOnlineRecognizer {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub(super) struct SherpaOnnxOnlineStream {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(super) struct SherpaOnnxFeatureConfig {
        pub sample_rate: i32,
        pub feature_dim: i32,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(super) struct SherpaOnnxOnlineTransducerModelConfig {
        pub encoder: *const c_char,
        pub decoder: *const c_char,
        pub joiner: *const c_char,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(super) struct SherpaOnnxOnlineParaformerModelConfig {
        pub encoder: *const c_char,
        pub decoder: *const c_char,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(super) struct SherpaOnnxOnlineZipformer2CtcModelConfig {
        pub model: *const c_char,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(super) struct SherpaOnnxOnlineNemoCtcModelConfig {
        pub model: *const c_char,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(super) struct SherpaOnnxOnlineToneCtcModelConfig {
        pub model: *const c_char,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(super) struct SherpaOnnxOnlineModelConfig {
        pub transducer: SherpaOnnxOnlineTransducerModelConfig,
        pub paraformer: SherpaOnnxOnlineParaformerModelConfig,
        pub zipformer2_ctc: SherpaOnnxOnlineZipformer2CtcModelConfig,
        pub tokens: *const c_char,
        pub num_threads: i32,
        pub provider: *const c_char,
        pub debug: i32,
        pub model_type: *const c_char,
        pub modeling_unit: *const c_char,
        pub bpe_vocab: *const c_char,
        pub tokens_buf: *const c_char,
        pub tokens_buf_size: i32,
        pub nemo_ctc: SherpaOnnxOnlineNemoCtcModelConfig,
        pub t_one_ctc: SherpaOnnxOnlineToneCtcModelConfig,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(super) struct SherpaOnnxOnlineCtcFstDecoderConfig {
        pub graph: *const c_char,
        pub max_active: i32,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(super) struct SherpaOnnxHomophoneReplacerConfig {
        pub dict_dir: *const c_char,
        pub lexicon: *const c_char,
        pub rule_fsts: *const c_char,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub(super) struct SherpaOnnxOnlineRecognizerConfig {
        pub feat_config: SherpaOnnxFeatureConfig,
        pub model_config: SherpaOnnxOnlineModelConfig,
        pub decoding_method: *const c_char,
        pub max_active_paths: i32,
        pub enable_endpoint: i32,
        pub rule1_min_trailing_silence: c_float,
        pub rule2_min_trailing_silence: c_float,
        pub rule3_min_utterance_length: c_float,
        pub hotwords_file: *const c_char,
        pub hotwords_score: c_float,
        pub ctc_fst_decoder_config: SherpaOnnxOnlineCtcFstDecoderConfig,
        pub rule_fsts: *const c_char,
        pub rule_fars: *const c_char,
        pub blank_penalty: c_float,
        pub hotwords_buf: *const c_char,
        pub hotwords_buf_size: i32,
        pub hr: SherpaOnnxHomophoneReplacerConfig,
    }

    #[repr(C)]
    pub(super) struct SherpaOnnxOnlineRecognizerResult {
        pub text: *const c_char,
        pub tokens: *const c_char,
        pub tokens_arr: *const *const c_char,
        pub timestamps: *mut c_float,
        pub count: i32,
        pub json: *const c_char,
    }

    #[cfg(target_arch = "aarch64")]
    const _: () = {
        assert!(std::mem::size_of::<SherpaOnnxFeatureConfig>() == 8);
        assert!(std::mem::size_of::<SherpaOnnxOnlineModelConfig>() == 136);
        assert!(std::mem::size_of::<SherpaOnnxOnlineRecognizerConfig>() == 272);
        assert!(std::mem::size_of::<SherpaOnnxOnlineRecognizerResult>() == 48);
    };

    unsafe extern "C" {
        pub(super) fn SherpaOnnxGetVersionStr() -> *const c_char;
        pub(super) fn SherpaOnnxCreateOnlineRecognizer(
            config: *const SherpaOnnxOnlineRecognizerConfig,
        ) -> *const SherpaOnnxOnlineRecognizer;
        pub(super) fn SherpaOnnxDestroyOnlineRecognizer(rec: *const SherpaOnnxOnlineRecognizer);
        pub(super) fn SherpaOnnxCreateOnlineStream(
            rec: *const SherpaOnnxOnlineRecognizer,
        ) -> *const SherpaOnnxOnlineStream;
        pub(super) fn SherpaOnnxDestroyOnlineStream(stream: *const SherpaOnnxOnlineStream);
        pub(super) fn SherpaOnnxOnlineStreamAcceptWaveform(
            stream: *const SherpaOnnxOnlineStream,
            sample_rate: i32,
            samples: *const c_float,
            n: i32,
        );
        pub(super) fn SherpaOnnxIsOnlineStreamReady(
            rec: *const SherpaOnnxOnlineRecognizer,
            stream: *const SherpaOnnxOnlineStream,
        ) -> i32;
        pub(super) fn SherpaOnnxDecodeOnlineStream(
            rec: *const SherpaOnnxOnlineRecognizer,
            stream: *const SherpaOnnxOnlineStream,
        );
        pub(super) fn SherpaOnnxGetOnlineStreamResult(
            rec: *const SherpaOnnxOnlineRecognizer,
            stream: *const SherpaOnnxOnlineStream,
        ) -> *const SherpaOnnxOnlineRecognizerResult;
        pub(super) fn SherpaOnnxDestroyOnlineRecognizerResult(
            r: *const SherpaOnnxOnlineRecognizerResult,
        );
        pub(super) fn SherpaOnnxOnlineStreamInputFinished(stream: *const SherpaOnnxOnlineStream);
    }
}

struct OnlineRecognizerGuard {
    ptr: NonNull<ffi::SherpaOnnxOnlineRecognizer>,
    _not_send_sync: PhantomData<*const ()>,
}

impl OnlineRecognizerGuard {
    fn create(files: &ValidatedModelFiles, num_threads: i32) -> Result<Self, String> {
        let encoder = path_to_cstring(&files.encoder_path).map_err(|e| e.to_string())?;
        let decoder = path_to_cstring(&files.decoder_path).map_err(|e| e.to_string())?;
        let tokens = path_to_cstring(&files.tokens_path).map_err(|e| e.to_string())?;
        let provider = CString::new("cpu").expect("static literal has no NUL");
        let model_type = CString::new("paraformer").expect("static literal has no NUL");
        let decoding_method = CString::new("greedy_search").expect("static literal has no NUL");

        let raw_ptr = unsafe {
            let mut cfg: ffi::SherpaOnnxOnlineRecognizerConfig = std::mem::zeroed();
            cfg.feat_config.sample_rate = LOCAL_ASR_SAMPLE_RATE;
            cfg.feat_config.feature_dim = LOCAL_ASR_FEATURE_DIM;
            cfg.model_config.paraformer.encoder = encoder.as_ptr();
            cfg.model_config.paraformer.decoder = decoder.as_ptr();
            cfg.model_config.tokens = tokens.as_ptr();
            cfg.model_config.num_threads =
                num_threads.clamp(LOCAL_ASR_MIN_THREADS, LOCAL_ASR_MAX_THREADS);
            cfg.model_config.provider = provider.as_ptr();
            cfg.model_config.debug = 0;
            cfg.model_config.model_type = model_type.as_ptr();
            cfg.decoding_method = decoding_method.as_ptr();
            cfg.enable_endpoint = 0;

            ffi::SherpaOnnxCreateOnlineRecognizer(&cfg)
        };

        drop((encoder, decoder, tokens, provider, model_type, decoding_method));

        let ptr = NonNull::new(raw_ptr.cast_mut()).ok_or_else(|| {
            format!(
                "SherpaOnnxCreateOnlineRecognizer returned NULL for {}",
                files.resolved_dir.display()
            )
        })?;

        reclaim_freed_malloc_pages();

        Ok(Self {
            ptr,
            _not_send_sync: PhantomData,
        })
    }

    fn create_stream(&self) -> Option<OnlineStreamGuard> {
        let raw = unsafe { ffi::SherpaOnnxCreateOnlineStream(self.ptr.as_ptr()) };
        NonNull::new(raw.cast_mut()).map(|ptr| OnlineStreamGuard {
            ptr,
            _not_send_sync: PhantomData,
        })
    }

    fn is_ready(&self, stream: &OnlineStreamGuard) -> bool {
        unsafe { ffi::SherpaOnnxIsOnlineStreamReady(self.ptr.as_ptr(), stream.ptr.as_ptr()) != 0 }
    }

    fn decode(&self, stream: &OnlineStreamGuard) {
        unsafe {
            ffi::SherpaOnnxDecodeOnlineStream(self.ptr.as_ptr(), stream.ptr.as_ptr());
        }
    }

    fn get_result_text(&self, stream: &OnlineStreamGuard) -> String {
        let raw =
            unsafe { ffi::SherpaOnnxGetOnlineStreamResult(self.ptr.as_ptr(), stream.ptr.as_ptr()) };
        let Some(ptr) = NonNull::new(raw.cast_mut()) else {
            return String::new();
        };
        let guard = OnlineResultGuard {
            ptr,
            _not_send_sync: PhantomData,
        };
        guard.text()
    }
}

impl Drop for OnlineRecognizerGuard {
    fn drop(&mut self) {
        unsafe {
            ffi::SherpaOnnxDestroyOnlineRecognizer(self.ptr.as_ptr());
        }
        reclaim_freed_malloc_pages();
    }
}

struct OnlineStreamGuard {
    ptr: NonNull<ffi::SherpaOnnxOnlineStream>,
    _not_send_sync: PhantomData<*const ()>,
}

impl OnlineStreamGuard {
    fn accept_waveform(&self, sample_rate: i32, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        const MAX_CHUNK: usize = i32::MAX as usize;
        for chunk in samples.chunks(MAX_CHUNK) {
            let n = i32::try_from(chunk.len()).expect("chunk len bounded by i32::MAX");
            unsafe {
                ffi::SherpaOnnxOnlineStreamAcceptWaveform(
                    self.ptr.as_ptr(),
                    sample_rate,
                    chunk.as_ptr() as *const c_float,
                    n,
                );
            }
        }
    }

    fn input_finished(&self) {
        unsafe {
            ffi::SherpaOnnxOnlineStreamInputFinished(self.ptr.as_ptr());
        }
    }
}

impl Drop for OnlineStreamGuard {
    fn drop(&mut self) {
        unsafe {
            ffi::SherpaOnnxDestroyOnlineStream(self.ptr.as_ptr());
        }
    }
}

struct OnlineResultGuard {
    ptr: NonNull<ffi::SherpaOnnxOnlineRecognizerResult>,
    _not_send_sync: PhantomData<*const ()>,
}

impl OnlineResultGuard {
    fn text(&self) -> String {
        unsafe {
            let text_ptr = (*self.ptr.as_ptr()).text;
            if text_ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(text_ptr).to_string_lossy().into_owned()
            }
        }
    }
}

impl Drop for OnlineResultGuard {
    fn drop(&mut self) {
        unsafe {
            ffi::SherpaOnnxDestroyOnlineRecognizerResult(self.ptr.as_ptr());
        }
    }
}

// ============================================================================
// Private Backend Trait (Production sherpa-onnx + Deterministic Test Seam)
// ============================================================================

trait LocalRecognizerBackend: Send + 'static {
    type Recognizer;
    type Stream;

    fn create_recognizer(
        &self,
        files: &ValidatedModelFiles,
        num_threads: i32,
    ) -> Result<Self::Recognizer, String>;
    fn create_stream(&self, rec: &Self::Recognizer) -> Option<Self::Stream>;
    fn accept_waveform(&self, stream: &Self::Stream, sample_rate: i32, samples: &[f32]);
    fn is_ready(&self, rec: &Self::Recognizer, stream: &Self::Stream) -> bool;
    fn decode(&self, rec: &Self::Recognizer, stream: &Self::Stream);
    fn input_finished(&self, stream: &Self::Stream);
    fn get_result_text(&self, rec: &Self::Recognizer, stream: &Self::Stream) -> String;
    fn read_phys_footprint_bytes(&self) -> Option<u64> {
        current_phys_footprint_bytes()
    }
}

struct SherpaParaformerBackend;

impl LocalRecognizerBackend for SherpaParaformerBackend {
    type Recognizer = OnlineRecognizerGuard;
    type Stream = OnlineStreamGuard;

    fn create_recognizer(
        &self,
        files: &ValidatedModelFiles,
        num_threads: i32,
    ) -> Result<Self::Recognizer, String> {
        OnlineRecognizerGuard::create(files, num_threads)
    }

    fn create_stream(&self, rec: &Self::Recognizer) -> Option<Self::Stream> {
        rec.create_stream()
    }

    fn accept_waveform(&self, stream: &Self::Stream, sample_rate: i32, samples: &[f32]) {
        stream.accept_waveform(sample_rate, samples);
    }

    fn is_ready(&self, rec: &Self::Recognizer, stream: &Self::Stream) -> bool {
        rec.is_ready(stream)
    }

    fn decode(&self, rec: &Self::Recognizer, stream: &Self::Stream) {
        rec.decode(stream);
    }

    fn input_finished(&self, stream: &Self::Stream) {
        stream.input_finished();
    }

    fn get_result_text(&self, rec: &Self::Recognizer, stream: &Self::Stream) -> String {
        rec.get_result_text(stream)
    }
}

// ============================================================================
// Worker Thread Control Plane, State Machine & Session Handles ("st-local-asr")
// ============================================================================

enum WorkerInput {
    Event(LocalAsrInput),
    Wake,
}

enum LocalAsrControl {
    StartSession {
        session_gen: u64,
        files: ValidatedModelFiles,
        stream_lag_samples: usize,
        input_rx: tokio_mpsc::Receiver<WorkerInput>,
        event_tx: tokio_mpsc::Sender<LocalAsrEvent>,
    },
    ArmIdleUnload {
        expected_gen: u64,
    },
    UnloadIfIdle {
        expected_gen: u64,
    },
    Shutdown,
}

struct WorkerMetrics {
    is_loaded: AtomicBool,
    load_count: AtomicU64,
    unload_count: AtomicU64,
    hot_reuse_count: AtomicU64,
    arena_rebuild_count: AtomicU64,
}

impl WorkerMetrics {
    fn new() -> Self {
        Self {
            is_loaded: AtomicBool::new(false),
            load_count: AtomicU64::new(0),
            unload_count: AtomicU64::new(0),
            hot_reuse_count: AtomicU64::new(0),
            arena_rebuild_count: AtomicU64::new(0),
        }
    }
}

struct ActiveUtterance<S> {
    seg_seq: u64,
    segment_id: String,
    start_ms: u64,
    pcm: Vec<i16>,
    pending_f32: Vec<f32>,
    fed_any_audio: bool,
    last_emitted_text: String,
    /// `true` while VAD is in `MaybeSilence`: incremental feeding is paused so every trimmed tail
    /// frame is still retractable from `pending_f32`.
    silence_hold: bool,
    stream: Option<S>,
}

/// Worker-owned state confined strictly to `"st-local-asr"`.
/// Field order enforces LIFO Drop (`active_utterance` before `recognizer`).
struct WorkerState<B: LocalRecognizerBackend> {
    active_utterance: Option<ActiveUtterance<B::Stream>>,
    carry_pcm: Vec<i16>,
    recognizer: Option<B::Recognizer>,
    loaded_files: Option<ValidatedModelFiles>,
}

impl<B: LocalRecognizerBackend> WorkerState<B> {
    fn new() -> Self {
        Self {
            active_utterance: None,
            carry_pcm: Vec::new(),
            recognizer: None,
            loaded_files: None,
        }
    }

    fn clear_session_state(&mut self) {
        self.active_utterance = None;
        self.carry_pcm.clear();
    }

    fn unload_recognizer(&mut self, metrics: &WorkerMetrics) {
        self.active_utterance = None;
        self.carry_pcm.clear();
        self.loaded_files = None;
        if self.recognizer.take().is_some() {
            metrics.is_loaded.store(false, Ordering::Release);
            metrics.unload_count.fetch_add(1, Ordering::AcqRel);
        }
    }
}

struct IdleTimerState {
    armed_gen: u64,
    deadline: Instant,
}

#[inline]
fn push_pcm_i16_as_f32(dst: &mut Vec<f32>, samples: &[i16]) {
    const SCALE: f32 = 1.0 / 32768.0;
    dst.reserve(samples.len());
    dst.extend(samples.iter().map(|&s| s as f32 * SCALE));
}

fn run_worker_loop<B: LocalRecognizerBackend>(
    backend: B,
    config: LocalAsrConfig,
    active_gen: Arc<AtomicU64>,
    metrics: Arc<WorkerMetrics>,
    control_rx: std_mpsc::Receiver<LocalAsrControl>,
) {
    let push_chunk_samples = config.effective_push_chunk_samples();
    let num_threads = config.effective_num_threads();
    let arena_threshold = config.arena_rebuild_threshold_bytes;
    let tail_zero_pad = vec![0.0f32; config.tail_zero_pad_samples];

    let mut state: WorkerState<B> = WorkerState::new();
    let mut idle_timer: Option<IdleTimerState> = None;

    loop {
        let next_ctrl = if let (Some(_), Some(timer)) =
            (state.recognizer.as_ref(), idle_timer.as_ref())
        {
            let remaining = timer.deadline.saturating_duration_since(Instant::now());
            match control_rx.recv_timeout(remaining) {
                Ok(ctrl) => Some(ctrl),
                Err(std_mpsc::RecvTimeoutError::Timeout) => {
                    if active_gen.load(Ordering::Acquire) == timer.armed_gen {
                        match control_rx.try_recv() {
                            Ok(ctrl) => Some(ctrl),
                            Err(std_mpsc::TryRecvError::Empty) => {
                                if active_gen.load(Ordering::Acquire) == timer.armed_gen {
                                    state.unload_recognizer(&metrics);
                                }
                                idle_timer = None;
                                None
                            }
                            Err(std_mpsc::TryRecvError::Disconnected) => break,
                        }
                    } else {
                        idle_timer = None;
                        None
                    }
                }
                Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            idle_timer = None;
            match control_rx.recv() {
                Ok(ctrl) => Some(ctrl),
                Err(_) => break,
            }
        };

        let Some(ctrl) = next_ctrl else {
            continue;
        };

        match ctrl {
            LocalAsrControl::Shutdown => {
                state.unload_recognizer(&metrics);
                break;
            }
            LocalAsrControl::UnloadIfIdle { expected_gen } => {
                if active_gen.load(Ordering::Acquire) == expected_gen {
                    state.unload_recognizer(&metrics);
                    idle_timer = None;
                }
            }
            LocalAsrControl::ArmIdleUnload { expected_gen } => {
                if state.recognizer.is_some()
                    && active_gen.load(Ordering::Acquire) == expected_gen
                {
                    idle_timer = Some(IdleTimerState {
                        armed_gen: expected_gen,
                        deadline: Instant::now() + config.idle_unload_timeout,
                    });
                }
            }
            LocalAsrControl::StartSession {
                session_gen,
                files,
                stream_lag_samples,
                mut input_rx,
                event_tx,
            } => {
                idle_timer = None;

                if active_gen.load(Ordering::Acquire) != session_gen || event_tx.is_closed() {
                    if state.recognizer.is_some() {
                        idle_timer = Some(IdleTimerState {
                            armed_gen: session_gen,
                            deadline: Instant::now() + config.idle_unload_timeout,
                        });
                    }
                    continue;
                }

                // ADV-09: Hot-reuse only if canonical model directory matches!
                let same_model_dir = state
                    .loaded_files
                    .as_ref()
                    .is_some_and(|loaded| loaded.canonical_dir == files.canonical_dir);
                if state.recognizer.is_some() && same_model_dir {
                    metrics.hot_reuse_count.fetch_add(1, Ordering::AcqRel);
                } else {
                    state.unload_recognizer(&metrics);
                    match backend.create_recognizer(&files, num_threads) {
                        Ok(rec) => {
                            state.recognizer = Some(rec);
                            state.loaded_files = Some(files.clone());
                            metrics.is_loaded.store(true, Ordering::Release);
                            metrics.load_count.fetch_add(1, Ordering::AcqRel);
                        }
                        Err(reason) => {
                            let _ = event_tx.blocking_send(LocalAsrEvent::Warning {
                                message: format!(
                                    "local ASR recognizer load failed (continuing with empty local drafts for cloud fallback): {reason}"
                                ),
                            });
                        }
                    }
                }

                if active_gen.load(Ordering::Acquire) != session_gen || event_tx.is_closed() {
                    state.clear_session_state();
                    if state.recognizer.is_some() {
                        idle_timer = Some(IdleTimerState {
                            armed_gen: session_gen,
                            deadline: Instant::now() + config.idle_unload_timeout,
                        });
                    }
                    continue;
                }

                run_active_session(
                    &backend,
                    &mut state,
                    &metrics,
                    session_gen,
                    &active_gen,
                    num_threads,
                    arena_threshold,
                    push_chunk_samples,
                    stream_lag_samples,
                    &tail_zero_pad,
                    &mut input_rx,
                    &event_tx,
                );

                state.clear_session_state();
                drop(event_tx);
                drop(input_rx);

                if state.recognizer.is_some() {
                    idle_timer = Some(IdleTimerState {
                        armed_gen: session_gen,
                        deadline: Instant::now() + config.idle_unload_timeout,
                    });
                }
            }
        }
    }

    state.unload_recognizer(&metrics);
}

#[allow(clippy::too_many_arguments)]
fn run_active_session<B: LocalRecognizerBackend>(
    backend: &B,
    state: &mut WorkerState<B>,
    metrics: &WorkerMetrics,
    session_gen: u64,
    active_gen: &AtomicU64,
    num_threads: i32,
    arena_threshold: u64,
    push_chunk_samples: usize,
    stream_lag_samples: usize,
    tail_zero_pad: &[f32],
    input_rx: &mut tokio_mpsc::Receiver<WorkerInput>,
    event_tx: &tokio_mpsc::Sender<LocalAsrEvent>,
) {
    while let Some(msg) = input_rx.blocking_recv() {
        if active_gen.load(Ordering::Acquire) != session_gen || event_tx.is_closed() {
            break;
        }

        let input = match msg {
            WorkerInput::Event(ev) => ev,
            WorkerInput::Wake => continue,
        };

        match input {
            LocalAsrInput::ClearCarry => {
                state.carry_pcm.clear();
            }
            LocalAsrInput::SilenceMaintenance => {
                if state.active_utterance.is_none()
                    && state.recognizer.is_some()
                    && arena_threshold > 0
                    && let Some(phys_bytes) = backend.read_phys_footprint_bytes()
                    && phys_bytes > arena_threshold
                    && let Some(files) = state.loaded_files.clone()
                {
                    eprintln!(
                        "es-local-asr: silence-gap phys_footprint={:.1} MB exceeded {:.1} MB ceiling; rebuilding OnlineRecognizer",
                        phys_bytes as f64 / 1_048_576.0,
                        arena_threshold as f64 / 1_048_576.0
                    );
                    state.recognizer = None;
                    metrics.is_loaded.store(false, Ordering::Release);
                    match backend.create_recognizer(&files, num_threads) {
                        Ok(rec) => {
                            state.recognizer = Some(rec);
                            metrics.is_loaded.store(true, Ordering::Release);
                            metrics.arena_rebuild_count.fetch_add(1, Ordering::AcqRel);
                        }
                        Err(reason) => {
                            let _ = event_tx.blocking_send(LocalAsrEvent::Warning {
                                message: format!(
                                    "local ASR silence-gap recognizer rebuild failed: {reason}"
                                ),
                            });
                        }
                    }
                }
            }
            LocalAsrInput::SetSilenceHold(active) => {
                if let Some(utter) = state.active_utterance.as_mut() {
                    utter.silence_hold = active;
                }
                if !active
                    && !maybe_decode_and_emit_interim(
                        backend,
                        state,
                        push_chunk_samples,
                        stream_lag_samples,
                        event_tx,
                    )
                {
                    break;
                }
            }
            LocalAsrInput::SpeechStart {
                seg_seq,
                segment_id,
                start_ms,
            } => {
                state.active_utterance = None;

                let carried = std::mem::take(&mut state.carry_pcm);
                let mut pending_f32 = Vec::with_capacity(
                    carried
                        .len()
                        .max(push_chunk_samples.saturating_add(stream_lag_samples)),
                );
                if !carried.is_empty() {
                    push_pcm_i16_as_f32(&mut pending_f32, &carried);
                }

                let stream = if let Some(rec) = state.recognizer.as_ref() {
                    match backend.create_stream(rec) {
                        Some(s) => Some(s),
                        None => {
                            let _ = event_tx.blocking_send(LocalAsrEvent::Warning {
                                message: format!(
                                    "SherpaOnnxCreateOnlineStream returned NULL for {segment_id}; skipping local decode for this segment"
                                ),
                            });
                            None
                        }
                    }
                } else {
                    None
                };

                state.active_utterance = Some(ActiveUtterance {
                    seg_seq,
                    segment_id,
                    start_ms,
                    pcm: carried,
                    pending_f32,
                    fed_any_audio: false,
                    last_emitted_text: String::new(),
                    silence_hold: false,
                    stream,
                });

                if !maybe_decode_and_emit_interim(
                    backend,
                    state,
                    push_chunk_samples,
                    stream_lag_samples,
                    event_tx,
                ) {
                    break;
                }
            }
            LocalAsrInput::AudioChunk { pcm_s16le } => {
                if let Some(active) = state.active_utterance.as_mut() {
                    if !pcm_s16le.is_empty() {
                        active.pcm.extend_from_slice(&pcm_s16le);
                        if active.stream.is_some() {
                            push_pcm_i16_as_f32(&mut active.pending_f32, &pcm_s16le);
                        }
                    }
                } else {
                    continue;
                }

                if !maybe_decode_and_emit_interim(
                    backend,
                    state,
                    push_chunk_samples,
                    stream_lag_samples,
                    event_tx,
                ) {
                    break;
                }
            }
            LocalAsrInput::SpeechEnd {
                end_ms,
                trim_tail_samples,
                split_tail_samples,
            } => {
                let Some(mut active) = state.active_utterance.take() else {
                    continue;
                };

                let tail_drop = if split_tail_samples > 0 {
                    let cut = active.pcm.len().saturating_sub(split_tail_samples);
                    state.carry_pcm = active.pcm.split_off(cut);
                    split_tail_samples
                } else {
                    let keep = active.pcm.len().saturating_sub(trim_tail_samples);
                    active.pcm.truncate(keep);
                    state.carry_pcm.clear();
                    trim_tail_samples
                };
                let trimmed_pcm = active.pcm;

                let actual_withdraw = tail_drop.min(active.pending_f32.len());
                let keep_f32 = active.pending_f32.len() - actual_withdraw;
                active.pending_f32.truncate(keep_f32);

                let local_text = if let (Some(rec), Some(stream)) =
                    (state.recognizer.as_ref(), active.stream.take())
                {
                    if !active.pending_f32.is_empty() {
                        backend.accept_waveform(
                            &stream,
                            LOCAL_ASR_SAMPLE_RATE,
                            &active.pending_f32,
                        );
                        active.pending_f32.clear();
                        active.fed_any_audio = true;
                    }

                    let text = if active.fed_any_audio {
                        if !tail_zero_pad.is_empty() {
                            backend.accept_waveform(&stream, LOCAL_ASR_SAMPLE_RATE, tail_zero_pad);
                        }
                        backend.input_finished(&stream);
                        while backend.is_ready(rec, &stream) {
                            backend.decode(rec, &stream);
                        }
                        backend.get_result_text(rec, &stream).trim().to_owned()
                    } else {
                        String::new()
                    };

                    drop(stream);
                    text
                } else {
                    String::new()
                };

                if event_tx
                    .blocking_send(LocalAsrEvent::Final {
                        seg_seq: active.seg_seq,
                        segment_id: active.segment_id,
                        start_ms: active.start_ms,
                        end_ms,
                        local_text,
                        trimmed_pcm,
                    })
                    .is_err()
                {
                    break;
                }
            }
        }
    }
}

fn maybe_decode_and_emit_interim<B: LocalRecognizerBackend>(
    backend: &B,
    state: &mut WorkerState<B>,
    push_chunk_samples: usize,
    stream_lag_samples: usize,
    event_tx: &tokio_mpsc::Sender<LocalAsrEvent>,
) -> bool {
    let Some(active) = state.active_utterance.as_mut() else {
        return true;
    };
    // `MaybeSilence` hold: keep every tentative trailing frame retractable in `pending_f32`.
    if active.silence_hold {
        return true;
    }
    let feed_threshold = push_chunk_samples.saturating_add(stream_lag_samples);
    if active.pending_f32.len() < feed_threshold {
        return true;
    }

    let (Some(rec), Some(stream)) = (state.recognizer.as_ref(), active.stream.as_ref()) else {
        active.pending_f32.clear();
        return true;
    };

    let feed_len = active.pending_f32.len() - stream_lag_samples;
    backend.accept_waveform(
        stream,
        LOCAL_ASR_SAMPLE_RATE,
        &active.pending_f32[..feed_len],
    );
    active.pending_f32.drain(..feed_len);
    active.fed_any_audio = true;

    while backend.is_ready(rec, stream) {
        backend.decode(rec, stream);
    }

    let raw = backend.get_result_text(rec, stream);
    let trimmed = raw.trim();
    if !trimmed.is_empty() && trimmed != active.last_emitted_text {
        active.last_emitted_text = trimmed.to_owned();
        if event_tx
            .blocking_send(LocalAsrEvent::Interim {
                seg_seq: active.seg_seq,
                segment_id: active.segment_id.clone(),
                revision: 0,
                text: active.last_emitted_text.clone(),
            })
            .is_err()
        {
            return false;
        }
    }
    true
}

// ============================================================================
// Public Session & Process-Level Manager Handles
// ============================================================================

#[derive(Debug, Clone)]
pub struct LocalAsrInputSender {
    tx: tokio_mpsc::Sender<WorkerInput>,
}

impl LocalAsrInputSender {
    pub async fn send(&self, input: LocalAsrInput) -> Result<(), LocalAsrSendError> {
        self.tx
            .send(WorkerInput::Event(input))
            .await
            .map_err(|err| match err.0 {
                WorkerInput::Event(ev) => LocalAsrSendError(ev),
                WorkerInput::Wake => unreachable!(),
            })
    }

    pub fn try_send(&self, input: LocalAsrInput) -> Result<(), LocalAsrTrySendError> {
        self.tx
            .try_send(WorkerInput::Event(input))
            .map_err(|err| match err {
                tokio_mpsc::error::TrySendError::Full(WorkerInput::Event(ev)) => {
                    LocalAsrTrySendError::Full(ev)
                }
                tokio_mpsc::error::TrySendError::Closed(WorkerInput::Event(ev)) => {
                    LocalAsrTrySendError::Closed(ev)
                }
                tokio_mpsc::error::TrySendError::Full(WorkerInput::Wake)
                | tokio_mpsc::error::TrySendError::Closed(WorkerInput::Wake) => unreachable!(),
            })
    }

    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }
}

#[derive(Clone)]
pub struct LocalAsrSessionCancel {
    generation: u64,
    active_gen: Arc<AtomicU64>,
    control_tx: std_mpsc::Sender<LocalAsrControl>,
    wake_tx: tokio_mpsc::WeakSender<WorkerInput>,
}

impl std::fmt::Debug for LocalAsrSessionCancel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalAsrSessionCancel")
            .field("generation", &self.generation)
            .finish()
    }
}

impl LocalAsrSessionCancel {
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn abort(&self) -> bool {
        let next_gen = self.generation.wrapping_add(1);
        if self
            .active_gen
            .compare_exchange(
                self.generation,
                next_gen,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            if let Some(tx) = self.wake_tx.upgrade() {
                let _ = tx.try_send(WorkerInput::Wake);
            }
            let _ = self
                .control_tx
                .send(LocalAsrControl::ArmIdleUnload {
                    expected_gen: next_gen,
                });
            true
        } else {
            false
        }
    }
}

pub struct LocalAsrSession {
    generation: u64,
    input_tx: Option<LocalAsrInputSender>,
    event_rx: tokio_mpsc::Receiver<LocalAsrEvent>,
    cancel: LocalAsrSessionCancel,
}

impl LocalAsrSession {
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn cancel_handle(&self) -> LocalAsrSessionCancel {
        self.cancel.clone()
    }

    pub fn input_sender(&self) -> Option<&LocalAsrInputSender> {
        self.input_tx.as_ref()
    }

    pub async fn send(&self, input: LocalAsrInput) -> Result<(), LocalAsrSendError> {
        match self.input_tx.as_ref() {
            Some(tx) => tx.send(input).await,
            None => Err(LocalAsrSendError(input)),
        }
    }

    pub fn try_send(&self, input: LocalAsrInput) -> Result<(), LocalAsrTrySendError> {
        match self.input_tx.as_ref() {
            Some(tx) => tx.try_send(input),
            None => Err(LocalAsrTrySendError::Closed(input)),
        }
    }

    pub fn finish_input(&mut self) {
        self.input_tx = None;
    }

    pub async fn recv_event(&mut self) -> Option<LocalAsrEvent> {
        self.event_rx.recv().await
    }

    pub fn abort(&mut self) -> bool {
        self.input_tx = None;
        self.cancel.abort()
    }

    pub fn into_parts(
        mut self,
    ) -> (
        LocalAsrInputSender,
        tokio_mpsc::Receiver<LocalAsrEvent>,
        LocalAsrSessionCancel,
    ) {
        let tx = self
            .input_tx
            .take()
            .expect("LocalAsrSession::into_parts called after finish_input/abort");
        (tx, self.event_rx, self.cancel)
    }
}

/// Process-level shared manager owning `"st-local-asr"`, on-demand Paraformer INT8 loading,
/// cross-mode (`mic` <-> `audio`) hot reuse, and idle auto-unload.
pub struct LocalAsrManager {
    config: LocalAsrConfig,
    active_gen: Arc<AtomicU64>,
    metrics: Arc<WorkerMetrics>,
    control_tx: Mutex<Option<std_mpsc::Sender<LocalAsrControl>>>,
    active_wake_tx: Mutex<Option<tokio_mpsc::WeakSender<WorkerInput>>>,
    thread_handle: Mutex<Option<JoinHandle<()>>>,
}

impl LocalAsrManager {
    pub fn new(config: LocalAsrConfig) -> Result<Self, LocalAsrError> {
        Self::with_backend(config, SherpaParaformerBackend)
    }

    fn with_backend<B: LocalRecognizerBackend>(
        config: LocalAsrConfig,
        backend: B,
    ) -> Result<Self, LocalAsrError> {
        let (control_tx, control_rx) = std_mpsc::channel();
        let active_gen = Arc::new(AtomicU64::new(0));
        let metrics = Arc::new(WorkerMetrics::new());

        let worker_config = config.clone();
        let worker_gen = Arc::clone(&active_gen);
        let worker_metrics = Arc::clone(&metrics);

        let handle = thread::Builder::new()
            .name("st-local-asr".to_owned())
            .spawn(move || {
                run_worker_loop(
                    backend,
                    worker_config,
                    worker_gen,
                    worker_metrics,
                    control_rx,
                );
            })?;

        Ok(Self {
            config,
            active_gen,
            metrics,
            control_tx: Mutex::new(Some(control_tx)),
            active_wake_tx: Mutex::new(None),
            thread_handle: Mutex::new(Some(handle)),
        })
    }

    pub fn config(&self) -> &LocalAsrConfig {
        &self.config
    }

    pub fn validate_model_files(&self) -> Result<ValidatedModelFiles, LocalAsrError> {
        self.config.validate_files()
    }

    pub fn validate_model_files_for(
        &self,
        override_dir: Option<&Path>,
    ) -> Result<ValidatedModelFiles, LocalAsrError> {
        self.config.validate_files_for(override_dir)
    }

    /// Start a session using default [`LocalAsrConfig`] lag and model directory.
    pub fn start_session(&self) -> Result<LocalAsrSession, LocalAsrError> {
        self.start_session_with_params(LocalAsrSessionParams {
            stream_lag_samples: self.config.stream_lag_samples,
            model_dir: None,
        })
    }

    /// Start a session with explicit per-mode lag (`2_048` mic / `4_096` audio) and optional
    /// per-session `model_dir` override (verifying canonical directory match before hot reuse).
    pub fn start_session_with_params(
        &self,
        params: LocalAsrSessionParams,
    ) -> Result<LocalAsrSession, LocalAsrError> {
        let files = match self.config.validate_files_for(params.model_dir.as_deref()) {
            Ok(files) => files,
            Err(err) => {
                if self.active_gen.load(Ordering::Acquire) > 0 {
                    let unload_gen = self.active_gen.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
                    self.wake_previous_session();
                    self.send_control(LocalAsrControl::UnloadIfIdle {
                        expected_gen: unload_gen,
                    });
                }
                return Err(err);
            }
        };

        let control_tx = {
            let guard = self.control_tx.lock().expect("control_tx mutex poisoned");
            guard.clone().ok_or(LocalAsrError::ManagerShutdown)?
        };

        let (input_tx, input_rx) =
            tokio_mpsc::channel(self.config.effective_input_queue_capacity());
        let (event_tx, event_rx) = tokio_mpsc::channel(LOCAL_ASR_EVENT_QUEUE_CAPACITY);
        let wake_tx = input_tx.downgrade();

        let session_gen = self.active_gen.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        self.swap_active_wake_tx(Some(wake_tx.clone()));

        if control_tx
            .send(LocalAsrControl::StartSession {
                session_gen,
                files,
                stream_lag_samples: params.stream_lag_samples,
                input_rx,
                event_tx,
            })
            .is_err()
        {
            return Err(LocalAsrError::ManagerShutdown);
        }

        let cancel = LocalAsrSessionCancel {
            generation: session_gen,
            active_gen: Arc::clone(&self.active_gen),
            control_tx,
            wake_tx,
        };

        Ok(LocalAsrSession {
            generation: session_gen,
            input_tx: Some(LocalAsrInputSender { tx: input_tx }),
            event_rx,
            cancel,
        })
    }

    pub fn arm_idle_unload(&self, expected_gen: u64) {
        self.send_control(LocalAsrControl::ArmIdleUnload { expected_gen });
    }

    pub fn unload_if_idle(&self, expected_gen: u64) {
        self.send_control(LocalAsrControl::UnloadIfIdle { expected_gen });
    }

    /// Force-unload any idle recognizer immediately (used before idle process exit).
    pub fn force_unload_now(&self) {
        let next_gen = self.active_gen.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        self.wake_previous_session();
        self.send_control(LocalAsrControl::UnloadIfIdle {
            expected_gen: next_gen,
        });
    }

    pub fn is_loaded(&self) -> bool {
        self.metrics.is_loaded.load(Ordering::Acquire)
    }

    pub fn current_generation(&self) -> u64 {
        self.active_gen.load(Ordering::Acquire)
    }

    pub fn stats(&self) -> LocalAsrStats {
        LocalAsrStats {
            is_loaded: self.metrics.is_loaded.load(Ordering::Acquire),
            generation: self.active_gen.load(Ordering::Acquire),
            load_count: self.metrics.load_count.load(Ordering::Acquire),
            unload_count: self.metrics.unload_count.load(Ordering::Acquire),
            hot_reuse_count: self.metrics.hot_reuse_count.load(Ordering::Acquire),
            arena_rebuild_count: self.metrics.arena_rebuild_count.load(Ordering::Acquire),
        }
    }

    pub fn shutdown(&self) {
        self.active_gen.fetch_add(1, Ordering::AcqRel);
        self.wake_previous_session();

        let tx_opt = {
            let mut guard = self.control_tx.lock().expect("control_tx mutex poisoned");
            guard.take()
        };
        if let Some(tx) = tx_opt {
            let _ = tx.send(LocalAsrControl::Shutdown);
        }

        let handle_opt = {
            let mut guard = self
                .thread_handle
                .lock()
                .expect("thread_handle mutex poisoned");
            guard.take()
        };
        if let Some(handle) = handle_opt {
            let _ = handle.join();
        }
    }

    fn send_control(&self, ctrl: LocalAsrControl) {
        let guard = self.control_tx.lock().expect("control_tx mutex poisoned");
        if let Some(tx) = guard.as_ref() {
            let _ = tx.send(ctrl);
        }
    }

    fn swap_active_wake_tx(&self, next: Option<tokio_mpsc::WeakSender<WorkerInput>>) {
        let mut guard = self
            .active_wake_tx
            .lock()
            .expect("active_wake_tx mutex poisoned");
        if let Some(prev) = guard.take()
            && let Some(tx) = prev.upgrade()
        {
            let _ = tx.try_send(WorkerInput::Wake);
        }
        *guard = next;
    }

    fn wake_previous_session(&self) {
        self.swap_active_wake_tx(None);
    }
}

impl Drop for LocalAsrManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::AtomicUsize;

    static SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempModelDir(PathBuf);

    impl TempModelDir {
        fn new(tag: &str) -> Self {
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "es-local-asr-{tag}-{}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join(MODEL_FILE_ENCODER), b"enc").unwrap();
            fs::write(dir.join(MODEL_FILE_DECODER), b"dec").unwrap();
            fs::write(dir.join(MODEL_FILE_TOKENS), b"tok").unwrap();
            Self(dir)
        }
    }

    impl Drop for TempModelDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Clone)]
    struct MockBackend {
        accepted_before_finish: Arc<Mutex<Vec<usize>>>,
        phys_bytes: Arc<AtomicU64>,
        created_dirs: Arc<Mutex<Vec<PathBuf>>>,
        stream_counter: Arc<AtomicUsize>,
        /// Every accepted sample in order (used to prove zero tail noise is fed).
        fed_all: Arc<Mutex<Vec<f32>>>,
        /// Samples accepted strictly BEFORE `input_finished` (i.e. real speech, not zero padding).
        fed_before_finish: Arc<Mutex<Vec<f32>>>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                accepted_before_finish: Arc::new(Mutex::new(Vec::new())),
                phys_bytes: Arc::new(AtomicU64::new(0)),
                created_dirs: Arc::new(Mutex::new(Vec::new())),
                stream_counter: Arc::new(AtomicUsize::new(0)),
                fed_all: Arc::new(Mutex::new(Vec::new())),
                fed_before_finish: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    struct MockRec {
        dir: PathBuf,
    }

    struct MockStream {
        samples_fed: Mutex<usize>,
        finished: AtomicBool,
    }

    impl LocalRecognizerBackend for MockBackend {
        type Recognizer = MockRec;
        type Stream = MockStream;

        fn create_recognizer(
            &self,
            files: &ValidatedModelFiles,
            _num_threads: i32,
        ) -> Result<Self::Recognizer, String> {
            self.created_dirs
                .lock()
                .unwrap()
                .push(files.canonical_dir.clone());
            Ok(MockRec {
                dir: files.canonical_dir.clone(),
            })
        }

        fn create_stream(&self, _rec: &Self::Recognizer) -> Option<Self::Stream> {
            self.stream_counter.fetch_add(1, Ordering::Relaxed);
            Some(MockStream {
                samples_fed: Mutex::new(0),
                finished: AtomicBool::new(false),
            })
        }

        fn accept_waveform(&self, stream: &Self::Stream, _sample_rate: i32, samples: &[f32]) {
            let mut n = stream.samples_fed.lock().unwrap();
            *n += samples.len();
            if !stream.finished.load(Ordering::Acquire) {
                self.accepted_before_finish.lock().unwrap().push(samples.len());
                self.fed_before_finish
                    .lock()
                    .unwrap()
                    .extend_from_slice(samples);
            }
            self.fed_all.lock().unwrap().extend_from_slice(samples);
        }

        fn is_ready(&self, _rec: &Self::Recognizer, _stream: &Self::Stream) -> bool {
            false
        }

        fn decode(&self, _rec: &Self::Recognizer, _stream: &Self::Stream) {}

        fn input_finished(&self, stream: &Self::Stream) {
            stream.finished.store(true, Ordering::Release);
        }

        fn get_result_text(&self, rec: &Self::Recognizer, stream: &Self::Stream) -> String {
            let n = *stream.samples_fed.lock().unwrap();
            format!("ok:{}:{n}", rec.dir.file_name().unwrap().to_string_lossy())
        }

        fn read_phys_footprint_bytes(&self) -> Option<u64> {
            let v = self.phys_bytes.load(Ordering::Acquire);
            (v > 0).then_some(v)
        }
    }

    #[tokio::test]
    async fn cross_mode_hot_reuse_and_model_dir_switch_reload() {
        let dir_a = TempModelDir::new("a");
        let dir_b = TempModelDir::new("b");
        let backend = MockBackend::new();
        let cfg = LocalAsrConfig {
            model_dir: Some(dir_a.0.clone()),
            tail_zero_pad_samples: 0,
            idle_unload_timeout: Duration::from_secs(60),
            ..LocalAsrConfig::default()
        };
        let mgr = LocalAsrManager::with_backend(cfg, backend.clone()).unwrap();

        // Session 1: mic (4,096 lag) on dir_a -> cold load
        let mut s1 = mgr
            .start_session_with_params(LocalAsrSessionParams::mic(Some(dir_a.0.clone())))
            .unwrap();
        s1.send(LocalAsrInput::SpeechStart {
            seg_seq: 1,
            segment_id: "seg-000001".into(),
            start_ms: 0,
        })
        .await
        .unwrap();
        // 2,560 + 4,096 = 6,656 -> triggers 1 interim feed of 2,560 samples (retaining 4,096 lag)
        s1.send(LocalAsrInput::AudioChunk {
            pcm_s16le: vec![100; 6_656],
        })
        .await
        .unwrap();
        s1.send(LocalAsrInput::SpeechEnd {
            end_ms: 300,
            trim_tail_samples: 0,
            split_tail_samples: 4_096,
        })
        .await
        .unwrap();
        s1.finish_input();
        let mut finals1 = Vec::new();
        while let Some(ev) = s1.recv_event().await {
            if let LocalAsrEvent::Final { trimmed_pcm, .. } = ev {
                finals1.push(trimmed_pcm.len());
            }
        }
        assert_eq!(finals1, vec![2_560]);
        assert_eq!(mgr.stats().load_count, 1);
        assert_eq!(mgr.stats().hot_reuse_count, 0);

        // Session 2: audio (4096 lag) on SAME dir_a -> 0 ms hot reuse!
        let mut s2 = mgr
            .start_session_with_params(LocalAsrSessionParams::audio(Some(dir_a.0.clone())))
            .unwrap();
        s2.send(LocalAsrInput::SpeechStart {
            seg_seq: 1,
            segment_id: "seg-000001".into(),
            start_ms: 0,
        })
        .await
        .unwrap();
        // 2560 + 4096 = 6656 -> retains 4096 lag and withdraws cleanly on 4096 split
        s2.send(LocalAsrInput::AudioChunk {
            pcm_s16le: vec![200; 6_656],
        })
        .await
        .unwrap();
        s2.send(LocalAsrInput::SpeechEnd {
            end_ms: 400,
            trim_tail_samples: 0,
            split_tail_samples: 4_096,
        })
        .await
        .unwrap();
        s2.finish_input();
        let mut finals2 = Vec::new();
        while let Some(ev) = s2.recv_event().await {
            if let LocalAsrEvent::Final { trimmed_pcm, .. } = ev {
                finals2.push(trimmed_pcm.len());
            }
        }
        assert_eq!(finals2, vec![2_560]);
        assert_eq!(mgr.stats().load_count, 1);
        assert_eq!(mgr.stats().hot_reuse_count, 1);

        // Session 3: switch models_dir to dir_b -> MUST unload dir_a and load dir_b!
        let mut s3 = mgr
            .start_session_with_params(LocalAsrSessionParams::audio(Some(dir_b.0.clone())))
            .unwrap();
        s3.send(LocalAsrInput::SpeechStart {
            seg_seq: 1,
            segment_id: "seg-000001".into(),
            start_ms: 0,
        })
        .await
        .unwrap();
        s3.send(LocalAsrInput::AudioChunk {
            pcm_s16le: vec![300; 1_600],
        })
        .await
        .unwrap();
        s3.send(LocalAsrInput::SpeechEnd {
            end_ms: 100,
            trim_tail_samples: 0,
            split_tail_samples: 0,
        })
        .await
        .unwrap();
        s3.finish_input();
        while s3.recv_event().await.is_some() {}
        assert_eq!(mgr.stats().load_count, 2);
        assert_eq!(mgr.stats().unload_count, 1);

        mgr.shutdown();
        assert!(!mgr.is_loaded());
    }

    /// Mic-mode stream lag is aligned with the VAD `MAX_VALLEY_LOOKBACK_FRAMES = 8` (4,096 samples).
    #[test]
    fn mic_stream_lag_aligned_with_vad_valley_window() {
        assert_eq!(MIC_LOCAL_ASR_STREAM_LAG_SAMPLES, 4_096);
        assert_eq!(MIC_LOCAL_ASR_STREAM_LAG_SAMPLES, 8 * 512);
        assert_eq!(
            MIC_LOCAL_ASR_STREAM_LAG_SAMPLES,
            crate::mic::vad::MAX_VALLEY_LOOKBACK_FRAMES * crate::mic::vad::VAD_FRAME_SAMPLES
        );
        assert_eq!(
            LocalAsrSessionParams::mic(None).stream_lag_samples,
            MIC_LOCAL_ASR_STREAM_LAG_SAMPLES
        );
        assert_eq!(
            LocalAsrSessionParams::audio(None).stream_lag_samples,
            AUDIO_LOCAL_ASR_STREAM_LAG_SAMPLES
        );
    }

    async fn recv_final(sess: &mut LocalAsrSession) -> LocalAsrEvent {
        loop {
            let ev = sess.recv_event().await.expect("session closed before Final");
            if matches!(ev, LocalAsrEvent::Final { .. }) {
                return ev;
            }
        }
    }

    /// `SetSilenceHold(true)` keeps all tentative trailing frames retractable so `SpeechEnd`
    /// withdraws 100% of the VAD-trimmed tail noise before the 1,000 ms zero-padding flush.
    #[tokio::test]
    async fn silence_hold_prevents_any_trimmed_tail_noise_from_reaching_the_backend() {
        const SPEECH: f32 = 0.25;
        const NOISE: f32 = -0.75;

        let dir = TempModelDir::new("hold");
        let backend = MockBackend::new();
        let cfg = LocalAsrConfig {
            model_dir: Some(dir.0.clone()),
            ..LocalAsrConfig::default()
        };
        let mgr = LocalAsrManager::with_backend(cfg, backend.clone()).unwrap();
        let mut sess = mgr
            .start_session_with_params(LocalAsrSessionParams::mic(Some(dir.0.clone())))
            .unwrap();

        let push_chunk = LOCAL_ASR_PUSH_CHUNK_SAMPLES;
        let lag = MIC_LOCAL_ASR_STREAM_LAG_SAMPLES;
        // 2,560 + 4,096 + 1,000 = 7,656 speech samples -> one interim feed of 3,560.
        let speech_len = push_chunk + lag + 1_000;

        for (idx, tail_frames) in [14usize, 34usize].into_iter().enumerate() {
            let seg_seq = idx as u64 + 1;
            backend.fed_all.lock().unwrap().clear();
            backend.fed_before_finish.lock().unwrap().clear();
            backend.accepted_before_finish.lock().unwrap().clear();

            sess.send(LocalAsrInput::SpeechStart {
                seg_seq,
                segment_id: format!("seg-{seg_seq:06}"),
                start_ms: 0,
            })
            .await
            .unwrap();
            sess.send(LocalAsrInput::AudioChunk {
                pcm_s16le: vec![(SPEECH * 32767.0) as i16; speech_len],
            })
            .await
            .unwrap();
            // VAD entered MaybeSilence: hold incremental feeding.
            sess.send(LocalAsrInput::SetSilenceHold(true)).await.unwrap();

            let tail_samples = tail_frames * 512;
            sess.send(LocalAsrInput::AudioChunk {
                pcm_s16le: vec![(NOISE * 32767.0) as i16; tail_samples],
            })
            .await
            .unwrap();
            sess.send(LocalAsrInput::SpeechEnd {
                end_ms: 900,
                trim_tail_samples: tail_samples,
                split_tail_samples: 0,
            })
            .await
            .unwrap();

            match recv_final(&mut sess).await {
                LocalAsrEvent::Final { trimmed_pcm, .. } => {
                    assert_eq!(
                        trimmed_pcm.len(),
                        speech_len,
                        "trimmed_pcm must withdraw all {tail_samples} tail-noise samples"
                    );
                }
                _ => unreachable!(),
            }

            let fed = backend.fed_before_finish.lock().unwrap().clone();
            // `input_finished` is called AFTER the 1,000 ms zero pad, so it is included here.
            assert_eq!(
                fed.len(),
                speech_len + LOCAL_ASR_TAIL_ZERO_PAD_SAMPLES,
                "only the {speech_len} held speech samples may precede the 1,000 ms zero pad"
            );
            assert!(
                fed[..speech_len].iter().all(|&s| (s - SPEECH).abs() < 1e-3),
                "zero of the {tail_samples} trimmed tail-noise samples may reach the recognizer"
            );
            assert!(
                fed[speech_len..].iter().all(|&s| s == 0.0),
                "the final tail must be exactly 1,000 ms of zeros"
            );

            let all = backend.fed_all.lock().unwrap().clone();
            assert_eq!(all.len(), fed.len());
        }

        sess.finish_input();
        while sess.recv_event().await.is_some() {}
        mgr.shutdown();
    }

    /// `SetSilenceHold(true) -> SetSilenceHold(false)` flushes every held frame (zero dropped audio).
    #[tokio::test]
    async fn silence_hold_resume_flushes_all_held_frames() {
        const SPEECH: f32 = 0.25;
        const NOISE: f32 = -0.75;

        let dir = TempModelDir::new("resume");
        let backend = MockBackend::new();
        let cfg = LocalAsrConfig {
            model_dir: Some(dir.0.clone()),
            ..LocalAsrConfig::default()
        };
        let mgr = LocalAsrManager::with_backend(cfg, backend.clone()).unwrap();
        let mut sess = mgr
            .start_session_with_params(LocalAsrSessionParams::mic(Some(dir.0.clone())))
            .unwrap();

        let push_chunk = LOCAL_ASR_PUSH_CHUNK_SAMPLES;
        let lag = MIC_LOCAL_ASR_STREAM_LAG_SAMPLES;
        let speech_len = push_chunk + lag + 1_000;
        sess.send(LocalAsrInput::SpeechStart {
            seg_seq: 1,
            segment_id: "seg-000001".into(),
            start_ms: 0,
        })
        .await
        .unwrap();
        sess.send(LocalAsrInput::AudioChunk {
            pcm_s16le: vec![(SPEECH * 32767.0) as i16; speech_len],
        })
        .await
        .unwrap();
        sess.send(LocalAsrInput::SetSilenceHold(true)).await.unwrap();

        // 14 frames (448 ms) of intra-sentence audio held while the VAD was undecided.
        let held = 14 * 512;
        sess.send(LocalAsrInput::AudioChunk {
            pcm_s16le: vec![(NOISE * 32767.0) as i16; held],
        })
        .await
        .unwrap();

        // Speech resumed -> hold released -> every held frame is flushed with zero loss.
        sess.send(LocalAsrInput::SetSilenceHold(false)).await.unwrap();
        sess.send(LocalAsrInput::SpeechEnd {
            end_ms: 1_400,
            trim_tail_samples: 0,
            split_tail_samples: 0,
        })
        .await
        .unwrap();

        match recv_final(&mut sess).await {
            LocalAsrEvent::Final { trimmed_pcm, .. } => {
                assert_eq!(trimmed_pcm.len(), speech_len + held);
            }
            _ => unreachable!(),
        }

        let fed = backend.fed_before_finish.lock().unwrap().clone();
        assert_eq!(
            fed.len(),
            speech_len + held + LOCAL_ASR_TAIL_ZERO_PAD_SAMPLES,
            "resume must flush all {held} held samples with zero dropped audio"
        );
        assert!(
            fed[..speech_len].iter().all(|&s| (s - SPEECH).abs() < 1e-3),
            "speech samples must stay first and unmodified"
        );
        assert_eq!(
            fed[speech_len..speech_len + held]
                .iter()
                .filter(|&&s| (s - NOISE).abs() < 1e-3)
                .count(),
            held,
            "every held frame must be preserved in order"
        );
        assert!(
            fed[speech_len + held..].iter().all(|&s| s == 0.0),
            "the trailing 1,000 ms zero pad must stay last"
        );

        sess.finish_input();
        while sess.recv_event().await.is_some() {}
        mgr.shutdown();
    }
}
