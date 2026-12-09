//! D2: Dedicated OS-thread Silero VAD v6.3 ONNX runtime & utterance segmentation state machine.
//!
//! Depends on `crate::audio` (`CleanAudioFrame` + the shared causal GTCRN sidechain wrapper
//! [`OnlineSpeechDenoiser`]) and `crate::smart_turn` (Pipecat Smart Turn v3.2 semantic
//! end-of-turn predictor). ZERO FFI/ORT duplication: the GTCRN `sherpa-onnx` wrapper and the
//! static ORT `SmartTurnPredictor` are reused verbatim.
//!
//! Architectural invariants:
//! - **GTCRN sidechain isolation**: GTCRN denoises a sidechain copy scored exclusively by Silero
//!   VAD; downstream ASR (and Smart Turn) receives the exact 256-sample group-delay-aligned,
//!   artifact-free `sonora`-clean raw PCM (`raw_delay_fifo` 1:1 with `denoised_accum`).
//! - **Graceful degradation**: when `gtcrn_simple.onnx` is absent (or `gtcrn_enabled == false`)
//!   the sidechain is bypassed with zero delay and one non-fatal
//!   `VadEvent::Diagnostic { code: "gtcrn_unavailable" }`; when `smart-turn-v3.2-cpu.onnx` is
//!   absent the semantic judge degrades to the fixed 640 ms Hangover.
//! - **Adaptive `p_floor` + 4 s confirmed-silence reset**: the 20th-percentile noise-floor
//!   probability baseline (always computed on `Silence` frames below `release_prob`) drives
//!   `trigger`/`release` thresholds; 4 s of confirmed silence (30 s cooldown) atomically resets
//!   Silero LSTM + GTCRN recurrent state while preserving `p_floor`.
//! - **Zero lost audio**: `pre_roll` effective capacity covers the maximum `trim_frames`
//!   handover so the 128 ms `pre_roll` black hole is impossible (also for the 40-frame extended
//!   Smart Turn handover via `maybe_silence_tail`).

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::thread::{self, JoinHandle};

use thiserror::Error;

use super::audio::CleanAudioFrame;
pub use crate::audio::vad::{
    GTCRN_FRAME_SHIFT_SAMPLES, GTCRN_UNAVAILABLE_CODE, OnlineSpeechDenoiser,
};
pub use crate::silero::{CompiledSileroModel, SileroError, SileroVadRunner};

/// Required sample rate for `silero_vad_16k.onnx` (Hz).
pub const VAD_SAMPLE_RATE: u32 = crate::silero::SILERO_SAMPLE_RATE;
/// Silero VAD streaming chunk size (512 samples @ 16 kHz = 32.000 ms).
pub const VAD_FRAME_SAMPLES: usize = crate::silero::SILERO_FRAME_SAMPLES;
/// Exact duration of one 512-sample frame at 16 kHz (ms).
pub const VAD_FRAME_MS: u64 = 32;
/// Number of trailing frames handed from a `SoftCut` tail into the next segment's Pre-roll (64 ms).
const SOFT_CUT_HANDOVER_FRAMES: usize = 2;
/// Continuous monologue soft-cut threshold (`8,000 ms = 8 s`).
pub const DEFAULT_SOFT_CUT_MS: u64 = 8_000;
/// Hard cap on continuous utterance duration before valley split (`12,000 ms = 12 s`).
pub const DEFAULT_MAX_UTTERANCE_MS: u64 = 12_000;
/// Lower bound for dynamic HTTP-413 window reduction (6 s).
pub const MIN_MAX_UTTERANCE_MS: u64 = 6_000;
/// Probability-valley lookback window (`8 * 32 ms = 256 ms = 4,096` samples @ 16 kHz).
pub const DEFAULT_VALLEY_WINDOW_FRAMES: usize = 8;
/// Hard upper bound on `HardCapValley` lookback frames (`8 * 512 = 4,096` samples), aligned with
/// `MIC_LOCAL_ASR_STREAM_LAG_SAMPLES = 4_096`.
pub const MAX_VALLEY_LOOKBACK_FRAMES: usize = 8;
/// Hard-cut leading overlap for cloud-only overlap dedup (`0.5 s = 8,000` samples @ 16 kHz).
pub const HARD_CUT_OVERLAP_SAMPLES: usize = 8_000;
/// Independent Pre-roll ring length (`16 * 32 ms = 512 ms`) — large enough that the maximum
/// Hangover `trim` handover never drops a single sample (zero 128 ms lost-audio hole).
pub const DEFAULT_PRE_ROLL_FRAMES: usize = 16;
/// Trailing silence frames required in `MaybeSilence` before the one-shot Smart Turn judge runs
/// (`12 * 32 ms = 384 ms`).
pub const SMART_TURN_TRIGGER_FRAMES: usize = 12;
/// Minimum accumulated effective speech duration before Smart Turn may judge (`384 ms`).
pub const SMART_TURN_MIN_SPEECH_MS: u64 = 384;
/// Extended Hangover ceiling when Smart Turn judges the utterance unfinished (`40 * 32 ms = 1,280 ms`).
pub const SMART_TURN_EXTENDED_HANGOVER_FRAMES: usize = 40;
/// Segments shorter than this (`256 ms`) are candidate transient noise.
pub const TRANSIENT_NOISE_MAX_SPEECH_MS: u64 = 256;
/// Segments whose peak Silero probability stays below this are candidate transient noise.
pub const TRANSIENT_NOISE_MAX_PEAK_PROB: f32 = 0.72;
/// Rolling adaptive `p_floor` window (`125 * 32 ms = 4,000 ms`).
pub const P_FLOOR_WINDOW_FRAMES: usize = 125;
/// Confirmed silence frames required for the periodic LSTM/GTCRN reset (`125 * 32 ms = 4 s`).
pub const DEFAULT_SILENCE_RESET_FRAMES: usize = 125;
/// Cooldown between periodic silence resets (`30,000 ms = 30 s`).
pub const DEFAULT_SILENCE_RESET_COOLDOWN_MS: u64 = 30_000;
/// Active-utterance PCM tail cap fed to Smart Turn (`8 s = 128,000` samples @ 16 kHz).
pub const SEGMENT_PCM_TAIL_SAMPLES: usize = crate::smart_turn::SMART_TURN_WINDOW_SAMPLES;

/// Reason a speech segment ended in D2 VAD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechEndReason {
    Hangover,
    SoftCut,
    HardCapValley,
    SessionStop,
}

/// Semantic completion judge seam (Pipecat Smart Turn v3.2 in production, deterministic mocks in
/// unit tests). Implemented directly for [`crate::smart_turn::SmartTurnPredictor`].
pub trait TurnPredictor: Send {
    /// Completion probability in `[0.0, 1.0]` for the trailing ≤ 8 s of 16 kHz mono `i16` PCM.
    /// `>= 0.50` means the speaker finished the turn.
    fn predict_completion_prob(&mut self, pcm_16k_i16: &[i16]) -> Result<f32, String>;
}

impl TurnPredictor for crate::smart_turn::SmartTurnPredictor {
    fn predict_completion_prob(&mut self, pcm_16k_i16: &[i16]) -> Result<f32, String> {
        crate::smart_turn::SmartTurnPredictor::predict_completion_prob(self, pcm_16k_i16)
            .map_err(|err| err.to_string())
    }
}

/// Output event emitted by D2 VAD to the orchestration layer.
#[derive(Debug, Clone)]
pub enum VadEvent {
    SpeechStart {
        start_ms: u64,
    },
    AudioChunk {
        pcm_s16le: Vec<i16>,
        ts_ms: u64,
    },
    /// Emitted on `Speech -> MaybeSilence` (`active: true`) and `MaybeSilence -> Speech`
    /// (`active: false`) so `local_asr` pauses feeding tail silence frames into the streaming
    /// Paraformer recognizer while the end-of-turn decision is undecided.
    SilenceHold {
        active: bool,
    },
    SpeechEnd {
        end_ms: u64,
        reason: SpeechEndReason,
        trim_tail_samples: usize,
        split_tail_samples: usize,
        /// Peak Silero probability observed across this segment's non-Pre-roll frames.
        peak_speech_prob: f32,
        /// Accumulated effective speech duration (ms) excluding Pre-roll and `MaybeSilence` frames.
        effective_speech_ms: u64,
        /// Strictly for `HardCapValley`: up to 0.5 s (`8,000` samples) of raw PCM ending at the
        /// valley boundary, prepended to the **cloud** ASR copy only (never to local ASR).
        hard_cut_overlap_pcm: Vec<i16>,
    },
    /// Non-fatal diagnostic notice (e.g. `gtcrn_unavailable` when degrading to raw pass-through).
    Diagnostic {
        code: String,
        message: String,
    },
    /// Emitted when confirmed 4 s silence triggered an atomic Silero LSTM + GTCRN reset.
    SilenceReset {
        ts_ms: u64,
    },
}

/// `true` when a segment is a short, low-confidence transient noise burst (never real speech).
#[inline]
pub fn is_transient_noise_segment(effective_speech_ms: u64, peak_speech_prob: f32) -> bool {
    effective_speech_ms < TRANSIENT_NOISE_MAX_SPEECH_MS
        && peak_speech_prob < TRANSIENT_NOISE_MAX_PEAK_PROB
}

/// Errors produced when loading or executing the Silero VAD ONNX model.
#[derive(Debug, Error)]
pub enum VadError {
    #[error(transparent)]
    Silero(#[from] SileroError),
    #[error("failed to spawn dedicated VAD OS thread: {0}")]
    ThreadSpawn(#[from] std::io::Error),
}

/// Configuration parameters for the D2 VAD state machine, GTCRN sidechain and Smart Turn v3.2.
#[derive(Debug, Clone)]
pub struct VadConfig {
    /// Path to `silero_vad_16k.onnx`.
    pub model_path: PathBuf,
    /// Minimum short-term RMS frame energy (dBFS) noise floor required to trigger onset.
    /// Sustain/release paths trust Silero v6.3 scale-invariant probability without a hard energy veto.
    /// Default: `-68.0`.
    pub min_energy_dbfs: f32,
    /// Base Silero speech trigger probability threshold (adaptive `p_floor` floor). Default: `0.50`.
    pub base_trigger_prob: f32,
    /// Elevated Silero trigger threshold when `far_active && !aec_converged`. Default: `0.75`.
    pub echo_guard_trigger_prob: f32,
    /// Silero probability threshold below which a frame counts as silence/pause. Default: `0.35`.
    pub release_prob: f32,
    /// Triggered 32 ms frames required within a `(onset_confirm_frames + 1)`-frame hysteresis window
    /// to confirm speech onset (`3` hits within up to `4` frames = `96–128 ms`).
    pub onset_confirm_frames: usize,
    /// Pre-onset rolling Pre-roll length in 32 ms frames (`16 = 512 ms`).
    pub pre_roll_frames: usize,
    /// Trailing silence frames required to end an utterance via Hangover (`20 = 640 ms`).
    pub hangover_frames: usize,
    /// Trailing silence margin kept after speech end (`6 = 192 ms`).
    pub keep_tail_frames: usize,
    /// Continuous monologue soft-cut threshold (`8,000 ms = 8 s`).
    pub soft_cut_ms: u64,
    /// Brief breath-pause silence frames required to trigger `SoftCut` (`8 = 256 ms`).
    pub soft_cut_pause_frames: usize,
    /// Probability/energy valley lookback window in 32 ms frames (`8 = 256 ms = 4,096` samples).
    pub valley_window_frames: usize,
    /// Enable the optional GTCRN sidechain speech enhancement for Silero VAD. Default: `true`.
    pub gtcrn_enabled: bool,
    /// Explicit GTCRN model path override (`None` resolves via `ModelAssetPaths`).
    pub gtcrn_model_path: Option<PathBuf>,
    /// CPU thread count for the GTCRN sidechain (`1` recommended; RTF ~0.044 on M2 Pro).
    pub gtcrn_threads: i32,
    /// Enable Pipecat Smart Turn v3.2 semantic end-of-turn detection. Default: `true`.
    pub smart_turn_enabled: bool,
    /// Explicit `smart-turn-v3.2-cpu.onnx` path override.
    pub smart_turn_model_path: Option<PathBuf>,
    /// Trailing silence frames in `MaybeSilence` before the one-shot Smart Turn judge runs.
    pub smart_turn_trigger_frames: usize,
    /// Minimum accumulated effective speech duration before Smart Turn may judge.
    pub smart_turn_min_effective_speech_ms: u64,
    /// Completion probability (`>=` this means the turn is finished). Default: `0.50`.
    pub smart_turn_threshold: f32,
    /// Extended Hangover ceiling when Smart Turn judges the utterance unfinished.
    pub smart_turn_extended_hangover_frames: usize,
    /// Confirmed silence frames required for the periodic LSTM/GTCRN reset (`125 = 4,000 ms`).
    pub silence_reset_frames: usize,
    /// Cooldown between periodic silence resets (`30,000 ms`).
    pub silence_reset_cooldown_ms: u64,
}

impl VadConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            min_energy_dbfs: -68.0,
            base_trigger_prob: 0.50,
            echo_guard_trigger_prob: 0.75,
            release_prob: 0.35,
            onset_confirm_frames: 3,   // 96 ms nominal (3 hits in up to 4-frame hysteresis window)
            pre_roll_frames: DEFAULT_PRE_ROLL_FRAMES, // 512 ms (no 128 ms lost-audio hole)
            hangover_frames: 20,       // 640 ms (avoids splitting natural Chinese/Cantonese pauses)
            keep_tail_frames: 6,       // 192 ms tail margin -> typical Hangover trim = 14 * 512
            soft_cut_ms: DEFAULT_SOFT_CUT_MS, // 8 s
            soft_cut_pause_frames: 8,  // 256 ms
            valley_window_frames: DEFAULT_VALLEY_WINDOW_FRAMES, // 8 = 256 ms = 4,096 samples
            gtcrn_enabled: true,
            gtcrn_model_path: None,
            gtcrn_threads: 1,
            smart_turn_enabled: true,
            smart_turn_model_path: None,
            smart_turn_trigger_frames: SMART_TURN_TRIGGER_FRAMES, // 384 ms
            smart_turn_min_effective_speech_ms: SMART_TURN_MIN_SPEECH_MS, // 384 ms
            smart_turn_threshold: crate::smart_turn::SMART_TURN_DEFAULT_THRESHOLD, // 0.50
            smart_turn_extended_hangover_frames: SMART_TURN_EXTENDED_HANGOVER_FRAMES, // 1,280 ms
            silence_reset_frames: DEFAULT_SILENCE_RESET_FRAMES, // 4,000 ms
            silence_reset_cooldown_ms: DEFAULT_SILENCE_RESET_COOLDOWN_MS, // 30,000 ms
        }
    }
}

/// Fixed-size 32 ms buffered frame held in Pre-roll / `MAYBE_SPEECH` queues.
#[derive(Clone)]
struct BufferedFrame {
    frame_idx: u64,
    ts_ms: u64,
    rms: f32,
    prob: f32,
    /// `prob >= effective_release` (counts toward `effective_speech_ms`).
    is_speech: bool,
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

/// Complete D2 VAD utterance segmentation state machine combining Silero v6.3 ONNX, an optional
/// causal GTCRN sidechain with exact 256-sample group-delay raw PCM alignment, adaptive `p_floor`,
/// 4 s confirmed-silence LSTM/GTCRN reset, 640 ms Hangover with lossless tail-to-Pre-roll handover,
/// Pipecat Smart Turn v3.2 semantic end-of-turn detection, 8 s `SoftCut`, and 12 s
/// `HardCapValley` composite valley split with 0.5 s cloud-only hard-cut overlap.
pub struct VadEngine {
    config: VadConfig,
    runner: SileroVadRunner,
    gtcrn: Option<OnlineSpeechDenoiser>,
    gtcrn_diagnostic_notice: Option<String>,
    turn_predictor: Option<Box<dyn TurnPredictor>>,
    max_utterance_ms: Arc<AtomicU64>,

    // GTCRN sidechain & exact group-delay alignment (invariant: denoised_accum.len() == raw_accum.len()).
    gtcrn_in_buf: VecDeque<f32>,
    raw_delay_fifo: VecDeque<(f32, bool, bool)>,
    denoised_accum: VecDeque<f32>,
    raw_accum: VecDeque<f32>,
    raw_flags_accum: VecDeque<(bool, bool)>,
    gtcrn_hop_scratch: Vec<f32>,
    gtcrn_out_scratch: Vec<f32>,

    // Core segmentation state machine.
    state: VadState,
    /// Monotonic 32 ms frame index since session start.
    next_frame_idx: u64,
    /// Last frame index actually kept at the end of a prior segment.
    last_cut_frame_idx: Option<u64>,
    /// Start timestamp (ms) of the currently active utterance.
    current_start_ms: u64,
    /// Number of 32 ms frames emitted into the current active utterance (incl. Pre-roll).
    active_frames: usize,
    /// Number of frames that count as effective speech (excludes Pre-roll / `MaybeSilence`).
    effective_speech_frames: usize,
    /// Peak Silero probability across the segment's non-Pre-roll frames.
    current_peak_prob: f32,

    // Pre-roll, hysteresis staging, Hangover tail handover, valley ring & 0.5 s overlap ring.
    pre_roll: VecDeque<BufferedFrame>,
    maybe_speech: VecDeque<BufferedFrame>,
    maybe_silence_tail: VecDeque<BufferedFrame>,
    valley_ring: VecDeque<ValleyEntry>,
    recent_pcm_tail: VecDeque<(u64, [i16; VAD_FRAME_SAMPLES])>,
    /// Trailing ≤ 8 s of the active utterance fed to Smart Turn v3.2.
    segment_pcm_tail: VecDeque<i16>,

    // Smart Turn v3.2 end-of-turn state machine.
    smart_turn_checked: bool,
    effective_hangover_frames: usize,

    // Adaptive `p_floor` noise-floor baseline (preserved across silence resets).
    p_floor_window: VecDeque<f32>,

    // 4 s confirmed-silence periodic reset tracking.
    consecutive_silence_frames: usize,
    had_activity_since_reset: bool,
    last_reset_ts_ms: u64,
    silence_reset_count: u64,
}

impl VadEngine {
    /// Construct a `VadEngine`, loading the optional GTCRN sidechain (`config.gtcrn_enabled`) and
    /// the optional Smart Turn v3.2 predictor (`config.smart_turn_enabled`) with graceful
    /// degradation. Degradation notices are retrievable via [`Self::take_initial_diagnostic`].
    pub fn new(
        model: &CompiledSileroModel,
        config: VadConfig,
        max_utterance_ms: Arc<AtomicU64>,
    ) -> Self {
        let (gtcrn, gtcrn_diagnostic_notice) = if config.gtcrn_enabled {
            let resolved = match &config.gtcrn_model_path {
                Some(explicit) => Some(explicit.clone()),
                None => crate::audio::vad::resolve_gtcrn_model_path(),
            };
            match resolved {
                Some(path) => match OnlineSpeechDenoiser::new_gtcrn(&path, config.gtcrn_threads) {
                    Ok(denoiser) => (Some(denoiser), None),
                    Err(err) => (
                        None,
                        Some(format!(
                            "GTCRN 侧链初始化失败（{err}），已降级为直通 Silero VAD（可运行 M-x stenel-install 或 scripts/install.sh --models-only 修复）"
                        )),
                    ),
                },
                None => (
                    None,
                    Some(
                        "未检测到 GTCRN 侧链模型 gtcrn_simple.onnx，已降级为直通 Silero VAD（可运行 M-x stenel-install 或 scripts/install.sh --models-only 下载增强抗噪切分）"
                            .to_owned(),
                    ),
                ),
            }
        } else {
            (None, None)
        };

        let turn_predictor: Option<Box<dyn TurnPredictor>> = if config.smart_turn_enabled {
            crate::smart_turn::SmartTurnPredictor::try_load_optional(
                config.smart_turn_model_path.as_deref(),
            )
            .map(|p| Box::new(p) as Box<dyn TurnPredictor>)
        } else {
            None
        };

        let hangover_frames = config.hangover_frames;
        let pre_cap = config
            .pre_roll_frames
            .max(config.hangover_frames.saturating_sub(config.keep_tail_frames))
            .max(1);
        let maybe_cap = config.onset_confirm_frames.saturating_add(1).max(8);
        let silence_tail_cap = config
            .smart_turn_extended_hangover_frames
            .max(config.hangover_frames)
            .max(config.soft_cut_pause_frames)
            .max(SOFT_CUT_HANDOVER_FRAMES)
            .max(1);
        let valley_cap = config.valley_window_frames.max(MAX_VALLEY_LOOKBACK_FRAMES);
        let recent_pcm_cap = valley_cap + HARD_CUT_OVERLAP_SAMPLES.div_ceil(VAD_FRAME_SAMPLES) + 2;

        Self {
            config,
            runner: SileroVadRunner::new(model),
            gtcrn,
            gtcrn_diagnostic_notice,
            turn_predictor,
            max_utterance_ms,
            gtcrn_in_buf: VecDeque::with_capacity(1024),
            raw_delay_fifo: VecDeque::with_capacity(1536),
            denoised_accum: VecDeque::with_capacity(1536),
            raw_accum: VecDeque::with_capacity(1536),
            raw_flags_accum: VecDeque::with_capacity(1536),
            gtcrn_hop_scratch: Vec::with_capacity(512),
            gtcrn_out_scratch: Vec::with_capacity(1024),
            state: VadState::Silence,
            next_frame_idx: 0,
            last_cut_frame_idx: None,
            current_start_ms: 0,
            active_frames: 0,
            effective_speech_frames: 0,
            current_peak_prob: 0.0,
            pre_roll: VecDeque::with_capacity(pre_cap + 1),
            maybe_speech: VecDeque::with_capacity(maybe_cap + 1),
            maybe_silence_tail: VecDeque::with_capacity(silence_tail_cap + 1),
            valley_ring: VecDeque::with_capacity(valley_cap + 1),
            recent_pcm_tail: VecDeque::with_capacity(recent_pcm_cap + 1),
            segment_pcm_tail: VecDeque::with_capacity(SEGMENT_PCM_TAIL_SAMPLES + VAD_FRAME_SAMPLES),
            smart_turn_checked: false,
            effective_hangover_frames: hangover_frames,
            p_floor_window: VecDeque::with_capacity(P_FLOOR_WINDOW_FRAMES + 1),
            consecutive_silence_frames: 0,
            had_activity_since_reset: false,
            last_reset_ts_ms: 0,
            silence_reset_count: 0,
        }
    }

    /// Inject (or clear) the semantic completion judge used by unit tests.
    pub fn set_turn_predictor(&mut self, predictor: Option<Box<dyn TurnPredictor>>) {
        self.turn_predictor = predictor;
    }

    /// Builder-style variant of [`Self::set_turn_predictor`].
    pub fn with_turn_predictor(mut self, predictor: Box<dyn TurnPredictor>) -> Self {
        self.turn_predictor = Some(predictor);
        self
    }

    /// Returns `true` if the GTCRN sidechain speech denoiser is loaded and active.
    pub fn is_gtcrn_active(&self) -> bool {
        self.gtcrn.is_some()
    }

    /// Returns `true` if a Smart Turn v3.2 semantic judge is loaded.
    pub fn has_turn_predictor(&self) -> bool {
        self.turn_predictor.is_some()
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

    /// Number of 4 s confirmed-silence resets performed in this session.
    pub fn silence_reset_count(&self) -> u64 {
        self.silence_reset_count
    }

    /// Accumulated effective speech duration (ms) of the active segment.
    #[inline]
    pub fn effective_speech_ms(&self) -> u64 {
        self.effective_speech_frames as u64 * VAD_FRAME_MS
    }

    /// Current adaptive 20th-percentile noise-floor probability baseline in `[0.0, 0.40]`.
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
        let release = self.effective_release(p_floor);
        (self.effective_base_trigger(p_floor, release), release)
    }

    #[inline]
    fn effective_release(&self, p_floor: f32) -> f32 {
        (p_floor + 0.15).clamp(self.config.release_prob, 0.60)
    }

    #[inline]
    fn effective_base_trigger(&self, p_floor: f32, release: f32) -> f32 {
        (p_floor + 0.33)
            .clamp(self.config.base_trigger_prob, 0.75)
            .max(release + 0.15)
    }

    /// Full hard reset of all state (used between independent tests).
    pub fn reset(&mut self) {
        self.runner.reset();
        if let Some(d) = self.gtcrn.as_mut() {
            d.reset();
        }
        self.clear_sidechain_buffers();
        self.state = VadState::Silence;
        self.next_frame_idx = 0;
        self.last_cut_frame_idx = None;
        self.current_start_ms = 0;
        self.active_frames = 0;
        self.effective_speech_frames = 0;
        self.current_peak_prob = 0.0;
        self.pre_roll.clear();
        self.maybe_speech.clear();
        self.maybe_silence_tail.clear();
        self.valley_ring.clear();
        self.recent_pcm_tail.clear();
        self.segment_pcm_tail.clear();
        self.smart_turn_checked = false;
        self.effective_hangover_frames = self.config.hangover_frames;
        self.p_floor_window.clear();
        self.consecutive_silence_frames = 0;
        self.had_activity_since_reset = false;
        self.last_reset_ts_ms = 0;
        self.silence_reset_count = 0;
    }

    fn clear_sidechain_buffers(&mut self) {
        self.gtcrn_in_buf.clear();
        self.raw_delay_fifo.clear();
        self.denoised_accum.clear();
        self.raw_accum.clear();
        self.raw_flags_accum.clear();
    }

    /// Ingest a 10 ms (160-sample @ 16 kHz) [`CleanAudioFrame`] from D1, emitting zero or more
    /// [`VadEvent`]s.
    pub fn process_clean_frame(
        &mut self,
        frame: &CleanAudioFrame,
        out: &mut Vec<VadEvent>,
    ) -> Result<(), VadError> {
        if let Some(diag) = self.take_initial_diagnostic() {
            out.push(diag);
        }

        if self.gtcrn.is_some() {
            self.push_with_gtcrn_sidechain(
                &frame.pcm_16k_f32,
                frame.far_active,
                frame.aec_converged,
                out,
            )?;
            return Ok(());
        }

        // Zero-delay pass-through (GTCRN missing / disabled).
        for &s in &frame.pcm_16k_f32 {
            self.raw_accum.push_back(s);
            self.raw_flags_accum
                .push_back((frame.far_active, frame.aec_converged));
        }
        self.run_raw_accumulator(out)
    }

    /// Directly ingest one raw 512-sample (32 ms) frame, bypassing the GTCRN accumulator — used
    /// by focused unit tests and degraded-mode callers.
    pub fn process_512_frame(
        &mut self,
        samples: &[f32; VAD_FRAME_SAMPLES],
        far_active: bool,
        aec_converged: bool,
        out: &mut Vec<VadEvent>,
    ) -> Result<f32, VadError> {
        if let Some(diag) = self.take_initial_diagnostic() {
            out.push(diag);
        }
        let prob = self.runner.infer_frame(samples)?;
        self.step_with_probability(samples, prob, far_active, aec_converged, out);
        Ok(prob)
    }

    /// Run every complete 512-sample raw frame through Silero VAD + the state machine.
    fn run_raw_accumulator(&mut self, out: &mut Vec<VadEvent>) -> Result<(), VadError> {
        while self.raw_accum.len() >= VAD_FRAME_SAMPLES {
            let mut raw_512 = [0.0f32; VAD_FRAME_SAMPLES];
            for slot in raw_512.iter_mut() {
                *slot = self.raw_accum.pop_front().unwrap_or(0.0);
            }
            // Conservative aggregation across the 3–4 overlapping 10 ms sub-frames:
            // far_active if ANY sub-frame had far audio; aec_converged only if ALL were converged.
            let mut far_active = false;
            let mut aec_converged = true;
            for _ in 0..VAD_FRAME_SAMPLES {
                if let Some((far, conv)) = self.raw_flags_accum.pop_front() {
                    far_active |= far;
                    aec_converged &= conv;
                }
            }
            let prob = self.runner.infer_frame(&raw_512)?;
            self.step_with_probability(&raw_512, prob, far_active, aec_converged, out);
        }
        Ok(())
    }

    /// Feed 10 ms raw samples through the GTCRN sidechain in `shift` (256-sample) hops, pairing the
    /// produced denoised samples 1:1 with `raw_delay_fifo` (sample + per-sample gating flags) so
    /// Silero scores `denoised_512` while downstream ASR receives exact group-delay-aligned
    /// artifact-free `raw_512`.
    fn push_with_gtcrn_sidechain(
        &mut self,
        samples: &[f32],
        far_active: bool,
        aec_converged: bool,
        out: &mut Vec<VadEvent>,
    ) -> Result<(), VadError> {
        self.gtcrn_in_buf.extend(samples.iter().copied());
        for &s in samples {
            self.raw_delay_fifo.push_back((s, far_active, aec_converged));
        }

        let shift = self
            .gtcrn
            .as_ref()
            .map_or(GTCRN_FRAME_SHIFT_SAMPLES, |d| {
                d.frame_shift_in_samples().max(1) as usize
            })
            .max(1);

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
                    VAD_SAMPLE_RATE as i32,
                    &mut self.gtcrn_out_scratch,
                )
            } else {
                0
            };

            let pop_n = produced.min(self.raw_delay_fifo.len());
            self.denoised_accum
                .extend(self.gtcrn_out_scratch[..pop_n].iter().copied());
            for _ in 0..pop_n {
                if let Some((raw_s, far, conv)) = self.raw_delay_fifo.pop_front() {
                    self.raw_accum.push_back(raw_s);
                    self.raw_flags_accum.push_back((far, conv));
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
            let mut far_active = false;
            let mut aec_converged = true;
            for _ in 0..VAD_FRAME_SAMPLES {
                if let Some((far, conv)) = self.raw_flags_accum.pop_front() {
                    far_active |= far;
                    aec_converged &= conv;
                }
            }
            // Sidechain isolation: Silero scores `denoised_512`; ASR/Smart Turn receive `raw_512`.
            let prob = self.runner.infer_frame(&denoised_512)?;
            self.step_with_probability(&raw_512, prob, far_active, aec_converged, out);
        }

        Ok(())
    }

    /// Drain GTCRN STFT priming tail + residual raw samples on upstream channel closure.
    fn flush_gtcrn_tail(&mut self, out: &mut Vec<VadEvent>) -> Result<(), VadError> {
        if self.gtcrn.is_none() {
            return Ok(());
        }

        if !self.gtcrn_in_buf.is_empty() {
            self.gtcrn_hop_scratch.clear();
            while let Some(s) = self.gtcrn_in_buf.pop_front() {
                self.gtcrn_hop_scratch.push(s);
            }
            self.gtcrn_out_scratch.clear();
            let produced = if let Some(d) = self.gtcrn.as_mut() {
                d.run_into(
                    &self.gtcrn_hop_scratch,
                    VAD_SAMPLE_RATE as i32,
                    &mut self.gtcrn_out_scratch,
                )
            } else {
                0
            };
            let pop_n = produced.min(self.raw_delay_fifo.len());
            self.denoised_accum
                .extend(self.gtcrn_out_scratch[..pop_n].iter().copied());
            for _ in 0..pop_n {
                if let Some((raw_s, far, conv)) = self.raw_delay_fifo.pop_front() {
                    self.raw_accum.push_back(raw_s);
                    self.raw_flags_accum.push_back((far, conv));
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
            if let Some((raw_s, far, conv)) = self.raw_delay_fifo.pop_front() {
                self.raw_accum.push_back(raw_s);
                self.raw_flags_accum.push_back((far, conv));
            }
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
            let mut far_active = false;
            let mut aec_converged = true;
            for _ in 0..VAD_FRAME_SAMPLES {
                if let Some((far, conv)) = self.raw_flags_accum.pop_front() {
                    far_active |= far;
                    aec_converged &= conv;
                }
            }
            let prob = self.runner.infer_frame(&denoised_512)?;
            self.step_with_probability(&raw_512, prob, far_active, aec_converged, out);
        }

        // Move any residual un-flushed raw samples so the Speech tail loses zero samples.
        while let Some((raw_s, far, conv)) = self.raw_delay_fifo.pop_front() {
            self.raw_accum.push_back(raw_s);
            self.raw_flags_accum.push_back((far, conv));
        }
        self.denoised_accum.clear();
        Ok(())
    }

    /// Flush any active utterance (`SPEECH` or `MAYBE_SILENCE`) when the upstream `audio -> vad`
    /// channel closes.
    pub fn flush_session_stop(&mut self, out: &mut Vec<VadEvent>) {
        let _ = self.flush_gtcrn_tail(out);

        match self.state {
            VadState::Silence | VadState::MaybeSpeech { .. } => {
                // Unconfirmed onset or already silent: emit nothing.
                self.maybe_speech.clear();
                self.maybe_silence_tail.clear();
                self.pre_roll.clear();
                self.raw_accum.clear();
                self.raw_flags_accum.clear();
                self.state = VadState::Silence;
            }
            VadState::Speech => {
                // Emit leftover partial (< 512) samples so the tail word isn't clipped.
                let extra_ms = if !self.raw_accum.is_empty() {
                    let mut tail = Vec::with_capacity(self.raw_accum.len());
                    while let Some(s) = self.raw_accum.pop_front() {
                        tail.push(f32_to_i16(s));
                    }
                    self.raw_flags_accum.clear();
                    let ts_ms = self.next_frame_idx * VAD_FRAME_MS;
                    let ms = (tail.len() as u64 * 1000) / VAD_SAMPLE_RATE as u64;
                    out.push(VadEvent::AudioChunk {
                        pcm_s16le: tail,
                        ts_ms,
                    });
                    ms
                } else {
                    0
                };
                let end_ms = (self.next_frame_idx * VAD_FRAME_MS + extra_ms)
                    .max(self.current_start_ms);
                out.push(VadEvent::SpeechEnd {
                    end_ms,
                    reason: SpeechEndReason::SessionStop,
                    trim_tail_samples: 0,
                    split_tail_samples: 0,
                    peak_speech_prob: self.current_peak_prob,
                    effective_speech_ms: self.effective_speech_ms(),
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
                let end_ms = self
                    .next_frame_idx
                    .saturating_sub(trim_frames as u64)
                    .saturating_mul(VAD_FRAME_MS)
                    .max(self.current_start_ms);
                self.raw_accum.clear();
                self.raw_flags_accum.clear();
                out.push(VadEvent::SpeechEnd {
                    end_ms,
                    reason: SpeechEndReason::SessionStop,
                    trim_tail_samples,
                    split_tail_samples: 0,
                    peak_speech_prob: self.current_peak_prob,
                    effective_speech_ms: self.effective_speech_ms(),
                    hard_cut_overlap_pcm: Vec::new(),
                });
                let kept_last_idx = self.next_frame_idx.saturating_sub(1 + trim_frames as u64);
                self.finish_segment(kept_last_idx);
            }
        }
    }

    fn record_p_floor_sample(&mut self, prob: f32) {
        if self.p_floor_window.len() >= P_FLOOR_WINDOW_FRAMES {
            self.p_floor_window.pop_front();
        }
        self.p_floor_window.push_back(prob.clamp(0.0, 1.0));
    }

    fn perform_silence_reset(&mut self, ts_ms: u64, out: &mut Vec<VadEvent>) {
        self.runner.reset();
        if let Some(d) = self.gtcrn.as_mut() {
            d.reset();
        }
        self.clear_sidechain_buffers();
        // Preserve `p_floor_window` so the adaptive threshold never suddenly drops!
        self.had_activity_since_reset = false;
        self.consecutive_silence_frames = 0;
        self.last_reset_ts_ms = ts_ms;
        self.silence_reset_count = self.silence_reset_count.saturating_add(1);
        out.push(VadEvent::SilenceReset { ts_ms });
    }

    /// Execute the deterministic D2 state machine for one 32 ms frame given its Silero probability.
    fn step_with_probability(
        &mut self,
        samples: &[f32; VAD_FRAME_SAMPLES],
        prob: f32,
        far_active: bool,
        aec_converged: bool,
        out: &mut Vec<VadEvent>,
    ) {
        let frame_idx = self.next_frame_idx;
        self.next_frame_idx += 1;
        let ts_ms = frame_idx * VAD_FRAME_MS;

        let (rms, energy_dbfs) = frame_rms_and_dbfs(samples);
        let mut pcm_s16le = [0i16; VAD_FRAME_SAMPLES];
        for (dst, &src) in pcm_s16le.iter_mut().zip(samples.iter()) {
            *dst = f32_to_i16(src);
        }

        // Adaptive noise-floor window is updated ONLY during confirmed `Silence` below
        // `release_prob`, so `MaybeSpeech` / `Speech` / `MaybeSilence` never self-inflate `p_floor`.
        if matches!(self.state, VadState::Silence) && prob < self.config.release_prob {
            self.record_p_floor_sample(prob);
        }

        let p_floor = self.p_floor();
        let release_thresh = self.effective_release(p_floor);
        let base_trigger = self.effective_base_trigger(p_floor, release_thresh);
        // D1 -> D2 residual-echo joint gate: elevate the trigger threshold to
        // `echo_guard_trigger_prob` (0.75) while `far_active && !aec_converged`.
        let echo_guard = far_active && !aec_converged;
        let trigger_thresh = if echo_guard {
            base_trigger.max(self.config.echo_guard_trigger_prob)
        } else {
            base_trigger
        };
        let energy_ok = energy_dbfs >= self.config.min_energy_dbfs;
        let is_trigger = energy_ok && prob >= trigger_thresh;
        let is_below_release = prob < release_thresh;
        let is_resume_speech = if echo_guard {
            prob >= trigger_thresh
        } else {
            prob >= release_thresh
        };

        let frame = BufferedFrame {
            frame_idx,
            ts_ms,
            rms,
            prob,
            is_speech: !is_below_release,
            pcm_s16le,
        };

        match self.state {
            VadState::Silence => {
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
                        let since_last_reset = ts_ms.saturating_sub(self.last_reset_ts_ms);
                        let regular_due = self.consecutive_silence_frames
                            >= self.config.silence_reset_frames
                            && (self.silence_reset_count == 0
                                || since_last_reset >= self.config.silence_reset_cooldown_ms);
                        if regular_due {
                            self.perform_silence_reset(ts_ms, out);
                        }
                    }
                }
            }

            VadState::MaybeSpeech {
                triggered_frames,
                consecutive_misses,
            } => {
                // 4-frame sliding-window onset hysteresis (`onset_confirm_frames + 1`):
                // tolerate at most 1 dip/unvoiced transition frame without resetting;
                // confirm immediately upon reaching `onset_confirm_frames` triggers;
                // abort to `Silence` only on 2 consecutive misses or a full window < confirm count.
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
                let active_duration_ms = self.active_frames as u64 * VAD_FRAME_MS;

                if active_duration_ms >= hard_cap_ms {
                    self.emit_hard_cap_valley(frame.frame_idx, out);
                } else if is_below_release {
                    self.maybe_silence_tail.clear();
                    self.push_maybe_silence_tail(frame);
                    self.state = VadState::MaybeSilence {
                        silence_frames: 1,
                        trailing_silence_frames: 1,
                    };
                    // Pause incremental streaming-ASR feeding while the end-of-turn decision
                    // (Smart Turn v3.2) is undecided.
                    self.smart_turn_checked = false;
                    self.effective_hangover_frames = self.config.hangover_frames;
                    out.push(VadEvent::SilenceHold { active: true });
                }
            }

            VadState::MaybeSilence {
                silence_frames,
                trailing_silence_frames,
            } => {
                self.emit_active_frame(&frame, out);

                let hard_cap_ms = self.current_hard_cap_ms();
                let active_duration_ms = self.active_frames as u64 * VAD_FRAME_MS;

                if is_below_release {
                    let new_sil = silence_frames + 1;
                    let new_trailing_sil = trailing_silence_frames + 1;
                    let cur_idx = frame.frame_idx;
                    self.push_maybe_silence_tail(frame);

                    let closed = self.maybe_run_smart_turn(
                        new_sil,
                        new_trailing_sil,
                        cur_idx,
                        out,
                    );
                    if closed {
                        return;
                    }

                    if new_sil >= self.effective_hangover_frames {
                        // Hangover (default 20 frames = 640 ms, or the 1,280 ms Smart Turn
                        // extended ceiling): trim verified consecutive trailing silence beyond
                        // `keep_tail_frames` and hand trimmed frames to the next Pre-roll.
                        let trim_frames =
                            new_trailing_sil.saturating_sub(self.config.keep_tail_frames);
                        self.finish_segment_with_tail_handover(
                            cur_idx,
                            SpeechEndReason::Hangover,
                            trim_frames,
                            out,
                        );
                    } else if active_duration_ms >= self.config.soft_cut_ms
                        && new_trailing_sil >= self.config.soft_cut_pause_frames
                    {
                        // Past 8 s: hand at least `onset_confirm_frames` frames into the next
                        // Pre-roll so the resumed word keeps its consonant lead-in.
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
                } else if is_resume_speech {
                    // Breathing / thinking pause turned out to be intra-sentence: resume feeding
                    // the streaming recognizer (zero dropped audio).
                    out.push(VadEvent::SilenceHold { active: false });
                    self.maybe_silence_tail.clear();
                    self.state = VadState::Speech;
                    if active_duration_ms >= hard_cap_ms {
                        self.emit_hard_cap_valley(frame.frame_idx, out);
                    }
                } else {
                    // Intermediate probability during echo_guard: keep `silence_frames` frozen
                    // (never prematurely trigger Hangover/Smart Turn), reset
                    // `trailing_silence_frames = 0` so tail trimming can never chop these
                    // weak-audio frames, and enforce `hard_cap_ms` against infinite hang.
                    let cur_idx = frame.frame_idx;
                    self.push_maybe_silence_tail(frame);
                    if active_duration_ms >= hard_cap_ms {
                        self.emit_hard_cap_valley(cur_idx, out);
                    } else {
                        self.state = VadState::MaybeSilence {
                            silence_frames,
                            trailing_silence_frames: 0,
                        };
                    }
                }
            }
        }
    }

    /// One-shot Pipecat Smart Turn v3.2 semantic judge per pause window.
    ///
    /// Returns `true` when the utterance was closed immediately (`prob >= threshold`).
    fn maybe_run_smart_turn(
        &mut self,
        new_sil: usize,
        new_trailing_sil: usize,
        cur_frame_idx: u64,
        out: &mut Vec<VadEvent>,
    ) -> bool {
        if self.turn_predictor.is_none()
            || self.smart_turn_checked
            || new_sil < self.config.smart_turn_trigger_frames
            || self.effective_speech_ms() < self.config.smart_turn_min_effective_speech_ms
        {
            return false;
        }

        // ONE check per pause window (re-armed only after returning to `Speech`).
        self.smart_turn_checked = true;

        let scratch: Vec<i16> = self.segment_pcm_tail.iter().copied().collect();
        let verdict = self
            .turn_predictor
            .as_mut()
            .map(|predictor| predictor.predict_completion_prob(&scratch));

        match verdict {
            Some(Ok(prob)) if prob >= self.config.smart_turn_threshold => {
                let trim_frames = new_trailing_sil.saturating_sub(self.config.keep_tail_frames);
                self.finish_segment_with_tail_handover(
                    cur_frame_idx,
                    SpeechEndReason::Hangover,
                    trim_frames,
                    out,
                );
                true
            }
            Some(Ok(_)) => {
                // Speaker is mid-thought / taking a breath: extend the Hangover ceiling.
                self.effective_hangover_frames = self
                    .config
                    .smart_turn_extended_hangover_frames
                    .max(self.config.hangover_frames);
                false
            }
            Some(Err(err)) => {
                eprintln!(
                    "stenel-mic-vad: smart-turn error ({err}); falling back to fixed hangover"
                );
                self.effective_hangover_frames = self.config.hangover_frames;
                false
            }
            None => false,
        }
    }

    #[inline]
    fn abort_maybe_speech(&mut self) {
        // False onset (< confirmed triggers in hysteresis window): roll staged frames into Pre-roll cleanly.
        while let Some(staged) = self.maybe_speech.pop_front() {
            self.push_pre_roll(staged);
        }
        self.state = VadState::Silence;
    }

    #[inline]
    fn maybe_silence_tail_capacity(&self) -> usize {
        self.config
            .smart_turn_extended_hangover_frames
            .max(self.config.hangover_frames)
            .max(self.config.soft_cut_pause_frames)
            .max(SOFT_CUT_HANDOVER_FRAMES)
            .max(1)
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
        self.max_utterance_ms
            .load(Ordering::Relaxed)
            .max(MIN_MAX_UTTERANCE_MS)
    }

    /// Effective Pre-roll length, never smaller than the maximum Hangover `trim_frames`
    /// (`hangover_frames - keep_tail_frames`) so the handover never drops a single frame.
    #[inline]
    fn pre_roll_capacity(&self) -> usize {
        self.config
            .pre_roll_frames
            .max(
                self.config
                    .hangover_frames
                    .saturating_sub(self.config.keep_tail_frames),
            )
            .max(1)
    }

    #[inline]
    fn push_pre_roll(&mut self, frame: BufferedFrame) {
        let cap = self.pre_roll_capacity();
        // Only retain frames strictly after the previous cut point (zero duplicate samples).
        if let Some(cut) = self.last_cut_frame_idx
            && frame.frame_idx <= cut
        {
            return;
        }
        if self.pre_roll.len() >= cap {
            self.pre_roll.pop_front();
        }
        self.pre_roll.push_back(frame);
    }

    fn confirm_speech_onset(&mut self, out: &mut Vec<VadEvent>) {
        // Filter Pre-roll strictly by frame_idx > last_cut_frame_idx.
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
            .map_or(0, |f| f.ts_ms);

        self.current_start_ms = start_ms;
        self.active_frames = 0;
        self.effective_speech_frames = 0;
        self.current_peak_prob = 0.0;
        self.maybe_silence_tail.clear();
        self.valley_ring.clear();
        self.recent_pcm_tail.clear();
        self.segment_pcm_tail.clear();
        self.smart_turn_checked = false;
        self.effective_hangover_frames = self.config.hangover_frames;
        self.had_activity_since_reset = true;
        self.consecutive_silence_frames = 0;

        out.push(VadEvent::SpeechStart { start_ms });

        // Pre-roll frames are audio-only: they never count as effective speech or peak prob.
        while let Some(bf) = self.pre_roll.pop_front() {
            self.emit_audio_chunk(&bf, out);
        }
        // Staged `MaybeSpeech` trigger frames DO count as effective speech.
        while let Some(bf) = self.maybe_speech.pop_front() {
            self.emit_active_frame(&bf, out);
        }

        self.state = VadState::Speech;
    }

    #[inline]
    fn recent_pcm_tail_capacity(&self) -> usize {
        self.config
            .valley_window_frames
            .max(MAX_VALLEY_LOOKBACK_FRAMES)
            + HARD_CUT_OVERLAP_SAMPLES.div_ceil(VAD_FRAME_SAMPLES)
            + 2
    }

    /// Emit an `AudioChunk` without touching peak-probability / effective-speech accounting.
    #[inline]
    fn emit_audio_chunk(&mut self, frame: &BufferedFrame, out: &mut Vec<VadEvent>) {
        out.push(VadEvent::AudioChunk {
            pcm_s16le: frame.pcm_s16le.to_vec(),
            ts_ms: frame.ts_ms,
        });
        self.active_frames += 1;
    }

    /// Emit an `AudioChunk` for an in-utterance frame and update all segment accounting.
    #[inline]
    fn emit_active_frame(&mut self, frame: &BufferedFrame, out: &mut Vec<VadEvent>) {
        self.emit_audio_chunk(frame, out);
        if frame.is_speech {
            self.effective_speech_frames += 1;
        }
        if frame.prob > self.current_peak_prob {
            self.current_peak_prob = frame.prob;
        }

        let valley_cap = self.config.valley_window_frames.max(MAX_VALLEY_LOOKBACK_FRAMES);
        if self.valley_ring.len() >= valley_cap {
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

        // Keep the trailing ≤ 8 s of the active utterance for Smart Turn v3.2.
        if self.segment_pcm_tail.len() + VAD_FRAME_SAMPLES > SEGMENT_PCM_TAIL_SAMPLES {
            let excess = self.segment_pcm_tail.len() + VAD_FRAME_SAMPLES - SEGMENT_PCM_TAIL_SAMPLES;
            self.segment_pcm_tail.drain(..excess);
        }
        self.segment_pcm_tail.extend(frame.pcm_s16le.iter().copied());
    }

    #[inline]
    fn reset_active_segment(&mut self, cut_frame_idx: u64) {
        self.last_cut_frame_idx = Some(cut_frame_idx);
        self.pre_roll.clear();
        self.maybe_speech.clear();
        self.valley_ring.clear();
        self.recent_pcm_tail.clear();
        self.segment_pcm_tail.clear();
        self.active_frames = 0;
        self.effective_speech_frames = 0;
        self.current_peak_prob = 0.0;
        self.smart_turn_checked = false;
        self.effective_hangover_frames = self.config.hangover_frames;
        self.consecutive_silence_frames = 0;
        self.state = VadState::Silence;
    }

    fn finish_segment(&mut self, cut_frame_idx: u64) {
        self.maybe_silence_tail.clear();
        self.reset_active_segment(cut_frame_idx);
    }

    /// Emit `SpeechEnd` with tail trim, anchor `last_cut_frame_idx` to the actual last kept frame
    /// (`cur_frame_idx - actual_trim`), reset active state, and hand the exact trimmed tail frames
    /// chronologically into the next segment's `pre_roll` ring buffer (zero overlap, zero black hole).
    fn finish_segment_with_tail_handover(
        &mut self,
        cur_frame_idx: u64,
        reason: SpeechEndReason,
        trim_frames: usize,
        out: &mut Vec<VadEvent>,
    ) {
        let actual_trim = trim_frames.min(self.maybe_silence_tail.len());
        let trim_tail_samples = actual_trim * VAD_FRAME_SAMPLES;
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
            effective_speech_ms: self.effective_speech_ms(),
            hard_cut_overlap_pcm: Vec::new(),
        });

        // Keep only the exact last `actual_trim` frames in `maybe_silence_tail` (zero heap alloc).
        let keep_front = self.maybe_silence_tail.len().saturating_sub(actual_trim);
        self.maybe_silence_tail.drain(..keep_front);

        self.reset_active_segment(kept_last_idx);

        // Push trimmed frames in exact chronological order into the next segment's Pre-roll.
        while let Some(bf) = self.maybe_silence_tail.pop_front() {
            debug_assert!(bf.frame_idx > kept_last_idx);
            self.push_pre_roll(bf);
        }
    }

    /// 8 s / 12 s (or dynamic hard-cap) continuous speech split at the composite
    /// probability-energy valley (`0.75 * p_i + 0.25 * E_norm_i`) bounded to
    /// `<= MAX_VALLEY_LOOKBACK_FRAMES` (8 frames = 256 ms = 4,096 samples), carrying up to 0.5 s of
    /// raw PCM ending at the valley into `hard_cut_overlap_pcm` for cloud-only overlap dedup.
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
        let valley_ms = (valley_idx + 1) * VAD_FRAME_MS;

        // Extract up to 0.5 s (`8_000` samples) raw PCM ending strictly at `valley_idx`.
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
            effective_speech_ms: self.effective_speech_ms(),
            hard_cut_overlap_pcm,
        });
        // Immediately begin next utterance at the valley boundary without re-sending Pre-roll.
        out.push(VadEvent::SpeechStart {
            start_ms: valley_ms,
        });

        self.last_cut_frame_idx = Some(cur_frame_idx);
        self.current_start_ms = valley_ms;
        self.pre_roll.clear();
        self.maybe_speech.clear();
        self.maybe_silence_tail.clear();
        self.smart_turn_checked = false;
        self.effective_hangover_frames = self.config.hangover_frames;

        // Keep only frames strictly after `valley_idx` as the head of the new segment.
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

        // Carry the valley tail samples into the new segment's Smart Turn window.
        self.segment_pcm_tail.clear();
        for (_, pcm) in &self.recent_pcm_tail {
            self.segment_pcm_tail.extend(pcm.iter().copied());
        }
        if self.segment_pcm_tail.len() > SEGMENT_PCM_TAIL_SAMPLES {
            let excess = self.segment_pcm_tail.len() - SEGMENT_PCM_TAIL_SAMPLES;
            self.segment_pcm_tail.drain(..excess);
        }

        self.current_peak_prob = self
            .valley_ring
            .iter()
            .map(|e| e.prob)
            .fold(0.0f32, f32::max);
        self.effective_speech_frames = self
            .valley_ring
            .iter()
            .filter(|e| e.prob >= self.config.release_prob)
            .count();
        self.active_frames = frames_after;
        self.state = VadState::Speech;
    }
}

/// Dedicated OS thread handle running D2 [`VadEngine`].
///
/// Consumes [`CleanAudioFrame`] from D1's bounded `std::sync::mpsc::Receiver`, emits [`VadEvent`]
/// into the orchestration `tokio::sync::mpsc::Sender`, and on upstream channel close drains all
/// remaining frames, emits `SpeechEnd { reason: SessionStop }` if speaking, and exits cleanly.
pub struct VadThreadHandle {
    join: JoinHandle<Result<(), VadError>>,
}

impl VadThreadHandle {
    /// Load `config.model_path` and spawn the dedicated `"st-mic-vad"` OS thread.
    pub fn spawn(
        config: VadConfig,
        frame_rx: std_mpsc::Receiver<CleanAudioFrame>,
        event_tx: tokio::sync::mpsc::Sender<VadEvent>,
        max_utterance_ms: Arc<AtomicU64>,
    ) -> Result<Self, VadError> {
        let model = CompiledSileroModel::load(&config.model_path)?;
        Self::spawn_with_model(model, config, frame_rx, event_tx, max_utterance_ms)
            .map_err(VadError::ThreadSpawn)
    }

    /// Spawn the dedicated `"st-mic-vad"` OS thread using a pre-loaded [`CompiledSileroModel`].
    pub fn spawn_with_model(
        model: CompiledSileroModel,
        config: VadConfig,
        frame_rx: std_mpsc::Receiver<CleanAudioFrame>,
        event_tx: tokio::sync::mpsc::Sender<VadEvent>,
        max_utterance_ms: Arc<AtomicU64>,
    ) -> std::io::Result<Self> {
        let join = thread::Builder::new()
            .name("st-mic-vad".to_string())
            .spawn(move || {
                let mut engine = VadEngine::new(&model, config, max_utterance_ms);
                if let Some(diag) = engine.take_initial_diagnostic()
                    && event_tx.blocking_send(diag).is_err()
                {
                    return Ok(());
                }
                let mut scratch_events = Vec::with_capacity(24);

                while let Ok(frame) = frame_rx.recv() {
                    scratch_events.clear();
                    engine.process_clean_frame(&frame, &mut scratch_events)?;
                    for ev in scratch_events.drain(..) {
                        if event_tx.blocking_send(ev).is_err() {
                            return Ok(());
                        }
                    }
                }

                // Upstream `audio -> vad` closed: flush active utterance with SessionStop.
                scratch_events.clear();
                engine.flush_session_stop(&mut scratch_events);
                for ev in scratch_events.drain(..) {
                    let _ = event_tx.blocking_send(ev);
                }
                drop(event_tx);
                Ok(())
            })?;

        Ok(Self { join })
    }

    /// Wait for the VAD OS thread to drain and exit cleanly after `audio -> vad` closes.
    pub fn join(self) -> Result<(), VadError> {
        self.join.join().expect("st-mic-vad thread panicked")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicUsize;

    fn model_path() -> PathBuf {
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

    fn shared_model() -> &'static CompiledSileroModel {
        static MODEL: OnceLock<CompiledSileroModel> = OnceLock::new();
        MODEL.get_or_init(|| {
            let path = model_path();
            assert!(
                path.exists(),
                "missing Silero VAD ONNX model at {}",
                path.display()
            );
            CompiledSileroModel::load(&path).expect("failed to load real silero_vad_16k.onnx")
        })
    }

    /// Deterministic Smart Turn v3.2 stand-in: returns a scripted verdict per call.
    struct MockTurnPredictor {
        verdicts: Vec<Result<f32, String>>,
        calls: Arc<AtomicU64>,
        last_len: Arc<AtomicUsize>,
    }

    impl TurnPredictor for MockTurnPredictor {
        fn predict_completion_prob(&mut self, pcm_16k_i16: &[i16]) -> Result<f32, String> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            self.last_len.store(pcm_16k_i16.len(), Ordering::SeqCst);
            let idx = (n as usize).min(self.verdicts.len().saturating_sub(1));
            self.verdicts
                .get(idx)
                .cloned()
                .unwrap_or(Ok(0.0))
        }
    }

    fn mock_predictor(
        verdicts: Vec<Result<f32, String>>,
    ) -> (MockTurnPredictor, Arc<AtomicU64>, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicU64::new(0));
        let last_len = Arc::new(AtomicUsize::new(0));
        (
            MockTurnPredictor {
                verdicts,
                calls: Arc::clone(&calls),
                last_len: Arc::clone(&last_len),
            },
            calls,
            last_len,
        )
    }

    /// Stateful Klatt-style source-filter synthetic speech generator (glottal pulse train with
    /// pitch intonation + 2-formant biquad vocal-tract resonators + consonant bursts) that real
    /// `silero_vad_16k.onnx` reliably classifies as continuous human speech (`p > 0.85`).
    struct SyntheticSpeechGen {
        phase: f32,
        y1_a: f32,
        y2_a: f32,
        y1_b: f32,
        y2_b: f32,
        rng: u64,
        sample_idx: usize,
        syll_rem_samples: usize,
        syll_total_samples: usize,
        cur_f0: f32,
        cur_f0_slope: f32,
        cur_f1: f32,
        cur_f2: f32,
        cur_is_stop_gap: bool,
        syll_count: usize,
    }

    impl SyntheticSpeechGen {
        fn new(seed: u64) -> Self {
            let mut s = Self {
                phase: 0.0,
                y1_a: 0.0,
                y2_a: 0.0,
                y1_b: 0.0,
                y2_b: 0.0,
                rng: seed | 1,
                sample_idx: 0,
                syll_rem_samples: 0,
                syll_total_samples: 1,
                cur_f0: 210.0,
                cur_f0_slope: -0.18,
                cur_f1: 540.0,
                cur_f2: 1480.0,
                cur_is_stop_gap: false,
                syll_count: 0,
            };
            s.pick_next_syllable(false);
            s
        }

        fn next_u32(&mut self) -> u32 {
            let mut x = self.rng;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.rng = x;
            (x >> 32) as u32
        }

        fn next_unit(&mut self) -> f32 {
            (self.next_u32() as f32) / (u32::MAX as f32)
        }

        fn next_noise(&mut self) -> f32 {
            self.next_unit() * 2.0 - 1.0
        }

        fn pick_next_syllable(&mut self, allow_gap: bool) {
            self.syll_count += 1;
            if allow_gap && self.syll_count % 3 == 0 && !self.cur_is_stop_gap {
                self.cur_is_stop_gap = true;
                self.syll_total_samples = 1024; // 64 ms (2 frames)
                self.syll_rem_samples = self.syll_total_samples;
                return;
            }
            self.cur_is_stop_gap = false;
            let dur = 2400 + (self.next_u32() as usize % 2400); // 150..300 ms randomized
            self.syll_total_samples = dur;
            self.syll_rem_samples = dur;
            self.cur_f0 = 155.0 + 115.0 * self.next_unit();
            self.cur_f0_slope = -0.25 + 0.45 * self.next_unit();
            self.cur_f1 = 380.0 + 420.0 * self.next_unit();
            self.cur_f2 = 1050.0 + 1150.0 * self.next_unit();
        }

        fn next_frame(&mut self, amplitude: f32) -> [f32; VAD_FRAME_SAMPLES] {
            let fs = VAD_SAMPLE_RATE as f32;
            let mut out = [0.0f32; VAD_FRAME_SAMPLES];

            for slot in out.iter_mut() {
                if self.syll_rem_samples == 0 {
                    self.pick_next_syllable(true);
                }
                let pos_in_syll =
                    1.0 - (self.syll_rem_samples as f32 / self.syll_total_samples as f32);
                self.syll_rem_samples -= 1;
                let n = self.sample_idx;
                self.sample_idx += 1;
                let t = n as f32 / fs;

                if self.cur_is_stop_gap {
                    let puff = if pos_in_syll > 0.7 {
                        0.06 * self.next_noise()
                    } else {
                        0.002 * self.next_noise()
                    };
                    *slot = (amplitude * puff).clamp(-0.98, 0.98);
                    continue;
                }

                let f0 = (self.cur_f0
                    * (1.0 + self.cur_f0_slope * pos_in_syll + 0.04 * (2.0 * PI * 5.0 * t).sin()))
                .clamp(110.0, 320.0);
                self.phase += f0 / fs;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }

                let p = self.phase;
                let glottal = if p < 0.40 {
                    0.5 * (1.0 - (PI * p / 0.40).cos())
                } else if p < 0.56 {
                    (PI * (p - 0.40) / 0.32).cos()
                } else {
                    0.0
                } - 0.22;

                let asp = if pos_in_syll < 0.10 {
                    0.22 * self.next_noise()
                } else {
                    0.03 * self.next_noise()
                };
                let exc = glottal + asp;

                let r1 = (-PI * 100.0 / fs).exp();
                let a1 = 2.0 * r1 * (2.0 * PI * self.cur_f1 / fs).cos();
                let b1 = r1 * r1;
                let y_a = (1.0 - r1) * exc + a1 * self.y1_a - b1 * self.y2_a;
                self.y2_a = self.y1_a;
                self.y1_a = y_a;

                let r2 = (-PI * 140.0 / fs).exp();
                let a2 = 2.0 * r2 * (2.0 * PI * self.cur_f2 / fs).cos();
                let b2 = r2 * r2;
                let y_b = (1.0 - r2) * exc + a2 * self.y1_b - b2 * self.y2_b;
                self.y2_b = self.y1_b;
                self.y1_b = y_b;

                let audio = 0.45 * glottal + 2.2 * y_a + 1.4 * y_b;
                let env = if pos_in_syll < 0.06 {
                    0.4 + 10.0 * pos_in_syll
                } else if pos_in_syll > 0.88 {
                    0.35 + 5.4 * (1.0 - pos_in_syll)
                } else {
                    1.0
                };
                *slot = (amplitude * env * audio).clamp(-0.98, 0.98);
            }

            out
        }
    }

    /// Synthesize ~28 s of real 16 kHz continuous speech once per test binary using macOS built-in
    /// `/usr/bin/say` (temp file immediately removed).
    fn real_speech_22s_frames() -> &'static Vec<[f32; VAD_FRAME_SAMPLES]> {
        static SPEECH: OnceLock<Vec<[f32; VAD_FRAME_SAMPLES]>> = OnceLock::new();
        SPEECH.get_or_init(|| {
            let tmp = std::env::temp_dir().join(format!(
                "em_vad_test_speech_{}.wav",
                std::process::id()
            ));
            let text = "one two three four five six seven eight nine ten eleven twelve thirteen \
                        fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty one \
                        twenty two twenty three twenty four twenty five twenty six twenty seven \
                        twenty eight twenty nine thirty thirty one thirty two thirty three thirty \
                        four thirty five thirty six thirty seven thirty eight thirty nine forty \
                        forty one forty two forty three forty four forty five forty six forty seven \
                        forty eight forty nine fifty fifty one fifty two fifty three fifty four \
                        fifty five fifty six fifty seven fifty eight fifty nine sixty";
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
                .expect("failed to invoke macOS /usr/bin/say for real-speech test fixture");
            assert!(status.success(), "/usr/bin/say exited with {status}");
            let bytes = std::fs::read(&tmp).expect("failed to read generated WAV");
            let _ = std::fs::remove_file(&tmp);

            let data_pos = bytes
                .windows(4)
                .position(|w| w == b"data")
                .expect("missing WAV data chunk");
            let pcm_bytes = &bytes[data_pos + 8..];
            let mut frames = Vec::new();
            for chunk in pcm_bytes.chunks_exact(VAD_FRAME_SAMPLES * 2) {
                let mut f = [0.0f32; VAD_FRAME_SAMPLES];
                for (i, pair) in chunk.chunks_exact(2).enumerate() {
                    f[i] = i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0;
                }
                let (_rms, dbfs) = frame_rms_and_dbfs(&f);
                if dbfs > -38.0 {
                    frames.push(f);
                }
            }
            assert!(
                frames.len() >= 200,
                "expected substantial voiced frames from /usr/bin/say, got {}",
                frames.len()
            );
            let base_len = frames.len();
            while frames.len() < 1200 {
                let idx = frames.len() % base_len;
                frames.push(frames[idx]);
            }
            frames
        })
    }

    fn voiced_frame(frame_idx: usize, amplitude: f32) -> [f32; VAD_FRAME_SAMPLES] {
        let mut synth = SyntheticSpeechGen::new(0x1111_2222 ^ (frame_idx as u64));
        synth.sample_idx = frame_idx * VAD_FRAME_SAMPLES;
        synth.next_frame(amplitude)
    }

    fn silence_frame() -> [f32; VAD_FRAME_SAMPLES] {
        [0.0f32; VAD_FRAME_SAMPLES]
    }

    /// Deterministic engine: GTCRN sidechain + Smart Turn disabled (no model loads, no stderr noise).
    fn make_engine(max_utt_ms: u64) -> (VadEngine, Arc<AtomicU64>) {
        let cap = Arc::new(AtomicU64::new(max_utt_ms));
        let mut cfg = VadConfig::new(model_path());
        cfg.gtcrn_enabled = false;
        cfg.smart_turn_enabled = false;
        let engine = VadEngine::new(shared_model(), cfg, Arc::clone(&cap));
        (engine, cap)
    }

    fn make_engine_with_predictor(
        verdicts: Vec<Result<f32, String>>,
    ) -> (VadEngine, Arc<AtomicU64>, Arc<AtomicU64>, Arc<AtomicUsize>) {
        let (engine, cap) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let (mock, calls, last_len) = mock_predictor(verdicts);
        let engine = engine.with_turn_predictor(Box::new(mock));
        (engine, cap, calls, last_len)
    }

    fn scale_frame_to_dbfs(
        frame: &[f32; VAD_FRAME_SAMPLES],
        target_dbfs: f32,
    ) -> [f32; VAD_FRAME_SAMPLES] {
        let (rms, _) = frame_rms_and_dbfs(frame);
        let target_rms = 10.0f32.powf(target_dbfs / 20.0);
        let gain = if rms > 1e-10 { target_rms / rms } else { 0.0 };
        let mut out = [0.0f32; VAD_FRAME_SAMPLES];
        for (dst, &src) in out.iter_mut().zip(frame.iter()) {
            *dst = (src * gain).clamp(-0.98, 0.98);
        }
        out
    }

    fn speech_ends(events: &[VadEvent]) -> Vec<(u64, SpeechEndReason, usize, usize, f32, u64)> {
        events
            .iter()
            .filter_map(|e| match e {
                VadEvent::SpeechEnd {
                    end_ms,
                    reason,
                    trim_tail_samples,
                    split_tail_samples,
                    peak_speech_prob,
                    effective_speech_ms,
                    ..
                } => Some((
                    *end_ms,
                    *reason,
                    *trim_tail_samples,
                    *split_tail_samples,
                    *peak_speech_prob,
                    *effective_speech_ms,
                )),
                _ => None,
            })
            .collect()
    }

    fn speech_starts(events: &[VadEvent]) -> Vec<u64> {
        events
            .iter()
            .filter_map(|e| match e {
                VadEvent::SpeechStart { start_ms } => Some(*start_ms),
                _ => None,
            })
            .collect()
    }

    fn silence_holds(events: &[VadEvent]) -> Vec<bool> {
        events
            .iter()
            .filter_map(|e| match e {
                VadEvent::SilenceHold { active } => Some(*active),
                _ => None,
            })
            .collect()
    }

    #[derive(Debug)]
    #[allow(dead_code)]
    struct TrimmedSegment {
        start_ms: u64,
        end_ms: u64,
        reason: SpeechEndReason,
        trim_tail_samples: usize,
        split_tail_samples: usize,
        peak_speech_prob: f32,
        effective_speech_ms: u64,
        hard_cut_overlap_len: usize,
        raw_chunk_ts: Vec<u64>,
        trimmed_pcm: Vec<i16>,
        kept_chunk_ts: Vec<u64>,
    }

    fn collect_trimmed_segments(events: &[VadEvent]) -> Vec<TrimmedSegment> {
        let mut out = Vec::new();
        let mut cur_start: Option<u64> = None;
        let mut raw_ts: Vec<u64> = Vec::new();
        let mut pcm: Vec<i16> = Vec::new();
        let mut carry_pcm: Vec<i16> = Vec::new();

        for ev in events {
            match ev {
                VadEvent::SpeechStart { start_ms } => {
                    cur_start = Some(*start_ms);
                    raw_ts.clear();
                    pcm = std::mem::take(&mut carry_pcm);
                }
                VadEvent::AudioChunk { pcm_s16le, ts_ms } => {
                    if cur_start.is_some() {
                        raw_ts.push(*ts_ms);
                        pcm.extend_from_slice(pcm_s16le);
                    }
                }
                VadEvent::SpeechEnd {
                    end_ms,
                    reason,
                    trim_tail_samples,
                    split_tail_samples,
                    peak_speech_prob,
                    effective_speech_ms,
                    hard_cut_overlap_pcm,
                } => {
                    let start_ms = cur_start.take().expect("SpeechEnd without SpeechStart");
                    let drop_frames = if *split_tail_samples > 0 {
                        let cut = pcm.len().saturating_sub(*split_tail_samples);
                        carry_pcm = pcm.split_off(cut);
                        *split_tail_samples / VAD_FRAME_SAMPLES
                    } else {
                        let keep = pcm.len().saturating_sub(*trim_tail_samples);
                        pcm.truncate(keep);
                        carry_pcm.clear();
                        *trim_tail_samples / VAD_FRAME_SAMPLES
                    };
                    let kept_len = raw_ts.len().saturating_sub(drop_frames);
                    let kept_chunk_ts = raw_ts[..kept_len].to_vec();
                    out.push(TrimmedSegment {
                        start_ms,
                        end_ms: *end_ms,
                        reason: *reason,
                        trim_tail_samples: *trim_tail_samples,
                        split_tail_samples: *split_tail_samples,
                        peak_speech_prob: *peak_speech_prob,
                        effective_speech_ms: *effective_speech_ms,
                        hard_cut_overlap_len: hard_cut_overlap_pcm.len(),
                        raw_chunk_ts: std::mem::take(&mut raw_ts),
                        trimmed_pcm: std::mem::take(&mut pcm),
                        kept_chunk_ts,
                    });
                }
                _ => {}
            }
        }
        out
    }

    /// Drive `n` frames of unambiguous speech (prob 0.90) or silence (prob 0.05) directly through
    /// the deterministic state machine (bypassing Silero so exact frame accounting is testable).
    fn drive(engine: &mut VadEngine, events: &mut Vec<VadEvent>, speech: bool, n: usize, amp: f32) {
        let sil = silence_frame();
        for i in 0..n {
            if speech {
                let fr = voiced_frame(engine.next_frame_idx as usize + i, amp);
                engine.step_with_probability(&fr, 0.90, false, true, events);
            } else {
                engine.step_with_probability(&sil, 0.05, false, true, events);
            }
        }
    }

    /// Test 1: Pure silence (and sub-threshold -75 dBFS noise floor) never triggers VAD.
    #[test]
    fn pure_silence_never_triggers_real_onnx() {
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();

        for i in 0..100 {
            let mut f = silence_frame();
            if i >= 50 {
                f = scale_frame_to_dbfs(&voiced_frame(i, 0.2), -75.0);
                let (_rms, dbfs) = frame_rms_and_dbfs(&f);
                assert!(dbfs < -68.0, "expected noise floor < -68 dBFS, got {dbfs}");
            }
            engine
                .process_512_frame(&f, false, true, &mut events)
                .expect("inference failed");
        }
        engine.flush_session_stop(&mut events);

        assert!(
            events.is_empty(),
            "expected zero VAD events for pure silence and -75 dBFS floor, got {} events",
            events.len()
        );
    }

    /// Test 2: New natural-dialogue defaults are Smart Turn v3.2 / 8 s / 12 s aligned.
    #[test]
    fn default_constants_are_v32_aligned() {
        let cfg = VadConfig::new(model_path());
        assert_eq!(cfg.min_energy_dbfs, -68.0);
        assert_eq!(cfg.onset_confirm_frames, 3);
        assert_eq!(cfg.pre_roll_frames, 16);
        assert_eq!(cfg.hangover_frames, 20);
        assert_eq!(cfg.keep_tail_frames, 6);
        assert_eq!(cfg.soft_cut_ms, 8_000);
        assert_eq!(cfg.soft_cut_pause_frames, 8);
        assert_eq!(cfg.valley_window_frames, 8);
        assert!(cfg.gtcrn_enabled);
        assert!(cfg.smart_turn_enabled);
        assert_eq!(cfg.smart_turn_trigger_frames, 12);
        assert_eq!(cfg.smart_turn_min_effective_speech_ms, 384);
        assert!((cfg.smart_turn_threshold - 0.50).abs() < f32::EPSILON);
        assert_eq!(cfg.smart_turn_extended_hangover_frames, 40);
        assert_eq!(cfg.silence_reset_frames, 125);
        assert_eq!(cfg.silence_reset_cooldown_ms, 30_000);
        assert_eq!(DEFAULT_MAX_UTTERANCE_MS, 12_000);
        assert_eq!(DEFAULT_SOFT_CUT_MS, 8_000);
        assert_eq!(MIN_MAX_UTTERANCE_MS, 6_000);
        assert_eq!(DEFAULT_VALLEY_WINDOW_FRAMES, 8);
        assert_eq!(MAX_VALLEY_LOOKBACK_FRAMES, 8);
        assert_eq!(
            MAX_VALLEY_LOOKBACK_FRAMES * VAD_FRAME_SAMPLES,
            4_096usize
        );
        assert_eq!(HARD_CUT_OVERLAP_SAMPLES, 8_000);
        assert_eq!(DEFAULT_PRE_ROLL_FRAMES, 16);
        assert_eq!(cfg.pre_roll_frames as u64 * VAD_FRAME_MS, 512);
        assert_eq!(SMART_TURN_TRIGGER_FRAMES as u64 * VAD_FRAME_MS, 384);
        assert_eq!(
            SMART_TURN_EXTENDED_HANGOVER_FRAMES as u64 * VAD_FRAME_MS,
            1_280
        );
        assert_eq!(SEGMENT_PCM_TAIL_SAMPLES, 128_000);
    }

    /// Test 3: Short 128 ms reply is preserved, `pre_roll` fills 512 ms, and the fixed 640 ms
    /// Hangover trims exactly `(20 - 6) * 512 = 7,168` samples.
    #[test]
    fn short_128ms_reply_preserved_with_preroll_and_hangover_trim() {
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();

        // 20 frames (640 ms) silence -> fills the whole 16-frame (512 ms) Pre-roll.
        drive(&mut engine, &mut events, false, 20, 0.0);
        assert!(events.is_empty(), "should still be silent before speech");

        // 4 frames (128 ms) voiced short response (frames 20..24).
        drive(&mut engine, &mut events, true, 4, 0.55);

        // 28 frames (896 ms) trailing silence -> Hangover triggers after 20 frames (640 ms).
        drive(&mut engine, &mut events, false, 28, 0.0);

        let starts = speech_starts(&events);
        let ends = speech_ends(&events);
        let chunk_ts: Vec<u64> = events
            .iter()
            .filter_map(|e| match e {
                VadEvent::AudioChunk { ts_ms, pcm_s16le } => {
                    assert_eq!(pcm_s16le.len(), VAD_FRAME_SAMPLES);
                    Some(*ts_ms)
                }
                _ => None,
            })
            .collect();

        assert_eq!(starts.len(), 1, "expected 1 SpeechStart for 128 ms reply");
        assert_eq!(ends.len(), 1, "expected 1 SpeechEnd for 128 ms reply");
        // 16-frame Pre-roll before onset frame 20 -> frame 4 = 128 ms!
        assert_eq!(starts[0], 4 * VAD_FRAME_MS, "expected 512 ms Pre-roll before onset");
        assert_eq!(ends[0].1, SpeechEndReason::Hangover);
        assert_eq!(
            ends[0].2,
            14 * VAD_FRAME_SAMPLES,
            "expected Hangover trim_tail_samples == 7168"
        );
        assert_eq!(ends[0].3, 0, "Hangover split_tail_samples must be 0");

        assert!(!chunk_ts.is_empty());
        assert_eq!(chunk_ts[0], starts[0]);
        for w in chunk_ts.windows(2) {
            assert_eq!(
                w[1],
                w[0] + VAD_FRAME_MS,
                "non-contiguous or duplicate AudioChunk timestamps: {w:?}"
            );
        }
    }

    /// Test 4: Smart Turn v3.2 `prob >= 0.50` closes the turn at 384 ms of trailing silence with
    /// exactly 6 kept tail frames (192 ms = 3,072 trimmed samples) and ONE inference per pause.
    #[test]
    fn smart_turn_high_prob_closes_at_384ms_keeping_6_tail_frames() {
        let (mut engine, _, calls, last_len) = make_engine_with_predictor(vec![Ok(0.90)]);
        let mut events = Vec::new();

        drive(&mut engine, &mut events, false, 20, 0.0);
        drive(&mut engine, &mut events, true, 15, 0.55);
        assert_eq!(speech_starts(&events).len(), 1);
        assert!(engine.effective_speech_ms() >= SMART_TURN_MIN_SPEECH_MS);

        // 11 silence frames (352 ms) must NOT close (trigger is 12 frames = 384 ms).
        drive(&mut engine, &mut events, false, 11, 0.0);
        assert!(
            speech_ends(&events).is_empty(),
            "must not close before the 384 ms Smart Turn trigger point"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0, "predictor must not run before 384 ms");

        // 12th silence frame -> ONE Smart Turn call -> immediate close.
        drive(&mut engine, &mut events, false, 1, 0.0);
        assert_eq!(calls.load(Ordering::SeqCst), 1, "exactly ONE Smart Turn call per pause window");
        assert!(last_len.load(Ordering::SeqCst) > 0, "predictor must receive real PCM");

        let ends = speech_ends(&events);
        assert_eq!(ends.len(), 1, "expected exactly one SpeechEnd");
        assert_eq!(ends[0].1, SpeechEndReason::Hangover);
        assert_eq!(
            ends[0].2,
            (SMART_TURN_TRIGGER_FRAMES - 6) * VAD_FRAME_SAMPLES,
            "expected 6 frames (192 ms) kept -> 3,072 trimmed samples"
        );
        assert_eq!(ends[0].2, 3_072);

        // No further inference even if silence continues.
        drive(&mut engine, &mut events, false, 20, 0.0);
        assert_eq!(calls.load(Ordering::SeqCst), 1, "no repeated inference in the same pause");
    }

    /// Test 5: Smart Turn v3.2 `prob < 0.50` extends the Hangover ceiling to 1,280 ms (40 frames);
    /// returning speech resumes the SAME utterance (zero split) and re-arms the judge.
    #[test]
    fn smart_turn_low_prob_extends_hangover_and_resumes_same_utterance() {
        let (mut engine, _, calls, _) =
            make_engine_with_predictor(vec![Ok(0.10), Ok(0.90)]);
        let mut events = Vec::new();

        drive(&mut engine, &mut events, false, 20, 0.0);
        drive(&mut engine, &mut events, true, 15, 0.55);

        // 12 silence frames -> judge says "not finished" -> Hangover ceiling extends to 40 frames.
        drive(&mut engine, &mut events, false, 12, 0.0);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(
            speech_ends(&events).is_empty(),
            "prob < 0.50 must NOT close the utterance"
        );
        assert_eq!(
            engine.effective_hangover_frames,
            SMART_TURN_EXTENDED_HANGOVER_FRAMES
        );

        // 27 more silence frames (39 total < 40) still must not close.
        drive(&mut engine, &mut events, false, 27, 0.0);
        assert!(
            speech_ends(&events).is_empty(),
            "extended 1,280 ms Hangover must still be pending at 39 frames"
        );

        // Speech resumes -> same utterance continues, SilenceHold(false) emitted.
        drive(&mut engine, &mut events, true, 10, 0.55);
        assert!(speech_ends(&events).is_empty(), "resume must not split the utterance");
        assert_eq!(
            silence_holds(&events),
            vec![true, false],
            "Speech->MaybeSilence emits hold(true), resume emits hold(false)"
        );
        assert_eq!(engine.state, VadState::Speech);

        // Next pause re-arms the judge (second call) and closes at 384 ms with 6 kept frames.
        drive(&mut engine, &mut events, false, 12, 0.0);
        assert_eq!(calls.load(Ordering::SeqCst), 2, "re-armed after returning to Speech");
        let ends = speech_ends(&events);
        assert_eq!(ends.len(), 1);
        assert_eq!(ends[0].2, 3_072);

        // Full extension path with no resume closes at exactly 40 trailing frames.
        let (mut engine2, _, calls2, _) = make_engine_with_predictor(vec![Ok(0.10)]);
        let mut events2 = Vec::new();
        drive(&mut engine2, &mut events2, false, 20, 0.0);
        drive(&mut engine2, &mut events2, true, 15, 0.55);
        drive(&mut engine2, &mut events2, false, 39, 0.0);
        assert!(speech_ends(&events2).is_empty());
        drive(&mut engine2, &mut events2, false, 1, 0.0);
        let ends2 = speech_ends(&events2);
        assert_eq!(ends2.len(), 1, "extended Hangover must close at 40 frames");
        assert_eq!(ends2[0].1, SpeechEndReason::Hangover);
        assert_eq!(ends2[0].2, (40 - 6) * VAD_FRAME_SAMPLES);
        assert_eq!(calls2.load(Ordering::SeqCst), 1);
    }

    /// Test 6: Missing Smart Turn model degrades to the fixed 640 ms Hangover; an inference error
    /// also degrades gracefully (stderr note only) without extending the Hangover.
    #[test]
    fn smart_turn_absent_and_error_fall_back_to_fixed_640ms_hangover() {
        // Absent predictor.
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        assert!(!engine.has_turn_predictor());
        let mut events = Vec::new();
        drive(&mut engine, &mut events, false, 20, 0.0);
        drive(&mut engine, &mut events, true, 15, 0.55);
        drive(&mut engine, &mut events, false, 19, 0.0);
        assert!(speech_ends(&events).is_empty(), "19 frames < 640 ms Hangover");
        drive(&mut engine, &mut events, false, 1, 0.0);
        let ends = speech_ends(&events);
        assert_eq!(ends.len(), 1);
        assert_eq!(ends[0].1, SpeechEndReason::Hangover);
        assert_eq!(ends[0].2, 14 * VAD_FRAME_SAMPLES);

        // Erroneous predictor -> fixed Hangover, no extension.
        let (mut engine, _, calls, _) =
            make_engine_with_predictor(vec![Err("mock ORT failure".to_owned())]);
        let mut events = Vec::new();
        drive(&mut engine, &mut events, false, 20, 0.0);
        drive(&mut engine, &mut events, true, 15, 0.55);
        drive(&mut engine, &mut events, false, 12, 0.0);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            engine.effective_hangover_frames,
            engine.config.hangover_frames,
            "error must not extend the Hangover"
        );
        drive(&mut engine, &mut events, false, 8, 0.0);
        let ends = speech_ends(&events);
        assert_eq!(ends.len(), 1, "fixed 640 ms Hangover must close at frame 20");
        assert_eq!(ends[0].2, 14 * VAD_FRAME_SAMPLES);
    }

    /// Test 7: Zero 128 ms lost-audio `pre_roll` hole — the 14 handover frames
    /// (`kept_last_idx + 1 ..= cur_frame_idx`) land losslessly in the next segment and the
    /// reconstructed PCM is sample-for-sample identical (no hole, no duplicate).
    #[test]
    fn preroll_zero_lost_audio_on_hangover_handover() {
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();
        let mut input_pcm_frames: Vec<[i16; VAD_FRAME_SAMPLES]> = Vec::new();

        let mut push = |eng: &mut VadEngine,
                        ev: &mut Vec<VadEvent>,
                        fr: &[f32; VAD_FRAME_SAMPLES],
                        prob: f32| {
            let mut i16_fr = [0i16; VAD_FRAME_SAMPLES];
            for (dst, &s) in i16_fr.iter_mut().zip(fr.iter()) {
                *dst = f32_to_i16(s);
            }
            input_pcm_frames.push(i16_fr);
            eng.step_with_probability(fr, prob, false, true, ev);
        };

        // 5 frames leading silence, then 16 frames of speech.
        for _ in 0..5 {
            push(&mut engine, &mut events, &silence_frame(), 0.05);
        }
        for f in 0..16 {
            let fr = voiced_frame(f, 0.55);
            push(&mut engine, &mut events, &fr, 0.90);
        }

        // Tagged sub-threshold silence markers (-1 LSB unique signature per frame) until Hangover.
        let mut hangover_fired = false;
        for step in 0..30 {
            let mut marker = [0.0f32; VAD_FRAME_SAMPLES];
            marker[0] = ((step as i16) + 1) as f32 / 32767.0;
            push(&mut engine, &mut events, &marker, 0.05);
            if !speech_ends(&events).is_empty() {
                hangover_fired = true;
                break;
            }
        }
        assert!(hangover_fired, "Hangover must fire during the pause");

        // Speaker resumes on the VERY NEXT frame.
        for f in 20..36 {
            let fr = voiced_frame(f, 0.55);
            push(&mut engine, &mut events, &fr, 0.90);
        }
        for _ in 0..25 {
            push(&mut engine, &mut events, &silence_frame(), 0.05);
        }

        let segs = collect_trimmed_segments(&events);
        assert_eq!(segs.len(), 2, "expected 2 segments across the Hangover boundary");
        assert_eq!(segs[0].reason, SpeechEndReason::Hangover);
        assert_eq!(segs[0].trim_tail_samples, 14 * VAD_FRAME_SAMPLES);

        let seg1_kept_last_ts = *segs[0].kept_chunk_ts.last().unwrap();
        let seg2_first_ts = segs[1].raw_chunk_ts[0];
        assert_eq!(
            seg2_first_ts,
            seg1_kept_last_ts + VAD_FRAME_MS,
            "expected exact zero-gap, zero-overlap frame continuity: seg1_kept_last={seg1_kept_last_ts}, seg2_first={seg2_first_ts}"
        );
        assert_eq!(segs[1].start_ms, seg1_kept_last_ts + VAD_FRAME_MS);

        // Every handed-over frame index must be present exactly once (no 128 ms hole).
        let first_idx = (segs[0].kept_chunk_ts[0] / VAD_FRAME_MS) as usize;
        let last_idx = (*segs[1].kept_chunk_ts.last().unwrap() / VAD_FRAME_MS) as usize;
        let mut expected_concat = Vec::new();
        for fr in &input_pcm_frames[first_idx..=last_idx] {
            expected_concat.extend_from_slice(fr);
        }
        let mut actual_concat = Vec::with_capacity(expected_concat.len());
        actual_concat.extend_from_slice(&segs[0].trimmed_pcm);
        actual_concat.extend_from_slice(&segs[1].trimmed_pcm);
        assert_eq!(
            actual_concat, expected_concat,
            "kept PCM across the Hangover boundary must reconstruct the original stream with ZERO hole"
        );
    }

    /// Test 8: 8 s `SoftCut` fires on a 256 ms breath pause, hands the last 3 frames into the next
    /// `pre_roll`, and falls back directly to `Silence` without a ghost `SpeechStart`.
    #[test]
    fn soft_cut_at_8s_hands_over_tail_frames() {
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();

        drive(&mut engine, &mut events, false, 5, 0.0);
        // 250 frames = 8.0 s of continuous speech.
        drive(&mut engine, &mut events, true, 250, 0.55);
        assert_eq!(speech_starts(&events).len(), 1);
        assert!(speech_ends(&events).is_empty(), "no cut before 8 s");

        // 8th consecutive breath-pause frame (256 ms) triggers SoftCut.
        drive(&mut engine, &mut events, false, 8, 0.0);
        let ends = speech_ends(&events);
        assert_eq!(ends.len(), 1, "expected exactly one SoftCut");
        assert_eq!(ends[0].1, SpeechEndReason::SoftCut);
        assert_eq!(ends[0].2, 3 * VAD_FRAME_SAMPLES, "SoftCut hands over 3 frames");
        assert_eq!(ends[0].3, 0);
        assert_eq!(engine.state, VadState::Silence, "SoftCut falls back to Silence");
        assert_eq!(
            speech_starts(&events).len(),
            1,
            "SoftCut must NOT emit a ghost SpeechStart"
        );

        // Speech resumes immediately -> second segment starts exactly at seg1.end_ms.
        drive(&mut engine, &mut events, true, 10, 0.55);
        drive(&mut engine, &mut events, false, 25, 0.0);
        let segs = collect_trimmed_segments(&events);
        assert_eq!(segs.len(), 2);
        let seg1_kept_last_ts = *segs[0].kept_chunk_ts.last().unwrap();
        assert_eq!(segs[1].raw_chunk_ts[0], seg1_kept_last_ts + VAD_FRAME_MS);
        assert_eq!(segs[1].start_ms, segs[0].end_ms);
    }

    /// Test 9: 12 s `HardCapValley` splits at the composite probability-energy valley
    /// (`0.75 * prob + 0.25 * norm_e`) within `<= 8` frames (4,096 samples) and carries exactly
    /// 0.5 s (`8,000` samples) of raw PCM into `hard_cut_overlap_pcm` ending at the valley.
    #[test]
    fn hard_cap_12s_composite_valley_and_half_second_overlap() {
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();

        drive(&mut engine, &mut events, false, 20, 0.0);
        let cap_frames = (DEFAULT_MAX_UTTERANCE_MS / VAD_FRAME_MS) as usize; // 375
        let mut valley_abs = 0usize;
        let mut emitted = 0usize;
        while engine.active_frames < cap_frames && emitted < 500 {
            // Place the valley exactly 3 frames (1,536 samples) before the hard-cap cut.
            let remaining = cap_frames - engine.active_frames;
            let is_valley = remaining == 3;
            let abs = engine.next_frame_idx as usize;
            if is_valley {
                valley_abs = abs;
            }
            let fr = voiced_frame(abs, if is_valley { 0.05 } else { 0.55 });
            let prob = if is_valley { 0.20 } else { 0.90 };
            engine.step_with_probability(&fr, prob, false, true, &mut events);
            emitted += 1;
        }
        assert!(valley_abs > 0, "valley frame must have been placed");

        let valley_pos = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    VadEvent::SpeechEnd {
                        reason: SpeechEndReason::HardCapValley,
                        ..
                    }
                )
            })
            .expect("expected HardCapValley SpeechEnd at 12 s");

        let (end_ms, trim_tail, split_tail, overlap_len, peak, eff_ms) = match &events[valley_pos] {
            VadEvent::SpeechEnd {
                end_ms,
                reason: SpeechEndReason::HardCapValley,
                trim_tail_samples,
                split_tail_samples,
                peak_speech_prob,
                effective_speech_ms,
                hard_cut_overlap_pcm,
            } => (
                *end_ms,
                *trim_tail_samples,
                *split_tail_samples,
                hard_cut_overlap_pcm.len(),
                *peak_speech_prob,
                *effective_speech_ms,
            ),
            other => panic!("expected HardCapValley, got {other:?}"),
        };
        assert_eq!(trim_tail, 0);
        assert_eq!(
            split_tail,
            2 * VAD_FRAME_SAMPLES,
            "valley 2 frames before the cap frame -> 1,024 split samples"
        );
        assert_eq!(end_ms, (valley_abs as u64 + 1) * VAD_FRAME_MS);
        assert_eq!(
            overlap_len, HARD_CUT_OVERLAP_SAMPLES,
            "exactly 0.5 s of hard-cut overlap PCM must be attached"
        );
        assert!(peak >= 0.90, "peak_speech_prob must track the segment maximum");
        assert!(eff_ms >= 11_000, "effective_speech_ms must cover the utterance");

        // Immediately followed by SpeechStart at the valley boundary, then frame 375's chunk.
        match &events[valley_pos + 1] {
            VadEvent::SpeechStart { start_ms } => assert_eq!(*start_ms, end_ms),
            other => panic!("expected immediate SpeechStart after HardCapValley, got {other:?}"),
        }

        // Dynamic hard-cap reduction honours the 6 s floor.
        let (mut engine2, cap2) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events2 = Vec::new();
        drive(&mut engine2, &mut events2, true, 200, 0.55);
        cap2.store(4_000, Ordering::Relaxed); // clamped to MIN_MAX_UTTERANCE_MS
        drive(&mut engine2, &mut events2, true, 20, 0.55);
        assert!(
            events2.iter().any(|e| matches!(
                e,
                VadEvent::SpeechEnd {
                    reason: SpeechEndReason::HardCapValley,
                    ..
                }
            )),
            "dynamic 6,000 ms floor HardCapValley must trigger"
        );
    }

    /// Test 10: Adaptive `p_floor` (20th percentile, `[0.0, 0.40]`) raises both thresholds during
    /// confirmed silence, and 4 s of confirmed silence resets Silero/GTCRN while PRESERVING it.
    #[test]
    fn adaptive_p_floor_and_silence_reset_preserve_baseline() {
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();

        // An ultra-quiet floor (0.02) keeps the base thresholds (clamped floors).
        for _ in 0..130 {
            engine.step_with_probability(&silence_frame(), 0.02, false, true, &mut events);
        }
        assert!((engine.p_floor() - 0.02).abs() < 0.02);
        let (trigger_quiet, release_quiet) = engine.current_thresholds();
        assert!(
            (release_quiet - 0.35).abs() < 0.02,
            "release must clamp at release_prob (0.35), got {release_quiet}"
        );
        assert!(
            (trigger_quiet - 0.50).abs() < 0.02,
            "trigger must clamp at base_trigger_prob (0.50), got {trigger_quiet}"
        );

        // A noisy floor (0.30) is still below release_prob, so it adaptively RAISES both thresholds.
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();
        for _ in 0..130 {
            engine.step_with_probability(&silence_frame(), 0.30, false, true, &mut events);
        }
        let p_floor = engine.p_floor();
        assert!(
            (p_floor - 0.30).abs() < 0.03,
            "expected 20th-percentile p_floor ~0.30, got {p_floor}"
        );
        let (trigger, release) = engine.current_thresholds();
        assert!(
            (release - (p_floor + 0.15)).abs() < 0.02,
            "release = p_floor + 0.15, got {release}"
        );
        assert!(
            (trigger - (p_floor + 0.33)).abs() < 0.02,
            "trigger = p_floor + 0.33, got {trigger}"
        );
        assert!(
            release > 0.35 && trigger > 0.50,
            "adaptive p_floor must raise both thresholds above their base values"
        );
        assert!(engine.silence_reset_count() == 0, "no activity yet -> no reset");

        // Speech burst then 4 s confirmed silence -> SilenceReset once.
        drive(&mut engine, &mut events, true, 10, 0.55);
        assert_eq!(speech_starts(&events).len(), 1);
        for _ in 0..160 {
            engine.step_with_probability(&silence_frame(), 0.30, false, true, &mut events);
        }
        assert_eq!(
            engine.silence_reset_count(),
            1,
            "4 s confirmed silence must reset Silero LSTM + GTCRN exactly once"
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, VadEvent::SilenceReset { .. })),
            "SilenceReset event must be emitted"
        );
        let p_floor_after = engine.p_floor();
        assert!(
            (p_floor_after - p_floor).abs() < 0.02,
            "p_floor must be preserved across silence reset: before={p_floor}, after={p_floor_after}"
        );

        // Within the 30 s cooldown a second burst+silence must NOT reset again.
        drive(&mut engine, &mut events, true, 10, 0.55);
        for _ in 0..160 {
            engine.step_with_probability(&silence_frame(), 0.30, false, true, &mut events);
        }
        assert_eq!(
            engine.silence_reset_count(),
            1,
            "30 s cooldown must suppress a second reset"
        );
    }

    /// Test 11: `is_transient_noise_segment` boundaries (`< 256 ms` AND `peak < 0.72`).
    #[test]
    fn transient_noise_segment_boundaries() {
        assert!(is_transient_noise_segment(96, 0.10));
        assert!(is_transient_noise_segment(224, 0.71));
        assert!(!is_transient_noise_segment(256, 0.10), "256 ms is not < 256 ms");
        assert!(!is_transient_noise_segment(96, 0.72), "0.72 is not < 0.72");
        assert!(!is_transient_noise_segment(640, 0.05));
        assert!(!is_transient_noise_segment(1_000, 0.95));
    }

    /// Test 12: D1 -> D2 residual-echo joint gate elevates the trigger probability to 0.75 when
    /// `far_active && !aec_converged`, blocking moderate-confidence residual echo.
    #[test]
    fn residual_echo_gating_elevates_threshold_from_050_to_075() {
        let frame = voiced_frame(0, 0.2);

        let (mut eng_gated, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut ev_gated = Vec::new();
        for _ in 0..5 {
            eng_gated.step_with_probability(&frame, 0.65, true, false, &mut ev_gated);
        }
        assert!(
            ev_gated.is_empty(),
            "0.65 prob must be blocked by the 0.75 echo gate, got {} events",
            ev_gated.len()
        );

        let (mut eng_open, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut ev_open = Vec::new();
        for _ in 0..5 {
            eng_open.step_with_probability(&frame, 0.65, true, true, &mut ev_open);
        }
        assert!(
            ev_open.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })),
            "same frames must trigger once aec_converged=true (threshold 0.50)"
        );

        // Strong near-end audio (real Silero p > 0.75) still triggers during double-talk.
        let (mut eng_strong, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut ev_strong = Vec::new();
        let speech = real_speech_22s_frames();
        for f in 0..8 {
            eng_strong
                .process_512_frame(&speech[f], true, false, &mut ev_strong)
                .unwrap();
        }
        assert!(
            ev_strong.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })),
            "strong near-end speech (p > 0.75) must still trigger during double-talk"
        );
    }

    /// Test 13: `MaybeSpeech` 4-frame hysteresis tolerates a single dip frame and rejects sparse noise.
    #[test]
    fn maybe_speech_hysteresis_accepts_dip_and_rejects_noise() {
        let voiced = voiced_frame(0, 0.25);
        let sil = silence_frame();

        for pattern in [[0.80f32, 0.80, 0.20, 0.80], [0.80, 0.40, 0.80, 0.80]] {
            let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut events = Vec::new();
            for _ in 0..5 {
                engine.step_with_probability(&sil, 0.05, false, true, &mut events);
            }
            for (idx, &p) in pattern.iter().enumerate() {
                let fr = if p >= 0.50 { &voiced } else { &sil };
                engine.step_with_probability(fr, p, false, true, &mut events);
                if idx < 3 {
                    assert!(
                        events.is_empty(),
                        "pattern {pattern:?} must not confirm before the 3rd trigger at idx={idx}"
                    );
                }
            }
            assert!(
                matches!(events.first(), Some(VadEvent::SpeechStart { start_ms: 0 })),
                "pattern {pattern:?} must confirm with 5-frame Pre-roll starting at 0 ms"
            );
            let chunk_count = events
                .iter()
                .filter(|e| matches!(e, VadEvent::AudioChunk { .. }))
                .count();
            assert_eq!(chunk_count, 5 + 4);
        }

        for pattern in [
            vec![0.80f32, 0.20, 0.20],
            vec![0.80, 0.80, 0.20, 0.20],
            vec![0.80, 0.40, 0.80, 0.40],
        ] {
            let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut events = Vec::new();
            for &p in &pattern {
                let fr = if p >= 0.50 { &voiced } else { &sil };
                engine.step_with_probability(fr, p, false, true, &mut events);
            }
            assert!(
                events.is_empty(),
                "noise/transient pattern {pattern:?} must NOT trigger SpeechStart"
            );
            assert_eq!(engine.state, VadState::Silence);
            assert!(engine.maybe_speech.is_empty());
            assert_eq!(engine.pre_roll.len(), pattern.len());
        }
    }

    /// Test 14: During `echo_guard`, intermediate probability frames in `MaybeSilence` freeze
    /// `silence_frames`, never trim weak audio, and still enforce `hard_cap_ms`.
    #[test]
    fn echo_guard_intermediate_prob_does_not_early_cut_and_enforces_hard_cap() {
        let voiced = voiced_frame(0, 0.25);
        let sil = silence_frame();

        // A: intermediate frames beyond hangover_frames must not close; real silence still closes.
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();
        for _ in 0..5 {
            engine.step_with_probability(&voiced, 0.90, false, true, &mut events);
        }
        for _ in 0..2 {
            engine.step_with_probability(&sil, 0.05, false, true, &mut events);
        }
        let frozen_sil = match engine.state {
            VadState::MaybeSilence { silence_frames, .. } => silence_frames,
            other => panic!("expected MaybeSilence, got {other:?}"),
        };
        for i in 0..25 {
            let p = 0.38 + (i % 5) as f32 * 0.05;
            engine.step_with_probability(&voiced, p, true, false, &mut events);
        }
        assert!(
            speech_ends(&events).is_empty(),
            "echo_guard intermediate prob must NOT fire a premature Hangover"
        );
        assert_eq!(
            engine.state,
            VadState::MaybeSilence {
                silence_frames: frozen_sil,
                trailing_silence_frames: 0,
            }
        );
        let mut ended = false;
        for _ in 0..30 {
            engine.step_with_probability(&sil, 0.05, false, true, &mut events);
            if !speech_ends(&events).is_empty() {
                ended = true;
                break;
            }
        }
        assert!(ended, "Hangover must still fire once genuine silence resumes");
        let segs = collect_trimmed_segments(&events);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].reason, SpeechEndReason::Hangover);
        assert_eq!(
            segs[0].trim_tail_samples,
            (20 - frozen_sil).saturating_sub(6) * VAD_FRAME_SAMPLES
        );

        // B: near the SoftCut boundary intermediate frames must not cut, hard cap still fires.
        let (mut engine, _) = make_engine(MIN_MAX_UTTERANCE_MS);
        let mut events = Vec::new();
        for _ in 0..145 {
            engine.step_with_probability(&voiced, 0.90, false, true, &mut events);
        }
        for _ in 0..4 {
            engine.step_with_probability(&sil, 0.05, false, true, &mut events);
        }
        for _ in 0..20 {
            engine.step_with_probability(&voiced, 0.50, true, false, &mut events);
        }
        assert!(
            !events.iter().any(|e| matches!(
                e,
                VadEvent::SpeechEnd {
                    reason: SpeechEndReason::SoftCut,
                    ..
                }
            )),
            "echo_guard intermediate prob must NOT prematurely trigger SoftCut"
        );
        for _ in 0..30 {
            engine.step_with_probability(&voiced, 0.50, true, false, &mut events);
        }
        assert!(
            events.iter().any(|e| matches!(
                e,
                VadEvent::SpeechEnd {
                    reason: SpeechEndReason::HardCapValley,
                    ..
                }
            )),
            "hard_cap_ms anti-deadlock guard must trigger HardCapValley"
        );

        // C: SessionStop right after intermediate weak audio trims 0 frames.
        let (mut eng_stop, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut ev_stop = Vec::new();
        for _ in 0..5 {
            eng_stop.step_with_probability(&voiced, 0.90, false, true, &mut ev_stop);
        }
        for _ in 0..12 {
            eng_stop.step_with_probability(&sil, 0.05, false, true, &mut ev_stop);
        }
        for _ in 0..10 {
            eng_stop.step_with_probability(&voiced, 0.55, true, false, &mut ev_stop);
        }
        eng_stop.flush_session_stop(&mut ev_stop);
        let segs_stop = collect_trimmed_segments(&ev_stop);
        assert_eq!(segs_stop.len(), 1);
        assert_eq!(segs_stop[0].trim_tail_samples, 0);
    }

    /// Test 15: Dedicated OS thread flushes `SessionStop` on channel close for both `SPEECH` and
    /// `MAYBE_SILENCE`, and the D1 -> D2 cascade stops cleanly.
    #[test]
    fn channel_close_flushes_session_stop_on_dedicated_os_thread() {
        // Subcase A: close during active SPEECH -> trim_tail_samples == 0
        {
            let (frame_tx, frame_rx) = std_mpsc::sync_channel::<CleanAudioFrame>(128);
            let (event_tx, mut event_rx) = tokio::sync::mpsc::channel::<VadEvent>(256);
            let max_cap = Arc::new(AtomicU64::new(DEFAULT_MAX_UTTERANCE_MS));
            let mut cfg = VadConfig::new(model_path());
            cfg.gtcrn_enabled = false;
            cfg.smart_turn_enabled = false;
            let handle = VadThreadHandle::spawn_with_model(
                shared_model().clone(),
                cfg,
                frame_rx,
                event_tx,
                max_cap,
            )
            .expect("spawn st-mic-vad thread");

            let mut host_ns = 1_000_000_000u64;
            let mut gen_a = SyntheticSpeechGen::new(0xAAAA_BBBB);
            let mut full_voiced = Vec::with_capacity(40 * 160);
            for _ in 0..13 {
                full_voiced.extend_from_slice(&gen_a.next_frame(0.55));
            }
            for chunk in full_voiced[..40 * 160].chunks_exact(160) {
                let mut pcm = [0.0f32; 160];
                pcm.copy_from_slice(chunk);
                frame_tx
                    .send(CleanAudioFrame {
                        pcm_16k_f32: pcm,
                        host_time_ns: host_ns,
                        far_active: false,
                        aec_converged: true,
                    })
                    .unwrap();
                host_ns += 10_000_000;
            }
            drop(frame_tx);
            handle.join().expect("VAD thread exited with error");

            let mut events = Vec::new();
            while let Ok(ev) = event_rx.try_recv() {
                events.push(ev);
            }
            assert!(events.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })));
            match events.last() {
                Some(VadEvent::SpeechEnd {
                    reason: SpeechEndReason::SessionStop,
                    trim_tail_samples: 0,
                    split_tail_samples: 0,
                    ..
                }) => {}
                other => panic!("expected SessionStop SpeechEnd with trim=0, got {other:?}"),
            }
        }

        // Subcase B: close during MAYBE_SILENCE -> exact trim ~= (10 - 6) * 512.
        {
            let (frame_tx, frame_rx) = std_mpsc::sync_channel::<CleanAudioFrame>(128);
            let (event_tx, mut event_rx) = tokio::sync::mpsc::channel::<VadEvent>(256);
            let max_cap = Arc::new(AtomicU64::new(DEFAULT_MAX_UTTERANCE_MS));
            let mut cfg = VadConfig::new(model_path());
            cfg.gtcrn_enabled = false;
            cfg.smart_turn_enabled = false;
            let handle = VadThreadHandle::spawn_with_model(
                shared_model().clone(),
                cfg,
                frame_rx,
                event_tx,
                max_cap,
            )
            .expect("spawn st-mic-vad thread");

            let mut stream = Vec::new();
            let mut gen_b = SyntheticSpeechGen::new(0xCCCC_DDDD);
            for _ in 0..10 {
                stream.extend_from_slice(&gen_b.next_frame(0.55));
            }
            for _ in 0..10 {
                stream.extend_from_slice(&silence_frame());
            }
            assert_eq!(stream.len(), 64 * 160);

            let mut host_ns = 2_000_000_000u64;
            for chunk in stream.chunks_exact(160) {
                let mut pcm = [0.0f32; 160];
                pcm.copy_from_slice(chunk);
                frame_tx
                    .send(CleanAudioFrame {
                        pcm_16k_f32: pcm,
                        host_time_ns: host_ns,
                        far_active: false,
                        aec_converged: true,
                    })
                    .unwrap();
                host_ns += 10_000_000;
            }
            drop(frame_tx);
            handle.join().expect("VAD thread exited with error");

            let mut events = Vec::new();
            while let Ok(ev) = event_rx.try_recv() {
                events.push(ev);
            }
            match events.last() {
                Some(VadEvent::SpeechEnd {
                    reason: SpeechEndReason::SessionStop,
                    trim_tail_samples,
                    split_tail_samples: 0,
                    ..
                }) => {
                    assert!(
                        *trim_tail_samples >= 3 * VAD_FRAME_SAMPLES
                            && *trim_tail_samples <= 4 * VAD_FRAME_SAMPLES,
                        "expected trim_tail_samples ~2048 in MAYBE_SILENCE SessionStop, got {trim_tail_samples}"
                    );
                }
                other => panic!("expected SessionStop SpeechEnd in MAYBE_SILENCE, got {other:?}"),
            }
        }
    }

    /// Test 16: Brief 64 ms transient is rejected, and the full D1 -> D2 cascade stops cleanly.
    #[test]
    fn brief_transient_rejected_and_d1_to_d2_cascade_stop() {
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();
        let speech = real_speech_22s_frames();
        for _ in 0..5 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }
        for f in 0..2 {
            engine
                .process_512_frame(&speech[f], false, true, &mut events)
                .unwrap();
        }
        for _ in 0..10 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }
        assert!(
            events.is_empty(),
            "64 ms transient must not trigger SpeechStart, got {} events",
            events.len()
        );

        // Full D1 (`audio`) -> bounded sync_channel -> D2 (`vad`) OS threads + cascade stop.
        let (ingress, consumers) = crate::mic::audio::create_audio_bridge();
        let audio_cfg = crate::mic::audio::AudioConfig::default();
        let (clean_tx, clean_rx) = std_mpsc::sync_channel(audio_cfg.clean_channel_capacity);
        let (vad_tx, mut vad_rx) = tokio::sync::mpsc::channel(256);
        let max_cap = Arc::new(AtomicU64::new(DEFAULT_MAX_UTTERANCE_MS));

        ingress.update_latencies(15_000_000, 10_000_000, 16_000, 48_000, 1);
        let dsp = crate::mic::audio::DspThreadHandle::spawn(consumers, clean_tx, audio_cfg)
            .expect("spawn D1 DSP thread");
        let mut cfg = VadConfig::new(model_path());
        cfg.gtcrn_enabled = false;
        cfg.smart_turn_enabled = false;
        let vad = VadThreadHandle::spawn_with_model(
            shared_model().clone(),
            cfg,
            clean_rx,
            vad_tx,
            max_cap,
        )
        .expect("spawn D2 VAD thread");
        ingress.set_capturing(true);

        let mut pcm_16k = Vec::new();
        for f in 0..16 {
            pcm_16k.extend_from_slice(&speech[f]);
        }
        let mut host_ns = 1_000_000_000u64;
        for (idx, chunk) in pcm_16k.chunks_exact(160).enumerate() {
            assert!(ingress.push_near(chunk, host_ns, (idx * 160) as f64, 16_000, 1));
            host_ns += 10_000_000;
            if idx % 8 == 7 {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }

        ingress.set_capturing(false);
        let _consumers = dsp.drain_and_reclaim();
        vad.join().expect("D2 VAD thread failed during cascade stop");

        let mut vad_events = Vec::new();
        while let Ok(ev) = vad_rx.try_recv() {
            vad_events.push(ev);
        }
        assert!(
            vad_events.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })),
            "expected D1->D2 pipeline to detect real speech"
        );
        assert!(
            matches!(
                vad_events.last(),
                Some(VadEvent::SpeechEnd {
                    reason: SpeechEndReason::SessionStop,
                    ..
                })
            ),
            "expected cascading SessionStop at end of D1->D2 stream, got {:?}",
            vad_events.last()
        );
    }

    /// Test 17: With the real GTCRN model present, the sidechain stays group-delay aligned: Silero
    /// scores denoised audio while emitted `AudioChunk` samples remain the raw (aligned) PCM.
    #[test]
    fn gtcrn_sidechain_alignment_when_model_present() {
        let Some(gtcrn_path) = crate::audio::vad::resolve_gtcrn_model_path() else {
            eprintln!("gtcrn_simple.onnx not installed; sidechain alignment test skipped");
            return;
        };
        let cap = Arc::new(AtomicU64::new(DEFAULT_MAX_UTTERANCE_MS));
        let mut cfg = VadConfig::new(model_path());
        cfg.gtcrn_enabled = true;
        cfg.gtcrn_model_path = Some(gtcrn_path);
        cfg.smart_turn_enabled = false;
        let mut engine = VadEngine::new(shared_model(), cfg, cap);
        assert!(engine.is_gtcrn_active(), "GTCRN sidechain must load");
        assert!(
            engine.take_initial_diagnostic().is_none(),
            "no degradation diagnostic when the model is present"
        );

        // Feed 10 ms frames and verify every emitted chunk is 512 raw samples with monotonic ts.
        let speech = real_speech_22s_frames();
        let mut events = Vec::new();
        let mut host_ns = 0u64;
        for f in 0..20 {
            for chunk in speech[f].chunks_exact(160) {
                let mut pcm = [0.0f32; 160];
                pcm.copy_from_slice(chunk);
                engine
                    .process_clean_frame(
                        &CleanAudioFrame {
                            pcm_16k_f32: pcm,
                            host_time_ns: host_ns,
                            far_active: false,
                            aec_converged: true,
                        },
                        &mut events,
                    )
                    .unwrap();
                host_ns += 10_000_000;
            }
        }
        assert!(
            events.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })),
            "GTCRN sidechain must still detect real speech"
        );
        let mut last_ts: Option<u64> = None;
        for ev in &events {
            if let VadEvent::AudioChunk { pcm_s16le, ts_ms } = ev {
                assert_eq!(pcm_s16le.len(), VAD_FRAME_SAMPLES);
                if let Some(prev) = last_ts {
                    assert_eq!(*ts_ms, prev + VAD_FRAME_MS, "sidechain must stay sample-aligned");
                }
                last_ts = Some(*ts_ms);
            }
        }

        // Missing model -> one non-fatal gtcrn_unavailable diagnostic + zero-delay pass-through.
        let mut cfg2 = VadConfig::new(model_path());
        cfg2.gtcrn_enabled = true;
        cfg2.gtcrn_model_path = Some(PathBuf::from("/nonexistent/gtcrn_simple.onnx"));
        cfg2.smart_turn_enabled = false;
        let mut engine2 = VadEngine::new(
            shared_model(),
            cfg2,
            Arc::new(AtomicU64::new(DEFAULT_MAX_UTTERANCE_MS)),
        );
        assert!(!engine2.is_gtcrn_active());
        let mut events2 = Vec::new();
        engine2
            .process_clean_frame(
                &CleanAudioFrame {
                    pcm_16k_f32: [0.0f32; 160],
                    host_time_ns: 0,
                    far_active: false,
                    aec_converged: true,
                },
                &mut events2,
            )
            .unwrap();
        assert!(matches!(
            events2.first(),
            Some(VadEvent::Diagnostic { code, .. }) if code == GTCRN_UNAVAILABLE_CODE
        ));
        let mut events3 = Vec::new();
        engine2
            .process_clean_frame(
                &CleanAudioFrame {
                    pcm_16k_f32: [0.0f32; 160],
                    host_time_ns: 10_000_000,
                    far_active: false,
                    aec_converged: true,
                },
                &mut events3,
            )
            .unwrap();
        assert!(
            events3.is_empty(),
            "gtcrn_unavailable diagnostic must be emitted exactly once"
        );
    }
}
