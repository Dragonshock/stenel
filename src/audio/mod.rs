//! Audio mode (`v2` zero-regression pipeline — 024 Solution C):
//! `audio` (Tap-Only single master clock + 200 ms pause watchdog + phase-safe mix + -1 dBFS limiter)
//! -> `vad` (shared Silero VAD + GTCRN sidechain + 640 ms hangover + 8-12 s split + 4 s silence reset)
//! -> `local_asr` (shared Paraformer INT8 with 4,096-sample lag) + `asr` (Branch A/B cloud refine, BGM gate)
//! -> `corrector` (video-domain 1-4 sentence micro-batching `deepseek-v4.1-flash-1017`, progressive `rev=101` + `rev=102`, watermark `drop`).

pub mod asr;
pub mod audio;
pub mod corrector;
pub mod vad;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::credentials::ResolvedCredentials;
use crate::ipc::{
    CaptureTarget, CorrectorState, ServerEvent, SessionState, TapState, error_code,
};
use crate::local_asr::{
    LocalAsrError, LocalAsrEvent, LocalAsrInput, LocalAsrInputSender, LocalAsrManager,
    LocalAsrSessionCancel, LocalAsrSessionParams,
};
use crate::silero::CompiledSileroModel;

use self::asr::{
    AsrActor, AsrContextUpdate, AsrEvent, AsrInput, AsrSessionConfig, CLOUD_ASR_DEEP_QUEUE_CAPACITY,
    CLOUD_ASR_MAX_CONCURRENCY, CloudAsrRefiner, CloudRefineResult, DEFAULT_CLOUD_ASR_MODEL,
};
use self::audio::{
    AudioConfig, AudioConsumers, AudioIngress, AudioThreadHandle, StreamEventKind, VideoAudioFrame,
};
use self::corrector::{
    ContextRingBuffer, CorrectorActor, CorrectorConfig, CorrectorEvent, CorrectorHandle,
    CorrectorHealth, CorrectorInput, build_source_fallback_correction,
    detect_watermark_hallucination,
};
use self::vad::{DEFAULT_HARD_CAP_MS, SpeechEndReason, VadConfig, VadEvent, VadThreadHandle};

// ============================================================================
// Coordinator Tuning Constants (v2 zero-regression)
// ============================================================================

/// Branch A background deep queue capacity (`>= 32`).
pub const BG_CLOUD_QUEUE_CAPACITY: usize = CLOUD_ASR_DEEP_QUEUE_CAPACITY;

/// Maximum buffered out-of-order entries in `BG_CORRECTOR_REORDER_WINDOW` (V2-ADV-15).
pub const BG_REORDER_MAX_ENTRIES: usize = 64;

/// Maximum wait duration before releasing head of `BG_CORRECTOR_REORDER_WINDOW` (V2-ADV-15).
pub const BG_REORDER_MAX_WAIT: Duration = Duration::from_secs(3);

/// Branch B maximum concurrent in-flight foreground fallback utterances.
pub const BRANCH_B_MAX_IN_FLIGHT: usize = 16;

/// Branch B BGM gating: minimum non-empty audio length (`500 ms` @ 16 kHz = `8,000` samples).
pub const BRANCH_B_MIN_PCM_SAMPLES: usize = 8_000;

/// Branch B BGM gating: minimum segment peak Silero speech probability (`0.70`).
pub const BRANCH_B_MIN_PEAK_PROB: f32 = 0.70;

/// Cooperative word-gap soft-cut: minimum utterance duration before requesting SoftCut (`8 s`).
pub const WORD_GAP_SOFT_CUT_ELAPSED: Duration = Duration::from_millis(8_000);

/// Cooperative word-gap soft-cut: local interim stall window triggering SoftCut (`2,000 ms`).
pub const WORD_GAP_STALL_DURATION: Duration = Duration::from_millis(2_000);

/// Maximum duration a pending Branch B slot may block subsequent Branch A utterances (`1,500 ms`).
pub const BRANCH_B_EMIT_BLOCK_MAX_WAIT: Duration = Duration::from_millis(1_500);

/// Stage-1 graceful shutdown drain ceiling (`15 s`).
pub const STAGE1_DRAIN_TIMEOUT: Duration = Duration::from_secs(15);

/// Stage-2 graceful shutdown drain ceiling (`8 s`).
pub const STAGE2_DRAIN_TIMEOUT: Duration = Duration::from_secs(8);

/// Maximum non-overlap duration (ms) eligible for pure-overlap-tail discard (V2-ADV-07).
pub const PURE_OVERLAP_TAIL_MAX_DURATION_MS: u64 = 600;

// ============================================================================
// Hard-Cut 0.5 s Overlap Text Deduplication (V2-ADV-07, zero-regression)
// ============================================================================

/// Result of ordered hard-cut 0.5 s overlap deduplication between `seg-K` and `seg-(K+1)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HardCutDedupResult {
    Keep(String),
    DiscardPureOverlapTail,
}

#[derive(Debug, Clone, Copy)]
struct NormChar {
    ch: char,
    byte_start: usize,
    byte_end: usize,
    is_latin_or_digit: bool,
}

#[inline]
fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0x2CEB0..=0x2EBEF
    )
}

#[inline]
fn is_latin_or_digit_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || (ch.is_alphabetic() && !is_cjk_char(ch))
}

fn build_normalized_view(s: &str) -> Vec<NormChar> {
    let mut out = Vec::with_capacity(s.len().min(256));
    for (idx, ch) in s.char_indices() {
        if ch.is_alphanumeric() {
            let norm = if ch.is_ascii() {
                ch.to_ascii_lowercase()
            } else {
                ch
            };
            out.push(NormChar {
                ch: norm,
                byte_start: idx,
                byte_end: idx + ch.len_utf8(),
                is_latin_or_digit: is_latin_or_digit_char(norm),
            });
        }
    }
    out
}

fn is_left_latin_word_boundary(raw: &str, byte_start: usize) -> bool {
    if byte_start == 0 {
        return true;
    }
    match raw[..byte_start].chars().next_back() {
        Some(prev) => !is_latin_or_digit_char(prev),
        None => true,
    }
}

fn is_right_latin_word_boundary(raw: &str, byte_end: usize) -> bool {
    if byte_end >= raw.len() {
        return true;
    }
    match raw[byte_end..].chars().next() {
        Some(next) => !is_latin_or_digit_char(next),
        None => true,
    }
}

fn is_leading_orphan_punct(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            ',' | '，'
                | '.'
                | '。'
                | '、'
                | ';'
                | '；'
                | ':'
                | '：'
                | '!'
                | '！'
                | '?'
                | '？'
                | '—'
                | '-'
                | '…'
                | '·'
                | '》'
                | '」'
                | '』'
                | ')'
                | '）'
                | ']'
                | '】'
        )
}

fn is_reduplication_protected(
    prev_norm: &[NormChar],
    cur_norm: &[NormChar],
    overlap_len: usize,
) -> bool {
    let overlap = &cur_norm[..overlap_len];
    if overlap.is_empty() {
        return false;
    }
    let first = overlap[0].ch;
    if overlap.iter().all(|c| c.ch == first) {
        return true;
    }

    if overlap_len >= 2 && cur_norm.len() >= overlap_len * 2 {
        let cur_repeats = (0..overlap_len).all(|i| cur_norm[i].ch == cur_norm[overlap_len + i].ch);
        if cur_repeats {
            let prev_has_double = prev_norm.len() >= overlap_len * 2
                && (0..overlap_len)
                    .all(|i| prev_norm[prev_norm.len() - overlap_len * 2 + i].ch == cur_norm[i].ch);
            if !prev_has_double {
                return true;
            }
        }
    }

    if overlap_len >= 4 && overlap_len.is_multiple_of(2) {
        let half = overlap_len / 2;
        if (0..half).all(|i| overlap[i].ch == overlap[half + i].ch)
            && overlap.iter().all(|c| !c.is_latin_or_digit)
        {
            return true;
        }
    }

    false
}

fn hard_cut_latin_token_ok(
    slice: &[NormChar],
    prev_tail: &str,
    prev_byte_start: usize,
    cur_trimmed: &str,
    check_right_boundary: bool,
) -> bool {
    let has_latin = slice.iter().any(|c| c.is_latin_or_digit);
    if !has_latin {
        return true;
    }
    if slice[0].is_latin_or_digit && !is_left_latin_word_boundary(prev_tail, prev_byte_start) {
        return false;
    }
    if check_right_boundary
        && slice[slice.len() - 1].is_latin_or_digit
        && !is_right_latin_word_boundary(cur_trimmed, slice[slice.len() - 1].byte_end)
    {
        return false;
    }
    if slice.len() >= 4 {
        return true;
    }
    let has_cjk_or_non_latin = slice.iter().any(|c| !c.is_latin_or_digit);
    let has_digit = slice.iter().any(|c| c.ch.is_ascii_digit());
    let raw_slice = &cur_trimmed[slice[0].byte_start..slice[slice.len() - 1].byte_end];
    let all_upper = raw_slice
        .chars()
        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
    slice.len() >= 2 && (has_cjk_or_non_latin || has_digit || all_upper)
}

/// Deterministic hard-cut 0.5 s overlap deduplicator executed strictly in ascending `seg_seq`
/// order inside `BG_CORRECTOR_REORDER_WINDOW` (V2-ADV-07).
pub fn dedup_hard_cut_overlap(
    prev_tail: &str,
    cur_head: &str,
    non_overlap_duration_ms: u64,
) -> HardCutDedupResult {
    let cur_trimmed = cur_head
        .trim()
        .trim_start_matches(is_leading_orphan_punct)
        .trim();
    if prev_tail.trim().is_empty() || cur_trimmed.is_empty() {
        return HardCutDedupResult::Keep(cur_trimmed.to_owned());
    }

    let prev_norm = build_normalized_view(prev_tail);
    let cur_norm = build_normalized_view(cur_trimmed);
    if prev_norm.len() < 2 || cur_norm.len() < 2 {
        return HardCutDedupResult::Keep(cur_trimmed.to_owned());
    }

    if non_overlap_duration_ms < PURE_OVERLAP_TAIL_MAX_DURATION_MS
        && cur_norm.len() >= 2
        && cur_norm.len() <= 12
        && prev_norm.len() >= cur_norm.len()
    {
        let start_in_prev = prev_norm.len() - cur_norm.len();
        let exact_suffix = prev_norm[start_in_prev..]
            .iter()
            .zip(cur_norm.iter())
            .all(|(a, b)| a.ch == b.ch);
        if exact_suffix
            && hard_cut_latin_token_ok(
                &cur_norm,
                prev_tail,
                prev_norm[start_in_prev].byte_start,
                cur_trimmed,
                false,
            )
            && !is_reduplication_protected(&prev_norm, &cur_norm, cur_norm.len())
        {
            return HardCutDedupResult::DiscardPureOverlapTail;
        }
    }

    let max_trim = ((cur_norm.len() as f64) * 0.60).floor() as usize;
    let max_k = 12usize.min(prev_norm.len()).min(max_trim);
    if max_k < 2 {
        return HardCutDedupResult::Keep(cur_trimmed.to_owned());
    }

    for k in (2..=max_k).rev() {
        let prev_start = prev_norm.len() - k;
        let matches = prev_norm[prev_start..]
            .iter()
            .zip(cur_norm[..k].iter())
            .all(|(a, b)| a.ch == b.ch);
        if !matches {
            continue;
        }

        if !hard_cut_latin_token_ok(
            &cur_norm[..k],
            prev_tail,
            prev_norm[prev_start].byte_start,
            cur_trimmed,
            true,
        ) {
            continue;
        }

        if is_reduplication_protected(&prev_norm, &cur_norm, k) {
            continue;
        }

        let cut_byte = cur_norm[k - 1].byte_end;
        let remainder = cur_trimmed[cut_byte..]
            .trim_start_matches(is_leading_orphan_punct)
            .trim();
        if !remainder.is_empty() {
            return HardCutDedupResult::Keep(remainder.to_owned());
        }
        if non_overlap_duration_ms < PURE_OVERLAP_TAIL_MAX_DURATION_MS {
            return HardCutDedupResult::DiscardPureOverlapTail;
        }
    }

    HardCutDedupResult::Keep(cur_trimmed.to_owned())
}

pub fn format_target_desc(target: &CaptureTarget) -> String {
    match target {
        CaptureTarget::GlobalExcludeSelf => "global_exclude_self".to_owned(),
        CaptureTarget::BundleIds { bundle_ids } => {
            format!("bundle_ids:{}", bundle_ids.join(","))
        }
        CaptureTarget::Pids { pids } => {
            let joined = pids
                .iter()
                .map(|p| p.to_string())
                .collect::<Vec<_>>()
                .join(",");
            format!("pids:{joined}")
        }
    }
}

fn log_line(log_path: Option<&Path>, msg: &str) {
    if let Some(path) = log_path
        && let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path)
    {
        let _ = writeln!(file, "[stenel-audio] {msg}");
        return;
    }
    eprintln!("[stenel-audio] {msg}");
}

// ============================================================================
// Audio Active Session State & Pipeline Events
// ============================================================================

#[derive(Debug, Default, Clone)]
struct VadSegmentMeta {
    hard_cut_overlap_pcm: Vec<i16>,
    peak_speech_prob: f32,
    effective_duration_ms: u64,
}

struct BgCloudJob {
    seg_seq: u64,
    segment_id: String,
    local_draft: String,
    clean_pcm: Vec<i16>,
    hard_cut_overlap_pcm: Vec<i16>,
    effective_duration_ms: u64,
    peak_speech_prob: f32,
}

pub(crate) struct BgCloudOutcome {
    seg_seq: u64,
    segment_id: String,
    local_draft: String,
    had_hard_cut_overlap: bool,
    effective_duration_ms: u64,
    peak_speech_prob: f32,
    cloud_ms: u64,
    result: CloudRefineResult,
}

struct PendingReorderItem {
    outcome: BgCloudOutcome,
    arrived_at: Instant,
}

pub(crate) struct BranchBOutcome {
    seg_seq: u64,
    segment_id: String,
    had_hard_cut_overlap: bool,
    meta: VadSegmentMeta,
    result: CloudRefineResult,
}

enum FinalEmitSlot {
    BranchA {
        segment_id: String,
        local_text: String,
        clean_pcm: Vec<i16>,
        meta: VadSegmentMeta,
        will_correct: bool,
    },
    PendingBranchB {
        started_at: Instant,
    },
    BranchBReady {
        segment_id: String,
        cloud_text: String,
        had_hard_cut_overlap: bool,
        meta: VadSegmentMeta,
    },
    Skipped,
}

enum SessionPipeline {
    Hybrid {
        local_gen: u64,
        local_input_tx: Option<LocalAsrInputSender>,
        local_event_rx: mpsc::Receiver<LocalAsrEvent>,
        local_event_open: bool,
        local_cancel: LocalAsrSessionCancel,
        bg_refiner: Option<CloudAsrRefiner>,
        fg_refiner: Option<CloudAsrRefiner>,
        bg_cloud_tx: Option<mpsc::Sender<BgCloudJob>>,
        bg_dispatcher_task: Option<JoinHandle<()>>,
        bg_outcome_rx: mpsc::UnboundedReceiver<BgCloudOutcome>,
        bg_outcome_open: bool,
        branch_b_tx: mpsc::UnboundedSender<BranchBOutcome>,
        branch_b_rx: mpsc::UnboundedReceiver<BranchBOutcome>,
        branch_b_open: bool,
        branch_b_in_flight: usize,
        cloud_cancel: CancellationToken,
        next_seg_seq: u64,
        active_vad_seg_seq: Option<u64>,
        next_hard_cut_overlap_pcm: Vec<i16>,
        vad_seg_meta: HashMap<u64, VadSegmentMeta>,
        emit_queue: BTreeMap<u64, FinalEmitSlot>,
        next_emit_seq: u64,
        expected_bg_seqs: BTreeSet<u64>,
        expected_bg_base_texts: HashMap<u64, (String, String)>,
        bg_reorder_window: BTreeMap<u64, PendingReorderItem>,
        last_committed_text_by_seq: BTreeMap<u64, String>,
        local_ms_by_seq: HashMap<u64, u64>,
        active_seg_start_instant: Option<Instant>,
        last_local_interim_instant: Option<Instant>,
        local_warning_emitted: bool,
    },
    CloudOnly {
        asr_input_tx: Option<mpsc::Sender<AsrInput>>,
        asr_context_tx: Option<mpsc::Sender<AsrContextUpdate>>,
        asr_event_rx: mpsc::Receiver<AsrEvent>,
        asr_event_open: bool,
        asr_cancel: CancellationToken,
        asr_task: Option<JoinHandle<()>>,
    },
}

/// Parameters required to start an Audio session from `CoreEngine`.
pub struct AudioStartParams {
    pub session_id: String,
    pub client_id: u64,
    pub target: CaptureTarget,
    pub asr_model: String,
    pub correction_model: Option<String>,
    pub credentials: ResolvedCredentials,
    pub vad_model_path: PathBuf,
    pub silero_model: CompiledSileroModel,
    pub gtcrn_model_path: Option<PathBuf>,
    pub paraformer_dir: Option<PathBuf>,
    pub local_asr: Option<Arc<LocalAsrManager>>,
    pub audio_config: AudioConfig,
    pub vad_config_override: Option<VadConfig>,
    pub ingress: Arc<AudioIngress>,
    pub consumers: AudioConsumers,
    pub outbound_tx: mpsc::Sender<ServerEvent>,
    pub log_path: Option<PathBuf>,
    /// Optional ASR language hint (`None` = gateway auto-LID, the audio-mode default).
    pub asr_language: Option<String>,
    /// Unified hotword glossary (file + inline) shared by ASR bias and the LLM corrector.
    pub hotwords: Vec<String>,
    /// Resolved ASR backend label reported in `status.asr_backend` (`"mlx"` / `"cloud"` /
    /// `"local_only"`); downgraded to `"local_only"` automatically when offline.
    pub asr_backend_label: String,
}

/// Returned if `start_audio_session` fails before launching, always returning `AudioConsumers`.
pub struct AudioStartFailure {
    pub consumers: AudioConsumers,
}

/// Internal runtime event surfaced by [`AudioActiveSession::next_pipeline_event`].
pub(crate) enum AudioPipelineEvent {
    Vad(Option<VadEvent>),
    LocalAsr(Option<LocalAsrEvent>),
    BgCloud(Option<BgCloudOutcome>),
    BranchB(Option<BranchBOutcome>),
    CloudOnlyAsr(Option<AsrEvent>),
    Corrector(Option<CorrectorEvent>),
}

/// Active running Audio (`v2`) session owned by `CoreEngine`.
pub struct AudioActiveSession {
    pub session_id: String,
    pub client_id: u64,
    pub target_desc: String,
    pub tap_state: TapState,
    pub gtcrn_active: bool,
    pub corrector_state: CorrectorState,
    pub offline_local_only: bool,
    /// `"mlx"` / `"cloud"` / `"local_only"`, echoed in every `Status` event (`[AUDIO·MLX]`).
    pub asr_backend_label: String,
    pub draining: bool,
    pub last_local_asr_gen: u64,
    max_utterance_ms: Arc<AtomicU64>,
    word_gap_cut_requested: Arc<AtomicBool>,
    context_ring: Arc<Mutex<ContextRingBuffer>>,
    audio_thread: Option<AudioThreadHandle>,
    vad_thread: Option<VadThreadHandle>,
    vad_rx: mpsc::Receiver<VadEvent>,
    vad_open: bool,
    pipeline: SessionPipeline,
    corrector_handle: Option<CorrectorHandle>,
    corrector_paused: Arc<AtomicBool>,
    corrector_event_rx: Option<mpsc::Receiver<CorrectorEvent>>,
    corrector_cancel: CancellationToken,
    corrector_task: Option<JoinHandle<()>>,
    corr_enqueued_at: HashMap<String, Instant>,
    warmup_cancel: CancellationToken,
    warmup_tasks: Vec<JoinHandle<()>>,
    outbound_tx: mpsc::Sender<ServerEvent>,
    log_path: Option<PathBuf>,
}

impl AudioActiveSession {
    pub fn status_event(&self, state: SessionState) -> ServerEvent {
        ServerEvent::audio_status(
            self.session_id.clone(),
            state,
            self.tap_state,
            self.target_desc.clone(),
            self.gtcrn_active,
            self.corrector_state,
            self.offline_local_only,
        )
        .with_asr_backend(Some(self.asr_backend_label.clone()))
    }

    pub fn corrector_accepting(&self) -> bool {
        self.corrector_handle.is_some()
            && !self.corrector_paused.load(Ordering::Acquire)
            && self.corrector_state != CorrectorState::Disabled
    }

    async fn send_event(&self, ev: ServerEvent) {
        let _ = self.outbound_tx.send(ev).await;
    }

    pub async fn handle_stream_event(&mut self, kind: StreamEventKind, ingress: &AudioIngress) {
        if self.draining {
            return;
        }
        match kind {
            StreamEventKind::Resumed | StreamEventKind::TargetsUpdated => {
                ingress.set_target_output_running(true);
                if self.tap_state == TapState::WaitingForTarget {
                    self.tap_state = TapState::Active;
                    let status = self.status_event(SessionState::Recording);
                    self.send_event(status).await;
                }
            }
            StreamEventKind::Paused
            | StreamEventKind::Seek
            | StreamEventKind::TopologyRebuild
            | StreamEventKind::Unknown => {}
        }
    }

    /// Poll the next internal pipeline event while recording.
    pub(crate) async fn next_pipeline_event(&mut self) -> AudioPipelineEvent {
        let vad_open = self.vad_open;
        let has_corr = self.corrector_event_rx.is_some();
        match &mut self.pipeline {
            SessionPipeline::Hybrid {
                local_event_rx,
                local_event_open,
                bg_outcome_rx,
                bg_outcome_open,
                branch_b_rx,
                branch_b_open,
                ..
            } => {
                let local_open = *local_event_open;
                let bg_open = *bg_outcome_open;
                let bb_open = *branch_b_open;
                let vad_rx = &mut self.vad_rx;
                let corr_rx = &mut self.corrector_event_rx;
                tokio::select! {
                    biased;
                    ev = vad_rx.recv(), if vad_open => AudioPipelineEvent::Vad(ev),
                    ev = local_event_rx.recv(), if local_open => AudioPipelineEvent::LocalAsr(ev),
                    ev = bg_outcome_rx.recv(), if bg_open => AudioPipelineEvent::BgCloud(ev),
                    ev = branch_b_rx.recv(), if bb_open => AudioPipelineEvent::BranchB(ev),
                    ev = async { corr_rx.as_mut().unwrap().recv().await }, if has_corr => AudioPipelineEvent::Corrector(ev),
                }
            }
            SessionPipeline::CloudOnly {
                asr_event_rx,
                asr_event_open,
                ..
            } => {
                let asr_open = *asr_event_open;
                let vad_rx = &mut self.vad_rx;
                let corr_rx = &mut self.corrector_event_rx;
                tokio::select! {
                    biased;
                    ev = vad_rx.recv(), if vad_open => AudioPipelineEvent::Vad(ev),
                    ev = asr_event_rx.recv(), if asr_open => AudioPipelineEvent::CloudOnlyAsr(ev),
                    ev = async { corr_rx.as_mut().unwrap().recv().await }, if has_corr => AudioPipelineEvent::Corrector(ev),
                }
            }
        }
    }

    /// Process a polled [`AudioPipelineEvent`]. Returns `true` if a fatal cloud error requires stopping.
    pub(crate) async fn dispatch_pipeline_event(&mut self, ev: AudioPipelineEvent) -> bool {
        match ev {
            AudioPipelineEvent::Vad(Some(v)) => {
                self.handle_vad_event(v).await;
                false
            }
            AudioPipelineEvent::Vad(None) => {
                self.vad_open = false;
                false
            }
            AudioPipelineEvent::LocalAsr(Some(l)) => {
                self.handle_local_asr_event(l).await;
                false
            }
            AudioPipelineEvent::LocalAsr(None) => {
                if let SessionPipeline::Hybrid {
                    local_event_open, ..
                } = &mut self.pipeline
                {
                    *local_event_open = false;
                }
                false
            }
            AudioPipelineEvent::BgCloud(Some(bg)) => {
                self.handle_bg_cloud_outcome(bg).await;
                false
            }
            AudioPipelineEvent::BgCloud(None) => {
                if let SessionPipeline::Hybrid {
                    bg_outcome_open, ..
                } = &mut self.pipeline
                {
                    *bg_outcome_open = false;
                }
                false
            }
            AudioPipelineEvent::BranchB(Some(bb)) => {
                self.handle_branch_b_outcome(bb).await;
                false
            }
            AudioPipelineEvent::BranchB(None) => {
                if let SessionPipeline::Hybrid { branch_b_open, .. } = &mut self.pipeline {
                    *branch_b_open = false;
                }
                false
            }
            AudioPipelineEvent::CloudOnlyAsr(Some(a)) => self.handle_cloud_only_asr_event(a).await,
            AudioPipelineEvent::CloudOnlyAsr(None) => {
                if let SessionPipeline::CloudOnly { asr_event_open, .. } = &mut self.pipeline {
                    *asr_event_open = false;
                }
                false
            }
            AudioPipelineEvent::Corrector(Some(c)) => {
                self.handle_corrector_event(c).await;
                false
            }
            AudioPipelineEvent::Corrector(None) => {
                self.corrector_event_rx = None;
                false
            }
        }
    }

    pub async fn handle_periodic_tick(&mut self) {
        let (should_drain_reorder, should_drain_emit) =
            if let SessionPipeline::Hybrid {
                active_seg_start_instant,
                last_local_interim_instant,
                bg_reorder_window,
                emit_queue,
                next_emit_seq,
                ..
            } = &self.pipeline
            {
                if let (Some(start), Some(last_interim)) =
                    (active_seg_start_instant, last_local_interim_instant)
                    && start.elapsed() >= WORD_GAP_SOFT_CUT_ELAPSED
                    && last_interim.elapsed() >= WORD_GAP_STALL_DURATION
                {
                    self.word_gap_cut_requested.store(true, Ordering::Release);
                }
                let emit_unblock = matches!(
                    emit_queue.get(next_emit_seq),
                    Some(FinalEmitSlot::PendingBranchB { started_at })
                        if started_at.elapsed() >= BRANCH_B_EMIT_BLOCK_MAX_WAIT
                );
                (!bg_reorder_window.is_empty(), emit_unblock)
            } else {
                (false, false)
            };

        if should_drain_emit {
            self.drain_ready_emit_queue().await;
        }
        if should_drain_reorder {
            self.drain_bg_reorder_window(false).await;
        }
    }

    async fn handle_vad_event(&mut self, ev: VadEvent) {
        let sid = self.session_id.clone();

        match ev {
            VadEvent::Diagnostic { code, message } => {
                let mut status_ev = None;
                if code == error_code::TAP_SILENT_ZERO && !self.draining {
                    self.tap_state = TapState::SilentZeroSuspected;
                    status_ev = Some(self.status_event(SessionState::Recording));
                }
                if let Some(st) = status_ev {
                    self.send_event(st).await;
                }
                self.send_event(ServerEvent::Error {
                    session_id: Some(sid),
                    code,
                    fatal: false,
                    message,
                })
                .await;
            }
            VadEvent::SilenceReset { .. } => {
                if let SessionPipeline::Hybrid {
                    local_input_tx,
                    next_hard_cut_overlap_pcm,
                    ..
                } = &mut self.pipeline
                {
                    next_hard_cut_overlap_pcm.clear();
                    if let Some(tx) = local_input_tx.as_ref() {
                        let _ = tx.try_send(LocalAsrInput::SilenceMaintenance);
                    }
                }
            }
            VadEvent::SpeechStart { start_ms } => match &mut self.pipeline {
                SessionPipeline::Hybrid {
                    local_input_tx,
                    next_seg_seq,
                    active_vad_seg_seq,
                    next_hard_cut_overlap_pcm,
                    vad_seg_meta,
                    active_seg_start_instant,
                    last_local_interim_instant,
                    ..
                } => {
                    let seg_seq = *next_seg_seq;
                    *next_seg_seq += 1;
                    let segment_id = format!("seg-{seg_seq:06}");
                    let overlap = std::mem::take(next_hard_cut_overlap_pcm);
                    vad_seg_meta.insert(
                        seg_seq,
                        VadSegmentMeta {
                            hard_cut_overlap_pcm: overlap,
                            peak_speech_prob: 0.0,
                            effective_duration_ms: 0,
                        },
                    );
                    *active_vad_seg_seq = Some(seg_seq);
                    let now = Instant::now();
                    *active_seg_start_instant = Some(now);
                    *last_local_interim_instant = Some(now);
                    self.word_gap_cut_requested.store(false, Ordering::Release);

                    if let Some(tx) = local_input_tx.as_ref() {
                        let _ = tx
                            .send(LocalAsrInput::SpeechStart {
                                seg_seq,
                                segment_id,
                                start_ms,
                            })
                            .await;
                    }
                }
                SessionPipeline::CloudOnly { asr_input_tx, .. } => {
                    if let Some(tx) = asr_input_tx.as_ref() {
                        let _ = tx.send(AsrInput::SpeechStart).await;
                    }
                }
            },
            VadEvent::AudioChunk { pcm_s16le, .. } => match &mut self.pipeline {
                SessionPipeline::Hybrid { local_input_tx, .. } => {
                    if let Some(tx) = local_input_tx.as_ref() {
                        let _ = tx.send(LocalAsrInput::AudioChunk { pcm_s16le }).await;
                    }
                }
                SessionPipeline::CloudOnly { asr_input_tx, .. } => {
                    if let Some(tx) = asr_input_tx.as_ref() {
                        let _ = tx.send(AsrInput::AudioChunk { pcm_s16le }).await;
                    }
                }
            },
            VadEvent::SpeechEnd {
                end_ms,
                reason,
                trim_tail_samples,
                split_tail_samples,
                peak_speech_prob,
                effective_duration_ms,
                hard_cut_overlap_pcm,
            } => match &mut self.pipeline {
                SessionPipeline::Hybrid {
                    local_input_tx,
                    active_vad_seg_seq,
                    next_hard_cut_overlap_pcm,
                    vad_seg_meta,
                    active_seg_start_instant,
                    last_local_interim_instant,
                    ..
                } => {
                    *active_seg_start_instant = None;
                    *last_local_interim_instant = None;
                    self.word_gap_cut_requested.store(false, Ordering::Release);

                    if let Some(seq) = active_vad_seg_seq.take()
                        && let Some(meta) = vad_seg_meta.get_mut(&seq)
                    {
                        meta.peak_speech_prob = peak_speech_prob;
                        meta.effective_duration_ms = effective_duration_ms;
                    }

                    if reason == SpeechEndReason::HardCapValley {
                        *next_hard_cut_overlap_pcm = hard_cut_overlap_pcm;
                    } else {
                        next_hard_cut_overlap_pcm.clear();
                    }

                    if let Some(tx) = local_input_tx.as_ref() {
                        let _ = tx
                            .send(LocalAsrInput::SpeechEnd {
                                end_ms,
                                trim_tail_samples,
                                split_tail_samples,
                            })
                            .await;
                        if reason == SpeechEndReason::SeekDiscontinuity {
                            let _ = tx.send(LocalAsrInput::ClearCarry).await;
                        }
                    }
                }
                SessionPipeline::CloudOnly { asr_input_tx, .. } => {
                    if let Some(tx) = asr_input_tx.as_ref() {
                        let _ = tx
                            .send(AsrInput::SpeechEnd {
                                trim_tail_samples,
                                split_tail_samples,
                            })
                            .await;
                    }
                }
            },
        }
    }

    async fn handle_local_asr_event(&mut self, ev: LocalAsrEvent) {
        let sid = self.session_id.clone();
        let corr_accepting = self.corrector_accepting();
        let context_ring = Arc::clone(&self.context_ring);

        let mut events_to_send = Vec::new();
        let mut need_drain_emit = false;

        if let SessionPipeline::Hybrid {
            bg_refiner,
            fg_refiner,
            branch_b_tx,
            branch_b_in_flight,
            cloud_cancel,
            vad_seg_meta,
            emit_queue,
            local_ms_by_seq,
            active_seg_start_instant,
            last_local_interim_instant,
            local_warning_emitted,
            ..
        } = &mut self.pipeline
        {
            match ev {
                LocalAsrEvent::Warning { message } => {
                    if !*local_warning_emitted {
                        *local_warning_emitted = true;
                        events_to_send.push(ServerEvent::Error {
                            session_id: Some(sid),
                            code: error_code::LOCAL_ASR_UNAVAILABLE.to_owned(),
                            fatal: false,
                            message,
                        });
                    }
                }
                LocalAsrEvent::Interim {
                    segment_id,
                    revision,
                    text,
                    ..
                } => {
                    *last_local_interim_instant = Some(Instant::now());
                    events_to_send.push(ServerEvent::Interim {
                        session_id: sid,
                        segment_id,
                        revision,
                        text,
                    });
                }
                LocalAsrEvent::Final {
                    seg_seq,
                    segment_id,
                    local_text,
                    trimmed_pcm,
                    ..
                } => {
                    let meta = vad_seg_meta.remove(&seg_seq).unwrap_or_default();
                    let local_ms = active_seg_start_instant
                        .map(|t| t.elapsed().as_millis() as u64)
                        .unwrap_or(meta.effective_duration_ms);
                    local_ms_by_seq.insert(seg_seq, local_ms);
                    let local_trimmed = local_text.trim().to_owned();

                    if !local_trimmed.is_empty() {
                        {
                            let mut ring = context_ring.lock().unwrap_or_else(|e| e.into_inner());
                            ring.record_local_draft(&segment_id, &local_trimmed);
                        }
                        let cloud_active = bg_refiner.as_ref().is_some_and(|r| !r.is_paused());
                        let will_correct = cloud_active || corr_accepting;
                        emit_queue.insert(
                            seg_seq,
                            FinalEmitSlot::BranchA {
                                segment_id,
                                local_text: local_trimmed,
                                clean_pcm: trimmed_pcm,
                                meta,
                                will_correct,
                            },
                        );
                    } else {
                        let can_run_branch_b = trimmed_pcm.len() >= BRANCH_B_MIN_PCM_SAMPLES
                            && meta.peak_speech_prob >= BRANCH_B_MIN_PEAK_PROB
                            && *branch_b_in_flight < BRANCH_B_MAX_IN_FLIGHT
                            && fg_refiner.as_ref().is_some_and(|r| !r.is_paused());

                        if can_run_branch_b {
                            let refiner = fg_refiner.clone().unwrap();
                            let had_overlap = !meta.hard_cut_overlap_pcm.is_empty();
                            let cloud_pcm =
                                concat_overlap_pcm(&meta.hard_cut_overlap_pcm, &trimmed_pcm);
                            let bias = {
                                let ring = context_ring.lock().unwrap_or_else(|e| e.into_inner());
                                ring.format_high_precision_bias(&segment_id)
                            };
                            let tx = branch_b_tx.clone();
                            let cancel = cloud_cancel.clone();
                            let seg_id_clone = segment_id.clone();
                            let meta_for_task = VadSegmentMeta {
                                hard_cut_overlap_pcm: Vec::new(),
                                peak_speech_prob: meta.peak_speech_prob,
                                effective_duration_ms: meta.effective_duration_ms,
                            };
                            *branch_b_in_flight += 1;
                            emit_queue.insert(
                                seg_seq,
                                FinalEmitSlot::PendingBranchB {
                                    started_at: Instant::now(),
                                },
                            );

                            tokio::spawn(async move {
                                let result = refiner
                                    .refine_pcm_for_segment(&seg_id_clone, &cloud_pcm, &bias, &cancel)
                                    .await;
                                let _ = tx.send(BranchBOutcome {
                                    seg_seq,
                                    segment_id: seg_id_clone,
                                    had_hard_cut_overlap: had_overlap,
                                    meta: meta_for_task,
                                    result,
                                });
                            });
                        } else {
                            emit_queue.insert(seg_seq, FinalEmitSlot::Skipped);
                        }
                    }
                    need_drain_emit = true;
                }
            }
        }

        for ev in events_to_send {
            self.send_event(ev).await;
        }
        if need_drain_emit {
            self.drain_ready_emit_queue().await;
        }
    }

    async fn handle_branch_b_outcome(&mut self, outcome: BranchBOutcome) {
        let sid = self.session_id.clone();
        let mut diag_err = None;
        let mut late_ready_slot: Option<(u64, FinalEmitSlot)> = None;

        if let SessionPipeline::Hybrid {
            branch_b_in_flight,
            emit_queue,
            next_emit_seq,
            ..
        } = &mut self.pipeline
        {
            *branch_b_in_flight = branch_b_in_flight.saturating_sub(1);

            match outcome.result {
                CloudRefineResult::Ok {
                    text,
                    payload_too_large_msg,
                    ..
                } => {
                    if let Some(msg) = payload_too_large_msg {
                        diag_err = Some((error_code::ASR_PAYLOAD_TOO_LARGE.to_owned(), msg));
                    }
                    let trimmed = text.trim().to_owned();
                    if !trimmed.is_empty() {
                        let slot = FinalEmitSlot::BranchBReady {
                            segment_id: outcome.segment_id,
                            cloud_text: trimmed,
                            had_hard_cut_overlap: outcome.had_hard_cut_overlap,
                            meta: outcome.meta,
                        };
                        if outcome.seg_seq < *next_emit_seq {
                            late_ready_slot = Some((outcome.seg_seq, slot));
                        } else {
                            emit_queue.insert(outcome.seg_seq, slot);
                        }
                    } else if outcome.seg_seq >= *next_emit_seq {
                        emit_queue.insert(outcome.seg_seq, FinalEmitSlot::Skipped);
                    }
                }
                CloudRefineResult::FatalConfig { code, message } => {
                    eprintln!(
                        "stenel-audio: branch-B cloud ASR paused globally ({code}): {message}"
                    );
                    diag_err = Some(asr_paused_diagnostic(code, &message));
                    if outcome.seg_seq >= *next_emit_seq {
                        emit_queue.insert(outcome.seg_seq, FinalEmitSlot::Skipped);
                    }
                }
                CloudRefineResult::Fallback { .. } | CloudRefineResult::Cancelled => {
                    if outcome.seg_seq >= *next_emit_seq {
                        emit_queue.insert(outcome.seg_seq, FinalEmitSlot::Skipped);
                    }
                }
            }
        }

        if let Some((seq, slot)) = late_ready_slot {
            self.emit_single_branch_b_slot(seq, slot).await;
        }

        if let Some((code, message)) = diag_err {
            self.send_event(ServerEvent::Error {
                session_id: Some(sid),
                code,
                fatal: false,
                message,
            })
            .await;
        }

        self.drain_ready_emit_queue().await;
    }

    async fn emit_single_branch_b_slot(&mut self, seq: u64, slot: FinalEmitSlot) {
        let mut events_to_send = Vec::new();
        let sid = self.session_id.clone();
        let corr_accepting = self.corrector_accepting();
        let corrector_handle = self.corrector_handle.clone();
        let context_ring = Arc::clone(&self.context_ring);
        let corr_enqueued_at = &mut self.corr_enqueued_at;
        if let SessionPipeline::Hybrid {
            last_committed_text_by_seq,
            ..
        } = &mut self.pipeline
        {
            emit_branch_b_slot(
                &sid,
                seq,
                slot,
                &context_ring,
                last_committed_text_by_seq,
                corrector_handle.as_ref(),
                corr_accepting,
                Some(corr_enqueued_at),
                &mut events_to_send,
            );
        }
        for ev in events_to_send {
            self.send_event(ev).await;
        }
    }

    async fn drain_ready_emit_queue(&mut self) {
        let mut events_to_send: Vec<ServerEvent> = Vec::new();

        {
            let sid = self.session_id.clone();
            let corr_accepting = self.corrector_accepting();
            let corrector_handle = self.corrector_handle.clone();
            let context_ring = Arc::clone(&self.context_ring);
            let corr_enqueued_at = &mut self.corr_enqueued_at;

            let SessionPipeline::Hybrid {
                bg_refiner,
                bg_cloud_tx,
                emit_queue,
                next_emit_seq,
                expected_bg_seqs,
                expected_bg_base_texts,
                last_committed_text_by_seq,
                ..
            } = &mut self.pipeline
            else {
                return;
            };

            loop {
                match emit_queue.get(next_emit_seq) {
                    None => break,
                    Some(FinalEmitSlot::PendingBranchB { started_at })
                        if started_at.elapsed() < BRANCH_B_EMIT_BLOCK_MAX_WAIT =>
                    {
                        break;
                    }
                    Some(_) => {}
                }
                let seq = *next_emit_seq;
                *next_emit_seq += 1;
                let slot = emit_queue.remove(&seq).unwrap();

                match slot {
                    FinalEmitSlot::Skipped | FinalEmitSlot::PendingBranchB { .. } => {}
                    FinalEmitSlot::BranchA {
                        segment_id,
                        local_text,
                        clean_pcm,
                        meta,
                        will_correct,
                    } => {
                        events_to_send.push(ServerEvent::UtteranceFinal {
                            session_id: sid.clone(),
                            segment_id: segment_id.clone(),
                            revision: 100,
                            text: local_text.clone(),
                            will_correct,
                            start_ms: None,
                            end_ms: None,
                        });

                        if will_correct {
                            let cloud_active =
                                bg_refiner.as_ref().is_some_and(|r| !r.is_paused());
                            if cloud_active && let Some(tx) = bg_cloud_tx.as_ref() {
                                let job = BgCloudJob {
                                    seg_seq: seq,
                                    segment_id: segment_id.clone(),
                                    local_draft: local_text.clone(),
                                    clean_pcm,
                                    hard_cut_overlap_pcm: meta.hard_cut_overlap_pcm,
                                    effective_duration_ms: meta.effective_duration_ms,
                                    peak_speech_prob: meta.peak_speech_prob,
                                };
                                match tx.try_send(job) {
                                    Ok(()) => {
                                        expected_bg_seqs.insert(seq);
                                        expected_bg_base_texts
                                            .insert(seq, (segment_id, local_text));
                                    }
                                    Err(err) => {
                                        let job = err.into_inner();
                                        route_to_corrector_or_emit(
                                            &sid,
                                            corrector_handle.as_ref(),
                                            corr_accepting,
                                            job.segment_id,
                                            job.local_draft.clone(),
                                            job.local_draft,
                                            false,
                                            Some(job.peak_speech_prob),
                                            Some(corr_enqueued_at),
                                            &mut events_to_send,
                                        );
                                    }
                                }
                            } else {
                                route_to_corrector_or_emit(
                                    &sid,
                                    corrector_handle.as_ref(),
                                    corr_accepting,
                                    segment_id,
                                    local_text.clone(),
                                    local_text,
                                    false,
                                    Some(meta.peak_speech_prob),
                                    Some(corr_enqueued_at),
                                    &mut events_to_send,
                                );
                            }
                        }
                    }
                    slot @ FinalEmitSlot::BranchBReady { .. } => {
                        emit_branch_b_slot(
                            &sid,
                            seq,
                            slot,
                            &context_ring,
                            last_committed_text_by_seq,
                            corrector_handle.as_ref(),
                            corr_accepting,
                            Some(corr_enqueued_at),
                            &mut events_to_send,
                        );
                    }
                }
            }
        }

        for ev in events_to_send {
            self.send_event(ev).await;
        }
    }

    async fn handle_bg_cloud_outcome(&mut self, outcome: BgCloudOutcome) {
        let sid = self.session_id.clone();
        let mut diag_err = None;

        match &outcome.result {
            CloudRefineResult::Ok {
                payload_too_large_msg: Some(msg),
                ..
            } => {
                diag_err = Some((error_code::ASR_PAYLOAD_TOO_LARGE.to_owned(), msg.clone()));
            }
            CloudRefineResult::FatalConfig { code, message } => {
                eprintln!(
                    "stenel-audio: cloud ASR paused globally ({code}): {message}"
                );
                diag_err = Some(asr_paused_diagnostic(code, message));
            }
            _ => {}
        }

        if let SessionPipeline::Hybrid {
            bg_reorder_window, ..
        } = &mut self.pipeline
        {
            bg_reorder_window.insert(
                outcome.seg_seq,
                PendingReorderItem {
                    outcome,
                    arrived_at: Instant::now(),
                },
            );
        }

        if let Some((code, message)) = diag_err {
            self.send_event(ServerEvent::Error {
                session_id: Some(sid),
                code,
                fatal: false,
                message,
            })
            .await;
        }

        self.drain_bg_reorder_window(false).await;
    }

    async fn drain_bg_reorder_window(&mut self, force_flush: bool) {
        let mut events_to_send = Vec::new();
        let now = Instant::now();

        {
            let sid = self.session_id.clone();
            let corr_accepting = self.corrector_accepting();
            let corrector_handle = self.corrector_handle.clone();
            let context_ring = Arc::clone(&self.context_ring);
            let corr_enqueued_at = &mut self.corr_enqueued_at;
            let log_path = self.log_path.as_deref();

            let SessionPipeline::Hybrid {
                expected_bg_seqs,
                expected_bg_base_texts,
                bg_reorder_window,
                last_committed_text_by_seq,
                local_ms_by_seq,
                ..
            } = &mut self.pipeline
            else {
                return;
            };

            loop {
                let Some((&head_seq, head_item)) = bg_reorder_window.iter().next() else {
                    break;
                };
                let min_expected = expected_bg_seqs.iter().next().copied();
                let is_next_in_order = min_expected.is_none_or(|m| head_seq <= m);
                let timed_out =
                    now.saturating_duration_since(head_item.arrived_at) >= BG_REORDER_MAX_WAIT;
                let overflowed = bg_reorder_window.len() > BG_REORDER_MAX_ENTRIES;

                if !force_flush && !is_next_in_order && !timed_out && !overflowed {
                    break;
                }

                let item = bg_reorder_window.remove(&head_seq).unwrap();
                if timed_out || overflowed || force_flush {
                    expected_bg_seqs.retain(|&s| s > head_seq);
                } else {
                    expected_bg_seqs.remove(&head_seq);
                }
                expected_bg_base_texts.remove(&head_seq);
                let local_ms = local_ms_by_seq.remove(&head_seq).unwrap_or(0);

                commit_ordered_bg_outcome(
                    &sid,
                    item.outcome,
                    local_ms,
                    &context_ring,
                    last_committed_text_by_seq,
                    corrector_handle.as_ref(),
                    corr_accepting,
                    Some(corr_enqueued_at),
                    log_path,
                    &mut events_to_send,
                );
            }
        }

        for ev in events_to_send {
            self.send_event(ev).await;
        }
    }

    async fn handle_cloud_only_asr_event(&mut self, ev: AsrEvent) -> bool {
        let sid = self.session_id.clone();

        match ev {
            AsrEvent::Interim {
                segment_id,
                revision,
                text,
            } => {
                self.send_event(ServerEvent::Interim {
                    session_id: sid,
                    segment_id,
                    revision,
                    text,
                })
                .await;
                false
            }
            AsrEvent::UtteranceFinal {
                segment_id,
                revision,
                text,
            } => {
                let will_correct = self.corrector_accepting();
                let bias_entries = {
                    let mut ring = self.context_ring.lock().unwrap_or_else(|e| e.into_inner());
                    ring.record_asr(&segment_id, &text);
                    ring.select_strictly_preceding_high_precision("seg-999999999")
                        .into_iter()
                        .map(|e| e.text)
                        .collect::<Vec<_>>()
                };
                if let SessionPipeline::CloudOnly {
                    asr_context_tx: Some(ctx_tx),
                    ..
                } = &self.pipeline
                {
                    let _ = ctx_tx.try_send(AsrContextUpdate {
                        recent_texts: bias_entries,
                    });
                }
                let corr_handle = self.corrector_handle.clone();
                self.send_event(ServerEvent::UtteranceFinal {
                    session_id: sid.clone(),
                    segment_id: segment_id.clone(),
                    revision,
                    text: text.clone(),
                    will_correct,
                    start_ms: None,
                    end_ms: None,
                })
                .await;

                if will_correct && let Some(handle) = corr_handle.as_ref() {
                    let enqueued = handle.try_enqueue_input(CorrectorInput {
                        segment_id: segment_id.clone(),
                        base_text: text.clone(),
                        source_text: text.clone(),
                        has_cloud_refinement: true,
                        peak_speech_prob: None,
                    });
                    if !enqueued {
                        self.send_event(ServerEvent::Correction {
                            session_id: sid,
                            segment_id,
                            revision: 102,
                            base_text: text.clone(),
                            corrected_text: text,
                            changed: false,
                            drop: false,
                        })
                        .await;
                    }
                }
                false
            }
            AsrEvent::UpdateHardCapMs(new_cap) => {
                self.max_utterance_ms.store(new_cap, Ordering::Release);
                false
            }
            AsrEvent::Error {
                code,
                fatal,
                message,
            } => {
                self.send_event(ServerEvent::Error {
                    session_id: Some(sid),
                    code,
                    fatal,
                    message,
                })
                .await;
                fatal
            }
        }
    }

    async fn handle_corrector_event(&mut self, ev: CorrectorEvent) {
        let sid = self.session_id.clone();

        match ev {
            CorrectorEvent::Correction {
                segment_id,
                revision,
                base_text,
                corrected_text,
                changed,
                drop,
            } => {
                let out_revision = revision.max(102);
                let corr_ms = self
                    .corr_enqueued_at
                    .remove(&segment_id)
                    .map(|t| t.elapsed().as_millis() as u64)
                    .unwrap_or(0);
                log_line(
                    self.log_path.as_deref(),
                    &format!(
                        "d4_correct seg_id={segment_id} rev={out_revision} corr_ms={corr_ms} changed={changed} drop={drop}"
                    ),
                );
                if !drop
                    && !corrected_text.trim().is_empty()
                    && let SessionPipeline::Hybrid {
                        last_committed_text_by_seq,
                        ..
                    } = &mut self.pipeline
                    && let Some(seq) = self::corrector::parse_segment_seq(&segment_id)
                {
                    record_committed_seq(last_committed_text_by_seq, seq, &corrected_text);
                }
                self.send_event(ServerEvent::Correction {
                    session_id: sid,
                    segment_id,
                    revision: out_revision,
                    base_text,
                    corrected_text,
                    changed,
                    drop,
                })
                .await;
            }
            CorrectorEvent::StateChanged(health) => {
                let next_state = match health {
                    CorrectorHealth::Ready => CorrectorState::Ready,
                    CorrectorHealth::Degraded => CorrectorState::Degraded,
                };
                if self.corrector_state != next_state {
                    self.corrector_state = next_state;
                    if !self.draining {
                        let st = self.status_event(SessionState::Recording);
                        self.send_event(st).await;
                    }
                }
            }
            CorrectorEvent::Error {
                code,
                fatal,
                message,
            } => {
                self.send_event(ServerEvent::Error {
                    session_id: Some(sid),
                    code,
                    fatal,
                    message,
                })
                .await;
            }
        }
    }

    /// Two-stage cascaded graceful shutdown (or `< 1 ms` abort on force stop), invoking
    /// `on_inbound` for EVERY inbound IPC frame arriving during Stage 1/2 so ZERO frames are
    /// ever swallowed (ADV-01).
    pub async fn stop_and_drain<F, Fut>(
        mut self,
        initial_drain: bool,
        stage1_timeout: Duration,
        stage2_timeout: Duration,
        inbound_rx: &mut mpsc::Receiver<crate::ipc::IpcInbound>,
        mut on_inbound: F,
    ) -> AudioDrainResult
    where
        F: FnMut(crate::ipc::IpcInbound) -> Fut,
        Fut: std::future::Future<Output = AudioDrainInboundDecision>,
    {
        let mut drain_mode = initial_drain;
        let mut outcome = AudioDrainOutcome::Completed;
        self.draining = true;
        let session_id = self.session_id.clone();

        if drain_mode {
            let draining_status = self.status_event(SessionState::Draining);
            self.send_event(draining_status).await;
        }

        self.warmup_cancel.cancel();
        let audio_thread = self.audio_thread.take();
        let vad_thread = self.vad_thread.take();
        let warmup_tasks = std::mem::take(&mut self.warmup_tasks);
        for task in warmup_tasks {
            let _ = task.await;
        }

        if !drain_mode {
            match &mut self.pipeline {
                SessionPipeline::Hybrid {
                    local_input_tx,
                    local_cancel,
                    ..
                } => {
                    *local_input_tx = None;
                    local_cancel.abort();
                }
                SessionPipeline::CloudOnly {
                    asr_input_tx,
                    asr_context_tx,
                    asr_cancel,
                    ..
                } => {
                    *asr_input_tx = None;
                    *asr_context_tx = None;
                    asr_cancel.cancel();
                }
            }
        }

        let reclaimed_consumers = if let Some(audio_handle) = audio_thread {
            tokio::task::spawn_blocking(move || audio_handle.stop_and_join())
                .await
                .ok()
        } else {
            None
        };

        if drain_mode {
            while let Some(ev) = self.vad_rx.recv().await {
                self.handle_vad_event(ev).await;
            }
        } else {
            self.vad_rx.close();
            while self.vad_rx.try_recv().is_ok() {}
        }

        if let Some(vad_handle) = vad_thread {
            let _ = tokio::task::spawn_blocking(move || vad_handle.join()).await;
        }

        let is_hybrid = matches!(self.pipeline, SessionPipeline::Hybrid { .. });

        if is_hybrid {
            if let SessionPipeline::Hybrid { local_input_tx, .. } = &mut self.pipeline {
                *local_input_tx = None;
            }

            if drain_mode {
                loop {
                    let next_local = if let SessionPipeline::Hybrid { local_event_rx, .. } =
                        &mut self.pipeline
                    {
                        local_event_rx.recv().await
                    } else {
                        None
                    };
                    match next_local {
                        Some(ev) => self.handle_local_asr_event(ev).await,
                        None => break,
                    }
                }
            }

            let stage1_deadline = tokio::time::Instant::now() + stage1_timeout;
            let force_stop_cancel = CancellationToken::new();
            if !drain_mode {
                force_stop_cancel.cancel();
            }

            let mut bg_tx_closed = false;
            if let SessionPipeline::Hybrid {
                branch_b_in_flight,
                bg_cloud_tx,
                ..
            } = &mut self.pipeline
                && (*branch_b_in_flight == 0 || !drain_mode)
            {
                *bg_cloud_tx = None;
                bg_tx_closed = true;
            }

            if drain_mode {
                let mut stage1_bb_open = true;
                let mut stage1_bg_open = true;
                loop {
                    let (branch_b_left, bg_left, has_corr) = {
                        let (bb, bg) = match &self.pipeline {
                            SessionPipeline::Hybrid {
                                branch_b_in_flight,
                                expected_bg_seqs,
                                ..
                            } => (*branch_b_in_flight, expected_bg_seqs.len()),
                            SessionPipeline::CloudOnly { .. } => (0, 0),
                        };
                        (bb, bg, self.corrector_event_rx.is_some())
                    };

                    if branch_b_left == 0 && !bg_tx_closed {
                        if let SessionPipeline::Hybrid { bg_cloud_tx, .. } = &mut self.pipeline {
                            *bg_cloud_tx = None;
                        }
                        bg_tx_closed = true;
                    }

                    if (branch_b_left == 0 || !stage1_bb_open) && (bg_left == 0 || !stage1_bg_open) {
                        break;
                    }
                    if force_stop_cancel.is_cancelled() {
                        break;
                    }

                    enum Stage1Tick {
                        BgOutcome(Option<BgCloudOutcome>),
                        BranchB(Option<BranchBOutcome>),
                        Corr(Option<CorrectorEvent>),
                        Inbound(Option<crate::ipc::IpcInbound>),
                        Timeout,
                    }

                    let tick = {
                        let corr_rx_opt = &mut self.corrector_event_rx;
                        let SessionPipeline::Hybrid {
                            bg_outcome_rx,
                            branch_b_rx,
                            ..
                        } = &mut self.pipeline
                        else {
                            break;
                        };

                        tokio::select! {
                            biased;
                            _ = tokio::time::sleep_until(stage1_deadline) => Stage1Tick::Timeout,
                            cmd = inbound_rx.recv() => Stage1Tick::Inbound(cmd),
                            ev = bg_outcome_rx.recv(), if bg_left > 0 && stage1_bg_open => Stage1Tick::BgOutcome(ev),
                            ev = branch_b_rx.recv(), if branch_b_left > 0 && stage1_bb_open => Stage1Tick::BranchB(ev),
                            ev = async { corr_rx_opt.as_mut().unwrap().recv().await }, if has_corr => Stage1Tick::Corr(ev),
                        }
                    };

                    match tick {
                        Stage1Tick::BgOutcome(Some(out)) => self.handle_bg_cloud_outcome(out).await,
                        Stage1Tick::BgOutcome(None) => stage1_bg_open = false,
                        Stage1Tick::BranchB(Some(out)) => self.handle_branch_b_outcome(out).await,
                        Stage1Tick::BranchB(None) => stage1_bb_open = false,
                        Stage1Tick::Corr(Some(ev)) => self.handle_corrector_event(ev).await,
                        Stage1Tick::Corr(None) => self.corrector_event_rx = None,
                        Stage1Tick::Inbound(Some(msg)) => match on_inbound(msg).await {
                            AudioDrainInboundDecision::Continue => {}
                            AudioDrainInboundDecision::ForceStop => {
                                drain_mode = false;
                                force_stop_cancel.cancel();
                                break;
                            }
                            AudioDrainInboundDecision::AbortWith(o) => {
                                drain_mode = false;
                                outcome = o;
                                force_stop_cancel.cancel();
                                break;
                            }
                        },
                        Stage1Tick::Inbound(None) => {
                            drain_mode = false;
                            outcome = AudioDrainOutcome::ClientEof;
                            force_stop_cancel.cancel();
                            break;
                        }
                        Stage1Tick::Timeout => break,
                    }
                }
            }

            let bg_dispatcher_task = if let SessionPipeline::Hybrid {
                bg_cloud_tx,
                cloud_cancel,
                bg_dispatcher_task: disp,
                ..
            } = &mut self.pipeline
            {
                *bg_cloud_tx = None;
                cloud_cancel.cancel();
                disp.take()
            } else {
                None
            };
            if let Some(task) = bg_dispatcher_task {
                let _ = tokio::time::timeout(Duration::from_millis(250), task).await;
            }

            let mut harvested_bg = Vec::new();
            let mut harvested_bb = Vec::new();
            if let SessionPipeline::Hybrid {
                bg_outcome_rx,
                branch_b_rx,
                ..
            } = &mut self.pipeline
            {
                while let Ok(out) = bg_outcome_rx.try_recv() {
                    harvested_bg.push(out);
                }
                while let Ok(out) = branch_b_rx.try_recv() {
                    harvested_bb.push(out);
                }
            }
            for out in harvested_bb {
                self.handle_branch_b_outcome(out).await;
            }
            for out in harvested_bg {
                self.handle_bg_cloud_outcome(out).await;
            }

            self.drain_bg_reorder_window(true).await;

            let mut unresolved_corrections = Vec::new();
            let unresolved_rev = if self.corrector_handle.is_some() { 102 } else { 101 };
            if let SessionPipeline::Hybrid {
                emit_queue,
                expected_bg_seqs,
                expected_bg_base_texts,
                ..
            } = &mut self.pipeline
            {
                for slot in emit_queue.values_mut() {
                    if matches!(slot, FinalEmitSlot::PendingBranchB { .. }) {
                        *slot = FinalEmitSlot::Skipped;
                    }
                }
                expected_bg_seqs.clear();
                let mut remaining: Vec<(u64, (String, String))> =
                    std::mem::take(expected_bg_base_texts).into_iter().collect();
                remaining.sort_by_key(|(seq, _)| *seq);
                for (_seq, (segment_id, base_text)) in remaining {
                    unresolved_corrections.push(ServerEvent::Correction {
                        session_id: session_id.clone(),
                        segment_id,
                        revision: unresolved_rev,
                        corrected_text: base_text.clone(),
                        base_text,
                        changed: false,
                        drop: false,
                    });
                }
            }

            self.drain_ready_emit_queue().await;
            for ev in unresolved_corrections {
                self.send_event(ev).await;
            }
        } else {
            let asr_task = if let SessionPipeline::CloudOnly {
                asr_input_tx,
                asr_context_tx,
                asr_cancel,
                asr_task,
                ..
            } = &mut self.pipeline
            {
                *asr_input_tx = None;
                *asr_context_tx = None;
                if !drain_mode {
                    asr_cancel.cancel();
                }
                asr_task.take()
            } else {
                None
            };

            if drain_mode {
                let deadline = tokio::time::Instant::now() + stage1_timeout;
                loop {
                    enum CloudTick {
                        Ev(Option<AsrEvent>),
                        Inbound(Option<crate::ipc::IpcInbound>),
                        Timeout,
                    }
                    let tick = {
                        let SessionPipeline::CloudOnly { asr_event_rx, .. } = &mut self.pipeline
                        else {
                            break;
                        };
                        tokio::select! {
                            biased;
                            _ = tokio::time::sleep_until(deadline) => CloudTick::Timeout,
                            cmd = inbound_rx.recv() => CloudTick::Inbound(cmd),
                            ev = asr_event_rx.recv() => CloudTick::Ev(ev),
                        }
                    };
                    match tick {
                        CloudTick::Ev(Some(ev)) => {
                            if self.handle_cloud_only_asr_event(ev).await {
                                break;
                            }
                        }
                        CloudTick::Ev(None) | CloudTick::Timeout => break,
                        CloudTick::Inbound(Some(msg)) => match on_inbound(msg).await {
                            AudioDrainInboundDecision::Continue => {}
                            AudioDrainInboundDecision::ForceStop => {
                                drain_mode = false;
                                break;
                            }
                            AudioDrainInboundDecision::AbortWith(o) => {
                                drain_mode = false;
                                outcome = o;
                                break;
                            }
                        },
                        CloudTick::Inbound(None) => {
                            drain_mode = false;
                            outcome = AudioDrainOutcome::ClientEof;
                            break;
                        }
                    }
                }
            }
            if let SessionPipeline::CloudOnly { asr_cancel, .. } = &self.pipeline {
                asr_cancel.cancel();
            }
            if let Some(task) = asr_task {
                let _ = task.await;
            }
        }

        // Stage 2 Drain (<= 8 s graceful, or immediate cancel-flush on force stop / abort)
        if let Some(handle) = self.corrector_handle.take() {
            handle.close();
        }
        if !drain_mode {
            self.corrector_cancel.cancel();
        }

        let stage2_deadline = tokio::time::Instant::now() + stage2_timeout;
        let mut stage2_cancelled = !drain_mode;
        loop {
            if self.corrector_event_rx.is_none() {
                break;
            }

            enum Stage2Tick {
                Event(Option<CorrectorEvent>),
                Inbound(Option<crate::ipc::IpcInbound>),
                Timeout,
            }

            let tick = {
                let rx = self.corrector_event_rx.as_mut().unwrap();
                if stage2_cancelled {
                    Stage2Tick::Event(rx.recv().await)
                } else {
                    tokio::select! {
                        biased;
                        _ = tokio::time::sleep_until(stage2_deadline) => Stage2Tick::Timeout,
                        cmd = inbound_rx.recv() => Stage2Tick::Inbound(cmd),
                        ev = rx.recv() => Stage2Tick::Event(ev),
                    }
                }
            };

            match tick {
                Stage2Tick::Event(Some(ev)) => self.handle_corrector_event(ev).await,
                Stage2Tick::Event(None) => {
                    self.corrector_event_rx = None;
                    break;
                }
                Stage2Tick::Inbound(Some(msg)) => match on_inbound(msg).await {
                    AudioDrainInboundDecision::Continue => {}
                    AudioDrainInboundDecision::ForceStop => {
                        stage2_cancelled = true;
                        self.corrector_cancel.cancel();
                    }
                    AudioDrainInboundDecision::AbortWith(o) => {
                        outcome = o;
                        stage2_cancelled = true;
                        self.corrector_cancel.cancel();
                    }
                },
                Stage2Tick::Inbound(None) => {
                    outcome = AudioDrainOutcome::ClientEof;
                    stage2_cancelled = true;
                    self.corrector_cancel.cancel();
                }
                Stage2Tick::Timeout => {
                    stage2_cancelled = true;
                    self.corrector_cancel.cancel();
                }
            }
        }

        if let Some(task) = self.corrector_task.take() {
            let _ = task.await;
        }

        let last_gen = match &self.pipeline {
            SessionPipeline::Hybrid { local_gen, .. } => *local_gen,
            SessionPipeline::CloudOnly { .. } => self.last_local_asr_gen,
        };

        if outcome == AudioDrainOutcome::Completed {
            let stopped = ServerEvent::audio_status(
                session_id,
                SessionState::Stopped,
                TapState::Idle,
                self.target_desc.clone(),
                self.gtcrn_active,
                self.corrector_state,
                self.offline_local_only,
            )
            .with_asr_backend(Some(self.asr_backend_label.clone()));
            self.send_event(stopped).await;
        }

        AudioDrainResult {
            consumers: reclaimed_consumers,
            last_local_asr_gen: last_gen,
            outcome,
        }
    }
}

/// Decision returned by `CoreEngine` when an `IpcInbound` arrives during Audio Stage 1/2 drain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioDrainInboundDecision {
    Continue,
    ForceStop,
    AbortWith(AudioDrainOutcome),
}

/// Exit reason of `AudioActiveSession::stop_and_drain` (ADV-01).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioDrainOutcome {
    Completed,
    ReplacedClient,
    ClientEof,
    ShutdownRequested,
}

/// Result returned when `AudioActiveSession::stop_and_drain` completes.
pub struct AudioDrainResult {
    pub consumers: Option<AudioConsumers>,
    pub last_local_asr_gen: u64,
    pub outcome: AudioDrainOutcome,
}

/// Start an Audio (`v2`) session. Always emits initial `Status(Recording)` (or `Error` + `Status(Stopped)`
/// on failure) and never drops `AudioConsumers`.
pub async fn start_audio_session(
    params: AudioStartParams,
) -> Result<AudioActiveSession, AudioStartFailure> {
    let AudioStartParams {
        session_id,
        client_id,
        target,
        asr_model: asr_model_raw,
        correction_model: correction_model_raw,
        credentials,
        vad_model_path,
        silero_model,
        gtcrn_model_path,
        paraformer_dir,
        local_asr,
        audio_config,
        vad_config_override,
        ingress,
        mut consumers,
        outbound_tx,
        log_path,
        asr_language,
        hotwords,
        asr_backend_label,
    } = params;

    let target_desc = format_target_desc(&target);
    let offline_local_only = credentials.is_offline_local_only();
    // Offline degradation always reports `local_only`, whatever the resolved upstream backend was.
    let asr_backend_label = if offline_local_only {
        crate::ipc::ASR_BACKEND_LOCAL_ONLY.to_owned()
    } else {
        asr_backend_label
    };
    let asr_language = asr_language
        .map(|code| code.trim().to_owned())
        .filter(|code| !code.is_empty());
    let asr_model = if asr_model_raw.trim().is_empty() {
        DEFAULT_CLOUD_ASR_MODEL.to_owned()
    } else {
        asr_model_raw.trim().to_owned()
    };
    let correction_model = correction_model_raw
        .map(|m| m.trim().to_owned())
        .filter(|m| !m.is_empty());

    let context_ring = Arc::new(Mutex::new(ContextRingBuffer::new()));
    let max_utterance_ms = Arc::new(AtomicU64::new(DEFAULT_HARD_CAP_MS));
    let word_gap_cut_requested = Arc::new(AtomicBool::new(false));
    let warmup_cancel = CancellationToken::new();
    let mut warmup_tasks = Vec::new();

    // 1. Optional D4 Video-Domain Cross-Sentence Batch Corrector (disabled when offline or model == None).
    let corrector_paused = Arc::new(AtomicBool::new(offline_local_only));
    let corrector_cancel = CancellationToken::new();
    let mut corrector_state = CorrectorState::Disabled;
    let mut corrector_handle: Option<CorrectorHandle> = None;
    let mut corrector_event_rx: Option<mpsc::Receiver<CorrectorEvent>> = None;
    let mut corrector_task: Option<JoinHandle<()>> = None;

    if !offline_local_only
        && let (Some(corr_model), Some(corr_key)) =
            (correction_model, credentials.correction_api_key.clone())
        && let Some(corr_cfg) = CorrectorConfig::from_optional_model(
            credentials.correction_api_base.clone(),
            corr_key,
            Some(corr_model),
        )
        .map(|cfg| cfg.with_hotwords(hotwords.clone()))
    {
        let corr_cooldown = Arc::new(AtomicU64::new(0));
        match CorrectorActor::with_shared_context(
            corr_cfg,
            Arc::clone(&context_ring),
            corr_cooldown,
            Arc::clone(&corrector_paused),
        ) {
            Ok((actor, handle)) => {
                warmup_tasks.push(actor.spawn_warmup(warmup_cancel.clone()));
                let (ev_tx, ev_rx) = mpsc::channel(128);
                let task = tokio::spawn(actor.run(ev_tx, corrector_cancel.clone()));
                corrector_handle = Some(handle);
                corrector_event_rx = Some(ev_rx);
                corrector_task = Some(task);
                corrector_state = CorrectorState::Ready;
            }
            Err(err) => {
                corrector_state = CorrectorState::Degraded;
                let _ = outbound_tx
                    .send(ServerEvent::Error {
                        session_id: Some(session_id.clone()),
                        code: error_code::CORRECTOR_UNREACHABLE.to_owned(),
                        fatal: false,
                        message: format!(
                            "视频域纠错器初始化失败，将保持云端/本地原文输出: {err}"
                        ),
                    })
                    .await;
            }
        }
    }

    // 2. Attempt on-demand local Paraformer INT8 session (4,096 lag); fall back to cloud-only if missing.
    let local_session_res = match local_asr.as_ref() {
        Some(mgr) => mgr.start_session_with_params(LocalAsrSessionParams::audio(paraformer_dir)),
        None => Err(LocalAsrError::ModelNotFound {
            model_dir: PathBuf::from(crate::credentials::PARAFORMER_MODEL_SUBDIR),
            missing_files: vec![crate::credentials::PARAFORMER_FILE_ENCODER.to_owned()],
        }),
    };

    let mut last_local_asr_gen = 0u64;
    let pipeline = match local_session_res {
        Ok(local_sess) => {
            let local_gen = local_sess.generation();
            last_local_asr_gen = local_gen;
            let (local_input_tx, local_event_rx, local_cancel) = local_sess.into_parts();

            let cloud_cancel = CancellationToken::new();
            let mut bg_refiner = None;
            let mut fg_refiner = None;
            let mut bg_cloud_tx = None;
            let mut bg_dispatcher_task = None;
            let (bg_outcome_tx, bg_outcome_rx) = mpsc::unbounded_channel();
            let (branch_b_tx, branch_b_rx) = mpsc::unbounded_channel();

            if let Some(asr_key) = credentials.asr_api_key.clone() {
                let asr_cfg = AsrSessionConfig {
                    base_url: credentials.asr_base_url.clone(),
                    api_key: asr_key,
                    model: asr_model.clone(),
                    language: asr_language.clone(),
                    hotwords: hotwords.clone(),
                };
                let cloud_paused = Arc::new(AtomicBool::new(false));
                match CloudAsrRefiner::new_with_isolated_cooldown(
                    asr_cfg,
                    Arc::clone(&max_utterance_ms),
                    cloud_paused,
                ) {
                    Ok(refiner) => {
                        warmup_tasks.push(refiner.spawn_warmup(warmup_cancel.clone()));
                        let fg = refiner.new_foreground_sibling();
                        let (job_tx, job_rx) =
                            mpsc::channel::<BgCloudJob>(BG_CLOUD_QUEUE_CAPACITY);
                        let dispatcher = spawn_branch_a_dispatcher(
                            job_rx,
                            refiner.clone(),
                            Arc::clone(&context_ring),
                            bg_outcome_tx,
                            cloud_cancel.clone(),
                        );
                        bg_refiner = Some(refiner);
                        fg_refiner = Some(fg);
                        bg_cloud_tx = Some(job_tx);
                        bg_dispatcher_task = Some(dispatcher);
                    }
                    Err(err) => {
                        let _ = outbound_tx
                            .send(ServerEvent::Error {
                                session_id: Some(session_id.clone()),
                                code: error_code::ASR_REQUEST_FAILED.to_owned(),
                                fatal: false,
                                message: format!(
                                    "后台云端复核客户端初始化失败，继续纯本地实时字幕: {err}"
                                ),
                            })
                            .await;
                    }
                }
            } else {
                let _ = outbound_tx
                    .send(ServerEvent::Error {
                        session_id: Some(session_id.clone()),
                        code: error_code::OFFLINE_DEGRADED.to_owned(),
                        fatal: false,
                        message: "未检测到云端 API 凭据，已切换至纯本地离线 Paraformer 模式"
                            .to_owned(),
                    })
                    .await;
            }

            let bg_outcome_open = bg_dispatcher_task.is_some();
            SessionPipeline::Hybrid {
                local_gen,
                local_input_tx: Some(local_input_tx),
                local_event_rx,
                local_event_open: true,
                local_cancel,
                bg_refiner,
                fg_refiner,
                bg_cloud_tx,
                bg_dispatcher_task,
                bg_outcome_rx,
                bg_outcome_open,
                branch_b_tx,
                branch_b_rx,
                branch_b_open: true,
                branch_b_in_flight: 0,
                cloud_cancel,
                next_seg_seq: 1,
                active_vad_seg_seq: None,
                next_hard_cut_overlap_pcm: Vec::new(),
                vad_seg_meta: HashMap::new(),
                emit_queue: BTreeMap::new(),
                next_emit_seq: 1,
                expected_bg_seqs: BTreeSet::new(),
                expected_bg_base_texts: HashMap::new(),
                bg_reorder_window: BTreeMap::new(),
                last_committed_text_by_seq: BTreeMap::new(),
                local_ms_by_seq: HashMap::new(),
                active_seg_start_instant: None,
                last_local_interim_instant: None,
                local_warning_emitted: false,
            }
        }
        Err(local_err) => {
            let reason_msg = format!(
                "未检测到本地 Paraformer 模型（{local_err}），已平滑切换至优化后纯云端流式识别"
            );
            let _ = outbound_tx
                .send(ServerEvent::Error {
                    session_id: Some(session_id.clone()),
                    code: error_code::LOCAL_ASR_UNAVAILABLE.to_owned(),
                    fatal: false,
                    message: reason_msg,
                })
                .await;

            let Some(asr_key) = credentials.asr_api_key.clone() else {
                if let Some(h) = corrector_handle.take() {
                    h.close();
                }
                corrector_cancel.cancel();
                if let Some(t) = corrector_task.take() {
                    let _ = t.await;
                }
                warmup_cancel.cancel();
                let _ = outbound_tx
                    .send(ServerEvent::Error {
                        session_id: Some(session_id.clone()),
                        code: error_code::MODELS_MISSING.to_owned(),
                        fatal: true,
                        message: "本地 Paraformer 模型不可用且未配置云端 API 凭据，无法启动语音识别会话"
                            .to_owned(),
                    })
                    .await;
                let _ = outbound_tx
                    .send(
                        ServerEvent::audio_status(
                            session_id,
                            SessionState::Stopped,
                            TapState::Idle,
                            target_desc,
                            false,
                            CorrectorState::Disabled,
                            true,
                        )
                        .with_asr_backend(Some(asr_backend_label.clone())),
                    )
                    .await;
                return Err(AudioStartFailure { consumers });
            };

            let asr_cfg = AsrSessionConfig {
                base_url: credentials.asr_base_url.clone(),
                api_key: asr_key,
                model: asr_model,
                language: asr_language.clone(),
                hotwords: hotwords.clone(),
            };
            let actor = match AsrActor::new_with_isolated_cooldown(asr_cfg) {
                Ok(a) => a,
                Err(err) => {
                    if let Some(h) = corrector_handle.take() {
                        h.close();
                    }
                    corrector_cancel.cancel();
                    if let Some(t) = corrector_task.take() {
                        let _ = t.await;
                    }
                    warmup_cancel.cancel();
                    let _ = outbound_tx
                        .send(ServerEvent::Error {
                            session_id: Some(session_id.clone()),
                            code: error_code::ASR_REQUEST_FAILED.to_owned(),
                            fatal: true,
                            message: format!("云端 ASR 客户端初始化失败: {err}"),
                        })
                        .await;
                    let _ = outbound_tx
                        .send(
                            ServerEvent::audio_status(
                                session_id,
                                SessionState::Stopped,
                                TapState::Idle,
                                target_desc,
                                false,
                                CorrectorState::Disabled,
                                offline_local_only,
                            )
                            .with_asr_backend(Some(asr_backend_label.clone())),
                        )
                        .await;
                    return Err(AudioStartFailure { consumers });
                }
            };
            warmup_tasks.push(actor.spawn_warmup(warmup_cancel.clone()));
            let (asr_input_tx, asr_input_rx) = mpsc::channel(256);
            let (asr_context_tx, asr_context_rx) = mpsc::channel(32);
            let (asr_event_tx, asr_event_rx) = mpsc::channel(128);
            let asr_cancel = CancellationToken::new();
            let asr_task = tokio::spawn(actor.run(
                asr_input_rx,
                asr_context_rx,
                asr_event_tx,
                asr_cancel.clone(),
            ));

            SessionPipeline::CloudOnly {
                asr_input_tx: Some(asr_input_tx),
                asr_context_tx: Some(asr_context_tx),
                asr_event_rx,
                asr_event_open: true,
                asr_cancel,
                asr_task: Some(asr_task),
            }
        }
    };

    async fn cleanup_failed_start(
        pipeline: SessionPipeline,
        corrector_handle: Option<CorrectorHandle>,
        corrector_cancel: CancellationToken,
        corrector_task: Option<JoinHandle<()>>,
        warmup_cancel: CancellationToken,
        warmup_tasks: Vec<JoinHandle<()>>,
    ) {
        warmup_cancel.cancel();
        for t in warmup_tasks {
            let _ = t.await;
        }
        match pipeline {
            SessionPipeline::Hybrid {
                local_cancel,
                cloud_cancel,
                bg_cloud_tx,
                bg_dispatcher_task,
                ..
            } => {
                local_cancel.abort();
                drop(bg_cloud_tx);
                cloud_cancel.cancel();
                if let Some(t) = bg_dispatcher_task {
                    let _ = t.await;
                }
            }
            SessionPipeline::CloudOnly {
                asr_cancel,
                asr_task,
                ..
            } => {
                asr_cancel.cancel();
                if let Some(t) = asr_task {
                    let _ = t.await;
                }
            }
        }
        if let Some(h) = corrector_handle {
            h.close();
        }
        corrector_cancel.cancel();
        if let Some(t) = corrector_task {
            let _ = t.await;
        }
    }

    consumers.drain_stale();
    let (frame_tx, frame_rx) =
        std::sync::mpsc::sync_channel::<VideoAudioFrame>(audio_config.output_channel_capacity);
    let (vad_tx, vad_rx) = mpsc::channel::<VadEvent>(256);

    let mut vad_cfg = vad_config_override.unwrap_or_else(|| VadConfig::new(&vad_model_path));
    if vad_cfg.gtcrn_model_path.is_none() {
        vad_cfg.gtcrn_model_path = gtcrn_model_path;
    }

    let max_utt_for_vad = Arc::clone(&max_utterance_ms);
    let word_gap_for_vad = Arc::clone(&word_gap_cut_requested);
    let vad_spawn_res = tokio::task::spawn_blocking(move || {
        VadThreadHandle::spawn_with_model(
            silero_model,
            vad_cfg,
            frame_rx,
            vad_tx,
            max_utt_for_vad,
            word_gap_for_vad,
        )
    })
    .await;

    let vad_thread = match vad_spawn_res {
        Ok(Ok(handle)) => handle,
        Ok(Err(err)) => {
            cleanup_failed_start(
                pipeline,
                corrector_handle,
                corrector_cancel,
                corrector_task,
                warmup_cancel,
                warmup_tasks,
            )
            .await;
            let _ = outbound_tx
                .send(ServerEvent::Error {
                    session_id: Some(session_id.clone()),
                    code: error_code::INTERNAL_ERROR.to_owned(),
                    fatal: true,
                    message: format!("无法启动语音 VAD 线程: {err}"),
                })
                .await;
            let _ = outbound_tx
                .send(
                    ServerEvent::audio_status(
                        session_id,
                        SessionState::Stopped,
                        TapState::Idle,
                        target_desc,
                        false,
                        CorrectorState::Disabled,
                        offline_local_only,
                    )
                    .with_asr_backend(Some(asr_backend_label.clone())),
                )
                .await;
            return Err(AudioStartFailure { consumers });
        }
        Err(join_err) => {
            cleanup_failed_start(
                pipeline,
                corrector_handle,
                corrector_cancel,
                corrector_task,
                warmup_cancel,
                warmup_tasks,
            )
            .await;
            let _ = outbound_tx
                .send(ServerEvent::Error {
                    session_id: Some(session_id.clone()),
                    code: error_code::INTERNAL_ERROR.to_owned(),
                    fatal: true,
                    message: format!("启动语音 VAD 线程任务异常: {join_err}"),
                })
                .await;
            let _ = outbound_tx
                .send(
                    ServerEvent::audio_status(
                        session_id,
                        SessionState::Stopped,
                        TapState::Idle,
                        target_desc,
                        false,
                        CorrectorState::Disabled,
                        offline_local_only,
                    )
                    .with_asr_backend(Some(asr_backend_label.clone())),
                )
                .await;
            return Err(AudioStartFailure { consumers });
        }
    };
    let gtcrn_active = vad_thread.is_gtcrn_active();

    let audio_thread = match AudioThreadHandle::spawn(audio_config, consumers, frame_tx) {
        Ok(handle) => handle,
        Err(err) => {
            let _ = tokio::task::spawn_blocking(move || vad_thread.join()).await;
            cleanup_failed_start(
                pipeline,
                corrector_handle,
                corrector_cancel,
                corrector_task,
                warmup_cancel,
                warmup_tasks,
            )
            .await;
            let _ = outbound_tx
                .send(ServerEvent::Error {
                    session_id: Some(session_id.clone()),
                    code: error_code::INTERNAL_ERROR.to_owned(),
                    fatal: true,
                    message: format!("无法启动语音 DSP 线程: {err}"),
                })
                .await;
            panic!("failed to spawn audio DSP OS thread: {err}");
        }
    };

    ingress.set_capturing(true);
    ingress.set_target_output_running(true);

    let sess = AudioActiveSession {
        session_id,
        client_id,
        target_desc,
        tap_state: TapState::Active,
        gtcrn_active,
        corrector_state,
        offline_local_only,
        asr_backend_label,
        draining: false,
        last_local_asr_gen,
        max_utterance_ms,
        word_gap_cut_requested,
        context_ring,
        audio_thread: Some(audio_thread),
        vad_thread: Some(vad_thread),
        vad_rx,
        vad_open: true,
        pipeline,
        corrector_handle,
        corrector_paused,
        corrector_event_rx,
        corrector_cancel,
        corrector_task,
        corr_enqueued_at: HashMap::new(),
        warmup_cancel,
        warmup_tasks,
        outbound_tx,
        log_path,
    };

    let status = sess.status_event(SessionState::Recording);
    sess.send_event(status).await;
    Ok(sess)
}

// ============================================================================
// Audio Session Helper Functions (Zero-Regression from v2)
// ============================================================================

/// Canonical GLOBAL cloud-ASR circuit-breaker diagnostic: Emacs renders `asr_paused` as
/// `[AUDIO·ASR-OFF]` / `[MIC·ASR-OFF]` instead of silently black-holing every later utterance.
fn asr_paused_diagnostic(code: &str, message: &str) -> (String, String) {
    (
        error_code::ASR_PAUSED.to_owned(),
        format!("云端 ASR 已暂停（{code}）: {message}"),
    )
}

fn concat_overlap_pcm(overlap: &[i16], clean_pcm: &[i16]) -> Vec<i16> {
    if overlap.is_empty() {
        return clean_pcm.to_vec();
    }
    let mut combined = Vec::with_capacity(overlap.len() + clean_pcm.len());
    combined.extend_from_slice(overlap);
    combined.extend_from_slice(clean_pcm);
    combined
}

fn record_committed_seq(map: &mut BTreeMap<u64, String>, seq: u64, text: &str) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    map.insert(seq, trimmed.to_owned());
    let floor = seq.saturating_sub(32);
    while let Some((&oldest, _)) = map.iter().next() {
        if oldest < floor {
            map.remove(&oldest);
        } else {
            break;
        }
    }
}

fn lookup_preceding_committed_text(
    seg_seq: u64,
    last_committed_text_by_seq: &BTreeMap<u64, String>,
    context_ring: &Arc<Mutex<ContextRingBuffer>>,
    segment_id: &str,
) -> Option<String> {
    if let Some(prev_seq) = seg_seq.checked_sub(1)
        && let Some(prev_text) = last_committed_text_by_seq.get(&prev_seq)
    {
        return Some(prev_text.clone());
    }
    if let Some((_, text)) = last_committed_text_by_seq.range(..seg_seq).next_back() {
        return Some(text.clone());
    }
    let ring = context_ring.lock().unwrap_or_else(|e| e.into_inner());
    ring.select_strictly_preceding_high_precision(segment_id)
        .into_iter()
        .last()
        .map(|e| e.text)
}

#[allow(clippy::too_many_arguments)]
fn route_to_corrector_or_emit(
    session_id: &str,
    corrector_handle: Option<&CorrectorHandle>,
    corr_accepting: bool,
    segment_id: String,
    base_text: String,
    source_text: String,
    has_cloud_refinement: bool,
    peak_speech_prob: Option<f32>,
    corr_enqueued_at: Option<&mut HashMap<String, Instant>>,
    events_out: &mut Vec<ServerEvent>,
) {
    if corr_accepting && let Some(handle) = corrector_handle {
        let enqueued = handle.try_enqueue_input(CorrectorInput {
            segment_id: segment_id.clone(),
            base_text: base_text.clone(),
            source_text: source_text.clone(),
            has_cloud_refinement,
            peak_speech_prob,
        });
        if enqueued {
            if let Some(map) = corr_enqueued_at {
                map.insert(segment_id, Instant::now());
            }
            return;
        }
    }

    let fallback_rev = if corrector_handle.is_some() { 102 } else { 101 };
    if detect_watermark_hallucination(
        &base_text,
        &source_text,
        has_cloud_refinement,
        peak_speech_prob,
    )
    .is_some()
    {
        events_out.push(ServerEvent::Correction {
            session_id: session_id.to_owned(),
            segment_id,
            revision: fallback_rev,
            base_text,
            corrected_text: String::new(),
            changed: true,
            drop: true,
        });
        return;
    }

    if let CorrectorEvent::Correction {
        segment_id,
        revision,
        base_text,
        corrected_text,
        changed,
        drop,
    } = build_source_fallback_correction(segment_id, base_text, source_text, has_cloud_refinement)
    {
        events_out.push(ServerEvent::Correction {
            session_id: session_id.to_owned(),
            segment_id,
            revision: revision.max(fallback_rev),
            base_text,
            corrected_text,
            changed,
            drop,
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_branch_b_slot(
    sid: &str,
    seq: u64,
    slot: FinalEmitSlot,
    context_ring: &Arc<Mutex<ContextRingBuffer>>,
    last_committed_text_by_seq: &mut BTreeMap<u64, String>,
    corrector_handle: Option<&CorrectorHandle>,
    corr_accepting: bool,
    corr_enqueued_at: Option<&mut HashMap<String, Instant>>,
    events_out: &mut Vec<ServerEvent>,
) {
    let FinalEmitSlot::BranchBReady {
        segment_id,
        mut cloud_text,
        had_hard_cut_overlap,
        meta,
    } = slot
    else {
        return;
    };

    if had_hard_cut_overlap
        && let Some(prev) = lookup_preceding_committed_text(
            seq,
            last_committed_text_by_seq,
            context_ring,
            &segment_id,
        )
    {
        match dedup_hard_cut_overlap(&prev, &cloud_text, meta.effective_duration_ms) {
            HardCutDedupResult::DiscardPureOverlapTail => return,
            HardCutDedupResult::Keep(deduped) => {
                cloud_text = deduped;
            }
        }
    }

    let is_watermark = detect_watermark_hallucination(
        "",
        &cloud_text,
        true,
        Some(meta.peak_speech_prob),
    )
    .is_some();
    if is_watermark && !corr_accepting {
        return;
    }
    if !is_watermark {
        {
            let mut ring = context_ring.lock().unwrap_or_else(|e| e.into_inner());
            ring.record_asr(&segment_id, &cloud_text);
        }
        record_committed_seq(last_committed_text_by_seq, seq, &cloud_text);
    }

    let will_correct = corr_accepting;
    events_out.push(ServerEvent::UtteranceFinal {
        session_id: sid.to_owned(),
        segment_id: segment_id.clone(),
        revision: 100,
        text: cloud_text.clone(),
        will_correct,
        start_ms: None,
        end_ms: None,
    });

    if will_correct {
        route_to_corrector_or_emit(
            sid,
            corrector_handle,
            corr_accepting,
            segment_id,
            cloud_text.clone(),
            cloud_text,
            true,
            Some(meta.peak_speech_prob),
            corr_enqueued_at,
            events_out,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_ordered_bg_outcome(
    session_id: &str,
    outcome: BgCloudOutcome,
    local_ms: u64,
    context_ring: &Arc<Mutex<ContextRingBuffer>>,
    last_committed_text_by_seq: &mut BTreeMap<u64, String>,
    corrector_handle: Option<&CorrectorHandle>,
    corr_accepting: bool,
    corr_enqueued_at: Option<&mut HashMap<String, Instant>>,
    log_path: Option<&Path>,
    events_out: &mut Vec<ServerEvent>,
) {
    let cloud_ms = outcome.cloud_ms;
    let (mut cloud_text, fallback_reason) = match outcome.result {
        CloudRefineResult::Ok { text, .. } => {
            let t = text.trim();
            if t.is_empty() {
                (None, "empty_cloud_text".to_owned())
            } else {
                (Some(t.to_owned()), "none".to_owned())
            }
        }
        CloudRefineResult::Fallback { reason } => (None, reason),
        CloudRefineResult::FatalConfig { code, .. } => (None, code.to_owned()),
        CloudRefineResult::Cancelled => (None, "cancelled".to_owned()),
    };

    if outcome.had_hard_cut_overlap
        && let Some(ref ct) = cloud_text
        && let Some(prev) = lookup_preceding_committed_text(
            outcome.seg_seq,
            last_committed_text_by_seq,
            context_ring,
            &outcome.segment_id,
        )
    {
        match dedup_hard_cut_overlap(&prev, ct, outcome.effective_duration_ms) {
            HardCutDedupResult::DiscardPureOverlapTail => {
                log_line(
                    log_path,
                    &format!(
                        "cloud_refine seg_id={} local_ms={} cloud_ms={} changed=true drop=true fallback_reason={}",
                        outcome.segment_id, local_ms, cloud_ms, fallback_reason
                    ),
                );
                events_out.push(ServerEvent::Correction {
                    session_id: session_id.to_owned(),
                    segment_id: outcome.segment_id,
                    revision: 101,
                    base_text: outcome.local_draft,
                    corrected_text: String::new(),
                    changed: true,
                    drop: true,
                });
                return;
            }
            HardCutDedupResult::Keep(deduped) => {
                cloud_text = Some(deduped);
            }
        }
    }

    let (source_text, has_cloud_refinement) = match cloud_text {
        Some(ct) => (ct, true),
        None => (outcome.local_draft.clone(), false),
    };

    let is_watermark = detect_watermark_hallucination(
        &outcome.local_draft,
        &source_text,
        has_cloud_refinement,
        Some(outcome.peak_speech_prob),
    )
    .is_some();

    if has_cloud_refinement && !is_watermark {
        {
            let mut ring = context_ring.lock().unwrap_or_else(|e| e.into_inner());
            ring.record_asr(&outcome.segment_id, &source_text);
        }
        record_committed_seq(last_committed_text_by_seq, outcome.seg_seq, &source_text);
    }

    let cloud_changed = source_text != outcome.local_draft;
    log_line(
        log_path,
        &format!(
            "cloud_refine seg_id={} local_ms={} cloud_ms={} changed={} drop={} fallback_reason={}",
            outcome.segment_id,
            local_ms,
            cloud_ms,
            cloud_changed,
            is_watermark && !corr_accepting,
            fallback_reason
        ),
    );

    if corr_accepting && !(is_watermark && !corr_accepting) {
        // Progressive two-step writeback:
        // Step 1: immediately emit rev=101 (cloud ASR vs local draft) without waiting for D4 LLM!
        events_out.push(ServerEvent::Correction {
            session_id: session_id.to_owned(),
            segment_id: outcome.segment_id.clone(),
            revision: 101,
            base_text: outcome.local_draft,
            corrected_text: source_text.clone(),
            changed: cloud_changed,
            drop: false,
        });
        // Step 2: enqueue cloud_text as both base_text and source_text for D4 micro-batching (rev=102).
        route_to_corrector_or_emit(
            session_id,
            corrector_handle,
            corr_accepting,
            outcome.segment_id,
            source_text.clone(),
            source_text,
            has_cloud_refinement,
            Some(outcome.peak_speech_prob),
            corr_enqueued_at,
            events_out,
        );
    } else {
        route_to_corrector_or_emit(
            session_id,
            corrector_handle,
            corr_accepting,
            outcome.segment_id,
            outcome.local_draft,
            source_text,
            has_cloud_refinement,
            Some(outcome.peak_speech_prob),
            corr_enqueued_at,
            events_out,
        );
    }
}

fn spawn_branch_a_dispatcher(
    mut job_rx: mpsc::Receiver<BgCloudJob>,
    refiner: CloudAsrRefiner,
    context_ring: Arc<Mutex<ContextRingBuffer>>,
    outcome_tx: mpsc::UnboundedSender<BgCloudOutcome>,
    cancel: CancellationToken,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let sem = Arc::new(Semaphore::new(CLOUD_ASR_MAX_CONCURRENCY));
        let mut workers: Vec<JoinHandle<()>> = Vec::new();

        while let Some(job) = job_rx.recv().await {
            if cancel.is_cancelled() {
                let _ = outcome_tx.send(BgCloudOutcome {
                    seg_seq: job.seg_seq,
                    segment_id: job.segment_id,
                    local_draft: job.local_draft,
                    had_hard_cut_overlap: !job.hard_cut_overlap_pcm.is_empty(),
                    effective_duration_ms: job.effective_duration_ms,
                    peak_speech_prob: job.peak_speech_prob,
                    cloud_ms: 0,
                    result: CloudRefineResult::Cancelled,
                });
                continue;
            }

            let permit = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    let _ = outcome_tx.send(BgCloudOutcome {
                        seg_seq: job.seg_seq,
                        segment_id: job.segment_id,
                        local_draft: job.local_draft,
                        had_hard_cut_overlap: !job.hard_cut_overlap_pcm.is_empty(),
                        effective_duration_ms: job.effective_duration_ms,
                        peak_speech_prob: job.peak_speech_prob,
                        cloud_ms: 0,
                        result: CloudRefineResult::Cancelled,
                    });
                    continue;
                }
                p = Arc::clone(&sem).acquire_owned() => match p {
                    Ok(permit) => permit,
                    Err(_) => break,
                }
            };

            let r = refiner.clone();
            let ring = Arc::clone(&context_ring);
            let tx = outcome_tx.clone();
            let c = cancel.clone();
            workers.push(tokio::spawn(async move {
                let _permit = permit;
                let had_overlap = !job.hard_cut_overlap_pcm.is_empty();
                let cloud_pcm = concat_overlap_pcm(&job.hard_cut_overlap_pcm, &job.clean_pcm);
                let bias = {
                    let guard = ring.lock().unwrap_or_else(|e| e.into_inner());
                    guard.format_high_precision_bias(&job.segment_id)
                };
                let cloud_started = Instant::now();
                let result = r
                    .refine_pcm_for_segment(&job.segment_id, &cloud_pcm, &bias, &c)
                    .await;
                let cloud_ms = cloud_started.elapsed().as_millis() as u64;
                let _ = tx.send(BgCloudOutcome {
                    seg_seq: job.seg_seq,
                    segment_id: job.segment_id,
                    local_draft: job.local_draft,
                    had_hard_cut_overlap: had_overlap,
                    effective_duration_ms: job.effective_duration_ms,
                    peak_speech_prob: job.peak_speech_prob,
                    cloud_ms,
                    result,
                });
            }));

            workers.retain(|h| !h.is_finished());
        }

        for h in workers {
            let _ = h.await;
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_fatal_config_maps_to_asr_paused_diagnostic() {
        let (code, message) = asr_paused_diagnostic("asr_auth_failed", "invalid api key");
        assert_eq!(code, error_code::ASR_PAUSED);
        assert_eq!(code, "asr_paused");
        assert!(message.contains("云端 ASR 已暂停"));
        assert!(message.contains("asr_auth_failed"));
        assert!(message.contains("invalid api key"));
    }

    #[test]
    fn hard_cut_overlap_dedup_handles_cjk_english_reduplication_and_pure_tail() {
        assert_eq!(
            dedup_hard_cut_overlap("今天我们讨论架构设计方案", "架构设计方案非常重要", 2_000),
            HardCutDedupResult::Keep("非常重要".to_owned())
        );
        // Pure duplicate tail (< 600 ms) is dropped cleanly
        assert_eq!(
            dedup_hard_cut_overlap("今天我们讨论架构设计", "架构设计", 400),
            HardCutDedupResult::DiscardPureOverlapTail
        );
        // Reduplication protection preserves AA/ABAB
        assert_eq!(
            dedup_hard_cut_overlap("你慢慢", "慢慢说不用急", 1_500),
            HardCutDedupResult::Keep("慢慢说不用急".to_owned())
        );
    }
}
