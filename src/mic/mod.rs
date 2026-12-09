//! Mic mode pipeline:
//! - `audio` (48 kHz WebRTC AEC3 + sonora NS/AGC2 + 2-stage PLL + 3:1 Kaiser FIR)
//! - `vad` (Silero VAD + GTCRN sidechain + adaptive `p_floor` + Smart Turn v3.2 + 8 s/12 s split)
//! - `local_asr` (shared Paraformer INT8, 4,096-sample lag, `MaybeSilence` hold buffering)
//! - `asr` (Branch A/B cloud refine, 0.5 s hard-cut overlap dedup, 1,500 ms anti-HOL cap)
//! - `corrector` (mic-domain micro-batch LLM corrector + Cantonese guardrails) with progressive
//!   two-step writeback (`rev=101` cloud ASR -> `rev=102` LLM refinement).

pub mod asr;
pub mod audio;
pub mod corrector;
pub mod vad;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::{Semaphore, mpsc};
use tokio::task::{JoinHandle, JoinSet};
use tokio_util::sync::CancellationToken;

use crate::audio::{HardCutDedupResult, dedup_hard_cut_overlap};
use crate::credentials::ResolvedCredentials;
use crate::ipc::{
    ContextEntry, ContextOrigin, CorrectorState, ServerEvent, SessionState, TccMicState,
    TccTapState, error_code,
};
use crate::local_asr::{
    LocalAsrEvent, LocalAsrInput, LocalAsrManager, LocalAsrSessionCancel, LocalAsrSessionParams,
};
use crate::silero::CompiledSileroModel;

use self::asr::{
    AsrActor, AsrContextUpdate, AsrEvent, AsrInput, AsrSessionConfig, CloudAsrRefiner,
    CloudRefineResult, ERR_ASR_PAYLOAD_TOO_LARGE, MIN_FINAL_SAMPLES,
};
use self::audio::{
    AudioConfig, AudioConsumers, AudioIngress, AudioMetricsSnapshot, CleanAudioFrame,
    DspThreadHandle,
};
use self::corrector::{
    ContextRingBuffer, CorrectorActor, CorrectorConfig, CorrectorContextEntry,
    CorrectorContextOrigin, CorrectorEvent, CorrectorHandle, CorrectorHealth,
    build_source_fallback_correction,
};
use self::corrector::parse_segment_seq;
use self::vad::{SpeechEndReason, VadConfig, VadEvent, VadThreadHandle, is_transient_noise_segment};

/// Default Stage-1 graceful drain timeout for in-flight & tail ASR finals (15 s).
pub const DEFAULT_STAGE1_DRAIN_TIMEOUT: Duration = Duration::from_secs(15);

/// Default Stage-2 independent graceful drain timeout for in-flight LLM corrections (8 s).
pub const DEFAULT_STAGE2_DRAIN_TIMEOUT: Duration = Duration::from_secs(8);

/// Bounded deep queue capacity for background Branch-A cloud refinement jobs (`>= 32`).
const BG_CLOUD_QUEUE_CAPACITY: usize = 32;

/// Concurrency limit for background Branch-A cloud refinement (`Semaphore(3)`).
const BG_CLOUD_CONCURRENCY: usize = 3;

/// Isolated concurrency limit for foreground Branch-B empty-draft cloud fallbacks (`Semaphore(2)`).
const BRANCH_B_CLOUD_CONCURRENCY: usize = 2;

/// Bounded reorder hold window for ascending `seg_seq` D4 dispatch (3 s).
const BG_CORRECTOR_REORDER_WINDOW: Duration = Duration::from_secs(3);

/// Maximum concurrent Branch-B empty-local-draft cloud fallback tasks (16 utterances).
const MAX_IN_FLIGHT_BRANCH_B_CLOUD: usize = 16;

/// Anti-head-of-line-blocking wait cap for a Branch-B cloud fallback that holds the strictly
/// ascending emit order (`1,500 ms`): once it elapses while a later segment is already queued, the
/// emit cursor advances past the stalled segment (its task keeps running and may still emit late).
pub const BRANCH_B_HOL_CAP: Duration = Duration::from_millis(1_500);

/// Internal asynchronous notices emitted by Mic background tasks back to the orchestrator.
#[derive(Debug, Clone)]
pub enum MicInternalNotice {
    AsrFatal {
        session_id: String,
    },
    CorrectorHealth {
        session_id: String,
        health: CorrectorHealth,
    },
}

// ============================================================================
// Lightweight Per-Segment Performance Observability
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct SegmentCorrTiming {
    local_ms: u64,
    cloud_ms: u64,
    enqueued_at: Instant,
}

#[derive(Default)]
struct SegmentPerfTracker {
    speech_end_at: HashMap<u64, Instant>,
    corr_pending: HashMap<String, SegmentCorrTiming>,
}

impl SegmentPerfTracker {
    fn mark_speech_end(&mut self, seg_seq: u64) {
        self.speech_end_at.insert(seg_seq, Instant::now());
    }

    fn take_local_ms(&mut self, seg_seq: u64) -> u64 {
        self.speech_end_at
            .remove(&seg_seq)
            .map(|t| t.elapsed().as_millis() as u64)
            .unwrap_or(0)
    }

    fn mark_corr_enqueued(&mut self, segment_id: &str, local_ms: u64, cloud_ms: u64) {
        self.corr_pending.insert(
            segment_id.to_owned(),
            SegmentCorrTiming {
                local_ms,
                cloud_ms,
                enqueued_at: Instant::now(),
            },
        );
    }

    fn cancel_corr_enqueued(&mut self, segment_id: &str) {
        self.corr_pending.remove(segment_id);
    }

    fn take_corr_timing(&mut self, segment_id: &str) -> (u64, u64, u64) {
        match self.corr_pending.remove(segment_id) {
            Some(t) => (
                t.local_ms,
                t.cloud_ms,
                t.enqueued_at.elapsed().as_millis() as u64,
            ),
            None => (0, 0, 0),
        }
    }
}

fn log_segment_perf(
    session_id: &str,
    segment_id: &str,
    local_ms: u64,
    cloud_ms: u64,
    corr_ms: u64,
    changed: bool,
) {
    eprintln!(
        "stenel-mic: perf session={session_id} seg_id={segment_id} local_ms={local_ms} cloud_ms={cloud_ms} corr_ms={corr_ms} changed={changed}"
    );
}

fn convert_context_origin(origin: ContextOrigin, is_hybrid_mode: bool) -> CorrectorContextOrigin {
    match origin {
        ContextOrigin::User => CorrectorContextOrigin::User,
        ContextOrigin::Corrected => CorrectorContextOrigin::Corrected,
        ContextOrigin::Asr => {
            if is_hybrid_mode {
                CorrectorContextOrigin::LocalDraft
            } else {
                CorrectorContextOrigin::Asr
            }
        }
    }
}

fn convert_context_entries(
    entries: &[ContextEntry],
    is_hybrid_mode: bool,
) -> Vec<CorrectorContextEntry> {
    entries
        .iter()
        .map(|e| CorrectorContextEntry {
            segment_id: e.segment_id.clone(),
            origin: convert_context_origin(e.origin, is_hybrid_mode),
            text: e.text.clone(),
        })
        .collect()
}

fn build_asr_context_update(entries: &[ContextEntry]) -> AsrContextUpdate {
    AsrContextUpdate {
        recent_texts: entries.iter().map(|e| e.text.clone()).collect(),
    }
}

// ============================================================================
// Hybrid Dual-Layer Coordinator (v1 Branch A/B + Ordered Reorder Window)
// ============================================================================

/// Per-segment VAD metadata published by the `vad -> local_asr` bridge.
#[derive(Debug, Clone)]
struct SegmentVadMeta {
    /// 0.5 s hard-cut leading overlap (only when the previous segment ended in `HardCapValley`).
    leading_overlap_pcm: Vec<i16>,
    peak_speech_prob: f32,
    effective_speech_ms: u64,
}

impl Default for SegmentVadMeta {
    /// Defaults to "high confidence" so synthetic unit tests that never run a real VAD keep
    /// emitting their drafts (never silently filtered).
    fn default() -> Self {
        Self {
            leading_overlap_pcm: Vec::new(),
            peak_speech_prob: 1.0,
            effective_speech_ms: 1_000,
        }
    }
}

/// Shared per-segment VAD metadata keyed by `seg_seq` (`vad bridge` writes, coordinator reads).
type SharedVadMeta = Arc<Mutex<HashMap<u64, SegmentVadMeta>>>;

/// Shared ascending-`seg_seq` map of the last committed text of each segment (hard-cut dedup).
type SharedCommittedText = Arc<Mutex<BTreeMap<u64, String>>>;

fn lookup_segment_meta(map: &SharedVadMeta, seg_seq: u64) -> SegmentVadMeta {
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.remove(&seg_seq).unwrap_or_default()
}

fn record_committed_text(map: &SharedCommittedText, seg_seq: u64, text: &str) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.insert(seg_seq, trimmed.to_owned());
    let floor = seg_seq.saturating_sub(32);
    while let Some((&oldest, _)) = guard.iter().next() {
        if oldest < floor {
            guard.remove(&oldest);
        } else {
            break;
        }
    }
}

fn lookup_preceding_committed_text(
    map: &SharedCommittedText,
    context_ring: &Arc<Mutex<ContextRingBuffer>>,
    seg_seq: u64,
    segment_id: &str,
) -> Option<String> {
    {
        let guard = map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev_seq) = seg_seq.checked_sub(1)
            && let Some(prev) = guard.get(&prev_seq)
        {
            return Some(prev.clone());
        }
        if let Some((_, text)) = guard.range(..seg_seq).next_back() {
            return Some(text.clone());
        }
    }
    let ring = context_ring.lock().unwrap_or_else(|e| e.into_inner());
    ring.select_strictly_preceding_high_precision(segment_id)
        .into_iter()
        .last()
        .map(|e| e.text)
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

/// Detect a low-SNR isolated short English hallucination produced by the INT8 local Paraformer
/// (e.g. `"and"`, `"but you a"`, `"the"`, `"okay."`, `"you know"`) in an otherwise Chinese /
/// Cantonese session.
///
/// Triggers only when `peak_speech_prob < 0.75 || effective_speech_ms < 600`; never drops text
/// containing any CJK / non-ASCII alphabetic character, and never drops 4+ word English or
/// high-confidence longer utterances.
pub fn is_low_snr_short_english_hallucination(
    text: &str,
    peak_speech_prob: f32,
    effective_speech_ms: u64,
) -> bool {
    if !(peak_speech_prob < 0.75 || effective_speech_ms < 600) {
        return false;
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed
        .chars()
        .any(|c| c.is_alphabetic() && !c.is_ascii())
    {
        return false;
    }

    let mut word_count = 0usize;
    let mut has_ascii_letter = false;
    for token in trimmed.split(|c: char| c.is_whitespace()) {
        let word: String = token
            .trim_matches(|c: char| !c.is_ascii_alphanumeric())
            .to_owned();
        if word.is_empty() {
            continue;
        }
        word_count += 1;
        if word.chars().any(|c| c.is_ascii_alphabetic()) {
            has_ascii_letter = true;
        }
    }
    has_ascii_letter && (1..=3).contains(&word_count)
}

enum FinalEmitSlot {
    ReadyLocal {
        segment_id: String,
        start_ms: u64,
        end_ms: u64,
        local_draft: String,
        clean_pcm: Vec<i16>,
        local_ms: u64,
        meta: SegmentVadMeta,
    },
    ReadyCloudFallback {
        segment_id: String,
        start_ms: u64,
        end_ms: u64,
        cloud_text: String,
        local_ms: u64,
        cloud_ms: u64,
    },
    Skipped {
        segment_id: String,
        had_non_empty_interim: bool,
    },
}

/// In-flight Branch-B cloud fallback bookkeeping (anti-head-of-line-blocking cap).
struct BranchBInFlight {
    segment_id: String,
    had_non_empty_interim: bool,
    started_at: Instant,
}

struct BgCloudJob {
    seg_seq: u64,
    segment_id: String,
    local_draft: String,
    clean_pcm: Vec<i16>,
    hard_cut_overlap_pcm: Vec<i16>,
    local_ms: u64,
    meta: SegmentVadMeta,
}

struct PendingCorrectorDispatch {
    segment_id: String,
    base_text: String,
    source_text: String,
    has_cloud_refinement: bool,
    local_ms: u64,
    cloud_ms: u64,
    ready_at: Instant,
}

enum CloudTaskResult {
    BranchBFallback {
        seg_seq: u64,
        segment_id: String,
        start_ms: u64,
        end_ms: u64,
        had_non_empty_interim: bool,
        local_ms: u64,
        cloud_ms: u64,
        had_hard_cut_overlap: bool,
        meta: SegmentVadMeta,
        outcome: CloudRefineResult,
    },
    BranchARefine {
        seg_seq: u64,
        segment_id: String,
        local_draft: String,
        local_ms: u64,
        cloud_ms: u64,
        had_hard_cut_overlap: bool,
        meta: SegmentVadMeta,
        outcome: CloudRefineResult,
    },
}

struct HybridCoordinator {
    session_id: String,
    outbound_tx: mpsc::Sender<ServerEvent>,
    bg_cloud_refiner: Option<CloudAsrRefiner>,
    fg_cloud_refiner: Option<CloudAsrRefiner>,
    bg_job_tx: Option<mpsc::Sender<BgCloudJob>>,
    cloud_asr_paused: Arc<AtomicBool>,
    corrector_handle: Option<CorrectorHandle>,
    corrector_paused: Arc<AtomicBool>,
    context_ring: Arc<Mutex<ContextRingBuffer>>,
    perf_tracker: Arc<Mutex<SegmentPerfTracker>>,
    local_event_rx: mpsc::Receiver<LocalAsrEvent>,
    local_stream_open: bool,
    next_emit_seq: u64,
    emit_queue: BTreeMap<u64, FinalEmitSlot>,
    emitted_interims: HashSet<u64>,
    suppressed_active_interim: Option<(u64, String, String)>,
    branch_b_tasks: JoinSet<CloudTaskResult>,
    in_flight_bg_cloud: usize,
    in_flight_branch_b_meta: BTreeMap<u64, BranchBInFlight>,
    in_flight_refine_meta: BTreeMap<u64, (String, String, u64)>,
    ready_for_corrector: BTreeMap<u64, PendingCorrectorDispatch>,
    vad_meta: SharedVadMeta,
    last_committed_text_by_seq: SharedCommittedText,
    stage1_timed_out: bool,
    stage1_cancel: CancellationToken,
    session_cancel: CancellationToken,
}

impl HybridCoordinator {
    #[allow(clippy::too_many_arguments)]
    fn with_perf_tracker(
        session_id: String,
        outbound_tx: mpsc::Sender<ServerEvent>,
        cloud_refiner: Option<CloudAsrRefiner>,
        cloud_asr_paused: Arc<AtomicBool>,
        corrector_handle: Option<CorrectorHandle>,
        corrector_paused: Arc<AtomicBool>,
        context_ring: Arc<Mutex<ContextRingBuffer>>,
        perf_tracker: Arc<Mutex<SegmentPerfTracker>>,
        local_event_rx: mpsc::Receiver<LocalAsrEvent>,
        vad_meta: SharedVadMeta,
        last_committed_text_by_seq: SharedCommittedText,
        stage1_cancel: CancellationToken,
        session_cancel: CancellationToken,
    ) -> Self {
        let fg_cloud_refiner = cloud_refiner
            .as_ref()
            .map(|r| r.with_separate_semaphore(BRANCH_B_CLOUD_CONCURRENCY));
        Self {
            session_id,
            outbound_tx,
            bg_cloud_refiner: cloud_refiner,
            fg_cloud_refiner,
            bg_job_tx: None,
            cloud_asr_paused,
            corrector_handle,
            corrector_paused,
            context_ring,
            perf_tracker,
            local_event_rx,
            local_stream_open: true,
            next_emit_seq: 1,
            emit_queue: BTreeMap::new(),
            emitted_interims: HashSet::new(),
            suppressed_active_interim: None,
            branch_b_tasks: JoinSet::new(),
            in_flight_bg_cloud: 0,
            in_flight_branch_b_meta: BTreeMap::new(),
            in_flight_refine_meta: BTreeMap::new(),
            ready_for_corrector: BTreeMap::new(),
            vad_meta,
            last_committed_text_by_seq,
            stage1_timed_out: false,
            stage1_cancel,
            session_cancel,
        }
    }

    fn next_reorder_deadline(&self) -> Option<Instant> {
        self.ready_for_corrector
            .values()
            .map(|item| item.ready_at + BG_CORRECTOR_REORDER_WINDOW)
            .min()
    }

    /// Anti-head-of-line-blocking deadline: only armed when the Branch-B fallback occupying
    /// `next_emit_seq` is still in flight AND a later segment is already queued behind it.
    fn next_branch_b_hol_deadline(&self) -> Option<Instant> {
        let in_flight = self.in_flight_branch_b_meta.get(&self.next_emit_seq)?;
        let later_waiting = self
            .emit_queue
            .keys()
            .any(|&seq| seq > self.next_emit_seq);
        later_waiting.then(|| in_flight.started_at + BRANCH_B_HOL_CAP)
    }

    /// Advance the emit cursor past a stalled Branch-B fallback. The cloud task keeps running and
    /// may still emit out-of-band when it completes with non-empty text.
    fn unblock_stalled_branch_b(&mut self) {
        if !self.in_flight_branch_b_meta.contains_key(&self.next_emit_seq) {
            return;
        }
        eprintln!(
            "stenel-mic: branch-B cloud fallback for seg-{:06} exceeded {} ms anti-HOL cap; advancing emit cursor",
            self.next_emit_seq, BRANCH_B_HOL_CAP.as_millis()
        );
        self.next_emit_seq += 1;
    }

    async fn run(mut self) {
        let (bg_res_tx, mut bg_res_rx) = mpsc::unbounded_channel::<CloudTaskResult>();
        let mut bg_res_open = false;
        let mut bg_consumer_task: Option<JoinHandle<()>> =
            if let Some(refiner) = self.bg_cloud_refiner.take() {
                let (job_tx, mut job_rx) = mpsc::channel::<BgCloudJob>(BG_CLOUD_QUEUE_CAPACITY);
                self.bg_job_tx = Some(job_tx);
                bg_res_open = true;

                let ctx_ring = Arc::clone(&self.context_ring);
                let stage1_cancel = self.stage1_cancel.clone();
                let session_cancel = self.session_cancel.clone();
                Some(tokio::spawn(async move {
                    let sem = Arc::new(Semaphore::new(BG_CLOUD_CONCURRENCY));
                    let mut workers = JoinSet::new();
                    loop {
                        tokio::select! {
                            biased;
                            _ = session_cancel.cancelled() => {
                                workers.abort_all();
                                while workers.join_next().await.is_some() {}
                                return;
                            }
                            _ = stage1_cancel.cancelled() => {
                                workers.abort_all();
                                while workers.join_next().await.is_some() {}
                                return;
                            }
                            permit_res = Arc::clone(&sem).acquire_owned() => {
                                let Ok(permit) = permit_res else { break };
                                let next_job = tokio::select! {
                                    biased;
                                    _ = session_cancel.cancelled() => {
                                        drop(permit);
                                        workers.abort_all();
                                        while workers.join_next().await.is_some() {}
                                        return;
                                    }
                                    _ = stage1_cancel.cancelled() => {
                                        drop(permit);
                                        workers.abort_all();
                                        while workers.join_next().await.is_some() {}
                                        return;
                                    }
                                    j = job_rx.recv() => j,
                                };
                                let Some(job) = next_job else {
                                    drop(permit);
                                    break;
                                };
                                while workers.try_join_next().is_some() {}

                                let refiner_c = refiner.clone();
                                let ctx_c = Arc::clone(&ctx_ring);
                                let cancel_c = stage1_cancel.child_token();
                                let res_tx_c = bg_res_tx.clone();
                                workers.spawn(async move {
                                    let _permit = permit;
                                    let context_bias = {
                                        let ctx = ctx_c.lock().unwrap_or_else(|e| e.into_inner());
                                        ctx.format_high_precision_bias(&job.segment_id)
                                    };
                                    // The 0.5 s hard-cut overlap is prepended for the CLOUD copy
                                    // only (never for local Paraformer).
                                    let had_hard_cut_overlap =
                                        !job.hard_cut_overlap_pcm.is_empty();
                                    let cloud_pcm = concat_overlap_pcm(
                                        &job.hard_cut_overlap_pcm,
                                        &job.clean_pcm,
                                    );
                                    let started = Instant::now();
                                    let outcome = refiner_c
                                        .refine_pcm_for_segment(
                                            &job.segment_id,
                                            &cloud_pcm,
                                            &context_bias,
                                            &cancel_c,
                                        )
                                        .await;
                                    let cloud_ms = started.elapsed().as_millis() as u64;
                                    let _ = res_tx_c.send(CloudTaskResult::BranchARefine {
                                        seg_seq: job.seg_seq,
                                        segment_id: job.segment_id,
                                        local_draft: job.local_draft,
                                        local_ms: job.local_ms,
                                        cloud_ms,
                                        had_hard_cut_overlap,
                                        meta: job.meta,
                                        outcome,
                                    });
                                });
                            }
                        }
                    }

                    loop {
                        if workers.is_empty() {
                            break;
                        }
                        tokio::select! {
                            biased;
                            _ = session_cancel.cancelled() => {
                                workers.abort_all();
                                while workers.join_next().await.is_some() {}
                                return;
                            }
                            _ = stage1_cancel.cancelled() => {
                                workers.abort_all();
                                while workers.join_next().await.is_some() {}
                                return;
                            }
                            joined = workers.join_next() => {
                                if joined.is_none() {
                                    break;
                                }
                            }
                        }
                    }
                }))
            } else {
                drop(bg_res_tx);
                None
            };

        loop {
            if !self.local_stream_open
                && self.in_flight_branch_b_meta.is_empty()
                && self.emit_queue.is_empty()
                && self.bg_job_tx.is_some()
            {
                self.bg_job_tx.take();
            }

            if !self.local_stream_open
                && self.branch_b_tasks.is_empty()
                && self.in_flight_branch_b_meta.is_empty()
                && self.in_flight_refine_meta.is_empty()
                && self.ready_for_corrector.is_empty()
            {
                break;
            }

            let next_reorder_deadline = self.next_reorder_deadline();
            let branch_b_hol_deadline = self.next_branch_b_hol_deadline();

            tokio::select! {
                biased;

                _ = self.session_cancel.cancelled() => {
                    self.bg_job_tx.take();
                    self.branch_b_tasks.abort_all();
                    while self.branch_b_tasks.join_next().await.is_some() {}
                    if let Some(t) = bg_consumer_task.take() {
                        let _ = t.await;
                    }
                    self.in_flight_bg_cloud = 0;
                    self.in_flight_branch_b_meta.clear();
                    self.in_flight_refine_meta.clear();
                    self.ready_for_corrector.clear();
                    self.emit_queue.clear();
                    return;
                }

                _ = self.stage1_cancel.cancelled() => {
                    self.bg_job_tx.take();
                    while let Some(joined) = self.branch_b_tasks.try_join_next() {
                        if let Ok(res) = joined {
                            self.handle_cloud_task_result(res).await;
                        }
                    }
                    self.branch_b_tasks.abort_all();
                    while self.branch_b_tasks.join_next().await.is_some() {}
                    if let Some(t) = bg_consumer_task.take() {
                        let _ = t.await;
                    }
                    while let Ok(res) = bg_res_rx.try_recv() {
                        self.handle_cloud_task_result(res).await;
                    }
                    self.in_flight_bg_cloud = 0;
                    self.stage1_timed_out = true;

                    let blocked_branch_b = std::mem::take(&mut self.in_flight_branch_b_meta);
                    for (seq, inflight) in blocked_branch_b {
                        self.emit_queue.insert(
                            seq,
                            FinalEmitSlot::Skipped {
                                segment_id: inflight.segment_id,
                                had_non_empty_interim: inflight.had_non_empty_interim,
                            },
                        );
                    }
                    self.drain_ready_emit_queue().await;
                    self.flush_ready_for_corrector(true).await;

                    let aborted_branch_a = std::mem::take(&mut self.in_flight_refine_meta);
                    for (_seq, (segment_id, local_draft, local_ms)) in aborted_branch_a {
                        self.dispatch_to_corrector_or_fallback(
                            segment_id,
                            local_draft.clone(),
                            local_draft,
                            false,
                            local_ms,
                            0,
                        )
                        .await;
                    }
                    return;
                }

                maybe_local = self.local_event_rx.recv(), if self.local_stream_open => {
                    match maybe_local {
                        Some(ev) => self.handle_local_event(ev).await,
                        None => {
                            self.local_stream_open = false;
                        }
                    }
                }

                Some(joined) = self.branch_b_tasks.join_next(), if !self.branch_b_tasks.is_empty() => {
                    match joined {
                        Ok(res) => self.handle_cloud_task_result(res).await,
                        Err(err) => {
                            eprintln!("stenel-mic: foreground branch-B cloud task join error: {err}");
                        }
                    }
                }

                maybe_bg = bg_res_rx.recv(), if bg_res_open => {
                    match maybe_bg {
                        Some(res) => self.handle_cloud_task_result(res).await,
                        None => {
                            bg_res_open = false;
                            self.flush_ready_for_corrector(true).await;
                        }
                    }
                }

                _ = async {
                    if let Some(deadline) = branch_b_hol_deadline {
                        tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)).await;
                    }
                }, if branch_b_hol_deadline.is_some() => {
                    self.unblock_stalled_branch_b();
                    self.drain_ready_emit_queue().await;
                }

                _ = async {
                    if let Some(deadline) = next_reorder_deadline {
                        tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)).await;
                    }
                }, if next_reorder_deadline.is_some() => {
                    self.flush_ready_for_corrector(false).await;
                }
            }
        }

        self.bg_job_tx.take();
        if let Some(t) = bg_consumer_task.take() {
            let _ = t.await;
        }
    }

    async fn emit_nonfatal_error(&self, code: &str, message: String) {
        let _ = self
            .outbound_tx
            .send(ServerEvent::Error {
                session_id: Some(self.session_id.clone()),
                code: code.to_owned(),
                fatal: false,
                message,
            })
            .await;
    }

    /// Report a GLOBAL cloud-ASR circuit-breaker trip (`asr_paused`) so Emacs can render
    /// `[MIC·ASR-OFF]` instead of silently black-holing every subsequent utterance.
    async fn emit_asr_paused(&self, code: &str, message: String) {
        eprintln!("stenel-mic: cloud ASR paused globally ({code}): {message}");
        self.emit_nonfatal_error(
            error_code::ASR_PAUSED,
            format!("云端 ASR 已暂停（{code}）: {message}"),
        )
        .await;
    }

    async fn handle_local_event(&mut self, ev: LocalAsrEvent) {
        match ev {
            LocalAsrEvent::Warning { message } => {
                self.emit_nonfatal_error(error_code::LOCAL_ASR_UNAVAILABLE, message)
                    .await;
            }
            LocalAsrEvent::Interim {
                seg_seq,
                segment_id,
                revision,
                text,
            } => {
                if seg_seq == self.next_emit_seq {
                    self.suppressed_active_interim = None;
                    self.emitted_interims.insert(seg_seq);
                    let _ = self
                        .outbound_tx
                        .send(ServerEvent::Interim {
                            session_id: self.session_id.clone(),
                            segment_id,
                            revision,
                            text,
                        })
                        .await;
                } else if seg_seq > self.next_emit_seq {
                    self.suppressed_active_interim = Some((seg_seq, segment_id, text));
                }
            }
            LocalAsrEvent::Final {
                seg_seq,
                segment_id,
                start_ms,
                end_ms,
                local_text,
                trimmed_pcm,
            } => {
                let local_ms = {
                    let mut tracker = self.perf_tracker.lock().unwrap_or_else(|e| e.into_inner());
                    tracker.take_local_ms(seg_seq)
                };
                let had_non_empty_interim = self.emitted_interims.remove(&seg_seq);
                if self
                    .suppressed_active_interim
                    .as_ref()
                    .is_some_and(|(s, _, _)| *s == seg_seq)
                {
                    self.suppressed_active_interim = None;
                }

                let mut local_draft = local_text.trim().to_owned();
                let meta = lookup_segment_meta(&self.vad_meta, seg_seq);

                // Transient noise (< 256 ms AND peak prob < 0.72) never reaches Emacs / cloud / D4.
                if is_transient_noise_segment(meta.effective_speech_ms, meta.peak_speech_prob) {
                    eprintln!(
                        "stenel-mic: filtered transient noise segment {segment_id}: peak_prob={:.2}, eff_ms={}",
                        meta.peak_speech_prob, meta.effective_speech_ms
                    );
                    self.emit_queue.insert(
                        seg_seq,
                        FinalEmitSlot::Skipped {
                            segment_id,
                            had_non_empty_interim,
                        },
                    );
                    self.drain_ready_emit_queue().await;
                    return;
                }

                // Low-SNR isolated short English hallucination post-filter.
                if !local_draft.is_empty()
                    && is_low_snr_short_english_hallucination(
                        &local_draft,
                        meta.peak_speech_prob,
                        meta.effective_speech_ms,
                    )
                {
                    eprintln!(
                        "stenel-mic: dropped low-SNR short English local draft for {segment_id}: {:?} (peak_prob={:.2}, eff_ms={})",
                        local_draft, meta.peak_speech_prob, meta.effective_speech_ms
                    );
                    local_draft.clear();
                }

                if !local_draft.is_empty() {
                    {
                        let mut ctx = self.context_ring.lock().unwrap_or_else(|e| e.into_inner());
                        ctx.record_local_draft(&segment_id, &local_draft);
                    }
                    self.emit_queue.insert(
                        seg_seq,
                        FinalEmitSlot::ReadyLocal {
                            segment_id,
                            start_ms,
                            end_ms,
                            local_draft,
                            clean_pcm: trimmed_pcm,
                            local_ms,
                            meta,
                        },
                    );
                    self.drain_ready_emit_queue().await;
                } else if trimmed_pcm.len() >= MIN_FINAL_SAMPLES {
                    let branch_b_in_flight = self.in_flight_branch_b_meta.len();
                    let can_run_branch_b = !self.stage1_timed_out
                        && self.fg_cloud_refiner.is_some()
                        && !self.cloud_asr_paused.load(Ordering::Acquire)
                        && branch_b_in_flight < MAX_IN_FLIGHT_BRANCH_B_CLOUD;

                    if can_run_branch_b {
                        let context_bias = {
                            let ctx = self.context_ring.lock().unwrap_or_else(|e| e.into_inner());
                            ctx.format_high_precision_bias(&segment_id)
                        };
                        self.in_flight_branch_b_meta.insert(
                            seg_seq,
                            BranchBInFlight {
                                segment_id: segment_id.clone(),
                                had_non_empty_interim,
                                started_at: Instant::now(),
                            },
                        );
                        let refiner = self.fg_cloud_refiner.clone().unwrap();
                        let cancel = self.stage1_cancel.child_token();
                        // The 0.5 s hard-cut overlap is prepended for the CLOUD copy only.
                        let had_hard_cut_overlap = !meta.leading_overlap_pcm.is_empty();
                        let cloud_pcm = concat_overlap_pcm(&meta.leading_overlap_pcm, &trimmed_pcm);
                        let meta_for_task = SegmentVadMeta {
                            leading_overlap_pcm: Vec::new(),
                            peak_speech_prob: meta.peak_speech_prob,
                            effective_speech_ms: meta.effective_speech_ms,
                        };
                        self.branch_b_tasks.spawn(async move {
                            let started = Instant::now();
                            let outcome = refiner
                                .refine_pcm_for_segment(
                                    &segment_id,
                                    &cloud_pcm,
                                    &context_bias,
                                    &cancel,
                                )
                                .await;
                            let cloud_ms = started.elapsed().as_millis() as u64;
                            CloudTaskResult::BranchBFallback {
                                seg_seq,
                                segment_id,
                                start_ms,
                                end_ms,
                                had_non_empty_interim,
                                local_ms,
                                cloud_ms,
                                had_hard_cut_overlap,
                                meta: meta_for_task,
                                outcome,
                            }
                        });
                    } else {
                        self.emit_queue.insert(
                            seg_seq,
                            FinalEmitSlot::Skipped {
                                segment_id,
                                had_non_empty_interim,
                            },
                        );
                        self.drain_ready_emit_queue().await;
                    }
                } else {
                    self.emit_queue.insert(
                        seg_seq,
                        FinalEmitSlot::Skipped {
                            segment_id,
                            had_non_empty_interim,
                        },
                    );
                    self.drain_ready_emit_queue().await;
                }
            }
        }
    }

    async fn handle_cloud_task_result(&mut self, res: CloudTaskResult) {
        match res {
            CloudTaskResult::BranchBFallback {
                seg_seq,
                segment_id,
                start_ms,
                end_ms,
                had_non_empty_interim,
                local_ms,
                cloud_ms,
                had_hard_cut_overlap,
                meta,
                outcome,
            } => {
                self.in_flight_branch_b_meta.remove(&seg_seq);
                let mut final_slot: Option<FinalEmitSlot> = None;

                match outcome {
                    CloudRefineResult::Ok {
                        text,
                        payload_too_large_msg,
                        ..
                    } => {
                        if let Some(msg) = payload_too_large_msg {
                            self.emit_nonfatal_error(ERR_ASR_PAYLOAD_TOO_LARGE, msg)
                                .await;
                        }
                        let mut cloud_text = text.trim().to_owned();
                        let mut discard = false;

                        // 0.5 s hard-cut overlap suffix-prefix dedup against the previous segment.
                        if had_hard_cut_overlap
                            && !cloud_text.is_empty()
                            && let Some(prev) = lookup_preceding_committed_text(
                                &self.last_committed_text_by_seq,
                                &self.context_ring,
                                seg_seq,
                                &segment_id,
                            )
                        {
                            match dedup_hard_cut_overlap(
                                &prev,
                                &cloud_text,
                                meta.effective_speech_ms,
                            ) {
                                HardCutDedupResult::DiscardPureOverlapTail => discard = true,
                                HardCutDedupResult::Keep(deduped) => cloud_text = deduped,
                            }
                        }

                        if discard {
                            eprintln!(
                                "stenel-mic: branch-B segment {segment_id} contained only the 0.5 s hard-cut overlap tail; dropped"
                            );
                        } else if !cloud_text.is_empty() {
                            {
                                let mut ctx =
                                    self.context_ring.lock().unwrap_or_else(|e| e.into_inner());
                                ctx.record_cloud_asr(&segment_id, &cloud_text);
                            }
                            record_committed_text(
                                &self.last_committed_text_by_seq,
                                seg_seq,
                                &cloud_text,
                            );
                            final_slot = Some(FinalEmitSlot::ReadyCloudFallback {
                                segment_id: segment_id.clone(),
                                start_ms,
                                end_ms,
                                cloud_text,
                                local_ms,
                                cloud_ms,
                            });
                        }
                    }
                    CloudRefineResult::FatalConfig { code, message } => {
                        self.emit_asr_paused(code, message).await;
                    }
                    CloudRefineResult::Fallback { reason } => {
                        eprintln!(
                            "stenel-mic: branch-B cloud fallback failed for {segment_id}: {reason}"
                        );
                    }
                    CloudRefineResult::Cancelled => {}
                }

                match final_slot {
                    Some(slot) => {
                        if seg_seq < self.next_emit_seq {
                            // Late Branch-B completion after the 1,500 ms anti-HOL unblock:
                            // emit immediately out-of-band.
                            self.emit_late_branch_b_slot(slot).await;
                        } else {
                            self.emit_queue.insert(seg_seq, slot);
                        }
                    }
                    None => {
                        if seg_seq >= self.next_emit_seq {
                            self.emit_queue.insert(
                                seg_seq,
                                FinalEmitSlot::Skipped {
                                    segment_id,
                                    had_non_empty_interim,
                                },
                            );
                        }
                    }
                }
                self.drain_ready_emit_queue().await;
            }
            CloudTaskResult::BranchARefine {
                seg_seq,
                segment_id,
                local_draft,
                local_ms,
                cloud_ms,
                had_hard_cut_overlap,
                meta,
                outcome,
            } => {
                self.in_flight_bg_cloud = self.in_flight_bg_cloud.saturating_sub(1);
                self.in_flight_refine_meta.remove(&seg_seq);

                let mut cloud_text: Option<String> = match outcome {
                    CloudRefineResult::Ok {
                        text,
                        payload_too_large_msg,
                        ..
                    } => {
                        if let Some(msg) = payload_too_large_msg {
                            self.emit_nonfatal_error(ERR_ASR_PAYLOAD_TOO_LARGE, msg)
                                .await;
                        }
                        let trimmed = text.trim().to_owned();
                        (!trimmed.is_empty()).then_some(trimmed)
                    }
                    CloudRefineResult::FatalConfig { code, message } => {
                        self.emit_asr_paused(code, message).await;
                        None
                    }
                    CloudRefineResult::Fallback { reason } => {
                        eprintln!(
                            "stenel-mic: background cloud refinement fallback for {segment_id}: {reason}"
                        );
                        None
                    }
                    CloudRefineResult::Cancelled => None,
                };

                // 0.5 s hard-cut overlap suffix-prefix dedup (cloud copy only).
                if had_hard_cut_overlap
                    && let Some(ref ct) = cloud_text
                    && let Some(prev) = lookup_preceding_committed_text(
                        &self.last_committed_text_by_seq,
                        &self.context_ring,
                        seg_seq,
                        &segment_id,
                    )
                {
                    match dedup_hard_cut_overlap(&prev, ct, meta.effective_speech_ms) {
                        HardCutDedupResult::DiscardPureOverlapTail => {
                            eprintln!(
                                "stenel-mic: segment {segment_id} cloud ASR returned only the 0.5 s hard-cut overlap tail; dropping the line"
                            );
                            let _ = self
                                .outbound_tx
                                .send(ServerEvent::Correction {
                                    session_id: self.session_id.clone(),
                                    segment_id: segment_id.clone(),
                                    revision: 101,
                                    base_text: local_draft,
                                    corrected_text: String::new(),
                                    changed: true,
                                    drop: true,
                                })
                                .await;
                            log_segment_perf(
                                &self.session_id,
                                &segment_id,
                                local_ms,
                                cloud_ms,
                                0,
                                true,
                            );
                            return;
                        }
                        HardCutDedupResult::Keep(deduped) => cloud_text = Some(deduped),
                    }
                }

                let has_cloud_refinement = cloud_text.is_some();
                if let Some(ref ct) = cloud_text {
                    {
                        let mut ctx =
                            self.context_ring.lock().unwrap_or_else(|e| e.into_inner());
                        ctx.record_cloud_asr(&segment_id, ct);
                    }
                    record_committed_text(&self.last_committed_text_by_seq, seg_seq, ct);
                }

                // ---- Stage 1: cloud ASR result -> rev=101 (immediate Emacs writeback) ----
                let stage1_text = cloud_text.unwrap_or_else(|| local_draft.clone());
                let stage1_changed = stage1_text.trim() != local_draft.trim();
                let _ = self
                    .outbound_tx
                    .send(ServerEvent::Correction {
                        session_id: self.session_id.clone(),
                        segment_id: segment_id.clone(),
                        revision: 101,
                        base_text: local_draft,
                        corrected_text: stage1_text.clone(),
                        changed: stage1_changed,
                        drop: false,
                    })
                    .await;

                // ---- Stage 2: enqueue D4 micro-batch correction (rev=102) ----
                if self.corrector_handle.is_some()
                    && !self.corrector_paused.load(Ordering::Acquire)
                {
                    self.ready_for_corrector.insert(
                        seg_seq,
                        PendingCorrectorDispatch {
                            segment_id,
                            base_text: stage1_text.clone(),
                            source_text: stage1_text,
                            has_cloud_refinement,
                            local_ms,
                            cloud_ms,
                            ready_at: Instant::now(),
                        },
                    );
                    self.flush_ready_for_corrector(false).await;
                } else {
                    log_segment_perf(
                        &self.session_id,
                        &segment_id,
                        local_ms,
                        cloud_ms,
                        0,
                        stage1_changed,
                    );
                }
            }
        }
    }

    /// Emit a late Branch-B slot (its segment dropped out of the ordered emit cursor after the
    /// 1,500 ms anti-HOL unblock).
    async fn emit_late_branch_b_slot(&mut self, slot: FinalEmitSlot) {
        let FinalEmitSlot::ReadyCloudFallback {
            segment_id,
            start_ms,
            end_ms,
            cloud_text,
            local_ms,
            cloud_ms,
            ..
        } = slot
        else {
            return;
        };
        let will_correct = self.corrector_handle.is_some()
            && !self.corrector_paused.load(Ordering::Acquire);
        let _ = self
            .outbound_tx
            .send(ServerEvent::UtteranceFinal {
                session_id: self.session_id.clone(),
                segment_id: segment_id.clone(),
                revision: 100,
                text: cloud_text.clone(),
                will_correct,
                start_ms: Some(start_ms),
                end_ms: Some(end_ms),
            })
            .await;
        if will_correct {
            self.dispatch_to_corrector_or_fallback(
                segment_id,
                cloud_text.clone(),
                cloud_text,
                true,
                local_ms,
                cloud_ms,
            )
            .await;
        } else {
            log_segment_perf(&self.session_id, &segment_id, local_ms, cloud_ms, 0, false);
        }
    }

    async fn flush_ready_for_corrector(&mut self, force_all: bool) {
        let min_in_flight = if force_all {
            None
        } else {
            self.in_flight_refine_meta.keys().next().copied()
        };
        let now = Instant::now();
        let ready_keys: Vec<u64> = self
            .ready_for_corrector
            .iter()
            .filter_map(|(&seq, item)| {
                let no_earlier_in_flight = min_in_flight.is_none_or(|min_seq| seq < min_seq);
                let window_expired =
                    now.duration_since(item.ready_at) >= BG_CORRECTOR_REORDER_WINDOW;
                if force_all || no_earlier_in_flight || window_expired {
                    Some(seq)
                } else {
                    None
                }
            })
            .collect();

        for seq in ready_keys {
            if let Some(item) = self.ready_for_corrector.remove(&seq) {
                self.dispatch_to_corrector_or_fallback(
                    item.segment_id,
                    item.base_text,
                    item.source_text,
                    item.has_cloud_refinement,
                    item.local_ms,
                    item.cloud_ms,
                )
                .await;
            }
        }
    }

    async fn drain_ready_emit_queue(&mut self) {
        while let Some(slot) = self.emit_queue.remove(&self.next_emit_seq) {
            let seg_seq = self.next_emit_seq;
            match slot {
                FinalEmitSlot::ReadyLocal {
                    segment_id,
                    start_ms,
                    end_ms,
                    local_draft,
                    clean_pcm,
                    local_ms,
                    meta,
                } => {
                    let cloud_eligible = !self.stage1_timed_out
                        && !self.cloud_asr_paused.load(Ordering::Acquire)
                        && clean_pcm.len() >= MIN_FINAL_SAMPLES;

                    let reserved_bg_permit = if cloud_eligible {
                        if let Some(ref tx) = self.bg_job_tx {
                            match tx.clone().try_reserve_owned() {
                                Ok(permit) => Some(permit),
                                Err(_) => None,
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    let will_run_cloud = reserved_bg_permit.is_some();
                    let will_run_corr = self.corrector_handle.is_some()
                        && !self.corrector_paused.load(Ordering::Acquire);
                    let will_correct = will_run_cloud || will_run_corr;

                    let _ = self
                        .outbound_tx
                        .send(ServerEvent::UtteranceFinal {
                            session_id: self.session_id.clone(),
                            segment_id: segment_id.clone(),
                            revision: 100,
                            text: local_draft.clone(),
                            will_correct,
                            start_ms: Some(start_ms),
                            end_ms: Some(end_ms),
                        })
                        .await;

                    if let Some(permit) = reserved_bg_permit {
                        self.in_flight_bg_cloud += 1;
                        self.in_flight_refine_meta.insert(
                            seg_seq,
                            (segment_id.clone(), local_draft.clone(), local_ms),
                        );
                        let SegmentVadMeta {
                            leading_overlap_pcm,
                            peak_speech_prob,
                            effective_speech_ms,
                        } = meta;
                        permit.send(BgCloudJob {
                            seg_seq,
                            segment_id,
                            local_draft,
                            clean_pcm,
                            hard_cut_overlap_pcm: leading_overlap_pcm,
                            local_ms,
                            meta: SegmentVadMeta {
                                leading_overlap_pcm: Vec::new(),
                                peak_speech_prob,
                                effective_speech_ms,
                            },
                        });
                    } else if will_correct {
                        self.ready_for_corrector.insert(
                            seg_seq,
                            PendingCorrectorDispatch {
                                segment_id,
                                base_text: local_draft.clone(),
                                source_text: local_draft,
                                has_cloud_refinement: false,
                                local_ms,
                                cloud_ms: 0,
                                ready_at: Instant::now(),
                            },
                        );
                        self.flush_ready_for_corrector(false).await;
                    } else {
                        log_segment_perf(&self.session_id, &segment_id, local_ms, 0, 0, false);
                    }
                }
                FinalEmitSlot::ReadyCloudFallback {
                    segment_id,
                    start_ms,
                    end_ms,
                    cloud_text,
                    local_ms,
                    cloud_ms,
                    ..
                } => {
                    let will_correct = self.corrector_handle.is_some()
                        && !self.corrector_paused.load(Ordering::Acquire);

                    let _ = self
                        .outbound_tx
                        .send(ServerEvent::UtteranceFinal {
                            session_id: self.session_id.clone(),
                            segment_id: segment_id.clone(),
                            revision: 100,
                            text: cloud_text.clone(),
                            will_correct,
                            start_ms: Some(start_ms),
                            end_ms: Some(end_ms),
                        })
                        .await;

                    if will_correct {
                        self.ready_for_corrector.insert(
                            seg_seq,
                            PendingCorrectorDispatch {
                                segment_id,
                                base_text: cloud_text.clone(),
                                source_text: cloud_text,
                                has_cloud_refinement: true,
                                local_ms,
                                cloud_ms,
                                ready_at: Instant::now(),
                            },
                        );
                        self.flush_ready_for_corrector(false).await;
                    } else {
                        log_segment_perf(&self.session_id, &segment_id, local_ms, cloud_ms, 0, false);
                    }
                }
                FinalEmitSlot::Skipped {
                    segment_id,
                    had_non_empty_interim,
                } => {
                    if had_non_empty_interim {
                        let _ = self
                            .outbound_tx
                            .send(ServerEvent::Interim {
                                session_id: self.session_id.clone(),
                                segment_id,
                                revision: 0,
                                text: String::new(),
                            })
                            .await;
                    }
                }
            }
            self.next_emit_seq += 1;
        }

        if let Some((sup_seq, sup_seg_id, sup_text)) = self.suppressed_active_interim.take() {
            if sup_seq == self.next_emit_seq {
                self.emitted_interims.insert(sup_seq);
                let _ = self
                    .outbound_tx
                    .send(ServerEvent::Interim {
                        session_id: self.session_id.clone(),
                        segment_id: sup_seg_id,
                        revision: 0,
                        text: sup_text,
                    })
                    .await;
            } else if sup_seq > self.next_emit_seq {
                self.suppressed_active_interim = Some((sup_seq, sup_seg_id, sup_text));
            }
        }
    }

    async fn dispatch_to_corrector_or_fallback(
        &self,
        segment_id: String,
        base_text: String,
        source_text: String,
        has_cloud_refinement: bool,
        local_ms: u64,
        cloud_ms: u64,
    ) {
        let enqueued = if let Some(ref handle) = self.corrector_handle
            && !self.corrector_paused.load(Ordering::Acquire)
        {
            {
                let mut tracker = self.perf_tracker.lock().unwrap_or_else(|e| e.into_inner());
                tracker.mark_corr_enqueued(&segment_id, local_ms, cloud_ms);
            }
            let ok = handle.try_enqueue_hybrid(
                segment_id.clone(),
                base_text.clone(),
                source_text.clone(),
                has_cloud_refinement,
            );
            if !ok {
                let mut tracker = self.perf_tracker.lock().unwrap_or_else(|e| e.into_inner());
                tracker.cancel_corr_enqueued(&segment_id);
            }
            ok
        } else {
            false
        };

        if !enqueued
            && let CorrectorEvent::Correction {
                segment_id,
                revision,
                base_text,
                corrected_text,
                changed,
                drop: _,
            } = build_source_fallback_correction(
                segment_id,
                base_text,
                source_text,
                has_cloud_refinement,
            )
        {
            log_segment_perf(
                &self.session_id,
                &segment_id,
                local_ms,
                cloud_ms,
                0,
                changed,
            );
            let _ = self
                .outbound_tx
                .send(ServerEvent::Correction {
                    session_id: self.session_id.clone(),
                    segment_id,
                    revision: revision.max(102),
                    base_text,
                    corrected_text,
                    changed,
                    drop: false,
                })
                .await;
        }
    }
}

// ============================================================================
// Public Mic Session Handle (Driven by Unified Single-Loop CoreEngine)
// ============================================================================

enum SessionAsrRuntime {
    Hybrid {
        local_cancel: LocalAsrSessionCancel,
        coordinator_task: JoinHandle<()>,
    },
    CloudOnly {
        asr_task: JoinHandle<()>,
        asr_forwarder_task: JoinHandle<()>,
        asr_ctx_tx: mpsc::Sender<AsrContextUpdate>,
    },
}

/// Parameters required to start a Mic session from `CoreEngine`.
pub struct MicStartParams {
    pub session_id: String,
    pub client_id: u64,
    pub asr_model: String,
    pub corrector_model: Option<String>,
    pub initial_context: Vec<ContextEntry>,
    pub credentials: ResolvedCredentials,
    pub vad_model_path: PathBuf,
    pub silero_model: CompiledSileroModel,
    /// Optional `gtcrn_simple.onnx` sidechain path (Silero-only role; ASR still gets sonora audio).
    pub gtcrn_model_path: Option<PathBuf>,
    /// Optional `smart-turn-v3.2-cpu.onnx` semantic end-of-turn model path.
    pub smart_turn_model_path: Option<PathBuf>,
    pub paraformer_dir: Option<PathBuf>,
    pub local_asr: Option<Arc<LocalAsrManager>>,
    pub audio_config: AudioConfig,
    pub ingress: Arc<AudioIngress>,
    pub consumers: AudioConsumers,
    pub outbound_tx: mpsc::Sender<ServerEvent>,
    pub internal_tx: mpsc::UnboundedSender<MicInternalNotice>,
    pub tcc_mic: TccMicState,
    pub tcc_tap: TccTapState,
    /// Optional ASR language hint (`"zh"` Mandarin-first, `None` = gateway auto-LID).
    pub asr_language: Option<String>,
    /// Unified hotword glossary (file + inline) shared by ASR bias and the LLM corrector.
    pub hotwords: Vec<String>,
    /// Resolved ASR backend label reported in `status.asr_backend` (`"mlx"` / `"cloud"` /
    /// `"local_only"`); downgraded to `"local_only"` automatically when offline.
    pub asr_backend_label: String,
}

/// Active running mic session owned by `CoreEngine`.
pub struct MicRunningSession {
    pub session_id: String,
    pub client_id: u64,
    pub is_hybrid_mode: bool,
    pub offline_local_only: bool,
    pub corrector_state: CorrectorState,
    /// `"mlx"` / `"cloud"` / `"local_only"` — echoed in every subsequent `Status` event so the
    /// Emacs mode line can render `[MIC·MLX]` immediately.
    pub asr_backend_label: String,
    session_cancel: CancellationToken,
    stage1_cancel: CancellationToken,
    corr_cancel: CancellationToken,
    ingress: Arc<AudioIngress>,
    dsp_start_snap: AudioMetricsSnapshot,
    dsp_handle: DspThreadHandle,
    vad_handle: VadThreadHandle,
    vad_bridge_task: JoinHandle<()>,
    asr_runtime: SessionAsrRuntime,
    warmup_tasks: Vec<JoinHandle<()>>,
    context_ring: Arc<Mutex<ContextRingBuffer>>,
    corrector_handle: Option<CorrectorHandle>,
    corr_task: Option<JoinHandle<()>>,
    corr_forwarder_task: Option<JoinHandle<()>>,
}

/// Draining mic session whose two-stage drain task is polled directly inside `CoreEngine`'s
/// single `tokio::select!` loop (so zero `IpcInbound` frames are ever swallowed, ADV-01).
pub struct MicDrainingSession {
    pub session_id: String,
    pub client_id: u64,
    pub is_hybrid_mode: bool,
    pub offline_local_only: bool,
    pub corrector_state: CorrectorState,
    pub asr_backend_label: String,
    pub session_cancel: CancellationToken,
    pub context_ring: Arc<Mutex<ContextRingBuffer>>,
    pub emit_stopped_on_done: bool,
    pub drain_handle: JoinHandle<MicDrainOutcome>,
}

/// Returned when a Mic session finishes draining or aborting, reclaiming `AudioConsumers`.
pub struct MicDrainOutcome {
    pub consumers: AudioConsumers,
    pub session_id: String,
}

/// Returned if `start_mic_session` fails before launching, always returning `AudioConsumers`.
pub struct MicStartFailure {
    pub consumers: AudioConsumers,
}

impl MicRunningSession {
    pub fn apply_context_snapshot(&self, entries: Vec<ContextEntry>) {
        if let SessionAsrRuntime::CloudOnly { ref asr_ctx_tx, .. } = self.asr_runtime {
            let _ = asr_ctx_tx.try_send(build_asr_context_update(&entries));
        }
        let converted = convert_context_entries(&entries, self.is_hybrid_mode);
        let mut ctx = self.context_ring.lock().unwrap_or_else(|e| e.into_inner());
        ctx.merge_snapshot(converted);
    }

    pub fn into_graceful_drain(
        self,
        stage1_timeout: Duration,
        stage2_timeout: Duration,
        emit_stopped_on_done: bool,
    ) -> MicDrainingSession {
        let session_id = self.session_id.clone();
        let client_id = self.client_id;
        let is_hybrid_mode = self.is_hybrid_mode;
        let offline_local_only = self.offline_local_only;
        let corrector_state = self.corrector_state;
        let asr_backend_label = self.asr_backend_label.clone();
        let session_cancel = self.session_cancel.clone();
        let context_ring = Arc::clone(&self.context_ring);
        let drain_handle = tokio::spawn(run_graceful_drain(self, stage1_timeout, stage2_timeout));

        MicDrainingSession {
            session_id,
            client_id,
            is_hybrid_mode,
            offline_local_only,
            corrector_state,
            asr_backend_label,
            session_cancel,
            context_ring,
            emit_stopped_on_done,
            drain_handle,
        }
    }

    pub async fn abort_immediately(self) -> MicDrainOutcome {
        run_immediate_abort(self).await
    }
}

impl MicDrainingSession {
    pub fn apply_context_snapshot(&self, entries: Vec<ContextEntry>) {
        let converted = convert_context_entries(&entries, self.is_hybrid_mode);
        let mut ctx = self.context_ring.lock().unwrap_or_else(|e| e.into_inner());
        ctx.merge_snapshot(converted);
    }
}

/// Start a Mic (`v1`) session. Always emits initial `Status(Recording)` (or `Error` + `Status(Stopped)`
/// on failure) and never drops `AudioConsumers`.
pub async fn start_mic_session(
    params: MicStartParams,
) -> Result<MicRunningSession, MicStartFailure> {
    let MicStartParams {
        session_id,
        client_id,
        asr_model,
        corrector_model,
        initial_context,
        credentials,
        vad_model_path,
        silero_model,
        gtcrn_model_path,
        smart_turn_model_path,
        paraformer_dir,
        local_asr,
        audio_config,
        ingress,
        mut consumers,
        outbound_tx,
        internal_tx,
        tcc_mic,
        tcc_tap,
        asr_language,
        hotwords,
        asr_backend_label,
    } = params;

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
    let mut local_unavailable_msg: Option<String> = None;
    let mut use_hybrid = false;

    if let Some(ref mgr) = local_asr {
        match mgr.validate_model_files_for(paraformer_dir.as_deref()) {
            Ok(_) => {
                use_hybrid = true;
            }
            Err(err) => {
                let cur_gen = mgr.current_generation();
                if cur_gen > 0 {
                    mgr.unload_if_idle(cur_gen);
                }
                local_unavailable_msg = Some(format!(
                    "本地流式 Paraformer 模型未就绪，已自动降级为纯云端优化模式 ({err})"
                ));
            }
        }
    }

    // If credentials are missing AND local Paraformer is unavailable, cannot transcribe.
    if offline_local_only && !use_hybrid {
        let _ = outbound_tx
            .send(ServerEvent::Error {
                session_id: Some(session_id.clone()),
                code: error_code::MODELS_MISSING.to_owned(),
                fatal: true,
                message: "未检测到云端 API 凭据且本地 Paraformer 模型不可用，无法启动会议转写"
                    .to_owned(),
            })
            .await;
        let _ = outbound_tx
            .send(
                ServerEvent::mic_status(
                    session_id,
                    SessionState::Stopped,
                    false,
                    tcc_mic,
                    tcc_tap,
                    CorrectorState::Disabled,
                    true,
                )
                .with_asr_backend(Some(asr_backend_label.clone())),
            )
            .await;
        return Err(MicStartFailure { consumers });
    }

    let corr_model_clean = corrector_model
        .map(|m| m.trim().to_owned())
        .filter(|m| !m.is_empty());

    let asr_cooldown_until_ms = Arc::new(AtomicU64::new(0));
    let corrector_cooldown_until_ms = Arc::new(AtomicU64::new(0));
    let cloud_asr_paused = Arc::new(AtomicBool::new(offline_local_only));
    let corrector_paused = Arc::new(AtomicBool::new(offline_local_only));
    let max_utterance_ms = Arc::new(AtomicU64::new(vad::DEFAULT_MAX_UTTERANCE_MS));
    let perf_tracker = Arc::new(Mutex::new(SegmentPerfTracker::default()));

    let session_cancel = CancellationToken::new();
    let stage1_cancel = session_cancel.child_token();
    let corr_cancel = session_cancel.child_token();

    let context_ring = Arc::new(Mutex::new(ContextRingBuffer::new(convert_context_entries(
        &initial_context,
        use_hybrid,
    ))));

    let mut cloud_refiner: Option<CloudAsrRefiner> = None;
    let mut cloud_only_actor: Option<AsrActor> = None;
    let mut cloud_refiner_init_warn: Option<String> = None;

    if use_hybrid {
        if let Some(ref api_key) = credentials.asr_api_key {
            match CloudAsrRefiner::new(
                AsrSessionConfig {
                    base_url: credentials.asr_base_url.clone(),
                    api_key: api_key.clone(),
                    model: asr_model.clone(),
                    language: asr_language.clone(),
                    hotwords: hotwords.clone(),
                },
                Arc::clone(&asr_cooldown_until_ms),
                Arc::clone(&max_utterance_ms),
                Arc::clone(&cloud_asr_paused),
            ) {
                Ok(refiner) => cloud_refiner = Some(refiner),
                Err(err) => {
                    cloud_asr_paused.store(true, Ordering::Release);
                    cloud_refiner_init_warn = Some(format!(
                        "初始化后台云端精修客户端失败，本会话仅使用本地实时转写: {err}"
                    ));
                }
            }
        }
    } else {
        let api_key = credentials
            .asr_api_key
            .clone()
            .expect("cloud-only requires API key");
        match AsrActor::new(
            AsrSessionConfig {
                base_url: credentials.asr_base_url.clone(),
                api_key,
                model: asr_model.clone(),
                language: asr_language.clone(),
                hotwords: hotwords.clone(),
            },
            Arc::clone(&asr_cooldown_until_ms),
        ) {
            Ok(a) => cloud_only_actor = Some(a),
            Err(err) => {
                let _ = outbound_tx
                    .send(ServerEvent::Error {
                        session_id: Some(session_id.clone()),
                        code: error_code::INTERNAL_ERROR.to_owned(),
                        fatal: true,
                        message: format!("初始化 ASR 客户端失败: {err}"),
                    })
                    .await;
                let _ = outbound_tx
                    .send(
                        ServerEvent::mic_status(
                            session_id,
                            SessionState::Stopped,
                            false,
                            tcc_mic,
                            tcc_tap,
                            CorrectorState::Disabled,
                            offline_local_only,
                        )
                        .with_asr_backend(Some(asr_backend_label.clone())),
                    )
                    .await;
                return Err(MicStartFailure { consumers });
            }
        }
    }

    let last_committed_text: SharedCommittedText = Arc::new(Mutex::new(BTreeMap::new()));
    let vad_meta: SharedVadMeta = Arc::new(Mutex::new(HashMap::new()));

    let mut corrector_init_warn: Option<String> = None;
    let (corrector_state, corr_handle, corr_task, corr_forwarder_task) =
        if !offline_local_only
            && let (Some(model), Some(corr_key)) =
                (corr_model_clean, credentials.correction_api_key.clone())
        {
            match CorrectorActor::with_shared_context(
                CorrectorConfig {
                    api_base: credentials.correction_api_base.clone(),
                    api_key: corr_key,
                    model,
                    hotwords: hotwords.clone(),
                },
                Arc::clone(&context_ring),
                Arc::clone(&corrector_cooldown_until_ms),
                Arc::clone(&corrector_paused),
            ) {
                Ok((actor, handle)) => {
                    let (corr_event_tx, mut corr_event_rx) =
                        mpsc::channel::<CorrectorEvent>(128);
                    let corr_task = tokio::spawn(actor.run(corr_event_tx, corr_cancel.clone()));
                    let out_tx = outbound_tx.clone();
                    let int_tx = internal_tx.clone();
                    let sid = session_id.clone();
                    let perf_c = Arc::clone(&perf_tracker);
                    let committed_c = Arc::clone(&last_committed_text);
                    let fwd_task = tokio::spawn(async move {
                        while let Some(ev) = corr_event_rx.recv().await {
                            match ev {
                                CorrectorEvent::Correction {
                                    segment_id,
                                    revision,
                                    base_text,
                                    corrected_text,
                                    changed,
                                    drop,
                                } => {
                                    let (local_ms, cloud_ms, corr_ms) = {
                                        let mut tracker =
                                            perf_c.lock().unwrap_or_else(|e| e.into_inner());
                                        tracker.take_corr_timing(&segment_id)
                                    };
                                    log_segment_perf(
                                        &sid,
                                        &segment_id,
                                        local_ms,
                                        cloud_ms,
                                        corr_ms,
                                        changed,
                                    );
                                    // Stage-2 writeback always lands at rev >= 102 so Emacs
                                    // cleanly releases the `seg-ov` overlay opened by rev=101.
                                    let out_revision = revision.max(102);
                                    if !drop
                                        && !corrected_text.trim().is_empty()
                                        && let Some(seq) = parse_segment_seq(&segment_id)
                                    {
                                        record_committed_text(
                                            &committed_c,
                                            seq,
                                            &corrected_text,
                                        );
                                    }
                                    let _ = out_tx
                                        .send(ServerEvent::Correction {
                                            session_id: sid.clone(),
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
                                    let _ = int_tx.send(MicInternalNotice::CorrectorHealth {
                                        session_id: sid.clone(),
                                        health,
                                    });
                                }
                                CorrectorEvent::Error {
                                    code,
                                    fatal,
                                    message,
                                } => {
                                    let _ = out_tx
                                        .send(ServerEvent::Error {
                                            session_id: Some(sid.clone()),
                                            code,
                                            fatal,
                                            message,
                                        })
                                        .await;
                                }
                            }
                        }
                    });
                    (
                        CorrectorState::Ready,
                        Some(handle),
                        Some(corr_task),
                        Some(fwd_task),
                    )
                }
                Err(err) => {
                    eprintln!("stenel-mic: corrector init failed (degraded): {err}");
                    corrector_paused.store(true, Ordering::Release);
                    corrector_init_warn =
                        Some(format!("初始化纠错客户端失败，本会话仅执行转写: {err}"));
                    (CorrectorState::Degraded, None, None, None)
                }
            }
        } else {
            (CorrectorState::Disabled, None, None, None)
        };

    consumers.drain_stale();
    let (clean_tx, clean_rx) =
        std::sync::mpsc::sync_channel::<CleanAudioFrame>(audio_config.clean_channel_capacity);
    let (vad_tx, mut vad_rx) = mpsc::channel::<VadEvent>(256);

    let dsp_handle = match DspThreadHandle::spawn(consumers, clean_tx, audio_config.clone()) {
        Ok(h) => h,
        Err(err) => {
            corr_cancel.cancel();
            if let Some(h) = corr_handle {
                h.close();
            }
            if let Some(t) = corr_task {
                let _ = t.await;
            }
            if let Some(t) = corr_forwarder_task {
                let _ = t.await;
            }
            let _ = outbound_tx
                .send(ServerEvent::Error {
                    session_id: Some(session_id.clone()),
                    code: error_code::INTERNAL_ERROR.to_owned(),
                    fatal: true,
                    message: format!("启动音频 DSP 线程失败: {err}"),
                })
                .await;
            // Re-create dummy consumers is impossible here since spawn failed taking ownership,
            // wait: DspThreadHandle::spawn only returns Err if thread::Builder::spawn failed before moving.
            panic!("failed to spawn mic DSP OS thread: {err}");
        }
    };

    let dsp_start_snap = dsp_handle.metrics_snapshot();

    let mut vad_config = VadConfig::new(&vad_model_path);
    vad_config.gtcrn_model_path = gtcrn_model_path;
    vad_config.smart_turn_model_path = smart_turn_model_path;

    let vad_handle = match VadThreadHandle::spawn_with_model(
        silero_model,
        vad_config,
        clean_rx,
        vad_tx,
        Arc::clone(&max_utterance_ms),
    ) {
        Ok(h) => h,
        Err(err) => {
            let reclaimed = tokio::task::spawn_blocking(move || dsp_handle.stop_and_reclaim())
                .await
                .expect("dsp stop panicked");
            corr_cancel.cancel();
            if let Some(h) = corr_handle {
                h.close();
            }
            if let Some(t) = corr_task {
                let _ = t.await;
            }
            if let Some(t) = corr_forwarder_task {
                let _ = t.await;
            }
            let _ = outbound_tx
                .send(ServerEvent::Error {
                    session_id: Some(session_id.clone()),
                    code: error_code::INTERNAL_ERROR.to_owned(),
                    fatal: true,
                    message: format!("启动 VAD 线程失败: {err}"),
                })
                .await;
            return Err(MicStartFailure {
                consumers: reclaimed,
            });
        }
    };

    let mut local_session_opt = None;
    if use_hybrid {
        let start_res = local_asr
            .as_ref()
            .expect("use_hybrid implies local_asr is Some")
            .start_session_with_params(LocalAsrSessionParams::mic(paraformer_dir));
        match start_res {
            Ok(sess) => {
                local_session_opt = Some(sess);
            }
            Err(err) => {
                use_hybrid = false;
                local_unavailable_msg = Some(format!(
                    "本地流式 Paraformer 模型未就绪，已自动降级为纯云端优化模式 ({err})"
                ));
                if let Some(ref api_key) = credentials.asr_api_key {
                    match AsrActor::new(
                        AsrSessionConfig {
                            base_url: credentials.asr_base_url.clone(),
                            api_key: api_key.clone(),
                            model: asr_model.clone(),
                            language: asr_language.clone(),
                            hotwords: hotwords.clone(),
                        },
                        Arc::clone(&asr_cooldown_until_ms),
                    ) {
                        Ok(a) => cloud_only_actor = Some(a),
                        Err(asr_err) => {
                            drop(vad_rx);
                            let reclaimed = tokio::task::spawn_blocking(move || {
                                let c = dsp_handle.stop_and_reclaim();
                                let _ = vad_handle.join();
                                c
                            })
                            .await
                            .expect("audio/vad cleanup panicked");
                            corr_cancel.cancel();
                            if let Some(h) = corr_handle {
                                h.close();
                            }
                            if let Some(t) = corr_task {
                                let _ = t.await;
                            }
                            if let Some(t) = corr_forwarder_task {
                                let _ = t.await;
                            }
                            let _ = outbound_tx
                                .send(ServerEvent::Error {
                                    session_id: Some(session_id.clone()),
                                    code: error_code::INTERNAL_ERROR.to_owned(),
                                    fatal: true,
                                    message: format!("初始化 ASR 客户端失败: {asr_err}"),
                                })
                                .await;
                            return Err(MicStartFailure {
                                consumers: reclaimed,
                            });
                        }
                    }
                } else {
                    drop(vad_rx);
                    let reclaimed = tokio::task::spawn_blocking(move || {
                        let c = dsp_handle.stop_and_reclaim();
                        let _ = vad_handle.join();
                        c
                    })
                    .await
                    .expect("audio/vad cleanup panicked");
                    corr_cancel.cancel();
                    if let Some(h) = corr_handle {
                        h.close();
                    }
                    if let Some(t) = corr_task {
                        let _ = t.await;
                    }
                    if let Some(t) = corr_forwarder_task {
                        let _ = t.await;
                    }
                    let _ = outbound_tx
                        .send(ServerEvent::Error {
                            session_id: Some(session_id.clone()),
                            code: error_code::MODELS_MISSING.to_owned(),
                            fatal: true,
                            message: "本地 Paraformer 模型不可用且未配置云端 API 凭据".to_owned(),
                        })
                        .await;
                    let _ = outbound_tx
                        .send(
                            ServerEvent::mic_status(
                                session_id,
                                SessionState::Stopped,
                                false,
                                tcc_mic,
                                tcc_tap,
                                CorrectorState::Disabled,
                                true,
                            )
                            .with_asr_backend(Some(asr_backend_label.clone())),
                        )
                        .await;
                    return Err(MicStartFailure {
                        consumers: reclaimed,
                    });
                }
            }
        }
    }

    let mut warmup_tasks: Vec<JoinHandle<()>> = Vec::new();
    if let Some(ref h) = corr_handle {
        warmup_tasks.push(h.spawn_warmup(session_cancel.child_token()));
    }

    let (vad_bridge_task, asr_runtime) = if let Some(local_session) = local_session_opt {
        if let Some(ref refiner) = cloud_refiner {
            warmup_tasks.push(refiner.spawn_warmup(session_cancel.child_token()));
        }
        let (local_input_tx, local_event_rx, local_cancel) = local_session.into_parts();

        let bridge_cancel = session_cancel.clone();
        let bridge_perf = Arc::clone(&perf_tracker);
        let bridge_meta = Arc::clone(&vad_meta);
        let bridge_out_tx = outbound_tx.clone();
        let bridge_sid = session_id.clone();
        let vad_bridge_task = tokio::spawn(async move {
            let mut next_seg_seq: u64 = 1;
            let mut active_seg_seq: Option<u64> = None;
            let mut next_leading_overlap: Vec<i16> = Vec::new();
            let mut local_tx = Some(local_input_tx);
            loop {
                tokio::select! {
                    biased;
                    _ = bridge_cancel.cancelled() => break,
                    maybe_ev = vad_rx.recv() => {
                        let Some(ev) = maybe_ev else { break };
                        let input = match ev {
                            VadEvent::SpeechStart { start_ms } => {
                                let seg_seq = next_seg_seq;
                                next_seg_seq += 1;
                                active_seg_seq = Some(seg_seq);
                                let segment_id = format!("seg-{seg_seq:06}");
                                {
                                    let mut guard = bridge_meta
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    guard.insert(
                                        seg_seq,
                                        SegmentVadMeta {
                                            leading_overlap_pcm: std::mem::take(
                                                &mut next_leading_overlap,
                                            ),
                                            peak_speech_prob: 0.0,
                                            effective_speech_ms: 0,
                                        },
                                    );
                                }
                                LocalAsrInput::SpeechStart {
                                    seg_seq,
                                    segment_id,
                                    start_ms,
                                }
                            }
                            VadEvent::AudioChunk { pcm_s16le, .. } => {
                                LocalAsrInput::AudioChunk { pcm_s16le }
                            }
                            VadEvent::SilenceHold { active } => {
                                LocalAsrInput::SetSilenceHold(active)
                            }
                            VadEvent::SilenceReset { .. } => {
                                next_leading_overlap.clear();
                                LocalAsrInput::SilenceMaintenance
                            }
                            VadEvent::Diagnostic { code, message } => {
                                let _ = bridge_out_tx
                                    .send(ServerEvent::Error {
                                        session_id: Some(bridge_sid.clone()),
                                        code,
                                        fatal: false,
                                        message,
                                    })
                                    .await;
                                continue;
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
                                if let Some(seq) = active_seg_seq.take() {
                                    let mut tracker = bridge_perf
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    tracker.mark_speech_end(seq);
                                    drop(tracker);
                                    let mut guard = bridge_meta
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    let meta = guard.entry(seq).or_default();
                                    meta.peak_speech_prob = peak_speech_prob;
                                    meta.effective_speech_ms = effective_speech_ms;
                                }
                                if reason == SpeechEndReason::HardCapValley
                                    && !hard_cut_overlap_pcm.is_empty()
                                {
                                    // Prepended to the immediately following segment's CLOUD copy.
                                    next_leading_overlap = hard_cut_overlap_pcm;
                                } else {
                                    next_leading_overlap.clear();
                                }
                                LocalAsrInput::SpeechEnd {
                                    end_ms,
                                    trim_tail_samples,
                                    split_tail_samples,
                                }
                            }
                        };
                        if let Some(ref tx) = local_tx
                            && tx.send(input).await.is_err()
                        {
                            local_tx = None;
                        }
                    }
                }
            }
        });

        let coordinator = HybridCoordinator::with_perf_tracker(
            session_id.clone(),
            outbound_tx.clone(),
            cloud_refiner,
            Arc::clone(&cloud_asr_paused),
            corr_handle.clone(),
            Arc::clone(&corrector_paused),
            Arc::clone(&context_ring),
            Arc::clone(&perf_tracker),
            local_event_rx,
            Arc::clone(&vad_meta),
            Arc::clone(&last_committed_text),
            stage1_cancel.clone(),
            session_cancel.clone(),
        );
        let coordinator_task = tokio::spawn(coordinator.run());

        (
            vad_bridge_task,
            SessionAsrRuntime::Hybrid {
                local_cancel,
                coordinator_task,
            },
        )
    } else {
        let asr_actor = cloud_only_actor.expect("cloud_only_actor must be constructed");
        warmup_tasks.push(asr_actor.spawn_warmup(session_cancel.child_token()));

        let (asr_input_tx, asr_input_rx) = mpsc::channel::<AsrInput>(256);
        let (asr_ctx_tx, asr_ctx_rx) = mpsc::channel::<AsrContextUpdate>(16);
        let (asr_event_tx, mut asr_event_rx) = mpsc::channel::<AsrEvent>(128);

        if !initial_context.is_empty() {
            let _ = asr_ctx_tx.try_send(build_asr_context_update(&initial_context));
        }

        let bridge_cancel = session_cancel.clone();
        let bridge_out_tx = outbound_tx.clone();
        let bridge_sid = session_id.clone();
        let vad_bridge_task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = bridge_cancel.cancelled() => break,
                    maybe_ev = vad_rx.recv() => {
                        let Some(ev) = maybe_ev else { break };
                        let input = match ev {
                            VadEvent::SpeechStart { start_ms } => AsrInput::SpeechStart { start_ms },
                            VadEvent::AudioChunk { pcm_s16le, ts_ms } => {
                                AsrInput::AudioChunk { pcm_s16le, ts_ms }
                            }
                            // Cloud-only mode has no streaming local recognizer: the silence hold
                            // and silence-reset maintenance hooks are pure no-ops here.
                            VadEvent::SilenceHold { .. } | VadEvent::SilenceReset { .. } => {
                                continue;
                            }
                            VadEvent::Diagnostic { code, message } => {
                                let _ = bridge_out_tx
                                    .send(ServerEvent::Error {
                                        session_id: Some(bridge_sid.clone()),
                                        code,
                                        fatal: false,
                                        message,
                                    })
                                    .await;
                                continue;
                            }
                            VadEvent::SpeechEnd {
                                end_ms,
                                reason: _,
                                trim_tail_samples,
                                split_tail_samples,
                                ..
                            } => AsrInput::SpeechEnd {
                                end_ms,
                                trim_tail_samples,
                                split_tail_samples,
                            },
                        };
                        if asr_input_tx.send(input).await.is_err() {
                            break;
                        }
                    }
                }
            }
        });

        let asr_task = tokio::spawn(asr_actor.run(
            asr_input_rx,
            asr_ctx_rx,
            asr_event_tx,
            stage1_cancel.clone(),
        ));

        let asr_fwd_out_tx = outbound_tx.clone();
        let asr_fwd_int_tx = internal_tx.clone();
        let asr_fwd_sid = session_id.clone();
        let asr_fwd_corr = corr_handle.clone();
        let asr_fwd_paused = Arc::clone(&corrector_paused);
        let asr_fwd_cap = Arc::clone(&max_utterance_ms);
        let asr_fwd_ctx = Arc::clone(&context_ring);

        let asr_forwarder_task = tokio::spawn(async move {
            while let Some(ev) = asr_event_rx.recv().await {
                match ev {
                    AsrEvent::Interim {
                        segment_id,
                        revision,
                        text,
                    } => {
                        let _ = asr_fwd_out_tx
                            .send(ServerEvent::Interim {
                                session_id: asr_fwd_sid.clone(),
                                segment_id,
                                revision,
                                text,
                            })
                            .await;
                    }
                    AsrEvent::UtteranceFinal {
                        segment_id,
                        revision,
                        text,
                        start_ms,
                        end_ms,
                    } => {
                        {
                            let mut ctx = asr_fwd_ctx.lock().unwrap_or_else(|e| e.into_inner());
                            ctx.record_cloud_asr(&segment_id, &text);
                        }

                        let will_correct = asr_fwd_corr.is_some()
                            && !asr_fwd_paused.load(Ordering::Acquire);

                        let _ = asr_fwd_out_tx
                            .send(ServerEvent::UtteranceFinal {
                                session_id: asr_fwd_sid.clone(),
                                segment_id: segment_id.clone(),
                                revision,
                                text: text.clone(),
                                will_correct,
                                start_ms: Some(start_ms),
                                end_ms: Some(end_ms),
                            })
                            .await;

                        if will_correct
                            && let Some(ref handle) = asr_fwd_corr
                            && !handle.try_enqueue(AsrEvent::UtteranceFinal {
                                segment_id: segment_id.clone(),
                                revision,
                                text: text.clone(),
                                start_ms,
                                end_ms,
                            })
                        {
                            let _ = asr_fwd_out_tx
                                .send(ServerEvent::Correction {
                                    session_id: asr_fwd_sid.clone(),
                                    segment_id,
                                    revision: 101,
                                    corrected_text: text.clone(),
                                    base_text: text,
                                    changed: false,
                                    drop: false,
                                })
                                .await;
                        }
                    }
                    AsrEvent::UpdateHardCapMs(new_cap_ms) => {
                        asr_fwd_cap.store(
                            new_cap_ms.max(vad::MIN_MAX_UTTERANCE_MS),
                            Ordering::Release,
                        );
                    }
                    AsrEvent::Error {
                        code,
                        fatal,
                        message,
                    } => {
                        let _ = asr_fwd_out_tx
                            .send(ServerEvent::Error {
                                session_id: Some(asr_fwd_sid.clone()),
                                code,
                                fatal,
                                message,
                            })
                            .await;
                        if fatal {
                            let _ = asr_fwd_int_tx.send(MicInternalNotice::AsrFatal {
                                session_id: asr_fwd_sid.clone(),
                            });
                        }
                    }
                }
            }
        });

        (
            vad_bridge_task,
            SessionAsrRuntime::CloudOnly {
                asr_task,
                asr_forwarder_task,
                asr_ctx_tx,
            },
        )
    };

    // Publish Status(Recording) before enabling ingress.
    let _ = outbound_tx
        .send(
            ServerEvent::mic_status(
                session_id.clone(),
                SessionState::Recording,
                true,
                tcc_mic,
                TccTapState::Active,
                corrector_state,
                offline_local_only,
            )
            .with_asr_backend(Some(asr_backend_label.clone())),
        )
        .await;

    if let Some(msg) = local_unavailable_msg {
        let _ = outbound_tx
            .send(ServerEvent::Error {
                session_id: Some(session_id.clone()),
                code: error_code::LOCAL_ASR_UNAVAILABLE.to_owned(),
                fatal: false,
                message: msg,
            })
            .await;
    }
    if offline_local_only {
        let _ = outbound_tx
            .send(ServerEvent::Error {
                session_id: Some(session_id.clone()),
                code: error_code::OFFLINE_DEGRADED.to_owned(),
                fatal: false,
                message: "未检测到云端 API 凭据，已切换至纯本地离线 Paraformer 模式".to_owned(),
            })
            .await;
    }
    if let Some(msg) = cloud_refiner_init_warn {
        let _ = outbound_tx
            .send(ServerEvent::Error {
                session_id: Some(session_id.clone()),
                code: error_code::ASR_REQUEST_FAILED.to_owned(),
                fatal: false,
                message: msg,
            })
            .await;
    }
    if let Some(msg) = corrector_init_warn {
        let _ = outbound_tx
            .send(ServerEvent::Error {
                session_id: Some(session_id.clone()),
                code: error_code::CORRECTOR_UNREACHABLE.to_owned(),
                fatal: false,
                message: msg,
            })
            .await;
    }

    ingress.set_capturing(true);

    Ok(MicRunningSession {
        session_id,
        client_id,
        is_hybrid_mode: use_hybrid,
        offline_local_only,
        corrector_state,
        asr_backend_label,
        session_cancel,
        stage1_cancel,
        corr_cancel,
        ingress,
        dsp_start_snap,
        dsp_handle,
        vad_handle,
        vad_bridge_task,
        asr_runtime,
        warmup_tasks,
        context_ring,
        corrector_handle: corr_handle,
        corr_task,
        corr_forwarder_task,
    })
}

async fn run_immediate_abort(active: MicRunningSession) -> MicDrainOutcome {
    if let SessionAsrRuntime::Hybrid {
        ref local_cancel, ..
    } = active.asr_runtime
    {
        local_cancel.abort();
    }
    active.session_cancel.cancel();
    active.stage1_cancel.cancel();
    active.corr_cancel.cancel();
    if let Some(ref h) = active.corrector_handle {
        h.close();
    }

    let _ = active.vad_bridge_task.await;

    let dsp_handle = active.dsp_handle;
    let vad_handle = active.vad_handle;
    let ingress = active.ingress;
    let dsp_start_snap = active.dsp_start_snap;
    let sid_log = active.session_id.clone();
    let consumers = tokio::task::spawn_blocking(move || {
        let c = dsp_handle.stop_and_reclaim();
        let _ = vad_handle.join();
        let end_snap = ingress.metrics().snapshot();
        eprintln!(
            "stenel-mic: session={sid_log} dsp_metrics(stop=immediate_abort) {} fault_delta={}",
            end_snap.format_summary(),
            end_snap.has_fault_delta(&dsp_start_snap)
        );
        c
    })
    .await
    .expect("mic audio/vad immediate abort task panicked");

    match active.asr_runtime {
        SessionAsrRuntime::Hybrid {
            coordinator_task, ..
        } => {
            let _ = coordinator_task.await;
        }
        SessionAsrRuntime::CloudOnly {
            asr_task,
            asr_forwarder_task,
            ..
        } => {
            let _ = asr_task.await;
            let _ = asr_forwarder_task.await;
        }
    }

    if let Some(t) = active.corr_task {
        let _ = t.await;
    }
    if let Some(t) = active.corr_forwarder_task {
        let _ = t.await;
    }
    for wt in active.warmup_tasks {
        let _ = wt.await;
    }

    MicDrainOutcome {
        consumers,
        session_id: active.session_id,
    }
}

async fn run_graceful_drain(
    active: MicRunningSession,
    stage1_timeout: Duration,
    stage2_timeout: Duration,
) -> MicDrainOutcome {
    let session_id = active.session_id;
    let session_cancel = active.session_cancel;
    let stage1_cancel = active.stage1_cancel;
    let corr_cancel = active.corr_cancel;
    let ingress = active.ingress;
    let dsp_start_snap = active.dsp_start_snap;
    let dsp_handle = active.dsp_handle;
    let vad_handle = active.vad_handle;
    let mut vad_bridge_task = Some(active.vad_bridge_task);
    let asr_runtime = active.asr_runtime;
    let warmup_tasks = active.warmup_tasks;
    let corr_handle = active.corrector_handle;
    let corr_task = active.corr_task;
    let corr_forwarder_task = active.corr_forwarder_task;

    let sid_log = session_id.clone();
    let mut blocking_join = tokio::task::spawn_blocking(move || {
        let consumers = dsp_handle.drain_and_reclaim();
        let vad_res = vad_handle.join();
        let end_snap = ingress.metrics().snapshot();
        eprintln!(
            "stenel-mic: session={sid_log} dsp_metrics(stop=graceful_drain) {} fault_delta={}",
            end_snap.format_summary(),
            end_snap.has_fault_delta(&dsp_start_snap)
        );
        (consumers, vad_res)
    });

    let mut aborted_early = false;
    let (consumers, vad_res) = tokio::select! {
        res = &mut blocking_join => res.expect("mic audio/vad graceful drain panicked"),
        _ = session_cancel.cancelled() => {
            aborted_early = true;
            if let SessionAsrRuntime::Hybrid { ref local_cancel, .. } = asr_runtime {
                local_cancel.abort();
            }
            if let Some(t) = vad_bridge_task.take() {
                let _ = t.await;
            }
            blocking_join.await.expect("mic audio/vad graceful drain panicked")
        }
    };

    if let Err(err) = vad_res {
        eprintln!("stenel-mic: vad error during drain: {err}");
    }

    if aborted_early {
        stage1_cancel.cancel();
        corr_cancel.cancel();
        if let Some(h) = corr_handle {
            h.close();
        }
        match asr_runtime {
            SessionAsrRuntime::Hybrid {
                local_cancel,
                coordinator_task,
            } => {
                local_cancel.abort();
                let _ = coordinator_task.await;
            }
            SessionAsrRuntime::CloudOnly {
                asr_task,
                asr_forwarder_task,
                ..
            } => {
                let _ = asr_task.await;
                let _ = asr_forwarder_task.await;
            }
        }
        if let Some(t) = corr_task {
            let _ = t.await;
        }
        if let Some(t) = corr_forwarder_task {
            let _ = t.await;
        }
        for wt in warmup_tasks {
            let _ = wt.await;
        }
        return MicDrainOutcome {
            consumers,
            session_id,
        };
    }

    if let Some(t) = vad_bridge_task.take() {
        let _ = t.await;
    }

    match asr_runtime {
        SessionAsrRuntime::Hybrid {
            local_cancel,
            coordinator_task,
        } => {
            if session_cancel.is_cancelled() {
                local_cancel.abort();
                stage1_cancel.cancel();
                let _ = coordinator_task.await;
            } else {
                let mut stage1 = Box::pin(async {
                    let _ = coordinator_task.await;
                });
                let stage1_res = tokio::select! {
                    biased;
                    _ = session_cancel.cancelled() => Err(true),
                    _ = &mut stage1 => Ok(()),
                    _ = tokio::time::sleep(stage1_timeout) => Err(false),
                };
                if let Err(force_aborted) = stage1_res {
                    stage1_cancel.cancel();
                    if force_aborted {
                        local_cancel.abort();
                    }
                    stage1.await;
                    if !force_aborted {
                        local_cancel.abort();
                    }
                }
            }
        }
        SessionAsrRuntime::CloudOnly {
            asr_task,
            asr_forwarder_task,
            ..
        } => {
            if session_cancel.is_cancelled() {
                stage1_cancel.cancel();
                let _ = asr_task.await;
                let _ = asr_forwarder_task.await;
            } else {
                let mut stage1 = Box::pin(async {
                    let _ = asr_task.await;
                    let _ = asr_forwarder_task.await;
                });
                let stage1_ok = tokio::select! {
                    biased;
                    _ = session_cancel.cancelled() => false,
                    _ = &mut stage1 => true,
                    _ = tokio::time::sleep(stage1_timeout) => false,
                };
                if !stage1_ok {
                    stage1_cancel.cancel();
                    stage1.await;
                }
            }
        }
    }

    if let Some(h) = corr_handle {
        h.close();
    }
    if let (Some(corr_task), Some(corr_forwarder_task)) = (corr_task, corr_forwarder_task) {
        if session_cancel.is_cancelled() {
            corr_cancel.cancel();
            let _ = corr_task.await;
            let _ = corr_forwarder_task.await;
        } else {
            let mut stage2 = Box::pin(async {
                let _ = corr_task.await;
                let _ = corr_forwarder_task.await;
            });
            let stage2_ok = tokio::select! {
                biased;
                _ = session_cancel.cancelled() => false,
                _ = &mut stage2 => true,
                _ = tokio::time::sleep(stage2_timeout) => false,
            };
            if !stage2_ok {
                corr_cancel.cancel();
                stage2.await;
            }
        }
    }

    session_cancel.cancel();
    for wt in warmup_tasks {
        let _ = wt.await;
    }

    MicDrainOutcome {
        consumers,
        session_id,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_coordinator() -> (HybridCoordinator, mpsc::Receiver<ServerEvent>) {
        let (out_tx, out_rx) = mpsc::channel(128);
        let (_local_tx, local_rx) = mpsc::channel(64);
        let coord = HybridCoordinator::with_perf_tracker(
            "s-test".to_owned(),
            out_tx,
            None,
            Arc::new(AtomicBool::new(false)),
            None,
            Arc::new(AtomicBool::new(false)),
            Arc::new(Mutex::new(ContextRingBuffer::new(Vec::new()))),
            Arc::new(Mutex::new(SegmentPerfTracker::default())),
            local_rx,
            Arc::new(Mutex::new(HashMap::new())),
            Arc::new(Mutex::new(BTreeMap::new())),
            CancellationToken::new(),
            CancellationToken::new(),
        );
        (coord, out_rx)
    }

    fn branch_a(
        seg_seq: u64,
        local_draft: &str,
        cloud_text: &str,
        had_hard_cut_overlap: bool,
        meta: SegmentVadMeta,
    ) -> CloudTaskResult {
        CloudTaskResult::BranchARefine {
            seg_seq,
            segment_id: format!("seg-{seg_seq:06}"),
            local_draft: local_draft.to_owned(),
            local_ms: 10,
            cloud_ms: 20,
            had_hard_cut_overlap,
            meta,
            outcome: CloudRefineResult::Ok {
                text: cloud_text.to_owned(),
                payload_too_large_msg: None,
                new_hard_cap_ms: None,
            },
        }
    }

    fn drain_events(rx: &mut mpsc::Receiver<ServerEvent>) -> Vec<ServerEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            out.push(ev);
        }
        out
    }

    #[test]
    fn low_snr_short_english_hallucination_matrix() {
        // Filtered: isolated short ASCII words at low SNR / short duration.
        for text in ["and", "but you a", "the", "okay.", "you know", "  And  "] {
            assert!(
                is_low_snr_short_english_hallucination(text, 0.55, 900),
                "{text:?} must be filtered at peak 0.55"
            );
            assert!(
                is_low_snr_short_english_hallucination(text, 0.95, 400),
                "{text:?} must be filtered at 400 ms"
            );
        }

        // Preserved: normal Chinese / Cantonese, 4+ word English, high-confidence longer English.
        assert!(!is_low_snr_short_english_hallucination("今天开会", 0.40, 400));
        assert!(!is_low_snr_short_english_hallucination("我哋而家開始", 0.35, 300));
        assert!(!is_low_snr_short_english_hallucination(
            "we should ship this tomorrow",
            0.40,
            400
        ));
        assert!(!is_low_snr_short_english_hallucination("and", 0.95, 1_200));
        assert!(!is_low_snr_short_english_hallucination("the", 0.75, 900));
        assert!(!is_low_snr_short_english_hallucination("   ", 0.10, 100));
        assert!(!is_low_snr_short_english_hallucination("中文 mixed 词", 0.10, 100));
    }

    #[tokio::test]
    async fn progressive_two_step_writeback_emits_rev101_then_rev102() {
        let (mut coord, mut out_rx) = test_coordinator();

        coord
            .handle_cloud_task_result(branch_a(
                1,
                "你好世界",
                "你好，世界。",
                false,
                SegmentVadMeta::default(),
            ))
            .await;

        let events = drain_events(&mut out_rx);
        assert_eq!(events.len(), 1, "stage 1 must emit exactly one event: {events:?}");
        match &events[0] {
            ServerEvent::Correction {
                revision,
                base_text,
                corrected_text,
                changed,
                drop,
                ..
            } => {
                assert_eq!(*revision, 101, "cloud ASR must land at rev=101");
                assert_eq!(base_text, "你好世界");
                assert_eq!(corrected_text, "你好，世界。");
                assert!(*changed);
                assert!(!*drop);
            }
            other => panic!("expected rev=101 Correction, got {other:?}"),
        }

        // Stage 2 (corrector unavailable -> deterministic source fallback) must be rev >= 102 so
        // Emacs cleanly releases the `seg-ov` overlay opened by rev=101.
        coord
            .dispatch_to_corrector_or_fallback(
                "seg-000001".to_owned(),
                "你好，世界。".to_owned(),
                "你好，世界。".to_owned(),
                true,
                10,
                20,
            )
            .await;
        let events = drain_events(&mut out_rx);
        assert_eq!(events.len(), 1, "stage 2 must emit exactly one event: {events:?}");
        match &events[0] {
            ServerEvent::Correction {
                revision,
                base_text,
                corrected_text,
                changed,
                ..
            } => {
                assert_eq!(*revision, 102, "stage 2 must land at rev >= 102");
                assert_eq!(base_text, "你好，世界。");
                assert_eq!(corrected_text, "你好，世界。");
                assert!(!*changed);
            }
            other => panic!("expected rev=102 Correction, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn hard_cut_overlap_pure_tail_drops_line_and_prefix_overlap_is_trimmed() {
        let (mut coord, mut out_rx) = test_coordinator();

        // Segment 1 establishes the committed preceding text.
        coord
            .handle_cloud_task_result(branch_a(
                1,
                "今天我们讨论架构设计方案",
                "今天我们讨论架构设计方案",
                false,
                SegmentVadMeta::default(),
            ))
            .await;
        let first = drain_events(&mut out_rx);
        assert_eq!(first.len(), 1);

        // Segment 2: cloud ASR returned ONLY the 0.5 s hard-cut overlap tail -> drop the line.
        coord
            .handle_cloud_task_result(branch_a(
                2,
                "架构设计方案",
                "架构设计方案",
                true,
                SegmentVadMeta {
                    leading_overlap_pcm: vec![0i16; 8_000],
                    peak_speech_prob: 0.9,
                    effective_speech_ms: 400,
                },
            ))
            .await;
        let events = drain_events(&mut out_rx);
        assert_eq!(events.len(), 1, "pure overlap tail must emit one drop: {events:?}");
        match &events[0] {
            ServerEvent::Correction {
                revision,
                base_text,
                corrected_text,
                changed,
                drop,
                ..
            } => {
                assert_eq!(*revision, 101);
                assert_eq!(base_text, "架构设计方案");
                assert_eq!(corrected_text, "");
                assert!(*changed);
                assert!(*drop, "a pure overlap tail must drop the line");
            }
            other => panic!("expected drop correction, got {other:?}"),
        }

        // Segment 3: partial overlap -> dedup trims the repeated prefix and keeps the new words.
        coord
            .handle_cloud_task_result(branch_a(
                3,
                "架构设计方案非常重要",
                "架构设计方案非常重要",
                true,
                SegmentVadMeta {
                    leading_overlap_pcm: vec![0i16; 8_000],
                    peak_speech_prob: 0.9,
                    effective_speech_ms: 2_000,
                },
            ))
            .await;
        let events = drain_events(&mut out_rx);
        match &events[0] {
            ServerEvent::Correction {
                revision,
                corrected_text,
                changed,
                ..
            } => {
                assert_eq!(*revision, 101);
                assert_eq!(corrected_text, "非常重要", "suffix-prefix overlap must be trimmed");
                assert!(*changed);
            }
            other => panic!("expected rev=101 Correction, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn transient_noise_and_low_snr_drafts_never_reach_emacs() {
        let (mut coord, mut out_rx) = test_coordinator();
        let vad_meta = Arc::clone(&coord.vad_meta);

        // seg-000001: transient noise (96 ms, peak 0.20) -> Skipped, zero outbound events.
        vad_meta.lock().unwrap().insert(
            1,
            SegmentVadMeta {
                leading_overlap_pcm: Vec::new(),
                peak_speech_prob: 0.20,
                effective_speech_ms: 96,
            },
        );
        coord
            .handle_local_event(LocalAsrEvent::Final {
                seg_seq: 1,
                segment_id: "seg-000001".into(),
                start_ms: 0,
                end_ms: 96,
                local_text: "and".into(),
                trimmed_pcm: vec![0i16; MIN_FINAL_SAMPLES],
            })
            .await;
        assert!(
            drain_events(&mut out_rx).is_empty(),
            "transient noise must never write to Emacs"
        );

        // seg-000002: low-SNR short English draft ("but you a") -> draft cleared -> Skipped.
        vad_meta.lock().unwrap().insert(
            2,
            SegmentVadMeta {
                leading_overlap_pcm: Vec::new(),
                peak_speech_prob: 0.55,
                effective_speech_ms: 900,
            },
        );
        coord
            .handle_local_event(LocalAsrEvent::Final {
                seg_seq: 2,
                segment_id: "seg-000002".into(),
                start_ms: 200,
                end_ms: 1_100,
                local_text: "but you a".into(),
                trimmed_pcm: vec![0i16; MIN_FINAL_SAMPLES],
            })
            .await;
        assert!(
            drain_events(&mut out_rx).is_empty(),
            "low-SNR short English hallucination must never reach Emacs"
        );

        // seg-000003: high-confidence longer English draft ("and") -> kept as-is.
        vad_meta.lock().unwrap().insert(
            3,
            SegmentVadMeta {
                leading_overlap_pcm: Vec::new(),
                peak_speech_prob: 0.95,
                effective_speech_ms: 1_200,
            },
        );
        coord
            .handle_local_event(LocalAsrEvent::Final {
                seg_seq: 3,
                segment_id: "seg-000003".into(),
                start_ms: 1_200,
                end_ms: 2_400,
                local_text: "and".into(),
                trimmed_pcm: vec![0i16; MIN_FINAL_SAMPLES],
            })
            .await;
        let events = drain_events(&mut out_rx);
        assert_eq!(events.len(), 1, "high-confidence draft must be emitted: {events:?}");
        match &events[0] {
            ServerEvent::UtteranceFinal {
                revision, text, ..
            } => {
                assert_eq!(*revision, 100);
                assert_eq!(text, "and");
            }
            other => panic!("expected UtteranceFinal, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn global_fatal_config_emits_asr_paused_non_fatal() {
        let (mut coord, mut out_rx) = test_coordinator();
        coord
            .handle_cloud_task_result(CloudTaskResult::BranchARefine {
                seg_seq: 1,
                segment_id: "seg-000001".into(),
                local_draft: "本地草稿".into(),
                local_ms: 5,
                cloud_ms: 6,
                had_hard_cut_overlap: false,
                meta: SegmentVadMeta::default(),
                outcome: CloudRefineResult::FatalConfig {
                    code: error_code::ASR_AUTH_FAILED,
                    message: "invalid api key".into(),
                },
            })
            .await;

        let events = drain_events(&mut out_rx);
        match &events[0] {
            ServerEvent::Error {
                code,
                fatal,
                message,
                session_id,
            } => {
                assert_eq!(code, error_code::ASR_PAUSED, "must surface asr_paused");
                assert!(!*fatal, "asr_paused must stay non-fatal");
                assert!(message.contains("云端 ASR 已暂停"), "message={message}");
                assert!(message.contains(error_code::ASR_AUTH_FAILED));
                assert_eq!(session_id.as_deref(), Some("s-test"));
            }
            other => panic!("expected asr_paused Error, got {other:?}"),
        }
        // The local draft still lands as rev=101 so Emacs is never left with an overlay.
        assert!(events.iter().any(|e| matches!(
            e,
            ServerEvent::Correction {
                revision: 101,
                base_text,
                corrected_text,
                changed: false,
                ..
            } if base_text == "本地草稿" && corrected_text == "本地草稿"
        )));
    }

    #[tokio::test]
    async fn branch_b_1500ms_anti_hol_cap_unblocks_later_segments() {
        let (mut coord, mut out_rx) = test_coordinator();
        coord.next_emit_seq = 1;

        // No later segment queued -> no deadline.
        coord.in_flight_branch_b_meta.insert(
            1,
            BranchBInFlight {
                segment_id: "seg-000001".into(),
                had_non_empty_interim: false,
                started_at: Instant::now(),
            },
        );
        assert!(coord.next_branch_b_hol_deadline().is_none());

        // A later segment queued behind the stalled Branch B -> the deadline arms at +1,500 ms.
        coord.emit_queue.insert(
            2,
            FinalEmitSlot::Skipped {
                segment_id: "seg-000002".into(),
                had_non_empty_interim: false,
            },
        );
        let deadline = coord
            .next_branch_b_hol_deadline()
            .expect("HOL deadline must arm");
        assert!(
            deadline.duration_since(Instant::now()) <= BRANCH_B_HOL_CAP,
            "anti-HOL deadline must arm at started_at + 1,500 ms"
        );
        assert_eq!(BRANCH_B_HOL_CAP, Duration::from_millis(1_500));

        coord.unblock_stalled_branch_b();
        assert_eq!(coord.next_emit_seq, 2, "emit cursor must advance past the stall");
        coord.drain_ready_emit_queue().await;

        // The stalled Branch B finishing later with non-empty text still emits out-of-band.
        coord
            .handle_cloud_task_result(CloudTaskResult::BranchBFallback {
                seg_seq: 1,
                segment_id: "seg-000001".into(),
                start_ms: 0,
                end_ms: 1_000,
                had_non_empty_interim: false,
                local_ms: 10,
                cloud_ms: 1_600,
                had_hard_cut_overlap: false,
                meta: SegmentVadMeta::default(),
                outcome: CloudRefineResult::Ok {
                    text: "迟到的云端结果".into(),
                    payload_too_large_msg: None,
                    new_hard_cap_ms: None,
                },
            })
            .await;
        let events = drain_events(&mut out_rx);
        assert!(
            events.iter().any(|e| matches!(
                e,
                ServerEvent::UtteranceFinal {
                    revision: 100,
                    text,
                    segment_id,
                    ..
                } if text == "迟到的云端结果" && segment_id == "seg-000001"
            )),
            "late Branch-B completion must still be emitted: {events:?}"
        );
    }
}
