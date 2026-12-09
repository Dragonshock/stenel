//! D4: Direct HTTP/1.1 video-domain subtitle LLM corrector (`deepseek-v4.1-flash-1017`).
//!
//! Only internal dependency: `crate::asr` (`AsrEvent` value type and direct HTTP/1.1 client,
//! connection warmup, and error-formatting helpers).
//!
//! Key guarantees:
//! - Byte-constant prefix-cache-friendly [`VIDEO_SYSTEM_PROMPT`] placed in `messages[0]`
//!   (video subtitle fidelity, deliberate repetition preservation, bidirectional Cantonese/Mandarin
//!   preservation, 1–3 char short-line protection, controlled BGM/outro watermark hallucination
//!   marking, zero cross-language translation).
//! - Fast `5 s` per-attempt timeout + `1` cancellable transient retry (`50 ms` backoff),
//!   `Semaphore(4)` concurrency, bounded queue (`24`, overflow logs & evicts oldest with source
//!   fallback), multi-parameter thinking disable (`thinking`, `enable_thinking`, `reasoning_effort`)
//!   + `max_tokens: 256` with session-cached adaptive HTTP 400 fallback, HTTP `401/402/403/404`
//!   session circuit-breaker, and dedicated D4 429 cooldown atomic.
//! - Upgraded 3 deterministic post-guardrails strictly validating `source_text -> llm_corrected`:
//!   1. Strict single-utterance `segment_id` bijection + controlled watermark hallucination discard
//!      gate (closed-set watermark template, outro cliché + acoustic/dual-pass divergence, or
//!      autoregressive repetition loop compression ratio > 2.4; bare empty string still rejected).
//!   2. Video-calibrated anti-expansion (tightened `orig + 1.0` for `1–3` unit short lines) and
//!      anti-truncation (full Unicode `is_alphabetic`/`is_numeric` + `+2.0` weight compensation per
//!      newly restored Latin technical term).
//!   3. Context-aware bidirectional Cantonese <-> Mandarin guardrail (omitting cross-register
//!      `返`/`係`/`講`/`讲` from the unconditional single-char blacklist; allowing Cantonese
//!      homophone repair when `orig` or recent `readonly_context` is Cantonese).
//! - Hard-capped `ContextRingBuffer` (`CONTEXT_RING_CAPACITY = 32`) with `LocalDraft < Asr < Corrected`
//!   non-downgrading provenance and strict `LocalDraft` isolation.
//! - Stage-2 cancellation harvests completed outcomes from the result channel and flushes all
//!   `dropped`, `in_flight_meta`, and `pending` items so already-completed cloud ASR refinements
//!   are never lost.
//! - When `correction_model` is `None`, callers omit `CorrectorActor` and seamlessly deliver
//!   single-step cloud ASR refinement via [`build_source_fallback_correction`].

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::{Notify, Semaphore, mpsc};
use tokio_util::sync::CancellationToken;

use super::asr::{
    AsrEvent, build_direct_http1_client, format_reqwest_error, warm_http_connection,
};

/// Default video-domain subtitle correction model identifier.
pub const DEFAULT_CORRECTION_MODEL: &str = "deepseek-v4.1-flash-1017";

/// Default gateway API base URL.
pub const DEFAULT_CORRECTION_API_BASE: &str = "https://ai.ctaigw.cn";

/// Bounded pending single-utterance queue capacity (overflow logs and evicts oldest with
/// unified source fallback so cloud refinements are preserved).
pub const CORRECTOR_QUEUE_CAPACITY: usize = 24;

/// Maximum concurrent in-flight single-utterance correction HTTP requests (`Semaphore(4)`).
pub const CORRECTOR_MAX_CONCURRENCY: usize = 4;

/// Single-attempt correction HTTP timeout (8 s; paired with 1 fast transient retry <= ~16.5 s).
pub const CORRECTOR_TIMEOUT: Duration = Duration::from_secs(8);

/// Alias for [`CORRECTOR_TIMEOUT`].
pub const CORRECTOR_PER_ATTEMPT_TIMEOUT: Duration = CORRECTOR_TIMEOUT;

/// Maximum utterances grouped into a single cross-sentence correction micro-batch.
pub const CORRECTOR_BATCH_MAX_ITEMS: usize = 4;

/// Maximum time the first queued utterance waits for additional siblings before flushing a batch (2.5 s).
pub const CORRECTOR_BATCH_MAX_WAIT: Duration = Duration::from_millis(2_500);

/// Maximum completion tokens requested per cross-sentence micro-batch correction.
pub const CORRECTOR_MAX_TOKENS: u32 = 512;

/// Fast retry count on transient timeout / connection reset / 5xx to bypass hung upstream nodes.
const CORRECTOR_MAX_TRANSIENT_RETRIES: usize = 1;

/// Short cancellable backoff before fast transient retry (50 ms).
const CORRECTOR_RETRY_BACKOFF: Duration = Duration::from_millis(50);

/// Default D4 corrector 429 cooldown duration when `Retry-After` is absent (4 s).
/// Isolated from D3-Cloud ASR's cooldown atomic so DeepSeek 429s never trip cloud ASR.
pub const DEFAULT_RATE_LIMIT_COOLDOWN_MS: u64 = 4_000;

/// Maximum number of strictly preceding high-precision context entries sent per request.
pub const MAX_READONLY_CONTEXT_ENTRIES: usize = 5;

/// Hard capacity cap for `ContextRingBuffer` (`recent_history`), keeping 2-hour memory <= 16 KB.
pub const CONTEXT_RING_CAPACITY: usize = 32;

/// Maximum characters emitted by [`ContextRingBuffer::format_high_precision_bias`].
pub const MAX_HIGH_PRECISION_BIAS_CHARS: usize = 300;

/// Minimum acoustic speech probability below which an outro cliché is corroborated as BGM hallucination.
pub const WATERMARK_LOW_SPEECH_PROB_THRESHOLD: f32 = 0.72;

/// Minimum normalized character count for autoregressive repetition loop detection.
pub const REPETITION_LOOP_MIN_CHARS: usize = 18;

/// LZSS compression ratio threshold for autoregressive BGM repetition loop detection.
pub const REPETITION_LOOP_RATIO_THRESHOLD: f64 = 2.4;

/// Standardized corrector error code constants.
pub const ERR_CORRECTOR_UNREACHABLE: &str = "corrector_unreachable";
pub const ERR_CORRECTOR_AUTH_FAILED: &str = "corrector_auth_failed";
pub const ERR_CORRECTOR_MODEL_MISSING: &str = "corrector_model_missing";
pub const ERR_CORRECTOR_BAD_REQUEST: &str = "corrector_bad_request";

/// Prefix-cache-friendly video-domain subtitle correction system prompt (byte-constant across
/// the entire session to align with DeepSeek 64-token prefix cache blocks).
pub const VIDEO_SYSTEM_PROMPT: &str = r#"你是实时视频字幕跨句批纠错助手，处理中粤英混排视频台词。输入包含只读前文 [CONTEXT] 与待纠错句 [TARGET]（每行格式 [seg-XXXXXX] 原文）。你必须严格遵守以下 6 条规则：

1. 积极修正同音错字、工业/编程英文专词与标点：
   - 结合 [CONTEXT] 与 [TARGET] 跨句前后语义，积极修正明显的声学同音错字与被音译/拆碎的中英文专业术语（如「prc」→「PLC」、「分析电」→「分析电路」、「测链」→「侧链」、「正能量」→「帧能量」、「保续」→「保序」），并补全或修正标点符号与英文大小写（中英文间保留空格）；
   - 严禁跨语种翻译（绝不将英文翻译为中文或将中文翻译为英文），不增补原话未提及的新信息，不反转否定极性，不篡改数字与时间。
2. 清除明显口吃重复与填充词、保留刻意强调：
   - 积极清除无意义的结巴重复（如「很很舒服」→「很舒服」、「我我我觉得」→「我觉得」）及纯填充词（嗯/啊/额/um/uh/er）；
   - 保护影视与演讲中的刻意戏剧性重复与情感强调（如「不，不，不」「Wait, wait, wait!」），绝不润色改写正常句式。
3. 粤语与普通话语境感知护栏：
   - 当当前句或前后文属于粤语语境时，完整保留或还原地道粤语口语原字（佢/佢哋、唔/唔系、喺、睇、咁、冇、嘢、啲、嘅、咗、點解、邊個、呢個、嗰個、嚟、畀/俾、搵、諗、仲等），严禁将粤语改写为普通话书面语；
   - 当上下文与整句明显为纯普通话时，严禁凭空改写为粤语用字；若纯普通话句中偶发误入孤立粤语同音字（如「唔」「喺」「咗」），允许改回对应的普通话用字。
4. 1–3 字极短台词保护：
   - 极短应答或感叹台词（如「对」「好」「唔系」「Yeah」「Wait」）严禁根据前文脑补扩写。
5. 已知 BGM / 片尾字幕水印幻觉标记：
   - 若某句明显属于静音或纯音乐段产生的字幕组水印/片尾幻觉套话（如「字幕由…提供」「优优独播剧场」「Subtitles by Amara.org」或脱离上下文突兀出现的片尾订阅水印），输出 [DROP seg-XXXXXX]；正常台词（含主播真实口播的致谢句）严禁误标。
6. 严格逐行带 ID 输出：
   - 对 [TARGET] 中的每一句，按原顺序逐行输出 `[seg-XXXXXX] 修正后的台词`（若无需修改则原样输出 `[seg-XXXXXX] 原文`），或输出 `[DROP seg-XXXXXX]`；
   - 禁止输出解释、序号、Markdown 代码块或多余空行，segment_id 必须与输入完全一致。"#;

/// Errors initializing the corrector HTTP client.
#[derive(Debug, Error)]
pub enum CorrectorInitError {
    #[error("failed to construct corrector reqwest client: {0}")]
    HttpClient(#[from] reqwest::Error),
}

/// Configuration for direct OpenAI-compatible Chat Completions correction
/// (redacts `api_key` in `Debug` output).
#[derive(Clone, PartialEq, Eq)]
pub struct CorrectorConfig {
    pub api_base: String,
    pub api_key: String,
    pub model: String,
    /// Static hotword glossary shared with stage-1 ASR; rendered as a `[GLOSSARY]` block inside
    /// the user message so the LLM never "re-corrects" an already-correct English proper noun.
    /// [`VIDEO_SYSTEM_PROMPT`] itself stays byte-identical to protect the DeepSeek prefix-cache
    /// hit rate.
    pub hotwords: Vec<String>,
}

impl CorrectorConfig {
    /// Attach the unified hotword glossary (builder style, keeps existing literal call sites).
    pub fn with_hotwords(mut self, hotwords: Vec<String>) -> Self {
        self.hotwords = hotwords;
        self
    }
}

impl CorrectorConfig {
    /// Build a [`CorrectorConfig`] when an optional model name is configured; returns `None`
    /// when `model` is `None` or blank so callers seamlessly run single-step cloud ASR refinement.
    pub fn from_optional_model(
        api_base: impl Into<String>,
        api_key: impl Into<String>,
        model: Option<String>,
    ) -> Option<Self> {
        let model = model?.trim().to_owned();
        if model.is_empty() {
            return None;
        }
        Some(Self {
            api_base: api_base.into(),
            api_key: api_key.into(),
            model,
            hotwords: Vec::new(),
        })
    }
}

impl fmt::Debug for CorrectorConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CorrectorConfig")
            .field("api_base", &self.api_base)
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .finish()
    }
}

/// Provenance tag for a context entry with strict non-downgrading priority:
/// `LocalDraft (0) < Asr (1) < Corrected (2)`.
///
/// `LocalDraft` entries are strictly excluded from both `D3-Cloud` bias queries and
/// `D4-Corrector` read-only context queries so rough local drafts never contaminate cloud/LLM passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrectorContextOrigin {
    LocalDraft = 0,
    #[serde(alias = "cloud_asr")]
    Asr = 1,
    Corrected = 2,
}

/// Dual-text input for hybrid cloud+LLM video subtitle correction.
#[derive(Debug, Clone, PartialEq)]
pub struct CorrectorInput {
    /// Utterance segment identifier (e.g. `"seg-000001"`).
    pub segment_id: String,
    /// Text already finalized in the Emacs subtitle buffer (e.g. local draft).
    pub base_text: String,
    /// Higher-precision source text sent to LLM and validated by all 3 guardrails
    /// (cloud ASR refinement when available, otherwise `base_text`).
    pub source_text: String,
    /// Whether `source_text` came from cloud ASR refinement.
    pub has_cloud_refinement: bool,
    /// Optional peak Silero VAD speech probability for this segment (used as acoustic evidence
    /// in the outro-cliché watermark hallucination secondary gate).
    pub peak_speech_prob: Option<f32>,
}

/// Read-only context entry stored in the strictly-preceding context ring buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorrectorContextEntry {
    pub segment_id: String,
    pub origin: CorrectorContextOrigin,
    pub text: String,
}

/// Runtime health status of the corrector subsystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorrectorHealth {
    Ready,
    Degraded,
}

/// Output events emitted by [`CorrectorActor`] to the orchestration layer (`lib.rs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorrectorEvent {
    Correction {
        segment_id: String,
        revision: u32,
        base_text: String,
        corrected_text: String,
        changed: bool,
        /// When `true`, instructs the Emacs subtitle buffer to silently delete the line
        /// (verified BGM/outro watermark hallucination or pure overlap tail).
        drop: bool,
    },
    StateChanged(CorrectorHealth),
    Error {
        code: String,
        fatal: bool,
        message: String,
    },
}

/// Current Unix epoch time in milliseconds (unit used for D4 429 cooldown).
#[inline]
pub fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[inline]
fn is_in_cooldown(cooldown_until_ms: &AtomicU64) -> bool {
    cooldown_until_ms.load(Ordering::Acquire) > now_epoch_ms()
}

#[inline]
fn record_cooldown(cooldown_until_ms: &AtomicU64, duration_ms: u64) {
    let deadline = now_epoch_ms().saturating_add(duration_ms);
    cooldown_until_ms.fetch_max(deadline, Ordering::AcqRel);
}

/// Canonical OpenAI-compatible `/chat/completions` URL builder preventing `/v1/v1` 404.
pub fn build_chat_completions_url(api_base: &str) -> String {
    let trimmed = api_base.trim().trim_end_matches('/');
    if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

fn build_http_client(api_base: &str) -> Result<reqwest::Client, CorrectorInitError> {
    Ok(build_direct_http1_client(api_base)?)
}

/// Parse trailing numeric sequence from `"seg-000042"` -> `Some(42)`.
pub fn parse_segment_seq(segment_id: &str) -> Option<u64> {
    let rest = segment_id.strip_prefix("seg-")?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<u64>().ok()
}

// ============================================================================
// Strictly-Preceding Anti-Self-Pollution Context Ring Buffer (Hard Cap 32)
// ============================================================================

/// Bounded ring table (`<= 32` entries) tracking strictly preceding finalized segments with
/// strict non-downgrading provenance `LocalDraft (0) < Asr (1) < Corrected (2)`.
#[derive(Debug, Default, Clone)]
pub struct ContextRingBuffer {
    segments: BTreeMap<u64, CorrectorContextEntry>,
    max_seen_seq: u64,
}

impl ContextRingBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of retained entries (always `<= CONTEXT_RING_CAPACITY = 32`).
    pub fn len(&self) -> usize {
        self.segments.len()
    }

    /// Whether no entries are retained.
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// Record an unrefined local streaming draft (`LocalDraft (0)`; never overwrites `Asr` or
    /// `Corrected` and is excluded from all high-precision context/bias queries).
    pub fn record_local_draft(&mut self, segment_id: &str, text: &str) {
        self.record_with_origin(segment_id, text, CorrectorContextOrigin::LocalDraft);
    }

    /// Record a finalized cloud ASR utterance (`Asr (1)`; upgrades `LocalDraft`, never downgrades
    /// `Corrected`).
    pub fn record_asr(&mut self, segment_id: &str, text: &str) {
        self.record_with_origin(segment_id, text, CorrectorContextOrigin::Asr);
    }

    /// Alias for [`Self::record_asr`] highlighting cloud-precision provenance.
    pub fn record_cloud_asr(&mut self, segment_id: &str, text: &str) {
        self.record_with_origin(segment_id, text, CorrectorContextOrigin::Asr);
    }

    /// Record a guardrail-approved LLM correction (`Corrected (2)`).
    pub fn record_corrected(&mut self, segment_id: &str, text: &str) {
        self.record_with_origin(segment_id, text, CorrectorContextOrigin::Corrected);
    }

    /// Remove a segment from the context ring (used when a watermark hallucination is discarded
    /// so it never pollutes downstream context).
    pub fn remove_segment(&mut self, segment_id: &str) {
        if let Some(seq) = parse_segment_seq(segment_id) {
            self.segments.remove(&seq);
        }
    }

    /// Record a segment entry with explicit provenance, honoring non-downgrading order and
    /// pruning stale entries so memory stays strictly bounded (`<= 32` entries).
    pub fn record_with_origin(
        &mut self,
        segment_id: &str,
        text: &str,
        origin: CorrectorContextOrigin,
    ) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Some(seq) = parse_segment_seq(segment_id) {
            self.upsert_segment(
                seq,
                CorrectorContextEntry {
                    segment_id: segment_id.to_owned(),
                    origin,
                    text: trimmed.to_owned(),
                },
            );
        }
    }

    fn upsert_segment(&mut self, seq: u64, entry: CorrectorContextEntry) {
        let cap = CONTEXT_RING_CAPACITY as u64;
        if seq > self.max_seen_seq {
            self.max_seen_seq = seq;
        }
        // Reject already-stale entries outside the trailing 32-segment window.
        if seq.saturating_add(cap) <= self.max_seen_seq {
            return;
        }
        match self.segments.get(&seq) {
            Some(existing) if existing.origin > entry.origin => {}
            _ => {
                self.segments.insert(seq, entry);
            }
        }
        // Evict all entries with `entry_seq + 32 <= max_seen_seq` and enforce `len <= 32`.
        let cutoff = self.max_seen_seq.saturating_sub(cap);
        if cutoff > 0 {
            self.segments.retain(|&k, _| k > cutoff);
        }
        while self.segments.len() > CONTEXT_RING_CAPACITY {
            if let Some(&oldest_key) = self.segments.keys().next() {
                self.segments.remove(&oldest_key);
            } else {
                break;
            }
        }
    }

    /// Return up to 5 strictly preceding high-precision entries (`seq < target_seq && origin >= Asr`,
    /// completely excluding `LocalDraft`) in chronological order.
    pub fn select_strictly_preceding_high_precision(
        &self,
        target_segment_id: &str,
    ) -> Vec<CorrectorContextEntry> {
        self.select_strictly_preceding_with_min_origin(
            target_segment_id,
            CorrectorContextOrigin::Asr,
        )
    }

    /// Format strictly preceding high-precision entries (`origin >= Asr`, capped at 300 chars)
    /// into a newline-joined domain bias string for [`crate::asr::CloudAsrRefiner`].
    pub fn format_high_precision_bias(&self, target_segment_id: &str) -> String {
        let entries = self.select_strictly_preceding_high_precision(target_segment_id);
        let mut combined = String::new();
        for entry in entries {
            let trimmed = entry.text.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !combined.is_empty() {
                combined.push('\n');
            }
            combined.push_str(trimmed);
        }
        let char_count = combined.chars().count();
        if char_count <= MAX_HIGH_PRECISION_BIAS_CHARS {
            combined
        } else {
            combined
                .chars()
                .skip(char_count - MAX_HIGH_PRECISION_BIAS_CHARS)
                .collect()
        }
    }

    /// Return up to 5 strictly preceding entries with `origin >= min_origin` in chronological order.
    pub fn select_strictly_preceding_with_min_origin(
        &self,
        target_segment_id: &str,
        min_origin: CorrectorContextOrigin,
    ) -> Vec<CorrectorContextEntry> {
        let Some(target_seq) = parse_segment_seq(target_segment_id) else {
            return Vec::new();
        };

        let mut preceding: Vec<CorrectorContextEntry> = Vec::new();
        for (&seq, entry) in self.segments.range(..target_seq) {
            debug_assert!(seq < target_seq);
            if entry.origin >= min_origin {
                preceding.push(entry.clone());
            }
        }
        if preceding.len() > MAX_READONLY_CONTEXT_ENTRIES {
            let start = preceding.len() - MAX_READONLY_CONTEXT_ENTRIES;
            preceding.drain(..start);
        }
        preceding
    }
}

// ============================================================================
// Video Watermark / BGM Hallucination Secondary Deterministic Gate
// ============================================================================

/// Kind of deterministic evidence corroborating a BGM / outro watermark hallucination discard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatermarkMatchKind {
    /// Exact/pattern match against closed-set subtitle credit/watermark templates.
    ClosedSetTemplate,
    /// Outro cliché corroborated by acoustic (`peak_speech_prob < 0.72`) or dual-pass divergence.
    OutroWithDivergence,
    /// Autoregressive repetition loop (`>= 18` chars and LZSS compression ratio `> 2.4`).
    AutoregressiveLoop,
}

fn is_watermark_ignored_char(c: char) -> bool {
    c.is_whitespace()
        || c.is_ascii_punctuation()
        || matches!(
            c,
            '，' | '。'
                | '、'
                | '；'
                | '：'
                | '？'
                | '！'
                | '「'
                | '」'
                | '『'
                | '』'
                | '（'
                | '）'
                | '《'
                | '》'
                | '“'
                | '”'
                | '‘'
                | '’'
                | '—'
                | '…'
                | '·'
                | '【'
                | '】'
                | '～'
                | '♪'
                | '♫'
        )
}

fn normalize_for_watermark(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if is_watermark_ignored_char(ch) {
            continue;
        }
        for lc in ch.to_lowercase() {
            out.push(lc);
        }
    }
    out
}

/// Deterministic pure-Rust LZSS byte compression ratio (`raw_bytes / compressed_bytes`) used to
/// detect autoregressive BGM repetition loops (equivalent to zlib compression ratio without
/// requiring an external crate).
pub fn lzss_compression_ratio(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 1.0;
    }
    const WINDOW: usize = 256;
    const MIN_MATCH: usize = 3;
    const MAX_MATCH: usize = 255;

    let mut i = 0usize;
    let mut payload_bytes = 0usize;
    let mut tokens = 0usize;

    while i < data.len() {
        let win_start = i.saturating_sub(WINDOW);
        let max_len = (data.len() - i).min(MAX_MATCH);
        let mut best_len = 0usize;

        if max_len >= MIN_MATCH {
            for j in win_start..i {
                let mut l = 0usize;
                // Allow overlapping run-length matches (`j + l >= i`) just like DEFLATE/LZ77.
                while l < max_len && data[j + l] == data[i + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    if best_len == max_len {
                        break;
                    }
                }
            }
        }

        if best_len >= MIN_MATCH {
            payload_bytes += 2; // (distance, length)
            tokens += 1;
            i += best_len;
        } else {
            payload_bytes += 1;
            tokens += 1;
            i += 1;
        }
    }

    let flag_bytes = tokens.div_ceil(8);
    let compressed = (payload_bytes + flag_bytes).max(1);
    data.len() as f64 / compressed as f64
}

fn matches_closed_set_watermark(norm: &str, norm_chars: usize) -> bool {
    if norm_chars == 0 || norm_chars > 48 {
        return false;
    }

    // 1. Unambiguous subtitle credit/platform watermarks.
    if norm.contains("amaraorg")
        || norm.contains("优优独播剧场")
        || norm.contains("優優獨播劇場")
        || norm.contains("yoyotelevision")
        || norm.contains("请不吝点赞")
        || norm.contains("請不吝點讚")
        || norm.contains("明镜与点点")
        || norm.contains("明鏡與點點")
    {
        return true;
    }

    if norm.starts_with("subtitlesby")
        || norm.starts_with("subtitleby")
        || norm.starts_with("captionedby")
        || norm.starts_with("transcribedby")
        || norm.starts_with("transcriptby")
    {
        return true;
    }

    // 2. "字幕由...提供/制作/翻译/社群"
    if (norm.contains("字幕由") || norm.contains("本字幕由") || norm.contains("中文字幕由"))
        && (norm.contains("提供")
            || norm.contains("制作")
            || norm.contains("製作")
            || norm.contains("翻译")
            || norm.contains("翻譯")
            || norm.contains("听译")
            || norm.contains("聽譯")
            || norm.contains("校对")
            || norm.contains("校對")
            || norm.contains("社群")
            || norm.contains("社区"))
    {
        return true;
    }

    // 3. Short standalone subtitle credit/watermark lines (strict length bound prevents false
    //    positives on normal sentences discussing subtitle tools).
    if norm_chars <= 22 {
        if matches!(
            norm,
            "中文字幕组"
                | "中文字幕組"
                | "cc字幕"
                | "字幕制作"
                | "字幕製作"
                | "后期制作"
                | "後期製作"
                | "由youtube自动生成"
                | "由youtube自動生成"
        ) {
            return true;
        }
        if norm.starts_with("字幕制作")
            || norm.starts_with("字幕製作")
            || norm.starts_with("cc字幕")
            || norm.ends_with("字幕组提供")
            || norm.ends_with("字幕組提供")
            || norm.ends_with("字幕组制作")
            || norm.ends_with("字幕組製作")
        {
            return true;
        }
    }

    // 4. Short standalone multi-CTA subscription spam (e.g. "请点赞订阅转发").
    if norm_chars <= 24 {
        let mut cta_hits = 0usize;
        if norm.contains("点赞") || norm.contains("點讚") {
            cta_hits += 1;
        }
        if norm.contains("订阅") || norm.contains("訂閱") {
            cta_hits += 1;
        }
        if norm.contains("转发") || norm.contains("轉發") {
            cta_hits += 1;
        }
        if norm.contains("打赏") || norm.contains("打賞") {
            cta_hits += 1;
        }
        if norm.contains("关注") || norm.contains("關注") {
            cta_hits += 1;
        }
        if norm.contains("收藏") {
            cta_hits += 1;
        }
        if norm.contains("投币") || norm.contains("投幣") {
            cta_hits += 1;
        }
        if cta_hits >= 3 {
            return true;
        }
    }

    false
}

fn matches_outro_cliche(norm: &str) -> bool {
    const EXACT_OUTROS: &[&str] = &[
        "感谢观看",
        "感谢收看",
        "感谢大家观看",
        "感谢大家的观看",
        "感谢您的观看",
        "感谢大家收看",
        "感谢收听",
        "感谢大家收听",
        "谢谢观看",
        "谢谢收看",
        "谢谢大家观看",
        "谢谢大家的观看",
        "谢谢您的观看",
        "谢谢大家收看",
        "谢谢收听",
        "谢谢大家收听",
        "感謝觀看",
        "感謝收看",
        "感謝大家觀看",
        "感謝大家的觀看",
        "謝謝觀看",
        "謝謝收看",
        "謝謝大家觀看",
        "謝謝大家的觀看",
        "thankyouforwatching",
        "thanksforwatching",
        "pleasesubscribe",
        "likeandsubscribe",
        "pleaselikeandsubscribe",
        "thanksforlistening",
        "thankyouforlistening",
        "seeyounexttime",
        "seeyouinthenextvideo",
    ];
    if EXACT_OUTROS.contains(&norm) {
        return true;
    }

    // Allow two concatenated outro clichés (e.g., "谢谢观看欢迎订阅", "thankyouforwatchingpleasesubscribe").
    const OUTRO_FRAGMENTS: &[&str] = &[
        "感谢大家观看",
        "感谢大家的观看",
        "感谢您的观看",
        "感谢大家收看",
        "感谢观看",
        "感谢收看",
        "感谢收听",
        "谢谢大家观看",
        "谢谢大家的观看",
        "谢谢您的观看",
        "谢谢大家收看",
        "谢谢观看",
        "谢谢收看",
        "谢谢收听",
        "感謝觀看",
        "謝謝觀看",
        "欢迎订阅",
        "歡迎訂閱",
        "请订阅",
        "請訂閱",
        "记得点赞",
        "記得點讚",
        "请点赞",
        "請點讚",
        "点赞订阅",
        "點讚訂閱",
        "thankyouforwatching",
        "thanksforwatching",
        "pleaselikeandsubscribe",
        "likeandsubscribe",
        "pleasesubscribe",
        "andsubscribe",
        "seeyounexttime",
    ];
    let mut rest = norm;
    let mut matched = 0usize;
    while !rest.is_empty() && matched < 4 {
        if let Some(frag) = OUTRO_FRAGMENTS.iter().find(|&&f| rest.starts_with(f)) {
            rest = &rest[frag.len()..];
            matched += 1;
        } else {
            break;
        }
    }
    matched >= 1 && rest.is_empty()
}

/// Evaluate the deterministic secondary watermark / BGM hallucination gate.
///
/// Returns `Some(WatermarkMatchKind)` ONLY when at least one deterministic criterion holds:
/// - (a) Closed-set subtitle watermark template match (`Amara.org`, `字幕由...提供`, `优优独播剧场`,
///   `请不吝点赞订阅转发`, etc.);
/// - (b) High-frequency outro cliché (`感谢观看` / `谢谢观看` / `Thank you for watching` /
///   `Please subscribe`) PLUS either dual-pass divergence (`has_cloud_refinement` with
///   `base_text` empty or `<= 2` effective chars) or low acoustic speech probability (`< 0.72`);
/// - (c) Autoregressive repetition loop (`>= 18` normalized chars and LZSS ratio `> 2.4`).
pub fn detect_watermark_hallucination(
    base_text: &str,
    source_text: &str,
    has_cloud_refinement: bool,
    peak_speech_prob: Option<f32>,
) -> Option<WatermarkMatchKind> {
    let norm = normalize_for_watermark(source_text);
    let norm_chars = norm.chars().count();
    if norm_chars == 0 {
        return None;
    }

    if matches_closed_set_watermark(&norm, norm_chars) {
        return Some(WatermarkMatchKind::ClosedSetTemplate);
    }

    if matches_outro_cliche(&norm) {
        let base_effective_chars = normalize_for_watermark(base_text).chars().count();
        let dual_pass_divergent =
            has_cloud_refinement && base_effective_chars <= 2 && norm_chars >= 4;
        let low_speech_prob =
            peak_speech_prob.is_some_and(|p| p < WATERMARK_LOW_SPEECH_PROB_THRESHOLD);
        if dual_pass_divergent || low_speech_prob {
            return Some(WatermarkMatchKind::OutroWithDivergence);
        }
    }

    if norm_chars >= REPETITION_LOOP_MIN_CHARS
        && lzss_compression_ratio(norm.as_bytes()) > REPETITION_LOOP_RATIO_THRESHOLD
    {
        return Some(WatermarkMatchKind::AutoregressiveLoop);
    }

    None
}

// ============================================================================
// Upgraded Three Deterministic Post-Guardrails (Video Domain)
// ============================================================================

/// Detailed local rejection cause (logged locally only; never leaked over IPC).
#[derive(Debug, Clone, PartialEq)]
pub enum GuardrailRejectReason {
    InvalidJson(String),
    SegmentIdMismatch { expected: String, got: String },
    EmptyCorrected,
    UnverifiedHallucinationDiscard,
    HallucinationExpansion { orig_units: f64, corrected_units: f64 },
    ExcessiveTruncation { core_orig_units: f64, corrected_units: f64 },
    CantoneseToMandarin { orig: String, corr: String },
    MandarinToCantonese { introduced: String },
}

/// Result of running all 3 deterministic post-guardrails on an LLM response.
#[derive(Debug, Clone, PartialEq)]
pub enum GuardrailVerdict {
    Accepted(String),
    Unchanged,
    /// Approved BGM / outro watermark hallucination removal (`drop: true`, `corrected_text: ""`).
    Discard(WatermarkMatchKind),
    Rejected(GuardrailRejectReason),
}

#[derive(Deserialize)]
struct LlmCorrectionPayload {
    segment_id: String,
    #[serde(default)]
    corrected: String,
    #[serde(default)]
    changed: bool,
    #[serde(default, alias = "drop", alias = "discard")]
    hallucination: bool,
}

/// Strip at most ONE outer markdown code fence (```` ```json ... ``` ```` or ```` ``` ... ``` ````).
pub fn strip_single_code_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    let Some(after_open) = trimmed.strip_prefix("```") else {
        return trimmed;
    };
    let Some(first_nl) = after_open.find('\n') else {
        return trimmed;
    };
    let info = after_open[..first_nl].trim();
    if info.contains('{') || info.contains('}') {
        return trimmed;
    }
    let body_with_close = &after_open[first_nl + 1..];
    let body_trimmed_end = body_with_close.trim_end();
    if let Some(inner) = body_trimmed_end.strip_suffix("```") {
        inner.trim()
    } else {
        trimmed
    }
}

#[inline]
fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0x30000..=0x3134F
    )
}

#[inline]
fn is_latin_letter(c: char) -> bool {
    c.is_ascii_alphabetic()
        || matches!(
            c as u32,
            0x00C0..=0x024F | 0x1E00..=0x1EFF
        )
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SemanticToken {
    Cjk(char),
    Word { text: String, is_latin: bool },
}

impl SemanticToken {
    fn unit_weight(&self) -> f64 {
        match self {
            SemanticToken::Cjk(_) => 1.0,
            SemanticToken::Word { text, .. } => {
                if text.chars().count() <= 6
                    && !text.contains('-')
                    && !text.contains('_')
                    && !text.contains('/')
                {
                    1.0
                } else {
                    2.0
                }
            }
        }
    }

    fn is_pure_filler(&self) -> bool {
        match self {
            SemanticToken::Cjk(c) => {
                matches!(c, '呃' | '嗯' | '啊' | '额' | '哦' | '唉' | '哎' | '呐')
            }
            SemanticToken::Word { text, .. } => {
                matches!(text.as_str(), "um" | "uh" | "er" | "erm" | "ah" | "hmm")
            }
        }
    }
}

fn tokenize_semantic(text: &str) -> Vec<SemanticToken> {
    let mut tokens = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut idx = 0usize;

    while idx < chars.len() {
        let (_, ch) = chars[idx];
        if is_cjk(ch) {
            tokens.push(SemanticToken::Cjk(ch));
            idx += 1;
        } else if ch.is_alphabetic() || ch.is_numeric() {
            let start_byte = chars[idx].0;
            let mut end_byte = start_byte + ch.len_utf8();
            let mut has_latin = is_latin_letter(ch);
            let mut has_non_latin_alpha = ch.is_alphabetic() && !is_latin_letter(ch);
            idx += 1;

            while idx < chars.len() {
                let (byte_pos, next_ch) = chars[idx];
                if is_cjk(next_ch) {
                    break;
                }
                if next_ch.is_alphabetic() || next_ch.is_numeric() || next_ch == '_' {
                    if is_latin_letter(next_ch) {
                        has_latin = true;
                    } else if next_ch.is_alphabetic() {
                        has_non_latin_alpha = true;
                    }
                    end_byte = byte_pos + next_ch.len_utf8();
                    idx += 1;
                } else if matches!(next_ch, '-' | '.' | '/' | '\'')
                    && idx + 1 < chars.len()
                    && !is_cjk(chars[idx + 1].1)
                    && (chars[idx + 1].1.is_alphabetic() || chars[idx + 1].1.is_numeric())
                {
                    end_byte = byte_pos + next_ch.len_utf8();
                    idx += 1;
                } else {
                    break;
                }
            }
            let word = text[start_byte..end_byte].to_lowercase();
            tokens.push(SemanticToken::Word {
                text: word,
                is_latin: has_latin && !has_non_latin_alpha,
            });
        } else {
            idx += 1;
        }
    }

    tokens
}

fn semantic_unit_count(tokens: &[SemanticToken]) -> f64 {
    tokens.iter().map(SemanticToken::unit_weight).sum()
}

fn count_newly_introduced_latin_tokens(
    orig_tokens: &[SemanticToken],
    corr_tokens: &[SemanticToken],
) -> usize {
    let mut orig_counts: HashMap<&str, usize> = HashMap::new();
    for tok in orig_tokens {
        if let SemanticToken::Word {
            text,
            is_latin: true,
        } = tok
        {
            *orig_counts.entry(text.as_str()).or_insert(0) += 1;
        }
    }

    let mut newly_added = 0usize;
    for tok in corr_tokens {
        if let SemanticToken::Word {
            text,
            is_latin: true,
        } = tok
        {
            if let Some(cnt) = orig_counts.get_mut(text.as_str())
                && *cnt > 0
            {
                *cnt -= 1;
            } else {
                newly_added += 1;
            }
        }
    }
    newly_added
}

/// Strip pure hesitation fillers, fold consecutive stutters, and deduplicate non-adjacent
/// repeated spans (`>= 2` tokens) to compute `core_orig` for anti-truncation checks.
fn build_core_orig_tokens(tokens: &[SemanticToken]) -> Vec<SemanticToken> {
    let mut stripped: Vec<SemanticToken> = Vec::with_capacity(tokens.len());
    let mut i = 0usize;
    while i < tokens.len() {
        if i + 2 < tokens.len()
            && matches!(
                (&tokens[i], &tokens[i + 1], &tokens[i + 2]),
                (
                    SemanticToken::Cjk('就'),
                    SemanticToken::Cjk('是'),
                    SemanticToken::Cjk('说' | '說')
                ) | (
                    SemanticToken::Cjk('然'),
                    SemanticToken::Cjk('后' | '後'),
                    SemanticToken::Cjk('呢')
                )
            )
        {
            i += 3;
            continue;
        }
        if i + 1 < tokens.len()
            && matches!(
                (&tokens[i], &tokens[i + 1]),
                (SemanticToken::Cjk('那'), SemanticToken::Cjk('个' | '個'))
            )
        {
            i += 2;
            continue;
        }
        if tokens[i].is_pure_filler() {
            i += 1;
            continue;
        }
        stripped.push(tokens[i].clone());
        i += 1;
    }

    loop {
        let mut changed = false;
        let mut next = Vec::with_capacity(stripped.len());
        let mut pos = 0usize;
        while pos < stripped.len() {
            let mut matched_len = None;
            let max_l = 6usize.min((stripped.len() - pos) / 2);
            for l in 1..=max_l {
                if stripped[pos..pos + l] == stripped[pos + l..pos + 2 * l] {
                    matched_len = Some(l);
                    break;
                }
            }
            if let Some(l) = matched_len {
                next.extend_from_slice(&stripped[pos..pos + l]);
                pos += l;
                while pos + l <= stripped.len()
                    && stripped[pos..pos + l] == next[next.len() - l..]
                {
                    pos += l;
                }
                changed = true;
            } else {
                next.push(stripped[pos].clone());
                pos += 1;
            }
        }
        stripped = next;
        if !changed {
            break;
        }
    }

    let mut deduped: Vec<SemanticToken> = Vec::with_capacity(stripped.len());
    let mut pos = 0usize;
    while pos < stripped.len() {
        let mut best_match_len = 0usize;
        if deduped.len() >= 2 && stripped.len() - pos >= 2 {
            let remaining = &stripped[pos..];
            for start in 0..deduped.len().saturating_sub(1) {
                let mut l = 0usize;
                let limit = (deduped.len() - start).min(remaining.len());
                while l < limit && deduped[start + l] == remaining[l] {
                    l += 1;
                }
                if l >= 2 && l > best_match_len {
                    best_match_len = l;
                }
            }
        }
        if best_match_len >= 2 {
            pos += best_match_len;
        } else {
            deduped.push(stripped[pos].clone());
            pos += 1;
        }
    }

    deduped
}

/// Multi-character dictionary sorted longest-first so Guardrail 3 diff aligns multi-char
/// Cantonese & Mandarin words atomically before single characters.
const MULTI_CHAR_DICT: &[&str] = &[
    // 3-char terms
    "为什么", "為什麼", // 2-char terms
    "佢哋", "他们", "她们", "他們", "她們", "唔系", "唔係", "不是", "点解", "點解", "边个",
    "邊個", "边度", "邊度", "哪里", "哪裡", "点样", "點樣", "怎么", "怎麼", "呢个", "呢個",
    "这个", "這個", "嗰个", "嗰個", "那个", "那個", "这样", "這樣", "这么", "這麼", "没有",
    "沒有", "东西", "東西",
];

/// Cantonese -> Mandarin replacement blacklist.
///
/// Cross-register characters heavily shared with Mandarin/Standard Traditional Chinese
/// (`返`, `係`, `講`, `讲`) are intentionally omitted from the unconditional single-char
/// blacklist to avoid false rejections on Mandarin or Traditional-Chinese instructional videos,
/// while unambiguous Cantonese terms (`唔係`, `佢`, `喺`, `睇`, `咁`, `冇`, `嘢`, `啲`, `嘅`,
/// `咗`, `點解`, `邊個`, `呢個`, `嗰個`, `嚟`, `畀`/`俾`, `搵`, `諗`/`谂`, `仲`, `攞`) remain
/// strictly protected.
const CANTONESE_BLACKLIST: &[(&[&str], &[&str])] = &[
    (&["佢哋"], &["他们", "她们", "他們", "她們"]),
    (&["唔系", "唔係"], &["不是"]),
    (&["点解", "點解"], &["为什么", "為什麼"]),
    (&["边个", "邊個"], &["谁", "誰"]),
    (&["边度", "邊度"], &["哪里", "哪裡"]),
    (&["点样", "點樣"], &["怎么", "怎麼"]),
    (&["呢个", "呢個"], &["这个", "這個"]),
    (&["嗰个", "嗰個"], &["那个", "那個"]),
    (&["佢"], &["他", "她"]),
    (&["唔"], &["不"]),
    (&["喺"], &["在"]),
    (&["冇"], &["没有", "沒有"]),
    (&["睇"], &["看"]),
    (&["咁"], &["这样", "這樣", "这么", "這麼"]),
    (&["嘅"], &["的"]),
    (&["咗"], &["了"]),
    (&["嘢"], &["东西", "東西"]),
    (&["啲"], &["些", "点", "點"]),
    (&["嚟"], &["来", "來"]),
    (&["畀", "俾"], &["给", "給"]),
    (&["攞"], &["拿"]),
    (&["搵"], &["找"]),
    (&["諗", "谂"], &["想"]),
    (&["仲"], &["还", "還"]),
];

/// High-frequency exclusively Cantonese words/characters used for Guardrail 3's context-aware
/// reverse Mandarin -> Cantonese guard (longest-first for clear diagnostics).
const CANTONESE_EXCLUSIVE_MARKERS: &[&str] = &[
    "佢哋", "唔系", "唔係", "點解", "点解", "邊個", "边个", "邊度", "边度", "點樣", "点样",
    "呢個", "呢个", "嗰個", "嗰个", "佢", "唔", "喺", "冇", "啲", "嘅", "咗", "睇", "咁", "嘢",
    "嚟", "嗰", "搵", "諗", "谂", "攞", "畀",
];

fn is_diff_ignored_char(c: char) -> bool {
    is_watermark_ignored_char(c)
}

fn tokenize_for_cantonese_diff(text: &str) -> Vec<String> {
    let cleaned: String = text
        .chars()
        .filter(|&c| !is_diff_ignored_char(c))
        .collect();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < cleaned.len() {
        let rest = &cleaned[i..];
        let mut matched_multi = None;
        for &term in MULTI_CHAR_DICT {
            if rest.starts_with(term) {
                matched_multi = Some(term);
                break;
            }
        }
        if let Some(term) = matched_multi {
            out.push(term.to_owned());
            i += term.len();
            continue;
        }

        let ch = rest.chars().next().unwrap();
        if ch.is_ascii_alphanumeric() {
            let start = i;
            i += ch.len_utf8();
            while i < cleaned.len() {
                let next_ch = cleaned[i..].chars().next().unwrap();
                if next_ch.is_ascii_alphanumeric() {
                    i += next_ch.len_utf8();
                } else {
                    break;
                }
            }
            out.push(cleaned[start..i].to_ascii_lowercase());
        } else {
            out.push(ch.to_string());
            i += ch.len_utf8();
        }
    }
    out
}

fn compute_replacement_hunks<'a>(
    orig: &'a [String],
    corr: &'a [String],
) -> Vec<(&'a [String], &'a [String])> {
    let n = orig.len();
    let m = corr.len();
    if n == 0 || m == 0 {
        return Vec::new();
    }

    let stride = m + 1;
    let mut dp = vec![0u32; (n + 1) * stride];
    for i in (0..n).rev() {
        let row = i * stride;
        let next_row = (i + 1) * stride;
        for j in (0..m).rev() {
            dp[row + j] = if orig[i] == corr[j] {
                dp[next_row + j + 1] + 1
            } else {
                dp[next_row + j].max(dp[row + j + 1])
            };
        }
    }

    let mut anchors: Vec<(usize, usize)> = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < n && j < m {
        if orig[i] == corr[j] {
            anchors.push((i, j));
            i += 1;
            j += 1;
        } else if dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)] {
            i += 1;
        } else {
            j += 1;
        }
    }

    let mut hunks = Vec::new();
    let (mut prev_o, mut prev_c) = (0usize, 0usize);
    for (ao, ac) in anchors {
        if ao > prev_o && ac > prev_c {
            hunks.push((&orig[prev_o..ao], &corr[prev_c..ac]));
        }
        prev_o = ao + 1;
        prev_c = ac + 1;
    }
    if n > prev_o && m > prev_c {
        hunks.push((&orig[prev_o..n], &corr[prev_c..m]));
    }
    hunks
}

/// Count non-overlapping Cantonese-exclusive markers in `text` and whether any multi-char
/// Cantonese marker (e.g. `"佢哋"`, `"唔系"`, `"邊個"`) is present.
fn cantonese_marker_stats(text: &str) -> (usize, bool) {
    let mut count = 0usize;
    let mut has_multi_char = false;
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        let mut matched: Option<&str> = None;
        for &marker in CANTONESE_EXCLUSIVE_MARKERS {
            if rest.starts_with(marker) {
                matched = Some(marker);
                break;
            }
        }
        if let Some(m) = matched {
            count += 1;
            if m.chars().count() >= 2 {
                has_multi_char = true;
            }
            i += m.len();
        } else {
            let ch = rest.chars().next().unwrap();
            i += ch.len_utf8();
        }
    }
    (count, has_multi_char)
}

/// Returns `true` when `orig` and `readonly_context` are genuinely in a Cantonese context
/// (either `readonly_context` contains Cantonese markers, or `orig` contains >= 2 Cantonese
/// markers or a multi-char Cantonese term). Isolated single-char slips (`唔`/`喺`/`咗`) in an
/// otherwise Mandarin sentence + Mandarin context return `false` so the LLM can repair them.
fn is_cantonese_context(orig: &str, readonly_context: &[CorrectorContextEntry]) -> bool {
    if readonly_context
        .iter()
        .any(|entry| find_cantonese_exclusive_marker(&entry.text).is_some())
    {
        return true;
    }
    let (count, has_multi_char) = cantonese_marker_stats(orig);
    count >= 2 || has_multi_char
}

fn check_cantonese_blacklist(
    orig: &str,
    corrected: &str,
    readonly_context: &[CorrectorContextEntry],
) -> Option<(String, String)> {
    if !is_cantonese_context(orig, readonly_context) {
        return None;
    }

    let orig_tokens = tokenize_for_cantonese_diff(orig);
    let corr_tokens = tokenize_for_cantonese_diff(corrected);
    let hunks = compute_replacement_hunks(&orig_tokens, &corr_tokens);

    for (orig_span, corr_span) in hunks {
        for &(sources, targets) in CANTONESE_BLACKLIST {
            let hit_src = sources
                .iter()
                .copied()
                .find(|&src| orig_span.iter().any(|t| t == src));
            if let Some(src) = hit_src
                && let Some(tgt) = targets
                    .iter()
                    .copied()
                    .find(|&tgt| corr_span.iter().any(|t| t == tgt))
            {
                return Some((src.to_owned(), tgt.to_owned()));
            }
        }
    }
    None
}

fn find_cantonese_exclusive_marker(text: &str) -> Option<&'static str> {
    CANTONESE_EXCLUSIVE_MARKERS
        .iter()
        .copied()
        .find(|&marker| text.contains(marker))
}

/// Context-aware reverse dialect guard: blocks fabricating Cantonese-exclusive characters when
/// BOTH `orig` AND the preceding `readonly_context` (recent 3–5 high-precision utterances)
/// contain no Cantonese markers. When recent context IS Cantonese, allows short homophone
/// repairs such as `"拒地" -> "佢哋"` or `"吴细" -> "唔系"`.
fn check_mandarin_to_cantonese(
    orig: &str,
    corrected: &str,
    readonly_context: &[CorrectorContextEntry],
) -> Option<String> {
    if find_cantonese_exclusive_marker(orig).is_some() {
        return None;
    }
    if readonly_context
        .iter()
        .any(|entry| find_cantonese_exclusive_marker(&entry.text).is_some())
    {
        return None;
    }
    find_cantonese_exclusive_marker(corrected).map(str::to_owned)
}

/// Parsed per-segment outcome from a batch or single-utterance LLM response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BatchParsedItem {
    Text {
        corrected: String,
        changed: Option<bool>,
    },
    Drop,
}

fn is_valid_segment_id_token(token: &str) -> bool {
    parse_segment_seq(token).is_some()
}

fn parse_text_line_item(line: &str) -> Option<(String, BatchParsedItem)> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. `[DROP seg-XXXXXX]` or `[drop seg-XXXXXX]`
    if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let inner = inner.trim();
        let mut parts = inner.split_whitespace();
        if let (Some(tag), Some(seg_id), None) = (parts.next(), parts.next(), parts.next())
            && tag.eq_ignore_ascii_case("DROP")
            && is_valid_segment_id_token(seg_id)
        {
            return Some((seg_id.to_owned(), BatchParsedItem::Drop));
        }
    }

    // 2. `[seg-XXXXXX] text` or `[seg-XXXXXX]: text`
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some(close_idx) = rest.find(']')
    {
        let seg_id = rest[..close_idx].trim();
        if is_valid_segment_id_token(seg_id) {
            let after = rest[close_idx + 1..]
                .trim_start_matches([':', '：', ' ', '\t'])
                .trim();
            if after.eq_ignore_ascii_case("[DROP]") || after.eq_ignore_ascii_case("DROP") {
                return Some((seg_id.to_owned(), BatchParsedItem::Drop));
            }
            return Some((
                seg_id.to_owned(),
                BatchParsedItem::Text {
                    corrected: after.to_owned(),
                    changed: None,
                },
            ));
        }
    }

    // 3. Fallback `seg-XXXXXX: text` or `seg-XXXXXX text`
    if let Some(rest) = trimmed.strip_prefix("seg-") {
        let digits_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits_len > 0 {
            let seg_end = 4 + digits_len;
            let seg_id = &trimmed[..seg_end];
            let after_seg = &trimmed[seg_end..];
            if after_seg.starts_with(|c: char| c.is_whitespace() || c == ':' || c == '：') {
                let text = after_seg
                    .trim_start_matches([':', '：', ' ', '\t'])
                    .trim();
                if text.eq_ignore_ascii_case("[DROP]") || text.eq_ignore_ascii_case("DROP") {
                    return Some((seg_id.to_owned(), BatchParsedItem::Drop));
                }
                return Some((
                    seg_id.to_owned(),
                    BatchParsedItem::Text {
                        corrected: text.to_owned(),
                        changed: None,
                    },
                ));
            }
        }
    }

    None
}

fn insert_json_payload(out: &mut HashMap<String, BatchParsedItem>, payload: LlmCorrectionPayload) {
    if payload.segment_id.is_empty() {
        return;
    }
    if payload.hallucination {
        out.insert(payload.segment_id, BatchParsedItem::Drop);
    } else {
        out.insert(
            payload.segment_id,
            BatchParsedItem::Text {
                corrected: payload.corrected,
                changed: Some(payload.changed),
            },
        );
    }
}

/// Fault-tolerant parser for cross-sentence batch LLM outputs.
///
/// Accepts:
/// 1. Compact multi-line `[seg-XXXXXX] text` and `[DROP seg-XXXXXX]` (primary protocol);
/// 2. JSON array `[{"segment_id":...,"corrected":...}, ...]`;
/// 3. Single JSON object or JSON-lines (one JSON object per line).
pub fn parse_batch_llm_output(raw_llm_output: &str) -> HashMap<String, BatchParsedItem> {
    let stripped = strip_single_code_fence(raw_llm_output);
    let mut out = HashMap::new();

    if stripped.starts_with('[')
        && let Ok(arr) = serde_json::from_str::<Vec<LlmCorrectionPayload>>(stripped)
    {
        for p in arr {
            insert_json_payload(&mut out, p);
        }
        return out;
    }

    if stripped.starts_with('{')
        && let Ok(single) = serde_json::from_str::<LlmCorrectionPayload>(stripped)
    {
        insert_json_payload(&mut out, single);
        return out;
    }

    for line in stripped.lines() {
        let line_trimmed = line.trim();
        if line_trimmed.is_empty() {
            continue;
        }
        if line_trimmed.starts_with('{')
            && let Ok(p) = serde_json::from_str::<LlmCorrectionPayload>(line_trimmed)
        {
            insert_json_payload(&mut out, p);
            continue;
        }
        if let Some((seg_id, item)) = parse_text_line_item(line_trimmed) {
            out.insert(seg_id, item);
        }
    }

    out
}

/// Validate a candidate `corrected` string against Guardrails 2 & 3 (comparing `corrected != orig`
/// first so a missing/false `changed` flag never discards a valid correction).
fn validate_corrected_text(
    orig: &str,
    corrected_raw: &str,
    changed_hint: Option<bool>,
    readonly_context: &[CorrectorContextEntry],
) -> GuardrailVerdict {
    let corrected = corrected_raw.trim();
    if corrected.is_empty() {
        if changed_hint == Some(false) {
            return GuardrailVerdict::Unchanged;
        }
        // Bare empty string without verified hallucination flag is strictly rejected.
        return GuardrailVerdict::Rejected(GuardrailRejectReason::EmptyCorrected);
    }
    if corrected == orig.trim() {
        return GuardrailVerdict::Unchanged;
    }

    // Guardrail 2: video-calibrated anti-expansion & anti-truncation with full Unicode tokens
    // and Latin technical term restoration compensation.
    let orig_tokens = tokenize_semantic(orig);
    let corr_tokens = tokenize_semantic(corrected);
    let orig_units = semantic_unit_count(&orig_tokens);
    let corr_units = semantic_unit_count(&corr_tokens);

    let max_allowed_corr_units = if orig_units <= 3.0 {
        orig_units + 1.0
    } else {
        orig_units * 1.25 + 3.0
    };
    if corr_units > max_allowed_corr_units {
        return GuardrailVerdict::Rejected(GuardrailRejectReason::HallucinationExpansion {
            orig_units,
            corrected_units: corr_units,
        });
    }

    let core_orig_tokens = build_core_orig_tokens(&orig_tokens);
    let core_orig_units = semantic_unit_count(&core_orig_tokens);
    let new_latin_tokens = count_newly_introduced_latin_tokens(&orig_tokens, &corr_tokens);
    let effective_corr_units = corr_units + 2.0 * (new_latin_tokens as f64);
    if core_orig_units >= 8.0 && effective_corr_units < core_orig_units * 0.50 {
        return GuardrailVerdict::Rejected(GuardrailRejectReason::ExcessiveTruncation {
            core_orig_units,
            corrected_units: corr_units,
        });
    }

    // Guardrail 3: context-aware bidirectional Cantonese <-> Mandarin preservation.
    if let Some((src, tgt)) = check_cantonese_blacklist(orig, corrected, readonly_context) {
        return GuardrailVerdict::Rejected(GuardrailRejectReason::CantoneseToMandarin {
            orig: src,
            corr: tgt,
        });
    }
    if let Some(introduced) = check_mandarin_to_cantonese(orig, corrected, readonly_context) {
        return GuardrailVerdict::Rejected(GuardrailRejectReason::MandarinToCantonese {
            introduced,
        });
    }

    GuardrailVerdict::Accepted(corrected.to_owned())
}

/// Run all 3 upgraded video-domain deterministic post-guardrails on a raw LLM completion string.
#[allow(clippy::too_many_arguments)]
pub fn apply_video_guardrails(
    expected_segment_id: &str,
    base_text: &str,
    orig: &str,
    has_cloud_refinement: bool,
    peak_speech_prob: Option<f32>,
    readonly_context: &[CorrectorContextEntry],
    raw_llm_output: &str,
) -> GuardrailVerdict {
    // Guardrail 1: strip at most one outer code fence, parse JSON or `[seg-XXXXXX]` line,
    // verify segment_id bijection and controlled watermark hallucination discard gate.
    let stripped = strip_single_code_fence(raw_llm_output);

    if stripped.starts_with('{') {
        let payload: LlmCorrectionPayload = match serde_json::from_str(stripped) {
            Ok(p) => p,
            Err(err) => {
                return GuardrailVerdict::Rejected(GuardrailRejectReason::InvalidJson(
                    err.to_string(),
                ));
            }
        };

        if payload.segment_id != expected_segment_id {
            return GuardrailVerdict::Rejected(GuardrailRejectReason::SegmentIdMismatch {
                expected: expected_segment_id.to_owned(),
                got: payload.segment_id,
            });
        }

        if payload.hallucination {
            if let Some(kind) = detect_watermark_hallucination(
                base_text,
                orig,
                has_cloud_refinement,
                peak_speech_prob,
            ) {
                return GuardrailVerdict::Discard(kind);
            }
            return GuardrailVerdict::Rejected(
                GuardrailRejectReason::UnverifiedHallucinationDiscard,
            );
        }

        return validate_corrected_text(
            orig,
            &payload.corrected,
            Some(payload.changed),
            readonly_context,
        );
    }

    let parsed = parse_batch_llm_output(stripped);
    if parsed.is_empty() {
        return GuardrailVerdict::Rejected(GuardrailRejectReason::InvalidJson(
            "expected JSON object or [seg-XXXXXX] line".into(),
        ));
    }
    if let Some(item) = parsed.get(expected_segment_id) {
        return match item {
            BatchParsedItem::Drop => {
                if let Some(kind) = detect_watermark_hallucination(
                    base_text,
                    orig,
                    has_cloud_refinement,
                    peak_speech_prob,
                ) {
                    GuardrailVerdict::Discard(kind)
                } else {
                    GuardrailVerdict::Rejected(
                        GuardrailRejectReason::UnverifiedHallucinationDiscard,
                    )
                }
            }
            BatchParsedItem::Text { corrected, changed } => {
                validate_corrected_text(orig, corrected, *changed, readonly_context)
            }
        };
    }

    let got = parsed.keys().next().cloned().unwrap_or_default();
    GuardrailVerdict::Rejected(GuardrailRejectReason::SegmentIdMismatch {
        expected: expected_segment_id.to_owned(),
        got,
    })
}

/// Convenience wrapper over [`apply_video_guardrails`] with empty context and `base_text == orig`.
pub fn apply_guardrails(
    expected_segment_id: &str,
    orig: &str,
    raw_llm_output: &str,
) -> GuardrailVerdict {
    apply_video_guardrails(
        expected_segment_id,
        orig,
        orig,
        false,
        None,
        &[],
        raw_llm_output,
    )
}

// ============================================================================
// OpenAI-Compatible Chat Completions HTTP Request & Response
// ============================================================================

#[derive(Serialize)]
struct ChatCompletionsRequest<'a> {
    model: &'a str,
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    messages: [ChatMessage<'a>; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<ThinkingControl>,
    #[serde(skip_serializing_if = "Option::is_none")]
    enable_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'static str>,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'static str,
    content: &'a str,
}

#[derive(Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
struct ThinkingControl {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Deserialize)]
struct ChatCompletionsResponse {
    #[serde(default)]
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    content: Option<String>,
}

#[derive(Debug)]
enum CorrectorHttpError {
    AuthFailed(String),
    ModelMissing(String),
    BadRequest(String),
    RateLimited {
        retry_after_ms: Option<u64>,
        message: String,
    },
    Unreachable(String),
    Transient(String),
    Cancelled,
}

fn parse_retry_after_ms(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    let raw = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?.trim();
    if let Ok(secs) = raw.parse::<u64>() {
        return Some(secs.saturating_mul(1000).clamp(100, 60_000));
    }
    if let Ok(secs_f) = raw.parse::<f64>()
        && secs_f.is_finite()
        && secs_f >= 0.0
    {
        return Some(((secs_f * 1000.0) as u64).clamp(100, 60_000));
    }
    None
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

/// Session-cached gateway parameter compatibility flags for adaptive HTTP 400 fallback.
struct CorrectorCapabilities {
    json_object: AtomicBool,
    thinking: AtomicBool,
    extended_thinking: AtomicBool,
    max_tokens: AtomicBool,
    extended_confirmed: AtomicBool,
}

impl CorrectorCapabilities {
    fn new() -> Self {
        Self {
            // Text-line batch protocol (`[seg-XXXXXX] ...`) must NOT force `json_object`.
            json_object: AtomicBool::new(false),
            thinking: AtomicBool::new(true),
            extended_thinking: AtomicBool::new(true),
            max_tokens: AtomicBool::new(true),
            extended_confirmed: AtomicBool::new(false),
        }
    }
}

#[inline]
fn error_mentions_thinking(msg: &str) -> bool {
    msg.to_ascii_lowercase().contains("thinking")
}

#[inline]
fn error_mentions_extended_thinking(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("enable_thinking") || lower.contains("reasoning_effort")
}

#[inline]
fn error_mentions_max_tokens(msg: &str) -> bool {
    msg.to_ascii_lowercase().contains("max_tokens")
}

#[inline]
fn error_mentions_response_format(msg: &str) -> bool {
    msg.to_ascii_lowercase().contains("response_format")
}

#[allow(clippy::too_many_arguments)]
async fn post_chat_once(
    client: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    segment_id: &str,
    attempt: usize,
    user_json: &str,
    include_response_format: bool,
    include_thinking: bool,
    include_extended_thinking: bool,
    include_max_tokens: bool,
    timeout: Duration,
    cancel: &CancellationToken,
) -> Result<String, CorrectorHttpError> {
    if cancel.is_cancelled() {
        return Err(CorrectorHttpError::Cancelled);
    }

    let started = Instant::now();
    let body = ChatCompletionsRequest {
        model,
        temperature: 0.0,
        max_tokens: include_max_tokens.then_some(CORRECTOR_MAX_TOKENS),
        messages: [
            ChatMessage {
                role: "system",
                content: VIDEO_SYSTEM_PROMPT,
            },
            ChatMessage {
                role: "user",
                content: user_json,
            },
        ],
        response_format: include_response_format.then_some(ResponseFormat {
            kind: "json_object",
        }),
        thinking: include_thinking.then_some(ThinkingControl { kind: "disabled" }),
        enable_thinking: include_extended_thinking.then_some(false),
        reasoning_effort: include_extended_thinking.then_some("none"),
    };

    let req_fut = client
        .post(endpoint)
        .header(reqwest::header::AUTHORIZATION, format!("Bearer {api_key}"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .timeout(timeout)
        .json(&body)
        .send();

    let resp = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(CorrectorHttpError::Cancelled),
        r = req_fut => match r {
            Ok(resp) => resp,
            Err(err) => {
                let elapsed_ms = started.elapsed().as_millis();
                let detail = format_reqwest_error(&err);
                let msg = format!(
                    "segment_id={segment_id} attempt={attempt} elapsed_ms={elapsed_ms} {detail}"
                );
                if err.is_connect() {
                    return Err(CorrectorHttpError::Unreachable(msg));
                }
                return Err(CorrectorHttpError::Transient(msg));
            }
        },
    };

    let status = resp.status();
    let headers = resp.headers().clone();
    let raw_body = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(CorrectorHttpError::Cancelled),
        t = resp.text() => match t {
            Ok(s) => s,
            Err(err) => {
                let elapsed_ms = started.elapsed().as_millis();
                let detail = format_reqwest_error(&err);
                return Err(CorrectorHttpError::Transient(format!(
                    "segment_id={segment_id} attempt={attempt} elapsed_ms={elapsed_ms} {detail}"
                )));
            }
        },
    };

    if !status.is_success() {
        let elapsed_ms = started.elapsed().as_millis();
        let snippet = truncate_chars(raw_body.trim(), 240);
        let msg = format!(
            "HTTP {} (segment_id={segment_id} attempt={attempt} elapsed_ms={elapsed_ms}): {snippet}",
            status.as_u16()
        );
        return Err(match status {
            StatusCode::UNAUTHORIZED
            | StatusCode::PAYMENT_REQUIRED
            | StatusCode::FORBIDDEN => CorrectorHttpError::AuthFailed(msg),
            StatusCode::NOT_FOUND => CorrectorHttpError::ModelMissing(msg),
            StatusCode::BAD_REQUEST => CorrectorHttpError::BadRequest(msg),
            StatusCode::TOO_MANY_REQUESTS => CorrectorHttpError::RateLimited {
                retry_after_ms: parse_retry_after_ms(&headers),
                message: msg,
            },
            _ => CorrectorHttpError::Transient(msg),
        });
    }

    let parsed: ChatCompletionsResponse =
        serde_json::from_str(&raw_body).map_err(|e| CorrectorHttpError::Transient(e.to_string()))?;
    let content = parsed
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.message.content)
        .unwrap_or_default();
    Ok(content)
}

#[allow(clippy::too_many_arguments)]
async fn execute_correction_attempt(
    client: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    segment_id: &str,
    attempt: usize,
    user_json: &str,
    caps: &CorrectorCapabilities,
    timeout: Duration,
    cancel: &CancellationToken,
) -> Result<String, CorrectorHttpError> {
    let deadline = Instant::now() + timeout;

    for _adaptive_step in 0..6 {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining < Duration::from_millis(50) {
            return Err(CorrectorHttpError::Transient(format!(
                "segment_id={segment_id} attempt={attempt} timeout ({timeout:?}) exhausted during HTTP 400 fallback"
            )));
        }

        let try_rf = caps.json_object.load(Ordering::Acquire);
        let try_thinking = caps.thinking.load(Ordering::Acquire);
        let try_ext = caps.extended_thinking.load(Ordering::Acquire);
        let try_max_tokens = caps.max_tokens.load(Ordering::Acquire);

        match post_chat_once(
            client,
            endpoint,
            api_key,
            model,
            segment_id,
            attempt,
            user_json,
            try_rf,
            try_thinking,
            try_ext,
            try_max_tokens,
            remaining,
            cancel,
        )
        .await
        {
            Ok(content) => {
                caps.extended_confirmed.store(true, Ordering::Release);
                return Ok(content);
            }
            Err(CorrectorHttpError::BadRequest(msg)) => {
                // Keyword-targeted independent degradation preserving all other supported fields.
                let mentions_rf = error_mentions_response_format(&msg);
                if try_max_tokens && error_mentions_max_tokens(&msg) && !mentions_rf {
                    caps.max_tokens.store(false, Ordering::Release);
                    continue;
                }
                if try_ext && error_mentions_extended_thinking(&msg) && !mentions_rf {
                    caps.extended_thinking.store(false, Ordering::Release);
                    continue;
                }
                if try_thinking && error_mentions_thinking(&msg) && !mentions_rf {
                    caps.thinking.store(false, Ordering::Release);
                    caps.extended_thinking.store(false, Ordering::Release);
                    continue;
                }
                if try_rf && mentions_rf {
                    caps.json_object.store(false, Ordering::Release);
                    continue;
                }
                // Generic HTTP 400 fallback sequence before first HTTP 200 confirmation:
                // enable_thinking/reasoning_effort -> response_format -> thinking -> max_tokens.
                if !caps.extended_confirmed.load(Ordering::Acquire) {
                    if try_ext {
                        caps.extended_thinking.store(false, Ordering::Release);
                        continue;
                    }
                    if try_rf {
                        caps.json_object.store(false, Ordering::Release);
                        continue;
                    }
                    if try_thinking {
                        caps.thinking.store(false, Ordering::Release);
                        continue;
                    }
                    if try_max_tokens {
                        caps.max_tokens.store(false, Ordering::Release);
                        continue;
                    }
                } else if try_rf {
                    caps.json_object.store(false, Ordering::Release);
                    continue;
                }
                return Err(CorrectorHttpError::BadRequest(msg));
            }
            other => return other,
        }
    }

    Err(CorrectorHttpError::BadRequest(format!(
        "HTTP 400 (segment_id={segment_id} attempt={attempt}): exhausted adaptive fallback steps"
    )))
}

/// Format a cross-sentence micro-batch user prompt with read-only preceding context
/// and `[seg-XXXXXX] text` target lines.
pub fn format_batch_user_prompt(
    readonly_context: &[CorrectorContextEntry],
    targets: &[(&str, &str)],
) -> String {
    format_batch_user_prompt_with_glossary(readonly_context, &[], targets)
}

/// Format the cross-sentence micro-batch user prompt with an optional `[GLOSSARY]` block carrying
/// the same unified hotword list used by stage-1 ASR.
///
/// With an empty glossary the output is byte-identical to the legacy
/// [`format_batch_user_prompt`] body; the system prompt itself is never touched (prefix cache).
pub fn format_batch_user_prompt_with_glossary(
    readonly_context: &[CorrectorContextEntry],
    hotwords: &[String],
    targets: &[(&str, &str)],
) -> String {
    let mut out = String::new();
    if !hotwords.is_empty() {
        out.push_str("[GLOSSARY]\n");
        out.push_str(
            &hotwords
                .iter()
                .map(|word| word.trim())
                .filter(|word| !word.is_empty())
                .collect::<Vec<_>>()
                .join(", "),
        );
        out.push('\n');
    }
    out.push_str("[CONTEXT]\n");
    if readonly_context.is_empty() {
        out.push_str("(无)\n");
    } else {
        for entry in readonly_context {
            out.push('[');
            out.push_str(&entry.segment_id);
            out.push_str("] ");
            out.push_str(entry.text.trim());
            out.push('\n');
        }
    }
    out.push_str("\n[TARGET]\n");
    for &(segment_id, source_text) in targets {
        out.push('[');
        out.push_str(segment_id);
        out.push_str("] ");
        out.push_str(source_text.trim());
        out.push('\n');
    }
    out
}

#[allow(clippy::too_many_arguments)]
async fn execute_batch_correction_http(
    client: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    batch_label: &str,
    hotwords: &[String],
    targets: &[(&str, &str)],
    readonly_context: &[CorrectorContextEntry],
    caps: &CorrectorCapabilities,
    timeout: Duration,
    cancel: &CancellationToken,
) -> Result<String, CorrectorHttpError> {
    let user_prompt = format_batch_user_prompt_with_glossary(readonly_context, hotwords, targets);

    let max_attempts = 1 + CORRECTOR_MAX_TRANSIENT_RETRIES;
    for attempt in 1..=max_attempts {
        match execute_correction_attempt(
            client,
            endpoint,
            api_key,
            model,
            batch_label,
            attempt,
            &user_prompt,
            caps,
            timeout,
            cancel,
        )
        .await
        {
            Ok(content) => return Ok(content),
            Err(CorrectorHttpError::Transient(msg)) if attempt < max_attempts => {
                eprintln!(
                    "stenel-audio-corrector: transient failure retrying ({attempt}/{max_attempts}, backoff={}ms): {msg}",
                    CORRECTOR_RETRY_BACKOFF.as_millis()
                );
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Err(CorrectorHttpError::Cancelled),
                    _ = tokio::time::sleep(CORRECTOR_RETRY_BACKOFF) => {}
                }
            }
            other => return other,
        }
    }
    unreachable!("max_attempts >= 1 guarantees loop returns")
}

// ============================================================================
// Non-Blocking Bounded Queue Handle + Single-Utterance Concurrent Actor
// ============================================================================

#[derive(Debug, Clone)]
struct PendingUtterance {
    segment_id: String,
    base_text: String,
    source_text: String,
    has_cloud_refinement: bool,
    peak_speech_prob: Option<f32>,
    source_origin: CorrectorContextOrigin,
}

struct SharedState {
    pending: VecDeque<PendingUtterance>,
    dropped: VecDeque<PendingUtterance>,
    closed: bool,
}

/// Non-blocking, cloneable handle for feeding utterances into [`CorrectorActor`].
#[derive(Clone)]
pub struct CorrectorHandle {
    shared: Arc<Mutex<SharedState>>,
    context: Arc<Mutex<ContextRingBuffer>>,
    notify: Arc<Notify>,
    client: reqwest::Client,
    api_base: String,
}

impl CorrectorHandle {
    /// Non-blocking enqueue of a cloud-only `AsrEvent::UtteranceFinal` into the bounded queue
    /// (capacity `CORRECTOR_QUEUE_CAPACITY` = 24).
    pub fn try_enqueue(&self, event: AsrEvent) -> bool {
        let AsrEvent::UtteranceFinal {
            segment_id, text, ..
        } = event
        else {
            return false;
        };
        if text.trim().is_empty() {
            return false;
        }
        self.enqueue_pending(PendingUtterance {
            segment_id,
            base_text: text.clone(),
            source_text: text,
            has_cloud_refinement: false,
            peak_speech_prob: None,
            source_origin: CorrectorContextOrigin::Asr,
        })
    }

    /// Non-blocking enqueue for hybrid dual-pass refinement (`base_text` vs `source_text`).
    pub fn try_enqueue_hybrid(
        &self,
        segment_id: String,
        base_text: String,
        source_text: String,
        has_cloud_refinement: bool,
    ) -> bool {
        self.try_enqueue_input(CorrectorInput {
            segment_id,
            base_text,
            source_text,
            has_cloud_refinement,
            peak_speech_prob: None,
        })
    }

    /// Non-blocking enqueue accepting the full video-domain [`CorrectorInput`] (including optional
    /// `peak_speech_prob` for outro watermark hallucination corroboration).
    pub fn try_enqueue_input(&self, input: CorrectorInput) -> bool {
        if input.base_text.trim().is_empty() && input.source_text.trim().is_empty() {
            return false;
        }
        let (effective_source, effective_has_cloud) = if input.source_text.trim().is_empty() {
            (input.base_text.clone(), false)
        } else {
            (input.source_text, input.has_cloud_refinement)
        };
        let source_origin = if effective_has_cloud {
            CorrectorContextOrigin::Asr
        } else {
            CorrectorContextOrigin::LocalDraft
        };
        self.enqueue_pending(PendingUtterance {
            segment_id: input.segment_id,
            base_text: input.base_text,
            source_text: effective_source,
            has_cloud_refinement: effective_has_cloud,
            peak_speech_prob: input.peak_speech_prob,
            source_origin,
        })
    }

    fn enqueue_pending(&self, item: PendingUtterance) -> bool {
        let seg_for_ctx = item.segment_id.clone();
        let src_for_ctx = item.source_text.clone();
        let origin_for_ctx = item.source_origin;
        let is_watermark = detect_watermark_hallucination(
            &item.base_text,
            &item.source_text,
            item.has_cloud_refinement,
            item.peak_speech_prob,
        )
        .is_some();

        let evicted_log = {
            let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            if guard.closed {
                return false;
            }
            let evicted = if guard.pending.len() >= CORRECTOR_QUEUE_CAPACITY
                && let Some(oldest) = guard.pending.pop_front()
            {
                let info = (
                    oldest.segment_id.clone(),
                    oldest.has_cloud_refinement,
                    guard.pending.len() + 1,
                );
                guard.dropped.push_back(oldest);
                Some(info)
            } else {
                None
            };
            guard.pending.push_back(item);
            evicted
        };

        if let Some((evicted_seg, has_cloud, queue_len)) = evicted_log {
            eprintln!(
                "stenel-audio-corrector: queue overflow evicted oldest segment_id={evicted_seg} (queue_len={queue_len}, capacity={CORRECTOR_QUEUE_CAPACITY}, incoming={seg_for_ctx}, has_cloud_refinement={has_cloud})"
            );
        }

        // Record non-watermark source_text into shared context ring (never holding both locks).
        if !is_watermark {
            let mut ctx = self.context.lock().unwrap_or_else(|e| e.into_inner());
            ctx.record_with_origin(&seg_for_ctx, &src_for_ctx, origin_for_ctx);
        }

        self.notify.notify_one();
        true
    }

    /// Access the shared context ring buffer (`Arc<Mutex<ContextRingBuffer>>`).
    pub fn shared_context(&self) -> Arc<Mutex<ContextRingBuffer>> {
        Arc::clone(&self.context)
    }

    /// Lightweight TCP+TLS HTTP/1.1 Keep-Alive connection warmup (ignores errors).
    pub async fn warm_connection(&self) {
        warm_http_connection(&self.client, &self.api_base, None).await;
    }

    /// Cancellable TCP+TLS HTTP/1.1 Keep-Alive connection warmup (ignores errors).
    pub async fn warm_connection_cancellable(&self, cancel: &CancellationToken) {
        warm_http_connection(&self.client, &self.api_base, Some(cancel)).await;
    }

    /// Spawn a background cancellable connection warmup task for `start_session`.
    pub fn spawn_warmup(&self, cancel: CancellationToken) -> tokio::task::JoinHandle<()> {
        let client = self.client.clone();
        let api_base = self.api_base.clone();
        tokio::spawn(async move {
            warm_http_connection(&client, &api_base, Some(&cancel)).await;
        })
    }

    /// Signal Stage-2 graceful drain: stop accepting new utterances and exit once queued/in-flight
    /// utterances complete.
    pub fn close(&self) {
        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
        guard.closed = true;
        drop(guard);
        self.notify.notify_one();
    }
}

struct TaskOutcome {
    batch_id: u64,
    batch_label: String,
    items: Vec<PendingUtterance>,
    readonly_context: Vec<CorrectorContextEntry>,
    result: Result<String, CorrectorHttpError>,
}

/// Direct HTTP/1.1 video-domain OpenAI-compatible LLM utterance corrector actor.
pub struct CorrectorActor {
    config: CorrectorConfig,
    endpoint: String,
    client: reqwest::Client,
    shared: Arc<Mutex<SharedState>>,
    context: Arc<Mutex<ContextRingBuffer>>,
    notify: Arc<Notify>,
    cooldown_until_ms: Arc<AtomicU64>,
    paused: Arc<AtomicBool>,
    timeout: Duration,
    default_rate_limit_cooldown_ms: u64,
    batch_max_items: usize,
    batch_max_wait: Duration,
}

impl CorrectorActor {
    /// Construct a `CorrectorActor` and its non-blocking [`CorrectorHandle`] with a fresh
    /// [`ContextRingBuffer`].
    pub fn new(
        config: CorrectorConfig,
        cooldown_until_ms: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
    ) -> Result<(Self, CorrectorHandle), CorrectorInitError> {
        Self::with_shared_context(
            config,
            Arc::new(Mutex::new(ContextRingBuffer::new())),
            cooldown_until_ms,
            paused,
        )
    }

    /// Construct a `CorrectorActor` backed by a session-shared [`ContextRingBuffer`] (allowing
    /// the coordinator, `CloudAsrRefiner`, and `CorrectorActor` to share one non-downgrading ring).
    pub fn with_shared_context(
        config: CorrectorConfig,
        context: Arc<Mutex<ContextRingBuffer>>,
        cooldown_until_ms: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
    ) -> Result<(Self, CorrectorHandle), CorrectorInitError> {
        Self::with_timeout_and_context(
            config,
            context,
            cooldown_until_ms,
            paused,
            CORRECTOR_TIMEOUT,
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
            CORRECTOR_BATCH_MAX_ITEMS,
            CORRECTOR_BATCH_MAX_WAIT,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_timeout_and_context(
        config: CorrectorConfig,
        context: Arc<Mutex<ContextRingBuffer>>,
        cooldown_until_ms: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
        timeout: Duration,
        default_rate_limit_cooldown_ms: u64,
        batch_max_items: usize,
        batch_max_wait: Duration,
    ) -> Result<(Self, CorrectorHandle), CorrectorInitError> {
        let endpoint = build_chat_completions_url(&config.api_base);
        let client = build_http_client(&config.api_base)?;
        let shared = Arc::new(Mutex::new(SharedState {
            pending: VecDeque::with_capacity(CORRECTOR_QUEUE_CAPACITY),
            dropped: VecDeque::new(),
            closed: false,
        }));
        let notify = Arc::new(Notify::new());
        let handle = CorrectorHandle {
            shared: Arc::clone(&shared),
            context: Arc::clone(&context),
            notify: Arc::clone(&notify),
            client: client.clone(),
            api_base: config.api_base.clone(),
        };
        let actor = Self {
            config,
            endpoint,
            client,
            shared,
            context,
            notify,
            cooldown_until_ms,
            paused,
            timeout,
            default_rate_limit_cooldown_ms,
            batch_max_items: batch_max_items.max(1),
            batch_max_wait,
        };
        Ok((actor, handle))
    }

    /// Lightweight TCP+TLS HTTP/1.1 Keep-Alive connection warmup (ignores errors).
    pub async fn warm_connection(&self) {
        warm_http_connection(&self.client, &self.config.api_base, None).await;
    }

    /// Cancellable TCP+TLS HTTP/1.1 Keep-Alive connection warmup (ignores errors).
    pub async fn warm_connection_cancellable(&self, cancel: &CancellationToken) {
        warm_http_connection(&self.client, &self.config.api_base, Some(cancel)).await;
    }

    /// Spawn a background cancellable connection warmup task for `start_session`.
    pub fn spawn_warmup(&self, cancel: CancellationToken) -> tokio::task::JoinHandle<()> {
        let client = self.client.clone();
        let api_base = self.config.api_base.clone();
        tokio::spawn(async move {
            warm_http_connection(&client, &api_base, Some(&cancel)).await;
        })
    }

    /// Run the corrector actor until `handle.close()` drains all queued/in-flight work
    /// or `cancel` is triggered.
    ///
    /// On `cancel` (e.g. Stage-2 graceful drain 8 s cap or immediate stop), first harvests any
    /// already-completed LLM outcomes sitting in `res_rx`, then flushes ALL remaining `dropped`,
    /// `in_flight_meta`, and `pending` entries via [`emit_source_fallback`] so completed cloud ASR
    /// refinements are never discarded.
    pub async fn run(self, event_tx: mpsc::Sender<CorrectorEvent>, cancel: CancellationToken) {
        let semaphore = Arc::new(Semaphore::new(CORRECTOR_MAX_CONCURRENCY));
        let caps = Arc::new(CorrectorCapabilities::new());
        let (res_tx, mut res_rx) = mpsc::unbounded_channel::<TaskOutcome>();

        let mut in_flight: usize = 0;
        let mut next_batch_id: u64 = 1;
        let mut in_flight_meta: HashMap<u64, Vec<PendingUtterance>> = HashMap::new();
        let mut batch_buf: Vec<PendingUtterance> = Vec::with_capacity(self.batch_max_items);
        let mut batch_deadline: Option<Instant> = None;
        let mut health = CorrectorHealth::Ready;
        let mut cancelled = false;

        loop {
            // 1. Emit fallback corrections immediately for any oldest items evicted by queue overflow.
            let evicted: Vec<PendingUtterance> = {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.dropped.drain(..).collect()
            };
            for item in evicted {
                if emit_item_fallback(&event_tx, &self.context, item)
                    .await
                    .is_err()
                {
                    return;
                }
            }

            if cancel.is_cancelled() {
                cancelled = true;
                break;
            }

            // 2. If paused (401/402/403/404 circuit-breaker), immediately drain buffered + pending
            //    via unified fallback (preserving cloud refinement when present).
            if self.paused.load(Ordering::Acquire) {
                batch_deadline = None;
                for item in batch_buf.drain(..) {
                    if emit_item_fallback(&event_tx, &self.context, item)
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                let drained: Vec<PendingUtterance> = {
                    let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                    guard.pending.drain(..).collect()
                };
                for item in drained {
                    if emit_item_fallback(&event_tx, &self.context, item)
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
            }

            // 3. Collect pending utterances into micro-batches (1..=4 items / <= 2.5 s) and
            //    dispatch up to Semaphore(4) concurrency limit.
            loop {
                if cancel.is_cancelled() {
                    cancelled = true;
                    break;
                }
                if self.paused.load(Ordering::Acquire) {
                    break;
                }

                // If D4 429 cooldown is active, flush any buffered + pending items via fallback.
                if is_in_cooldown(&self.cooldown_until_ms) {
                    batch_deadline = None;
                    for item in batch_buf.drain(..) {
                        if emit_item_fallback(&event_tx, &self.context, item)
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    let next_item = {
                        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                        guard.pending.pop_front()
                    };
                    let Some(item) = next_item else {
                        break;
                    };
                    if emit_item_fallback(&event_tx, &self.context, item)
                        .await
                        .is_err()
                    {
                        return;
                    }
                    continue;
                }

                // Fill `batch_buf` up to `self.batch_max_items`.
                while batch_buf.len() < self.batch_max_items {
                    let next_item = {
                        let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                        guard.pending.pop_front()
                    };
                    let Some(item) = next_item else {
                        break;
                    };

                    // Deterministic pre-check for unambiguous BGM / outro watermark hallucinations:
                    // silently drop with zero LLM token cost and purge from context ring.
                    if let Some(kind) = detect_watermark_hallucination(
                        &item.base_text,
                        &item.source_text,
                        item.has_cloud_refinement,
                        item.peak_speech_prob,
                    ) {
                        eprintln!(
                            "stenel-audio-corrector: deterministic watermark pre-check dropped {} ({kind:?})",
                            item.segment_id
                        );
                        {
                            let mut ctx = self.context.lock().unwrap_or_else(|e| e.into_inner());
                            ctx.remove_segment(&item.segment_id);
                        }
                        if event_tx
                            .send(CorrectorEvent::Correction {
                                segment_id: item.segment_id,
                                revision: 101,
                                base_text: item.base_text,
                                corrected_text: String::new(),
                                changed: true,
                                drop: true,
                            })
                            .await
                            .is_err()
                        {
                            return;
                        }
                        continue;
                    }

                    if batch_buf.is_empty() {
                        batch_deadline = Some(Instant::now() + self.batch_max_wait);
                    }
                    batch_buf.push(item);
                }

                let closed_and_empty = {
                    let guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                    guard.closed && guard.pending.is_empty()
                };
                let deadline_reached = batch_deadline.is_some_and(|d| Instant::now() >= d);
                let should_flush = !batch_buf.is_empty()
                    && (batch_buf.len() >= self.batch_max_items
                        || closed_and_empty
                        || deadline_reached);

                if !should_flush || in_flight >= CORRECTOR_MAX_CONCURRENCY {
                    break;
                }

                let Ok(permit) = semaphore.clone().try_acquire_owned() else {
                    break;
                };

                let batch_items: Vec<PendingUtterance> = batch_buf.drain(..).collect();
                batch_deadline = None;

                let readonly_context = {
                    let mut ctx = self.context.lock().unwrap_or_else(|e| e.into_inner());
                    for item in &batch_items {
                        ctx.record_with_origin(
                            &item.segment_id,
                            &item.source_text,
                            item.source_origin,
                        );
                    }
                    ctx.select_strictly_preceding_high_precision(&batch_items[0].segment_id)
                };

                let batch_id = next_batch_id;
                next_batch_id = next_batch_id.saturating_add(1);
                let batch_label = if batch_items.len() == 1 {
                    batch_items[0].segment_id.clone()
                } else {
                    format!(
                        "{}..{}({})",
                        batch_items[0].segment_id,
                        batch_items.last().unwrap().segment_id,
                        batch_items.len()
                    )
                };

                in_flight += 1;
                in_flight_meta.insert(batch_id, batch_items.clone());
                let client = self.client.clone();
                let endpoint = self.endpoint.clone();
                let api_key = self.config.api_key.clone();
                let model = self.config.model.clone();
                let hotwords = self.config.hotwords.clone();
                let caps_clone = Arc::clone(&caps);
                let timeout = self.timeout;
                let task_cancel = cancel.clone();
                let tx = res_tx.clone();
                let ctx_for_task = readonly_context.clone();

                tokio::spawn(async move {
                    let target_refs: Vec<(&str, &str)> = batch_items
                        .iter()
                        .map(|it| (it.segment_id.as_str(), it.source_text.as_str()))
                        .collect();
                    let result = execute_batch_correction_http(
                        &client,
                        &endpoint,
                        &api_key,
                        &model,
                        &batch_label,
                        &hotwords,
                        &target_refs,
                        &ctx_for_task,
                        &caps_clone,
                        timeout,
                        &task_cancel,
                    )
                    .await;
                    // Release concurrency permit strictly BEFORE waking the actor via `tx.send`.
                    drop(permit);
                    let _ = tx.send(TaskOutcome {
                        batch_id,
                        batch_label,
                        items: batch_items,
                        readonly_context: ctx_for_task,
                        result,
                    });
                });
            }

            if cancelled {
                break;
            }

            // 4. Exit cleanly once closed and fully drained.
            let done = {
                let guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.closed
                    && guard.pending.is_empty()
                    && guard.dropped.is_empty()
                    && batch_buf.is_empty()
                    && in_flight == 0
            };
            if done {
                break;
            }

            let sleep_deadline = batch_deadline.filter(|_| {
                !batch_buf.is_empty()
                    && !self.paused.load(Ordering::Acquire)
                    && in_flight < CORRECTOR_MAX_CONCURRENCY
            });

            tokio::select! {
                biased;

                _ = cancel.cancelled() => {
                    cancelled = true;
                    break;
                }

                maybe_res = res_rx.recv() => {
                    let Some(outcome) = maybe_res else { break };
                    in_flight = in_flight.saturating_sub(1);
                    in_flight_meta.remove(&outcome.batch_id);

                    match outcome.result {
                        Ok(raw_content) => {
                            if health == CorrectorHealth::Degraded && !self.paused.load(Ordering::Acquire) {
                                health = CorrectorHealth::Ready;
                                let _ = event_tx.send(CorrectorEvent::StateChanged(CorrectorHealth::Ready)).await;
                            }
                            if emit_llm_batch_verdicts(
                                &event_tx,
                                &self.context,
                                outcome.items,
                                &outcome.readonly_context,
                                &raw_content,
                            ).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::AuthFailed(message)) => {
                            let was_paused = self.paused.swap(true, Ordering::AcqRel);
                            if !was_paused {
                                if health != CorrectorHealth::Degraded {
                                    health = CorrectorHealth::Degraded;
                                    let _ = event_tx.send(CorrectorEvent::StateChanged(CorrectorHealth::Degraded)).await;
                                }
                                let _ = event_tx.send(CorrectorEvent::Error {
                                    code: ERR_CORRECTOR_AUTH_FAILED.to_owned(),
                                    fatal: false,
                                    message,
                                }).await;
                            }
                            if emit_batch_fallback(&event_tx, outcome.items).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::ModelMissing(message)) => {
                            let was_paused = self.paused.swap(true, Ordering::AcqRel);
                            if !was_paused {
                                if health != CorrectorHealth::Degraded {
                                    health = CorrectorHealth::Degraded;
                                    let _ = event_tx.send(CorrectorEvent::StateChanged(CorrectorHealth::Degraded)).await;
                                }
                                let _ = event_tx.send(CorrectorEvent::Error {
                                    code: ERR_CORRECTOR_MODEL_MISSING.to_owned(),
                                    fatal: false,
                                    message,
                                }).await;
                            }
                            if emit_batch_fallback(&event_tx, outcome.items).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::BadRequest(message)) => {
                            eprintln!(
                                "stenel-audio-corrector: bad request after fallback (batch={}): {message}",
                                outcome.batch_label
                            );
                            let _ = event_tx.send(CorrectorEvent::Error {
                                code: ERR_CORRECTOR_BAD_REQUEST.to_owned(),
                                fatal: false,
                                message,
                            }).await;
                            if emit_batch_fallback(&event_tx, outcome.items).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::RateLimited { retry_after_ms, message }) => {
                            let cd_ms = retry_after_ms.unwrap_or(self.default_rate_limit_cooldown_ms);
                            record_cooldown(&self.cooldown_until_ms, cd_ms);
                            eprintln!(
                                "stenel-audio-corrector: rate limited (batch={}, cooldown_ms={cd_ms}): {message}",
                                outcome.batch_label
                            );
                            if emit_batch_fallback(&event_tx, outcome.items).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::Unreachable(message)) => {
                            eprintln!(
                                "stenel-audio-corrector: unreachable (batch={}): {message}",
                                outcome.batch_label
                            );
                            if health != CorrectorHealth::Degraded {
                                health = CorrectorHealth::Degraded;
                                let _ = event_tx.send(CorrectorEvent::StateChanged(CorrectorHealth::Degraded)).await;
                                let _ = event_tx.send(CorrectorEvent::Error {
                                    code: ERR_CORRECTOR_UNREACHABLE.to_owned(),
                                    fatal: false,
                                    message,
                                }).await;
                            }
                            if emit_batch_fallback(&event_tx, outcome.items).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::Transient(message)) => {
                            eprintln!(
                                "stenel-audio-corrector: transient error exhausted retries (batch={}): {message}",
                                outcome.batch_label
                            );
                            if emit_batch_fallback(&event_tx, outcome.items).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::Cancelled) => {
                            if emit_batch_fallback(&event_tx, outcome.items).await.is_err() {
                                return;
                            }
                        }
                    }
                }

                _ = tokio::time::sleep_until(tokio::time::Instant::from_std(sleep_deadline.unwrap_or_else(Instant::now))), if sleep_deadline.is_some() => {}

                _ = self.notify.notified() => {}
            }
        }

        // Stage-2 cancellation flush: harvest all already-completed LLM outcomes sitting in
        // `res_rx`, then flush ALL remaining `dropped`, `in_flight_meta`, `batch_buf`, and
        // `pending` entries so already-completed cloud ASR refinements are never discarded.
        if cancelled {
            while let Ok(outcome) = res_rx.try_recv() {
                if let Ok(raw_content) = outcome.result {
                    in_flight_meta.remove(&outcome.batch_id);
                    if emit_llm_batch_verdicts(
                        &event_tx,
                        &self.context,
                        outcome.items,
                        &outcome.readonly_context,
                        &raw_content,
                    )
                    .await
                    .is_err()
                    {
                        return;
                    }
                }
            }

            let (dropped_items, pending_items): (Vec<PendingUtterance>, Vec<PendingUtterance>) = {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.closed = true;
                (
                    guard.dropped.drain(..).collect(),
                    guard.pending.drain(..).collect(),
                )
            };
            let mut in_flight_items: Vec<PendingUtterance> =
                in_flight_meta.into_values().flatten().collect();
            in_flight_items.sort_by(|a, b| {
                parse_segment_seq(&a.segment_id)
                    .cmp(&parse_segment_seq(&b.segment_id))
                    .then_with(|| a.segment_id.cmp(&b.segment_id))
            });

            let mut flush_items = Vec::with_capacity(
                dropped_items.len()
                    + in_flight_items.len()
                    + batch_buf.len()
                    + pending_items.len(),
            );
            flush_items.extend(dropped_items);
            flush_items.extend(in_flight_items);
            flush_items.extend(batch_buf);
            flush_items.extend(pending_items);

            if !flush_items.is_empty() {
                let cloud_count = flush_items
                    .iter()
                    .filter(|it| {
                        it.has_cloud_refinement
                            && !it.source_text.trim().is_empty()
                            && it.source_text.trim() != it.base_text.trim()
                    })
                    .count();
                eprintln!(
                    "stenel-audio-corrector: cancelled with {} unfinished item(s) ({cloud_count} with cloud refinement); flushing source fallbacks before exit",
                    flush_items.len()
                );
            }

            for item in flush_items {
                if emit_item_fallback(&event_tx, &self.context, item)
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }
    }
}

async fn emit_batch_fallback(
    event_tx: &mpsc::Sender<CorrectorEvent>,
    items: Vec<PendingUtterance>,
) -> Result<(), mpsc::error::SendError<CorrectorEvent>> {
    for item in items {
        emit_source_fallback(
            event_tx,
            item.segment_id,
            item.base_text,
            item.source_text,
            item.has_cloud_refinement,
        )
        .await?;
    }
    Ok(())
}

async fn emit_llm_batch_verdicts(
    event_tx: &mpsc::Sender<CorrectorEvent>,
    context: &Arc<Mutex<ContextRingBuffer>>,
    items: Vec<PendingUtterance>,
    readonly_context: &[CorrectorContextEntry],
    raw_content: &str,
) -> Result<(), mpsc::error::SendError<CorrectorEvent>> {
    let parsed = parse_batch_llm_output(raw_content);
    let mut rolling_context = readonly_context.to_vec();

    for item in items {
        let verdict = match parsed.get(&item.segment_id) {
            Some(BatchParsedItem::Drop) => {
                if let Some(kind) = detect_watermark_hallucination(
                    &item.base_text,
                    &item.source_text,
                    item.has_cloud_refinement,
                    item.peak_speech_prob,
                ) {
                    GuardrailVerdict::Discard(kind)
                } else {
                    GuardrailVerdict::Rejected(
                        GuardrailRejectReason::UnverifiedHallucinationDiscard,
                    )
                }
            }
            Some(BatchParsedItem::Text { corrected, changed }) => {
                validate_corrected_text(&item.source_text, corrected, *changed, &rolling_context)
            }
            None => {
                eprintln!(
                    "stenel-audio-corrector: batch response missing {}; falling back to source",
                    item.segment_id
                );
                GuardrailVerdict::Unchanged
            }
        };

        let mut committed_for_rolling = item.source_text.clone();
        match verdict {
            GuardrailVerdict::Accepted(llm_corrected) => {
                {
                    let mut ctx = context.lock().unwrap_or_else(|e| e.into_inner());
                    ctx.record_corrected(&item.segment_id, &llm_corrected);
                }
                committed_for_rolling = llm_corrected.clone();
                let changed = llm_corrected.trim() != item.base_text.trim();
                let corrected_text = if changed {
                    llm_corrected
                } else {
                    item.base_text.clone()
                };
                event_tx
                    .send(CorrectorEvent::Correction {
                        segment_id: item.segment_id.clone(),
                        revision: 101,
                        base_text: item.base_text,
                        corrected_text,
                        changed,
                        drop: false,
                    })
                    .await?;
            }
            GuardrailVerdict::Discard(kind) => {
                eprintln!(
                    "stenel-audio-corrector: verified watermark hallucination dropped {} ({kind:?})",
                    item.segment_id
                );
                {
                    let mut ctx = context.lock().unwrap_or_else(|e| e.into_inner());
                    ctx.remove_segment(&item.segment_id);
                }
                event_tx
                    .send(CorrectorEvent::Correction {
                        segment_id: item.segment_id,
                        revision: 101,
                        base_text: item.base_text,
                        corrected_text: String::new(),
                        changed: true,
                        drop: true,
                    })
                    .await?;
                continue;
            }
            GuardrailVerdict::Unchanged => {
                emit_source_fallback(
                    event_tx,
                    item.segment_id.clone(),
                    item.base_text,
                    item.source_text,
                    item.has_cloud_refinement,
                )
                .await?;
            }
            GuardrailVerdict::Rejected(reason) => {
                eprintln!(
                    "stenel-audio-corrector: guardrail blocked {}: {reason:?}",
                    item.segment_id
                );
                emit_source_fallback(
                    event_tx,
                    item.segment_id.clone(),
                    item.base_text,
                    item.source_text,
                    item.has_cloud_refinement,
                )
                .await?;
            }
        }

        rolling_context.push(CorrectorContextEntry {
            segment_id: item.segment_id,
            origin: item.source_origin,
            text: committed_for_rolling,
        });
    }

    Ok(())
}

async fn emit_item_fallback(
    event_tx: &mpsc::Sender<CorrectorEvent>,
    context: &Arc<Mutex<ContextRingBuffer>>,
    item: PendingUtterance,
) -> Result<(), mpsc::error::SendError<CorrectorEvent>> {
    if detect_watermark_hallucination(
        &item.base_text,
        &item.source_text,
        item.has_cloud_refinement,
        item.peak_speech_prob,
    )
    .is_some()
    {
        {
            let mut ctx = context.lock().unwrap_or_else(|e| e.into_inner());
            ctx.remove_segment(&item.segment_id);
        }
        return event_tx
            .send(CorrectorEvent::Correction {
                segment_id: item.segment_id,
                revision: 101,
                base_text: item.base_text,
                corrected_text: String::new(),
                changed: true,
                drop: true,
            })
            .await;
    }
    emit_source_fallback(
        event_tx,
        item.segment_id,
        item.base_text,
        item.source_text,
        item.has_cloud_refinement,
    )
    .await
}

/// Build a fallback `CorrectorEvent::Correction` preserving cloud ASR refinement when present
/// (also used when `correction_model = None` for single-step cloud ASR refinement).
pub fn build_source_fallback_correction(
    segment_id: String,
    base_text: String,
    source_text: String,
    has_cloud_refinement: bool,
) -> CorrectorEvent {
    let source_trimmed = source_text.trim();
    if has_cloud_refinement && !source_trimmed.is_empty() && source_trimmed != base_text.trim() {
        CorrectorEvent::Correction {
            segment_id,
            revision: 101,
            base_text,
            corrected_text: source_trimmed.to_owned(),
            changed: true,
            drop: false,
        }
    } else {
        CorrectorEvent::Correction {
            segment_id,
            revision: 101,
            corrected_text: base_text.clone(),
            base_text,
            changed: false,
            drop: false,
        }
    }
}

async fn emit_source_fallback(
    event_tx: &mpsc::Sender<CorrectorEvent>,
    segment_id: String,
    base_text: String,
    source_text: String,
    has_cloud_refinement: bool,
) -> Result<(), mpsc::error::SendError<CorrectorEvent>> {
    event_tx
        .send(build_source_fallback_correction(
            segment_id,
            base_text,
            source_text,
            has_cloud_refinement,
        ))
        .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::ErrorKind;
    use std::sync::atomic::AtomicUsize;
    use tokio::net::{TcpListener, TcpStream};

    struct RecordedHttpRequest {
        method: String,
        path: String,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    }

    struct MockHttpResponse {
        status: u16,
        reason: &'static str,
        extra_headers: Vec<(String, String)>,
        body: String,
        delay: Duration,
    }

    impl MockHttpResponse {
        fn json(status: u16, body: impl Into<String>) -> Self {
            Self {
                status,
                reason: match status {
                    200 => "OK",
                    400 => "Bad Request",
                    401 => "Unauthorized",
                    402 => "Payment Required",
                    403 => "Forbidden",
                    404 => "Not Found",
                    429 => "Too Many Requests",
                    500 => "Internal Server Error",
                    _ => "Status",
                },
                extra_headers: Vec::new(),
                body: body.into(),
                delay: Duration::ZERO,
            }
        }

        fn with_delay(mut self, delay: Duration) -> Self {
            self.delay = delay;
            self
        }

        fn with_header(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
            self.extra_headers.push((k.into(), v.into()));
            self
        }
    }

    fn openai_chat_json(content: &str) -> String {
        serde_json::json!({
            "id": "chatcmpl-test",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content
                }
            }]
        })
        .to_string()
    }

    async fn read_http_request(stream: &TcpStream) -> Option<RecordedHttpRequest> {
        let mut buf = Vec::with_capacity(4096);
        let mut tmp = [0u8; 8192];
        let header_end;
        loop {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = pos + 4;
                break;
            }
            stream.readable().await.ok()?;
            match stream.try_read(&mut tmp) {
                Ok(0) => return None,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(e) if e.kind() == ErrorKind::WouldBlock => continue,
                Err(_) => return None,
            }
        }

        let header_str = String::from_utf8_lossy(&buf[..header_end - 4]);
        let mut lines = header_str.split("\r\n");
        let req_line = lines.next()?;
        let mut req_parts = req_line.split_whitespace();
        let method = req_parts.next()?.to_owned();
        let path = req_parts.next()?.to_owned();

        let mut headers = HashMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
            }
        }

        let content_len: usize = headers
            .get("content-length")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);

        while buf.len() < header_end + content_len {
            stream.readable().await.ok()?;
            match stream.try_read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(e) if e.kind() == ErrorKind::WouldBlock => continue,
                Err(_) => return None,
            }
        }

        let body = buf[header_end..buf.len().min(header_end + content_len)].to_vec();
        Some(RecordedHttpRequest {
            method,
            path,
            headers,
            body,
        })
    }

    async fn write_all_tcp(stream: &TcpStream, data: &[u8]) {
        let mut offset = 0;
        while offset < data.len() {
            if stream.writable().await.is_err() {
                return;
            }
            match stream.try_write(&data[offset..]) {
                Ok(0) => return,
                Ok(n) => offset += n,
                Err(e) if e.kind() == ErrorKind::WouldBlock => continue,
                Err(_) => return,
            }
        }
    }

    async fn spawn_mock_llm_server<F>(
        handler: F,
    ) -> (String, CancellationToken, tokio::task::JoinHandle<()>)
    where
        F: Fn(RecordedHttpRequest) -> MockHttpResponse + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock llm");
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let stop = CancellationToken::new();
        let stop_bg = stop.clone();
        let handler = Arc::new(handler);

        let handle = tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = stop_bg.cancelled() => break,
                    res = listener.accept() => {
                        let Ok((stream, _)) = res else { break };
                        let h = Arc::clone(&handler);
                        tokio::spawn(async move {
                            let Some(req) = read_http_request(&stream).await else { return };
                            let resp = h(req);
                            if !resp.delay.is_zero() {
                                tokio::time::sleep(resp.delay).await;
                            }
                            let mut raw = format!(
                                "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
                                resp.status,
                                resp.reason,
                                resp.body.len(),
                            );
                            for (k, v) in &resp.extra_headers {
                                raw.push_str(&format!("{k}: {v}\r\n"));
                            }
                            raw.push_str("\r\n");
                            raw.push_str(&resp.body);
                            write_all_tcp(&stream, raw.as_bytes()).await;
                        });
                    }
                }
            }
        });

        (base_url, stop, handle)
    }

    #[test]
    fn config_optional_model_url_and_api_key_redaction() {
        assert!(CorrectorConfig::from_optional_model("https://ai.ctaigw.cn", "k", None).is_none());
        assert!(
            CorrectorConfig::from_optional_model("https://ai.ctaigw.cn", "k", Some("  ".into()))
                .is_none()
        );
        let cfg = CorrectorConfig::from_optional_model(
            "https://ai.ctaigw.cn",
            "sk-secret-llm-key",
            Some(DEFAULT_CORRECTION_MODEL.into()),
        )
        .unwrap();
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("sk-secret-llm-key"));
        assert!(dbg.contains("<redacted>"));

        assert_eq!(
            build_chat_completions_url("https://ai.ctaigw.cn"),
            "https://ai.ctaigw.cn/v1/chat/completions"
        );
        assert_eq!(
            build_chat_completions_url("https://ai.ctaigw.cn/v1/"),
            "https://ai.ctaigw.cn/v1/chat/completions"
        );
    }

    #[test]
    fn context_ring_enforces_32_cap_non_downgrading_and_excludes_local_draft() {
        let mut ring = ContextRingBuffer::new();
        for seq in 1..=60u64 {
            let sid = format!("seg-{seq:06}");
            ring.record_local_draft(&sid, &format!("rough draft {seq}"));
            if seq % 2 == 0 {
                ring.record_cloud_asr(&sid, &format!("cloud text {seq}"));
            }
        }
        // Strictly capped at 32 entries across long sessions.
        assert!(ring.len() <= CONTEXT_RING_CAPACITY);

        // Non-downgrading provenance: LocalDraft must never overwrite Asr, Asr never overwrites Corrected.
        ring.record_corrected("seg-000058", "corrected 58");
        ring.record_cloud_asr("seg-000058", "older cloud 58");
        ring.record_local_draft("seg-000058", "rough draft 58");

        let ctx = ring.select_strictly_preceding_high_precision("seg-000060");
        assert!(ctx.len() <= MAX_READONLY_CONTEXT_ENTRIES);
        assert!(ctx.iter().all(|e| e.origin >= CorrectorContextOrigin::Asr));
        assert!(ctx.iter().all(|e| e.segment_id != "seg-000060"));
        assert_eq!(ctx.last().unwrap().segment_id, "seg-000058");
        assert_eq!(ctx.last().unwrap().text, "corrected 58");

        // LocalDraft-only segments (odd seqs) never leak into high-precision bias.
        let bias = ring.format_high_precision_bias("seg-000060");
        assert!(!bias.contains("rough draft"));
        assert!(bias.contains("corrected 58"));
    }

    #[test]
    fn guardrail_1_bijection_bare_empty_rejection_and_controlled_watermark_discard() {
        // Segment ID mismatch rejected.
        let v = apply_guardrails(
            "seg-000001",
            "hello",
            r#"{"segment_id":"seg-000002","corrected":"Hello.","changed":true,"hallucination":false}"#,
        );
        assert!(matches!(
            v,
            GuardrailVerdict::Rejected(GuardrailRejectReason::SegmentIdMismatch { .. })
        ));

        // Bare empty string without hallucination=true MUST be rejected (prevents LLM swallowing speech).
        let v_empty = apply_guardrails(
            "seg-000001",
            "这句话不能被静默吞掉",
            r#"{"segment_id":"seg-000001","corrected":"","changed":true,"hallucination":false}"#,
        );
        assert_eq!(
            v_empty,
            GuardrailVerdict::Rejected(GuardrailRejectReason::EmptyCorrected)
        );

        // Closed-set watermark with hallucination=true -> Discard approved.
        for wm in [
            "Subtitles by Amara.org",
            "字幕由 Amara.org 社群提供",
            "优优独播剧场",
            "请不吝点赞订阅转发打赏支持明镜与点点栏目",
            "中文字幕组",
        ] {
            let v = apply_video_guardrails(
                "seg-000010",
                wm,
                wm,
                true,
                Some(0.85),
                &[],
                r#"{"segment_id":"seg-000010","corrected":"","changed":true,"hallucination":true}"#,
            );
            assert_eq!(
                v,
                GuardrailVerdict::Discard(WatermarkMatchKind::ClosedSetTemplate),
                "watermark should discard: {wm}"
            );
        }

        // Alias "drop": true is also accepted when watermark gate corroborates.
        let v_drop_alias = apply_video_guardrails(
            "seg-000011",
            "字幕由某某提供",
            "字幕由某某提供",
            true,
            None,
            &[],
            r#"{"segment_id":"seg-000011","corrected":"","changed":true,"drop":true}"#,
        );
        assert_eq!(
            v_drop_alias,
            GuardrailVerdict::Discard(WatermarkMatchKind::ClosedSetTemplate)
        );

        // Real host speaking "感谢观看" (base matches source, high speech prob) -> MUST NOT drop!
        let v_real_host = apply_video_guardrails(
            "seg-000012",
            "感谢观看",
            "感谢观看。",
            true,
            Some(0.92),
            &[],
            r#"{"segment_id":"seg-000012","corrected":"","changed":true,"hallucination":true}"#,
        );
        assert_eq!(
            v_real_host,
            GuardrailVerdict::Rejected(GuardrailRejectReason::UnverifiedHallucinationDiscard)
        );

        // Pure BGM outro hallucinating "谢谢观看" with empty local draft OR low speech prob -> Discard!
        let v_bgm_outro = apply_video_guardrails(
            "seg-000013",
            "",
            "谢谢观看。",
            true,
            Some(0.55),
            &[],
            r#"{"segment_id":"seg-000013","corrected":"","changed":true,"hallucination":true}"#,
        );
        assert_eq!(
            v_bgm_outro,
            GuardrailVerdict::Discard(WatermarkMatchKind::OutroWithDivergence)
        );

        // Autoregressive BGM repetition loop (>= 18 chars & LZSS ratio > 2.4) -> Discard!
        let loop_text = "谢谢观看谢谢观看谢谢观看谢谢观看谢谢观看";
        assert!(lzss_compression_ratio(loop_text.as_bytes()) > REPETITION_LOOP_RATIO_THRESHOLD);
        let v_loop = apply_video_guardrails(
            "seg-000014",
            loop_text,
            loop_text,
            true,
            Some(0.80),
            &[],
            r#"{"segment_id":"seg-000014","corrected":"","changed":true,"hallucination":true}"#,
        );
        assert_eq!(
            v_loop,
            GuardrailVerdict::Discard(WatermarkMatchKind::AutoregressiveLoop)
        );

        // Deliberate dramatic short repetition ("不，不，不" / "Wait, wait, wait!") MUST NOT be discarded.
        assert_eq!(
            detect_watermark_hallucination("不，不，不", "不，不，不", true, Some(0.90)),
            None
        );
        assert_eq!(
            detect_watermark_hallucination(
                "Wait, wait, wait!",
                "Wait, wait, wait!",
                true,
                Some(0.90)
            ),
            None
        );
    }

    #[test]
    fn guardrail_2_short_line_protection_latin_term_compensation_and_unicode() {
        // 1-3 unit short lines: allow punctuation/homophone fix, block hallucinated expansion.
        let ok_short = apply_guardrails(
            "seg-000001",
            "对",
            r#"{"segment_id":"seg-000001","corrected":"对。","changed":true}"#,
        );
        assert_eq!(ok_short, GuardrailVerdict::Accepted("对。".into()));

        let ok_wait = apply_guardrails(
            "seg-000001",
            "Wait",
            r#"{"segment_id":"seg-000001","corrected":"Wait!","changed":true}"#,
        );
        assert_eq!(ok_wait, GuardrailVerdict::Accepted("Wait!".into()));

        let bad_expand = apply_guardrails(
            "seg-000001",
            "对",
            r#"{"segment_id":"seg-000001","corrected":"对，没错呀！","changed":true}"#,
        );
        assert!(matches!(
            bad_expand,
            GuardrailVerdict::Rejected(GuardrailRejectReason::HallucinationExpansion { .. })
        ));

        // English technical term transliteration restoration must NOT be falsely rejected as truncation:
        // orig = 15 CJK units, corrected = 4 CJK + sqlite(1) + kubernetes(2) = 7.0 raw < 7.5,
        // but +2.0 * 2 new Latin tokens -> 11.0 >= 7.5 -> Accepted!
        let tech_restore = apply_guardrails(
            "seg-000002",
            "这个叫艾斯奎尔来特和库伯内蒂斯",
            r#"{"segment_id":"seg-000002","corrected":"这个叫 SQLite 和 Kubernetes。","changed":true}"#,
        );
        assert_eq!(
            tech_restore,
            GuardrailVerdict::Accepted("这个叫 SQLite 和 Kubernetes。".into())
        );

        // Genuine half-sentence truncation with no Latin term restoration is still blocked.
        let genuine_trunc = apply_guardrails(
            "seg-000003",
            "今天我们主要讲解一下如何在生产环境部署高可用集群并且做好监控告警",
            r#"{"segment_id":"seg-000003","corrected":"今天我们讲解集群部署。","changed":true}"#,
        );
        assert!(matches!(
            genuine_trunc,
            GuardrailVerdict::Rejected(GuardrailRejectReason::ExcessiveTruncation { .. })
        ));

        // Full Unicode alphabetic support: accented Latin & Japanese Kana are tokenized (non-zero units).
        let tokens_unicode = tokenize_semantic("Schrödinger 的 naïve 方程 ありがとう");
        assert!(semantic_unit_count(&tokens_unicode) >= 7.0);
    }

    #[test]
    fn guardrail_3_bidirectional_cantonese_and_mandarin_with_context_and_register_exemptions() {
        // 1. Forward Cantonese -> Mandarin rewrite MUST be blocked.
        let blocked_fwd = apply_guardrails(
            "seg-000001",
            "佢哋唔系咁讲嘅",
            r#"{"segment_id":"seg-000001","corrected":"他们不是这样说的","changed":true}"#,
        );
        assert!(matches!(
            blocked_fwd,
            GuardrailVerdict::Rejected(GuardrailRejectReason::CantoneseToMandarin { .. })
        ));

        // 2. Reverse Mandarin -> Cantonese rewrite in pure Mandarin context MUST be blocked.
        let mandarin_ctx = vec![CorrectorContextEntry {
            segment_id: "seg-000001".into(),
            origin: CorrectorContextOrigin::Asr,
            text: "今天我们来学习数据结构".into(),
        }];
        let blocked_rev = apply_video_guardrails(
            "seg-000002",
            "给他讲一下这个思路",
            "给他讲一下这个思路",
            true,
            None,
            &mandarin_ctx,
            r#"{"segment_id":"seg-000002","corrected":"给佢讲一下呢个思路","changed":true}"#,
        );
        assert!(matches!(
            blocked_rev,
            GuardrailVerdict::Rejected(GuardrailRejectReason::MandarinToCantonese { .. })
        ));

        // 3. Context-aware Cantonese short-sentence homophone repair ("拒地" -> "佢哋", "吴细" -> "唔系")
        //    MUST be allowed when preceding readonly_context is Cantonese!
        let cantonese_ctx = vec![CorrectorContextEntry {
            segment_id: "seg-000001".into(),
            origin: CorrectorContextOrigin::Asr,
            text: "今日我哋睇下呢个视频嘅重点".into(),
        }];
        let ok_canto_fix = apply_video_guardrails(
            "seg-000002",
            "吴细",
            "吴细",
            true,
            None,
            &cantonese_ctx,
            r#"{"segment_id":"seg-000002","corrected":"唔系。","changed":true}"#,
        );
        assert_eq!(ok_canto_fix, GuardrailVerdict::Accepted("唔系。".into()));

        // 4. Cross-register Mandarin / Standard Traditional words ("返", "係", "講", "讲") MUST NOT false-block.
        let ok_mandarin_jiang = apply_guardrails(
            "seg-000003",
            "我们今天讲一下返回值的定义",
            r#"{"segment_id":"seg-000003","corrected":"我们今天说一下回传值的定义。","changed":true}"#,
        );
        assert_eq!(
            ok_mandarin_jiang,
            GuardrailVerdict::Accepted("我们今天说一下回传值的定义。".into())
        );

        let ok_trad_mandarin = apply_guardrails(
            "seg-000004",
            "我們今天講一下關係與返回",
            r#"{"segment_id":"seg-000004","corrected":"我们今天说一下关系与回传。","changed":true}"#,
        );
        assert_eq!(
            ok_trad_mandarin,
            GuardrailVerdict::Accepted("我们今天说一下关系与回传。".into())
        );
    }

    #[tokio::test]
    async fn actor_disables_thinking_adapts_400_retries_transient_and_drops_watermark() {
        let requests = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
        let reqs_bg = Arc::clone(&requests);
        let attempt_cnt = Arc::new(AtomicUsize::new(0));
        let att_bg = Arc::clone(&attempt_cnt);

        let (base_url, stop, srv) = spawn_mock_llm_server(move |req| {
            assert_eq!(req.method, "POST");
            assert_eq!(req.path, "/v1/chat/completions");
            assert_eq!(
                req.headers.get("authorization").map(String::as_str),
                Some("Bearer sk-test")
            );
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
            reqs_bg.lock().unwrap().push(body.clone());
            let n = att_bg.fetch_add(1, Ordering::SeqCst) + 1;
            match n {
                // Attempt 1: reject enable_thinking/reasoning_effort -> adaptive strip
                1 => MockHttpResponse::json(
                    400,
                    r#"{"error":{"message":"unknown parameter: enable_thinking"}}"#,
                ),
                // Attempt 2: transient 500 -> fast retry
                2 => MockHttpResponse::json(500, r#"{"error":"upstream hiccup"}"#),
                // Attempt 3: success with thinking still disabled and max_tokens=256 preserved!
                _ => MockHttpResponse::json(
                    200,
                    openai_chat_json(
                        r#"{"segment_id":"seg-000001","corrected":"佢哋唔系咁讲嘅。","changed":true,"hallucination":false}"#,
                    ),
                ),
            }
        })
        .await;

        let cfg = CorrectorConfig {
            api_base: base_url,
            api_key: "sk-test".into(),
            model: DEFAULT_CORRECTION_MODEL.into(),
            hotwords: Vec::new(),
        };
        let (actor, handle) = CorrectorActor::new(
            cfg,
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let cancel = CancellationToken::new();
        let task = tokio::spawn(actor.run(ev_tx, cancel));

        // 1. Real Cantonese utterance
        assert!(handle.try_enqueue_hybrid(
            "seg-000001".into(),
            "拒地唔系咁讲嘅".into(),
            "佢哋唔系咁讲嘅".into(),
            true,
        ));
        // 2. BGM watermark hallucination -> deterministically dropped without hitting LLM
        assert!(handle.try_enqueue_input(CorrectorInput {
            segment_id: "seg-000002".into(),
            base_text: "字幕由 Amara.org 社群提供".into(),
            source_text: "字幕由 Amara.org 社群提供".into(),
            has_cloud_refinement: true,
            peak_speech_prob: Some(0.50),
        }));
        handle.close();

        let mut events = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            events.push(ev);
        }
        task.await.unwrap();

        // Check both events arrived cleanly.
        let mut by_seg: HashMap<String, CorrectorEvent> = HashMap::new();
        for ev in events {
            if let CorrectorEvent::Correction { ref segment_id, .. } = ev {
                by_seg.insert(segment_id.clone(), ev);
            }
        }
        assert_eq!(
            by_seg.get("seg-000001"),
            Some(&CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "拒地唔系咁讲嘅".into(),
                corrected_text: "佢哋唔系咁讲嘅。".into(),
                changed: true,
                drop: false,
            })
        );
        assert_eq!(
            by_seg.get("seg-000002"),
            Some(&CorrectorEvent::Correction {
                segment_id: "seg-000002".into(),
                revision: 101,
                base_text: "字幕由 Amara.org 社群提供".into(),
                corrected_text: String::new(),
                changed: true,
                drop: true,
            })
        );

        // Verify first request sent all multi-gateway thinking-disable params + VIDEO_SYSTEM_PROMPT,
        // omitted response_format for plain-text batch protocol, and final request stripped only
        // enable_thinking/reasoning_effort while preserving thinking.type=disabled and max_tokens.
        let seen = requests.lock().unwrap();
        assert_eq!(seen.len(), 3);
        assert_eq!(seen[0]["messages"][0]["content"], VIDEO_SYSTEM_PROMPT);
        assert_eq!(seen[0]["thinking"]["type"], "disabled");
        assert_eq!(seen[0]["enable_thinking"], false);
        assert_eq!(seen[0]["reasoning_effort"], "none");
        assert_eq!(seen[0]["max_tokens"], CORRECTOR_MAX_TOKENS);
        assert!(seen[0].get("response_format").is_none());

        assert!(seen[2].get("enable_thinking").is_none());
        assert!(seen[2].get("reasoning_effort").is_none());
        assert_eq!(seen[2]["thinking"]["type"], "disabled");
        assert_eq!(seen[2]["max_tokens"], CORRECTOR_MAX_TOKENS);
        assert!(seen[2].get("response_format").is_none());

        stop.cancel();
        let _ = srv.await;
    }

    #[tokio::test]
    async fn actor_401_circuit_breaker_and_stage2_cancel_flush_preserve_cloud_refinements() {
        // Part A: 401 trips circuit-breaker once and flushes remaining items preserving cloud text.
        let (base_401, stop_401, srv_401) = spawn_mock_llm_server(|_| {
            MockHttpResponse::json(401, r#"{"error":"invalid api key"}"#)
        })
        .await;
        let paused = Arc::new(AtomicBool::new(false));
        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_401,
                api_key: "sk-bad".into(),
                model: DEFAULT_CORRECTION_MODEL.into(),
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::clone(&paused),
        )
        .unwrap();
        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let t = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        handle.try_enqueue_hybrid(
            "seg-000001".into(),
            "本地草稿一".into(),
            "云端高精文本一。".into(),
            true,
        );
        handle.try_enqueue_hybrid(
            "seg-000002".into(),
            "本地草稿二".into(),
            "云端高精文本二。".into(),
            true,
        );
        handle.close();

        let mut error_events = 0usize;
        let mut corrections = HashMap::new();
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                CorrectorEvent::Error { code, fatal, .. } => {
                    assert_eq!(code, ERR_CORRECTOR_AUTH_FAILED);
                    assert!(!fatal);
                    error_events += 1;
                }
                CorrectorEvent::Correction {
                    segment_id,
                    corrected_text,
                    changed,
                    drop,
                    ..
                } => {
                    corrections.insert(segment_id, (corrected_text, changed, drop));
                }
                CorrectorEvent::StateChanged(_) => {}
            }
        }
        t.await.unwrap();
        assert!(paused.load(Ordering::Acquire));
        assert_eq!(error_events, 1);
        assert_eq!(
            corrections.get("seg-000001"),
            Some(&("云端高精文本一。".into(), true, false))
        );
        assert_eq!(
            corrections.get("seg-000002"),
            Some(&("云端高精文本二。".into(), true, false))
        );
        stop_401.cancel();
        let _ = srv_401.await;

        // Part B: Stage-2 cancel while 4 items are in-flight and 2 items are pending MUST flush
        // ALL 6 items preserving completed cloud refinements (zero lost cloud text).
        let (base_slow, stop_slow, srv_slow) = spawn_mock_llm_server(|_| {
            MockHttpResponse::json(200, openai_chat_json("{}"))
                .with_delay(Duration::from_secs(5))
        })
        .await;
        let (actor2, handle2) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_slow,
                api_key: "sk-test".into(),
                model: DEFAULT_CORRECTION_MODEL.into(),
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        let (ev_tx2, mut ev_rx2) = mpsc::channel(64);
        let cancel2 = CancellationToken::new();
        let t2 = tokio::spawn(actor2.run(ev_tx2, cancel2.clone()));

        for i in 1..=6u32 {
            assert!(handle2.try_enqueue_hybrid(
                format!("seg-{i:06}"),
                format!("本地初稿{i}"),
                format!("云端精修{i}。"),
                true,
            ));
        }
        // Wait briefly so 4 items enter in-flight (Semaphore(4)) and 2 remain pending.
        tokio::time::sleep(Duration::from_millis(60)).await;
        cancel2.cancel();

        let mut flushed = HashMap::new();
        while let Some(ev) = ev_rx2.recv().await {
            if let CorrectorEvent::Correction {
                segment_id,
                corrected_text,
                changed,
                drop,
                ..
            } = ev
            {
                flushed.insert(segment_id, (corrected_text, changed, drop));
            }
        }
        t2.await.unwrap();

        assert_eq!(flushed.len(), 6, "all 6 in-flight + pending items must flush");
        for i in 1..=6u32 {
            let sid = format!("seg-{i:06}");
            assert_eq!(
                flushed.get(&sid),
                Some(&(format!("云端精修{i}。"), true, false))
            );
        }

        stop_slow.cancel();
        let _ = srv_slow.await;
    }

    #[tokio::test]
    async fn queue_overflow_evicts_oldest_with_fallback_and_preserves_cloud_text() {
        let (base_slow, stop_slow, srv_slow) = spawn_mock_llm_server(|_| {
            MockHttpResponse::json(200, openai_chat_json("{}"))
                .with_delay(Duration::from_secs(5))
        })
        .await;
        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_slow,
                api_key: "sk-test".into(),
                model: DEFAULT_CORRECTION_MODEL.into(),
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        // Enqueue 26 items BEFORE starting actor so queue (cap 24) overflows and evicts seg-1 & seg-2.
        for i in 1..=26u32 {
            assert!(handle.try_enqueue_hybrid(
                format!("seg-{i:06}"),
                format!("draft-{i}"),
                format!("cloud-{i}"),
                true,
            ));
        }

        let (ev_tx, mut ev_rx) = mpsc::channel(64);
        let cancel = CancellationToken::new();
        let t = tokio::spawn(actor.run(ev_tx, cancel.clone()));

        // First two events emitted must be the evicted oldest items with cloud refinement intact.
        let ev1 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        let ev2 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev1,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "draft-1".into(),
                corrected_text: "cloud-1".into(),
                changed: true,
                drop: false,
            }
        );
        assert_eq!(
            ev2,
            CorrectorEvent::Correction {
                segment_id: "seg-000002".into(),
                revision: 101,
                base_text: "draft-2".into(),
                corrected_text: "cloud-2".into(),
                changed: true,
                drop: false,
            }
        );

        cancel.cancel();
        let mut total = 2usize;
        while ev_rx.recv().await.is_some() {
            total += 1;
        }
        t.await.unwrap();
        assert_eq!(total, 26);

        stop_slow.cancel();
        let _ = srv_slow.await;
    }

    #[tokio::test]
    async fn actor_isolated_429_cooldown_and_local_draft_never_sent_in_context() {
        let seen_user_prompts = Arc::new(Mutex::new(Vec::<String>::new()));
        let prompts_bg = Arc::clone(&seen_user_prompts);
        let req_count = Arc::new(AtomicUsize::new(0));
        let count_bg = Arc::clone(&req_count);

        let (base_url, stop, srv) = spawn_mock_llm_server(move |req| {
            let n = count_bg.fetch_add(1, Ordering::SeqCst) + 1;
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
            if let Some(user_str) = body["messages"][1]["content"].as_str() {
                prompts_bg.lock().unwrap().push(user_str.to_owned());
            }
            if n == 1 {
                MockHttpResponse::json(429, r#"{"error":"rate limit"}"#)
                    .with_header("Retry-After", "2")
            } else {
                MockHttpResponse::json(200, openai_chat_json("[seg-000003] OK"))
            }
        })
        .await;

        let shared_ctx = Arc::new(Mutex::new(ContextRingBuffer::new()));
        {
            let mut ctx = shared_ctx.lock().unwrap();
            ctx.record_local_draft("seg-000001", "未精修本地粗糙草稿");
            ctx.record_cloud_asr("seg-000002", "已精修云端上下文。");
        }
        let d4_cooldown = Arc::new(AtomicU64::new(0));
        let (actor, handle) = CorrectorActor::with_timeout_and_context(
            CorrectorConfig {
                api_base: base_url,
                api_key: "sk-test".into(),
                model: DEFAULT_CORRECTION_MODEL.into(),
                hotwords: Vec::new(),
            },
            Arc::clone(&shared_ctx),
            Arc::clone(&d4_cooldown),
            Arc::new(AtomicBool::new(false)),
            CORRECTOR_TIMEOUT,
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
            CORRECTOR_BATCH_MAX_ITEMS,
            Duration::from_millis(60),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        // seg-000003 hits 429 -> sets D4 cooldown & falls back preserving cloud text.
        handle.try_enqueue_hybrid(
            "seg-000003".into(),
            "草稿三".into(),
            "云端精修三。".into(),
            true,
        );
        let ev3 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev3,
            CorrectorEvent::Correction {
                segment_id: "seg-000003".into(),
                revision: 101,
                base_text: "草稿三".into(),
                corrected_text: "云端精修三。".into(),
                changed: true,
                drop: false,
            }
        );
        assert!(d4_cooldown.load(Ordering::Acquire) > now_epoch_ms());

        // seg-000004 arrives while D4 cooldown is active -> skips HTTP completely & lands cloud text.
        handle.try_enqueue_hybrid(
            "seg-000004".into(),
            "草稿四".into(),
            "云端精修四。".into(),
            true,
        );
        handle.close();

        let ev4 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev4,
            CorrectorEvent::Correction {
                segment_id: "seg-000004".into(),
                revision: 101,
                base_text: "草稿四".into(),
                corrected_text: "云端精修四。".into(),
                changed: true,
                drop: false,
            }
        );
        task.await.unwrap();

        // Only 1 HTTP request was issued (seg-000004 skipped due to 429 cooldown).
        assert_eq!(req_count.load(Ordering::SeqCst), 1);

        // Verify user prompt sent to LLM strictly excluded LocalDraft seg-000001 and kept Asr seg-000002.
        let prompts = seen_user_prompts.lock().unwrap();
        assert_eq!(prompts.len(), 1);
        assert!(!prompts[0].contains("seg-000001"));
        assert!(!prompts[0].contains("未精修本地粗糙草稿"));
        assert!(prompts[0].contains("[seg-000002] 已精修云端上下文。"));
        assert!(prompts[0].contains("[seg-000003] 云端精修三。"));

        stop.cancel();
        let _ = srv.await;
    }

    #[test]
    fn bug7c_changed_false_with_modified_text_and_context_aware_cantonese_slip_fix() {
        // 1. Bug #7c: model forgot `changed: true` -> must STILL accept valid correction when `corrected != orig`.
        let v_changed_false = apply_guardrails(
            "seg-000001",
            "我们来分析电和测链",
            r#"{"segment_id":"seg-000001","corrected":"我们来分析电路和侧链。","changed":false,"hallucination":false}"#,
        );
        assert_eq!(
            v_changed_false,
            GuardrailVerdict::Accepted("我们来分析电路和侧链。".into())
        );

        // 2. Bug #7c: isolated Cantonese slip (`唔`/`喺`/`咗`) in pure Mandarin sentence + Mandarin context -> allowed!
        let mandarin_ctx = vec![CorrectorContextEntry {
            segment_id: "seg-000001".into(),
            origin: CorrectorContextOrigin::Asr,
            text: "今天我们在北京做实验。".into(),
        }];
        let slip_1 = apply_video_guardrails(
            "seg-000002",
            "我喺实验室测试",
            "我喺实验室测试",
            true,
            None,
            &mandarin_ctx,
            "[seg-000002] 我在实验室测试。",
        );
        assert_eq!(slip_1, GuardrailVerdict::Accepted("我在实验室测试。".into()));

        let slip_2 = apply_video_guardrails(
            "seg-000003",
            "这个参数唔对",
            "这个参数唔对",
            true,
            None,
            &mandarin_ctx,
            "[seg-000003] 这个参数不对。",
        );
        assert_eq!(slip_2, GuardrailVerdict::Accepted("这个参数不对。".into()));

        // 3. Same sentence in Cantonese context MUST still block Cantonese -> Mandarin rewrite.
        let cantonese_ctx = vec![CorrectorContextEntry {
            segment_id: "seg-000001".into(),
            origin: CorrectorContextOrigin::Asr,
            text: "今日我哋睇下呢个实验".into(),
        }];
        let blocked_in_canto_ctx = apply_video_guardrails(
            "seg-000002",
            "我喺实验室测试",
            "我喺实验室测试",
            true,
            None,
            &cantonese_ctx,
            "[seg-000002] 我在实验室测试。",
        );
        assert!(matches!(
            blocked_in_canto_ctx,
            GuardrailVerdict::Rejected(GuardrailRejectReason::CantoneseToMandarin { .. })
        ));
    }

    #[test]
    fn batch_parser_supports_multiline_drop_json_array_and_code_fence() {
        let raw_lines = "```text\n[seg-000001] 我们用 PLC 分析电路。\n[seg-000002] 这样听起来很舒服。\n[DROP seg-000003]\n```";
        let parsed = parse_batch_llm_output(raw_lines);
        assert_eq!(
            parsed.get("seg-000001"),
            Some(&BatchParsedItem::Text {
                corrected: "我们用 PLC 分析电路。".into(),
                changed: None,
            })
        );
        assert_eq!(
            parsed.get("seg-000002"),
            Some(&BatchParsedItem::Text {
                corrected: "这样听起来很舒服。".into(),
                changed: None,
            })
        );
        assert_eq!(parsed.get("seg-000003"), Some(&BatchParsedItem::Drop));

        let raw_json_arr = r#"```json
[
  {"segment_id":"seg-000010","corrected":"侧链和帧能量","changed":false},
  {"segment_id":"seg-000011","corrected":"","changed":true,"hallucination":true}
]
```"#;
        let parsed_arr = parse_batch_llm_output(raw_json_arr);
        assert_eq!(
            parsed_arr.get("seg-000010"),
            Some(&BatchParsedItem::Text {
                corrected: "侧链和帧能量".into(),
                changed: Some(false),
            })
        );
        assert_eq!(parsed_arr.get("seg-000011"), Some(&BatchParsedItem::Drop));
    }

    #[tokio::test]
    async fn cross_sentence_micro_batch_fixes_terms_stutter_and_handles_missing_and_timeout() {
        assert_eq!(CORRECTOR_TIMEOUT, Duration::from_secs(8));
        assert_eq!(CORRECTOR_BATCH_MAX_ITEMS, 4);
        assert_eq!(CORRECTOR_BATCH_MAX_WAIT, Duration::from_millis(2_500));

        // Part A: 4 utterances batch into ONE HTTP call, fixing PLC / 电路 / 侧链 / 帧能量 / stutter,
        // while missing seg-000004 in model response gracefully falls back to source_text.
        let req_count = Arc::new(AtomicUsize::new(0));
        let count_bg = Arc::clone(&req_count);
        let (base_url, stop, srv) = spawn_mock_llm_server(move |_| {
            let n = count_bg.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                MockHttpResponse::json(
                    200,
                    openai_chat_json(
                        "[seg-000001] 先用 PLC 分析电路。\n[seg-000002] 再调一下侧链和帧能量。\n[seg-000003] 这样听起来很舒服。",
                    ),
                )
            } else {
                // Simulate timeout on batch 2
                MockHttpResponse::json(200, openai_chat_json("[seg-000005] late"))
                    .with_delay(Duration::from_millis(400))
            }
        })
        .await;

        let (actor, handle) = CorrectorActor::with_timeout_and_context(
            CorrectorConfig {
                api_base: base_url,
                api_key: "sk-test".into(),
                model: DEFAULT_CORRECTION_MODEL.into(),
                hotwords: Vec::new(),
            },
            Arc::new(Mutex::new(ContextRingBuffer::new())),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
            Duration::from_millis(120),
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
            4,
            Duration::from_millis(80),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        // Batch 1 (4 items -> flushes immediately as 1 batch)
        handle.try_enqueue_hybrid("seg-000001".into(), "先用 prc 分析电".into(), "先用 prc 分析电".into(), true);
        handle.try_enqueue_hybrid("seg-000002".into(), "再调一下测链和正能量".into(), "再调一下测链和正能量".into(), true);
        handle.try_enqueue_hybrid("seg-000003".into(), "这样听起来很很舒服".into(), "这样听起来很很舒服".into(), true);
        handle.try_enqueue_hybrid("seg-000004".into(), "本地草稿四".into(), "云端保底四。".into(), true);

        // Wait for batch 1 (4 events)
        let mut by_seg = HashMap::new();
        for _ in 0..4 {
            let ev = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
                .await
                .unwrap()
                .unwrap();
            if let CorrectorEvent::Correction { segment_id, corrected_text, changed, drop, .. } = ev {
                by_seg.insert(segment_id, (corrected_text, changed, drop));
            }
        }
        assert_eq!(req_count.load(Ordering::SeqCst), 1, "4 items must share 1 HTTP request");
        assert_eq!(by_seg.get("seg-000001"), Some(&("先用 PLC 分析电路。".into(), true, false)));
        assert_eq!(by_seg.get("seg-000002"), Some(&("再调一下侧链和帧能量。".into(), true, false)));
        assert_eq!(by_seg.get("seg-000003"), Some(&("这样听起来很舒服。".into(), true, false)));
        assert_eq!(by_seg.get("seg-000004"), Some(&("云端保底四。".into(), true, false)));

        // Batch 2 (1 item -> flushes after 80 ms batch_max_wait, hits 120 ms HTTP timeout + 1 retry, falls back)
        handle.try_enqueue_hybrid("seg-000005".into(), "草稿五".into(), "云端精修五。".into(), true);
        handle.close();
        let ev5 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev5,
            CorrectorEvent::Correction {
                segment_id: "seg-000005".into(),
                revision: 101,
                base_text: "草稿五".into(),
                corrected_text: "云端精修五。".into(),
                changed: true,
                drop: false,
            }
        );

        task.await.unwrap();
        stop.cancel();
        let _ = srv.await;
    }

    #[test]
    fn glossary_block_injection_keeps_system_prompt_and_legacy_format_intact() {
        let system_prompt_bytes = VIDEO_SYSTEM_PROMPT;
        let ctx = [
            CorrectorContextEntry {
                segment_id: "seg-000001".into(),
                origin: CorrectorContextOrigin::Corrected,
                text: "上一句结论".into(),
            },
            CorrectorContextEntry {
                segment_id: "seg-000002".into(),
                origin: CorrectorContextOrigin::Asr,
                text: "更早一句".into(),
            },
        ];
        let targets = [("seg-000003", "把 Emacs 里的 stenel 升到最新")];

        // 1. No hotwords -> byte-identical legacy `[CONTEXT]` + `[TARGET]` prompt.
        let legacy = format_batch_user_prompt(&ctx, &targets);
        let plain = format_batch_user_prompt_with_glossary(&ctx, &[], &targets);
        assert_eq!(legacy, plain, "empty glossary must not change a single byte");
        assert!(!plain.contains("[GLOSSARY]"));
        assert!(plain.starts_with("[CONTEXT]\n[seg-000001] 上一句结论\n"));

        // 2. With hotwords -> `[GLOSSARY]` block prepended, everything else unchanged.
        let hotwords = ["Emacs".to_owned(), "Kubernetes".to_owned(), "DeepSeek".to_owned()];
        let with_glossary = format_batch_user_prompt_with_glossary(&ctx, &hotwords, &targets);
        assert!(
            with_glossary.starts_with("[GLOSSARY]\nEmacs, Kubernetes, DeepSeek\n[CONTEXT]\n"),
            "{with_glossary}"
        );
        assert_eq!(
            with_glossary.matches("[GLOSSARY]").count(),
            1,
            "exactly one glossary block: {with_glossary}"
        );
        assert!(with_glossary.ends_with("[TARGET]\n[seg-000003] 把 Emacs 里的 stenel 升到最新\n"));
        assert_eq!(
            with_glossary.split_once("[CONTEXT]\n").unwrap().1,
            plain.split_once("[CONTEXT]\n").unwrap().1,
            "the legacy CONTEXT/TARGET body must stay untouched behind the glossary"
        );

        // 3. The cached prefix-cache system prompt is byte-constant, and the builder plumbs the list.
        assert_eq!(VIDEO_SYSTEM_PROMPT, system_prompt_bytes);
        assert!(!VIDEO_SYSTEM_PROMPT.contains("[GLOSSARY]"));
        let cfg = CorrectorConfig {
            api_base: "https://example.invalid".into(),
            api_key: "k".into(),
            model: "m".into(),
            hotwords: Vec::new(),
        }
        .with_hotwords(hotwords.to_vec());
        assert_eq!(cfg.hotwords, hotwords.to_vec());
    }
}
