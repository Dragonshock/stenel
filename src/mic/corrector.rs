//! D4: Direct HTTP/1.1 OpenAI-compatible LLM utterance corrector with dual-text hybrid
//! refinement (`base_text` vs `source_text`), meeting-domain Cantonese/Mandarin preservation,
//! spoken disfluency smoothing, pure-filler drop, strictly preceding read-only context, and
//! 3 deterministic post-guardrails.
//!
//! Only internal dependency: `crate::asr` (`AsrEvent` value type and direct HTTP/1.1 client/warmup
//! helpers). Direct HTTPS/HTTP only.
//!
//! Key guarantees (027 §2.5):
//! - Byte-constant prefix-cache-friendly [`SYSTEM_PROMPT`] placed in `messages[0]` with a
//!   `[CONTEXT]` + `[TARGET]` (`[seg-XXXXXX] text`) cross-sentence micro-batch protocol,
//!   bidirectional Cantonese/Mandarin fidelity, explicit `[DROP seg-XXXXXX]` for pure
//!   filler/noise segments, and 1–3 char short-utterance protection.
//! - Cross-sentence micro-batching (`1..=4` sentences aggregated over a `2.5 s` window),
//!   `8 s` per-attempt timeout, `~16.5 s` with 1 cancellable transient retry,
//!   `Semaphore(4)` concurrency, `max_tokens: 512`, and `thinking: {"type": "disabled"}` kept
//!   alive through field-by-field HTTP 400 degradation.
//! - Fault-tolerant batch line protocol (`[seg-XXXXXX] text`, `[DROP seg-XXXXXX]`,
//!   `[seg-XXXXXX] [DROP]`, `seg-XXXXXX: text`) plus legacy JSON object / array / JSON-lines
//!   (`#[serde(default)]`) so a stray format never becomes `InvalidJson`.
//! - Upgraded deterministic guardrails: pure-filler drop gate, video-free meeting-calibrated
//!   anti-expansion (short-line `+1.0`) and anti-truncation with `+2.0` Latin-term compensation,
//!   and context-aware bidirectional Cantonese <-> Mandarin preservation.
//! - Anti-pollution `context_ring` rule: an LLM correction is promoted to `Corrected` ONLY when
//!   the segment was cloud-ASR verified (`has_cloud_refinement`) or already `Asr`-origin, so
//!   unrefined local drafts can never poison high-precision context.
//! - Stage-2 cancellation harvests completed batch outcomes and flushes all `dropped`,
//!   `in_flight_meta`, `batch_buf`, and `pending` items via [`emit_source_fallback`].
//! - When `correction_model` is `None`, callers omit `CorrectorActor` and seamlessly deliver
//!   single-step cloud ASR refinement via [`build_source_fallback_correction`].

use std::collections::{BTreeMap, HashMap, VecDeque};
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

/// Bounded pending utterance queue capacity (overflow evicts oldest with structured log
/// and emits unified source fallback so cloud refinements are preserved).
pub const CORRECTOR_QUEUE_CAPACITY: usize = 24;

/// Maximum concurrent in-flight correction HTTP requests (one per micro-batch).
pub const CORRECTOR_MAX_CONCURRENCY: usize = 4;

/// Single-attempt correction HTTP timeout (8 s; paired with 1 fast transient retry <= ~16.5 s).
pub const CORRECTOR_TIMEOUT: Duration = Duration::from_secs(8);

/// Alias for [`CORRECTOR_TIMEOUT`].
pub const CORRECTOR_PER_ATTEMPT_TIMEOUT: Duration = CORRECTOR_TIMEOUT;

/// Maximum utterances grouped into a single cross-sentence correction micro-batch.
pub const CORRECTOR_BATCH_MAX_ITEMS: usize = 4;

/// Maximum time the first queued utterance waits for additional siblings before flushing (2.5 s).
pub const CORRECTOR_BATCH_MAX_WAIT: Duration = Duration::from_millis(2_500);

/// Maximum completion tokens requested per cross-sentence micro-batch correction.
pub const CORRECTOR_MAX_TOKENS: u32 = 512;

/// Fast retry count on transient timeout / connection reset / 5xx to bypass hung upstream nodes.
const CORRECTOR_MAX_TRANSIENT_RETRIES: usize = 1;

/// Short cancellable backoff before fast transient retry (50 ms).
const CORRECTOR_RETRY_BACKOFF: Duration = Duration::from_millis(50);

/// Default corrector 429 cooldown duration when `Retry-After` is absent (4 s).
/// Should be isolated from D3-Cloud ASR's cooldown atomic so DeepSeek 429s never trip ASR.
pub const DEFAULT_RATE_LIMIT_COOLDOWN_MS: u64 = 4_000;

/// Maximum number of strictly preceding read-only context entries sent per request.
pub const MAX_READONLY_CONTEXT_ENTRIES: usize = 5;

/// Maximum number of segment history entries retained in the ring buffer.
const CONTEXT_RING_LIMIT: usize = 32;

/// Standardized corrector error code constants (013 §4.1.3).
pub const ERR_CORRECTOR_UNREACHABLE: &str = "corrector_unreachable";
pub const ERR_CORRECTOR_AUTH_FAILED: &str = "corrector_auth_failed";
pub const ERR_CORRECTOR_MODEL_MISSING: &str = "corrector_model_missing";
pub const ERR_CORRECTOR_BAD_REQUEST: &str = "corrector_bad_request";

/// Prefix-cache-friendly meeting-domain cross-sentence correction system prompt (byte-constant
/// across the entire session to align with DeepSeek 64-token prefix cache blocks).
pub const SYSTEM_PROMPT: &str = r#"你是实时会议语音转写跨句批纠错助手，处理中粤英混排会议口语。输入包含只读前文 [CONTEXT] 与待纠错句 [TARGET]（每行格式 [seg-XXXXXX] 原文）。你必须严格遵守以下 5 条规则：

1. 粤普双向保真（绝不互相翻译）：
   - 粤语语境：完整保留或还原地道粤语口语用字与助词（佢/佢哋、唔/唔系、喺、睇、咁、冇、嘢、啲、嘅、咗、點解、邊個、呢個、嗰個、嚟、畀/俾、搵、諗、仲等），仅修正声学同音误识（正例：「拒地唔系咁讲嘅」→「佢哋唔系咁讲嘅」；禁止：「佢哋唔系咁讲嘅」→「他们不是这样说的」）。
   - 纯普普通话语境：严禁把普通话改写成粤语用字（禁止「给他讲」→「给佢讲」、禁止「看出来」→「睇得出嚟」）；若纯普通话句中偶发孤立粤语同音字（如「唔」「係」「返」误入），允许改回对应的普通话用字。
2. 口语顺滑与整句纯噪声清除：
   - 删除无实义填充词（嗯/啊/额/呃/um/uh/er 等）与无真实指代的 那个/就是说/然后呢，合并结巴重复、跨词重复与自我重启的冗余片段，输出自然通顺的一句；保留真实指代词与逻辑连接词（如「那个方案」「即系话」）。
   - 当某一句整句只由无意义填充词或迟疑噪声构成（零真实信息）时，输出 [DROP seg-XXXXXX] 将其整句清除；任何含真实语义的句子严禁标记 DROP。
3. 同音错字、会议/软件英文专词与标点修正：结合 [CONTEXT] 与 [TARGET] 的跨句语义，积极修正明显的声学同音误识、被音译拆碎的会议/软件英文专词（如「以麦克斯」→「Emacs」、「分析电」→「分析电路」、「测链」→「侧链」）以及标点与英文大小写；中英文之间保留空格，严禁翻译英文专词，不篡改已正确格式化的数字与时间。
4. 语义忠实与极短句保护：禁止增补原话未提及的新信息，禁止反转否定极性，禁止润色改写正常句式；1–3 字极短应答或感叹（如「对」「好」「唔系」「Yeah」「Wait」）严禁根据前文脑补扩写。
5. 严格逐行带 ID 输出：对 [TARGET] 中的每一句，按原顺序逐行输出 `[seg-XXXXXX] 修正后文本`（若无需修改则原样输出 `[seg-XXXXXX] 原文`），或输出 `[DROP seg-XXXXXX]`；禁止输出解释、序号、Markdown 代码块或多余空行，segment_id 必须与输入完全一致。"#;

/// Errors initializing the corrector HTTP client.
#[derive(Debug, Error)]
pub enum CorrectorInitError {
    #[error("failed to construct corrector reqwest client: {0}")]
    HttpClient(#[from] reqwest::Error),
}

/// Configuration for direct OpenAI-compatible Chat Completions correction.
#[derive(Debug, Clone)]
pub struct CorrectorConfig {
    pub api_base: String,
    pub api_key: String,
    pub model: String,
    /// Static hotword glossary shared with stage-1 ASR; rendered as a `[GLOSSARY]` block inside
    /// the user message so the LLM never "re-corrects" an already-correct English proper noun.
    /// [`SYSTEM_PROMPT`] itself stays byte-identical to protect the DeepSeek prefix-cache hit rate.
    pub hotwords: Vec<String>,
}

impl CorrectorConfig {
    /// Attach the unified hotword glossary (builder style, keeps existing literal call sites).
    pub fn with_hotwords(mut self, hotwords: Vec<String>) -> Self {
        self.hotwords = hotwords;
        self
    }
}

/// Provenance tag for a context entry with strict non-downgrading priority:
/// `LocalDraft (0) < Asr (1) < Corrected (2) < User (3)`.
///
/// `Asr` represents cloud-precision ASR (and cloud-only fallback ASR); `LocalDraft` represents
/// unrefined local streaming drafts so late `context_snapshot(origin="asr")` updates mapped as
/// `LocalDraft` in hybrid mode can never downgrade a cloud-refined entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrectorContextOrigin {
    LocalDraft = 0,
    #[serde(alias = "cloud_asr")]
    Asr = 1,
    Corrected = 2,
    User = 3,
}

/// Dual-text input for hybrid cloud+LLM utterance correction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorrectorInput {
    /// Utterance segment identifier (e.g. `"seg-000001"`).
    pub segment_id: String,
    /// Text already finalized in Emacs buffer (`snapshot-text` anchor, e.g. local draft).
    pub base_text: String,
    /// Higher-precision source text sent to LLM and validated by all 3 guardrails
    /// (cloud ASR refinement when available, otherwise `base_text`).
    pub source_text: String,
    /// Whether `source_text` came from cloud ASR refinement.
    pub has_cloud_refinement: bool,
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

/// Output events emitted by `CorrectorActor` to the orchestration layer (`lib.rs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CorrectorEvent {
    Correction {
        segment_id: String,
        revision: u32,
        base_text: String,
        corrected_text: String,
        changed: bool,
        /// When `true`, instructs the Emacs mic buffer to silently delete the line
        /// (verified pure-filler / hesitation-noise segment, zero real information).
        drop: bool,
    },
    StateChanged(CorrectorHealth),
    Error {
        code: String,
        fatal: bool,
        message: String,
    },
}

/// Current Unix epoch time in milliseconds (shared unit for 429 cooldown across D3/D4).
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
// Strictly-Preceding Anti-Self-Pollution Context Ring Buffer
// ============================================================================

/// Ring table merging Helper's finalized/corrected segments with Emacs's `context_snapshot`,
/// strictly returning at most 5 entries earlier than target `seg-K` with `user > corrected > asr`
/// provenance priority.
#[derive(Debug, Default, Clone)]
pub struct ContextRingBuffer {
    pre_session: Vec<CorrectorContextEntry>,
    segments: BTreeMap<u64, CorrectorContextEntry>,
}

impl ContextRingBuffer {
    pub fn new(initial: Vec<CorrectorContextEntry>) -> Self {
        let mut buf = Self::default();
        buf.merge_snapshot(initial);
        buf
    }

    /// Merge a `start_session.initial_context` or `context_snapshot.entries` list from Emacs.
    pub fn merge_snapshot(&mut self, entries: Vec<CorrectorContextEntry>) {
        let mut new_pre_session = Vec::new();
        for entry in entries {
            let trimmed = entry.text.trim();
            if trimmed.is_empty() {
                continue;
            }
            let normalized = CorrectorContextEntry {
                segment_id: entry.segment_id,
                origin: entry.origin,
                text: trimmed.to_owned(),
            };
            if normalized.segment_id == "pre_session" {
                new_pre_session.push(normalized);
            } else if let Some(seq) = parse_segment_seq(&normalized.segment_id) {
                self.upsert_segment(seq, normalized);
            }
        }
        if !new_pre_session.is_empty() {
            if new_pre_session.len() > MAX_READONLY_CONTEXT_ENTRIES {
                let start = new_pre_session.len() - MAX_READONLY_CONTEXT_ENTRIES;
                new_pre_session.drain(..start);
            }
            self.pre_session = new_pre_session;
        }
    }

    /// Record an unrefined local streaming draft (lowest provenance; never overwrites `Asr`,
    /// `Corrected`, or `User`).
    pub fn record_local_draft(&mut self, segment_id: &str, text: &str) {
        self.record_with_origin(segment_id, text, CorrectorContextOrigin::LocalDraft);
    }

    /// Record a finalized cloud ASR utterance (overrides `LocalDraft`; will not overwrite
    /// higher-priority `Corrected` or `User`).
    pub fn record_asr(&mut self, segment_id: &str, text: &str) {
        self.record_with_origin(segment_id, text, CorrectorContextOrigin::Asr);
    }

    /// Alias for [`Self::record_asr`] highlighting cloud-precision provenance (`Asr > LocalDraft`).
    pub fn record_cloud_asr(&mut self, segment_id: &str, text: &str) {
        self.record_with_origin(segment_id, text, CorrectorContextOrigin::Asr);
    }

    /// Remove a segment from the context ring (used when a pure-filler segment is dropped so it
    /// never pollutes downstream context or cloud ASR bias).
    pub fn remove_segment(&mut self, segment_id: &str) {
        if let Some(seq) = parse_segment_seq(segment_id) {
            self.segments.remove(&seq);
        }
    }

    /// Record a guardrail-approved correction (overrides `LocalDraft` and `Asr`, never `User`).
    pub fn record_corrected(&mut self, segment_id: &str, text: &str) {
        self.record_with_origin(segment_id, text, CorrectorContextOrigin::Corrected);
    }

    fn record_with_origin(&mut self, segment_id: &str, text: &str, origin: CorrectorContextOrigin) {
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
        match self.segments.get(&seq) {
            // Preserve higher-priority provenance (`User > Corrected > Asr > LocalDraft`);
            // allow same-origin updates.
            Some(existing) if existing.origin > entry.origin => {}
            _ => {
                self.segments.insert(seq, entry);
                while self.segments.len() > CONTEXT_RING_LIMIT {
                    if let Some(&oldest_key) = self.segments.keys().next() {
                        self.segments.remove(&oldest_key);
                    } else {
                        break;
                    }
                }
            }
        }
    }

    /// Return up to 5 entries strictly preceding `target_segment_id` in chronological order.
    /// Guarantees `target_segment_id` itself and any later `seg-(K+1)` are NEVER included.
    pub fn select_strictly_preceding(&self, target_segment_id: &str) -> Vec<CorrectorContextEntry> {
        self.select_strictly_preceding_with_min_origin(
            target_segment_id,
            CorrectorContextOrigin::LocalDraft,
        )
    }

    /// Return up to 5 strictly preceding high-precision entries (`origin >= Asr`, excluding
    /// `LocalDraft`) suitable for cloud ASR domain biasing without local-draft contamination.
    pub fn select_strictly_preceding_high_precision(
        &self,
        target_segment_id: &str,
    ) -> Vec<CorrectorContextEntry> {
        self.select_strictly_preceding_with_min_origin(
            target_segment_id,
            CorrectorContextOrigin::Asr,
        )
    }

    /// Format strictly preceding high-precision entries (`origin >= Asr`) into a newline-joined
    /// context bias string for [`crate::asr::CloudAsrRefiner::refine_pcm`].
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
        combined
    }

    /// Return up to 5 strictly preceding entries with `origin >= min_origin` in chronological order.
    pub fn select_strictly_preceding_with_min_origin(
        &self,
        target_segment_id: &str,
        min_origin: CorrectorContextOrigin,
    ) -> Vec<CorrectorContextEntry> {
        let Some(target_seq) = parse_segment_seq(target_segment_id) else {
            return self
                .pre_session
                .iter()
                .filter(|e| e.origin >= min_origin)
                .rev()
                .take(MAX_READONLY_CONTEXT_ENTRIES)
                .cloned()
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
        };

        let mut preceding: Vec<CorrectorContextEntry> = Vec::new();
        for entry in &self.pre_session {
            if entry.origin >= min_origin {
                preceding.push(entry.clone());
            }
        }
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
// Three Deterministic Post-Guardrails (013 §4.5.3 / 027 §2.5)
// ============================================================================

/// Detailed local rejection cause (logged locally only; never leaked over IPC).
#[derive(Debug, Clone, PartialEq)]
pub enum GuardrailRejectReason {
    InvalidJson(String),
    SegmentIdMismatch { expected: String, got: String },
    EmptyCorrected,
    /// `[DROP seg-XXXXXX]` requested for a segment that still carries substantive tokens.
    UnverifiedDrop,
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
    /// Approved pure-filler / hesitation-noise removal (`drop: true`, `corrected_text: ""`).
    Discard,
    Rejected(GuardrailRejectReason),
}

#[derive(Deserialize)]
struct LlmCorrectionPayload {
    segment_id: String,
    #[serde(default)]
    corrected: String,
    #[serde(default)]
    changed: bool,
    #[serde(default, alias = "drop", alias = "discard", alias = "hallucination")]
    drop: bool,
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
    // Ensure opening fence line contains only an optional language tag (no JSON braces).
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
    c.is_ascii_alphabetic() || matches!(c as u32, 0x00C0..=0x024F | 0x1E00..=0x1EFF)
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

/// Full-Unicode semantic tokenizer (`Cjk` per ideograph, `Word` per alphabetic/numeric run with
/// Latin/other-script classification) so accented Latin, Kana, and Cyrillic all count as units.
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

/// Count Latin technical terms that `corrected` restored but `orig` never contained (used for the
/// `+2.0` truncation-weight compensation when a long Chinese phonetic spelling collapses into an
/// English acronym/term).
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

/// Strip pure hesitation fillers (`那个`/`就是说`/`然后呢`/single-char fillers), fold consecutive
/// stutters (`A [filler] A` -> `A`), and deduplicate non-adjacent repeated clauses (>= 2 tokens)
/// to compute `core_orig` without falsely blocking legitimate spoken self-restart smoothing.
fn build_core_orig_tokens(tokens: &[SemanticToken]) -> Vec<SemanticToken> {
    // Step 1: strip single-token pure hesitation fillers & multi-char discourse fillers.
    let mut stripped: Vec<SemanticToken> = Vec::with_capacity(tokens.len());
    let mut i = 0usize;
    while i < tokens.len() {
        // 3-char discourse fillers: "就是说", "然后呢"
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
        // 2-char discourse filler: "那个" / "那個"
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

    // Step 2: iteratively fold consecutive repeated phrases of length 1..=6 until fixed point.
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

    // Step 3: fold non-adjacent repeated spans of >= 2 tokens (spoken self-restarts).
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

/// Deterministic drop gate: a `[DROP seg-XXXXXX]` verdict is honoured ONLY when `orig` carries
/// zero substantive tokens after stripping pure fillers / hesitation noise, so standalone
/// `"嗯。"` / `"呃，啊"` / `"um uh"` / `"那个，就是说"` can be cleanly dropped while any
/// substantive sentence (`"我觉得可以"`, `"好"`, `"对"`) is protected from accidental deletion.
pub fn is_pure_filler_or_noise_drop(orig: &str) -> bool {
    build_core_orig_tokens(&tokenize_semantic(orig)).is_empty()
}

/// Multi-character dictionary sorted longest-first so Guardrail 3 diff aligns multi-char
/// Cantonese & Mandarin words atomically before single characters.
const MULTI_CHAR_DICT: &[&str] = &[
    // 3-char terms
    "为什么", "為什麼", // 2-char terms
    "佢哋", "他们", "她们", "他們", "她們", "唔系", "唔係", "不是", "点解", "點解", "边个",
    "邊個", "边度", "邊度", "哪里", "哪裡", "点样", "點樣", "怎么", "怎麼", "呢个", "呢個",
    "这个", "這個", "嗰个", "嗰個", "那个", "那個", "没有", "沒有", "东西", "東西",
];

/// Cantonese -> Mandarin replacement blacklist.
///
/// Cross-register characters heavily shared with Mandarin/Standard Traditional Chinese
/// (`係`, `講`, `讲`, `返`) are intentionally omitted from the unconditional single-char
/// blacklist to avoid false rejections on Mandarin utterances/contexts, while unambiguous
/// Cantonese terms (`唔系`, `佢`, `喺`, `睇`, `咁`, `冇`, `嘢`, `啲`, `嘅`, `咗`, `點解`, `邊個`,
/// `呢個`, `嗰個`, `嚟`, `畀`/`俾`, `搵`, `諗`/`谂`, `仲`, `攞`) remain strictly protected.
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
        )
}

/// Strip whitespace/punctuation and tokenize with greedy multi-char-first dictionary matching.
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

/// Compute aligned replacement hunks `(orig_slice, corr_slice)` via exact LCS DP.
fn compute_replacement_hunks<'a>(
    orig: &'a [String],
    corr: &'a [String],
) -> Vec<(&'a [String], &'a [String])> {
    let n = orig.len();
    let m = corr.len();
    if n == 0 || m == 0 {
        return Vec::new();
    }

    // Build suffix LCS length table: dp[i][j] = LCS(orig[i..], corr[j..]).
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

    // Walk forward collecting matched anchor pairs `(oi, cj)`.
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
/// markers or a multi-char Cantonese term). Isolated single-char slips (`唔`/`喺`/`咗`/`係`/`返`)
/// in an otherwise Mandarin sentence + Mandarin context return `false` so the LLM can repair them.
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
/// BOTH `orig` AND the preceding `readonly_context` contain no Cantonese markers. When recent
/// context IS Cantonese, short homophone repairs such as `"拒地" -> "佢哋"` pass.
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

    // 2. `[seg-XXXXXX] text`, `[seg-XXXXXX]: text`, `[seg-XXXXXX] [DROP]`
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
    if payload.drop {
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
/// 1. Compact multi-line `[seg-XXXXXX] text` / `[DROP seg-XXXXXX]` (primary protocol);
/// 2. `[seg-XXXXXX] [DROP]` and `seg-XXXXXX: text` variants;
/// 3. JSON array `[{"segment_id":...,"corrected":...}, ...]`;
/// 4. Single JSON object or JSON-lines (one JSON object per line).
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
        // Bare empty string without a verified pure-filler drop is strictly rejected: the LLM
        // must never silently swallow real speech.
        return GuardrailVerdict::Rejected(GuardrailRejectReason::EmptyCorrected);
    }
    if corrected == orig.trim() {
        return GuardrailVerdict::Unchanged;
    }

    // Guardrail 2: meeting-calibrated anti-expansion & anti-truncation with full Unicode tokens
    // and `+2.0` Latin technical-term restoration compensation.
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
        return GuardrailVerdict::Rejected(GuardrailRejectReason::MandarinToCantonese { introduced });
    }

    GuardrailVerdict::Accepted(corrected.to_owned())
}

/// Run all 3 upgraded meeting-domain deterministic post-guardrails on a raw LLM completion string.
pub fn apply_mic_guardrails(
    expected_segment_id: &str,
    orig: &str,
    readonly_context: &[CorrectorContextEntry],
    raw_llm_output: &str,
) -> GuardrailVerdict {
    // Guardrail 1: strip at most one outer code fence, parse JSON or `[seg-XXXXXX]` line,
    // verify segment_id bijection and the deterministic pure-filler drop gate.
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

        if payload.drop {
            return if is_pure_filler_or_noise_drop(orig) {
                GuardrailVerdict::Discard
            } else {
                GuardrailVerdict::Rejected(GuardrailRejectReason::UnverifiedDrop)
            };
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
                if is_pure_filler_or_noise_drop(orig) {
                    GuardrailVerdict::Discard
                } else {
                    GuardrailVerdict::Rejected(GuardrailRejectReason::UnverifiedDrop)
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

/// Convenience wrapper over [`apply_mic_guardrails`] with empty context (`base_text == orig`).
pub fn apply_guardrails(
    expected_segment_id: &str,
    orig: &str,
    raw_llm_output: &str,
) -> GuardrailVerdict {
    apply_mic_guardrails(expected_segment_id, orig, &[], raw_llm_output)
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
    /// Becomes `true` once the gateway accepts a request with HTTP 200 so unrelated later 400s
    /// never loop retrying optional extensions.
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
    batch_label: &str,
    attempt: usize,
    user_prompt: &str,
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
                content: SYSTEM_PROMPT,
            },
            ChatMessage {
                role: "user",
                content: user_prompt,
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
                    "batch={batch_label} attempt={attempt} elapsed_ms={elapsed_ms} {detail}"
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
                    "batch={batch_label} attempt={attempt} elapsed_ms={elapsed_ms} {detail}"
                )));
            }
        },
    };

    if !status.is_success() {
        let elapsed_ms = started.elapsed().as_millis();
        let snippet = truncate_chars(raw_body.trim(), 240);
        let msg = format!(
            "HTTP {} (batch={batch_label} attempt={attempt} elapsed_ms={elapsed_ms}): {snippet}",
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
    batch_label: &str,
    attempt: usize,
    user_prompt: &str,
    caps: &CorrectorCapabilities,
    timeout: Duration,
    cancel: &CancellationToken,
) -> Result<String, CorrectorHttpError> {
    let deadline = Instant::now() + timeout;

    for _adaptive_step in 0..6 {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining < Duration::from_millis(50) {
            return Err(CorrectorHttpError::Transient(format!(
                "batch={batch_label} attempt={attempt} timeout ({timeout:?}) exhausted during HTTP 400 fallback"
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
            batch_label,
            attempt,
            user_prompt,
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
                // `enable_thinking` / `reasoning_effort` rejection strips ONLY the extended
                // thinking extensions while KEEPING `thinking: {"type": "disabled"}`.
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
                // Generic HTTP 400 fallback sequence before the first HTTP 200 confirmation,
                // stripping ONE optional extension per step:
                // extended_thinking -> json_object -> thinking -> max_tokens.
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
        "HTTP 400 (batch={batch_label} attempt={attempt}): exhausted adaptive fallback steps"
    )))
}

/// Format a cross-sentence micro-batch user prompt with read-only preceding context and
/// `[seg-XXXXXX] text` target lines.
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
                    "stenel-mic-corrector: transient failure retrying ({attempt}/{max_attempts}, backoff={}ms): {msg}",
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
    source_origin: CorrectorContextOrigin,
}

struct SharedState {
    pending: VecDeque<PendingUtterance>,
    dropped: VecDeque<PendingUtterance>,
    closed: bool,
}

/// Non-blocking, cloneable handle for feeding utterances and context snapshots into `CorrectorActor`.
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
    /// (capacity `CORRECTOR_QUEUE_CAPACITY` = 24). Preserved for cloud-only fallback compatibility.
    ///
    /// If the queue is full, drops the **oldest** pending utterance and wakes the actor to emit
    /// its fallback `Correction` event so Emacs frees its overlay.
    /// Non-`UtteranceFinal` events are ignored and return `false`.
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
            source_origin: CorrectorContextOrigin::Asr,
        })
    }

    /// Non-blocking enqueue for hybrid dual-pass refinement (`base_text` vs `source_text`).
    ///
    /// - `base_text`: normalized local draft already finalized in Emacs (`snapshot-text` anchor).
    /// - `source_text`: higher-precision text (cloud ASR refinement when available, or `base_text`);
    ///   if empty/whitespace, safely falls back to `base_text` with `has_cloud_refinement = false`.
    /// - `has_cloud_refinement`: when `true` and `source_text != base_text`, any LLM failure,
    ///   timeout, guardrail rejection, 429 cooldown, queue eviction, or paused circuit-breaker
    ///   still emits `Correction { corrected_text: source_text, changed: true }` so cloud
    ///   refinement lands cleanly in Emacs.
    pub fn try_enqueue_hybrid(
        &self,
        segment_id: String,
        base_text: String,
        source_text: String,
        has_cloud_refinement: bool,
    ) -> bool {
        if base_text.trim().is_empty() {
            return false;
        }
        let (effective_source, effective_has_cloud) = if source_text.trim().is_empty() {
            (base_text.clone(), false)
        } else {
            (source_text, has_cloud_refinement)
        };
        let source_origin = if effective_has_cloud {
            CorrectorContextOrigin::Asr
        } else {
            CorrectorContextOrigin::LocalDraft
        };
        self.enqueue_pending(PendingUtterance {
            segment_id,
            base_text,
            source_text: effective_source,
            has_cloud_refinement: effective_has_cloud,
            source_origin,
        })
    }

    /// Convenience wrapper over [`Self::try_enqueue_hybrid`] accepting [`CorrectorInput`].
    pub fn try_enqueue_input(&self, input: CorrectorInput) -> bool {
        self.try_enqueue_hybrid(
            input.segment_id,
            input.base_text,
            input.source_text,
            input.has_cloud_refinement,
        )
    }

    fn enqueue_pending(&self, item: PendingUtterance) -> bool {
        let seg_for_ctx = item.segment_id.clone();
        let src_for_ctx = item.source_text.clone();
        let origin_for_ctx = item.source_origin;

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
                "stenel-mic-corrector: queue overflow evicted oldest segment_id={evicted_seg} (queue_len={queue_len}, capacity={CORRECTOR_QUEUE_CAPACITY}, incoming={seg_for_ctx}, has_cloud_refinement={has_cloud})"
            );
        }

        // Record higher-precision `source_text` into the shared context ring immediately
        // (never holding `shared` and `context` locks simultaneously).
        {
            let mut ctx = self.context.lock().unwrap_or_else(|e| e.into_inner());
            ctx.record_with_origin(&seg_for_ctx, &src_for_ctx, origin_for_ctx);
        }

        self.notify.notify_one();
        true
    }

    /// Merge Emacs `context_snapshot` entries into the strictly-preceding context ring buffer.
    pub fn update_context(&self, entries: Vec<CorrectorContextEntry>) {
        let mut ctx = self.context.lock().unwrap_or_else(|e| e.into_inner());
        ctx.merge_snapshot(entries);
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

/// Direct HTTP/1.1 OpenAI-compatible cross-sentence micro-batch LLM corrector actor.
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
    /// Construct a `CorrectorActor` and its non-blocking `CorrectorHandle`.
    ///
    /// - `cooldown_until_ms`: Unix epoch ms dedicated to D4 corrector 429 cooldown (isolated from D3 ASR).
    /// - `paused`: shared `Arc<AtomicBool>` flipped to `true` on HTTP 401/402/403/404.
    pub fn new(
        config: CorrectorConfig,
        initial_context: Vec<CorrectorContextEntry>,
        cooldown_until_ms: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
    ) -> Result<(Self, CorrectorHandle), CorrectorInitError> {
        Self::with_shared_context(
            config,
            Arc::new(Mutex::new(ContextRingBuffer::new(initial_context))),
            cooldown_until_ms,
            paused,
        )
    }

    /// Construct a `CorrectorActor` backed by a session-shared [`ContextRingBuffer`] (allowing
    /// `HybridCoordinator`, `CloudAsrRefiner`, and `CorrectorActor` to share one anti-downgrade ring).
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

    /// Test-only constructor with custom timeout / cooldown / micro-batch settings so unit tests
    /// stay fast (`< 50 ms` batch window) and deterministic.
    #[cfg(test)]
    fn with_batch_settings(
        config: CorrectorConfig,
        initial_context: Vec<CorrectorContextEntry>,
        cooldown_until_ms: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
        timeout: Duration,
        default_rate_limit_cooldown_ms: u64,
        batch_max_items: usize,
        batch_max_wait: Duration,
    ) -> Result<(Self, CorrectorHandle), CorrectorInitError> {
        Self::with_timeout_and_context(
            config,
            Arc::new(Mutex::new(ContextRingBuffer::new(initial_context))),
            cooldown_until_ms,
            paused,
            timeout,
            default_rate_limit_cooldown_ms,
            batch_max_items,
            batch_max_wait,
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
    /// Pending utterances are aggregated into `1..=batch_max_items` (`<= 4`) cross-sentence
    /// micro-batches over up to `batch_max_wait` (`2.5 s`), flushed immediately when the batch is
    /// full, when `closed && pending.is_empty()`, or when the aggregation deadline is reached.
    ///
    /// On `cancel` (e.g. Stage-2 graceful drain 8 s cap), first harvests any already-completed
    /// LLM batch outcomes sitting in `res_rx`, then flushes ALL remaining `dropped`,
    /// `in_flight_meta`, `batch_buf`, and `pending` entries via [`emit_source_fallback`] so
    /// completed cloud ASR refinements are never discarded.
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
            // 1. Emit fallback corrections immediately for any oldest items evicted by queue overflow
            //    (preserving cloud refinement when present).
            let evicted: Vec<PendingUtterance> = {
                let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.dropped.drain(..).collect()
            };
            for item in evicted {
                if emit_item_fallback(&event_tx, item).await.is_err() {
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
                    if emit_item_fallback(&event_tx, item).await.is_err() {
                        return;
                    }
                }
                let drained: Vec<PendingUtterance> = {
                    let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                    guard.pending.drain(..).collect()
                };
                for item in drained {
                    if emit_item_fallback(&event_tx, item).await.is_err() {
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

                // If D4 429 cooldown is active, flush buffered + pending items via fallback.
                if is_in_cooldown(&self.cooldown_until_ms) {
                    batch_deadline = None;
                    for item in batch_buf.drain(..) {
                        if emit_item_fallback(&event_tx, item).await.is_err() {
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
                    if emit_item_fallback(&event_tx, item).await.is_err() {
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
                    // Release the concurrency permit strictly BEFORE waking the actor.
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
                                "stenel-mic-corrector: bad request after fallback (batch={}): {message}",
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
                                "stenel-mic-corrector: rate limited (batch={}, cooldown_ms={cd_ms}): {message}",
                                outcome.batch_label
                            );
                            if emit_batch_fallback(&event_tx, outcome.items).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::Unreachable(message)) => {
                            eprintln!(
                                "stenel-mic-corrector: unreachable (batch={}): {message}",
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
                                "stenel-mic-corrector: transient error exhausted retries (batch={}): {message}",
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
                    "stenel-mic-corrector: cancelled with {} unfinished item(s) ({cloud_count} with cloud refinement); flushing source fallbacks before exit",
                    flush_items.len()
                );
            }

            for item in flush_items {
                if emit_item_fallback(&event_tx, item).await.is_err() {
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

/// Validate and emit one verdict per micro-batch item, enforcing the 027 §2.5 anti-pollution rule:
/// an LLM correction may only be promoted to `Corrected` context when the segment was cloud-ASR
/// verified (`has_cloud_refinement`) or is already `Asr`-origin, so unrefined local drafts can
/// never poison high-precision context for later cloud ASR or LLM passes.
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
                if is_pure_filler_or_noise_drop(&item.source_text) {
                    GuardrailVerdict::Discard
                } else {
                    GuardrailVerdict::Rejected(GuardrailRejectReason::UnverifiedDrop)
                }
            }
            Some(BatchParsedItem::Text { corrected, changed }) => {
                validate_corrected_text(&item.source_text, corrected, *changed, &rolling_context)
            }
            None => {
                eprintln!(
                    "stenel-mic-corrector: batch response missing {}; falling back to source",
                    item.segment_id
                );
                GuardrailVerdict::Unchanged
            }
        };

        let mut committed_for_rolling = item.source_text.clone();
        match verdict {
            GuardrailVerdict::Accepted(llm_corrected) => {
                let promotable = item.has_cloud_refinement
                    || item.source_origin >= CorrectorContextOrigin::Asr;
                if promotable {
                    let mut ctx = context.lock().unwrap_or_else(|e| e.into_inner());
                    ctx.record_corrected(&item.segment_id, &llm_corrected);
                } else {
                    // Pure local draft never verified by cloud ASR: keep the unverified text at
                    // `LocalDraft` so it can never poison high-precision context.
                    eprintln!(
                        "stenel-mic-corrector: not promoting unverified local draft to Corrected context segment_id={}",
                        item.segment_id
                    );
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
            GuardrailVerdict::Discard => {
                eprintln!(
                    "stenel-mic-corrector: verified pure-filler segment dropped segment_id={}",
                    item.segment_id
                );
                {
                    let mut ctx = context.lock().unwrap_or_else(|e| e.into_inner());
                    ctx.remove_segment(&item.segment_id);
                }
                event_tx
                    .send(CorrectorEvent::Correction {
                        segment_id: item.segment_id.clone(),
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
                    "stenel-mic-corrector: guardrail blocked {}: {reason:?}",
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
    item: PendingUtterance,
) -> Result<(), mpsc::error::SendError<CorrectorEvent>> {
    emit_source_fallback(
        event_tx,
        item.segment_id,
        item.base_text,
        item.source_text,
        item.has_cloud_refinement,
    )
    .await
}

/// Build a fallback `CorrectorEvent::Correction` preserving cloud ASR refinement when present.
///
/// - When `has_cloud_refinement` is `true` and `source_text.trim()` is non-empty and differs from
///   `base_text.trim()`, emits `changed: true` with `corrected_text = source_text.trim()`.
/// - Otherwise emits `changed: false` with `corrected_text = base_text` so Emacs frees `seg-ov`.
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
    use std::collections::HashMap;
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
                    405 => "Method Not Allowed",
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
                                resp.body.len()
                            );
                            for (k, v) in resp.extra_headers {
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

    fn make_final_event(seg_id: &str, text: &str) -> AsrEvent {
        AsrEvent::UtteranceFinal {
            segment_id: seg_id.to_owned(),
            revision: 100,
            text: text.to_owned(),
            start_ms: 0,
            end_ms: 1000,
        }
    }

    /// Raw `messages[1].content` (the `[CONTEXT]` + `[TARGET]` batch prompt).
    fn user_prompt(req: &RecordedHttpRequest) -> String {
        let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
        v["messages"][1]["content"].as_str().unwrap().to_owned()
    }

    fn parse_prompt_section(prompt: &str, header: &str) -> Vec<(String, String)> {
        let mut out = Vec::new();
        let mut inside = false;
        for line in prompt.lines() {
            let trimmed = line.trim();
            if trimmed == header {
                inside = true;
                continue;
            }
            if trimmed == "[CONTEXT]" || trimmed == "[TARGET]" {
                inside = trimmed == header;
                continue;
            }
            if !inside {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix('[')
                && let Some(close) = rest.find(']')
            {
                let seg = rest[..close].trim().to_owned();
                let text = rest[close + 1..].trim().to_owned();
                out.push((seg, text));
            }
        }
        out
    }

    fn prompt_targets(prompt: &str) -> Vec<(String, String)> {
        parse_prompt_section(prompt, "[TARGET]")
    }

    fn prompt_context(prompt: &str) -> Vec<(String, String)> {
        parse_prompt_section(prompt, "[CONTEXT]")
    }

    #[test]
    fn canonical_v1_chat_completions_url_construction() {
        assert_eq!(
            build_chat_completions_url("https://ai.ctaigw.cn"),
            "https://ai.ctaigw.cn/v1/chat/completions"
        );
        assert_eq!(
            build_chat_completions_url("https://ai.ctaigw.cn/"),
            "https://ai.ctaigw.cn/v1/chat/completions"
        );
        assert_eq!(
            build_chat_completions_url("https://ai.ctaigw.cn/v1"),
            "https://ai.ctaigw.cn/v1/chat/completions"
        );
        assert_eq!(
            build_chat_completions_url("https://ai.ctaigw.cn/v1/"),
            "https://ai.ctaigw.cn/v1/chat/completions"
        );
        assert_eq!(
            build_chat_completions_url("https://proxy.example.com/openai/v1///"),
            "https://proxy.example.com/openai/v1/chat/completions"
        );
    }

    #[test]
    fn timeout_tokens_batch_window_and_meeting_prompt_protocol() {
        assert_eq!(CORRECTOR_TIMEOUT, Duration::from_secs(8));
        assert_eq!(CORRECTOR_PER_ATTEMPT_TIMEOUT, Duration::from_secs(8));
        assert_eq!(CORRECTOR_MAX_TOKENS, 512);
        assert_eq!(CORRECTOR_BATCH_MAX_ITEMS, 4);
        assert_eq!(CORRECTOR_BATCH_MAX_WAIT, Duration::from_millis(2_500));

        // Byte-constant meeting-domain batch protocol prompt.
        assert!(SYSTEM_PROMPT.contains("[CONTEXT]"));
        assert!(SYSTEM_PROMPT.contains("[TARGET]"));
        assert!(SYSTEM_PROMPT.contains("[DROP seg-XXXXXX]"));
        assert!(SYSTEM_PROMPT.contains("[seg-XXXXXX] 修正后文本"));
        assert!(SYSTEM_PROMPT.contains("粤语"));
        assert!(SYSTEM_PROMPT.contains("普通话"));
        assert!(SYSTEM_PROMPT.contains("Emacs"));
        assert!(SYSTEM_PROMPT.contains("1–3 字极短"));

        let prompt = format_batch_user_prompt(
            &[CorrectorContextEntry {
                segment_id: "pre_session".into(),
                origin: CorrectorContextOrigin::User,
                text: "会议主题".into(),
            }],
            &[("seg-000001", "呃 这个方案"), ("seg-000002", "唔系")],
        );
        assert_eq!(
            prompt,
            "[CONTEXT]\n[pre_session] 会议主题\n\n[TARGET]\n[seg-000001] 呃 这个方案\n[seg-000002] 唔系\n"
        );
        let empty = format_batch_user_prompt(&[], &[("seg-000003", "对")]);
        assert_eq!(empty, "[CONTEXT]\n(无)\n\n[TARGET]\n[seg-000003] 对\n");
    }

    #[test]
    fn guardrails_accept_line_protocol_legacy_json_and_stutter_smoothing() {
        // Primary `[seg-XXXXXX] text` batch protocol.
        let orig = "呃 佢佢哋 唔系 咁讲嘅 这个 以麦克斯 的 replace 函数";
        assert_eq!(
            apply_guardrails(
                "seg-000042",
                orig,
                "[seg-000042] 佢哋唔系咁讲嘅，这个 Emacs 的 replace 函数。\n[seg-000043] 其他句子\n"
            ),
            GuardrailVerdict::Accepted("佢哋唔系咁讲嘅，这个 Emacs 的 replace 函数。".to_owned())
        );

        // Legacy JSON object with `#[serde(default)]` fields.
        let legacy = r#"{"segment_id":"seg-000042","corrected":"佢哋唔系咁讲嘅，这个 Emacs 的 replace 函数。","changed":true}"#;
        assert_eq!(
            apply_guardrails("seg-000042", orig, legacy),
            GuardrailVerdict::Accepted("佢哋唔系咁讲嘅，这个 Emacs 的 replace 函数。".to_owned())
        );

        // JSON with only `segment_id` + `corrected` (missing `changed`) still parses.
        assert_eq!(
            apply_guardrails(
                "seg-000042",
                orig,
                r#"{"segment_id":"seg-000042","corrected":"佢哋唔系咁讲嘅，这个 Emacs 的 replace 函数。"}"#
            ),
            GuardrailVerdict::Accepted("佢哋唔系咁讲嘅，这个 Emacs 的 replace 函数。".to_owned())
        );

        // `seg-XXXXXX: text` fallback variant.
        assert_eq!(
            apply_guardrails("seg-000045", "拒地唔系咁讲嘅", "seg-000045: 佢哋唔系咁讲嘅"),
            GuardrailVerdict::Accepted("佢哋唔系咁讲嘅".to_owned())
        );

        // Long English identifier replacing phonetic Chinese must NOT trip expansion.
        assert_eq!(
            apply_guardrails(
                "seg-000043",
                "这个 瑞普雷斯 函数 唔错",
                "[seg-000043] 这个 replace-region-contents 函数唔错。"
            ),
            GuardrailVerdict::Accepted("这个 replace-region-contents 函数唔错。".to_owned())
        );

        // Filler-interleaved stutter `A [filler] A` folded safely.
        assert_eq!(
            apply_guardrails(
                "seg-000044",
                "我 呃 我 觉得 呢个 嗯 呢个 方案 嘅 性能 表现 真系 好 唔错",
                "[seg-000044] 我觉得呢个方案嘅性能表现真系好唔错。"
            ),
            GuardrailVerdict::Accepted("我觉得呢个方案嘅性能表现真系好唔错。".to_owned())
        );
    }

    #[test]
    fn guardrail_1_blocks_wrong_segment_id_and_garbage_output() {
        let orig = "佢哋唔系咁讲嘅";
        assert!(matches!(
            apply_guardrails(
                "seg-000001",
                orig,
                r#"{"segment_id":"seg-999999","corrected":"佢哋唔系咁讲嘅。","changed":true}"#
            ),
            GuardrailVerdict::Rejected(GuardrailRejectReason::SegmentIdMismatch { .. })
        ));
        // Batch response for another segment only.
        assert!(matches!(
            apply_guardrails("seg-000001", orig, "[seg-000002] 佢哋唔系咁讲嘅。"),
            GuardrailVerdict::Rejected(GuardrailRejectReason::SegmentIdMismatch { .. })
        ));
        // Unparseable output.
        assert!(matches!(
            apply_guardrails("seg-000001", orig, "好的，我帮你修正如下："),
            GuardrailVerdict::Rejected(GuardrailRejectReason::InvalidJson(_))
        ));
        // Bare empty corrected without a verified drop is rejected.
        assert!(matches!(
            apply_guardrails(
                "seg-000001",
                "这句话不能被静默吞掉",
                r#"{"segment_id":"seg-000001","corrected":"","changed":true}"#
            ),
            GuardrailVerdict::Rejected(GuardrailRejectReason::EmptyCorrected)
        ));
    }

    #[test]
    fn guardrail_2_short_line_protection_latin_compensation_and_unicode() {
        // 1–3 unit short lines: punctuation/homophone fix allowed, hallucinated expansion blocked.
        assert_eq!(
            apply_guardrails("seg-000001", "对", "[seg-000001] 对。"),
            GuardrailVerdict::Accepted("对。".into())
        );
        assert_eq!(
            apply_guardrails("seg-000001", "Wait", "[seg-000001] Wait!"),
            GuardrailVerdict::Accepted("Wait!".into())
        );
        assert!(matches!(
            apply_guardrails("seg-000001", "对", "[seg-000001] 对，没错呀！"),
            GuardrailVerdict::Rejected(GuardrailRejectReason::HallucinationExpansion { .. })
        ));

        // `+2.0` Latin truncation compensation: long Chinese phonetic spelling compressed into
        // English technical terms must pass (raw units alone would fail the 0.50 ratio).
        assert_eq!(
            apply_guardrails(
                "seg-000002",
                "这个叫艾斯奎尔来特和库伯内蒂斯",
                "[seg-000002] 这个叫 SQLite 和 Kubernetes。"
            ),
            GuardrailVerdict::Accepted("这个叫 SQLite 和 Kubernetes。".to_owned())
        );

        // Genuine half-sentence truncation without Latin restoration is still blocked.
        assert!(matches!(
            apply_guardrails(
                "seg-000003",
                "今天我们主要讲解一下如何在生产环境部署高可用集群并且做好监控告警",
                "[seg-000003] 今天我们讲解集群部署。"
            ),
            GuardrailVerdict::Rejected(GuardrailRejectReason::ExcessiveTruncation { .. })
        ));

        // Anti-expansion on a long sentence.
        assert!(matches!(
            apply_guardrails(
                "seg-000004",
                "佢哋今日开会",
                "[seg-000004] 佢哋今日下昼三点喺会议室开会评审完整声学回声消除架构方案"
            ),
            GuardrailVerdict::Rejected(GuardrailRejectReason::HallucinationExpansion { .. })
        ));

        // Full Unicode tokenizer coverage (accented Latin + Kana count as units).
        let tokens = tokenize_semantic("Schrödinger 的 naïve 方程 ありがとう");
        assert!(semantic_unit_count(&tokens) >= 7.0);
        assert_eq!(tokenize_semantic("SQLite 和 Kubernetes").len(), 3);
    }

    #[test]
    fn guardrail_3_context_aware_cantonese_and_mandarin_preservation() {
        // 1. Cantonese -> Mandarin rewrite blocked in a Cantonese sentence.
        for (orig, rewritten) in [
            ("佢哋唔系咁讲嘅", "他们不是这样说的"),
            ("点解佢唔睇呢个文档", "为什么他不看这个文档"),
            ("仲有啲问题未返嚟", "还有些问题未回来"),
            ("畀佢攞走咗", "给他拿走了"),
            ("點解冇講", "為什麼沒有說"),
        ] {
            let llm = format!("[seg-000010] {rewritten}");
            let verdict = apply_guardrails("seg-000010", orig, &llm);
            assert!(
                matches!(
                    verdict,
                    GuardrailVerdict::Rejected(GuardrailRejectReason::CantoneseToMandarin { .. })
                ),
                "expected Cantonese->Mandarin block for `{orig}` -> `{rewritten}`, got {verdict:?}"
            );
        }

        // 2. Cross-register `係` / `講` / `返` are NO LONGER unconditionally blacklisted: isolated
        //    Cantonese-char slips inside a Mandarin sentence with Mandarin context get repaired.
        assert_eq!(
            apply_guardrails("seg-000011", "这个係可以的", "[seg-000011] 这个是可以的"),
            GuardrailVerdict::Accepted("这个是可以的".to_owned())
        );
        assert_eq!(
            apply_guardrails(
                "seg-000012",
                "我们今天讲一下返回值的定义",
                "[seg-000012] 我们今天说一下返回值的定义。"
            ),
            GuardrailVerdict::Accepted("我们今天说一下返回值的定义。".to_owned())
        );
        assert_eq!(
            apply_guardrails("seg-000013", "帮我返去上一页", "[seg-000013] 帮我回去上一页"),
            GuardrailVerdict::Accepted("帮我回去上一页".to_owned())
        );

        // 3. Genuine Cantonese context stays strictly protected (唔 -> 不 blocked).
        let cantonese_ctx = vec![CorrectorContextEntry {
            segment_id: "seg-000001".into(),
            origin: CorrectorContextOrigin::Asr,
            text: "今日我哋睇下呢个视频嘅重点".into(),
        }];
        assert!(matches!(
            apply_mic_guardrails(
                "seg-000002",
                "我唔系好明",
                &cantonese_ctx,
                "[seg-000002] 我不是很明白"
            ),
            GuardrailVerdict::Rejected(GuardrailRejectReason::CantoneseToMandarin { .. })
        ));
        // Context-aware Cantonese homophone repair in Cantonese context passes.
        assert_eq!(
            apply_mic_guardrails("seg-000002", "吴细", &cantonese_ctx, "[seg-000002] 唔系。"),
            GuardrailVerdict::Accepted("唔系。".to_owned())
        );

        // 4. Reverse guard blocks fabricating Cantonese in pure Mandarin context.
        let mandarin_ctx = vec![CorrectorContextEntry {
            segment_id: "seg-000001".into(),
            origin: CorrectorContextOrigin::Asr,
            text: "今天我们来学习数据结构".into(),
        }];
        for (orig, mutated) in [
            ("给他讲一下这个思路", "给佢讲一下呢个思路"),
            ("看出来了", "睇得出嚟"),
            ("不要这样做", "唔好咁做"),
            ("没有东西", "冇嘢"),
        ] {
            let llm = format!("[seg-000002] {mutated}");
            let verdict = apply_mic_guardrails("seg-000002", orig, &mandarin_ctx, &llm);
            assert!(
                matches!(
                    verdict,
                    GuardrailVerdict::Rejected(GuardrailRejectReason::MandarinToCantonese { .. })
                ),
                "expected Mandarin->Cantonese block for `{orig}` -> `{mutated}`, got {verdict:?}"
            );
        }
    }

    #[test]
    fn drop_gate_allows_pure_filler_but_protects_substantive_sentences() {
        for pure in ["嗯。", "呃，啊", "um uh", "那个，就是说", "额…", "啊，嗯"] {
            assert!(
                is_pure_filler_or_noise_drop(pure),
                "`{pure}` must be recognised as pure filler/noise"
            );
            assert_eq!(
                apply_guardrails("seg-000001", pure, "[DROP seg-000001]"),
                GuardrailVerdict::Discard,
                "`{pure}` must be droppable"
            );
            // JSON drop alias variants are accepted too.
            assert_eq!(
                apply_guardrails(
                    "seg-000001",
                    pure,
                    r#"{"segment_id":"seg-000001","drop":true}"#
                ),
                GuardrailVerdict::Discard
            );
        }

        for substantive in ["我觉得可以", "好", "对", "唔系", "Yeah", "那个方案很好"] {
            assert!(
                !is_pure_filler_or_noise_drop(substantive),
                "`{substantive}` carries real meaning and must never be droppable"
            );
            assert_eq!(
                apply_guardrails("seg-000001", substantive, "[DROP seg-000001]"),
                GuardrailVerdict::Rejected(GuardrailRejectReason::UnverifiedDrop)
            );
            assert_eq!(
                apply_guardrails(
                    "seg-000001",
                    substantive,
                    "[seg-000001] [DROP]"
                ),
                GuardrailVerdict::Rejected(GuardrailRejectReason::UnverifiedDrop)
            );
        }
    }

    #[test]
    fn batch_parser_supports_all_line_and_json_variants() {
        let raw = "```\n[CONTEXT]\n[seg-000001] 前文\n\n[TARGET]\n[seg-000002] 修正后句子\n[DROP seg-000003]\n[seg-000004] [DROP]\nseg-000005: 冒号句子\n```";
        let parsed = parse_batch_llm_output(raw);
        assert_eq!(
            parsed.get("seg-000002"),
            Some(&BatchParsedItem::Text {
                corrected: "修正后句子".into(),
                changed: None,
            })
        );
        assert_eq!(parsed.get("seg-000003"), Some(&BatchParsedItem::Drop));
        assert_eq!(parsed.get("seg-000004"), Some(&BatchParsedItem::Drop));
        assert_eq!(
            parsed.get("seg-000005"),
            Some(&BatchParsedItem::Text {
                corrected: "冒号句子".into(),
                changed: None,
            })
        );

        // JSON array.
        let arr = r#"[{"segment_id":"seg-000006","corrected":"甲","changed":true},{"segment_id":"seg-000007","drop":true}]"#;
        let parsed_arr = parse_batch_llm_output(arr);
        assert_eq!(
            parsed_arr.get("seg-000006"),
            Some(&BatchParsedItem::Text {
                corrected: "甲".into(),
                changed: Some(true),
            })
        );
        assert_eq!(parsed_arr.get("seg-000007"), Some(&BatchParsedItem::Drop));

        // JSON-lines with `#[serde(default)]` (missing `changed` / `corrected`).
        let jsonl = "{\"segment_id\":\"seg-000008\",\"corrected\":\"乙\"}\n{\"segment_id\":\"seg-000009\",\"discard\":true}";
        let parsed_jsonl = parse_batch_llm_output(jsonl);
        assert_eq!(
            parsed_jsonl.get("seg-000008"),
            Some(&BatchParsedItem::Text {
                corrected: "乙".into(),
                changed: Some(false),
            })
        );
        assert_eq!(parsed_jsonl.get("seg-000009"), Some(&BatchParsedItem::Drop));
    }

    #[test]
    fn guardrail_2_allows_discourse_filler_and_non_adjacent_self_restart_smoothing() {
        assert_eq!(
            apply_guardrails(
                "seg-000021",
                "这完全是看起来，这完全就不对呀，看起来就是。",
                "[seg-000021] 这看起来完全不对呀。"
            ),
            GuardrailVerdict::Accepted("这看起来完全不对呀。".to_owned())
        );
        assert_eq!(
            apply_guardrails(
                "seg-000022",
                "旁路，旁路改写，它就是旁路改写。",
                "[seg-000022] 它就是旁路改写。"
            ),
            GuardrailVerdict::Accepted("它就是旁路改写。".to_owned())
        );
        assert_eq!(
            apply_guardrails(
                "seg-000023",
                "那个，我觉得，那个，这个方案，那个，非常合理。",
                "[seg-000023] 我觉得这个方案非常合理。"
            ),
            GuardrailVerdict::Accepted("我觉得这个方案非常合理。".to_owned())
        );
        assert!(matches!(
            apply_guardrails(
                "seg-000024",
                "这完全是看起来，这完全就不对呀，看起来就是。",
                "[seg-000024] 不对呀。"
            ),
            GuardrailVerdict::Rejected(GuardrailRejectReason::ExcessiveTruncation { .. })
        ));
        assert!(matches!(
            apply_guardrails(
                "seg-000025",
                "那个今天下午两点钟我们要开会评审整个音频采集与回声消除架构方案",
                "[seg-000025] 今天开会评审。"
            ),
            GuardrailVerdict::Rejected(GuardrailRejectReason::ExcessiveTruncation { .. })
        ));
    }

    #[test]
    fn strictly_preceding_context_prevents_self_pollution_and_prioritizes_provenance() {
        let mut ring = ContextRingBuffer::new(vec![CorrectorContextEntry {
            segment_id: "pre_session".into(),
            origin: CorrectorContextOrigin::User,
            text: "会前笔记：Emacs 31".into(),
        }]);

        ring.record_asr("seg-000001", "第一句原始");
        ring.record_corrected("seg-000001", "第一句已纠错");
        ring.record_asr("seg-000001", "第一句覆盖尝试");
        ring.merge_snapshot(vec![
            CorrectorContextEntry {
                segment_id: "seg-000001".into(),
                origin: CorrectorContextOrigin::User,
                text: "第一句用户手改".into(),
            },
            CorrectorContextEntry {
                segment_id: "seg-000002".into(),
                origin: CorrectorContextOrigin::Corrected,
                text: "第二句已纠错".into(),
            },
            CorrectorContextEntry {
                segment_id: "seg-000003".into(),
                origin: CorrectorContextOrigin::Asr,
                text: "第三句自身".into(),
            },
            CorrectorContextEntry {
                segment_id: "seg-000004".into(),
                origin: CorrectorContextOrigin::Asr,
                text: "第四句后继".into(),
            },
        ]);

        let ctx = ring.select_strictly_preceding("seg-000003");
        assert_eq!(ctx.len(), 3);
        assert_eq!(ctx[0].segment_id, "pre_session");
        assert_eq!(ctx[1].segment_id, "seg-000001");
        assert_eq!(ctx[1].origin, CorrectorContextOrigin::User);
        assert_eq!(ctx[1].text, "第一句用户手改");
        assert_eq!(ctx[2].segment_id, "seg-000002");
        assert_eq!(ctx[2].origin, CorrectorContextOrigin::Corrected);

        // `remove_segment` purges dropped segments from the ring.
        ring.remove_segment("seg-000002");
        assert!(
            ring.select_strictly_preceding("seg-000003")
                .iter()
                .all(|e| e.segment_id != "seg-000002")
        );

        for i in 4..=10 {
            ring.record_asr(&format!("seg-{i:06}"), &format!("句子-{i}"));
        }
        let ctx_10 = ring.select_strictly_preceding("seg-000010");
        assert_eq!(ctx_10.len(), 5);
        assert_eq!(ctx_10[0].segment_id, "seg-000005");
        assert_eq!(ctx_10[4].segment_id, "seg-000009");
    }

    #[test]
    fn four_tier_context_ring_prevents_local_draft_downgrade_and_filters_high_precision() {
        let mut ring = ContextRingBuffer::new(vec![CorrectorContextEntry {
            segment_id: "pre_session".into(),
            origin: CorrectorContextOrigin::User,
            text: "会前术语：Sonora AEC3".into(),
        }]);

        ring.record_local_draft("seg-000001", "佢哋唔系啖讲嘅");
        ring.record_cloud_asr("seg-000001", "佢哋唔系咁讲嘅。");
        ring.record_local_draft("seg-000001", "迟到低精草稿");
        ring.record_local_draft("seg-000002", "第二句未精修草稿");

        let all_for_3 = ring.select_strictly_preceding("seg-000003");
        assert_eq!(all_for_3.len(), 3);
        assert_eq!(all_for_3[1].text, "佢哋唔系咁讲嘅。");
        assert_eq!(all_for_3[1].origin, CorrectorContextOrigin::Asr);
        assert_eq!(all_for_3[2].origin, CorrectorContextOrigin::LocalDraft);

        let hp_for_3 = ring.select_strictly_preceding_high_precision("seg-000003");
        assert_eq!(hp_for_3.len(), 2);
        assert_eq!(hp_for_3[0].segment_id, "pre_session");
        assert_eq!(hp_for_3[1].segment_id, "seg-000001");
        assert_eq!(
            ring.format_high_precision_bias("seg-000003"),
            "会前术语：Sonora AEC3\n佢哋唔系咁讲嘅。"
        );
    }

    #[tokio::test]
    async fn micro_batch_groups_up_to_four_segments_in_one_request() {
        let request_count = Arc::new(AtomicUsize::new(0));
        let req_bg = Arc::clone(&request_count);
        let batch_sizes = Arc::new(Mutex::new(Vec::<usize>::new()));
        let sizes_bg = Arc::clone(&batch_sizes);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            req_bg.fetch_add(1, Ordering::SeqCst);
            assert_eq!(req.method, "POST");
            assert_eq!(req.path, "/v1/chat/completions");
            assert_eq!(
                req.headers.get("authorization").map(String::as_str),
                Some("Bearer k")
            );
            let prompt = user_prompt(&req);
            let targets = prompt_targets(&prompt);
            sizes_bg.lock().unwrap().push(targets.len());
            let reply: Vec<(String, String)> = targets
                .into_iter()
                .map(|(seg, text)| (seg, format!("{text}。")))
                .collect();
            let mut content = String::new();
            for (seg, text) in reply {
                content.push_str(&format!("[{seg}] {text}\n"));
            }
            MockHttpResponse::json(200, openai_chat_json(&content))
        })
        .await;

        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        for i in 1..=4u64 {
            assert!(handle.try_enqueue(make_final_event(
                &format!("seg-{i:06}"),
                &format!("佢哋第{i}句唔系咁讲嘅"),
            )));
        }

        let mut corrected = HashMap::new();
        while corrected.len() < 4 {
            let ev = tokio::time::timeout(Duration::from_secs(3), ev_rx.recv())
                .await
                .unwrap()
                .unwrap();
            if let CorrectorEvent::Correction {
                segment_id,
                corrected_text,
                changed,
                drop,
                ..
            } = ev
            {
                assert!(!drop);
                assert!(changed);
                corrected.insert(segment_id, corrected_text);
            }
        }
        handle.close();
        task.await.unwrap();
        stop_srv.cancel();

        assert_eq!(request_count.load(Ordering::SeqCst), 1, "4 sentences must share one request");
        assert_eq!(batch_sizes.lock().unwrap().as_slice(), &[4]);
        for i in 1..=4u64 {
            assert_eq!(
                corrected.get(&format!("seg-{i:06}")),
                Some(&format!("佢哋第{i}句唔系咁讲嘅。"))
            );
        }
    }

    #[tokio::test]
    async fn batch_window_flushes_partial_batch_after_deadline() {
        let request_count = Arc::new(AtomicUsize::new(0));
        let req_bg = Arc::clone(&request_count);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            req_bg.fetch_add(1, Ordering::SeqCst);
            let targets = prompt_targets(&user_prompt(&req));
            let mut content = String::new();
            for (seg, text) in targets {
                content.push_str(&format!("[{seg}] {text}。\n"));
            }
            MockHttpResponse::json(200, openai_chat_json(&content))
        })
        .await;

        let (actor, handle) = CorrectorActor::with_batch_settings(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
            CORRECTOR_TIMEOUT,
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
            4,
            Duration::from_millis(30),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        let started = Instant::now();
        assert!(handle.try_enqueue(make_final_event("seg-000001", "只有一句话")));
        let ev = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "只有一句话".into(),
                corrected_text: "只有一句话。".into(),
                changed: true,
                drop: false,
            }
        );
        assert!(
            started.elapsed() >= Duration::from_millis(20),
            "partial batch must wait for the aggregation window, elapsed={:?}",
            started.elapsed()
        );
        handle.close();
        task.await.unwrap();
        stop_srv.cancel();
        assert_eq!(request_count.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn field_by_field_400_fallback_preserves_thinking_disabled() {
        let observed = Arc::new(Mutex::new(Vec::<(bool, bool, bool)>::new()));
        let obs_bg = Arc::clone(&observed);
        let req_count = Arc::new(AtomicUsize::new(0));
        let count_bg = Arc::clone(&req_count);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let has_thinking = v
                .get("thinking")
                .and_then(|t| t.get("type"))
                .and_then(|t| t.as_str())
                == Some("disabled");
            let has_ext = v.get("enable_thinking").is_some() || v.get("reasoning_effort").is_some();
            let has_rf = v.get("response_format").is_some();
            obs_bg.lock().unwrap().push((has_thinking, has_ext, has_rf));

            let n = count_bg.fetch_add(1, Ordering::SeqCst);
            match n {
                // `enable_thinking` / `reasoning_effort` rejected -> strip ONLY extended_thinking.
                0 => MockHttpResponse::json(
                    400,
                    r#"{"error":{"message":"unknown parameter: enable_thinking"}}"#,
                ),
                _ => MockHttpResponse::json(
                    200,
                    openai_chat_json("[seg-000001] 佢哋唔系咁讲嘅。\n"),
                ),
            }
        })
        .await;

        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        assert!(handle.try_enqueue(make_final_event("seg-000001", "呃 佢哋唔系咁讲嘅")));
        handle.close();

        let ev = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "呃 佢哋唔系咁讲嘅".into(),
                corrected_text: "佢哋唔系咁讲嘅。".into(),
                changed: true,
                drop: false,
            }
        );
        task.await.unwrap();
        stop_srv.cancel();

        let seen = observed.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(
            seen[0],
            (true, true, false),
            "first request must carry thinking:disabled + extended flags and NO response_format"
        );
        assert_eq!(
            seen[1],
            (true, false, false),
            "after enable_thinking rejection thinking:{{\"type\":\"disabled\"}} must be preserved"
        );
        assert!(
            !seen.iter().any(|(_, _, rf)| *rf),
            "batch mode must never force response_format: json_object"
        );
    }

    #[tokio::test]
    async fn http_401_pauses_session_once_and_drains_subsequent_utterances_without_http() {
        let hit_count = Arc::new(AtomicUsize::new(0));
        let hit_bg = Arc::clone(&hit_count);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |_req| {
            hit_bg.fetch_add(1, Ordering::SeqCst);
            MockHttpResponse::json(401, r#"{"error":{"message":"invalid api key"}}"#)
        })
        .await;

        let paused = Arc::new(AtomicBool::new(false));
        let (actor, handle) = CorrectorActor::with_batch_settings(
            CorrectorConfig {
                api_base: format!("{base_url}/v1/"),
                api_key: "bad-key".into(),
                model: "qwen3-flash".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::clone(&paused),
            CORRECTOR_TIMEOUT,
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
            1,
            Duration::from_millis(5),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let actor_task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        handle.try_enqueue(make_final_event("seg-000001", "第一句"));
        let mut events = Vec::new();
        loop {
            let ev = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
                .await
                .unwrap()
                .unwrap();
            let done = matches!(&ev, CorrectorEvent::Correction { segment_id, .. } if segment_id == "seg-000001");
            events.push(ev);
            if done {
                break;
            }
        }
        assert!(
            paused.load(Ordering::Acquire),
            "401 must flip shared corrector_paused = true"
        );

        handle.try_enqueue(make_final_event("seg-000002", "第二句"));
        handle.try_enqueue(make_final_event("seg-000003", "第三句"));
        handle.close();
        while let Some(ev) = ev_rx.recv().await {
            events.push(ev);
        }
        actor_task.await.unwrap();
        stop_srv.cancel();

        assert_eq!(hit_count.load(Ordering::SeqCst), 1, "must never retry or hit HTTP after pause");
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(
                    e,
                    CorrectorEvent::Error { code, fatal: false, .. } if code == ERR_CORRECTOR_AUTH_FAILED
                ))
                .count(),
            1
        );
        assert!(events.contains(&CorrectorEvent::StateChanged(CorrectorHealth::Degraded)));
        assert!(events.contains(&CorrectorEvent::Correction {
            segment_id: "seg-000002".into(),
            revision: 101,
            base_text: "第二句".into(),
            corrected_text: "第二句".into(),
            changed: false,
            drop: false,
        }));
        assert!(events.contains(&CorrectorEvent::Correction {
            segment_id: "seg-000003".into(),
            revision: 101,
            base_text: "第三句".into(),
            corrected_text: "第三句".into(),
            changed: false,
            drop: false,
        }));
    }

    #[tokio::test]
    async fn http_404_pauses_with_model_missing_and_persistent_500_retries_once() {
        let hits_404 = Arc::new(AtomicUsize::new(0));
        let hits_404_bg = Arc::clone(&hits_404);
        let (base_404, stop_404, _srv_404) = spawn_mock_llm_server(move |_req| {
            hits_404_bg.fetch_add(1, Ordering::SeqCst);
            MockHttpResponse::json(404, r#"{"error":{"message":"model not found"}}"#)
        })
        .await;

        let paused = Arc::new(AtomicBool::new(false));
        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_404,
                api_key: "k".into(),
                model: "missing-model".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::clone(&paused),
        )
        .unwrap();
        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));
        handle.try_enqueue(make_final_event("seg-000001", "佢哋好忙"));
        handle.close();

        let mut evs = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            evs.push(ev);
        }
        task.await.unwrap();
        stop_404.cancel();

        assert_eq!(hits_404.load(Ordering::SeqCst), 1);
        assert!(paused.load(Ordering::Acquire));
        assert!(evs.iter().any(|e| matches!(
            e,
            CorrectorEvent::Error { code, fatal: false, .. } if code == ERR_CORRECTOR_MODEL_MISSING
        )));

        // Persistent 500 -> exactly one transient retry (2 hits total), then source fallback.
        let hits_500 = Arc::new(AtomicUsize::new(0));
        let hits_500_bg = Arc::clone(&hits_500);
        let (base_500, stop_500, _srv_500) = spawn_mock_llm_server(move |_req| {
            hits_500_bg.fetch_add(1, Ordering::SeqCst);
            MockHttpResponse::json(500, r#"{"error":{"message":"server error"}}"#)
        })
        .await;

        let (actor_500, handle_500) = CorrectorActor::with_batch_settings(
            CorrectorConfig {
                api_base: base_500,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
            CORRECTOR_TIMEOUT,
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
            1,
            Duration::from_millis(5),
        )
        .unwrap();
        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let task_500 = tokio::spawn(actor_500.run(ev_tx, CancellationToken::new()));
        handle_500.try_enqueue(make_final_event("seg-000001", "第一句500"));
        handle_500.close();

        let ev = tokio::time::timeout(Duration::from_secs(3), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "第一句500".into(),
                corrected_text: "第一句500".into(),
                changed: false,
                drop: false,
            }
        );
        task_500.await.unwrap();
        stop_500.cancel();
        assert_eq!(hits_500.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn shared_429_cooldown_skips_http_and_queue_overflow_evicts_oldest() {
        let hit_count = Arc::new(AtomicUsize::new(0));
        let hit_bg = Arc::clone(&hit_count);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let n = hit_bg.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                MockHttpResponse::json(429, r#"{"error":{"message":"rate limit"}}"#)
                    .with_header("Retry-After", "2")
            } else {
                let targets = prompt_targets(&user_prompt(&req));
                let mut content = String::new();
                for (seg, text) in targets {
                    content.push_str(&format!("[{seg}] ok-{text}\n"));
                }
                MockHttpResponse::json(200, openai_chat_json(&content))
                    .with_delay(Duration::from_millis(120))
            }
        })
        .await;

        let cooldown = Arc::new(AtomicU64::new(0));
        let (actor, handle) = CorrectorActor::with_batch_settings(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::clone(&cooldown),
            Arc::new(AtomicBool::new(false)),
            CORRECTOR_TIMEOUT,
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
            1,
            Duration::from_millis(5),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(64);
        let actor_task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        handle.try_enqueue(make_final_event("seg-000001", "第一句"));
        let ev1 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev1,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "第一句".into(),
                corrected_text: "第一句".into(),
                changed: false,
                drop: false,
            }
        );
        assert!(cooldown.load(Ordering::Acquire) > now_epoch_ms());

        // seg-2 during the cooldown must skip HTTP completely.
        handle.try_enqueue(make_final_event("seg-000002", "冷却中跳过"));
        let ev2 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            ev2,
            CorrectorEvent::Correction { segment_id, changed: false, .. } if segment_id == "seg-000002"
        ));
        assert_eq!(hit_count.load(Ordering::SeqCst), 1);

        // Clear cooldown, saturate Semaphore(4) with slow requests, then overflow the queue and
        // verify the oldest pending utterance is evicted with a `changed: false` fallback.
        cooldown.store(0, Ordering::Release);
        let in_flight_first = 3u64;
        let in_flight_last = in_flight_first + CORRECTOR_MAX_CONCURRENCY as u64;
        for seq in in_flight_first..in_flight_last {
            handle.try_enqueue(make_final_event(&format!("seg-{seq:06}"), &format!("并发槽{seq}")));
        }
        tokio::time::sleep(Duration::from_millis(40)).await;

        let first_queued = in_flight_last;
        let last_queued = first_queued + CORRECTOR_QUEUE_CAPACITY as u64;
        for seq in first_queued..=last_queued {
            handle.try_enqueue(make_final_event(&format!("seg-{seq:06}"), &format!("排队-{seq}")));
        }
        handle.close();

        let mut results = HashMap::new();
        while let Some(ev) = ev_rx.recv().await {
            if let CorrectorEvent::Correction {
                segment_id,
                changed,
                ..
            } = ev
            {
                results.insert(segment_id, changed);
            }
        }
        actor_task.await.unwrap();
        stop_srv.cancel();

        assert_eq!(
            results.get(&format!("seg-{first_queued:06}")),
            Some(&false),
            "oldest pending utterance must be evicted with a source fallback"
        );
        assert_eq!(
            results.get(&format!("seg-{last_queued:06}")),
            Some(&true),
            "newest queued utterance must still be corrected"
        );
    }

    #[tokio::test]
    async fn end_to_end_request_carries_strictly_preceding_context_only() {
        let captured = Arc::new(Mutex::new(HashMap::<String, Vec<(String, String)>>::new()));
        let cap_bg = Arc::clone(&captured);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let prompt = user_prompt(&req);
            let targets = prompt_targets(&prompt);
            let context = prompt_context(&prompt);
            let target_id = targets[0].0.clone();
            cap_bg
                .lock()
                .unwrap()
                .insert(target_id.clone(), context);
            MockHttpResponse::json(
                200,
                openai_chat_json(&format!("[{target_id}] 佢哋确认咗\n")),
            )
        })
        .await;

        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            vec![CorrectorContextEntry {
                segment_id: "pre_session".into(),
                origin: CorrectorContextOrigin::User,
                text: "前置背景".into(),
            }],
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let actor_task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        handle.update_context(vec![
            CorrectorContextEntry {
                segment_id: "seg-000001".into(),
                origin: CorrectorContextOrigin::User,
                text: "用户手改第一句".into(),
            },
            CorrectorContextEntry {
                segment_id: "seg-000002".into(),
                origin: CorrectorContextOrigin::Asr,
                text: "第二句待纠错".into(),
            },
            CorrectorContextEntry {
                segment_id: "seg-000003".into(),
                origin: CorrectorContextOrigin::Asr,
                text: "第三句后续".into(),
            },
        ]);

        handle.try_enqueue(make_final_event("seg-000002", "呃 佢哋确认咗"));
        handle.close();

        let _ = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        actor_task.await.unwrap();
        stop_srv.cancel();

        let map = captured.lock().unwrap();
        let ctx = map.get("seg-000002").expect("seg-2 request recorded");
        assert_eq!(
            ctx,
            &vec![
                ("pre_session".to_owned(), "前置背景".to_owned()),
                ("seg-000001".to_owned(), "用户手改第一句".to_owned()),
            ]
        );
    }

    #[tokio::test]
    async fn corrector_actor_excludes_local_draft_from_readonly_context() {
        let captured = Arc::new(Mutex::new(Vec::<(String, Vec<(String, String)>)>::new()));
        let cap_bg = Arc::clone(&captured);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let prompt = user_prompt(&req);
            let targets = prompt_targets(&prompt);
            let target_id = targets[0].0.clone();
            cap_bg
                .lock()
                .unwrap()
                .push((target_id.clone(), prompt_context(&prompt)));
            MockHttpResponse::json(
                200,
                openai_chat_json(&format!(
                    "[{target_id}] 在 Emacs 上面测试管线。\n"
                )),
            )
        })
        .await;

        let shared_ctx = Arc::new(Mutex::new(ContextRingBuffer::new(vec![
            CorrectorContextEntry {
                segment_id: "pre_session".into(),
                origin: CorrectorContextOrigin::User,
                text: "会议主题：Emacs 音频管线".into(),
            },
        ])));
        {
            let mut ring = shared_ctx.lock().unwrap();
            ring.record_local_draft("seg-000001", "mx 第ep c b b 乱码草稿");
            ring.record_cloud_asr("seg-000002", "我们在调试 Emacs 和 DeepSeek 管线。");
        }

        let (actor, handle) = CorrectorActor::with_shared_context(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Arc::clone(&shared_ctx),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        assert!(handle.try_enqueue_hybrid(
            "seg-000003".into(),
            "在 mx 上面测试短线".into(),
            "在 Emax 上面测试短线。".into(),
            true,
        ));
        handle.close();

        let _ = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        task.await.unwrap();
        stop_srv.cancel();

        let recorded = captured.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].0, "seg-000003");
        assert_eq!(
            recorded[0].1,
            vec![
                (
                    "pre_session".to_owned(),
                    "会议主题：Emacs 音频管线".to_owned()
                ),
                (
                    "seg-000002".to_owned(),
                    "我们在调试 Emacs 和 DeepSeek 管线。".to_owned()
                ),
            ],
            "LocalDraft seg-000001 must be strictly excluded from DeepSeek readonly_context"
        );
    }

    #[tokio::test]
    async fn anti_pollution_unverified_local_draft_is_never_promoted_to_corrected() {
        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let targets = prompt_targets(&user_prompt(&req));
            let mut content = String::new();
            for (seg, text) in targets {
                content.push_str(&format!("[{seg}] {text}好了\n"));
            }
            MockHttpResponse::json(200, openai_chat_json(&content))
        })
        .await;

        let shared_ctx = Arc::new(Mutex::new(ContextRingBuffer::new(Vec::new())));
        let (actor, handle) = CorrectorActor::with_shared_context(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Arc::clone(&shared_ctx),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        // Local-only draft (never verified by cloud ASR).
        assert!(handle.try_enqueue_hybrid(
            "seg-000001".into(),
            "众所中间".into(),
            "众所中间".into(),
            false,
        ));
        handle.close();

        let ev = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        let CorrectorEvent::Correction {
            segment_id,
            changed,
            drop,
            ..
        } = ev
        else {
            panic!("expected Correction event");
        };
        assert_eq!(segment_id, "seg-000001");
        assert!(changed);
        assert!(!drop);
        task.await.unwrap();
        stop_srv.cancel();

        let ring = shared_ctx.lock().unwrap();
        let entries = ring.select_strictly_preceding_with_min_origin(
            "seg-000002",
            CorrectorContextOrigin::LocalDraft,
        );
        let entry = entries
            .iter()
            .find(|e| e.segment_id == "seg-000001")
            .expect("local draft must stay tracked");
        assert_eq!(
            entry.origin,
            CorrectorContextOrigin::LocalDraft,
            "an unverified local draft must NEVER be promoted to Corrected context"
        );
        assert!(
            ring.select_strictly_preceding_high_precision("seg-000002")
                .iter()
                .all(|e| e.segment_id != "seg-000001"),
            "unverified local draft must stay out of high-precision context"
        );
    }

    #[tokio::test]
    async fn drop_verdict_removes_segment_from_context_ring_and_emits_drop_event() {
        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |_req| {
            MockHttpResponse::json(200, openai_chat_json("[DROP seg-000001]\n"))
        })
        .await;

        let shared_ctx = Arc::new(Mutex::new(ContextRingBuffer::new(Vec::new())));
        let (actor, handle) = CorrectorActor::with_shared_context(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Arc::clone(&shared_ctx),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        assert!(handle.try_enqueue_hybrid(
            "seg-000001".into(),
            "嗯。".into(),
            "嗯。".into(),
            true,
        ));
        handle.close();

        let ev = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "嗯。".into(),
                corrected_text: String::new(),
                changed: true,
                drop: true,
            }
        );
        task.await.unwrap();
        stop_srv.cancel();

        let ring = shared_ctx.lock().unwrap();
        assert!(
            ring.select_strictly_preceding_with_min_origin(
                "seg-000002",
                CorrectorContextOrigin::LocalDraft
            )
            .iter()
            .all(|e| e.segment_id != "seg-000001"),
            "dropped pure-filler segment must be purged from the context ring"
        );
    }

    #[tokio::test]
    async fn substantive_drop_request_is_rejected_and_source_is_preserved() {
        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |_req| {
            MockHttpResponse::json(200, openai_chat_json("[DROP seg-000001]\n"))
        })
        .await;

        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        assert!(handle.try_enqueue_hybrid(
            "seg-000001".into(),
            "我觉得可以".into(),
            "我觉得可以".into(),
            true,
        ));
        handle.close();

        let ev = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "我觉得可以".into(),
                corrected_text: "我觉得可以".into(),
                changed: false,
                drop: false,
            },
            "a substantive sentence must never be dropped by the LLM"
        );
        task.await.unwrap();
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn hybrid_preserves_cloud_refinement_on_llm_failure() {
        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |_req| {
            MockHttpResponse::json(500, r#"{"error":{"message":"server error"}}"#)
        })
        .await;

        let (actor, handle) = CorrectorActor::with_batch_settings(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
            CORRECTOR_TIMEOUT,
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
            1,
            Duration::from_millis(5),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        assert!(handle.try_enqueue_hybrid(
            "seg-000001".into(),
            "佢哋唔系啖讲嘅".into(),
            "佢哋唔系咁讲嘅，呢个 App 接口要快啲优化。".into(),
            true,
        ));
        handle.close();

        let ev = tokio::time::timeout(Duration::from_secs(3), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "佢哋唔系啖讲嘅".into(),
                corrected_text: "佢哋唔系咁讲嘅，呢个 App 接口要快啲优化。".into(),
                changed: true,
                drop: false,
            },
            "LLM failure must still land the cloud ASR refinement"
        );
        task.await.unwrap();
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn cancel_flushes_pending_batch_items_with_cloud_refinement() {
        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |_req| {
            MockHttpResponse::json(200, openai_chat_json("[seg-000001] 不应到达\n"))
                .with_delay(Duration::from_millis(500))
        })
        .await;

        let (actor, handle) = CorrectorActor::with_batch_settings(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
            CORRECTOR_TIMEOUT,
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
            4,
            Duration::from_millis(5_000),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let cancel = CancellationToken::new();
        let task = tokio::spawn(actor.run(ev_tx, cancel.clone()));

        assert!(handle.try_enqueue_hybrid(
            "seg-000001".into(),
            "第一句草稿".into(),
            "第一句云端高精度文本".into(),
            true,
        ));
        // Give the actor a moment to buffer the item inside the open batch window.
        tokio::time::sleep(Duration::from_millis(25)).await;
        cancel.cancel();

        let ev = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "第一句草稿".into(),
                corrected_text: "第一句云端高精度文本".into(),
                changed: true,
                drop: false,
            }
        );
        let _ = tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("actor must exit promptly on cancel")
            .unwrap();
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn transient_timeout_retries_once_and_sends_system_prompt_with_thinking_flags() {
        let seen = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
        let seen_bg = Arc::clone(&seen);
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            seen_bg.lock().unwrap().push(v.clone());
            let n = hits_bg.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                MockHttpResponse::json(200, openai_chat_json("[seg-000001] 超时句。"))
                    .with_delay(Duration::from_millis(300))
            } else {
                MockHttpResponse::json(200, openai_chat_json("[seg-000001] 超时句。"))
            }
        })
        .await;

        let (actor, handle) = CorrectorActor::with_batch_settings(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
            Duration::from_millis(120),
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
            1,
            Duration::from_millis(5),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));
        handle.try_enqueue(make_final_event("seg-000001", "超时句"));
        handle.close();

        let ev = tokio::time::timeout(Duration::from_secs(3), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(ev, CorrectorEvent::Correction { changed: true, .. }));
        task.await.unwrap();
        stop_srv.cancel();

        assert_eq!(hits.load(Ordering::SeqCst), 2, "timeout must retry exactly once");
        let requests = seen.lock().unwrap();
        let first = &requests[0];
        assert_eq!(first["temperature"], 0.0);
        assert_eq!(first["max_tokens"], 512);
        assert_eq!(first["messages"][0]["role"], "system");
        assert_eq!(
            first["messages"][0]["content"].as_str().unwrap(),
            SYSTEM_PROMPT
        );
        assert_eq!(first["thinking"]["type"], "disabled");
        assert_eq!(first["enable_thinking"], false);
        assert_eq!(first["reasoning_effort"], "none");
        assert!(first.get("response_format").is_none());
        assert!(first["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("[TARGET]"));
    }

    #[tokio::test]
    async fn corrector_warm_connection_sends_head_and_ignores_errors() {
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_bg = Arc::clone(&seen);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            seen_bg.lock().unwrap().push(req.method.clone());
            MockHttpResponse::json(405, "")
        })
        .await;

        let (actor, _handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        actor.warm_connection().await;
        assert_eq!(seen.lock().unwrap().as_slice(), &["GET".to_owned()]);
        stop_srv.cancel();

        let (closed_actor, _closed_handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: "http://127.0.0.1:1".into(),
                api_key: "k".into(),
                model: "m".into(),
                hotwords: Vec::new(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        closed_actor.warm_connection().await;
    }

    #[test]
    fn glossary_block_injection_keeps_system_prompt_and_legacy_format_intact() {
        let system_prompt_bytes = SYSTEM_PROMPT;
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
        assert_eq!(SYSTEM_PROMPT, system_prompt_bytes);
        assert!(!SYSTEM_PROMPT.contains("[GLOSSARY]"));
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
