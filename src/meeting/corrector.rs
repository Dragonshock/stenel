//! D4: Direct HTTP/1.1 OpenAI-compatible LLM utterance corrector with dual-text hybrid
//! refinement (`base_text` vs `source_text`), Cantonese preservation, spoken disfluency
//! smoothing, strictly preceding read-only context, and 3 deterministic post-guardrails.
//!
//! Only internal dependency: `crate::asr` (`AsrEvent` value type and direct HTTP/1.1 client/warmup
//! helpers). Direct HTTPS/HTTP only.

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

/// Bounded pending single-utterance queue capacity (overflow evicts oldest with structured log
/// and emits unified source fallback so cloud refinements are preserved).
pub const CORRECTOR_QUEUE_CAPACITY: usize = 24;

/// Maximum concurrent in-flight single-utterance correction HTTP requests.
pub const CORRECTOR_MAX_CONCURRENCY: usize = 4;

/// Single-attempt correction HTTP timeout (5 s; paired with 1 fast transient retry <= ~10.5 s).
pub const CORRECTOR_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum completion tokens requested per single-utterance JSON correction.
pub const CORRECTOR_MAX_TOKENS: u32 = 256;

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

/// Rebalanced system prompt enforcing symmetrical Cantonese & Mandarin dialect preservation,
/// active spoken disfluency/self-restart smoothing, and technical term correction.
pub const SYSTEM_PROMPT: &str = r#"你是实时语音转写单句纠错助手，处理中粤英混排会议口语。你必须严格遵守以下 5 条规则：

1. 方言双向原样铁律：
   - 粤语原样铁律：原文为粤语时，完整保留粤语口语用字与助词（如 佢/佢哋、唔/唔系、喺、睇、咁、冇、嘢、啲、嘅、咗、點解、邊個、呢個、嗰個、嚟、畀/俾、搵、諗、仲等），严禁将粤语翻译或改写为普通话书面语；仅修正声学同音误识（正例：「拒地唔系咁讲嘅」→「佢哋唔系咁讲嘅」；禁止：「佢哋唔系咁讲嘅」→「他们不是这样说的」）。
   - 普通话原样铁律：严禁将普通话发言反向改写为粤语用字（例如禁止将「给他讲/给他说」改为「给佢讲」、禁止将「看出来了」改为「睇得出嚟」）。
2. 口语顺滑（积极清理口吃与自我重启）：删除无实义填充词（嗯/啊/额/呃/um/uh/er，以及无真实指代的 那个/就是说/然后呢），合并结巴重复、跨词重复与自我重启的冗余片段，输出自然通顺的单句；保留真实指代词与逻辑连接词（如「那个方案」「即系话」）。
   - 正例：「他他让。」→「他让。」；「我我我觉得」→「我觉得」
   - 正例：「旁路，旁路改写，它就是旁路改写。」→「它就是旁路改写。」
   - 正例：「这完全是看起来，这完全就不对呀，看起来就是。」→「这看起来完全不对呀。」
3. 中粤英术语、同音错词与标点修正：结合只读前文 readonly_context 与软件开发/会议语境，积极修正明显同音误识、被音译拆碎的英文专词及标点；数字已合理格式化时不反复改写；中英文间保留空格，不翻译英文专词。
   - 正例：「在 Emax 上面」/「以麦克斯」→「在 Emacs 上面」；结合前文语境修正同音误识（如音频处理语境「短线」→「管线」、代码评审语境「爸爸审一遍」→「把它审一遍」）。
4. 语义忠实禁区：禁止增补原话未提及的新信息，禁止反转否定极性，禁止篡改数字、时间与已正确的专有名词。
5. 严格单句结构双射：仅输出单个 JSON 对象 {"segment_id":"...","corrected":"...","changed":true|false}；segment_id 必须与输入 target.segment_id 完全一致；确认无需任何顺滑、术语或标点修正时才原样返回原文并置 changed 为 false。"#;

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
// Three Deterministic Post-Guardrails (013 §4.5.3)
// ============================================================================

/// Detailed local rejection cause (logged locally only; never leaked over IPC).
#[derive(Debug, Clone, PartialEq)]
pub enum GuardrailRejectReason {
    InvalidJson(String),
    SegmentIdMismatch { expected: String, got: String },
    EmptyCorrected,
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
    Rejected(GuardrailRejectReason),
}

#[derive(Deserialize)]
struct LlmCorrectionPayload {
    segment_id: String,
    corrected: String,
    changed: bool,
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum SemanticToken {
    Cjk(char),
    Ascii(String),
}

impl SemanticToken {
    fn unit_weight(&self) -> f64 {
        match self {
            SemanticToken::Cjk(_) => 1.0,
            SemanticToken::Ascii(w) => {
                if w.len() <= 6 && !w.contains('-') && !w.contains('_') && !w.contains('/') {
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
            SemanticToken::Ascii(w) => {
                matches!(w.as_str(), "um" | "uh" | "er" | "erm" | "ah" | "hmm")
            }
        }
    }
}

fn tokenize_semantic(text: &str) -> Vec<SemanticToken> {
    let mut tokens = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < text.len() {
        let ch = text[i..].chars().next().unwrap();
        if is_cjk(ch) {
            tokens.push(SemanticToken::Cjk(ch));
            i += ch.len_utf8();
        } else if ch.is_ascii_alphanumeric() {
            let start = i;
            i += 1;
            while i < bytes.len() {
                let b = bytes[i];
                if b.is_ascii_alphanumeric() || b == b'_' {
                    i += 1;
                } else if (b == b'-' || b == b'.' || b == b'/')
                    && i + 1 < bytes.len()
                    && bytes[i + 1].is_ascii_alphanumeric()
                {
                    i += 1;
                } else {
                    break;
                }
            }
            tokens.push(SemanticToken::Ascii(text[start..i].to_ascii_lowercase()));
        } else {
            i += ch.len_utf8();
        }
    }
    tokens
}

fn semantic_unit_count(tokens: &[SemanticToken]) -> f64 {
    tokens.iter().map(SemanticToken::unit_weight).sum()
}

/// Strip pure hesitation fillers (`那个`/`就是说`/`然后呢`/single-char fillers), fold consecutive
/// stutters (`A [filler] A` -> `A`), and deduplicate non-adjacent repeated clauses (>= 2 tokens)
/// to compute `core_orig` without falsely blocking legitimate spoken self-restart smoothing.
fn build_core_orig_tokens(tokens: &[SemanticToken]) -> Vec<SemanticToken> {
    // Step 1: strip single-token pure hesitation fillers & multi-char discourse fillers
    // ("那个", "就是说", "然后呢").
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
        // 2-char discourse filler allowed to be stripped by Rule 2: "那个" / "那個"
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
    // Because fillers were already stripped in Step 1, `A [filler] A` is now adjacent `A A`.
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
                // Keep one copy and skip all immediate duplicates of this phrase.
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

    // Step 3: fold non-adjacent repeated spans of >= 2 tokens (e.g. spoken self-restarts like
    // "这完全是看起来，这完全就不对呀，看起来就是" where "这完全" and "看起来" repeat across
    // clauses), matching the longest previously seen span first so legitimate smoothing passes
    // Guardrail 2 while genuine half-sentence truncation remains blocked.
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
    "这个", "這個", "嗰个", "嗰個", "那个", "那個", "没有", "沒有", "东西", "東西",
];

/// Zero-tolerance Cantonese -> Simplified/Traditional Mandarin replacement blacklist (013 §4.5.3).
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
    (&["係"], &["是"]),
    (&["喺"], &["在"]),
    (&["冇"], &["没有", "沒有"]),
    (&["睇"], &["看"]),
    (&["嘅"], &["的"]),
    (&["咗"], &["了"]),
    (&["嘢"], &["东西", "東西"]),
    (&["啲"], &["些", "点", "點"]),
    (&["嚟"], &["来", "來"]),
    (&["畀", "俾"], &["给", "給"]),
    (&["攞"], &["拿"]),
    (&["搵"], &["找"]),
    (&["諗", "谂"], &["想"]),
    // Simplified "讲" is shared heavily with Mandarin (e.g. "给他讲") so only Traditional "講"
    // remains in the unconditional single-char Cantonese -> Mandarin blacklist.
    (&["講"], &["说", "說"]),
    (&["返"], &["回"]),
    (&["仲"], &["还", "還"]),
];

/// High-frequency exclusively Cantonese words/characters used for Guardrail 3's reverse
/// Mandarin -> Cantonese guard (longest-first for clear diagnostics).
const CANTONESE_EXCLUSIVE_MARKERS: &[&str] = &[
    "佢哋", "點解", "点解", "邊個", "边个", "邊度", "边度", "點樣", "点样", "呢個", "呢个",
    "嗰個", "嗰个", "佢", "唔", "喺", "冇", "啲", "嘅", "咗", "睇", "咁", "嘢", "嚟", "嗰",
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

fn check_cantonese_blacklist(orig: &str, corrected: &str) -> Option<(String, String)> {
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

/// Reverse dialect guard: when `orig` contains no exclusively Cantonese high-frequency markers,
/// block any rewrite that fabricates Cantonese-exclusive characters out of thin air.
fn check_mandarin_to_cantonese(orig: &str, corrected: &str) -> Option<String> {
    if find_cantonese_exclusive_marker(orig).is_some() {
        return None;
    }
    find_cantonese_exclusive_marker(corrected).map(str::to_owned)
}

/// Run all 3 deterministic post-guardrails on a raw LLM completion string.
pub fn apply_guardrails(
    expected_segment_id: &str,
    orig: &str,
    raw_llm_output: &str,
) -> GuardrailVerdict {
    // Guardrail 1: strip at most one outer code fence, parse JSON, verify segment_id & structure.
    let stripped = strip_single_code_fence(raw_llm_output);
    let payload: LlmCorrectionPayload = match serde_json::from_str(stripped) {
        Ok(p) => p,
        Err(err) => return GuardrailVerdict::Rejected(GuardrailRejectReason::InvalidJson(err.to_string())),
    };

    if payload.segment_id != expected_segment_id {
        return GuardrailVerdict::Rejected(GuardrailRejectReason::SegmentIdMismatch {
            expected: expected_segment_id.to_owned(),
            got: payload.segment_id,
        });
    }

    if !payload.changed {
        return GuardrailVerdict::Unchanged;
    }

    let corrected = payload.corrected.trim();
    if corrected.is_empty() {
        return GuardrailVerdict::Rejected(GuardrailRejectReason::EmptyCorrected);
    }
    if corrected == orig.trim() {
        return GuardrailVerdict::Unchanged;
    }

    // Guardrail 2: semantic unit counting + anti-hallucination expansion + anti-truncation.
    let orig_tokens = tokenize_semantic(orig);
    let corr_tokens = tokenize_semantic(corrected);
    let orig_units = semantic_unit_count(&orig_tokens);
    let corr_units = semantic_unit_count(&corr_tokens);

    if corr_units > orig_units * 1.25 + 3.0 {
        return GuardrailVerdict::Rejected(GuardrailRejectReason::HallucinationExpansion {
            orig_units,
            corrected_units: corr_units,
        });
    }

    let core_orig_tokens = build_core_orig_tokens(&orig_tokens);
    let core_orig_units = semantic_unit_count(&core_orig_tokens);
    if core_orig_units >= 8.0 && corr_units < core_orig_units * 0.50 {
        return GuardrailVerdict::Rejected(GuardrailRejectReason::ExcessiveTruncation {
            core_orig_units,
            corrected_units: corr_units,
        });
    }

    // Guardrail 3: bidirectional dialect preservation:
    // - Forward: multi-char-first aligned diff + Cantonese -> Mandarin blacklist.
    // - Reverse: block fabricating exclusively Cantonese characters on pure Mandarin input.
    if let Some((src, tgt)) = check_cantonese_blacklist(orig, corrected) {
        return GuardrailVerdict::Rejected(GuardrailRejectReason::CantoneseToMandarin {
            orig: src,
            corr: tgt,
        });
    }
    if let Some(introduced) = check_mandarin_to_cantonese(orig, corrected) {
        return GuardrailVerdict::Rejected(GuardrailRejectReason::MandarinToCantonese {
            introduced,
        });
    }

    GuardrailVerdict::Accepted(corrected.to_owned())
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

#[derive(Serialize)]
struct UserPromptPayload<'a> {
    readonly_context: &'a [CorrectorContextEntry],
    target: UserPromptTarget<'a>,
}

#[derive(Serialize)]
struct UserPromptTarget<'a> {
    segment_id: &'a str,
    text: &'a str,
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
            json_object: AtomicBool::new(true),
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
                content: SYSTEM_PROMPT,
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

    for _adaptive_step in 0..5 {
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
                if try_rf {
                    // Decoupled fallback: disable `response_format` while preserving `thinking`
                    // and multi-gateway thinking-disable extensions.
                    caps.json_object.store(false, Ordering::Release);
                    continue;
                }
                if (try_ext || try_thinking) && !caps.extended_confirmed.load(Ordering::Acquire) {
                    // Strict gateway rejected optional extensions with a generic 400 before any
                    // 200 OK was ever observed: strip extensions once and cache.
                    caps.extended_thinking.store(false, Ordering::Release);
                    caps.thinking.store(false, Ordering::Release);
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

#[allow(clippy::too_many_arguments)]
async fn execute_correction_http(
    client: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    segment_id: &str,
    source_text: &str,
    readonly_context: &[CorrectorContextEntry],
    caps: &CorrectorCapabilities,
    timeout: Duration,
    cancel: &CancellationToken,
) -> Result<String, CorrectorHttpError> {
    let user_payload = UserPromptPayload {
        readonly_context,
        target: UserPromptTarget {
            segment_id,
            text: source_text,
        },
    };
    let user_json = serde_json::to_string(&user_payload)
        .map_err(|e| CorrectorHttpError::BadRequest(e.to_string()))?;

    let max_attempts = 1 + CORRECTOR_MAX_TRANSIENT_RETRIES;
    for attempt in 1..=max_attempts {
        match execute_correction_attempt(
            client,
            endpoint,
            api_key,
            model,
            segment_id,
            attempt,
            &user_json,
            caps,
            timeout,
            cancel,
        )
        .await
        {
            Ok(content) => return Ok(content),
            Err(CorrectorHttpError::Transient(msg)) if attempt < max_attempts => {
                eprintln!(
                    "emacs-meeting-corrector: transient failure retrying ({attempt}/{max_attempts}, backoff={}ms): {msg}",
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
                "emacs-meeting-corrector: queue overflow evicted oldest segment_id={evicted_seg} (queue_len={queue_len}, capacity={CORRECTOR_QUEUE_CAPACITY}, incoming={seg_for_ctx}, has_cloud_refinement={has_cloud})"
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
    segment_id: String,
    base_text: String,
    source_text: String,
    has_cloud_refinement: bool,
    result: Result<String, CorrectorHttpError>,
}

/// Direct HTTP/1.1 OpenAI-compatible LLM utterance corrector actor.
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
        )
    }

    #[cfg(test)]
    fn with_timeout(
        config: CorrectorConfig,
        initial_context: Vec<CorrectorContextEntry>,
        cooldown_until_ms: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
        timeout: Duration,
        default_rate_limit_cooldown_ms: u64,
    ) -> Result<(Self, CorrectorHandle), CorrectorInitError> {
        Self::with_timeout_and_context(
            config,
            Arc::new(Mutex::new(ContextRingBuffer::new(initial_context))),
            cooldown_until_ms,
            paused,
            timeout,
            default_rate_limit_cooldown_ms,
        )
    }

    fn with_timeout_and_context(
        config: CorrectorConfig,
        context: Arc<Mutex<ContextRingBuffer>>,
        cooldown_until_ms: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
        timeout: Duration,
        default_rate_limit_cooldown_ms: u64,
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
    /// On `cancel` (e.g. Stage-2 graceful drain 8 s cap), flushes all unfinished items from
    /// `dropped`, in-flight metadata, and `pending` via [`emit_source_fallback`] before exiting so
    /// already-completed cloud ASR refinements are never discarded.
    pub async fn run(self, event_tx: mpsc::Sender<CorrectorEvent>, cancel: CancellationToken) {
        let semaphore = Arc::new(Semaphore::new(CORRECTOR_MAX_CONCURRENCY));
        let caps = Arc::new(CorrectorCapabilities::new());
        let (res_tx, mut res_rx) = mpsc::unbounded_channel::<TaskOutcome>();

        let mut in_flight: usize = 0;
        let mut in_flight_meta: HashMap<String, PendingUtterance> = HashMap::new();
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
                if emit_source_fallback(
                    &event_tx,
                    item.segment_id,
                    item.base_text,
                    item.source_text,
                    item.has_cloud_refinement,
                )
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

            // 2. If paused (401/402/403/404 circuit-breaker), immediately drain pending via
            //    unified fallback (preserving cloud refinement when present).
            if self.paused.load(Ordering::Acquire) {
                let drained: Vec<PendingUtterance> = {
                    let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                    guard.pending.drain(..).collect()
                };
                for item in drained {
                    if emit_source_fallback(
                        &event_tx,
                        item.segment_id,
                        item.base_text,
                        item.source_text,
                        item.has_cloud_refinement,
                    )
                    .await
                    .is_err()
                    {
                        return;
                    }
                }
            }

            // 3. Dispatch pending utterances up to Semaphore(4) concurrency limit.
            loop {
                if cancel.is_cancelled() {
                    cancelled = true;
                    break;
                }
                if self.paused.load(Ordering::Acquire) || in_flight >= CORRECTOR_MAX_CONCURRENCY {
                    break;
                }

                let next_item = {
                    let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                    guard.pending.pop_front()
                };

                let Some(item) = next_item else {
                    break;
                };

                let readonly_context = {
                    let mut ctx = self.context.lock().unwrap_or_else(|e| e.into_inner());
                    // Record higher-precision source_text (idempotent; high-precision selection
                    // strictly excludes `item.segment_id`, later segments, and rough `LocalDraft`
                    // so DeepSeek never consumes unrefined local streaming drafts as context).
                    ctx.record_with_origin(
                        &item.segment_id,
                        &item.source_text,
                        item.source_origin,
                    );
                    ctx.select_strictly_preceding_high_precision(&item.segment_id)
                };

                // Corrector 429 cooldown: skip LLM HTTP and emit unified fallback (still landing
                // cloud refinement if `has_cloud_refinement && source_text != base_text`).
                if is_in_cooldown(&self.cooldown_until_ms) {
                    if emit_source_fallback(
                        &event_tx,
                        item.segment_id,
                        item.base_text,
                        item.source_text,
                        item.has_cloud_refinement,
                    )
                    .await
                    .is_err()
                    {
                        return;
                    }
                    continue;
                }

                let Ok(permit) = semaphore.clone().try_acquire_owned() else {
                    // Put back at front if permit race occurred (defensive invariant).
                    let mut guard = self.shared.lock().unwrap_or_else(|e| e.into_inner());
                    guard.pending.push_front(item);
                    break;
                };

                in_flight += 1;
                in_flight_meta.insert(item.segment_id.clone(), item.clone());
                let client = self.client.clone();
                let endpoint = self.endpoint.clone();
                let api_key = self.config.api_key.clone();
                let model = self.config.model.clone();
                let caps_clone = Arc::clone(&caps);
                let timeout = self.timeout;
                let task_cancel = cancel.clone();
                let tx = res_tx.clone();

                tokio::spawn(async move {
                    let result = execute_correction_http(
                        &client,
                        &endpoint,
                        &api_key,
                        &model,
                        &item.segment_id,
                        &item.source_text,
                        &readonly_context,
                        &caps_clone,
                        timeout,
                        &task_cancel,
                    )
                    .await;
                    // Release concurrency permit strictly BEFORE waking the actor via `tx.send`,
                    // eliminating the multi-thread race where `try_acquire_owned()` transiently
                    // fails while `in_flight` already decremented.
                    drop(permit);
                    let _ = tx.send(TaskOutcome {
                        segment_id: item.segment_id,
                        base_text: item.base_text,
                        source_text: item.source_text,
                        has_cloud_refinement: item.has_cloud_refinement,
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
                    && in_flight == 0
            };
            if done {
                break;
            }

            tokio::select! {
                biased;

                _ = cancel.cancelled() => {
                    cancelled = true;
                    break;
                }

                maybe_res = res_rx.recv() => {
                    let Some(outcome) = maybe_res else { break };
                    in_flight = in_flight.saturating_sub(1);
                    in_flight_meta.remove(&outcome.segment_id);

                    match outcome.result {
                        Ok(raw_content) => {
                            if health == CorrectorHealth::Degraded && !self.paused.load(Ordering::Acquire) {
                                health = CorrectorHealth::Ready;
                                let _ = event_tx.send(CorrectorEvent::StateChanged(CorrectorHealth::Ready)).await;
                            }
                            // Strictly validate all 3 deterministic guardrails against `source_text -> llm_corrected`
                            // (never against rough `base_text` which would misclassify cloud refinement).
                            match apply_guardrails(&outcome.segment_id, &outcome.source_text, &raw_content) {
                                GuardrailVerdict::Accepted(llm_corrected) => {
                                    {
                                        let mut ctx = self.context.lock().unwrap_or_else(|e| e.into_inner());
                                        ctx.record_corrected(&outcome.segment_id, &llm_corrected);
                                    }
                                    let changed = llm_corrected.trim() != outcome.base_text.trim();
                                    let corrected_text = if changed {
                                        llm_corrected
                                    } else {
                                        outcome.base_text.clone()
                                    };
                                    if event_tx.send(CorrectorEvent::Correction {
                                        segment_id: outcome.segment_id,
                                        revision: 101,
                                        base_text: outcome.base_text,
                                        corrected_text,
                                        changed,
                                    }).await.is_err() {
                                        return;
                                    }
                                }
                                GuardrailVerdict::Unchanged => {
                                    if emit_source_fallback(
                                        &event_tx,
                                        outcome.segment_id,
                                        outcome.base_text,
                                        outcome.source_text,
                                        outcome.has_cloud_refinement,
                                    ).await.is_err() {
                                        return;
                                    }
                                }
                                GuardrailVerdict::Rejected(reason) => {
                                    eprintln!(
                                        "emacs-meeting-corrector: guardrail blocked {}: {reason:?}",
                                        outcome.segment_id
                                    );
                                    if emit_source_fallback(
                                        &event_tx,
                                        outcome.segment_id,
                                        outcome.base_text,
                                        outcome.source_text,
                                        outcome.has_cloud_refinement,
                                    ).await.is_err() {
                                        return;
                                    }
                                }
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
                            if emit_source_fallback(
                                &event_tx,
                                outcome.segment_id,
                                outcome.base_text,
                                outcome.source_text,
                                outcome.has_cloud_refinement,
                            ).await.is_err() {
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
                            if emit_source_fallback(
                                &event_tx,
                                outcome.segment_id,
                                outcome.base_text,
                                outcome.source_text,
                                outcome.has_cloud_refinement,
                            ).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::BadRequest(message)) => {
                            eprintln!(
                                "emacs-meeting-corrector: bad request after fallback (segment_id={}): {message}",
                                outcome.segment_id
                            );
                            let _ = event_tx.send(CorrectorEvent::Error {
                                code: ERR_CORRECTOR_BAD_REQUEST.to_owned(),
                                fatal: false,
                                message,
                            }).await;
                            if emit_source_fallback(
                                &event_tx,
                                outcome.segment_id,
                                outcome.base_text,
                                outcome.source_text,
                                outcome.has_cloud_refinement,
                            ).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::RateLimited { retry_after_ms, message }) => {
                            let cd_ms = retry_after_ms.unwrap_or(self.default_rate_limit_cooldown_ms);
                            record_cooldown(&self.cooldown_until_ms, cd_ms);
                            eprintln!(
                                "emacs-meeting-corrector: rate limited (segment_id={}, cooldown_ms={cd_ms}): {message}",
                                outcome.segment_id
                            );
                            if emit_source_fallback(
                                &event_tx,
                                outcome.segment_id,
                                outcome.base_text,
                                outcome.source_text,
                                outcome.has_cloud_refinement,
                            ).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::Unreachable(message)) => {
                            eprintln!(
                                "emacs-meeting-corrector: unreachable (segment_id={}): {message}",
                                outcome.segment_id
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
                            if emit_source_fallback(
                                &event_tx,
                                outcome.segment_id,
                                outcome.base_text,
                                outcome.source_text,
                                outcome.has_cloud_refinement,
                            ).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::Transient(message)) => {
                            eprintln!(
                                "emacs-meeting-corrector: transient error exhausted retries (segment_id={}): {message}",
                                outcome.segment_id
                            );
                            if emit_source_fallback(
                                &event_tx,
                                outcome.segment_id,
                                outcome.base_text,
                                outcome.source_text,
                                outcome.has_cloud_refinement,
                            ).await.is_err() {
                                return;
                            }
                        }
                        Err(CorrectorHttpError::Cancelled) => {
                            if emit_source_fallback(
                                &event_tx,
                                outcome.segment_id,
                                outcome.base_text,
                                outcome.source_text,
                                outcome.has_cloud_refinement,
                            ).await.is_err() {
                                return;
                            }
                        }
                    }
                }

                _ = self.notify.notified() => {}
            }
        }

        // Bug #23: Before exiting on cancellation (e.g. Stage-2 8 s drain cap), first harvest any
        // already-completed LLM outcomes sitting in `res_rx`, then flush all remaining dropped,
        // in-flight, and pending entries via `emit_source_fallback` so completed cloud ASR
        // refinements are never lost and Emacs frees every overlay.
        if cancelled {
            while let Ok(outcome) = res_rx.try_recv() {
                if let Ok(raw_content) = outcome.result {
                    in_flight_meta.remove(&outcome.segment_id);
                    match apply_guardrails(&outcome.segment_id, &outcome.source_text, &raw_content)
                    {
                        GuardrailVerdict::Accepted(llm_corrected) => {
                            {
                                let mut ctx =
                                    self.context.lock().unwrap_or_else(|e| e.into_inner());
                                ctx.record_corrected(&outcome.segment_id, &llm_corrected);
                            }
                            let changed = llm_corrected.trim() != outcome.base_text.trim();
                            let corrected_text = if changed {
                                llm_corrected
                            } else {
                                outcome.base_text.clone()
                            };
                            if event_tx
                                .send(CorrectorEvent::Correction {
                                    segment_id: outcome.segment_id,
                                    revision: 101,
                                    base_text: outcome.base_text,
                                    corrected_text,
                                    changed,
                                })
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                        GuardrailVerdict::Unchanged | GuardrailVerdict::Rejected(_) => {
                            if emit_source_fallback(
                                &event_tx,
                                outcome.segment_id,
                                outcome.base_text,
                                outcome.source_text,
                                outcome.has_cloud_refinement,
                            )
                            .await
                            .is_err()
                            {
                                return;
                            }
                        }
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
            let mut in_flight_items: Vec<PendingUtterance> = in_flight_meta.into_values().collect();
            in_flight_items.sort_by(|a, b| {
                parse_segment_seq(&a.segment_id)
                    .cmp(&parse_segment_seq(&b.segment_id))
                    .then_with(|| a.segment_id.cmp(&b.segment_id))
            });

            let mut flush_items = Vec::with_capacity(
                dropped_items.len() + in_flight_items.len() + pending_items.len(),
            );
            flush_items.extend(dropped_items);
            flush_items.extend(in_flight_items);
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
                    "emacs-meeting-corrector: cancelled with {} unfinished item(s) ({cloud_count} with cloud refinement); flushing source fallbacks before exit",
                    flush_items.len()
                );
            }

            for item in flush_items {
                if emit_source_fallback(
                    &event_tx,
                    item.segment_id,
                    item.base_text,
                    item.source_text,
                    item.has_cloud_refinement,
                )
                .await
                .is_err()
                {
                    break;
                }
            }
        }
    }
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
        }
    } else {
        CorrectorEvent::Correction {
            segment_id,
            revision: 101,
            corrected_text: base_text.clone(),
            base_text,
            changed: false,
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
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock tcp");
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
    fn guardrails_allow_valid_stutter_smoothing_and_english_terms() {
        // Legal spoken disfluency smoothing + homophone + English technical term + code fence stripping.
        let orig = "呃 佢佢哋 唔系 咁讲嘅 这个 以麦克斯 的 replace 函数";
        let llm = "```json\n{\"segment_id\":\"seg-000042\",\"corrected\":\"佢哋唔系咁讲嘅，这个 Emacs 的 replace 函数。\",\"changed\":true}\n```";
        assert_eq!(
            apply_guardrails("seg-000042", orig, llm),
            GuardrailVerdict::Accepted("佢哋唔系咁讲嘅，这个 Emacs 的 replace 函数。".to_owned())
        );

        // Long English hyphenated identifier replacing phonetic Chinese must NOT trigger expansion.
        let orig2 = "这个 瑞普雷斯 函数 唔错";
        let llm2 = r#"{"segment_id":"seg-000043","corrected":"这个 replace-region-contents 函数唔错。","changed":true}"#;
        assert_eq!(
            apply_guardrails("seg-000043", orig2, llm2),
            GuardrailVerdict::Accepted("这个 replace-region-contents 函数唔错。".to_owned())
        );

        // Filler-interleaved stutter `A [filler] A` folded safely on a long sentence.
        let orig3 = "我 呃 我 觉得 呢个 嗯 呢个 方案 嘅 性能 表现 真系 好 唔错";
        let llm3 = r#"{"segment_id":"seg-000044","corrected":"我觉得呢个方案嘅性能表现真系好唔错。","changed":true}"#;
        assert_eq!(
            apply_guardrails("seg-000044", orig3, llm3),
            GuardrailVerdict::Accepted("我觉得呢个方案嘅性能表现真系好唔错。".to_owned())
        );

        // Cantonese homophone fix ("拒地" -> "佢哋") passes.
        let orig4 = "拒地唔系咁讲嘅";
        let llm4 = r#"{"segment_id":"seg-000045","corrected":"佢哋唔系咁讲嘅","changed":true}"#;
        assert_eq!(
            apply_guardrails("seg-000045", orig4, llm4),
            GuardrailVerdict::Accepted("佢哋唔系咁讲嘅".to_owned())
        );
    }

    #[test]
    fn guardrail_1_blocks_wrong_segment_id_and_double_fence() {
        let orig = "佢哋唔系咁讲嘅";
        let wrong_id = r#"{"segment_id":"seg-999999","corrected":"佢哋唔系咁讲嘅。","changed":true}"#;
        assert!(matches!(
            apply_guardrails("seg-000001", orig, wrong_id),
            GuardrailVerdict::Rejected(GuardrailRejectReason::SegmentIdMismatch { .. })
        ));

        // Double code fence fails JSON parse (strictly single-layer stripping).
        let double_fenced =
            "```json\n```json\n{\"segment_id\":\"seg-000001\",\"corrected\":\"佢哋唔系咁讲嘅。\",\"changed\":true}\n```\n```";
        assert!(matches!(
            apply_guardrails("seg-000001", orig, double_fenced),
            GuardrailVerdict::Rejected(GuardrailRejectReason::InvalidJson(_))
        ));
    }

    #[test]
    fn guardrail_2_blocks_hallucination_expansion_and_excessive_truncation() {
        // Hallucination expansion (> 1.25x + 3 units)
        let orig = "佢哋今日开会";
        let expanded = r#"{"segment_id":"seg-000001","corrected":"佢哋今日下昼三点喺会议室开会评审完整声学回声消除架构方案","changed":true}"#;
        assert!(matches!(
            apply_guardrails("seg-000001", orig, expanded),
            GuardrailVerdict::Rejected(GuardrailRejectReason::HallucinationExpansion { .. })
        ));

        // Excessive truncation on long utterance (core_orig >= 8 units, < 0.50x)
        let long_orig = "我哋今日下午两点钟要开会评审整个音频采集与回声消除架构方案";
        let truncated = r#"{"segment_id":"seg-000002","corrected":"我哋今日开会。","changed":true}"#;
        assert!(matches!(
            apply_guardrails("seg-000002", long_orig, truncated),
            GuardrailVerdict::Rejected(GuardrailRejectReason::ExcessiveTruncation { .. })
        ));

        // Short utterance heavy disfluency smoothing (core_orig < 8) is NOT falsely blocked!
        let short_orig = "呃 嗯 啊 我 呃 我 觉得 行";
        let smoothed = r#"{"segment_id":"seg-000003","corrected":"我觉得行。","changed":true}"#;
        assert_eq!(
            apply_guardrails("seg-000003", short_orig, smoothed),
            GuardrailVerdict::Accepted("我觉得行。".to_owned())
        );
    }

    #[test]
    fn guardrail_3_blocks_cantonese_to_simplified_and_traditional_mandarin() {
        let cases: &[(&str, &str)] = &[
            // Simplified Mandarin rewrites
            ("佢哋唔系咁讲嘅", "他们不是这样说的"),
            ("点解佢唔睇呢个文档", "为什么他不看这个文档"),
            ("边个喺边度搵唔到嘢", "谁在哪里找不到东西"),
            ("仲有啲问题未返嚟", "还有些问题未回来"),
            ("畀佢攞走咗", "给他拿走了"),
            ("我谂讲下点样做", "我想说下怎么做"),
            // Traditional Mandarin rewrites (013 HTTP-06)
            ("點解冇講", "為什麼沒有說"),
            ("佢哋係咁講嘅", "他們是這樣說的"),
            ("邊個喺邊度搵唔到嘢", "誰在哪裡找不到東西"),
            ("呢個同嗰個點樣處理", "這個同那個怎麼處理"),
            ("俾佢睇下啲嚟自系統嘅嘢", "給他看下點來自系統的東西"),
            ("仲未諗到點解", "還未想到為什麼"),
        ];

        for &(orig, rewritten) in cases {
            let llm = serde_json::json!({
                "segment_id": "seg-000010",
                "corrected": rewritten,
                "changed": true
            })
            .to_string();
            let verdict = apply_guardrails("seg-000010", orig, &llm);
            assert!(
                matches!(
                    verdict,
                    GuardrailVerdict::Rejected(GuardrailRejectReason::CantoneseToMandarin { .. })
                ),
                "expected Cantonese->Mandarin block for `{orig}` -> `{rewritten}`, got {verdict:?}"
            );
        }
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
        // Lower-priority ASR MUST NOT overwrite Corrected.
        ring.record_asr("seg-000001", "第一句覆盖尝试");
        // Higher-priority User edit overrides Corrected.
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

        // For seg-000003: MUST include ONLY pre_session, seg-000001 (User), seg-000002 (Corrected);
        // MUST strictly exclude seg-000003 itself and seg-000004!
        let ctx = ring.select_strictly_preceding("seg-000003");
        assert_eq!(ctx.len(), 3);
        assert_eq!(ctx[0].segment_id, "pre_session");
        assert_eq!(ctx[1].segment_id, "seg-000001");
        assert_eq!(ctx[1].origin, CorrectorContextOrigin::User);
        assert_eq!(ctx[1].text, "第一句用户手改");
        assert_eq!(ctx[2].segment_id, "seg-000002");
        assert_eq!(ctx[2].origin, CorrectorContextOrigin::Corrected);

        // Cap at 5 entries when more than 5 preceding segments exist.
        for i in 4..=10 {
            ring.record_asr(&format!("seg-{i:06}"), &format!("句子-{i}"));
        }
        let ctx_10 = ring.select_strictly_preceding("seg-000010");
        assert_eq!(ctx_10.len(), 5);
        assert_eq!(ctx_10[0].segment_id, "seg-000005");
        assert_eq!(ctx_10[4].segment_id, "seg-000009");
    }

    #[tokio::test]
    async fn response_format_400_fallback_caches_capability_and_second_400_reports_error() {
        let seen_response_formats = Arc::new(Mutex::new(Vec::<bool>::new()));
        let seen_bg = Arc::clone(&seen_response_formats);
        let req_count = Arc::new(AtomicUsize::new(0));
        let count_bg = Arc::clone(&req_count);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            assert_eq!(req.path, "/v1/chat/completions");
            assert_eq!(
                req.headers.get("authorization").map(String::as_str),
                Some("Bearer test-key")
            );
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let has_rf = v.get("response_format").is_some();
            seen_bg.lock().unwrap().push(has_rf);
            let n = count_bg.fetch_add(1, Ordering::SeqCst);

            match n {
                // Req 0 (seg-1 with response_format): 400 -> triggers fallback
                0 => MockHttpResponse::json(400, r#"{"error":{"message":"response_format unsupported"}}"#),
                // Req 1 (seg-1 fallback without response_format): 200 OK
                1 => MockHttpResponse::json(
                    200,
                    openai_chat_json(
                        r#"{"segment_id":"seg-000001","corrected":"佢哋唔系咁讲嘅。","changed":true}"#,
                    ),
                ),
                // Req 2 (seg-2 must already omit response_format from cache): 400 -> error without retry
                _ => MockHttpResponse::json(400, r#"{"error":{"message":"invalid payload"}}"#),
            }
        })
        .await;

        let cooldown = Arc::new(AtomicU64::new(0));
        let paused = Arc::new(AtomicBool::new(false));
        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_url,
                api_key: "test-key".into(),
                model: "qwen3-flash".into(),
            },
            Vec::new(),
            cooldown,
            paused,
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let cancel = CancellationToken::new();
        let actor_task = tokio::spawn(actor.run(ev_tx, cancel));

        // First utterance triggers 400 fallback and succeeds.
        assert!(handle.try_enqueue(make_final_event("seg-000001", "呃 佢哋唔系咁讲嘅")));
        let ev1 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev1,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "呃 佢哋唔系咁讲嘅".into(),
                corrected_text: "佢哋唔系咁讲嘅。".into(),
                changed: true,
            }
        );

        // Second utterance must NOT send response_format; its 400 reports corrector_bad_request + changed=false.
        assert!(handle.try_enqueue(make_final_event("seg-000002", "第二句测试")));
        handle.close();

        let mut rest = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            rest.push(ev);
        }
        actor_task.await.unwrap();
        stop_srv.cancel();

        assert_eq!(seen_response_formats.lock().unwrap().as_slice(), &[true, false, false]);
        assert!(rest.iter().any(|e| matches!(
            e,
            CorrectorEvent::Error { code, fatal: false, .. } if code == ERR_CORRECTOR_BAD_REQUEST
        )));
        assert!(rest.contains(&CorrectorEvent::Correction {
            segment_id: "seg-000002".into(),
            revision: 101,
            base_text: "第二句测试".into(),
            corrected_text: "第二句测试".into(),
            changed: false,
        }));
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

        let cooldown = Arc::new(AtomicU64::new(0));
        let paused = Arc::new(AtomicBool::new(false));
        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: format!("{base_url}/v1/"),
                api_key: "bad-key".into(),
                model: "qwen3-flash".into(),
            },
            Vec::new(),
            cooldown,
            Arc::clone(&paused),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let actor_task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        handle.try_enqueue(make_final_event("seg-000001", "第一句"));
        // Wait for 401 circuit breaker to engage.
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

        // Subsequent utterances must bypass HTTP and immediately emit changed=false, with NO second error.
        handle.try_enqueue(make_final_event("seg-000002", "第二句"));
        handle.try_enqueue(make_final_event("seg-000003", "第三句"));
        handle.close();

        while let Some(ev) = ev_rx.recv().await {
            events.push(ev);
        }
        actor_task.await.unwrap();
        stop_srv.cancel();

        assert_eq!(hit_count.load(Ordering::SeqCst), 1, "must never retry or hit HTTP after pause");
        let auth_errors = events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    CorrectorEvent::Error { code, fatal: false, .. } if code == ERR_CORRECTOR_AUTH_FAILED
                )
            })
            .count();
        assert_eq!(auth_errors, 1, "must report corrector_auth_failed exactly once");
        assert!(events.contains(&CorrectorEvent::StateChanged(CorrectorHealth::Degraded)));
        assert!(events.contains(&CorrectorEvent::Correction {
            segment_id: "seg-000002".into(),
            revision: 101,
            base_text: "第二句".into(),
            corrected_text: "第二句".into(),
            changed: false,
        }));
        assert!(events.contains(&CorrectorEvent::Correction {
            segment_id: "seg-000003".into(),
            revision: 101,
            base_text: "第三句".into(),
            corrected_text: "第三句".into(),
            changed: false,
        }));
    }

    #[tokio::test]
    async fn shared_429_cooldown_and_queue_overflow_drop_oldest() {
        let hit_count = Arc::new(AtomicUsize::new(0));
        let hit_bg = Arc::clone(&hit_count);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let n = hit_bg.fetch_add(1, Ordering::SeqCst);
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let user_str = v["messages"][1]["content"].as_str().unwrap();
            let user_json: serde_json::Value = serde_json::from_str(user_str).unwrap();
            let seg_id = user_json["target"]["segment_id"].as_str().unwrap().to_owned();

            if n == 0 {
                // First request hits 429 -> sets shared cooldown!
                MockHttpResponse::json(429, r#"{"error":{"message":"rate limit"}}"#)
                    .with_header("Retry-After", "2")
            } else {
                // Slow requests to test capacity-8 drop-oldest behavior.
                MockHttpResponse::json(
                    200,
                    openai_chat_json(&format!(
                        r#"{{"segment_id":"{seg_id}","corrected":"ok-{seg_id}","changed":true}}"#
                    )),
                )
                .with_delay(Duration::from_millis(120))
            }
        })
        .await;

        let cooldown = Arc::new(AtomicU64::new(0));
        let paused = Arc::new(AtomicBool::new(false));
        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_url.clone(),
                api_key: "k".into(),
                model: "m".into(),
            },
            Vec::new(),
            Arc::clone(&cooldown),
            Arc::clone(&paused),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(64);
        let actor_task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        // Trigger 429 on seg-1.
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
            }
        );
        assert!(cooldown.load(Ordering::Acquire) > now_epoch_ms());

        // seg-2 during cooldown must skip HTTP completely.
        handle.try_enqueue(make_final_event("seg-000002", "冷却中跳过"));
        let ev2 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev2,
            CorrectorEvent::Correction {
                segment_id: "seg-000002".into(),
                revision: 101,
                base_text: "冷却中跳过".into(),
                corrected_text: "冷却中跳过".into(),
                changed: false,
            }
        );
        assert_eq!(hit_count.load(Ordering::SeqCst), 1);

        // Clear cooldown manually to test bounded queue (cap=24) drop-oldest while Semaphore(4) is saturated.
        cooldown.store(0, Ordering::Release);
        // Enqueue CORRECTOR_MAX_CONCURRENCY (4) items to saturate Semaphore(4), yield briefly so
        // Actor pops them, then enqueue CORRECTOR_QUEUE_CAPACITY + 1 (25) more items so oldest
        // waiting item `seg-000007` is evicted!
        let first_slot_seq = 3usize;
        let first_queued_seq = first_slot_seq + CORRECTOR_MAX_CONCURRENCY;
        let last_queued_seq = first_queued_seq + CORRECTOR_QUEUE_CAPACITY;
        for seq in first_slot_seq..first_queued_seq {
            handle.try_enqueue(make_final_event(&format!("seg-{seq:06}"), &format!("并发槽{seq}")));
        }
        tokio::time::sleep(Duration::from_millis(25)).await;

        for seq in first_queued_seq..=last_queued_seq {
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

        // Oldest waiting item in the cap-24 queue when `last_queued_seq` arrived -> evicted (changed=false)!
        assert_eq!(
            results.get(&format!("seg-{first_queued_seq:06}")),
            Some(&false)
        );
        // Newest item stayed in queue and was processed!
        assert_eq!(
            results.get(&format!("seg-{last_queued_seq:06}")),
            Some(&true)
        );
    }

    #[tokio::test]
    async fn end_to_end_request_carries_strictly_preceding_context_only() {
        let captured_contexts = Arc::new(Mutex::new(HashMap::<String, Vec<String>>::new()));
        let cap_bg = Arc::clone(&captured_contexts);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let user_str = v["messages"][1]["content"].as_str().unwrap();
            let user_json: serde_json::Value = serde_json::from_str(user_str).unwrap();
            let target_id = user_json["target"]["segment_id"].as_str().unwrap().to_owned();
            let ctx_ids: Vec<String> = user_json["readonly_context"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| e["segment_id"].as_str().unwrap().to_owned())
                .collect();
            cap_bg.lock().unwrap().insert(target_id.clone(), ctx_ids);

            MockHttpResponse::json(
                200,
                openai_chat_json(&format!(
                    r#"{{"segment_id":"{target_id}","corrected":"佢哋确认咗","changed":true}}"#
                )),
            )
        })
        .await;

        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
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

        // Pre-populate snapshot containing seg-1, seg-2, and seg-3 BEFORE correcting seg-2!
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

        let map = captured_contexts.lock().unwrap();
        let seg2_ctx = map.get("seg-000002").expect("seg-2 request recorded");
        assert_eq!(seg2_ctx, &vec!["pre_session".to_owned(), "seg-000001".to_owned()]);
    }

    #[tokio::test]
    async fn http_404_pauses_with_model_missing_and_transient_retries_once_max() {
        // Part A: 404 -> corrector_model_missing once + paused=true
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

        // Part B: Persistent 500 & timeout each retry exactly once (Bug #18: 2 attempts max),
        // then fall back with changed=false; guardrail rejection never retries (1 hit).
        let hits_b = Arc::new(AtomicUsize::new(0));
        let hits_b_bg = Arc::clone(&hits_b);
        let (base_b, stop_b, _srv_b) = spawn_mock_llm_server(move |req| {
            hits_b_bg.fetch_add(1, Ordering::SeqCst);
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let user_str = v["messages"][1]["content"].as_str().unwrap();
            let user_json: serde_json::Value = serde_json::from_str(user_str).unwrap();
            let seg_id = user_json["target"]["segment_id"].as_str().unwrap();
            match seg_id {
                "seg-000001" => MockHttpResponse::json(500, r#"{"error":{"message":"server error"}}"#),
                "seg-000002" => MockHttpResponse::json(
                    200,
                    openai_chat_json(&format!(
                        r#"{{"segment_id":"{seg_id}","corrected":"ok","changed":true}}"#
                    )),
                )
                .with_delay(Duration::from_millis(300)),
                _ => MockHttpResponse::json(
                    200,
                    openai_chat_json(&format!(
                        r#"{{"segment_id":"{seg_id}","corrected":"他们不是这样说的","changed":true}}"#
                    )),
                ),
            }
        })
        .await;

        let (actor_b, handle_b) = CorrectorActor::with_timeout(
            CorrectorConfig {
                api_base: base_b,
                api_key: "k".into(),
                model: "m".into(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
            Duration::from_millis(120),
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
        )
        .unwrap();
        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let task_b = tokio::spawn(actor_b.run(ev_tx, CancellationToken::new()));

        // Send sequentially so mock counter aligns deterministically.
        handle_b.try_enqueue(make_final_event("seg-000001", "第一句500"));
        let ev1 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev1,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "第一句500".into(),
                corrected_text: "第一句500".into(),
                changed: false,
            }
        );

        handle_b.try_enqueue(make_final_event("seg-000002", "第二句超时"));
        let ev2 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev2,
            CorrectorEvent::Correction {
                segment_id: "seg-000002".into(),
                revision: 101,
                base_text: "第二句超时".into(),
                corrected_text: "第二句超时".into(),
                changed: false,
            }
        );

        handle_b.try_enqueue(make_final_event("seg-000003", "佢哋唔系咁讲嘅"));
        handle_b.close();
        let ev3 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev3,
            CorrectorEvent::Correction {
                segment_id: "seg-000003".into(),
                revision: 101,
                base_text: "佢哋唔系咁讲嘅".into(),
                corrected_text: "佢哋唔系咁讲嘅".into(),
                changed: false,
            }
        );

        task_b.await.unwrap();
        stop_b.cancel();
        // seg-1 (persistent 500): 2 hits; seg-2 (persistent timeout): 2 hits; seg-3 (guardrail reject): 1 hit.
        assert_eq!(
            hits_b.load(Ordering::SeqCst),
            5,
            "persistent 500 and timeout should retry at most once (2 hits each), guardrail 0 retries"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_batch_drains_without_semaphore_permit_stall() {
        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let user_str = v["messages"][1]["content"].as_str().unwrap();
            let user_json: serde_json::Value = serde_json::from_str(user_str).unwrap();
            let seg_id = user_json["target"]["segment_id"].as_str().unwrap();
            let text = user_json["target"]["text"].as_str().unwrap();
            let corrected = format!("{text}。");
            MockHttpResponse::json(
                200,
                openai_chat_json(&format!(
                    r#"{{"segment_id":"{seg_id}","corrected":"{corrected}","changed":true}}"#
                )),
            )
            .with_delay(Duration::from_millis(15))
        })
        .await;

        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        for i in 1..=6u64 {
            assert!(handle.try_enqueue(make_final_event(
                &format!("seg-{i:06}"),
                &format!("佢哋第{i}句唔系咁讲嘅"),
            )));
        }
        handle.close();

        let mut completed = Vec::new();
        while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(3), ev_rx.recv()).await {
            if let CorrectorEvent::Correction {
                segment_id,
                changed,
                ..
            } = ev
            {
                assert!(changed);
                completed.push(segment_id);
            }
        }
        tokio::time::timeout(Duration::from_secs(2), task)
            .await
            .expect("actor should drain cleanly without permit stall")
            .unwrap();
        stop_srv.cancel();

        completed.sort();
        assert_eq!(
            completed,
            vec![
                "seg-000001",
                "seg-000002",
                "seg-000003",
                "seg-000004",
                "seg-000005",
                "seg-000006",
            ]
        );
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
        // Late local draft snapshot MUST NOT downgrade cloud ASR entry.
        ring.record_local_draft("seg-000001", "迟到低精草稿");
        ring.record_local_draft("seg-000002", "第二句未精修草稿");

        let all_for_3 = ring.select_strictly_preceding("seg-000003");
        assert_eq!(all_for_3.len(), 3);
        assert_eq!(all_for_3[1].text, "佢哋唔系咁讲嘅。");
        assert_eq!(all_for_3[1].origin, CorrectorContextOrigin::Asr);
        assert_eq!(all_for_3[2].origin, CorrectorContextOrigin::LocalDraft);

        // High-precision query strictly excludes LocalDraft while keeping pre_session + Asr+.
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
    async fn thinking_disabled_survives_response_format_400_and_falls_back_independently() {
        let seen_flags = Arc::new(Mutex::new(Vec::<(bool, bool)>::new()));
        let seen_bg = Arc::clone(&seen_flags);
        let req_count = Arc::new(AtomicUsize::new(0));
        let count_bg = Arc::clone(&req_count);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let has_rf = v.get("response_format").is_some();
            let has_thinking = v
                .get("thinking")
                .and_then(|t| t.get("type"))
                .and_then(|s| s.as_str())
                == Some("disabled");
            seen_bg.lock().unwrap().push((has_rf, has_thinking));
            let n = count_bg.fetch_add(1, Ordering::SeqCst);

            match n {
                // Attempt 0 (rf=true, thinking=true): reject response_format
                0 => MockHttpResponse::json(400, r#"{"error":{"message":"response_format unsupported"}}"#),
                // Attempt 1 (rf=false, thinking=true): STILL has thinking=disabled -> reject thinking
                1 => MockHttpResponse::json(400, r#"{"error":{"message":"unknown parameter: thinking"}}"#),
                // Attempt 2 (rf=false, thinking=false): succeeds!
                _ => MockHttpResponse::json(
                    200,
                    openai_chat_json(
                        r#"{"segment_id":"seg-000001","corrected":"佢哋唔系咁讲嘅。","changed":true}"#,
                    ),
                ),
            }
        })
        .await;

        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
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
            }
        );

        task.await.unwrap();
        stop_srv.cancel();

        assert_eq!(
            seen_flags.lock().unwrap().as_slice(),
            &[(true, true), (false, true), (false, false)]
        );
    }

    #[tokio::test]
    async fn hybrid_dual_pass_validates_guardrails_against_source_text_and_converges_net_zero() {
        let seen_targets = Arc::new(Mutex::new(Vec::<(String, String, Vec<String>)>::new()));
        let seen_bg = Arc::clone(&seen_targets);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let user_str = v["messages"][1]["content"].as_str().unwrap();
            let user_json: serde_json::Value = serde_json::from_str(user_str).unwrap();
            let seg_id = user_json["target"]["segment_id"].as_str().unwrap().to_owned();
            let target_text = user_json["target"]["text"].as_str().unwrap().to_owned();
            let ctx_texts: Vec<String> = user_json["readonly_context"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| e["text"].as_str().unwrap().to_owned())
                .collect();
            seen_bg
                .lock()
                .unwrap()
                .push((seg_id.clone(), target_text, ctx_texts));

            match seg_id.as_str() {
                // seg-1: LLM smooths filler in long cloud source_text (far longer than rough local base_text!)
                "seg-000001" => MockHttpResponse::json(
                    200,
                    openai_chat_json(
                        r#"{"segment_id":"seg-000001","corrected":"佢哋唔系咁讲嘅，呢个 App 接口要快啲优化。","changed":true}"#,
                    ),
                ),
                // seg-2: LLM says source_text is already clean (changed=false), yet cloud differs from base_text -> changed=true!
                "seg-000002" => MockHttpResponse::json(
                    200,
                    openai_chat_json(
                        r#"{"segment_id":"seg-000002","corrected":"今日复盘性能指标。","changed":false}"#,
                    ),
                ),
                // seg-3: cloud added filler "嗯 " and LLM removed it back to exact base_text -> net-zero changed=false!
                _ => MockHttpResponse::json(
                    200,
                    openai_chat_json(
                        r#"{"segment_id":"seg-000003","corrected":"今天讨论性能优化","changed":true}"#,
                    ),
                ),
            }
        })
        .await;

        let shared_ctx = Arc::new(Mutex::new(ContextRingBuffer::default()));
        let (actor, handle) = CorrectorActor::with_shared_context(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
            },
            Arc::clone(&shared_ctx),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        // seg-1: short rough local draft vs full cloud source_text.
        // If guardrails had compared against base_text (7 chars vs 19 chars), Guardrail 2 would falsely reject!
        assert!(handle.try_enqueue_hybrid(
            "seg-000001".into(),
            "佢哋唔系啖讲嘅".into(),
            "呃 佢哋唔系咁讲嘅，呢个 App 接口要快啲优化。".into(),
            true,
        ));
        let ev1 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev1,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "佢哋唔系啖讲嘅".into(),
                corrected_text: "佢哋唔系咁讲嘅，呢个 App 接口要快啲优化。".into(),
                changed: true,
            }
        );

        // seg-2: LLM returns changed=false on cloud source_text -> still lands cloud source_text!
        assert!(handle.try_enqueue_hybrid(
            "seg-000002".into(),
            "今日复盘性能".into(),
            "今日复盘性能指标。".into(),
            true,
        ));
        let ev2 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev2,
            CorrectorEvent::Correction {
                segment_id: "seg-000002".into(),
                revision: 101,
                base_text: "今日复盘性能".into(),
                corrected_text: "今日复盘性能指标。".into(),
                changed: true,
            }
        );

        // seg-3: LLM strips filler added by cloud back to exact base_text -> net-zero changed=false!
        assert!(handle.try_enqueue_hybrid(
            "seg-000003".into(),
            "今天讨论性能优化".into(),
            "嗯 今天讨论性能优化".into(),
            true,
        ));
        handle.close();
        let ev3 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev3,
            CorrectorEvent::Correction {
                segment_id: "seg-000003".into(),
                revision: 101,
                base_text: "今天讨论性能优化".into(),
                corrected_text: "今天讨论性能优化".into(),
                changed: false,
            }
        );

        task.await.unwrap();
        stop_srv.cancel();

        // Verify LLM received `source_text` (not rough `base_text`), and seg-2 saw seg-1's high-precision text!
        let targets = seen_targets.lock().unwrap();
        assert_eq!(targets.len(), 3);
        assert_eq!(targets[0].1, "呃 佢哋唔系咁讲嘅，呢个 App 接口要快啲优化。");
        assert_eq!(targets[1].1, "今日复盘性能指标。");
        assert_eq!(
            targets[1].2,
            vec!["佢哋唔系咁讲嘅，呢个 App 接口要快啲优化。".to_owned()]
        );
    }

    #[tokio::test]
    async fn hybrid_preserves_cloud_refinement_on_llm_failure_guardrail_reject_cooldown_and_pause() {
        let call_num = Arc::new(AtomicUsize::new(0));
        let call_bg = Arc::clone(&call_num);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            call_bg.fetch_add(1, Ordering::SeqCst);
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let user_str = v["messages"][1]["content"].as_str().unwrap();
            let user_json: serde_json::Value = serde_json::from_str(user_str).unwrap();
            let seg_id = user_json["target"]["segment_id"].as_str().unwrap();

            match seg_id {
                // seg-1: persistent timeout (> 100 ms) across both attempts
                "seg-000001" => MockHttpResponse::json(200, openai_chat_json("{}"))
                    .with_delay(Duration::from_millis(260)),
                // seg-2: persistent HTTP 500 error across both attempts
                "seg-000002" => MockHttpResponse::json(500, r#"{"error":{"message":"upstream down"}}"#),
                // seg-3: Guardrail 3 rejection (Cantonese -> Mandarin rewrite)
                "seg-000003" => MockHttpResponse::json(
                    200,
                    openai_chat_json(&format!(
                        r#"{{"segment_id":"{seg_id}","corrected":"他们不是这样说的。","changed":true}}"#
                    )),
                ),
                // seg-6: HTTP 402 payment required -> trips paused=true circuit-breaker!
                _ => MockHttpResponse::json(402, r#"{"error":{"message":"quota exceeded"}}"#),
            }
        })
        .await;

        let cooldown = Arc::new(AtomicU64::new(0));
        let paused = Arc::new(AtomicBool::new(false));
        let (actor, handle) = CorrectorActor::with_timeout(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
            },
            Vec::new(),
            Arc::clone(&cooldown),
            Arc::clone(&paused),
            Duration::from_millis(100),
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(64);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        async fn recv_correction(rx: &mut mpsc::Receiver<CorrectorEvent>) -> CorrectorEvent {
            loop {
                let ev = tokio::time::timeout(Duration::from_secs(2), rx.recv())
                    .await
                    .expect("timeout waiting for correction")
                    .expect("channel closed early");
                if matches!(ev, CorrectorEvent::Correction { .. }) {
                    return ev;
                }
            }
        }

        // 1) Timeout WITH cloud refinement -> lands cloud refinement (`changed: true`)!
        assert!(handle.try_enqueue_hybrid(
            "seg-000001".into(),
            "本地草稿一".into(),
            "云端高精一。".into(),
            true,
        ));
        assert_eq!(
            recv_correction(&mut ev_rx).await,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "本地草稿一".into(),
                corrected_text: "云端高精一。".into(),
                changed: true,
            }
        );

        // 2) HTTP 500 WITHOUT cloud refinement -> emits `changed: false` so Emacs clears seg-ov!
        assert!(handle.try_enqueue_hybrid(
            "seg-000002".into(),
            "本地草稿二".into(),
            "本地草稿二".into(),
            false,
        ));
        assert_eq!(
            recv_correction(&mut ev_rx).await,
            CorrectorEvent::Correction {
                segment_id: "seg-000002".into(),
                revision: 101,
                base_text: "本地草稿二".into(),
                corrected_text: "本地草稿二".into(),
                changed: false,
            }
        );

        // 3) Guardrail 3 rejection WITH cloud refinement -> blocks Mandarin rewrite, keeps cloud Cantonese!
        assert!(handle.try_enqueue_hybrid(
            "seg-000003".into(),
            "佢哋唔系啖讲嘅".into(),
            "佢哋唔系咁讲嘅。".into(),
            true,
        ));
        assert_eq!(
            recv_correction(&mut ev_rx).await,
            CorrectorEvent::Correction {
                segment_id: "seg-000003".into(),
                revision: 101,
                base_text: "佢哋唔系啖讲嘅".into(),
                corrected_text: "佢哋唔系咁讲嘅。".into(),
                changed: true,
            }
        );

        // 4) 429 cooldown active: WITH cloud refinement -> lands cloud text; WITHOUT -> changed=false.
        record_cooldown(&cooldown, 5_000);
        assert!(handle.try_enqueue_hybrid(
            "seg-000004".into(),
            "草稿四".into(),
            "云端四。".into(),
            true,
        ));
        assert_eq!(
            recv_correction(&mut ev_rx).await,
            CorrectorEvent::Correction {
                segment_id: "seg-000004".into(),
                revision: 101,
                base_text: "草稿四".into(),
                corrected_text: "云端四。".into(),
                changed: true,
            }
        );
        assert!(handle.try_enqueue_hybrid(
            "seg-000005".into(),
            "草稿五".into(),
            "".into(), // empty cloud text safely falls back to base_text & has_cloud=false
            true,
        ));
        assert_eq!(
            recv_correction(&mut ev_rx).await,
            CorrectorEvent::Correction {
                segment_id: "seg-000005".into(),
                revision: 101,
                base_text: "草稿五".into(),
                corrected_text: "草稿五".into(),
                changed: false,
            }
        );
        cooldown.store(0, Ordering::Release);

        // 5) HTTP 402 pauses session, yet still lands cloud refinement on the failing utterance
        //    AND on subsequent paused utterances (while non-cloud returns changed=false)!
        assert!(handle.try_enqueue_hybrid(
            "seg-000006".into(),
            "草稿六".into(),
            "云端六。".into(),
            true,
        ));
        assert_eq!(
            recv_correction(&mut ev_rx).await,
            CorrectorEvent::Correction {
                segment_id: "seg-000006".into(),
                revision: 101,
                base_text: "草稿六".into(),
                corrected_text: "云端六。".into(),
                changed: true,
            }
        );
        assert!(paused.load(Ordering::Acquire));

        let hits_after_pause = call_num.load(Ordering::SeqCst);
        assert!(handle.try_enqueue_hybrid(
            "seg-000007".into(),
            "草稿七".into(),
            "云端七。".into(),
            true,
        ));
        assert!(handle.try_enqueue_hybrid(
            "seg-000008".into(),
            "草稿八".into(),
            "草稿八".into(),
            false,
        ));
        handle.close();

        assert_eq!(
            recv_correction(&mut ev_rx).await,
            CorrectorEvent::Correction {
                segment_id: "seg-000007".into(),
                revision: 101,
                base_text: "草稿七".into(),
                corrected_text: "云端七。".into(),
                changed: true,
            }
        );
        assert_eq!(
            recv_correction(&mut ev_rx).await,
            CorrectorEvent::Correction {
                segment_id: "seg-000008".into(),
                revision: 101,
                base_text: "草稿八".into(),
                corrected_text: "草稿八".into(),
                changed: false,
            }
        );
        assert_eq!(
            call_num.load(Ordering::SeqCst),
            hits_after_pause,
            "paused corrector must not send HTTP requests"
        );

        task.await.unwrap();
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn corrector_warm_connection_sends_head_and_ignores_errors() {
        let seen = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
        let seen_bg = Arc::clone(&seen);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            seen_bg
                .lock()
                .unwrap()
                .push((req.method.clone(), req.path.clone()));
            MockHttpResponse::json(405, "")
        })
        .await;

        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: format!("{base_url}/v1"),
                api_key: "k".into(),
                model: "m".into(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        handle.warm_connection().await;
        actor.warm_connection().await;
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &[
                ("GET".to_owned(), "/".to_owned()),
                ("GET".to_owned(), "/".to_owned()),
            ]
        );

        stop_srv.cancel();
        let (_a2, h2) = CorrectorActor::new(
            CorrectorConfig {
                api_base: "http://127.0.0.1:1".into(),
                api_key: "k".into(),
                model: "m".into(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        h2.warm_connection().await;
    }

    #[tokio::test]
    async fn hybrid_queue_overflow_eviction_preserves_cloud_refinement() {
        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let user_str = v["messages"][1]["content"].as_str().unwrap();
            let user_json: serde_json::Value = serde_json::from_str(user_str).unwrap();
            let seg_id = user_json["target"]["segment_id"].as_str().unwrap();
            let text = user_json["target"]["text"].as_str().unwrap();
            MockHttpResponse::json(
                200,
                openai_chat_json(&format!(
                    r#"{{"segment_id":"{seg_id}","corrected":"{text}","changed":false}}"#
                )),
            )
            .with_delay(Duration::from_millis(120))
        })
        .await;

        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(64);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        // Occupy all CORRECTOR_MAX_CONCURRENCY (4) slots.
        for seq in 1..=CORRECTOR_MAX_CONCURRENCY {
            assert!(handle.try_enqueue_hybrid(
                format!("seg-{seq:06}"),
                format!("槽{seq}"),
                format!("槽{seq}"),
                false,
            ));
        }
        tokio::time::sleep(Duration::from_millis(25)).await;

        // Enqueue CORRECTOR_QUEUE_CAPACITY + 1 (25) items -> oldest waiting item is evicted, yet
        // preserves its cloud refinement!
        let evicted_seq = CORRECTOR_MAX_CONCURRENCY + 1;
        let evicted_id = format!("seg-{evicted_seq:06}");
        assert!(handle.try_enqueue_hybrid(
            evicted_id.clone(),
            "本地草稿三".into(),
            "云端高精三。".into(),
            true,
        ));
        for seq in (evicted_seq + 1)..=(evicted_seq + CORRECTOR_QUEUE_CAPACITY) {
            assert!(handle.try_enqueue_hybrid(
                format!("seg-{seq:06}"),
                format!("草稿-{seq}"),
                format!("草稿-{seq}"),
                false,
            ));
        }
        handle.close();

        let mut evicted_ev = None;
        while let Some(ev) = ev_rx.recv().await {
            if let CorrectorEvent::Correction { ref segment_id, .. } = ev
                && segment_id == &evicted_id
            {
                evicted_ev = Some(ev);
            }
        }
        task.await.unwrap();
        stop_srv.cancel();

        assert_eq!(
            evicted_ev,
            Some(CorrectorEvent::Correction {
                segment_id: evicted_id,
                revision: 101,
                base_text: "本地草稿三".into(),
                corrected_text: "云端高精三。".into(),
                changed: true,
            })
        );
    }

    #[tokio::test]
    async fn transient_timeout_retries_once_and_sends_multigateway_thinking_params() {
        // Bug #18 constant checks.
        assert_eq!(CORRECTOR_TIMEOUT, Duration::from_secs(5));
        assert_eq!(CORRECTOR_MAX_CONCURRENCY, 4);
        assert_eq!(CORRECTOR_QUEUE_CAPACITY, 24);
        assert_eq!(CORRECTOR_MAX_TOKENS, 256);

        let seen_bodies = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
        let seen_bg = Arc::clone(&seen_bodies);
        let attempts_by_seg = Arc::new(Mutex::new(HashMap::<String, usize>::new()));
        let att_bg = Arc::clone(&attempts_by_seg);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            seen_bg.lock().unwrap().push(v.clone());
            let user_str = v["messages"][1]["content"].as_str().unwrap();
            let user_json: serde_json::Value = serde_json::from_str(user_str).unwrap();
            let seg_id = user_json["target"]["segment_id"].as_str().unwrap().to_owned();

            let count = {
                let mut g = att_bg.lock().unwrap();
                let c = g.entry(seg_id.clone()).or_insert(0);
                *c += 1;
                *c
            };

            match seg_id.as_str() {
                // seg-1: attempt 1 hangs past 120 ms timeout; attempt 2 switches to healthy node & succeeds!
                "seg-000001" if count == 1 => {
                    MockHttpResponse::json(200, openai_chat_json("{}"))
                        .with_delay(Duration::from_millis(320))
                }
                "seg-000001" => MockHttpResponse::json(
                    200,
                    openai_chat_json(
                        r#"{"segment_id":"seg-000001","corrected":"他让。","changed":true}"#,
                    ),
                ),
                // seg-2: strict gateway rejects enable_thinking -> strips extended_thinking while keeping response_format & thinking!
                "seg-000002" if v.get("enable_thinking").is_some() => MockHttpResponse::json(
                    400,
                    r#"{"error":{"message":"unknown parameter: enable_thinking"}}"#,
                ),
                _ => MockHttpResponse::json(
                    200,
                    openai_chat_json(&format!(
                        r#"{{"segment_id":"{seg_id}","corrected":"它就是旁路改写。","changed":true}}"#
                    )),
                ),
            }
        })
        .await;

        let (actor, handle) = CorrectorActor::with_timeout(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "deepseek-v4.1-flash-1017".into(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
            Duration::from_millis(120),
            DEFAULT_RATE_LIMIT_COOLDOWN_MS,
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let task = tokio::spawn(actor.run(ev_tx, CancellationToken::new()));

        assert!(handle.try_enqueue(make_final_event("seg-000001", "他他让。")));
        let ev1 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev1,
            CorrectorEvent::Correction {
                segment_id: "seg-000001".into(),
                revision: 101,
                base_text: "他他让。".into(),
                corrected_text: "他让。".into(),
                changed: true,
            }
        );

        assert!(handle.try_enqueue(make_final_event(
            "seg-000002",
            "旁路，旁路改写，它就是旁路改写。",
        )));
        let ev2 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev2,
            CorrectorEvent::Correction {
                segment_id: "seg-000002".into(),
                revision: 101,
                base_text: "旁路，旁路改写，它就是旁路改写。".into(),
                corrected_text: "它就是旁路改写。".into(),
                changed: true,
            }
        );

        assert!(handle.try_enqueue(make_final_event(
            "seg-000003",
            "旁路，旁路改写，它就是旁路改写。",
        )));
        handle.close();
        let ev3 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(ev3, CorrectorEvent::Correction { changed: true, .. }));

        task.await.unwrap();
        stop_srv.cancel();

        // Inspect captured bodies:
        // [0] seg-1 attempt 1, [1] seg-1 attempt 2: full multi-gateway thinking-disable fields!
        let bodies = seen_bodies.lock().unwrap();
        assert_eq!(bodies.len(), 5);
        assert_eq!(bodies[0]["max_tokens"], 256);
        assert_eq!(bodies[0]["thinking"]["type"], "disabled");
        assert_eq!(bodies[0]["enable_thinking"], false);
        assert_eq!(bodies[0]["reasoning_effort"], "none");
        assert_eq!(bodies[0]["response_format"]["type"], "json_object");

        // [3] seg-2 fallback stripped enable_thinking & reasoning_effort while preserving response_format & thinking!
        assert!(bodies[3].get("enable_thinking").is_none());
        assert!(bodies[3].get("reasoning_effort").is_none());
        assert_eq!(bodies[3]["thinking"]["type"], "disabled");
        assert_eq!(bodies[3]["response_format"]["type"], "json_object");
        assert_eq!(bodies[3]["max_tokens"], 256);

        // [4] seg-3 reused cached capability (no enable_thinking / reasoning_effort resent)!
        assert!(bodies[4].get("enable_thinking").is_none());
        assert!(bodies[4].get("reasoning_effort").is_none());

        // Bug #19: unreachable error emits full reqwest error chain with segment_id, attempt, elapsed_ms, connect=true.
        let (unreach_actor, unreach_handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: "http://127.0.0.1:1".into(),
                api_key: "k".into(),
                model: "m".into(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        let (u_tx, mut u_rx) = mpsc::channel(16);
        let u_task = tokio::spawn(unreach_actor.run(u_tx, CancellationToken::new()));
        unreach_handle.try_enqueue(make_final_event("seg-000019", "断连诊断测试"));
        unreach_handle.close();

        let mut unreach_err_msg = None;
        while let Some(ev) = u_rx.recv().await {
            if let CorrectorEvent::Error { code, message, .. } = ev
                && code == ERR_CORRECTOR_UNREACHABLE
            {
                unreach_err_msg = Some(message);
            }
        }
        u_task.await.unwrap();
        let msg = unreach_err_msg.expect("expected corrector_unreachable error event");
        assert!(msg.contains("segment_id=seg-000019"), "msg={msg}");
        assert!(msg.contains("attempt=1"), "msg={msg}");
        assert!(msg.contains("elapsed_ms="), "msg={msg}");
        assert!(msg.contains("connect=true"), "msg={msg}");
        assert!(msg.contains(" <- "), "msg={msg}");
    }

    #[test]
    fn guardrail_3_bidirectional_blocks_mandarin_to_cantonese_and_allows_simplified_jiang() {
        // Bug #20: SYSTEM_PROMPT must carry symmetrical Mandarin iron rule + smoothing & dev examples.
        assert!(SYSTEM_PROMPT.contains("普通话原样铁律"));
        assert!(SYSTEM_PROMPT.contains("这看起来完全不对呀"));
        assert!(SYSTEM_PROMPT.contains("它就是旁路改写"));
        assert!(SYSTEM_PROMPT.contains("Emacs"));

        // Reverse guard: pure Mandarin source MUST reject fabricated Cantonese-exclusive characters!
        let reverse_cases: &[(&str, &str)] = &[
            ("给他说", "给佢讲"),
            ("给他讲", "给佢讲"),
            ("看出来了", "睇得出嚟"),
            ("不要这样做", "唔好咁做"),
            ("没有东西", "冇嘢"),
            ("为什么谁在这里", "點解邊個喺度"),
            ("这个和那个", "呢個同嗰個"),
            ("这个方案怎么样", "呢个方案点样"),
            ("为什么谁在哪里", "点解边个在边度"),
            ("过来拿些东西", "嚟攞啲嘢"),
            ("已经做好了", "已经做好咗"),
            ("这是我的文档", "这是我嘅文档"),
        ];
        for &(orig, mutated) in reverse_cases {
            let llm = serde_json::json!({
                "segment_id": "seg-000020",
                "corrected": mutated,
                "changed": true
            })
            .to_string();
            let verdict = apply_guardrails("seg-000020", orig, &llm);
            assert!(
                matches!(
                    verdict,
                    GuardrailVerdict::Rejected(GuardrailRejectReason::MandarinToCantonese { .. })
                ),
                "expected Mandarin->Cantonese block for `{orig}` -> `{mutated}`, got {verdict:?}"
            );
        }

        // Simplified "讲" is shared with Mandarin and MUST NOT trigger unconditional Cantonese block!
        let jiang_to_shuo = r#"{"segment_id":"seg-000021","corrected":"给他说一下这个方案。","changed":true}"#;
        assert_eq!(
            apply_guardrails("seg-000021", "给他讲一下这个方案", jiang_to_shuo),
            GuardrailVerdict::Accepted("给他说一下这个方案。".to_owned())
        );

        // Cantonese source homophone fix ("拒地" -> "佢哋") MUST remain allowed!
        let cantonese_fix = r#"{"segment_id":"seg-000022","corrected":"佢哋唔系咁讲嘅。","changed":true}"#;
        assert_eq!(
            apply_guardrails("seg-000022", "拒地唔系咁讲嘅", cantonese_fix),
            GuardrailVerdict::Accepted("佢哋唔系咁讲嘅。".to_owned())
        );

        // Traditional "講" -> "說" remains strictly blocked!
        let trad_jiang = r#"{"segment_id":"seg-000023","corrected":"為什麼沒有說","changed":true}"#;
        assert!(matches!(
            apply_guardrails("seg-000023", "點解冇講", trad_jiang),
            GuardrailVerdict::Rejected(GuardrailRejectReason::CantoneseToMandarin { .. })
        ));
    }

    #[test]
    fn guardrail_2_allows_neige_filler_and_non_adjacent_self_restart_smoothing() {
        // Bug #21 primary regression case: non-adjacent self-restart smoothing MUST pass!
        let orig1 = "这完全是看起来，这完全就不对呀，看起来就是。";
        let smooth1 = r#"{"segment_id":"seg-000021","corrected":"这看起来完全不对呀。","changed":true}"#;
        assert_eq!(
            apply_guardrails("seg-000021", orig1, smooth1),
            GuardrailVerdict::Accepted("这看起来完全不对呀。".to_owned())
        );

        // Cross-clause repetition smoothing MUST pass!
        let orig2 = "旁路，旁路改写，它就是旁路改写。";
        let smooth2 = r#"{"segment_id":"seg-000022","corrected":"它就是旁路改写。","changed":true}"#;
        assert_eq!(
            apply_guardrails("seg-000022", orig2, smooth2),
            GuardrailVerdict::Accepted("它就是旁路改写。".to_owned())
        );

        // Heavy "那个" discourse filler stripping MUST pass!
        let orig3 = "那个，我觉得，那个，这个方案，那个，非常合理。";
        let smooth3 = r#"{"segment_id":"seg-000023","corrected":"我觉得这个方案非常合理。","changed":true}"#;
        assert_eq!(
            apply_guardrails("seg-000023", orig3, smooth3),
            GuardrailVerdict::Accepted("我觉得这个方案非常合理。".to_owned())
        );

        // Genuine excessive truncation on the same repeated sentence MUST STILL be rejected!
        let over_trunc1 = r#"{"segment_id":"seg-000024","corrected":"不对呀。","changed":true}"#;
        assert!(matches!(
            apply_guardrails("seg-000024", orig1, over_trunc1),
            GuardrailVerdict::Rejected(GuardrailRejectReason::ExcessiveTruncation { .. })
        ));

        // Genuine half-sentence truncation with "那个" MUST STILL be rejected!
        let orig4 = "那个今天下午两点钟我们要开会评审整个音频采集与回声消除架构方案";
        let over_trunc4 = r#"{"segment_id":"seg-000025","corrected":"今天开会评审。","changed":true}"#;
        assert!(matches!(
            apply_guardrails("seg-000025", orig4, over_trunc4),
            GuardrailVerdict::Rejected(GuardrailRejectReason::ExcessiveTruncation { .. })
        ));
    }

    #[tokio::test]
    async fn corrector_actor_excludes_local_draft_from_readonly_context() {
        // Bug #22: When an earlier segment only has a rough `LocalDraft` (e.g. out-of-order cloud
        // refinement or cloud fallback), CorrectorActor MUST omit it from DeepSeek's readonly_context.
        let captured = Arc::new(Mutex::new(Vec::<(String, Vec<(String, String)>)>::new()));
        let cap_bg = Arc::clone(&captured);

        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let user_str = v["messages"][1]["content"].as_str().unwrap();
            let user_json: serde_json::Value = serde_json::from_str(user_str).unwrap();
            let target_id = user_json["target"]["segment_id"].as_str().unwrap().to_owned();
            let ctx_pairs: Vec<(String, String)> = user_json["readonly_context"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| {
                    (
                        e["segment_id"].as_str().unwrap().to_owned(),
                        e["text"].as_str().unwrap().to_owned(),
                    )
                })
                .collect();
            cap_bg.lock().unwrap().push((target_id.clone(), ctx_pairs));

            MockHttpResponse::json(
                200,
                openai_chat_json(&format!(
                    r#"{{"segment_id":"{target_id}","corrected":"在 Emacs 上面测试管线。","changed":true}}"#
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
            // seg-1 only has rough LocalDraft (must NEVER enter DeepSeek context!).
            ring.record_local_draft("seg-000001", "mx 第ep c b b 乱码草稿");
            // seg-2 has high-precision CloudAsr (MUST enter DeepSeek context!).
            ring.record_cloud_asr("seg-000002", "我们在调试 Emacs 和 DeepSeek 管线。");
        }

        let (actor, handle) = CorrectorActor::with_shared_context(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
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
                ("pre_session".to_owned(), "会议主题：Emacs 音频管线".to_owned()),
                (
                    "seg-000002".to_owned(),
                    "我们在调试 Emacs 和 DeepSeek 管线。".to_owned()
                ),
            ],
            "LocalDraft seg-000001 must be strictly excluded from DeepSeek readonly_context"
        );
    }

    #[tokio::test]
    async fn cancel_flushes_dropped_in_flight_and_pending_cloud_refinements_before_exit() {
        // Bug #23: When Stage-2 graceful drain hits its 8 s cap and cancels CorrectorActor,
        // ALL unfinished items across `dropped`, `in_flight_meta`, and `pending` MUST flush via
        // `emit_source_fallback` so already-completed cloud ASR refinements are never discarded!
        let (base_url, stop_srv, _srv) = spawn_mock_llm_server(move |req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            let user_str = v["messages"][1]["content"].as_str().unwrap();
            let user_json: serde_json::Value = serde_json::from_str(user_str).unwrap();
            let seg_id = user_json["target"]["segment_id"].as_str().unwrap();
            // Slow enough that every in-flight task is still waiting when cancel fires.
            MockHttpResponse::json(
                200,
                openai_chat_json(&format!(
                    r#"{{"segment_id":"{seg_id}","corrected":"late-llm","changed":true}}"#
                )),
            )
            .with_delay(Duration::from_millis(800))
        })
        .await;

        let (actor, handle) = CorrectorActor::new(
            CorrectorConfig {
                api_base: base_url,
                api_key: "k".into(),
                model: "m".into(),
            },
            Vec::new(),
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let (ev_tx, mut ev_rx) = mpsc::channel(128);
        let cancel = CancellationToken::new();
        let task = tokio::spawn(actor.run(ev_tx, cancel.clone()));

        // 1) Saturate all 4 in-flight slots (2 with cloud refinement, 2 without).
        for seq in 1..=CORRECTOR_MAX_CONCURRENCY {
            let has_cloud = seq % 2 == 1;
            let base = format!("本地草稿-{seq}");
            let source = if has_cloud {
                format!("云端高精-{seq}。")
            } else {
                base.clone()
            };
            assert!(handle.try_enqueue_hybrid(format!("seg-{seq:06}"), base, source, has_cloud));
        }
        // Let CorrectorActor dispatch all 4 into `in_flight_meta`.
        tokio::time::sleep(Duration::from_millis(40)).await;

        // 2) Fill pending queue (24) + 2 overflow items so 2 oldest enter `dropped` and 24 stay in `pending`.
        let total_segments = CORRECTOR_MAX_CONCURRENCY + CORRECTOR_QUEUE_CAPACITY + 2;
        for seq in (CORRECTOR_MAX_CONCURRENCY + 1)..=total_segments {
            let has_cloud = seq % 2 == 1;
            let base = format!("本地草稿-{seq}");
            let source = if has_cloud {
                format!("云端高精-{seq}。")
            } else {
                base.clone()
            };
            assert!(handle.try_enqueue_hybrid(format!("seg-{seq:06}"), base, source, has_cloud));
        }

        // Immediately trigger Stage-2 timeout cancel!
        cancel.cancel();

        // Drain all emitted corrections until actor closes `ev_tx` (must finish rapidly, NOT wait 800 ms!).
        let cancel_started = Instant::now();
        let mut emitted = HashMap::<String, (String, String, bool)>::new();
        while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv()).await {
            if let CorrectorEvent::Correction {
                segment_id,
                base_text,
                corrected_text,
                changed,
                ..
            } = ev
            {
                emitted.insert(segment_id, (base_text, corrected_text, changed));
            }
        }
        task.await.unwrap();
        stop_srv.cancel();

        assert!(
            cancel_started.elapsed() < Duration::from_millis(500),
            "cancel flush must exit promptly without waiting for 800 ms in-flight HTTP"
        );
        assert_eq!(
            emitted.len(),
            total_segments,
            "every single dropped, in-flight, and pending segment must be flushed before exit"
        );

        for seq in 1..=total_segments {
            let seg_id = format!("seg-{seq:06}");
            let has_cloud = seq % 2 == 1;
            let (base, corrected, changed) = emitted
                .get(&seg_id)
                .unwrap_or_else(|| panic!("missing flushed correction for {seg_id}"));
            assert_eq!(base, &format!("本地草稿-{seq}"));
            if has_cloud {
                assert_eq!(corrected, &format!("云端高精-{seq}。"));
                assert!(*changed, "{seg_id} cloud refinement must be preserved with changed=true");
            } else {
                assert_eq!(corrected, base);
                assert!(!*changed, "{seg_id} non-cloud item must emit changed=false to free overlay");
            }
        }
    }
}
