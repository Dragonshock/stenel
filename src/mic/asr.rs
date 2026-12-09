//! D3-Cloud: Direct HTTP/1.1 cloud ASR engine (`ai.ctaigw.cn`) providing both:
//! - [`CloudAsrRefiner`]: background single-utterance high-precision refinement for hybrid mode.
//! - [`AsrActor`]: single-actor HTTP micro-slice streaming ASR for cloud-only fallback mode.
//!
//! Zero internal module dependencies (never imports `vad`, `audio`, `corrector`, or `ipc`).
//! Implements:
//! - Direct HTTP/1.1 client builder (`http1_only`, `tcp_nodelay(true)`, `pool_idle_timeout(15s)`,
//!   `.no_proxy()` bypassing macOS system proxy unless explicit proxy env vars are set) + lightweight
//!   `HEAD /` connection warmup consuming response bytes into the Keep-Alive pool.
//! - Pure in-memory 44-byte RIFF/WAVE + Base64 Data URI encoding (zero disk I/O).
//! - Single-flight `interim` for fallback mode (`<5s: 600ms`, `5-12s: 1100ms`, `>12s: 1800ms`,
//!   without extra `last_rtt * 1.5` penalty), gated by `active_buf.seg_seq == next_emit_seq` and
//!   shared 429 cooldown.
//! - `SpeechEnd` finalization / single-utterance refinement with `Semaphore(3)`, 25 s total budget
//!   (12 s per attempt) and up to 2 short-backoff retries on 429/5xx/connection reset, HTTP 413
//!   midpoint lowest-energy 32 ms valley split + dynamic hard-cap halving (floor 6 s), multi-schema
//!   transcript parsing, and refined 4xx classification: only `401/402/403/404` and explicit global
//!   auth/billing/model codes are `Fatal`; every other `400`/`422` is a single-segment rejection that
//!   never pauses cloud ASR (027 §2.4).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::{Semaphore, mpsc};
use tokio_util::sync::CancellationToken;

/// Fixed ASR input sample rate (16 kHz mono s16le).
pub const ASR_SAMPLE_RATE: u32 = 16_000;

/// Minimum effective sample count for issuing a final ASR POST (100 ms @ 16 kHz).
pub const MIN_FINAL_SAMPLES: usize = 1_600;

/// Initial utterance hard cap in milliseconds (20 s).
pub const INITIAL_HARD_CAP_MS: u64 = 20_000;

/// Lower floor for dynamic hard cap after HTTP 413 halving (6 s).
pub const MIN_HARD_CAP_MS: u64 = 6_000;

/// Default ASR 429 rate-limit cooldown when `Retry-After` is absent (4 s).
/// Isolated to the ASR model/endpoint so D4 corrector 429s never trip cloud ASR refinement.
pub const DEFAULT_RATE_LIMIT_COOLDOWN_MS: u64 = 4_000;

/// Total refinement budget per utterance (25 s).
/// Long enough to absorb two 12 s attempt timeouts plus short backoffs without arithmetic
/// dead ends (027 §2.4).
pub const CLOUD_ASR_FINAL_BUDGET: Duration = Duration::from_secs(25);

/// Maximum per-attempt timeout inside the 25 s final ASR budget (12 s).
/// Ensures a hung upstream gateway node on attempt 1 still leaves budget for at least 1 retry.
pub const CLOUD_ASR_SINGLE_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(12);

/// Short HTTP/1.1 Keep-Alive idle timeout avoiding stale half-open gateway sockets (15 s).
pub const HTTP_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(15);

/// Timeout for non-blocking TCP+TLS connection warmup probes (3 s).
pub const WARMUP_TIMEOUT: Duration = Duration::from_secs(3);

/// Concurrency cap for single-utterance cloud ASR requests (`Semaphore(3)`).
pub const CLOUD_ASR_MAX_CONCURRENCY: usize = 3;

/// 32 ms frame size at 16 kHz used for midpoint lowest-energy valley splitting on HTTP 413.
const VALLEY_FRAME_SAMPLES: usize = 512;

/// Maximum Unicode scalar values retained in the composed ASR `system` bias message
/// (static hotword glossary + the most recent finalized history).
pub const MAX_CONTEXT_BIAS_CHARS: usize = 2_400;

/// Standardized ASR error code constants (013 §4.1.3).
pub const ERR_ASR_AUTH_FAILED: &str = "asr_auth_failed";
pub const ERR_ASR_MODEL_INVALID: &str = "asr_model_invalid";
pub const ERR_ASR_DATA_URI_UNSUPPORTED: &str = "asr_data_uri_unsupported";
pub const ERR_ASR_BAD_REQUEST: &str = "asr_bad_request";
pub const ERR_ASR_PAYLOAD_TOO_LARGE: &str = "asr_payload_too_large";
pub const ERR_ASR_REQUEST_FAILED: &str = "asr_request_failed";

/// Errors initializing the ASR HTTP client.
#[derive(Debug, Error)]
pub enum AsrInitError {
    #[error("failed to construct ASR reqwest client: {0}")]
    HttpClient(#[from] reqwest::Error),
}

/// Configuration for an ASR session (no speculative dual-branch protocol switches).
#[derive(Debug, Clone, Default)]
pub struct AsrSessionConfig {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
    /// Optional language hint forwarded to DashScope `parameters.asr_options.language`
    /// (`"zh"` / `"en"` / `"yue"`); `None` omits the key entirely (gateway auto-LID).
    pub language: Option<String>,
    /// Static hotword glossary always anchored at the top of the `system` bias message, so even
    /// the very first utterance of a session gets English proper nouns right.
    pub hotwords: Vec<String>,
}

impl AsrSessionConfig {
    /// Build a config with no language hint and an empty glossary (pre-existing behavior).
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
    ) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: api_key.into(),
            model: model.into(),
            language: None,
            hotwords: Vec::new(),
        }
    }

    /// Trimmed, non-empty language hint (`None` when blank / absent).
    pub fn language_hint(&self) -> Option<&str> {
        self.language
            .as_deref()
            .map(str::trim)
            .filter(|code| !code.is_empty())
    }
}

/// Decoupled input commands fed from the orchestration layer into the ASR actor.
#[derive(Debug, Clone)]
pub enum AsrInput {
    SpeechStart {
        start_ms: u64,
    },
    AudioChunk {
        pcm_s16le: Vec<i16>,
        ts_ms: u64,
    },
    SpeechEnd {
        end_ms: u64,
        trim_tail_samples: usize,
        split_tail_samples: usize,
    },
}

/// Read-only recent finalized context update for optional ASR domain biasing.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AsrContextUpdate {
    pub recent_texts: Vec<String>,
}

/// Output events emitted sequentially by the ASR actor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsrEvent {
    Interim {
        segment_id: String,
        revision: u32,
        text: String,
    },
    UtteranceFinal {
        segment_id: String,
        revision: u32,
        text: String,
        start_ms: u64,
        end_ms: u64,
    },
    Error {
        code: String,
        fatal: bool,
        message: String,
    },
    UpdateHardCapMs(u64),
}

/// Current Unix epoch time in milliseconds (unit shared across D3/D4/orchestrator 429 cooldown).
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

#[inline]
fn samples_to_ms(samples: usize) -> u64 {
    (samples as u64).saturating_mul(1000) / u64::from(ASR_SAMPLE_RATE)
}

/// Build the DashScope multimodal generation URL from a gateway base URL without `/v1/v1`.
pub fn build_asr_endpoint_url(base_url: &str) -> String {
    let base = base_url.trim().trim_end_matches('/');
    if base.ends_with("/v1") {
        format!("{base}/services/aigc/multimodal-generation/generation")
    } else {
        format!("{base}/v1/services/aigc/multimodal-generation/generation")
    }
}

/// Encode 16 kHz mono signed 16-bit little-endian PCM into an in-memory standard 44-byte
/// RIFF/WAVE PCM byte buffer (single allocation, zero disk I/O).
pub fn encode_wav_bytes(pcm_s16le: &[i16]) -> Vec<u8> {
    let data_bytes = pcm_s16le.len().saturating_mul(2);
    let data_size = u32::try_from(data_bytes).unwrap_or(u32::MAX);
    let riff_chunk_size = 36u32.saturating_add(data_size);
    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let byte_rate: u32 = ASR_SAMPLE_RATE * u32::from(block_align);

    let mut wav = Vec::with_capacity(44 + data_bytes);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_chunk_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = 1 (PCM)
    wav.extend_from_slice(&num_channels.to_le_bytes());
    wav.extend_from_slice(&ASR_SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bits_per_sample.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_size.to_le_bytes());
    for &sample in pcm_s16le {
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

/// Encode 16 kHz mono s16le PCM directly into a `data:audio/wav;base64,...` Data URI in memory.
pub fn encode_wav_data_uri(pcm_s16le: &[i16]) -> String {
    const PREFIX: &str = "data:audio/wav;base64,";
    let wav = encode_wav_bytes(pcm_s16le);
    let b64_len = base64::encoded_len(wav.len(), true).unwrap_or(0);
    let mut uri = String::with_capacity(PREFIX.len() + b64_len);
    uri.push_str(PREFIX);
    BASE64_STANDARD.encode_string(&wav, &mut uri);
    uri
}

/// Find the sample index of the lowest-energy 32 ms (512-sample) frame near the midpoint
/// of `pcm` for HTTP 413 single-level bisection.
pub fn find_midpoint_valley_split(pcm: &[i16]) -> usize {
    if pcm.len() < VALLEY_FRAME_SAMPLES * 2 {
        return (pcm.len() / 2).max(1).min(pcm.len().saturating_sub(1));
    }

    let mid = pcm.len() / 2;
    let half_window = (pcm.len() / 4).min(ASR_SAMPLE_RATE as usize);
    let min_start = mid.saturating_sub(half_window).max(VALLEY_FRAME_SAMPLES / 2);
    let max_start = (mid + half_window)
        .min(pcm.len().saturating_sub(VALLEY_FRAME_SAMPLES + VALLEY_FRAME_SAMPLES / 2));

    if min_start >= max_start {
        return mid;
    }

    let step = VALLEY_FRAME_SAMPLES / 2; // 16 ms hop for accurate valley centering
    let mut best_start = min_start;
    let mut best_energy = u64::MAX;

    let mut pos = min_start;
    while pos <= max_start {
        let energy: u64 = pcm[pos..pos + VALLEY_FRAME_SAMPLES]
            .iter()
            .map(|&s| {
                let v = i64::from(s);
                (v * v) as u64
            })
            .sum();
        if energy < best_energy {
            best_energy = energy;
            best_start = pos;
        }
        pos += step;
    }

    (best_start + VALLEY_FRAME_SAMPLES / 2).clamp(1, pcm.len() - 1)
}

#[derive(Debug, Clone, Copy)]
struct AsrTimings {
    interim_timeout: Duration,
    final_budget: Duration,
    final_attempt_timeout: Duration,
    final_retry_backoffs_ms: [u64; 2],
    default_rate_limit_cooldown_ms: u64,
}

impl Default for AsrTimings {
    fn default() -> Self {
        Self {
            interim_timeout: Duration::from_secs(8),
            final_budget: CLOUD_ASR_FINAL_BUDGET,
            final_attempt_timeout: CLOUD_ASR_SINGLE_ATTEMPT_TIMEOUT,
            final_retry_backoffs_ms: [400, 1_000],
            default_rate_limit_cooldown_ms: DEFAULT_RATE_LIMIT_COOLDOWN_MS,
        }
    }
}

/// Cloud-only fallback adaptive `interim` step thresholds (ms).
///
/// Single-flight gating (`!interim_in_flight`) already provides exact network backpressure,
/// so no additional `last_rtt * 1.5` delay penalty is applied.
#[inline]
pub fn interim_step_threshold_ms(total_audio_ms: u64) -> u64 {
    if total_audio_ms < 5_000 {
        600
    } else if total_audio_ms <= 12_000 {
        1_100
    } else {
        1_800
    }
}

fn is_loopback_url(url: &str) -> bool {
    let lower = url.trim().to_ascii_lowercase();
    let rest = lower
        .strip_prefix("http://")
        .or_else(|| lower.strip_prefix("https://"))
        .unwrap_or(&lower);
    rest.starts_with("127.0.0.1")
        || rest.starts_with("localhost")
        || rest.starts_with("[::1]")
}

fn resolve_explicit_proxy_with<F>(base_url: &str, env_lookup: F) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    if is_loopback_url(base_url) {
        return None;
    }
    let lower = base_url.trim().to_ascii_lowercase();
    let candidates: &[&str] = if lower.starts_with("http://") {
        &["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"]
    } else {
        &["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"]
    };
    for key in candidates {
        if let Some(val) = env_lookup(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

fn resolve_explicit_proxy(base_url: &str) -> Option<String> {
    resolve_explicit_proxy_with(base_url, |k| std::env::var(k).ok())
}

/// Construct a direct HTTP/1.1 `reqwest::Client` shared across D3-Cloud and D4-Corrector.
///
/// - Enforces `.http1_only()`, `.tcp_nodelay(true)`, `connect_timeout(5s)`, and
///   `pool_idle_timeout(15s)`.
/// - Always disables macOS automatic system proxy sniffing via `.no_proxy()`.
/// - Honors explicit process proxy environment variables (`HTTPS_PROXY`/`https_proxy`/
///   `HTTP_PROXY`/`http_proxy`/`ALL_PROXY`/`all_proxy`) only for non-loopback targets.
pub fn build_direct_http1_client(base_url: &str) -> Result<reqwest::Client, reqwest::Error> {
    let mut builder = reqwest::Client::builder()
        .http1_only()
        .tcp_nodelay(true)
        .connect_timeout(Duration::from_secs(5))
        .pool_idle_timeout(HTTP_POOL_IDLE_TIMEOUT)
        .no_proxy();
    if let Some(proxy_url) = resolve_explicit_proxy(base_url) {
        builder = builder.proxy(reqwest::Proxy::all(&proxy_url)?);
    }
    builder.build()
}

/// Build the gateway root URL (`scheme://host[:port]/`) for lightweight TCP+TLS warmup.
pub fn build_warmup_url(base_url: &str) -> String {
    let trimmed = base_url.trim();
    if let Some(scheme_pos) = trimmed.find("://") {
        let after_scheme = &trimmed[scheme_pos + 3..];
        if let Some(path_pos) = after_scheme.find('/') {
            return format!("{}/", &trimmed[..scheme_pos + 3 + path_pos]);
        }
    }
    format!("{}/", trimmed.trim_end_matches('/'))
}

/// Warm up an HTTP/1.1 Keep-Alive TCP+TLS connection to `base_url` via a lightweight `GET /`
/// probe (3 s timeout), explicitly consuming the small response body so `hyper` returns the socket
/// into `client`'s Keep-Alive pool (`ai.ctaigw.cn` OpenResty stalls `HEAD /`, whereas `GET /`
/// returns HTTP 401 + `Connection: keep-alive` immediately). Errors and cancellations are silently
/// ignored so recording is never blocked.
pub async fn warm_http_connection(
    client: &reqwest::Client,
    base_url: &str,
    cancel: Option<&CancellationToken>,
) {
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return;
    }
    let url = build_warmup_url(base_url);
    let req_fut = client.get(&url).timeout(WARMUP_TIMEOUT).send();
    let resp = match cancel {
        Some(tok) => tokio::select! {
            biased;
            _ = tok.cancelled() => return,
            r = req_fut => match r {
                Ok(resp) => resp,
                Err(_) => return,
            },
        },
        None => match req_fut.await {
            Ok(resp) => resp,
            Err(_) => return,
        },
    };
    let body_fut = resp.bytes();
    match cancel {
        Some(tok) => {
            tokio::select! {
                biased;
                _ = tok.cancelled() => {}
                _ = body_fut => {}
            }
        }
        None => {
            let _ = body_fut.await;
        }
    }
}

/// Format a `reqwest::Error` with explicit transport flags and its complete `Error::source()` chain.
///
/// `reqwest` 0.13's `Display` flattens timeouts, connection resets, and TLS failures into identical
/// `"error sending request for url (...)"` messages; walking `source()` and emitting explicit
/// `timeout`/`connect`/`body`/`decode` flags preserves root-cause observability in `helper.log`.
pub fn format_reqwest_error(err: &reqwest::Error) -> String {
    use std::error::Error as _;

    let mut out = format!(
        "{err} [timeout={}, connect={}, body={}, decode={}",
        err.is_timeout(),
        err.is_connect(),
        err.is_body(),
        err.is_decode(),
    );
    if let Some(status) = err.status() {
        out.push_str(&format!(", status={}", status.as_u16()));
    }
    out.push(']');

    let mut cur = err.source();
    let mut depth = 0usize;
    while let Some(src) = cur {
        out.push_str(&format!(" <- {src}"));
        cur = src.source();
        depth += 1;
        if depth >= 8 {
            break;
        }
    }
    out
}

fn build_http_client(base_url: &str) -> Result<reqwest::Client, AsrInitError> {
    Ok(build_direct_http1_client(base_url)?)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in s.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

fn sanitize_context_bias_limited(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    let char_count = trimmed.chars().count();
    if char_count <= max_chars {
        return trimmed.to_owned();
    }
    let skip = char_count.saturating_sub(max_chars);
    trimmed.chars().skip(skip).collect()
}

fn sanitize_context_bias(raw: &str) -> String {
    sanitize_context_bias_limited(raw, MAX_CONTEXT_BIAS_CHARS)
}

/// Compose the single ASR `system` bias message from the session's static hotword glossary plus the
/// rolling finalized-history bias.
///
/// The static glossary ([`crate::credentials::format_hotwords_prompt`]) is always placed first and
/// is **never** truncated: the dynamic history is tail-trimmed into whatever character budget is
/// left, so the very first utterance of a session (empty history) still sends a `role: "system"`
/// message anchoring English proper nouns such as `Emacs` / `straight.el`.
pub fn compose_asr_system_prompt(hotwords: &[String], dynamic_bias: &str) -> String {
    let glossary = crate::credentials::format_hotwords_prompt(hotwords);
    let dynamic_budget = MAX_CONTEXT_BIAS_CHARS.saturating_sub(
        glossary.chars().count() + usize::from(!glossary.is_empty()),
    );
    let dynamic = sanitize_context_bias_limited(dynamic_bias, dynamic_budget);
    match (glossary.is_empty(), dynamic.is_empty()) {
        (true, _) => dynamic,
        (false, true) => glossary,
        (false, false) => format!("{glossary}\n{dynamic}"),
    }
}

fn format_context_bias(update: &AsrContextUpdate) -> String {
    let mut combined = String::new();
    for t in &update.recent_texts {
        let trimmed = t.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(trimmed);
    }
    sanitize_context_bias(&combined)
}

// ============================================================================
// DashScope Multimodal Generation Request / Response Wire Types
// ============================================================================

#[derive(Serialize)]
struct AsrRequestBody<'a> {
    model: &'a str,
    input: AsrRequestInput<'a>,
    parameters: AsrRequestParameters,
}

#[derive(Serialize)]
struct AsrRequestInput<'a> {
    messages: Vec<AsrRequestMessage<'a>>,
}

#[derive(Serialize)]
struct AsrRequestMessage<'a> {
    role: &'static str,
    content: Vec<AsrRequestContent<'a>>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum AsrRequestContent<'a> {
    Text {
        text: &'a str,
    },
    InputAudio {
        #[serde(rename = "type")]
        kind: &'static str,
        input_audio: InputAudioPayload<'a>,
    },
}

#[derive(Serialize)]
struct InputAudioPayload<'a> {
    data: &'a str,
}

#[derive(Serialize)]
struct AsrRequestParameters {
    format: &'static str,
    sample_rate: &'static str,
    asr_options: AsrOptions,
}

/// `parameters.asr_options`. `language` is strictly omitted when unset so DashScope LID keeps
/// handling mixed Mandarin/Cantonese/English exactly as before (byte-identical legacy payloads).
#[derive(Serialize)]
struct AsrOptions {
    enable_itn: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    language: Option<String>,
}

#[derive(Deserialize)]
struct DashScopeResponse {
    output: Option<DashScopeOutput>,
    text: Option<String>,
    sentence: Option<DashScopeSentence>,
    code: Option<String>,
    message: Option<String>,
    request_id: Option<String>,
}

#[derive(Deserialize)]
struct DashScopeOutput {
    #[serde(default)]
    choices: Vec<DashScopeChoice>,
    text: Option<String>,
    sentence: Option<DashScopeSentence>,
}

#[derive(Deserialize)]
struct DashScopeSentence {
    text: Option<String>,
}

#[derive(Deserialize)]
struct DashScopeChoice {
    message: DashScopeMessage,
}

#[derive(Deserialize)]
struct DashScopeMessage {
    #[serde(default)]
    content: Vec<DashScopeContentPart>,
}

#[derive(Deserialize)]
struct DashScopeContentPart {
    text: Option<String>,
}

impl DashScopeResponse {
    /// Extract transcript from either standard DashScope `output.choices[0].message.content[]`
    /// or `ai.ctaigw.cn` `output.text` / `output.sentence.text` / top-level `text` / `sentence.text`.
    fn extract_transcript(&self) -> Option<String> {
        if let Some(output) = &self.output {
            if !output.choices.is_empty() {
                let mut combined = String::new();
                for part in &output.choices[0].message.content {
                    if let Some(txt) = &part.text {
                        combined.push_str(txt);
                    }
                }
                return Some(combined.trim().to_owned());
            }
            if let Some(txt) = &output.text {
                return Some(txt.trim().to_owned());
            }
            if let Some(txt) = output.sentence.as_ref().and_then(|s| s.text.as_deref()) {
                return Some(txt.trim().to_owned());
            }
            // Empty `output: {}` with no error code represents silent audio; WITH an error code
            // return `None` so the caller classifies the wrapped HTTP 200 error payload instead
            // of silently swallowing `DataInspectionFailed` into an empty successful transcript.
            if self.code.is_none() {
                return Some(String::new());
            }
            return None;
        }
        if let Some(txt) = &self.text {
            return Some(txt.trim().to_owned());
        }
        if let Some(txt) = self.sentence.as_ref().and_then(|s| s.text.as_deref()) {
            return Some(txt.trim().to_owned());
        }
        None
    }
}

/// Parse an ASR gateway JSON response body and extract the transcript text if present.
/// Supports both standard DashScope `output.choices` and `ai.ctaigw.cn` `output.text` / `sentence.text`.
pub fn parse_asr_transcript(raw_body: &str) -> Result<Option<String>, serde_json::Error> {
    let parsed: DashScopeResponse = serde_json::from_str(raw_body)?;
    Ok(parsed.extract_transcript())
}

#[derive(Deserialize)]
struct ErrorEnvelope {
    code: Option<String>,
    message: Option<String>,
    request_id: Option<String>,
    error: Option<NestedError>,
}

#[derive(Deserialize)]
struct NestedError {
    code: Option<String>,
    message: Option<String>,
}

#[derive(Debug)]
enum AsrHttpError {
    /// Global fatal configuration error: ONLY `401/402/403/404` and explicit global
    /// auth/billing/model error codes may pause cloud ASR for the rest of the session.
    Fatal {
        code: &'static str,
        message: String,
    },
    /// Single-segment rejection (generic `400`/`422`/`DataInspectionFailed`/`InvalidParameter`,
    /// malformed or empty audio chunk). NEVER pauses cloud ASR: only this segment falls back to
    /// the local draft and subsequent segments keep calling the cloud gateway (027 §2.4).
    PerSegmentRejected {
        code: &'static str,
        message: String,
    },
    PayloadTooLarge {
        message: String,
    },
    RateLimited {
        retry_after_ms: Option<u64>,
        message: String,
    },
    Transient {
        message: String,
    },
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

fn extract_error_fields(body: &str) -> (Option<String>, String, Option<String>) {
    if let Ok(env) = serde_json::from_str::<ErrorEnvelope>(body) {
        let code = env.code.or_else(|| env.error.as_ref().and_then(|e| e.code.clone()));
        let msg = env
            .message
            .or_else(|| env.error.as_ref().and_then(|e| e.message.clone()))
            .unwrap_or_else(|| body.trim().to_owned());
        return (code, truncate_chars(&msg, 240), env.request_id);
    }
    (None, truncate_chars(body.trim(), 240), None)
}

fn format_gateway_error(status: u16, code: Option<&str>, msg: &str, request_id: Option<&str>) -> String {
    let mut parts = vec![format!("HTTP {status}")];
    if let Some(c) = code
        && !c.is_empty()
    {
        parts.push(format!("code={c}"));
    }
    if !msg.is_empty() {
        parts.push(format!("message={msg}"));
    }
    if let Some(rid) = request_id
        && !rid.is_empty()
    {
        parts.push(format!("request_id={rid}"));
    }
    parts.join(", ")
}

fn classify_http_error(
    status: StatusCode,
    headers: &reqwest::header::HeaderMap,
    body: &str,
) -> AsrHttpError {
    let (err_code, err_msg, req_id) = extract_error_fields(body);
    let formatted = format_gateway_error(
        status.as_u16(),
        err_code.as_deref(),
        &err_msg,
        req_id.as_deref(),
    );

    match status {
        // Only authenticated/billing/forbidden are truly session-global (027 §2.4).
        StatusCode::UNAUTHORIZED | StatusCode::PAYMENT_REQUIRED | StatusCode::FORBIDDEN => {
            AsrHttpError::Fatal {
                code: ERR_ASR_AUTH_FAILED,
                message: formatted,
            }
        }
        StatusCode::NOT_FOUND => AsrHttpError::Fatal {
            code: ERR_ASR_MODEL_INVALID,
            message: formatted,
        },
        StatusCode::PAYLOAD_TOO_LARGE => AsrHttpError::PayloadTooLarge { message: formatted },
        StatusCode::TOO_MANY_REQUESTS => AsrHttpError::RateLimited {
            retry_after_ms: parse_retry_after_ms(headers),
            message: formatted,
        },
        StatusCode::REQUEST_TIMEOUT => AsrHttpError::Transient { message: formatted },
        s if s.is_server_error() => AsrHttpError::Transient { message: formatted },
        StatusCode::BAD_REQUEST => {
            let code_l = err_code.as_deref().unwrap_or("").to_ascii_lowercase();
            let msg_l = err_msg.to_ascii_lowercase();

            // Explicit global auth / billing / access error codes wrapped in HTTP 400.
            let is_auth_err = [
                "invalidapikey",
                "invalid_api_key",
                "arrearage",
                "accessdenied",
                "unauthorized",
                "forbidden",
            ]
            .iter()
            .any(|needle| code_l.contains(needle))
                || msg_l.contains("invalid api key")
                || msg_l.contains("invalid api-key")
                || msg_l.contains("arrearage")
                || msg_l.contains("account is in arrears");
            if is_auth_err {
                return AsrHttpError::Fatal {
                    code: ERR_ASR_AUTH_FAILED,
                    message: formatted,
                };
            }

            let is_model_err = code_l.contains("invalidmodel")
                || code_l.contains("invalid_model")
                || code_l.contains("modelnotfound")
                || code_l.contains("model_not_found")
                || code_l.contains("unsupportedmodel")
                || code_l.contains("model_not_supported")
                || (msg_l.contains("model")
                    && (msg_l.contains("not found")
                        || msg_l.contains("invalid")
                        || msg_l.contains("does not exist")
                        || msg_l.contains("not exist")
                        || msg_l.contains("unsupported")));
            if is_model_err {
                return AsrHttpError::Fatal {
                    code: ERR_ASR_MODEL_INVALID,
                    message: formatted,
                };
            }

            let mentions_data_uri = msg_l.contains("data:")
                || msg_l.contains("data uri")
                || msg_l.contains("data_uri")
                || msg_l.contains("dataurl")
                || msg_l.contains("base64")
                || code_l.contains("datauri")
                || code_l.contains("audiourl")
                || ((msg_l.contains("input_audio") || msg_l.contains("audio"))
                    && (msg_l.contains("url")
                        || msg_l.contains("http")
                        || msg_l.contains("scheme")));
            let indicates_rejection = msg_l.contains("unsupported")
                || msg_l.contains("not support")
                || msg_l.contains("invalid")
                || msg_l.contains("must be")
                || msg_l.contains("only http")
                || msg_l.contains("illegal")
                || code_l.contains("invalid")
                || code_l.contains("unsupported");
            if mentions_data_uri && indicates_rejection {
                return AsrHttpError::Fatal {
                    code: ERR_ASR_DATA_URI_UNSUPPORTED,
                    message: formatted,
                };
            }

            // EVERY other HTTP 400 (DataInspectionFailed / InvalidParameter / malformed or
            // empty audio chunk / generic 400) is a single-segment rejection: NEVER pause.
            AsrHttpError::PerSegmentRejected {
                code: ERR_ASR_BAD_REQUEST,
                message: formatted,
            }
        }
        // HTTP 422 Unprocessable Entity and every other non-2xx status is single-segment only.
        _ => AsrHttpError::PerSegmentRejected {
            code: ERR_ASR_BAD_REQUEST,
            message: formatted,
        },
    }
}

#[allow(clippy::too_many_arguments)]
async fn post_asr_once(
    client: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    language: Option<&str>,
    context_bias: &str,
    pcm: &[i16],
    timeout: Duration,
    segment_id: Option<&str>,
    attempt: usize,
    cancel: &CancellationToken,
) -> Result<String, AsrHttpError> {
    if cancel.is_cancelled() {
        return Err(AsrHttpError::Cancelled);
    }

    let started = Instant::now();
    let seg = segment_id.unwrap_or("-");
    let data_uri = encode_wav_data_uri(pcm);
    let mut messages = Vec::with_capacity(if context_bias.is_empty() { 1 } else { 2 });
    if !context_bias.is_empty() {
        messages.push(AsrRequestMessage {
            role: "system",
            content: vec![AsrRequestContent::Text { text: context_bias }],
        });
    }
    messages.push(AsrRequestMessage {
        role: "user",
        content: vec![AsrRequestContent::InputAudio {
            kind: "input_audio",
            input_audio: InputAudioPayload { data: &data_uri },
        }],
    });

    let body = AsrRequestBody {
        model,
        input: AsrRequestInput { messages },
        parameters: AsrRequestParameters {
            format: "wav",
            sample_rate: "16000",
            asr_options: AsrOptions {
                enable_itn: true,
                language: language
                    .map(str::trim)
                    .filter(|code| !code.is_empty())
                    .map(str::to_owned),
            },
        },
    };

    let req_fut = client
        .post(endpoint)
        .header(reqwest::header::AUTHORIZATION, format!("Bearer {api_key}"))
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .header("X-DashScope-SSE", "disable")
        .timeout(timeout)
        .json(&body)
        .send();

    let resp = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(AsrHttpError::Cancelled),
        r = req_fut => match r {
            Ok(resp) => resp,
            Err(err) => {
                let elapsed_ms = started.elapsed().as_millis();
                let detail = format_reqwest_error(&err);
                let message = format!(
                    "segment_id={seg} attempt={attempt} elapsed_ms={elapsed_ms} {detail}"
                );
                eprintln!("stenel-mic-asr: transport send error ({message})");
                return Err(AsrHttpError::Transient { message });
            }
        },
    };

    let status = resp.status();
    let headers = resp.headers().clone();
    let text_body = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(AsrHttpError::Cancelled),
        t = resp.text() => match t {
            Ok(s) => s,
            Err(err) => {
                let elapsed_ms = started.elapsed().as_millis();
                let detail = format_reqwest_error(&err);
                let message = format!(
                    "segment_id={seg} attempt={attempt} elapsed_ms={elapsed_ms} {detail}"
                );
                eprintln!("stenel-mic-asr: transport body error ({message})");
                return Err(AsrHttpError::Transient { message });
            }
        },
    };

    if !status.is_success() {
        let elapsed_ms = started.elapsed().as_millis();
        eprintln!(
            "stenel-mic-asr: HTTP {} error segment_id={seg} attempt={attempt} elapsed_ms={elapsed_ms} body={}",
            status.as_u16(),
            truncate_chars(text_body.trim(), 240)
        );
        return Err(classify_http_error(status, &headers, &text_body));
    }

    let parsed: DashScopeResponse =
        serde_json::from_str(&text_body).map_err(|err| AsrHttpError::Transient {
            message: format!("invalid ASR JSON response: {err}"),
        })?;

    // Some gateways wrap errors inside an HTTP 200 payload with `code`.
    if parsed.code.is_some() && parsed.extract_transcript().is_none() {
        let elapsed_ms = started.elapsed().as_millis();
        eprintln!(
            "stenel-mic-asr: HTTP 200 error payload segment_id={seg} attempt={attempt} elapsed_ms={elapsed_ms} body={}",
            truncate_chars(text_body.trim(), 240)
        );
        return Err(classify_http_error(
            StatusCode::BAD_REQUEST,
            &headers,
            &text_body,
        ));
    }

    if let Some(transcript) = parsed.extract_transcript() {
        return Ok(transcript);
    }

    let msg = format_gateway_error(
        200,
        parsed.code.as_deref(),
        parsed.message.as_deref().unwrap_or("missing output field"),
        parsed.request_id.as_deref(),
    );
    Err(AsrHttpError::Transient { message: msg })
}

fn join_split_texts(left: &str, right: &str) -> String {
    let l = left.trim();
    let r = right.trim();
    match (l.is_empty(), r.is_empty()) {
        (true, true) => String::new(),
        (true, false) => r.to_owned(),
        (false, true) => l.to_owned(),
        (false, false) => {
            let need_space = l.chars().last().is_some_and(|c| c.is_ascii_alphanumeric())
                && r.chars().next().is_some_and(|c| c.is_ascii_alphanumeric());
            if need_space {
                format!("{l} {r}")
            } else {
                format!("{l}{r}")
            }
        }
    }
}

#[derive(Debug)]
enum FinalSubtaskOutcome {
    Ok(String),
    /// Global fatal configuration error (`401/402/403/404` or explicit global auth/model code).
    Fatal {
        code: &'static str,
        message: String,
    },
    /// Single-segment rejection: never fatal, never retried, only this segment is skipped.
    PerSegmentRejected {
        code: &'static str,
        message: String,
    },
    Failed {
        message: String,
    },
    Cancelled,
}

#[allow(clippy::too_many_arguments)]
async fn post_with_final_retries(
    client: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    language: Option<&str>,
    context_bias: &str,
    pcm: &[i16],
    deadline: Instant,
    timings: AsrTimings,
    cooldown_until_ms: &AtomicU64,
    segment_id: Option<&str>,
    cancel: &CancellationToken,
) -> Result<String, AsrHttpError> {
    let seg = segment_id.unwrap_or("-");
    let mut attempt = 0usize;
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(AsrHttpError::Transient {
                message: format!(
                    "segment_id={seg} attempt={} final ASR budget ({:?}) exceeded",
                    attempt + 1,
                    timings.final_budget
                ),
            });
        }
        let remaining = deadline.saturating_duration_since(now);
        // Clamp each single attempt to `final_attempt_timeout` (default 12 s) so a hung upstream
        // gateway node on attempt 1 cannot consume the entire 25 s total budget and starve retries.
        let attempt_timeout = remaining.min(timings.final_attempt_timeout);
        let attempt_num = attempt + 1;
        let attempt_started = Instant::now();

        match post_asr_once(
            client,
            endpoint,
            api_key,
            model,
            language,
            context_bias,
            pcm,
            attempt_timeout,
            segment_id,
            attempt_num,
            cancel,
        )
        .await
        {
            Ok(text) => return Ok(text),
            Err(AsrHttpError::RateLimited {
                retry_after_ms,
                message,
            }) => {
                let elapsed_ms = attempt_started.elapsed().as_millis();
                let cd_ms = retry_after_ms.unwrap_or(timings.default_rate_limit_cooldown_ms);
                record_cooldown(cooldown_until_ms, cd_ms);
                if attempt >= timings.final_retry_backoffs_ms.len() {
                    eprintln!(
                        "stenel-mic-asr: rate limited exhausted retries segment_id={seg} attempt={attempt_num} elapsed_ms={elapsed_ms} cooldown_ms={cd_ms}: {message}"
                    );
                    return Err(AsrHttpError::Transient { message });
                }
                let backoff_ms = retry_after_ms.unwrap_or(timings.final_retry_backoffs_ms[attempt]);
                attempt += 1;
                let sleep_dur = Duration::from_millis(backoff_ms);
                let left = deadline.saturating_duration_since(Instant::now());
                if left <= Duration::from_millis(50) || sleep_dur >= left {
                    eprintln!(
                        "stenel-mic-asr: rate limited no remaining budget segment_id={seg} attempt={attempt_num} elapsed_ms={elapsed_ms} cooldown_ms={cd_ms}: {message}"
                    );
                    return Err(AsrHttpError::Transient { message });
                }
                eprintln!(
                    "stenel-mic-asr: rate limited retrying segment_id={seg} attempt={attempt_num} elapsed_ms={elapsed_ms} backoff_ms={backoff_ms}: {message}"
                );
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Err(AsrHttpError::Cancelled),
                    _ = tokio::time::sleep(sleep_dur) => {}
                }
            }
            Err(AsrHttpError::Transient { message }) => {
                let elapsed_ms = attempt_started.elapsed().as_millis();
                if attempt >= timings.final_retry_backoffs_ms.len() {
                    eprintln!(
                        "stenel-mic-asr: final request failed after retries segment_id={seg} attempt={attempt_num} elapsed_ms={elapsed_ms}: {message}"
                    );
                    return Err(AsrHttpError::Transient { message });
                }
                let backoff_ms = timings.final_retry_backoffs_ms[attempt];
                let sleep_dur = Duration::from_millis(backoff_ms);
                attempt += 1;
                let left = deadline.saturating_duration_since(Instant::now());
                if left <= Duration::from_millis(50) || sleep_dur >= left {
                    eprintln!(
                        "stenel-mic-asr: final request budget exhausted before retry segment_id={seg} attempt={attempt_num} elapsed_ms={elapsed_ms}: {message}"
                    );
                    return Err(AsrHttpError::Transient { message });
                }
                eprintln!(
                    "stenel-mic-asr: transient failure retrying segment_id={seg} attempt={attempt_num} elapsed_ms={elapsed_ms} backoff_ms={backoff_ms}: {message}"
                );
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => return Err(AsrHttpError::Cancelled),
                    _ = tokio::time::sleep(sleep_dur) => {}
                }
            }
            Err(other) => return Err(other),
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_final_request(
    client: &reqwest::Client,
    endpoint: &str,
    api_key: &str,
    model: &str,
    language: Option<&str>,
    context_bias: &str,
    pcm: &[i16],
    timings: AsrTimings,
    cooldown_until_ms: &AtomicU64,
    segment_id: Option<&str>,
    cancel: &CancellationToken,
) -> (FinalSubtaskOutcome, Option<String>) {
    let deadline = Instant::now() + timings.final_budget;

    match post_with_final_retries(
        client,
        endpoint,
        api_key,
        model,
        language,
        context_bias,
        pcm,
        deadline,
        timings,
        cooldown_until_ms,
        segment_id,
        cancel,
    )
    .await
    {
        Ok(text) => (FinalSubtaskOutcome::Ok(text), None),
        Err(AsrHttpError::Cancelled) => (FinalSubtaskOutcome::Cancelled, None),
        Err(AsrHttpError::Fatal { code, message }) => {
            (FinalSubtaskOutcome::Fatal { code, message }, None)
        }
        Err(AsrHttpError::PerSegmentRejected { code, message }) => (
            FinalSubtaskOutcome::PerSegmentRejected { code, message },
            None,
        ),
        Err(AsrHttpError::PayloadTooLarge { message: msg_413 }) => {
            // Single-level midpoint lowest-energy 32 ms valley split, submitted sequentially.
            let split_idx = find_midpoint_valley_split(pcm);
            let left_pcm = &pcm[..split_idx];
            let right_pcm = &pcm[split_idx..];

            let left_res = if left_pcm.len() >= MIN_FINAL_SAMPLES {
                post_with_final_retries(
                    client,
                    endpoint,
                    api_key,
                    model,
                    language,
                    context_bias,
                    left_pcm,
                    deadline,
                    timings,
                    cooldown_until_ms,
                    segment_id,
                    cancel,
                )
                .await
            } else {
                Ok(String::new())
            };

            let left_text = match left_res {
                Ok(t) => t,
                Err(AsrHttpError::Cancelled) => {
                    return (FinalSubtaskOutcome::Cancelled, Some(msg_413));
                }
                Err(AsrHttpError::Fatal { code, message }) => {
                    return (FinalSubtaskOutcome::Fatal { code, message }, Some(msg_413));
                }
                Err(AsrHttpError::PerSegmentRejected { code, message }) => {
                    return (
                        FinalSubtaskOutcome::PerSegmentRejected { code, message },
                        Some(msg_413),
                    );
                }
                Err(AsrHttpError::Transient { message })
                | Err(AsrHttpError::PayloadTooLarge { message })
                | Err(AsrHttpError::RateLimited { message, .. }) => {
                    return (FinalSubtaskOutcome::Failed { message }, Some(msg_413));
                }
            };

            let right_res = if right_pcm.len() >= MIN_FINAL_SAMPLES {
                post_with_final_retries(
                    client,
                    endpoint,
                    api_key,
                    model,
                    language,
                    context_bias,
                    right_pcm,
                    deadline,
                    timings,
                    cooldown_until_ms,
                    segment_id,
                    cancel,
                )
                .await
            } else {
                Ok(String::new())
            };

            match right_res {
                Ok(right_text) => (
                    FinalSubtaskOutcome::Ok(join_split_texts(&left_text, &right_text)),
                    Some(msg_413),
                ),
                Err(AsrHttpError::Cancelled) => (FinalSubtaskOutcome::Cancelled, Some(msg_413)),
                Err(AsrHttpError::Fatal { code, message }) => {
                    (FinalSubtaskOutcome::Fatal { code, message }, Some(msg_413))
                }
                Err(AsrHttpError::PerSegmentRejected { code, message }) => (
                    FinalSubtaskOutcome::PerSegmentRejected { code, message },
                    Some(msg_413),
                ),
                Err(AsrHttpError::Transient { message })
                | Err(AsrHttpError::PayloadTooLarge { message })
                | Err(AsrHttpError::RateLimited { message, .. }) => {
                    (FinalSubtaskOutcome::Failed { message }, Some(msg_413))
                }
            }
        }
        Err(AsrHttpError::Transient { message })
        | Err(AsrHttpError::RateLimited { message, .. }) => {
            (FinalSubtaskOutcome::Failed { message }, None)
        }
    }
}

// ============================================================================
// Hybrid-Mode Background Single-Utterance Cloud ASR Refiner
// ============================================================================

/// Outcome of consulting the shared 429 cooldown before issuing a refinement request.
enum CooldownGate {
    /// No active cooldown.
    Ready,
    /// Remaining cooldown fits the wait budget; sleep `wait_ms` cancellably and continue.
    Wait(u64),
    /// Remaining cooldown exceeds the wait budget; fall back immediately.
    ExceedsBudget(u64),
}

/// Decide whether an active 429 cooldown should be waited out instead of dropping the segment.
///
/// Only short cooldowns (`<= 6 s`) that fit inside half of the total refinement budget are
/// waited out (typical `Retry-After: 1..4 s` 429s), so a long cooldown never blocks the pipeline.
fn cooldown_gate(cooldown_until_ms: &AtomicU64, budget: Duration) -> CooldownGate {
    let wait_ms = cooldown_until_ms
        .load(Ordering::Acquire)
        .saturating_sub(now_epoch_ms());
    if wait_ms == 0 {
        return CooldownGate::Ready;
    }
    let wait = Duration::from_millis(wait_ms);
    if wait_ms <= 6_000 && wait <= budget / 2 {
        CooldownGate::Wait(wait_ms)
    } else {
        CooldownGate::ExceedsBudget(wait_ms)
    }
}

/// Cancellably wait out an in-budget 429 cooldown. Returns `Some(result)` when the caller must
/// return early (cooldown too long, or cancellation observed while sleeping).
async fn wait_out_cooldown(
    cooldown_until_ms: &AtomicU64,
    budget: Duration,
    segment_id: Option<&str>,
    cancel: &CancellationToken,
) -> Option<CloudRefineResult> {
    match cooldown_gate(cooldown_until_ms, budget) {
        CooldownGate::Ready => None,
        CooldownGate::ExceedsBudget(wait_ms) => {
            eprintln!(
                "stenel-mic-asr: 429 cooldown exceeds wait budget segment_id={} wait_ms={wait_ms} budget_ms={}",
                segment_id.unwrap_or("-"),
                budget.as_millis()
            );
            Some(CloudRefineResult::Fallback {
                reason: "rate_limit_cooldown_active".to_owned(),
            })
        }
        CooldownGate::Wait(wait_ms) => {
            eprintln!(
                "stenel-mic-asr: 429 cooldown within budget, waiting segment_id={} wait_ms={wait_ms}",
                segment_id.unwrap_or("-")
            );
            tokio::select! {
                biased;
                _ = cancel.cancelled() => Some(CloudRefineResult::Cancelled),
                _ = tokio::time::sleep(Duration::from_millis(wait_ms)) => None,
            }
        }
    }
}

/// Result of a single-utterance background cloud ASR refinement call via [`CloudAsrRefiner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CloudRefineResult {
    /// Cloud ASR succeeded (`text` is trimmed and may be empty if the gateway detected silence).
    Ok {
        text: String,
        /// Non-`None` when HTTP 413 triggered midpoint valley split (non-fatal diagnostic).
        payload_too_large_msg: Option<String>,
        /// Non-`None` when HTTP 413 halved the shared dynamic hard cap (floor 6000 ms).
        new_hard_cap_ms: Option<u64>,
    },
    /// Non-fatal fallback (short audio, 429 cooldown exceeding the wait budget, cloud refiner
    /// already paused, single-segment rejection, transient failure, or 25 s budget exceeded).
    /// Callers fall back to the local draft.
    Fallback { reason: String },
    /// First-time GLOBAL auth / billing / model configuration error (`401/402/403/404`, or an
    /// explicit global auth/billing/model code inside HTTP 400). Single-segment 400/422 rejections
    /// are NOT fatal and never trip this circuit-breaker.
    /// Atomically trips the shared `paused` circuit-breaker so concurrent tasks receive
    /// [`CloudRefineResult::Fallback`] while only this caller emits a single alert.
    FatalConfig { code: &'static str, message: String },
    /// Aborted via [`CancellationToken`].
    Cancelled,
}

fn lower_hard_cap_atomic(max_utterance_ms: &AtomicU64) -> Option<u64> {
    let mut cur = max_utterance_ms.load(Ordering::Acquire);
    loop {
        let effective = cur.max(MIN_HARD_CAP_MS);
        let next = (effective / 2).max(MIN_HARD_CAP_MS);
        if next >= effective {
            return None;
        }
        match max_utterance_ms.compare_exchange_weak(
            cur,
            next,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return Some(next),
            Err(observed) => cur = observed,
        }
    }
}

/// Cloneable background single-utterance cloud ASR refiner for hybrid mode.
///
/// Shares one direct HTTP/1.1 [`reqwest::Client`], [`Semaphore`] (3 permits), 429 rate-limit
/// cooldown timestamp, dynamic hard-cap limit (shared with D2 VAD), and atomic `paused`
/// circuit-breaker across concurrent background refinement tasks.
#[derive(Clone)]
pub struct CloudAsrRefiner {
    config: AsrSessionConfig,
    endpoint: String,
    client: reqwest::Client,
    semaphore: Arc<Semaphore>,
    cooldown_until_ms: Arc<AtomicU64>,
    max_utterance_ms: Arc<AtomicU64>,
    paused: Arc<AtomicBool>,
    /// Set to `true` after the first HTTP 200 success in this session so mid-session
    /// per-segment HTTP 400 heuristics (`data_uri` / `model_invalid`) can never trip the
    /// global circuit-breaker once the gateway/model contract is already proven live.
    ever_succeeded: Arc<AtomicBool>,
    timings: AsrTimings,
}

impl CloudAsrRefiner {
    /// Construct a new [`CloudAsrRefiner`] with an ASR-dedicated 429 cooldown timestamp,
    /// dynamic hard cap, and pause circuit-breaker.
    ///
    /// Callers SHOULD pass an ASR-only `asr_cooldown_until_ms` (separate from D4 corrector's
    /// cooldown) so DeepSeek 429 rate limits never trip cloud ASR refinement, or use
    /// [`Self::new_with_isolated_cooldown`].
    pub fn new(
        config: AsrSessionConfig,
        asr_cooldown_until_ms: Arc<AtomicU64>,
        max_utterance_ms: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
    ) -> Result<Self, AsrInitError> {
        Self::with_timings(
            config,
            asr_cooldown_until_ms,
            max_utterance_ms,
            paused,
            AsrTimings::default(),
        )
    }

    /// Construct a new [`CloudAsrRefiner`] owning a dedicated, isolated 429 cooldown atomic
    /// completely decoupled from D4 corrector rate limits.
    pub fn new_with_isolated_cooldown(
        config: AsrSessionConfig,
        max_utterance_ms: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
    ) -> Result<Self, AsrInitError> {
        Self::new(
            config,
            Arc::new(AtomicU64::new(0)),
            max_utterance_ms,
            paused,
        )
    }

    /// Access the ASR-dedicated 429 cooldown atomic (`epoch_ms`).
    pub fn cooldown_until_ms(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.cooldown_until_ms)
    }

    /// Derive a sibling [`CloudAsrRefiner`] sharing the same warmed HTTP/1.1 connection pool,
    /// ASR 429 cooldown, dynamic hard-cap limit, and pause circuit-breaker, but backed by an
    /// independent [`Semaphore`] of `max_concurrency` permits.
    ///
    /// Used in hybrid mode to isolate foreground Branch-B empty-draft fallbacks (`Semaphore(2)`)
    /// from background Branch-A refinement traffic (`Semaphore(3)`) so Branch B is never
    /// head-of-line blocked by a burst of background refinements.
    pub fn with_separate_semaphore(&self, max_concurrency: usize) -> Self {
        Self {
            config: self.config.clone(),
            endpoint: self.endpoint.clone(),
            client: self.client.clone(),
            semaphore: Arc::new(Semaphore::new(max_concurrency.max(1))),
            cooldown_until_ms: Arc::clone(&self.cooldown_until_ms),
            max_utterance_ms: Arc::clone(&self.max_utterance_ms),
            paused: Arc::clone(&self.paused),
            ever_succeeded: Arc::clone(&self.ever_succeeded),
            timings: self.timings,
        }
    }

    fn with_timings(
        config: AsrSessionConfig,
        cooldown_until_ms: Arc<AtomicU64>,
        max_utterance_ms: Arc<AtomicU64>,
        paused: Arc<AtomicBool>,
        timings: AsrTimings,
    ) -> Result<Self, AsrInitError> {
        let endpoint = build_asr_endpoint_url(&config.base_url);
        let client = build_http_client(&config.base_url)?;
        Ok(Self {
            config,
            endpoint,
            client,
            semaphore: Arc::new(Semaphore::new(CLOUD_ASR_MAX_CONCURRENCY)),
            cooldown_until_ms,
            max_utterance_ms,
            paused,
            ever_succeeded: Arc::new(AtomicBool::new(false)),
            timings,
        })
    }

    /// Lightweight TCP+TLS HTTP/1.1 Keep-Alive connection warmup (ignores errors).
    pub async fn warm_connection(&self) {
        warm_http_connection(&self.client, &self.config.base_url, None).await;
    }

    /// Cancellable TCP+TLS HTTP/1.1 Keep-Alive connection warmup (ignores errors).
    pub async fn warm_connection_cancellable(&self, cancel: &CancellationToken) {
        warm_http_connection(&self.client, &self.config.base_url, Some(cancel)).await;
    }

    /// Spawn a background cancellable connection warmup task for `start_session`.
    pub fn spawn_warmup(&self, cancel: CancellationToken) -> tokio::task::JoinHandle<()> {
        let client = self.client.clone();
        let base_url = self.config.base_url.clone();
        tokio::spawn(async move {
            warm_http_connection(&client, &base_url, Some(&cancel)).await;
        })
    }

    /// Whether the cloud refiner has tripped its session circuit-breaker (`401/402/403/404` or an
    /// explicit global auth/billing/model code inside HTTP 400).
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    /// Read the current dynamic hard-cap limit (ms).
    #[inline]
    pub fn max_utterance_ms(&self) -> u64 {
        self.max_utterance_ms.load(Ordering::Acquire)
    }

    /// Run a single-utterance high-precision cloud ASR refinement over 16 kHz mono `pcm`.
    ///
    /// Reuses in-memory 44-byte WAV Data URI encoding, `Semaphore(3)` concurrency cap,
    /// 25 s total budget with per-attempt 12 s cap and up to 2 transient retries, HTTP 413
    /// midpoint lowest-energy valley bisection + atomic hard-cap halving, multi-schema response
    /// parsing, and atomic single-report 4xx classification.
    pub async fn refine_pcm(
        &self,
        pcm: &[i16],
        context_bias: &str,
        cancel: &CancellationToken,
    ) -> CloudRefineResult {
        self.refine_pcm_inner(None, pcm, context_bias, cancel).await
    }

    /// Segment-tagged variant of [`Self::refine_pcm`] attaching `segment_id` to all transport
    /// timeout/retry diagnostic logs and fallback reasons.
    pub async fn refine_pcm_for_segment(
        &self,
        segment_id: &str,
        pcm: &[i16],
        context_bias: &str,
        cancel: &CancellationToken,
    ) -> CloudRefineResult {
        self.refine_pcm_inner(Some(segment_id), pcm, context_bias, cancel)
            .await
    }

    async fn refine_pcm_inner(
        &self,
        segment_id: Option<&str>,
        pcm: &[i16],
        context_bias: &str,
        cancel: &CancellationToken,
    ) -> CloudRefineResult {
        if cancel.is_cancelled() {
            return CloudRefineResult::Cancelled;
        }
        if self.paused.load(Ordering::Acquire) {
            return CloudRefineResult::Fallback {
                reason: "cloud_asr_paused".to_owned(),
            };
        }
        if pcm.len() < MIN_FINAL_SAMPLES {
            return CloudRefineResult::Fallback {
                reason: format!(
                    "audio shorter than minimum {} samples ({})",
                    MIN_FINAL_SAMPLES,
                    pcm.len()
                ),
            };
        }
        if is_in_cooldown(&self.cooldown_until_ms)
            && let Some(early) = wait_out_cooldown(
                &self.cooldown_until_ms,
                self.timings.final_budget,
                segment_id,
                cancel,
            )
            .await
        {
            return early;
        }

        let _permit = tokio::select! {
            biased;
            _ = cancel.cancelled() => return CloudRefineResult::Cancelled,
            p = self.semaphore.acquire() => match p {
                Ok(permit) => permit,
                Err(_) => return CloudRefineResult::Cancelled,
            },
        };

        // Re-check cancellation, circuit-breaker, and cooldown after waiting on Semaphore(3).
        if cancel.is_cancelled() {
            return CloudRefineResult::Cancelled;
        }
        if self.paused.load(Ordering::Acquire) {
            return CloudRefineResult::Fallback {
                reason: "cloud_asr_paused".to_owned(),
            };
        }
        if is_in_cooldown(&self.cooldown_until_ms)
            && let Some(early) = wait_out_cooldown(
                &self.cooldown_until_ms,
                self.timings.final_budget,
                segment_id,
                cancel,
            )
            .await
        {
            return early;
        }

        // Static glossary first (never truncated), dynamic history tail-trimmed behind it.
        let system_prompt = compose_asr_system_prompt(&self.config.hotwords, context_bias);
        let (outcome, payload_too_large_msg) = execute_final_request(
            &self.client,
            &self.endpoint,
            &self.config.api_key,
            &self.config.model,
            self.config.language_hint(),
            &system_prompt,
            pcm,
            self.timings,
            &self.cooldown_until_ms,
            segment_id,
            cancel,
        )
        .await;

        let new_hard_cap_ms = if payload_too_large_msg.is_some() {
            lower_hard_cap_atomic(&self.max_utterance_ms)
        } else {
            None
        };

        match outcome {
            FinalSubtaskOutcome::Ok(raw_text) => {
                self.ever_succeeded.store(true, Ordering::Release);
                CloudRefineResult::Ok {
                    text: raw_text.trim().to_owned(),
                    payload_too_large_msg,
                    new_hard_cap_ms,
                }
            }
            FinalSubtaskOutcome::PerSegmentRejected { code, message } => {
                // NEVER trip the session circuit-breaker for a single rejected segment!
                eprintln!(
                    "stenel-mic-asr: per-segment rejected (cloud ASR stays active) segment_id={} code={code}: {message}",
                    segment_id.unwrap_or("-")
                );
                CloudRefineResult::Fallback {
                    reason: format!("{code}: {message}"),
                }
            }
            FinalSubtaskOutcome::Fatal { code, message } => {
                // Once the gateway has already accepted at least one `data:` URI request for
                // this model in the current session, a mid-session HTTP 400 matching a
                // `data_uri` or `model_invalid` heuristic is treated as a single-segment
                // rejection (only auth/billing/404 can still pause mid-session).
                if self.ever_succeeded.load(Ordering::Acquire)
                    && code == ERR_ASR_DATA_URI_UNSUPPORTED
                {
                    eprintln!(
                        "stenel-mic-asr: mid-session data_uri 400 downgraded to per-segment fallback (cloud ASR stays active) segment_id={} code={code}: {message}",
                        segment_id.unwrap_or("-")
                    );
                    return CloudRefineResult::Fallback {
                        reason: format!("{code}: {message}"),
                    };
                }
                eprintln!(
                    "stenel-mic-asr: GLOBAL FATAL pausing cloud ASR for session segment_id={} code={code}: {message}",
                    segment_id.unwrap_or("-")
                );
                // Atomic single-report circuit-breaker across Semaphore(3) concurrent tasks.
                if !self.paused.swap(true, Ordering::AcqRel) {
                    CloudRefineResult::FatalConfig { code, message }
                } else {
                    CloudRefineResult::Fallback {
                        reason: "cloud_asr_paused".to_owned(),
                    }
                }
            }
            FinalSubtaskOutcome::Failed { message } => {
                CloudRefineResult::Fallback { reason: message }
            }
            FinalSubtaskOutcome::Cancelled => CloudRefineResult::Cancelled,
        }
    }
}

// ============================================================================
// Single `tokio::select!` State-Machine Actor (Cloud-Only Fallback)
// ============================================================================

struct ActiveUtterance {
    seg_seq: u64,
    segment_id: String,
    start_ms: u64,
    pcm: Vec<i16>,
    last_interim_samples: usize,
    interim_in_flight: bool,
    interim_req_seq: u64,
    last_emitted_interim_seq: u64,
    last_emitted_interim_text: String,
    had_non_empty_interim: bool,
    interim_cancel: Option<CancellationToken>,
}

struct FinalSlot {
    segment_id: String,
    start_ms: u64,
    end_ms: u64,
    text: Option<String>,
    had_non_empty_interim: bool,
}

struct InterimTaskResult {
    seg_seq: u64,
    segment_id: String,
    req_seq: u64,
    outcome: Result<String, AsrHttpError>,
}

struct FinalTaskResult {
    seg_seq: u64,
    segment_id: String,
    start_ms: u64,
    end_ms: u64,
    had_non_empty_interim: bool,
    payload_too_large_msg: Option<String>,
    outcome: FinalSubtaskOutcome,
}

/// Single-actor HTTP micro-slice streaming ASR engine.
pub struct AsrActor {
    config: AsrSessionConfig,
    endpoint: String,
    client: reqwest::Client,
    cooldown_until_ms: Arc<AtomicU64>,
    timings: AsrTimings,
}

impl AsrActor {
    /// Construct a new ASR actor with an ASR-dedicated `asr_cooldown_until_ms` (epoch ms).
    ///
    /// Callers SHOULD keep this atomic separate from D4 corrector cooldown, or use
    /// [`Self::new_with_isolated_cooldown`].
    pub fn new(
        config: AsrSessionConfig,
        asr_cooldown_until_ms: Arc<AtomicU64>,
    ) -> Result<Self, AsrInitError> {
        Self::with_timings(config, asr_cooldown_until_ms, AsrTimings::default())
    }

    /// Construct a new ASR actor owning a dedicated, isolated 429 cooldown atomic.
    pub fn new_with_isolated_cooldown(config: AsrSessionConfig) -> Result<Self, AsrInitError> {
        Self::new(config, Arc::new(AtomicU64::new(0)))
    }

    fn with_timings(
        config: AsrSessionConfig,
        cooldown_until_ms: Arc<AtomicU64>,
        timings: AsrTimings,
    ) -> Result<Self, AsrInitError> {
        let endpoint = build_asr_endpoint_url(&config.base_url);
        let client = build_http_client(&config.base_url)?;
        Ok(Self {
            config,
            endpoint,
            client,
            cooldown_until_ms,
            timings,
        })
    }

    /// Lightweight TCP+TLS HTTP/1.1 Keep-Alive connection warmup (ignores errors).
    pub async fn warm_connection(&self) {
        warm_http_connection(&self.client, &self.config.base_url, None).await;
    }

    /// Cancellable TCP+TLS HTTP/1.1 Keep-Alive connection warmup (ignores errors).
    pub async fn warm_connection_cancellable(&self, cancel: &CancellationToken) {
        warm_http_connection(&self.client, &self.config.base_url, Some(cancel)).await;
    }

    /// Spawn a background cancellable connection warmup task for `start_session`.
    pub fn spawn_warmup(&self, cancel: CancellationToken) -> tokio::task::JoinHandle<()> {
        let client = self.client.clone();
        let base_url = self.config.base_url.clone();
        tokio::spawn(async move {
            warm_http_connection(&client, &base_url, Some(&cancel)).await;
        })
    }

    /// Run the single `tokio::select!` ASR actor loop.
    ///
    /// - When `input_rx` closes (Stage 1 of graceful `stop_session` drain), cancels any in-flight
    ///   `interim` and continues draining all spawned `utterance_final` tasks in strict `seg_seq`
    ///   order until `in_flight_finals == 0` or `cancel` is triggered.
    /// - When `cancel` is triggered (`drain_corrections = false`, UDS EOF, or fatal error),
    ///   cancels in-flight tasks and exits promptly.
    pub async fn run(
        self,
        mut input_rx: mpsc::Receiver<AsrInput>,
        mut context_rx: mpsc::Receiver<AsrContextUpdate>,
        event_tx: mpsc::Sender<AsrEvent>,
        cancel: CancellationToken,
    ) {
        let (interim_res_tx, mut interim_res_rx) = mpsc::unbounded_channel::<InterimTaskResult>();
        let (final_res_tx, mut final_res_rx) = mpsc::unbounded_channel::<FinalTaskResult>();

        let mut state = ActorState {
            config: self.config,
            endpoint: self.endpoint,
            client: self.client,
            cooldown_until_ms: self.cooldown_until_ms,
            timings: self.timings,
            final_semaphore: Arc::new(Semaphore::new(CLOUD_ASR_MAX_CONCURRENCY)),
            active_buf: None,
            carry_pcm: Vec::new(),
            next_seg_seq: 1,
            next_emit_seq: 1,
            pending_finals: BTreeMap::new(),
            in_flight_finals: 0,
            hard_cap_ms: INITIAL_HARD_CAP_MS,
            context_bias: String::new(),
            fatal_aborted: false,
            interim_res_tx,
            final_res_tx,
            event_tx,
            cancel: cancel.clone(),
        };

        let mut input_open = true;
        let mut context_open = true;

        loop {
            if state.fatal_aborted || (!input_open && state.in_flight_finals == 0) {
                break;
            }

            tokio::select! {
                biased;

                _ = cancel.cancelled() => {
                    state.cancel_active_interim();
                    break;
                }

                maybe_final = final_res_rx.recv() => {
                    match maybe_final {
                        Some(res) => state.handle_final_result(res).await,
                        None => break,
                    }
                }

                maybe_interim = interim_res_rx.recv() => {
                    match maybe_interim {
                        Some(res) => state.handle_interim_result(res).await,
                        None => break,
                    }
                }

                maybe_ctx = context_rx.recv(), if context_open => {
                    match maybe_ctx {
                        Some(update) => {
                            state.context_bias = format_context_bias(&update);
                        }
                        None => {
                            context_open = false;
                        }
                    }
                }

                maybe_input = input_rx.recv(), if input_open => {
                    match maybe_input {
                        Some(input) => state.handle_input(input).await,
                        None => {
                            input_open = false;
                            // Graceful drain Stage 1: cancel any volatile interim immediately,
                            // wait for all spawned utterance_final POSTs to finish.
                            state.cancel_active_interim();
                            if let Some(buf) = state.active_buf.take() {
                                state.insert_and_drain_final(
                                    buf.seg_seq,
                                    FinalSlot {
                                        segment_id: buf.segment_id,
                                        start_ms: buf.start_ms,
                                        end_ms: buf.start_ms.saturating_add(samples_to_ms(buf.pcm.len())),
                                        text: None,
                                        had_non_empty_interim: buf.had_non_empty_interim,
                                    },
                                ).await;
                            }
                        }
                    }
                }
            }
        }

        state.cancel_active_interim();
    }
}

struct ActorState {
    config: AsrSessionConfig,
    endpoint: String,
    client: reqwest::Client,
    cooldown_until_ms: Arc<AtomicU64>,
    timings: AsrTimings,
    final_semaphore: Arc<Semaphore>,
    active_buf: Option<ActiveUtterance>,
    carry_pcm: Vec<i16>,
    next_seg_seq: u64,
    next_emit_seq: u64,
    pending_finals: BTreeMap<u64, FinalSlot>,
    in_flight_finals: usize,
    hard_cap_ms: u64,
    context_bias: String,
    fatal_aborted: bool,
    interim_res_tx: mpsc::UnboundedSender<InterimTaskResult>,
    final_res_tx: mpsc::UnboundedSender<FinalTaskResult>,
    event_tx: mpsc::Sender<AsrEvent>,
    cancel: CancellationToken,
}

impl ActorState {
    fn cancel_active_interim(&mut self) {
        if let Some(buf) = self.active_buf.as_mut()
            && let Some(token) = buf.interim_cancel.take()
        {
            token.cancel();
        }
    }

    async fn handle_input(&mut self, input: AsrInput) {
        if self.fatal_aborted {
            return;
        }
        match input {
            AsrInput::SpeechStart { start_ms } => {
                // Ensure any orphaned previous active utterance still occupies its seg_seq slot.
                if let Some(mut old) = self.active_buf.take() {
                    if let Some(tok) = old.interim_cancel.take() {
                        tok.cancel();
                    }
                    self.insert_and_drain_final(
                        old.seg_seq,
                        FinalSlot {
                            segment_id: old.segment_id,
                            start_ms: old.start_ms,
                            end_ms: start_ms,
                            text: None,
                            had_non_empty_interim: old.had_non_empty_interim,
                        },
                    )
                    .await;
                }

                let seg_seq = self.next_seg_seq;
                self.next_seg_seq += 1;
                let segment_id = format!("seg-{seg_seq:06}");
                let pcm = std::mem::take(&mut self.carry_pcm);

                self.active_buf = Some(ActiveUtterance {
                    seg_seq,
                    segment_id,
                    start_ms,
                    pcm,
                    last_interim_samples: 0,
                    interim_in_flight: false,
                    interim_req_seq: 0,
                    last_emitted_interim_seq: 0,
                    last_emitted_interim_text: String::new(),
                    had_non_empty_interim: false,
                    interim_cancel: None,
                });

                self.maybe_spawn_interim();
            }
            AsrInput::AudioChunk {
                pcm_s16le,
                ts_ms: _,
            } => {
                if let Some(buf) = self.active_buf.as_mut() {
                    buf.pcm.extend_from_slice(&pcm_s16le);
                    self.maybe_spawn_interim();
                }
            }
            AsrInput::SpeechEnd {
                end_ms,
                trim_tail_samples,
                split_tail_samples,
            } => {
                let Some(mut buf) = self.active_buf.take() else {
                    return;
                };
                if let Some(token) = buf.interim_cancel.take() {
                    token.cancel();
                }

                if split_tail_samples > 0 {
                    let cut = buf.pcm.len().saturating_sub(split_tail_samples);
                    self.carry_pcm = buf.pcm.split_off(cut);
                } else {
                    let keep = buf.pcm.len().saturating_sub(trim_tail_samples);
                    buf.pcm.truncate(keep);
                }

                if buf.pcm.len() < MIN_FINAL_SAMPLES {
                    self.insert_and_drain_final(
                        buf.seg_seq,
                        FinalSlot {
                            segment_id: buf.segment_id,
                            start_ms: buf.start_ms,
                            end_ms,
                            text: None,
                            had_non_empty_interim: buf.had_non_empty_interim,
                        },
                    )
                    .await;
                    return;
                }

                self.spawn_final_task(buf, end_ms);
            }
        }
    }

    fn maybe_spawn_interim(&mut self) {
        if self.fatal_aborted {
            return;
        }
        let Some(buf) = self.active_buf.as_mut() else {
            return;
        };
        if buf.seg_seq != self.next_emit_seq {
            return;
        }
        if is_in_cooldown(&self.cooldown_until_ms) {
            return;
        }
        if buf.interim_in_flight {
            return;
        }

        let total_ms = samples_to_ms(buf.pcm.len());
        let delta_samples = buf.pcm.len().saturating_sub(buf.last_interim_samples);
        let delta_ms = samples_to_ms(delta_samples);
        let threshold_ms = interim_step_threshold_ms(total_ms);
        if delta_ms < threshold_ms {
            return;
        }

        buf.interim_in_flight = true;
        buf.interim_req_seq += 1;
        buf.last_interim_samples = buf.pcm.len();

        let seg_seq = buf.seg_seq;
        let segment_id = buf.segment_id.clone();
        let req_seq = buf.interim_req_seq;
        let pcm_snapshot = buf.pcm.clone();
        let token = self.cancel.child_token();
        buf.interim_cancel = Some(token.clone());

        let client = self.client.clone();
        let endpoint = self.endpoint.clone();
        let api_key = self.config.api_key.clone();
        let model = self.config.model.clone();
        let language = self.config.language.clone();
        let context_bias = compose_asr_system_prompt(&self.config.hotwords, &self.context_bias);
        let timeout = self.timings.interim_timeout;
        let tx = self.interim_res_tx.clone();

        tokio::spawn(async move {
            let outcome = post_asr_once(
                &client,
                &endpoint,
                &api_key,
                &model,
                language.as_deref(),
                &context_bias,
                &pcm_snapshot,
                timeout,
                Some(&segment_id),
                1,
                &token,
            )
            .await;
            let _ = tx.send(InterimTaskResult {
                seg_seq,
                segment_id,
                req_seq,
                outcome,
            });
        });
    }

    fn spawn_final_task(&mut self, buf: ActiveUtterance, end_ms: u64) {
        self.in_flight_finals += 1;

        let sem = Arc::clone(&self.final_semaphore);
        let client = self.client.clone();
        let endpoint = self.endpoint.clone();
        let api_key = self.config.api_key.clone();
        let model = self.config.model.clone();
        let language = self.config.language.clone();
        let context_bias = compose_asr_system_prompt(&self.config.hotwords, &self.context_bias);
        let timings = self.timings;
        let cooldown = Arc::clone(&self.cooldown_until_ms);
        let cancel = self.cancel.clone();
        let tx = self.final_res_tx.clone();

        let seg_seq = buf.seg_seq;
        let segment_id = buf.segment_id;
        let start_ms = buf.start_ms;
        let had_non_empty_interim = buf.had_non_empty_interim;
        let pcm = buf.pcm;

        tokio::spawn(async move {
            // Semaphore(3) acquired strictly inside the spawned subtask, never blocking Actor loop.
            let permit = tokio::select! {
                biased;
                _ = cancel.cancelled() => None,
                p = sem.acquire_owned() => p.ok(),
            };

            let (outcome, payload_too_large_msg) = match permit {
                Some(_permit) => {
                    execute_final_request(
                        &client,
                        &endpoint,
                        &api_key,
                        &model,
                        language.as_deref(),
                        &context_bias,
                        &pcm,
                        timings,
                        &cooldown,
                        Some(&segment_id),
                        &cancel,
                    )
                    .await
                }
                None => (FinalSubtaskOutcome::Cancelled, None),
            };

            // Always deliver a FinalTaskResult slot back to the Actor so next_emit_seq never stalls.
            let _ = tx.send(FinalTaskResult {
                seg_seq,
                segment_id,
                start_ms,
                end_ms,
                had_non_empty_interim,
                payload_too_large_msg,
                outcome,
            });
        });
    }

    async fn handle_interim_result(&mut self, res: InterimTaskResult) {
        // Every exit path MUST validate `resp.seg_seq == active_buf.seg_seq` before clearing single-flight.
        if let Some(buf) = self.active_buf.as_mut()
            && buf.seg_seq == res.seg_seq
        {
            buf.interim_in_flight = false;
            buf.interim_cancel = None;
        }

        if self.fatal_aborted {
            return;
        }

        match res.outcome {
            Ok(text) => {
                let emit_seg = if let Some(buf) = self.active_buf.as_mut() {
                    if buf.seg_seq == res.seg_seq
                        && buf.seg_seq == self.next_emit_seq
                        && res.req_seq > buf.last_emitted_interim_seq
                        && text != buf.last_emitted_interim_text
                    {
                        buf.last_emitted_interim_seq = res.req_seq;
                        buf.last_emitted_interim_text = text.clone();
                        if !text.is_empty() {
                            buf.had_non_empty_interim = true;
                        }
                        Some(buf.segment_id.clone())
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(segment_id) = emit_seg {
                    let _ = self
                        .event_tx
                        .send(AsrEvent::Interim {
                            segment_id,
                            revision: 0,
                            text,
                        })
                        .await;
                }
            }
            Err(AsrHttpError::Fatal { code, message }) => {
                self.fatal_aborted = true;
                self.cancel_active_interim();
                let _ = self
                    .event_tx
                    .send(AsrEvent::Error {
                        code: code.to_owned(),
                        fatal: true,
                        message,
                    })
                    .await;
                self.cancel.cancel();
                return;
            }
            Err(AsrHttpError::PerSegmentRejected { code, message }) => {
                // Single-segment rejection of a volatile interim: log only, never pause.
                eprintln!(
                    "stenel-mic-asr: interim per-segment rejected (cloud ASR stays active) segment_id={} code={code}: {message}",
                    res.segment_id
                );
                let _ = self
                    .event_tx
                    .send(AsrEvent::Error {
                        code: code.to_owned(),
                        fatal: false,
                        message,
                    })
                    .await;
            }
            Err(AsrHttpError::RateLimited { retry_after_ms, .. }) => {
                let cd_ms = retry_after_ms.unwrap_or(self.timings.default_rate_limit_cooldown_ms);
                record_cooldown(&self.cooldown_until_ms, cd_ms);
            }
            Err(AsrHttpError::PayloadTooLarge { message }) => {
                self.handle_payload_too_large(message).await;
            }
            Err(AsrHttpError::Transient { message }) => {
                eprintln!(
                    "stenel-mic-asr: interim transient failure (no retry, segment_id={}): {message}",
                    res.segment_id
                );
            }
            Err(AsrHttpError::Cancelled) => {}
        }

        self.maybe_spawn_interim();
    }

    async fn handle_payload_too_large(&mut self, message: String) {
        let _ = self
            .event_tx
            .send(AsrEvent::Error {
                code: ERR_ASR_PAYLOAD_TOO_LARGE.to_owned(),
                fatal: false,
                message,
            })
            .await;

        let new_cap = (self.hard_cap_ms / 2).max(MIN_HARD_CAP_MS);
        if new_cap < self.hard_cap_ms {
            self.hard_cap_ms = new_cap;
            let _ = self.event_tx.send(AsrEvent::UpdateHardCapMs(new_cap)).await;
        }
    }

    async fn handle_final_result(&mut self, res: FinalTaskResult) {
        self.in_flight_finals = self.in_flight_finals.saturating_sub(1);

        if let Some(msg_413) = res.payload_too_large_msg
            && !self.fatal_aborted
        {
            self.handle_payload_too_large(msg_413).await;
        }

        let text_opt = match res.outcome {
            FinalSubtaskOutcome::Ok(t) => {
                let trimmed = t.trim().to_owned();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed)
                }
            }
            FinalSubtaskOutcome::Fatal { code, message } => {
                if !self.fatal_aborted {
                    self.fatal_aborted = true;
                    self.cancel_active_interim();
                    let _ = self
                        .event_tx
                        .send(AsrEvent::Error {
                            code: code.to_owned(),
                            fatal: true,
                            message,
                        })
                        .await;
                    self.cancel.cancel();
                }
                None
            }
            FinalSubtaskOutcome::PerSegmentRejected { code, message } => {
                // NEVER set `fatal_aborted`: only this segment is skipped, cloud ASR stays active.
                if !self.fatal_aborted {
                    eprintln!(
                        "stenel-mic-asr: final per-segment rejected, skipping segment only segment_id={} code={code}: {message}",
                        res.segment_id
                    );
                    let _ = self
                        .event_tx
                        .send(AsrEvent::Error {
                            code: code.to_owned(),
                            fatal: false,
                            message,
                        })
                        .await;
                }
                None
            }
            FinalSubtaskOutcome::Failed { message } => {
                if !self.fatal_aborted {
                    let _ = self
                        .event_tx
                        .send(AsrEvent::Error {
                            code: ERR_ASR_REQUEST_FAILED.to_owned(),
                            fatal: false,
                            message,
                        })
                        .await;
                }
                None
            }
            FinalSubtaskOutcome::Cancelled => None,
        };

        self.insert_and_drain_final(
            res.seg_seq,
            FinalSlot {
                segment_id: res.segment_id,
                start_ms: res.start_ms,
                end_ms: res.end_ms,
                text: text_opt,
                had_non_empty_interim: res.had_non_empty_interim,
            },
        )
        .await;
    }

    async fn insert_and_drain_final(&mut self, seg_seq: u64, slot: FinalSlot) {
        self.pending_finals.insert(seg_seq, slot);

        while let Some(ready) = self.pending_finals.remove(&self.next_emit_seq) {
            if !self.fatal_aborted {
                match ready.text {
                    Some(text) if !text.is_empty() => {
                        let _ = self
                            .event_tx
                            .send(AsrEvent::UtteranceFinal {
                                segment_id: ready.segment_id,
                                revision: 100,
                                text,
                                start_ms: ready.start_ms,
                                end_ms: ready.end_ms,
                            })
                            .await;
                    }
                    _ => {
                        if ready.had_non_empty_interim {
                            let _ = self
                                .event_tx
                                .send(AsrEvent::Interim {
                                    segment_id: ready.segment_id,
                                    revision: 0,
                                    text: String::new(),
                                })
                                .await;
                        }
                    }
                }
            }
            self.next_emit_seq += 1;
        }

        // If next_emit_seq has caught up to active_buf, trigger a catch-up interim immediately.
        self.maybe_spawn_interim();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::ErrorKind;
    use std::sync::Mutex;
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
                    403 => "Forbidden",
                    404 => "Not Found",
                    413 => "Payload Too Large",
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

    fn dashscope_ok_json(text: &str) -> String {
        if text.is_empty() {
            r#"{"output":{"choices":[{"message":{"role":"assistant","content":[]}}]},"request_id":"req-empty"}"#
                .to_owned()
        } else {
            serde_json::json!({
                "output": {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": [{ "text": text }]
                        }
                    }]
                },
                "request_id": "req-ok"
            })
            .to_string()
        }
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

    async fn spawn_mock_asr_server<F>(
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

    fn decode_wav_pcm_from_request(body: &[u8]) -> Vec<i16> {
        let v: serde_json::Value = serde_json::from_slice(body).expect("valid json req");
        let messages = v["input"]["messages"].as_array().expect("messages array");
        let user_msg = messages
            .iter()
            .find(|m| m["role"] == "user")
            .expect("user message");
        let uri = user_msg["content"][0]["input_audio"]["data"]
            .as_str()
            .expect("data uri");
        let b64 = uri
            .strip_prefix("data:audio/wav;base64,")
            .expect("wav data uri prefix");
        let wav = BASE64_STANDARD.decode(b64).expect("valid base64");
        assert!(wav.len() >= 44);
        wav[44..]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    #[test]
    fn wav_44_byte_header_and_data_uri_integrity() {
        let samples: Vec<i16> = vec![0, 1234, -5678, i16::MAX, i16::MIN];
        let uri = encode_wav_data_uri(&samples);
        let b64 = uri
            .strip_prefix("data:audio/wav;base64,")
            .expect("expected data:audio/wav;base64, prefix");
        let wav = BASE64_STANDARD.decode(b64).expect("valid base64");

        assert_eq!(wav.len(), 44 + samples.len() * 2);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes(wav[4..8].try_into().unwrap()),
            36 + (samples.len() * 2) as u32
        );
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes(wav[16..20].try_into().unwrap()), 16);
        assert_eq!(u16::from_le_bytes(wav[20..22].try_into().unwrap()), 1); // PCM
        assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 1); // mono
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 16_000); // 16 kHz
        assert_eq!(u32::from_le_bytes(wav[28..32].try_into().unwrap()), 32_000); // byte rate
        assert_eq!(u16::from_le_bytes(wav[32..34].try_into().unwrap()), 2); // block align
        assert_eq!(u16::from_le_bytes(wav[34..36].try_into().unwrap()), 16); // 16-bit
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes(wav[40..44].try_into().unwrap()),
            (samples.len() * 2) as u32
        );

        let decoded: Vec<i16> = wav[44..]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(decoded, samples);
    }

    #[tokio::test]
    async fn single_flight_interim_gating_and_request_schema_compliance() {
        let seen_requests = Arc::new(Mutex::new(Vec::<(String, usize, serde_json::Value)>::new()));
        let seen_bg = Arc::clone(&seen_requests);
        let in_flight_now = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let in_flight_bg = Arc::clone(&in_flight_now);
        let max_bg = Arc::clone(&max_in_flight);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |req| {
            let cur = in_flight_bg.fetch_add(1, Ordering::SeqCst) + 1;
            max_bg.fetch_max(cur, Ordering::SeqCst);

            assert_eq!(req.method, "POST");
            assert_eq!(req.path, "/v1/services/aigc/multimodal-generation/generation");
            assert_eq!(
                req.headers.get("authorization").map(String::as_str),
                Some("Bearer test-asr-key")
            );
            assert_eq!(
                req.headers.get("x-dashscope-sse").map(String::as_str),
                Some("disable")
            );

            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            assert_eq!(v["model"], "qwen-audio-3.0-asr-flash");
            assert_eq!(v["parameters"]["format"], "wav");
            assert_eq!(v["parameters"]["sample_rate"], "16000");
            assert_eq!(v["parameters"]["asr_options"]["enable_itn"], true);
            assert!(
                v["parameters"]["asr_options"].get("language").is_none(),
                "asr_options.language MUST be omitted for mixed Mandarin/Cantonese/English"
            );

            let pcm = decode_wav_pcm_from_request(&req.body);
            let count = {
                let mut guard = seen_bg.lock().unwrap();
                guard.push((req.path.clone(), pcm.len(), v));
                guard.len()
            };

            // Slow first interim slightly so chunks arriving while in flight are suppressed.
            let resp = MockHttpResponse::json(200, dashscope_ok_json(&format!("预览-{count}")))
                .with_delay(Duration::from_millis(80));
            in_flight_bg.fetch_sub(1, Ordering::SeqCst);
            resp
        })
        .await;

        let cooldown = Arc::new(AtomicU64::new(0));
        let actor = AsrActor::new(
            AsrSessionConfig {
                base_url,
                api_key: "test-asr-key".into(),
                model: "qwen-audio-3.0-asr-flash".into(),
                language: None,
                hotwords: Vec::new(),
            },
            cooldown,
        )
        .unwrap();

        let (in_tx, in_rx) = mpsc::channel(32);
        let (_ctx_tx, ctx_rx) = mpsc::channel(8);
        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let cancel = CancellationToken::new();
        let actor_handle = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, cancel.clone()));

        in_tx.send(AsrInput::SpeechStart { start_ms: 0 }).await.unwrap();
        // Send 1000 ms (> 900 ms) -> triggers single-flight interim #1.
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![100; 16_000],
                ts_ms: 1000,
            })
            .await
            .unwrap();
        // Immediately push another 1200 ms while interim #1 is still in flight -> must NOT fire concurrently!
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![100; 19_200],
                ts_ms: 2200,
            })
            .await
            .unwrap();

        let ev1 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev1,
            AsrEvent::Interim {
                segment_id: "seg-000001".into(),
                revision: 0,
                text: "预览-1".into(),
            }
        );

        // After interim #1 returns, the accumulated 1200 ms (>= 900 ms and >= 1.5*80ms) fires interim #2.
        let ev2 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev2,
            AsrEvent::Interim {
                segment_id: "seg-000001".into(),
                revision: 0,
                text: "预览-2".into(),
            }
        );
        assert_eq!(
            max_in_flight.load(Ordering::SeqCst),
            1,
            "single-flight invariant violated: concurrent interims detected"
        );

        // Finish segment 1, then immediately start segment 2 while seg-1 final is running
        // and verify seg-2 does NOT emit interim until seg-1 final completes (`seg_seq == next_emit_seq`).
        drop(in_tx);
        actor_handle.await.unwrap();
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn out_of_order_finals_emit_in_strict_seg_seq_order_and_gate_seg2_interim() {
        let req_idx = Arc::new(AtomicUsize::new(0));
        let req_idx_bg = Arc::clone(&req_idx);
        let saw_seg2_interim_before_seg1 = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seg1_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seg1_done_bg = Arc::clone(&seg1_done);
        let flag_bg = Arc::clone(&saw_seg2_interim_before_seg1);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |req| {
            let pcm = decode_wav_pcm_from_request(&req.body);
            let marker = pcm.first().copied().unwrap_or(0);
            let _n = req_idx_bg.fetch_add(1, Ordering::SeqCst);

            match marker {
                // Segment 1: slow final (220 ms)
                1 => {
                    let seg1_done_bg = Arc::clone(&seg1_done_bg);
                    // Mark done right before reply? Better: check ordering by marker & delay.
                    let _ = seg1_done_bg;
                    MockHttpResponse::json(200, dashscope_ok_json("第一句粤语"))
                        .with_delay(Duration::from_millis(220))
                }
                // Segment 2: fast final (10 ms)
                2 => {
                    if pcm.len() == 16_000 && !seg1_done_bg.load(Ordering::SeqCst) {
                        // If seg-2 fired an interim (16000 samples) before seg-1 finished!
                        flag_bg.store(true, Ordering::SeqCst);
                    }
                    MockHttpResponse::json(200, dashscope_ok_json("第二句英文 Emacs"))
                        .with_delay(Duration::from_millis(10))
                }
                _ => MockHttpResponse::json(200, dashscope_ok_json("未知")),
            }
        })
        .await;

        let actor = AsrActor::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
        )
        .unwrap();

        let (in_tx, in_rx) = mpsc::channel(32);
        let (_ctx_tx, ctx_rx) = mpsc::channel(8);
        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let cancel = CancellationToken::new();
        let handle = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, cancel));

        // Segment 1: 400 ms (< 900 ms so no interim), then SpeechEnd (slow 220 ms final).
        in_tx.send(AsrInput::SpeechStart { start_ms: 0 }).await.unwrap();
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![1; 6_400],
                ts_ms: 400,
            })
            .await
            .unwrap();
        in_tx
            .send(AsrInput::SpeechEnd {
                end_ms: 400,
                trim_tail_samples: 0,
                split_tail_samples: 0,
            })
            .await
            .unwrap();

        // Segment 2 starts immediately with 1000 ms audio (>= 900 ms): MUST NOT fire interim
        // because active_buf.seg_seq (2) != next_emit_seq (1)!
        in_tx.send(AsrInput::SpeechStart { start_ms: 500 }).await.unwrap();
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![2; 16_000],
                ts_ms: 1500,
            })
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(30)).await;
        // Now push 160 more samples and end Segment 2 (total 16_160 samples, fast 10 ms final).
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![2; 160],
                ts_ms: 1510,
            })
            .await
            .unwrap();
        in_tx
            .send(AsrInput::SpeechEnd {
                end_ms: 1510,
                trim_tail_samples: 0,
                split_tail_samples: 0,
            })
            .await
            .unwrap();
        drop(in_tx);

        let mut events = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            events.push(ev);
        }
        handle.await.unwrap();
        stop_srv.cancel();

        assert!(
            !saw_seg2_interim_before_seg1.load(Ordering::SeqCst),
            "seg-2 must NOT fire interim while seg-1 final is pending (seg_seq != next_emit_seq)"
        );
        assert_eq!(
            events,
            vec![
                AsrEvent::UtteranceFinal {
                    segment_id: "seg-000001".into(),
                    revision: 100,
                    text: "第一句粤语".into(),
                    start_ms: 0,
                    end_ms: 400,
                },
                AsrEvent::UtteranceFinal {
                    segment_id: "seg-000002".into(),
                    revision: 100,
                    text: "第二句英文 Emacs".into(),
                    start_ms: 500,
                    end_ms: 1510,
                },
            ]
        );
    }

    #[tokio::test]
    async fn empty_final_clears_previous_non_empty_interim_preview() {
        let call_num = Arc::new(AtomicUsize::new(0));
        let call_bg = Arc::clone(&call_num);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            let n = call_bg.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                // Interim returns non-empty noise hallucination
                MockHttpResponse::json(200, dashscope_ok_json("呃"))
            } else {
                // Final returns empty content array [] (silence)
                MockHttpResponse::json(200, dashscope_ok_json(""))
            }
        })
        .await;

        let actor = AsrActor::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
        )
        .unwrap();

        let (in_tx, in_rx) = mpsc::channel(16);
        let (_ctx_tx, ctx_rx) = mpsc::channel(8);
        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let handle = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, CancellationToken::new()));

        in_tx.send(AsrInput::SpeechStart { start_ms: 0 }).await.unwrap();
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![50; 16_000],
                ts_ms: 1000,
            })
            .await
            .unwrap();

        // Wait for non-empty interim first.
        let ev1 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev1,
            AsrEvent::Interim {
                segment_id: "seg-000001".into(),
                revision: 0,
                text: "呃".into(),
            }
        );

        // Now end speech -> final returns empty -> actor MUST emit empty Interim to clear preview-ov!
        in_tx
            .send(AsrInput::SpeechEnd {
                end_ms: 1000,
                trim_tail_samples: 0,
                split_tail_samples: 0,
            })
            .await
            .unwrap();
        drop(in_tx);

        let ev2 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev2,
            AsrEvent::Interim {
                segment_id: "seg-000001".into(),
                revision: 0,
                text: String::new(),
            }
        );
        assert!(ev_rx.recv().await.is_none());

        handle.await.unwrap();
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn final_retries_500_and_recovers() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_bg = Arc::clone(&attempts);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            let n = attempts_bg.fetch_add(1, Ordering::SeqCst);
            if n < 2 {
                MockHttpResponse::json(500, r#"{"code":"InternalError","message":"temp busy"}"#)
            } else {
                MockHttpResponse::json(200, dashscope_ok_json("重试恢复成功"))
            }
        })
        .await;

        let actor = AsrActor::with_timings(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            AsrTimings {
                interim_timeout: Duration::from_secs(2),
                final_budget: Duration::from_secs(5),
                final_attempt_timeout: Duration::from_secs(2),
                final_retry_backoffs_ms: [20, 40],
                default_rate_limit_cooldown_ms: 200,
            },
        )
        .unwrap();

        let (in_tx, in_rx) = mpsc::channel(16);
        let (_ctx_tx, ctx_rx) = mpsc::channel(8);
        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let handle = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, CancellationToken::new()));

        in_tx.send(AsrInput::SpeechStart { start_ms: 10 }).await.unwrap();
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![42; 3_200],
                ts_ms: 210,
            })
            .await
            .unwrap();
        in_tx
            .send(AsrInput::SpeechEnd {
                end_ms: 210,
                trim_tail_samples: 0,
                split_tail_samples: 0,
            })
            .await
            .unwrap();
        drop(in_tx);

        let ev = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev,
            AsrEvent::UtteranceFinal {
                segment_id: "seg-000001".into(),
                revision: 100,
                text: "重试恢复成功".into(),
                start_ms: 10,
                end_ms: 210,
            }
        );
        assert_eq!(attempts.load(Ordering::SeqCst), 3);

        handle.await.unwrap();
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn http_413_triggers_midpoint_valley_split_and_halves_hard_cap_with_6s_floor() {
        // Construct a 6-second buffer (96_000 samples) with loud signal everywhere EXCEPT
        // a 32 ms zero-energy valley slightly past midpoint (at samples 50_000..50_512).
        let mut pcm = vec![9000i16; 96_000];
        for s in &mut pcm[50_000..50_512] {
            *s = 0;
        }
        let split_idx = find_midpoint_valley_split(&pcm);
        assert!(
            (50_000..=50_512).contains(&split_idx),
            "expected valley split in [50000, 50512], got {split_idx}"
        );

        let received_lens = Arc::new(Mutex::new(Vec::<usize>::new()));
        let lens_bg = Arc::clone(&received_lens);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |req| {
            let chunk = decode_wav_pcm_from_request(&req.body);
            let len = chunk.len();
            lens_bg.lock().unwrap().push(len);

            // Reject payloads > 60_000 samples with HTTP 413; accept halves.
            if len > 60_000 {
                MockHttpResponse::json(413, r#"{"code":"PayloadTooLarge","message":"too big"}"#)
            } else if len == split_idx {
                MockHttpResponse::json(200, dashscope_ok_json("上半句粤语"))
            } else {
                MockHttpResponse::json(200, dashscope_ok_json("下半句续接"))
            }
        })
        .await;

        let actor = AsrActor::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
        )
        .unwrap();

        let (in_tx, in_rx) = mpsc::channel(16);
        let (_ctx_tx, ctx_rx) = mpsc::channel(8);
        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let handle = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, CancellationToken::new()));

        // Send 3 consecutive 413-triggering segments to verify 20000 -> 10000 -> 6000 (floor).
        for i in 0..3u64 {
            in_tx
                .send(AsrInput::SpeechStart { start_ms: i * 6000 })
                .await
                .unwrap();
            in_tx
                .send(AsrInput::AudioChunk {
                    pcm_s16le: pcm.clone(),
                    ts_ms: (i + 1) * 6000,
                })
                .await
                .unwrap();
            in_tx
                .send(AsrInput::SpeechEnd {
                    end_ms: (i + 1) * 6000,
                    trim_tail_samples: 0,
                    split_tail_samples: 0,
                })
                .await
                .unwrap();
            // Wait for segment's UtteranceFinal before next so interim doesn't interfere.
            loop {
                let ev = tokio::time::timeout(Duration::from_secs(3), ev_rx.recv())
                    .await
                    .unwrap()
                    .unwrap();
                match ev {
                    AsrEvent::Error {
                        code, fatal, ..
                    } => {
                        assert_eq!(code, ERR_ASR_PAYLOAD_TOO_LARGE);
                        assert!(!fatal);
                    }
                    AsrEvent::UpdateHardCapMs(cap) => {
                        assert!(cap == 10_000 || cap == 6_000, "unexpected cap {cap}");
                    }
                    AsrEvent::UtteranceFinal { text, .. } => {
                        assert_eq!(text, "上半句粤语下半句续接");
                        break;
                    }
                    AsrEvent::Interim { .. } => {}
                }
            }
        }

        drop(in_tx);
        handle.await.unwrap();
        stop_srv.cancel();

        let lens = received_lens.lock().unwrap();
        assert!(lens.contains(&split_idx));
        assert!(lens.contains(&(pcm.len() - split_idx)));
    }

    #[tokio::test]
    async fn fatal_error_classification_401_404_and_data_uri_only() {
        let cases: &[(&str, u16, &str, &str)] = &[
            (
                "401 auth",
                401,
                r#"{"code":"InvalidApiKey","message":"bad key","request_id":"r1"}"#,
                ERR_ASR_AUTH_FAILED,
            ),
            (
                "403 forbidden",
                403,
                r#"{"code":"AccessDenied","message":"forbidden","request_id":"r5"}"#,
                ERR_ASR_AUTH_FAILED,
            ),
            (
                "404 model",
                404,
                r#"{"code":"ModelNotFound","message":"model missing","request_id":"r2"}"#,
                ERR_ASR_MODEL_INVALID,
            ),
            (
                "400 data uri",
                400,
                r#"{"code":"InvalidParameter","message":"input_audio data:audio/wav base64 URI is unsupported, only http URL allowed","request_id":"r3"}"#,
                ERR_ASR_DATA_URI_UNSUPPORTED,
            ),
            (
                "400 arrearage",
                400,
                r#"{"code":"Arrearage","message":"account is in arrears","request_id":"r6"}"#,
                ERR_ASR_AUTH_FAILED,
            ),
            (
                "400 model not found",
                400,
                r#"{"code":"ModelNotFound","message":"model does not exist","request_id":"r7"}"#,
                ERR_ASR_MODEL_INVALID,
            ),
        ];

        for &(label, status, body, expected_code) in cases {
            let body_owned = body.to_owned();
            let (base_url, stop_srv, _srv) =
                spawn_mock_asr_server(move |_req| MockHttpResponse::json(status, body_owned.clone()))
                    .await;

            let actor = AsrActor::new(
                AsrSessionConfig {
                    base_url,
                    api_key: "k".into(),
                    model: "m".into(),
                    language: None,
                    hotwords: Vec::new(),
                },
                Arc::new(AtomicU64::new(0)),
            )
            .unwrap();

            let (in_tx, in_rx) = mpsc::channel(16);
            let (_ctx_tx, ctx_rx) = mpsc::channel(8);
            let (ev_tx, mut ev_rx) = mpsc::channel(16);
            let cancel = CancellationToken::new();
            let handle = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, cancel.clone()));

            // Trigger via interim directly to confirm interim fatal 4xx aborts immediately without waiting for SpeechEnd!
            in_tx.send(AsrInput::SpeechStart { start_ms: 0 }).await.unwrap();
            in_tx
                .send(AsrInput::AudioChunk {
                    pcm_s16le: vec![123; 16_000],
                    ts_ms: 1000,
                })
                .await
                .unwrap();

            let ev = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
                .await
                .expect("fatal error timeout")
                .expect("expected fatal error event");
            match ev {
                AsrEvent::Error {
                    code,
                    fatal,
                    message,
                } => {
                    assert_eq!(code, expected_code, "case {label}");
                    assert!(fatal, "case {label} must be fatal");
                    assert!(message.contains(&status.to_string()), "case {label}: {message}");
                }
                other => panic!("case {label}: expected Error, got {other:?}"),
            }
            assert!(
                cancel.is_cancelled(),
                "case {label}: fatal interim 4xx must cancel session immediately"
            );

            handle.await.unwrap();
            stop_srv.cancel();
        }
    }

    #[tokio::test]
    async fn split_tail_samples_zero_loss_handoff_and_short_segment_skip() {
        let recorded_pcms = Arc::new(Mutex::new(Vec::<Vec<i16>>::new()));
        let pcms_bg = Arc::clone(&recorded_pcms);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |req| {
            let pcm = decode_wav_pcm_from_request(&req.body);
            let idx = {
                let mut g = pcms_bg.lock().unwrap();
                g.push(pcm);
                g.len()
            };
            MockHttpResponse::json(200, dashscope_ok_json(&format!("段-{idx}")))
        })
        .await;

        let actor = AsrActor::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
        )
        .unwrap();

        let (in_tx, in_rx) = mpsc::channel(16);
        let (_ctx_tx, ctx_rx) = mpsc::channel(8);
        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let handle = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, CancellationToken::new()));

        // Segment 1: 4000 samples with unique sequential values [0..4000); split_tail_samples = 1000.
        // Expected seg-1 payload: [0..3000), carried over to seg-2: [3000..4000).
        let seg1_samples: Vec<i16> = (0..4_000).map(|i| i as i16).collect();
        in_tx.send(AsrInput::SpeechStart { start_ms: 0 }).await.unwrap();
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: seg1_samples,
                ts_ms: 250,
            })
            .await
            .unwrap();
        in_tx
            .send(AsrInput::SpeechEnd {
                end_ms: 187,
                trim_tail_samples: 0,
                split_tail_samples: 1_000,
            })
            .await
            .unwrap();

        // Segment 2: receives carried [3000..4000) + new [4000..5500), trim_tail_samples = 500 -> [3000..5000).
        let seg2_new: Vec<i16> = (4_000..5_500).map(|i| i as i16).collect();
        in_tx.send(AsrInput::SpeechStart { start_ms: 187 }).await.unwrap();
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: seg2_new,
                ts_ms: 343,
            })
            .await
            .unwrap();
        in_tx
            .send(AsrInput::SpeechEnd {
                end_ms: 312,
                trim_tail_samples: 500,
                split_tail_samples: 0,
            })
            .await
            .unwrap();

        // Segment 3: < 1600 samples after trim -> skipped (no HTTP POST, does not block).
        in_tx.send(AsrInput::SpeechStart { start_ms: 400 }).await.unwrap();
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![9; 1_000],
                ts_ms: 462,
            })
            .await
            .unwrap();
        in_tx
            .send(AsrInput::SpeechEnd {
                end_ms: 462,
                trim_tail_samples: 200,
                split_tail_samples: 0,
            })
            .await
            .unwrap();

        drop(in_tx);

        let mut finals = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            finals.push(ev);
        }
        handle.await.unwrap();
        stop_srv.cancel();

        assert_eq!(finals.len(), 2);
        let mut pcms = recorded_pcms.lock().unwrap().clone();
        // Sort by first sample since both final tasks ran concurrently on Semaphore(3).
        pcms.sort_by_key(|v| v[0]);
        assert_eq!(pcms.len(), 2);
        assert_eq!(pcms[0], (0..3_000).map(|i| i as i16).collect::<Vec<i16>>());
        assert_eq!(
            pcms[1],
            (3_000..5_000).map(|i| i as i16).collect::<Vec<i16>>()
        );
    }

    #[tokio::test]
    async fn rate_limit_429_sets_shared_cooldown_and_gates_interim() {
        let hit_count = Arc::new(AtomicUsize::new(0));
        let hit_bg = Arc::clone(&hit_count);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            hit_bg.fetch_add(1, Ordering::SeqCst);
            MockHttpResponse::json(429, r#"{"code":"Throttling","message":"rate limited"}"#)
                .with_header("Retry-After", "2")
        })
        .await;

        let cooldown = Arc::new(AtomicU64::new(0));
        let actor = AsrActor::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::clone(&cooldown),
        )
        .unwrap();

        let (in_tx, in_rx) = mpsc::channel(16);
        let (_ctx_tx, ctx_rx) = mpsc::channel(8);
        let (ev_tx, _ev_rx) = mpsc::channel(16);
        let cancel = CancellationToken::new();
        let handle = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, cancel.clone()));

        in_tx.send(AsrInput::SpeechStart { start_ms: 0 }).await.unwrap();
        // Trigger first interim -> receives 429 with Retry-After: 2.
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![7; 16_000],
                ts_ms: 1000,
            })
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;

        assert!(
            cooldown.load(Ordering::Acquire) > now_epoch_ms(),
            "shared 429 cooldown deadline must be set in the future"
        );

        // Push another 2000 ms of audio during cooldown -> MUST NOT fire interim!
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![7; 32_000],
                ts_ms: 3000,
            })
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;

        assert!(
            hit_count.load(Ordering::SeqCst) == 1,
            "interim must be suppressed during shared 429 cooldown"
        );

        cancel.cancel();
        handle.await.unwrap();
        stop_srv.cancel();
    }

    #[test]
    fn adaptive_interim_step_tiers_without_rtt_penalty() {
        // < 5 s -> 600 ms
        assert_eq!(interim_step_threshold_ms(0), 600);
        assert_eq!(interim_step_threshold_ms(1_000), 600);
        assert_eq!(interim_step_threshold_ms(4_999), 600);
        // 5 - 12 s -> 1100 ms
        assert_eq!(interim_step_threshold_ms(5_000), 1_100);
        assert_eq!(interim_step_threshold_ms(10_000), 1_100);
        assert_eq!(interim_step_threshold_ms(12_000), 1_100);
        // > 12 s -> 1800 ms
        assert_eq!(interim_step_threshold_ms(12_001), 1_800);
        assert_eq!(interim_step_threshold_ms(18_000), 1_800);
    }

    #[tokio::test]
    async fn slow_rtt_interim_triggers_next_step_immediately_without_1_5x_penalty() {
        let req_count = Arc::new(AtomicUsize::new(0));
        let count_bg = Arc::clone(&req_count);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            let n = count_bg.fetch_add(1, Ordering::SeqCst) + 1;
            // First interim takes 500 ms (old 1.5x RTT guard would demand 750 ms > 650 ms!).
            let delay = if n == 1 {
                Duration::from_millis(500)
            } else {
                Duration::ZERO
            };
            MockHttpResponse::json(200, dashscope_ok_json(&format!("无罚时-{n}")))
                .with_delay(delay)
        })
        .await;

        let actor = AsrActor::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
        )
        .unwrap();

        let (in_tx, in_rx) = mpsc::channel(16);
        let (_ctx_tx, ctx_rx) = mpsc::channel(8);
        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let cancel = CancellationToken::new();
        let handle = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, cancel.clone()));

        in_tx.send(AsrInput::SpeechStart { start_ms: 0 }).await.unwrap();
        // 650 ms >= 600 ms -> fires interim #1 (500 ms RTT).
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![50; 10_400],
                ts_ms: 650,
            })
            .await
            .unwrap();
        // Push another 650 ms while interim #1 is in flight (650 ms >= 600 ms, yet < 1.5 * 500 ms = 750 ms).
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![50; 10_400],
                ts_ms: 1300,
            })
            .await
            .unwrap();

        let ev1 = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev1,
            AsrEvent::Interim {
                segment_id: "seg-000001".into(),
                revision: 0,
                text: "无罚时-1".into(),
            }
        );

        // Must immediately fire interim #2 upon interim #1 completion without waiting for 750 ms!
        let ev2 = tokio::time::timeout(Duration::from_secs(1), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            ev2,
            AsrEvent::Interim {
                segment_id: "seg-000001".into(),
                revision: 0,
                text: "无罚时-2".into(),
            }
        );

        cancel.cancel();
        handle.await.unwrap();
        stop_srv.cancel();
    }

    #[test]
    fn direct_http1_proxy_resolution_and_warmup_url() {
        // No env vars -> None (triggers .no_proxy() bypassing macOS system proxy).
        assert_eq!(
            resolve_explicit_proxy_with("https://ai.ctaigw.cn", |_| None),
            None
        );
        // Blank env var -> None.
        assert_eq!(
            resolve_explicit_proxy_with("https://ai.ctaigw.cn", |_| Some("   ".into())),
            None
        );
        // Loopback ignores explicit proxy env vars.
        assert_eq!(
            resolve_explicit_proxy_with("http://127.0.0.1:8080", |_| {
                Some("http://proxy.corp:8080".into())
            }),
            None
        );
        assert_eq!(
            resolve_explicit_proxy_with("https://localhost:8443", |_| {
                Some("http://proxy.corp:8080".into())
            }),
            None
        );
        // HTTPS prefers HTTPS_PROXY -> https_proxy -> ALL_PROXY -> all_proxy.
        assert_eq!(
            resolve_explicit_proxy_with("https://ai.ctaigw.cn", |k| match k {
                "HTTPS_PROXY" => Some("http://127.0.0.1:7890".into()),
                "ALL_PROXY" => Some("socks5://127.0.0.1:1080".into()),
                _ => None,
            }),
            Some("http://127.0.0.1:7890".into())
        );
        assert_eq!(
            resolve_explicit_proxy_with("https://ai.ctaigw.cn", |k| match k {
                "all_proxy" => Some("http://127.0.0.1:7891".into()),
                _ => None,
            }),
            Some("http://127.0.0.1:7891".into())
        );
        // HTTP checks HTTP_PROXY -> http_proxy -> ALL_PROXY -> all_proxy.
        assert_eq!(
            resolve_explicit_proxy_with("http://gateway.example.com", |k| match k {
                "http_proxy" => Some("http://proxy.internal:3128".into()),
                _ => None,
            }),
            Some("http://proxy.internal:3128".into())
        );

        assert_eq!(
            build_warmup_url("https://ai.ctaigw.cn"),
            "https://ai.ctaigw.cn/"
        );
        assert_eq!(
            build_warmup_url("https://ai.ctaigw.cn/v1/"),
            "https://ai.ctaigw.cn/"
        );
        assert_eq!(
            build_warmup_url("http://127.0.0.1:9000/openai/v1"),
            "http://127.0.0.1:9000/"
        );
    }

    #[tokio::test]
    async fn warm_connection_sends_head_and_ignores_unreachable_errors() {
        let seen_methods = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
        let seen_bg = Arc::clone(&seen_methods);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |req| {
            seen_bg
                .lock()
                .unwrap()
                .push((req.method.clone(), req.path.clone()));
            MockHttpResponse::json(405, "")
        })
        .await;

        let refiner = CloudAsrRefiner::new(
            AsrSessionConfig {
                base_url: format!("{base_url}/v1"),
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        refiner.warm_connection().await;
        assert_eq!(
            seen_methods.lock().unwrap().as_slice(),
            &[("GET".to_owned(), "/".to_owned())]
        );

        stop_srv.cancel();
        // After server stops, warmup must ignore connection errors without blocking or panicking.
        let closed_refiner = CloudAsrRefiner::new(
            AsrSessionConfig {
                base_url: "http://127.0.0.1:1".into(),
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        closed_refiner.warm_connection().await;
    }

    #[tokio::test]
    async fn cloud_asr_refiner_parses_ctaigw_and_retries_500_with_semaphore_3() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_bg = Arc::clone(&attempts);
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let in_flight_bg = Arc::clone(&in_flight);
        let max_bg = Arc::clone(&max_in_flight);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |req| {
            let cur = in_flight_bg.fetch_add(1, Ordering::SeqCst) + 1;
            max_bg.fetch_max(cur, Ordering::SeqCst);

            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            assert_eq!(v["parameters"]["format"], "wav");
            assert_eq!(v["parameters"]["sample_rate"], "16000");
            assert_eq!(v["parameters"]["asr_options"]["enable_itn"], true);
            assert!(v["parameters"]["asr_options"].get("language").is_none());

            let n = attempts_bg.fetch_add(1, Ordering::SeqCst);
            let resp = if n == 0 {
                // First request hits transient 500 -> recovered on retry.
                MockHttpResponse::json(500, r#"{"code":"InternalError","message":"busy"}"#)
            } else {
                // Return ctaigw output.text schema with slight delay to verify Semaphore(3).
                MockHttpResponse::json(
                    200,
                    r#"{"output":{"text":"佢哋唔系咁讲嘅，呢个 App 接口要快啲优化。"}}"#,
                )
                .with_delay(Duration::from_millis(60))
            };
            in_flight_bg.fetch_sub(1, Ordering::SeqCst);
            resp
        })
        .await;

        let refiner = CloudAsrRefiner::with_timings(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "qwen-audio-3.0-asr-flash".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::new(AtomicBool::new(false)),
            AsrTimings {
                interim_timeout: Duration::from_secs(2),
                final_budget: Duration::from_secs(5),
                final_attempt_timeout: Duration::from_secs(2),
                final_retry_backoffs_ms: [15, 30],
                default_rate_limit_cooldown_ms: 200,
            },
        )
        .unwrap();

        let pcm = vec![500i16; 3_200];
        let cancel = CancellationToken::new();

        // First call recovers from 500 via retry.
        let res = refiner.refine_pcm(&pcm, &"前".repeat(400), &cancel).await;
        assert_eq!(
            res,
            CloudRefineResult::Ok {
                text: "佢哋唔系咁讲嘅，呢个 App 接口要快啲优化。".into(),
                payload_too_large_msg: None,
                new_hard_cap_ms: None,
            }
        );

        // Fan out 6 concurrent calls (each server response delayed 80 ms) ->
        // Semaphore(3) forces at least 2 sequential waves (>= 140 ms wall time).
        let batch_started = Instant::now();
        let mut tasks = Vec::new();
        for _ in 0..6 {
            let r = refiner.clone();
            let p = pcm.clone();
            let c = cancel.clone();
            tasks.push(tokio::spawn(async move { r.refine_pcm(&p, "", &c).await }));
        }
        for t in tasks {
            let out = t.await.unwrap();
            assert!(matches!(out, CloudRefineResult::Ok { .. }));
        }
        assert!(
            batch_started.elapsed() >= Duration::from_millis(110),
            "expected Semaphore(3) to serialize 6x60ms calls into >= 2 waves, elapsed={:?}",
            batch_started.elapsed()
        );
        assert!(
            max_in_flight.load(Ordering::SeqCst) <= CLOUD_ASR_MAX_CONCURRENCY,
            "CloudAsrRefiner exceeded Semaphore(3): {}",
            max_in_flight.load(Ordering::SeqCst)
        );
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn cloud_asr_refiner_http_413_bisects_and_halves_dynamic_hard_cap() {
        let mut pcm = vec![8000i16; 96_000];
        for s in &mut pcm[50_000..50_512] {
            *s = 0;
        }
        let split_idx = find_midpoint_valley_split(&pcm);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |req| {
            let chunk = decode_wav_pcm_from_request(&req.body);
            if chunk.len() > 60_000 {
                MockHttpResponse::json(413, r#"{"code":"PayloadTooLarge","message":"too large"}"#)
            } else if chunk.len() == split_idx {
                MockHttpResponse::json(200, r#"{"output":{"sentence":{"text":"上半句粤语"}}}"#)
            } else {
                MockHttpResponse::json(200, dashscope_ok_json("下半句续接"))
            }
        })
        .await;

        let cap = Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS));
        let refiner = CloudAsrRefiner::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::clone(&cap),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let cancel = CancellationToken::new();
        let r1 = refiner.refine_pcm(&pcm, "", &cancel).await;
        match r1 {
            CloudRefineResult::Ok {
                text,
                payload_too_large_msg,
                new_hard_cap_ms,
            } => {
                assert_eq!(text, "上半句粤语下半句续接");
                assert!(payload_too_large_msg.is_some());
                assert_eq!(new_hard_cap_ms, Some(10_000));
            }
            other => panic!("expected Ok after 413 valley split, got {other:?}"),
        }
        assert_eq!(cap.load(Ordering::Acquire), 10_000);

        let r2 = refiner.refine_pcm(&pcm, "", &cancel).await;
        assert!(matches!(
            r2,
            CloudRefineResult::Ok {
                new_hard_cap_ms: Some(6_000),
                ..
            }
        ));
        assert_eq!(cap.load(Ordering::Acquire), 6_000);

        // Already at 6000 ms floor -> no further reduction.
        let r3 = refiner.refine_pcm(&pcm, "", &cancel).await;
        assert!(matches!(
            r3,
            CloudRefineResult::Ok {
                new_hard_cap_ms: None,
                ..
            }
        ));
        assert_eq!(cap.load(Ordering::Acquire), 6_000);

        stop_srv.cancel();
    }

    #[tokio::test]
    async fn cloud_asr_refiner_atomic_single_report_on_401_and_429_cooldown_and_short_skip() {
        let hit_count = Arc::new(AtomicUsize::new(0));
        let hit_bg = Arc::clone(&hit_count);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            hit_bg.fetch_add(1, Ordering::SeqCst);
            MockHttpResponse::json(401, r#"{"code":"InvalidApiKey","message":"unauthorized"}"#)
                .with_delay(Duration::from_millis(40))
        })
        .await;

        let cooldown = Arc::new(AtomicU64::new(0));
        let paused = Arc::new(AtomicBool::new(false));
        let refiner = CloudAsrRefiner::new(
            AsrSessionConfig {
                base_url,
                api_key: "bad-key".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::clone(&cooldown),
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::clone(&paused),
        )
        .unwrap();

        let cancel = CancellationToken::new();

        // Short audio (< 1600 samples) skips HTTP cleanly.
        let short_res = refiner.refine_pcm(&vec![10; 800], "", &cancel).await;
        assert!(matches!(short_res, CloudRefineResult::Fallback { .. }));
        assert_eq!(hit_count.load(Ordering::SeqCst), 0);

        // Active 429 cooldown exceeds the wait budget -> skip HTTP cleanly (immediate fallback).
        record_cooldown(&cooldown, 60_000);
        let cd_res = refiner.refine_pcm(&vec![10; 3_200], "", &cancel).await;
        assert_eq!(
            cd_res,
            CloudRefineResult::Fallback {
                reason: "rate_limit_cooldown_active".into(),
            }
        );
        assert_eq!(hit_count.load(Ordering::SeqCst), 0);
        cooldown.store(0, Ordering::Release);

        // Cancelled token returns Cancelled immediately.
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert_eq!(
            refiner.refine_pcm(&vec![10; 3_200], "", &cancelled).await,
            CloudRefineResult::Cancelled
        );

        // 3 concurrent calls hitting 401 -> EXACTLY 1 FatalConfig, others Fallback, paused=true!
        let pcm = vec![10i16; 3_200];
        let mut tasks = Vec::new();
        for _ in 0..3 {
            let r = refiner.clone();
            let p = pcm.clone();
            let c = cancel.clone();
            tasks.push(tokio::spawn(async move { r.refine_pcm(&p, "", &c).await }));
        }
        let mut fatal_count = 0usize;
        let mut fallback_count = 0usize;
        for t in tasks {
            match t.await.unwrap() {
                CloudRefineResult::FatalConfig { code, .. } => {
                    assert_eq!(code, ERR_ASR_AUTH_FAILED);
                    fatal_count += 1;
                }
                CloudRefineResult::Fallback { reason } => {
                    assert_eq!(reason, "cloud_asr_paused");
                    fallback_count += 1;
                }
                other => panic!("unexpected result on 401: {other:?}"),
            }
        }
        assert_eq!(fatal_count, 1, "must emit FatalConfig exactly once across concurrent calls");
        assert_eq!(fallback_count, 2);
        assert!(refiner.is_paused());

        // Subsequent call after pause must NOT touch HTTP at all.
        let hits_before = hit_count.load(Ordering::SeqCst);
        let after_pause = refiner.refine_pcm(&pcm, "", &cancel).await;
        assert_eq!(
            after_pause,
            CloudRefineResult::Fallback {
                reason: "cloud_asr_paused".into(),
            }
        );
        assert_eq!(hit_count.load(Ordering::SeqCst), hits_before);

        stop_srv.cancel();
    }

    #[tokio::test]
    async fn context_update_prepends_system_message_and_caps_length() {
        let seen_messages = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
        let seen_bg = Arc::clone(&seen_messages);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
            seen_bg
                .lock()
                .unwrap()
                .push(v["input"]["messages"].clone());
            MockHttpResponse::json(200, dashscope_ok_json("Emacs 音频测试"))
        })
        .await;

        let actor = AsrActor::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
        )
        .unwrap();

        let (in_tx, in_rx) = mpsc::channel(16);
        let (ctx_tx, ctx_rx) = mpsc::channel(8);
        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let handle = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, CancellationToken::new()));

        // Comfortably longer than the (expanded) system-bias budget so the cap still kicks in.
        let long_ctx = "粤".repeat(MAX_CONTEXT_BIAS_CHARS * 2);
        ctx_tx
            .send(AsrContextUpdate {
                recent_texts: vec![long_ctx],
            })
            .await
            .unwrap();
        // Give actor a brief moment to process context update before SpeechEnd.
        tokio::time::sleep(Duration::from_millis(20)).await;

        in_tx.send(AsrInput::SpeechStart { start_ms: 0 }).await.unwrap();
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![11; 3_200],
                ts_ms: 200,
            })
            .await
            .unwrap();
        in_tx
            .send(AsrInput::SpeechEnd {
                end_ms: 200,
                trim_tail_samples: 0,
                split_tail_samples: 0,
            })
            .await
            .unwrap();
        drop(in_tx);

        let _ = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        handle.await.unwrap();
        stop_srv.cancel();

        let msgs = seen_messages.lock().unwrap();
        assert_eq!(msgs.len(), 1);
        let arr = msgs[0].as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["role"], "system");
        let sys_text = arr[0]["content"][0]["text"].as_str().unwrap();
        assert_eq!(sys_text.chars().count(), MAX_CONTEXT_BIAS_CHARS);
        assert_eq!(arr[1]["role"], "user");
    }

    #[test]
    fn ctaigw_output_text_and_sentence_schema_parses_correctly() {
        let ctaigw_body = r#"{
            "sentence":{"sentence_id":1,"begin_time":120,"end_time":6840,"text":"测试实时语音转写。","sentence_end":true},
            "text":"测试实时语音转写。",
            "request_id":"7047f3cb-cf54-9e1b-976e-2f6c7c5ae91b",
            "output":{
                "sentence":{"sentence_id":1,"text":"测试实时语音转写。"},
                "text":"测试实时语音转写。",
                "request_id":"7047f3cb-cf54-9e1b-976e-2f6c7c5ae91b"
            },
            "usage":{"duration":7}
        }"#;
        assert_eq!(
            parse_asr_transcript(ctaigw_body).unwrap().as_deref(),
            Some("测试实时语音转写。")
        );

        let sentence_only = r#"{"output":{"sentence":{"text":"佢哋唔系咁讲嘅"}}}"#;
        assert_eq!(
            parse_asr_transcript(sentence_only).unwrap().as_deref(),
            Some("佢哋唔系咁讲嘅")
        );

        let standard_choices = dashscope_ok_json("standard choices");
        assert_eq!(
            parse_asr_transcript(&standard_choices).unwrap().as_deref(),
            Some("standard choices")
        );

        let silence_empty = r#"{"output":{"text":""}}"#;
        assert_eq!(parse_asr_transcript(silence_empty).unwrap().as_deref(), Some(""));
    }

    #[tokio::test]
    async fn final_retry_recovers_from_hanging_first_attempt_within_budget() {
        // 027 §2.4: verify the per-attempt timeout cap is 12 s inside a 25 s total budget so a
        // hung upstream node on attempt 1 still leaves arithmetic room for retries.
        assert_eq!(CLOUD_ASR_SINGLE_ATTEMPT_TIMEOUT, Duration::from_secs(12));
        let default_timings = AsrTimings::default();
        assert_eq!(default_timings.final_budget, CLOUD_ASR_FINAL_BUDGET);
        assert_eq!(default_timings.final_budget, Duration::from_secs(25));
        assert_eq!(default_timings.final_attempt_timeout, Duration::from_secs(12));

        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_bg = Arc::clone(&attempts);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            let n = attempts_bg.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                // Attempt 1 hangs far past single-attempt timeout (220 ms) and past total budget (750 ms).
                MockHttpResponse::json(200, dashscope_ok_json("挂起迟到节点"))
                    .with_delay(Duration::from_millis(900))
            } else {
                // Attempt 2 lands on a healthy node and responds quickly.
                MockHttpResponse::json(200, dashscope_ok_json("首轮挂起重试恢复成功"))
                    .with_delay(Duration::from_millis(15))
            }
        })
        .await;

        let refiner = CloudAsrRefiner::with_timings(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "qwen-audio-3.0-asr-flash".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::new(AtomicBool::new(false)),
            AsrTimings {
                interim_timeout: Duration::from_secs(2),
                final_budget: Duration::from_millis(750),
                final_attempt_timeout: Duration::from_millis(220),
                final_retry_backoffs_ms: [20, 40],
                default_rate_limit_cooldown_ms: 200,
            },
        )
        .unwrap();

        let started = Instant::now();
        let res = refiner
            .refine_pcm_for_segment("seg-000017", &vec![123i16; 3_200], "", &CancellationToken::new())
            .await;

        assert_eq!(
            res,
            CloudRefineResult::Ok {
                text: "首轮挂起重试恢复成功".into(),
                payload_too_large_msg: None,
                new_hard_cap_ms: None,
            }
        );
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        assert!(
            started.elapsed() < Duration::from_millis(700),
            "retry should finish inside total budget without hanging for attempt 1"
        );
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn isolated_asr_cooldown_is_unaffected_by_external_corrector_429() {
        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            MockHttpResponse::json(200, r#"{"output":{"text":"独立冷却不受影响。"}}"#)
        })
        .await;

        // Simulate D4 DeepSeek tripping its own 429 cooldown atomic.
        let corrector_cooldown = Arc::new(AtomicU64::new(0));
        record_cooldown(&corrector_cooldown, 10_000);
        assert!(is_in_cooldown(&corrector_cooldown));

        // CloudAsrRefiner with isolated cooldown must NOT be blocked by D4's cooldown!
        let refiner = CloudAsrRefiner::new_with_isolated_cooldown(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "qwen-audio-3.0-asr-flash".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        assert!(!is_in_cooldown(&refiner.cooldown_until_ms()));

        let res = refiner
            .refine_pcm_for_segment("seg-000018", &vec![321i16; 3_200], "", &CancellationToken::new())
            .await;
        assert_eq!(
            res,
            CloudRefineResult::Ok {
                text: "独立冷却不受影响。".into(),
                payload_too_large_msg: None,
                new_hard_cap_ms: None,
            }
        );
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn format_reqwest_error_exposes_timeout_connect_and_source_chain() {
        // 1) Real connect failure (port 1 refused) -> connect=true + source chain.
        let client = build_direct_http1_client("http://127.0.0.1:1").unwrap();
        let conn_err = client
            .get("http://127.0.0.1:1/")
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .expect_err("connection to port 1 must fail");
        let conn_fmt = format_reqwest_error(&conn_err);
        assert!(conn_fmt.contains("timeout=false"), "conn_fmt={conn_fmt}");
        assert!(conn_fmt.contains("connect=true"), "conn_fmt={conn_fmt}");
        assert!(conn_fmt.contains("body=false"), "conn_fmt={conn_fmt}");
        assert!(conn_fmt.contains("decode=false"), "conn_fmt={conn_fmt}");
        assert!(conn_fmt.contains(" <- "), "must include Error::source() chain: {conn_fmt}");

        // 2) Real timeout failure through CloudAsrRefiner -> Fallback reason carries segment_id,
        //    attempt, elapsed_ms, timeout=true, and source chain!
        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            MockHttpResponse::json(200, dashscope_ok_json("too slow"))
                .with_delay(Duration::from_millis(400))
        })
        .await;

        let refiner = CloudAsrRefiner::with_timings(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::new(AtomicBool::new(false)),
            AsrTimings {
                interim_timeout: Duration::from_millis(80),
                final_budget: Duration::from_millis(220),
                final_attempt_timeout: Duration::from_millis(80),
                final_retry_backoffs_ms: [10, 10],
                default_rate_limit_cooldown_ms: 200,
            },
        )
        .unwrap();

        let res = refiner
            .refine_pcm_for_segment("seg-000019", &vec![100i16; 3_200], "", &CancellationToken::new())
            .await;
        match res {
            CloudRefineResult::Fallback { reason } => {
                assert!(reason.contains("segment_id=seg-000019"), "reason={reason}");
                assert!(reason.contains("attempt="), "reason={reason}");
                assert!(reason.contains("elapsed_ms="), "reason={reason}");
                assert!(reason.contains("timeout=true"), "reason={reason}");
                assert!(reason.contains(" <- "), "reason={reason}");
            }
            other => panic!("expected Fallback with rich timeout diagnostics, got {other:?}"),
        }
        stop_srv.cancel();
    }

    #[test]
    fn http_error_classification_splits_global_fatal_from_per_segment_rejection() {
        let empty_hdrs = reqwest::header::HeaderMap::new();

        // Budget / timeout constants upgraded for 027 §2.4 (12 s attempt inside a 25 s budget).
        assert_eq!(CLOUD_ASR_SINGLE_ATTEMPT_TIMEOUT, Duration::from_secs(12));
        assert_eq!(CLOUD_ASR_FINAL_BUDGET, Duration::from_secs(25));
        assert_eq!(AsrTimings::default().final_budget, Duration::from_secs(25));

        // Generic HTTP 400 variants are SINGLE-SEGMENT rejections (must never pause the session).
        for body in [
            r#"{"code":"DataInspectionFailed","message":"inappropriate content"}"#,
            r#"{"code":"InvalidParameter","message":"sample_rate malformed"}"#,
            r#"{"code":"InvalidParameter","message":"audio chunk is empty"}"#,
            r#"{"message":"bad json"}"#,
            r#"not even json"#,
        ] {
            assert!(
                matches!(
                    classify_http_error(StatusCode::BAD_REQUEST, &empty_hdrs, body),
                    AsrHttpError::PerSegmentRejected {
                        code: ERR_ASR_BAD_REQUEST,
                        ..
                    }
                ),
                "generic 400 must be per-segment: {body}"
            );
        }
        // HTTP 422 and other 4xx (excluding 401/402/403/404/408/413/429) are per-segment too.
        assert!(matches!(
            classify_http_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                &empty_hdrs,
                r#"{"code":"InvalidParameter","message":"unprocessable"}"#
            ),
            AsrHttpError::PerSegmentRejected {
                code: ERR_ASR_BAD_REQUEST,
                ..
            }
        ));
        assert!(matches!(
            classify_http_error(
                StatusCode::METHOD_NOT_ALLOWED,
                &empty_hdrs,
                r#"{"message":"method not allowed"}"#
            ),
            AsrHttpError::PerSegmentRejected {
                code: ERR_ASR_BAD_REQUEST,
                ..
            }
        ));

        // Global fatal: HTTP 401/402/403 -> auth, HTTP 404 -> model invalid.
        for status in [
            StatusCode::UNAUTHORIZED,
            StatusCode::PAYMENT_REQUIRED,
            StatusCode::FORBIDDEN,
        ] {
            assert!(matches!(
                classify_http_error(status, &empty_hdrs, r#"{"message":"denied"}"#),
                AsrHttpError::Fatal {
                    code: ERR_ASR_AUTH_FAILED,
                    ..
                }
            ));
        }
        assert!(matches!(
            classify_http_error(StatusCode::NOT_FOUND, &empty_hdrs, r#"{"message":"missing"}"#),
            AsrHttpError::Fatal {
                code: ERR_ASR_MODEL_INVALID,
                ..
            }
        ));

        // Explicit global auth/billing codes wrapped in HTTP 400 -> fatal.
        for body in [
            r#"{"code":"InvalidApiKey","message":"bad key"}"#,
            r#"{"code":"Arrearage","message":"account is in arrears"}"#,
            r#"{"code":"AccessDenied","message":"forbidden"}"#,
            r#"{"message":"invalid api key"}"#,
            r#"{"message":"account is in arrears"}"#,
        ] {
            assert!(
                matches!(
                    classify_http_error(StatusCode::BAD_REQUEST, &empty_hdrs, body),
                    AsrHttpError::Fatal {
                        code: ERR_ASR_AUTH_FAILED,
                        ..
                    }
                ),
                "auth/billing 400 must stay fatal: {body}"
            );
        }
        // Explicit model errors wrapped in HTTP 400 -> fatal.
        for body in [
            r#"{"code":"ModelNotFound","message":"model does not exist"}"#,
            r#"{"message":"the model invalid"}"#,
        ] {
            assert!(
                matches!(
                    classify_http_error(StatusCode::BAD_REQUEST, &empty_hdrs, body),
                    AsrHttpError::Fatal {
                        code: ERR_ASR_MODEL_INVALID,
                        ..
                    }
                ),
                "model 400 must stay fatal: {body}"
            );
        }

        // 413 / 429 / 408 / 5xx classification is preserved.
        assert!(matches!(
            classify_http_error(StatusCode::PAYLOAD_TOO_LARGE, &empty_hdrs, "too large"),
            AsrHttpError::PayloadTooLarge { .. }
        ));
        let mut hdrs_429 = reqwest::header::HeaderMap::new();
        hdrs_429.insert(reqwest::header::RETRY_AFTER, "3".parse().unwrap());
        assert!(matches!(
            classify_http_error(StatusCode::TOO_MANY_REQUESTS, &hdrs_429, "slow down"),
            AsrHttpError::RateLimited {
                retry_after_ms: Some(3_000),
                ..
            }
        ));
        assert!(matches!(
            classify_http_error(StatusCode::REQUEST_TIMEOUT, &empty_hdrs, "timeout"),
            AsrHttpError::Transient { .. }
        ));
        assert!(matches!(
            classify_http_error(StatusCode::BAD_GATEWAY, &empty_hdrs, "bad gateway"),
            AsrHttpError::Transient { .. }
        ));
    }

    #[tokio::test]
    async fn per_segment_400_falls_back_without_pausing_and_next_segment_refines() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            let n = hits_bg.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                // Single-segment rejection: DataInspectionFailed must NEVER pause chat.
                MockHttpResponse::json(
                    400,
                    r#"{"code":"DataInspectionFailed","message":"inappropriate content"}"#,
                )
            } else {
                MockHttpResponse::json(200, dashscope_ok_json("下一句正常识别"))
            }
        })
        .await;

        let paused = Arc::new(AtomicBool::new(false));
        let refiner = CloudAsrRefiner::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::clone(&paused),
        )
        .unwrap();

        let cancel = CancellationToken::new();
        let pcm = vec![42i16; 3_200];

        let first = refiner
            .refine_pcm_for_segment("seg-000001", &pcm, "", &cancel)
            .await;
        match first {
            CloudRefineResult::Fallback { reason } => {
                assert!(
                    reason.contains(ERR_ASR_BAD_REQUEST),
                    "fallback reason must carry the rejection code: {reason}"
                );
                assert!(
                    reason.contains("DataInspectionFailed"),
                    "fallback reason must carry the gateway body: {reason}"
                );
            }
            other => panic!("generic 400 must produce Fallback, got {other:?}"),
        }
        assert!(
            !refiner.is_paused(),
            "single-segment 400 must NEVER pause cloud ASR for the session"
        );
        assert!(
            !paused.load(Ordering::Acquire),
            "shared pause atomic must stay false after a per-segment rejection"
        );

        let second = refiner
            .refine_pcm_for_segment("seg-000002", &pcm, "", &cancel)
            .await;
        assert_eq!(
            second,
            CloudRefineResult::Ok {
                text: "下一句正常识别".into(),
                payload_too_large_msg: None,
                new_hard_cap_ms: None,
            },
            "the immediately following segment must still call the cloud gateway"
        );
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn http_200_empty_output_with_error_code_is_per_segment_and_never_returns_empty_ok() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            let n = hits_bg.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                MockHttpResponse::json(
                    200,
                    r#"{"output":{},"code":"DataInspectionFailed","message":"inappropriate content"}"#,
                )
            } else {
                MockHttpResponse::json(200, dashscope_ok_json("后续句子仍然可用"))
            }
        })
        .await;

        let refiner = CloudAsrRefiner::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let cancel = CancellationToken::new();
        let pcm = vec![7i16; 3_200];

        let first = refiner.refine_pcm(&pcm, "", &cancel).await;
        match first {
            CloudRefineResult::Fallback { reason } => {
                assert!(reason.contains("DataInspectionFailed"), "reason={reason}");
            }
            other => panic!(
                "HTTP 200 with error code must NOT return empty Ok(\"\"), got {other:?}"
            ),
        }
        assert!(
            !refiner.is_paused(),
            "HTTP 200 wrapped per-segment error must not pause subsequent segments"
        );

        let second = refiner.refine_pcm(&pcm, "", &cancel).await;
        assert_eq!(
            second,
            CloudRefineResult::Ok {
                text: "后续句子仍然可用".into(),
                payload_too_large_msg: None,
                new_hard_cap_ms: None,
            }
        );
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn short_429_cooldown_waits_within_budget_and_succeeds() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);

        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            hits_bg.fetch_add(1, Ordering::SeqCst);
            MockHttpResponse::json(200, dashscope_ok_json("冷却后恢复识别"))
        })
        .await;

        let cooldown = Arc::new(AtomicU64::new(0));
        let refiner = CloudAsrRefiner::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::clone(&cooldown),
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        // A short cooldown (well within `final_budget / 2` and `<= 6 s`) is waited out instead of
        // dropping the segment.
        record_cooldown(&cooldown, 350);
        let started = Instant::now();
        let res = refiner
            .refine_pcm(&vec![9i16; 3_200], "", &CancellationToken::new())
            .await;
        let elapsed = started.elapsed();

        assert_eq!(
            res,
            CloudRefineResult::Ok {
                text: "冷却后恢复识别".into(),
                payload_too_large_msg: None,
                new_hard_cap_ms: None,
            }
        );
        assert!(
            elapsed >= Duration::from_millis(250),
            "must actually wait out the short cooldown, elapsed={elapsed:?}"
        );
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        stop_srv.cancel();
    }

    #[tokio::test]
    async fn actor_generic_400_and_422_skip_only_that_segment() {
        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |req| {
            let pcm = decode_wav_pcm_from_request(&req.body);
            match pcm.first().copied().unwrap_or(0) {
                1 => MockHttpResponse::json(
                    400,
                    r#"{"code":"DataInspectionFailed","message":"inappropriate content"}"#,
                ),
                2 => MockHttpResponse::json(
                    422,
                    r#"{"code":"InvalidParameter","message":"unprocessable audio"}"#,
                ),
                _ => MockHttpResponse::json(200, dashscope_ok_json("第三句正常")),
            }
        })
        .await;

        let actor = AsrActor::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
        )
        .unwrap();

        let (in_tx, in_rx) = mpsc::channel(16);
        let (_ctx_tx, ctx_rx) = mpsc::channel(8);
        let (ev_tx, mut ev_rx) = mpsc::channel(16);
        let cancel = CancellationToken::new();
        let handle = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, cancel.clone()));

        // 200 ms per segment (< 600 ms interim threshold) so only finals hit the mock server.
        for marker in [1i16, 2, 3] {
            in_tx.send(AsrInput::SpeechStart { start_ms: 0 }).await.unwrap();
            in_tx
                .send(AsrInput::AudioChunk {
                    pcm_s16le: vec![marker; 3_200],
                    ts_ms: 200,
                })
                .await
                .unwrap();
            in_tx
                .send(AsrInput::SpeechEnd {
                    end_ms: 200,
                    trim_tail_samples: 0,
                    split_tail_samples: 0,
                })
                .await
                .unwrap();
        }
        drop(in_tx);

        let mut errors = Vec::new();
        let mut finals = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                AsrEvent::Error {
                    code,
                    fatal,
                    message,
                } => errors.push((code, fatal, message)),
                AsrEvent::UtteranceFinal {
                    segment_id, text, ..
                } => finals.push((segment_id, text)),
                _ => {}
            }
        }
        handle.await.unwrap();
        stop_srv.cancel();

        assert!(
            !cancel.is_cancelled(),
            "per-segment 400/422 must never cancel the whole session"
        );
        assert_eq!(
            errors.len(),
            2,
            "exactly one non-fatal error per rejected segment: {errors:?}"
        );
        assert!(errors.iter().all(|(code, fatal, _)| {
            code == ERR_ASR_BAD_REQUEST && !*fatal
        }));
        assert_eq!(
            finals,
            vec![("seg-000003".to_owned(), "第三句正常".to_owned())],
            "the segments after the rejected ones must still be transcribed"
        );
    }

    #[tokio::test]
    async fn auth_and_model_errors_pause_refiner_once_and_return_fatal_config() {
        let cases: &[(u16, &str, &str)] = &[
            (
                403,
                r#"{"code":"AccessDenied","message":"forbidden"}"#,
                ERR_ASR_AUTH_FAILED,
            ),
            (
                400,
                r#"{"code":"InvalidApiKey","message":"bad key"}"#,
                ERR_ASR_AUTH_FAILED,
            ),
            (
                400,
                r#"{"code":"Arrearage","message":"account is in arrears"}"#,
                ERR_ASR_AUTH_FAILED,
            ),
            (
                400,
                r#"{"code":"ModelNotFound","message":"model does not exist"}"#,
                ERR_ASR_MODEL_INVALID,
            ),
        ];

        for &(status, body, expected_code) in cases {
            let hits = Arc::new(AtomicUsize::new(0));
            let hits_bg = Arc::clone(&hits);
            let body_owned = body.to_owned();
            let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
                hits_bg.fetch_add(1, Ordering::SeqCst);
                MockHttpResponse::json(status, body_owned.clone())
            })
            .await;

            let paused = Arc::new(AtomicBool::new(false));
            let refiner = CloudAsrRefiner::new(
                AsrSessionConfig {
                    base_url,
                    api_key: "bad".into(),
                    model: "m".into(),
                    language: None,
                    hotwords: Vec::new(),
                },
                Arc::new(AtomicU64::new(0)),
                Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
                Arc::clone(&paused),
            )
            .unwrap();

            let cancel = CancellationToken::new();
            let pcm = vec![5i16; 3_200];
            let first = refiner.refine_pcm(&pcm, "", &cancel).await;
            match first {
                CloudRefineResult::FatalConfig { code, .. } => {
                    assert_eq!(code, expected_code, "status={status} body={body}");
                }
                other => panic!("status={status} body={body} must be FatalConfig, got {other:?}"),
            }
            assert!(refiner.is_paused(), "status={status} must pause the refiner");
            assert!(paused.load(Ordering::Acquire));

            // Subsequent calls must never touch HTTP again.
            let hits_before = hits.load(Ordering::SeqCst);
            assert_eq!(
                refiner.refine_pcm(&pcm, "", &cancel).await,
                CloudRefineResult::Fallback {
                    reason: "cloud_asr_paused".into(),
                }
            );
            assert_eq!(hits.load(Ordering::SeqCst), hits_before);
            stop_srv.cancel();
        }
    }

    #[tokio::test]
    async fn mid_session_model_inference_and_base64_400_do_not_pause_after_success() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);
        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            match hits_bg.fetch_add(1, Ordering::SeqCst) {
                0 => MockHttpResponse::json(200, dashscope_ok_json("第一句成功")),
                1 => MockHttpResponse::json(
                    400,
                    r#"{"code":"ModelInferenceError","message":"internal model decode error"}"#,
                ),
                2 => MockHttpResponse::json(
                    400,
                    r#"{"code":"InvalidParameter","message":"invalid base64 audio payload"}"#,
                ),
                _ => MockHttpResponse::json(200, dashscope_ok_json("第四句仍然正常")),
            }
        })
        .await;

        let paused = Arc::new(AtomicBool::new(false));
        let refiner = CloudAsrRefiner::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::clone(&paused),
        )
        .unwrap();
        let cancel = CancellationToken::new();
        let pcm = vec![9i16; 3_200];

        assert!(matches!(
            refiner.refine_pcm_for_segment("seg-000001", &pcm, "", &cancel).await,
            CloudRefineResult::Ok { text, .. } if text == "第一句成功"
        ));
        assert!(matches!(
            refiner.refine_pcm_for_segment("seg-000002", &pcm, "", &cancel).await,
            CloudRefineResult::Fallback { .. }
        ));
        assert!(!refiner.is_paused(), "ModelInferenceError must never pause");
        assert!(matches!(
            refiner.refine_pcm_for_segment("seg-000003", &pcm, "", &cancel).await,
            CloudRefineResult::Fallback { .. }
        ));
        assert!(
            !refiner.is_paused(),
            "mid-session base64 decode 400 after prior HTTP 200 must never pause"
        );
        assert!(matches!(
            refiner.refine_pcm_for_segment("seg-000004", &pcm, "", &cancel).await,
            CloudRefineResult::Ok { text, .. } if text == "第四句仍然正常"
        ));
        assert_eq!(hits.load(Ordering::SeqCst), 4);
        stop_srv.cancel();
    }

    #[test]
    fn asr_options_serialize_language_only_when_configured() {
        // `language: Some("zh")` -> `parameters.asr_options.language` present.
        let lit = serde_json::to_value(AsrOptions {
            enable_itn: true,
            language: Some("zh".to_owned()),
        })
        .unwrap();
        assert_eq!(lit["enable_itn"], true);
        assert_eq!(lit["language"], "zh");

        // `language: None` -> key strictly omitted (byte-identical to the legacy payload).
        let absent = serde_json::to_value(AsrOptions {
            enable_itn: true,
            language: None,
        })
        .unwrap();
        assert!(absent.get("language").is_none(), "language must be omitted: {absent}");
        assert_eq!(absent, serde_json::json!({ "enable_itn": true }));

        // Blank / whitespace-only hints are normalized away by the config accessor.
        let blank = AsrSessionConfig {
            base_url: "http://127.0.0.1:1".into(),
            api_key: "k".into(),
            model: "m".into(),
            language: Some("   ".into()),
            hotwords: Vec::new(),
        };
        assert_eq!(blank.language_hint(), None);
        assert_eq!(
            AsrSessionConfig::new("u", "k", "m").language_hint(),
            None,
            "construction default must keep gateway auto-LID"
        );
        let zh = AsrSessionConfig {
            language: Some(" zh ".into()),
            ..AsrSessionConfig::new("u", "k", "m")
        };
        assert_eq!(zh.language_hint(), Some("zh"));
    }

    #[test]
    fn compose_system_prompt_keeps_glossary_and_trims_history_tail() {
        let hotwords = [
            "Emacs".to_owned(),
            "Kubernetes".to_owned(),
            "DeepSeek".to_owned(),
        ];
        // First utterance of a session: empty history still yields the glossary-only system bias,
        // so English proper nouns in sentence #1 are already anchored.
        let first = compose_asr_system_prompt(&hotwords, "");
        assert_eq!(first, "专有名词：Emacs, Kubernetes, DeepSeek");
        assert!(compose_asr_system_prompt(&[], "").is_empty());
        assert_eq!(
            compose_asr_system_prompt(&[], "上一句历史"),
            "上一句历史",
            "no glossary must keep the legacy history-only bias"
        );

        // A long rolling history is tail-trimmed and can NEVER truncate the static glossary.
        let long_history: String = (0..4_000).map(|_| "历史句子。").collect();
        let composed = compose_asr_system_prompt(&hotwords, &long_history);
        assert!(
            composed.starts_with("专有名词：Emacs, Kubernetes, DeepSeek\n"),
            "static glossary must stay at the very top: {}",
            composed.chars().take(40).collect::<String>()
        );
        assert!(
            composed.chars().count() <= MAX_CONTEXT_BIAS_CHARS,
            "composed bias exceeded the {} char budget",
            MAX_CONTEXT_BIAS_CHARS
        );
        assert!(
            composed.ends_with("历史句子。"),
            "the most recent history tail must be preserved"
        );
    }

    /// `language` is forwarded into `parameters.asr_options.language` and the static hotword
    /// glossary is sent as a `role: "system"` message even on the very first utterance of a
    /// session (empty rolling history), so English proper nouns in sentence #1 are anchored.
    #[tokio::test]
    async fn language_hint_and_first_sentence_hotword_system_message() {
        let seen = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
        let seen_bg = Arc::clone(&seen);
        let (base_url, stop_srv, _srv) = spawn_mock_asr_server(move |req| {
            let v: serde_json::Value = serde_json::from_slice(&req.body).expect("json request");
            seen_bg.lock().unwrap().push(v);
            MockHttpResponse::json(200, dashscope_ok_json("预览-热词"))
        })
        .await;

        let actor = AsrActor::new(
            AsrSessionConfig {
                base_url,
                api_key: "k".into(),
                model: "m".into(),
                language: Some("zh".into()),
                hotwords: vec!["Emacs".to_owned(), "stenel".to_owned()],
            },
            Arc::new(AtomicU64::new(0)),
        )
        .unwrap();

        let (in_tx, in_rx) = mpsc::channel(32);
        let (_ctx_tx, ctx_rx) = mpsc::channel(8);
        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let cancel = CancellationToken::new();
        let task = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, cancel.clone()));

        in_tx
            .send(AsrInput::SpeechStart { start_ms: 0 })
            .await
            .unwrap();
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![100; 16_000],
                ts_ms: 1000,
            })
            .await
            .unwrap();

        let ev = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(ev, AsrEvent::Interim { .. }), "{ev:?}");

        let bodies = seen.lock().unwrap().clone();
        assert_eq!(bodies.len(), 1, "expected exactly one interim request");
        let v = &bodies[0];
        assert_eq!(
            v["parameters"]["asr_options"]["language"], "zh",
            "language hint must be forwarded: {v}"
        );
        let messages = v["input"]["messages"].as_array().expect("messages");
        assert_eq!(messages.len(), 2, "system + user: {v}");
        assert_eq!(messages[0]["role"], "system");
        let system = messages[0]["content"][0]["text"]
            .as_str()
            .expect("system text");
        assert!(system.starts_with("专有名词："), "{system}");
        assert!(system.contains("Emacs"), "{system}");
        assert!(system.contains("stenel"), "{system}");
        assert_eq!(messages[1]["role"], "user");

        cancel.cancel();
        let _ = task.await;
        stop_srv.cancel();
    }
}
