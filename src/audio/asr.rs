//! D3-Cloud: Direct HTTP/1.1 cloud ASR engine (`ai.ctaigw.cn`, `qwen-audio-3.0-asr-flash`)
//! providing both:
//! - [`CloudAsrRefiner`]: background single-utterance high-precision refinement (`Semaphore(3)`)
//!   with independent foreground sibling (`Semaphore(2)`) sharing one warmed HTTP/1.1 pool.
//! - [`AsrActor`]: single-actor HTTP micro-slice streaming ASR for cloud-only fallback when the
//!   local streaming model is unavailable.
//!
//! Zero internal module dependencies (never imports `audio`, `vad`, `local_asr`, `corrector`,
//! or `ipc`).
//!
//! Key guarantees:
//! - Direct HTTP/1.1 client builder (`.http1_only()`, `.tcp_nodelay(true)`, `connect_timeout(5s)`,
//!   `pool_idle_timeout(15s)`, `.no_proxy()` unless explicit proxy env vars are set for a
//!   non-loopback host) + `GET /` connection warmup consuming response bytes into Keep-Alive pool.
//! - Pure in-memory 44-byte RIFF/WAVE + Base64 Data URI encoding (zero disk I/O), explicitly
//!   omitting `asr_options.language` for automatic Mandarin/Cantonese/English LID.
//! - Single-attempt timeout cap `12 s` inside a `25 s` total refinement budget with up to 2
//!   short-backoff retries (`400 ms`, `1000 ms`, or `Retry-After`) so a hung gateway node never
//!   starves retries.
//! - HTTP 413 single-level midpoint lowest-energy 32 ms valley bisection and atomic dynamic
//!   hard-cap halving (`12_000 ms -> 6_000 ms` floor).
//! - Full multi-schema response parsing (`output.choices`, `output.text`, `output.sentence.text`,
//!   top-level `text` / `sentence.text`).
//! - ASR-dedicated 429 cooldown timestamp physically isolated from D4 corrector cooldown.
//! - Zero subtitle display timestamp fields on wire/event types.

use std::collections::BTreeMap;
use std::fmt;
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

/// Default cloud ASR model identifier.
pub const DEFAULT_CLOUD_ASR_MODEL: &str = "qwen-audio-3.0-asr-flash";

/// Default gateway base URL.
pub const DEFAULT_ASR_BASE_URL: &str = "https://ai.ctaigw.cn";

/// Fixed ASR input sample rate (16 kHz mono s16le).
pub const ASR_SAMPLE_RATE: u32 = 16_000;

/// Minimum effective sample count for issuing a final ASR POST (100 ms @ 16 kHz).
pub const MIN_FINAL_SAMPLES: usize = 1_600;

/// Initial utterance hard cap in milliseconds for video dialogue (12 s).
pub const INITIAL_HARD_CAP_MS: u64 = 12_000;

/// Lower floor for dynamic hard cap after HTTP 413 halving (6 s).
pub const MIN_HARD_CAP_MS: u64 = 6_000;

/// Default ASR 429 rate-limit cooldown when `Retry-After` is absent (4 s).
/// Isolated to the ASR endpoint so D4 corrector 429s never trip cloud ASR refinement.
pub const DEFAULT_RATE_LIMIT_COOLDOWN_MS: u64 = 4_000;

/// Total refinement budget per utterance (25 s).
pub const CLOUD_ASR_FINAL_BUDGET: Duration = Duration::from_secs(25);

/// Maximum per-attempt timeout inside the 25 s final ASR budget (12 s).
/// Ensures 10-13.5 s long utterances (8.3-11.2 s RTT) succeed on attempt 1 while leaving budget for retry.
pub const CLOUD_ASR_SINGLE_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(12);

/// Alias for [`CLOUD_ASR_SINGLE_ATTEMPT_TIMEOUT`].
pub const CLOUD_ASR_PER_ATTEMPT_TIMEOUT: Duration = CLOUD_ASR_SINGLE_ATTEMPT_TIMEOUT;

/// Minimum bounded deep queue capacity for zero-drop background Branch-A PCM refinement jobs.
pub const CLOUD_ASR_DEEP_QUEUE_CAPACITY: usize = 32;

/// Concurrency cap for background Branch-A cloud ASR refinement (`Semaphore(3)`).
pub const CLOUD_ASR_MAX_CONCURRENCY: usize = 3;

/// Concurrency cap for foreground Branch-B empty-draft fallback (`Semaphore(2)`).
pub const BRANCH_B_CLOUD_CONCURRENCY: usize = 2;

/// Short HTTP/1.1 Keep-Alive idle timeout avoiding stale half-open gateway sockets (15 s).
pub const HTTP_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(15);

/// Timeout for non-blocking TCP+TLS connection warmup probes (3 s).
pub const WARMUP_TIMEOUT: Duration = Duration::from_secs(3);

/// 32 ms frame size at 16 kHz used for midpoint lowest-energy valley splitting on HTTP 413.
const VALLEY_FRAME_SAMPLES: usize = 512;

/// Maximum Unicode scalar values retained in the composed ASR `system` bias message
/// (static hotword glossary + the most recent finalized history).
pub const MAX_CONTEXT_BIAS_CHARS: usize = 2_400;

/// Standardized ASR error code constants.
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

/// Configuration for a cloud ASR session (redacts `api_key` in `Debug` output).
#[derive(Clone, PartialEq, Eq, Default)]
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

impl fmt::Debug for AsrSessionConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsrSessionConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &"<redacted>")
            .field("model", &self.model)
            .field("language", &self.language)
            .field("hotwords", &self.hotwords.len())
            .finish()
    }
}

/// High-level runtime configuration defaults for cloud ASR refinement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsrConfig {
    pub base_url: String,
    pub model: String,
    pub per_attempt_timeout: Duration,
    pub queue_capacity: usize,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_ASR_BASE_URL.to_owned(),
            model: DEFAULT_CLOUD_ASR_MODEL.to_owned(),
            per_attempt_timeout: CLOUD_ASR_PER_ATTEMPT_TIMEOUT,
            queue_capacity: CLOUD_ASR_DEEP_QUEUE_CAPACITY,
        }
    }
}

/// Decoupled input commands fed from orchestration into the cloud-only fallback [`AsrActor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsrInput {
    SpeechStart,
    AudioChunk {
        pcm_s16le: Vec<i16>,
    },
    SpeechEnd {
        trim_tail_samples: usize,
        split_tail_samples: usize,
    },
}

/// Read-only recent high-precision finalized context update for optional ASR domain biasing.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AsrContextUpdate {
    pub recent_texts: Vec<String>,
}

/// Output events emitted sequentially by the cloud-only fallback [`AsrActor`] (zero timestamps).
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
    },
    Error {
        code: String,
        fatal: bool,
        message: String,
    },
    UpdateHardCapMs(u64),
}

/// Current Unix epoch time in milliseconds (unit used for 429 cooldown timestamps).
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

/// Encode raw audio bytes as standard Base64 in memory without touching disk.
pub fn encode_audio_base64(bytes: &[u8]) -> String {
    BASE64_STANDARD.encode(bytes)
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

/// Construct a direct HTTP/1.1 [`reqwest::Client`] shared across D3-Cloud and D4-Corrector.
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
/// returns immediately with `Connection: keep-alive`). Errors and cancellations are ignored so
/// session startup is never blocked.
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

/// Format a [`reqwest::Error`] with explicit transport flags and its complete `Error::source()`
/// chain for root-cause observability in `helper.log`.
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
            // Empty `output: {}` with no error code represents silent audio; with an error code
            // let the caller classify the wrapped HTTP 200 error payload.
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
/// Supports both standard DashScope `output.choices` and `ai.ctaigw.cn` `output.text` /
/// `output.sentence.text` / top-level `text` / `sentence.text`.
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
        let code = env
            .code
            .or_else(|| env.error.as_ref().and_then(|e| e.code.clone()));
        let msg = env
            .message
            .or_else(|| env.error.as_ref().and_then(|e| e.message.clone()))
            .unwrap_or_else(|| body.trim().to_owned());
        return (code, truncate_chars(&msg, 240), env.request_id);
    }
    (None, truncate_chars(body.trim(), 240), None)
}

fn format_gateway_error(
    status: u16,
    code: Option<&str>,
    msg: &str,
    request_id: Option<&str>,
) -> String {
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
                eprintln!("stenel-audio-asr: transport send error ({message})");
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
                eprintln!("stenel-audio-asr: transport body error ({message})");
                return Err(AsrHttpError::Transient { message });
            }
        },
    };

    if !status.is_success() {
        let elapsed_ms = started.elapsed().as_millis();
        eprintln!(
            "stenel-audio-asr: HTTP {} error segment_id={seg} attempt={attempt} elapsed_ms={elapsed_ms} body={}",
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
            "stenel-audio-asr: HTTP 200 error payload segment_id={seg} attempt={attempt} elapsed_ms={elapsed_ms} body={}",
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
        // gateway node on attempt 1 cannot consume the entire 25 s budget and starve retries.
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
                        "stenel-audio-asr: rate limited exhausted retries segment_id={seg} attempt={attempt_num} elapsed_ms={elapsed_ms} cooldown_ms={cd_ms}: {message}"
                    );
                    return Err(AsrHttpError::Transient { message });
                }
                let backoff_ms = retry_after_ms.unwrap_or(timings.final_retry_backoffs_ms[attempt]);
                attempt += 1;
                let sleep_dur = Duration::from_millis(backoff_ms);
                let left = deadline.saturating_duration_since(Instant::now());
                if left <= Duration::from_millis(50) || sleep_dur >= left {
                    eprintln!(
                        "stenel-audio-asr: rate limited no remaining budget segment_id={seg} attempt={attempt_num} elapsed_ms={elapsed_ms} cooldown_ms={cd_ms}: {message}"
                    );
                    return Err(AsrHttpError::Transient { message });
                }
                eprintln!(
                    "stenel-audio-asr: rate limited retrying segment_id={seg} attempt={attempt_num} elapsed_ms={elapsed_ms} backoff_ms={backoff_ms}: {message}"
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
                        "stenel-audio-asr: final request failed after retries segment_id={seg} attempt={attempt_num} elapsed_ms={elapsed_ms}: {message}"
                    );
                    return Err(AsrHttpError::Transient { message });
                }
                let backoff_ms = timings.final_retry_backoffs_ms[attempt];
                let sleep_dur = Duration::from_millis(backoff_ms);
                attempt += 1;
                let left = deadline.saturating_duration_since(Instant::now());
                if left <= Duration::from_millis(50) || sleep_dur >= left {
                    eprintln!(
                        "stenel-audio-asr: final request budget exhausted before retry segment_id={seg} attempt={attempt_num} elapsed_ms={elapsed_ms}: {message}"
                    );
                    return Err(AsrHttpError::Transient { message });
                }
                eprintln!(
                    "stenel-audio-asr: transient failure retrying segment_id={seg} attempt={attempt_num} elapsed_ms={elapsed_ms} backoff_ms={backoff_ms}: {message}"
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

/// Result of a single-utterance cloud ASR refinement call via [`CloudAsrRefiner`].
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

/// Cloneable single-utterance cloud ASR refiner for hybrid mode.
///
/// Shares one direct HTTP/1.1 [`reqwest::Client`], ASR-dedicated 429 rate-limit cooldown
/// timestamp, dynamic hard-cap limit (shared with D2 VAD), and atomic `paused` circuit-breaker.
///
/// Use [`Self::new`] / [`Self::new_with_isolated_cooldown`] for background Branch-A refinement
/// (`Semaphore(3)`), and [`Self::new_foreground_sibling`] / [`Self::with_separate_semaphore`]
/// for foreground Branch-B empty-draft fallback (`Semaphore(2)`).
#[derive(Clone)]
pub struct CloudAsrRefiner {
    config: AsrSessionConfig,
    endpoint: String,
    client: reqwest::Client,
    semaphore: Arc<Semaphore>,
    cooldown_until_ms: Arc<AtomicU64>,
    max_utterance_ms: Arc<AtomicU64>,
    paused: Arc<AtomicBool>,
    ever_succeeded: Arc<AtomicBool>,
    timings: AsrTimings,
}

impl CloudAsrRefiner {
    /// Construct a background Branch-A [`CloudAsrRefiner`] (`Semaphore(3)`) with an ASR-dedicated
    /// 429 cooldown timestamp, dynamic hard cap, and pause circuit-breaker.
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

    /// Construct a background Branch-A [`CloudAsrRefiner`] owning a dedicated, isolated 429
    /// cooldown atomic completely decoupled from D4 corrector rate limits.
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

    /// Derive the foreground Branch-B sibling [`CloudAsrRefiner`] (`Semaphore(2)`), physically
    /// isolated from Branch-A's `Semaphore(3)` while sharing the warmed HTTP/1.1 pool and
    /// ASR-dedicated 429 cooldown.
    pub fn new_foreground_sibling(&self) -> Self {
        self.with_separate_semaphore(BRANCH_B_CLOUD_CONCURRENCY)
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
        if is_in_cooldown(&self.cooldown_until_ms) {
            return CloudRefineResult::Fallback {
                reason: "rate_limit_cooldown_active".to_owned(),
            };
        }

        let _permit = tokio::select! {
            biased;
            _ = cancel.cancelled() => return CloudRefineResult::Cancelled,
            p = self.semaphore.acquire() => match p {
                Ok(permit) => permit,
                Err(_) => return CloudRefineResult::Cancelled,
            },
        };

        // Re-check cancellation, circuit-breaker, and cooldown after waiting on Semaphore.
        if cancel.is_cancelled() {
            return CloudRefineResult::Cancelled;
        }
        if self.paused.load(Ordering::Acquire) {
            return CloudRefineResult::Fallback {
                reason: "cloud_asr_paused".to_owned(),
            };
        }
        if is_in_cooldown(&self.cooldown_until_ms) {
            return CloudRefineResult::Fallback {
                reason: "rate_limit_cooldown_active".to_owned(),
            };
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
                    "stenel-audio-asr: per-segment rejected (cloud ASR stays active) segment_id={} code={code}: {message}",
                    segment_id.unwrap_or("-")
                );
                CloudRefineResult::Fallback {
                    reason: format!("{code}: {message}"),
                }
            }
            FinalSubtaskOutcome::Fatal { code, message } => {
                if self.ever_succeeded.load(Ordering::Acquire)
                    && code == ERR_ASR_DATA_URI_UNSUPPORTED
                {
                    eprintln!(
                        "stenel-audio-asr: mid-session data_uri 400 downgraded to per-segment fallback (cloud ASR stays active) segment_id={} code={code}: {message}",
                        segment_id.unwrap_or("-")
                    );
                    return CloudRefineResult::Fallback {
                        reason: format!("{code}: {message}"),
                    };
                }
                eprintln!(
                    "stenel-audio-asr: GLOBAL FATAL pausing cloud ASR for session segment_id={} code={code}: {message}",
                    segment_id.unwrap_or("-")
                );
                // Atomic single-report circuit-breaker across concurrent tasks.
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
    had_non_empty_interim: bool,
    payload_too_large_msg: Option<String>,
    outcome: FinalSubtaskOutcome,
}

/// Single-actor HTTP micro-slice streaming ASR engine for cloud-only fallback mode
/// (`600 / 1100 / 1800 ms` stepping without extra `1.5 * RTT` penalty).
pub struct AsrActor {
    config: AsrSessionConfig,
    endpoint: String,
    client: reqwest::Client,
    cooldown_until_ms: Arc<AtomicU64>,
    timings: AsrTimings,
}

impl AsrActor {
    /// Construct a new ASR actor with an ASR-dedicated `asr_cooldown_until_ms` (epoch ms).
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
            AsrInput::SpeechStart => {
                // Ensure any orphaned previous active utterance still occupies its seg_seq slot.
                if let Some(mut old) = self.active_buf.take() {
                    if let Some(tok) = old.interim_cancel.take() {
                        tok.cancel();
                    }
                    self.insert_and_drain_final(
                        old.seg_seq,
                        FinalSlot {
                            segment_id: old.segment_id,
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
            AsrInput::AudioChunk { pcm_s16le } => {
                if let Some(buf) = self.active_buf.as_mut() {
                    buf.pcm.extend_from_slice(&pcm_s16le);
                    self.maybe_spawn_interim();
                }
            }
            AsrInput::SpeechEnd {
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
                            text: None,
                            had_non_empty_interim: buf.had_non_empty_interim,
                        },
                    )
                    .await;
                    return;
                }

                self.spawn_final_task(buf);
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

    fn spawn_final_task(&mut self, buf: ActiveUtterance) {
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
        let had_non_empty_interim = buf.had_non_empty_interim;
        let pcm = buf.pcm;

        tokio::spawn(async move {
            // Semaphore(3) acquired inside the spawned subtask, never blocking the actor loop.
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

            let _ = tx.send(FinalTaskResult {
                seg_seq,
                segment_id,
                had_non_empty_interim,
                payload_too_large_msg,
                outcome,
            });
        });
    }

    async fn handle_interim_result(&mut self, res: InterimTaskResult) {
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
                    "stenel-audio-asr: interim per-segment rejected (cloud ASR stays active) segment_id={} code={code}: {message}",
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
                    "stenel-audio-asr: interim transient failure (no retry, segment_id={}): {message}",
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
                        "stenel-audio-asr: final per-segment rejected, skipping segment only segment_id={} code={code}: {message}",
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
        keep_alive: bool,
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
                    413 => "Payload Too Large",
                    429 => "Too Many Requests",
                    500 => "Internal Server Error",
                    _ => "Status",
                },
                extra_headers: Vec::new(),
                body: body.into(),
                delay: Duration::ZERO,
                keep_alive: false,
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

        fn with_keep_alive(mut self) -> Self {
            self.keep_alive = true;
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

    async fn read_http_request(
        stream: &TcpStream,
        leftover: &mut Vec<u8>,
    ) -> Option<RecordedHttpRequest> {
        let mut tmp = [0u8; 8192];
        let header_end;
        loop {
            if let Some(pos) = leftover.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = pos + 4;
                break;
            }
            stream.readable().await.ok()?;
            match stream.try_read(&mut tmp) {
                Ok(0) => return None,
                Ok(n) => leftover.extend_from_slice(&tmp[..n]),
                Err(e) if e.kind() == ErrorKind::WouldBlock => continue,
                Err(_) => return None,
            }
        }

        let header_str = String::from_utf8_lossy(&leftover[..header_end - 4]).into_owned();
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

        while leftover.len() < header_end + content_len {
            stream.readable().await.ok()?;
            match stream.try_read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => leftover.extend_from_slice(&tmp[..n]),
                Err(e) if e.kind() == ErrorKind::WouldBlock => continue,
                Err(_) => return None,
            }
        }

        let body_end = leftover.len().min(header_end + content_len);
        let body = leftover[header_end..body_end].to_vec();
        leftover.drain(..body_end);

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
    ) -> (
        String,
        Arc<AtomicUsize>,
        CancellationToken,
        tokio::task::JoinHandle<()>,
    )
    where
        F: Fn(RecordedHttpRequest) -> MockHttpResponse + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock tcp");
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let conn_count = Arc::new(AtomicUsize::new(0));
        let conn_bg = Arc::clone(&conn_count);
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
                        conn_bg.fetch_add(1, Ordering::SeqCst);
                        let h = Arc::clone(&handler);
                        tokio::spawn(async move {
                            let mut leftover = Vec::with_capacity(4096);
                            loop {
                                let Some(req) = read_http_request(&stream, &mut leftover).await else {
                                    break;
                                };
                                let resp = h(req);
                                if !resp.delay.is_zero() {
                                    tokio::time::sleep(resp.delay).await;
                                }
                                let conn_hdr = if resp.keep_alive { "keep-alive" } else { "close" };
                                let mut raw = format!(
                                    "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {}\r\n",
                                    resp.status,
                                    resp.reason,
                                    resp.body.len(),
                                    conn_hdr,
                                );
                                for (k, v) in &resp.extra_headers {
                                    raw.push_str(&format!("{k}: {v}\r\n"));
                                }
                                raw.push_str("\r\n");
                                raw.push_str(&resp.body);
                                write_all_tcp(&stream, raw.as_bytes()).await;
                                if !resp.keep_alive {
                                    break;
                                }
                            }
                        });
                    }
                }
            }
        });

        (base_url, conn_count, stop, handle)
    }

    #[test]
    fn wav_encoding_and_data_uri_round_trip() {
        let pcm: Vec<i16> = vec![0, 1000, -1000, i16::MAX, i16::MIN];
        let wav = encode_wav_bytes(&pcm);
        assert_eq!(wav.len(), 44 + pcm.len() * 2);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1); // PCM
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1); // mono
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            16_000
        );
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]),
            (pcm.len() * 2) as u32
        );

        let uri = encode_wav_data_uri(&pcm);
        let b64 = uri.strip_prefix("data:audio/wav;base64,").expect("prefix");
        assert_eq!(b64, encode_audio_base64(&wav));
        let decoded = BASE64_STANDARD.decode(b64).expect("valid base64");
        assert_eq!(decoded, wav);
    }

    #[test]
    fn url_builders_proxy_policy_and_api_key_redaction() {
        assert_eq!(
            build_asr_endpoint_url("https://ai.ctaigw.cn"),
            "https://ai.ctaigw.cn/v1/services/aigc/multimodal-generation/generation"
        );
        assert_eq!(
            build_asr_endpoint_url("https://ai.ctaigw.cn/v1/"),
            "https://ai.ctaigw.cn/v1/services/aigc/multimodal-generation/generation"
        );
        assert_eq!(
            build_warmup_url("https://ai.ctaigw.cn/v1/services"),
            "https://ai.ctaigw.cn/"
        );
        assert_eq!(
            build_warmup_url("http://127.0.0.1:8080/v1"),
            "http://127.0.0.1:8080/"
        );

        // Loopback never uses explicit proxy even if env vars are set.
        let with_proxy = |k: &str| match k {
            "HTTPS_PROXY" | "HTTP_PROXY" | "ALL_PROXY" => Some("http://proxy.local:8888".into()),
            _ => None,
        };
        assert_eq!(
            resolve_explicit_proxy_with("http://127.0.0.1:18080", with_proxy),
            None
        );
        assert_eq!(
            resolve_explicit_proxy_with("https://localhost:8443", with_proxy),
            None
        );
        assert_eq!(
            resolve_explicit_proxy_with("https://ai.ctaigw.cn", with_proxy).as_deref(),
            Some("http://proxy.local:8888")
        );
        assert_eq!(
            resolve_explicit_proxy_with("https://ai.ctaigw.cn", |_| None),
            None
        );

        let cfg = AsrSessionConfig {
            base_url: "https://ai.ctaigw.cn".into(),
            api_key: "sk-super-secret-key-9999".into(),
            model: DEFAULT_CLOUD_ASR_MODEL.into(),
            language: None,
            hotwords: Vec::new(),
        };
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("sk-super-secret-key-9999"));
        assert!(dbg.contains("<redacted>"));
    }

    #[test]
    fn parse_asr_transcript_supports_all_gateway_schemas() {
        // 1. Standard DashScope output.choices
        let s1 = r#"{"output":{"choices":[{"message":{"content":[{"text":"佢哋唔系"},{"text":"咁讲嘅"}]}}]}}"#;
        assert_eq!(
            parse_asr_transcript(s1).unwrap().as_deref(),
            Some("佢哋唔系咁讲嘅")
        );

        // 2. output.text
        let s2 = r#"{"output":{"text":"  今天看一个技术视频  "}}"#;
        assert_eq!(
            parse_asr_transcript(s2).unwrap().as_deref(),
            Some("今天看一个技术视频")
        );

        // 3. output.sentence.text
        let s3 = r#"{"output":{"sentence":{"text":"SQLite performance"}}}"#;
        assert_eq!(
            parse_asr_transcript(s3).unwrap().as_deref(),
            Some("SQLite performance")
        );

        // 4. Top-level text & sentence.text
        assert_eq!(
            parse_asr_transcript(r#"{"text":"top text"}"#)
                .unwrap()
                .as_deref(),
            Some("top text")
        );
        assert_eq!(
            parse_asr_transcript(r#"{"sentence":{"text":"top sentence"}}"#)
                .unwrap()
                .as_deref(),
            Some("top sentence")
        );

        // 5. Silent choices -> empty transcript
        let s5 = r#"{"output":{"choices":[{"message":{"content":[]}}]}}"#;
        assert_eq!(parse_asr_transcript(s5).unwrap().as_deref(), Some(""));

        // 6. Wrapped error payload -> None
        let s6 = r#"{"code":"InvalidParameter","message":"bad audio","output":{}}"#;
        assert_eq!(parse_asr_transcript(s6).unwrap(), None);
    }

    #[test]
    fn midpoint_valley_split_and_interim_step_thresholds() {
        // Construct 2 s of loud audio with a 100 ms silent valley centered at 1.1 s (sample 17600).
        let mut pcm = vec![10_000i16; 32_000];
        for s in &mut pcm[16_800..18_400] {
            *s = 0;
        }
        let split = find_midpoint_valley_split(&pcm);
        assert!(
            (16_800..=18_400).contains(&split),
            "expected split inside quiet valley 16800..=18400, got {split}"
        );

        // Adaptive interim stepping (600 / 1100 / 1800 ms without 1.5*RTT penalty).
        assert_eq!(interim_step_threshold_ms(0), 600);
        assert_eq!(interim_step_threshold_ms(4_999), 600);
        assert_eq!(interim_step_threshold_ms(5_000), 1_100);
        assert_eq!(interim_step_threshold_ms(12_000), 1_100);
        assert_eq!(interim_step_threshold_ms(12_001), 1_800);
    }

    #[tokio::test]
    async fn format_reqwest_error_reports_connect_timeout_and_source_chain() {
        // 1. Connect refusal -> connect=true + source chain.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_addr = listener.local_addr().unwrap();
        drop(listener);
        let client = build_direct_http1_client(&format!("http://{closed_addr}")).unwrap();
        let err = client
            .get(format!("http://{closed_addr}/"))
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .expect_err("closed port must fail");
        let formatted = format_reqwest_error(&err);
        assert!(formatted.contains("connect=true"), "got: {formatted}");
        assert!(formatted.contains("<-"), "expected source chain: {formatted}");

        // 2. Hung server -> timeout=true.
        let (base_url, _conns, stop, srv) = spawn_mock_asr_server(|_| {
            MockHttpResponse::json(200, dashscope_ok_json("late"))
                .with_delay(Duration::from_secs(2))
        })
        .await;
        let err = client
            .get(format!("{base_url}/"))
            .timeout(Duration::from_millis(60))
            .send()
            .await
            .expect_err("slow server must time out");
        let formatted = format_reqwest_error(&err);
        assert!(formatted.contains("timeout=true"), "got: {formatted}");
        stop.cancel();
        let _ = srv.await;
    }

    #[tokio::test]
    async fn warm_http_connection_sends_get_root_and_reuses_keep_alive_socket() {
        let methods = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
        let methods_bg = Arc::clone(&methods);

        let (base_url, conn_count, stop, srv) = spawn_mock_asr_server(move |req| {
            methods_bg
                .lock()
                .unwrap()
                .push((req.method.clone(), req.path.clone()));
            if req.method == "GET" {
                MockHttpResponse::json(401, r#"{"message":"warmup auth"}"#).with_keep_alive()
            } else {
                MockHttpResponse::json(200, dashscope_ok_json("预热成功")).with_keep_alive()
            }
        })
        .await;

        let refiner = CloudAsrRefiner::new_with_isolated_cooldown(
            AsrSessionConfig {
                base_url: base_url.clone(),
                api_key: "sk-test".into(),
                model: DEFAULT_CLOUD_ASR_MODEL.into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        refiner.warm_connection().await;

        let pcm = vec![500i16; 3_200];
        let cancel = CancellationToken::new();
        let res = refiner.refine_pcm(&pcm, "", &cancel).await;
        assert!(matches!(res, CloudRefineResult::Ok { ref text, .. } if text == "预热成功"));

        let seen = methods.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], ("GET".to_owned(), "/".to_owned()));
        assert_eq!(
            seen[1],
            (
                "POST".to_owned(),
                "/v1/services/aigc/multimodal-generation/generation".to_owned()
            )
        );
        assert_eq!(
            conn_count.load(Ordering::SeqCst),
            1,
            "GET / warmup must return the socket into the HTTP/1.1 Keep-Alive pool"
        );

        stop.cancel();
        let _ = srv.await;
    }

    #[tokio::test]
    async fn cloud_refiner_single_attempt_cap_retries_past_hung_node() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_bg = Arc::clone(&calls);
        let captured_headers = Arc::new(Mutex::new(HashMap::<String, String>::new()));
        let captured_body = Arc::new(Mutex::new(serde_json::Value::Null));
        let hdr_bg = Arc::clone(&captured_headers);
        let body_bg = Arc::clone(&captured_body);

        let (base_url, _conns, stop, srv) = spawn_mock_asr_server(move |req| {
            let n = calls_bg.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                // Simulate hung gateway node on attempt 1 (exceeds per-attempt timeout).
                MockHttpResponse::json(200, dashscope_ok_json("too late"))
                    .with_delay(Duration::from_secs(5))
            } else {
                *hdr_bg.lock().unwrap() = req.headers;
                *body_bg.lock().unwrap() =
                    serde_json::from_slice(&req.body).unwrap_or(serde_json::Value::Null);
                MockHttpResponse::json(200, r#"{"output":{"text":"重试命中健康节点"}}"#)
            }
        })
        .await;

        let timings = AsrTimings {
            interim_timeout: Duration::from_secs(2),
            final_budget: Duration::from_millis(1_500),
            final_attempt_timeout: Duration::from_millis(180),
            final_retry_backoffs_ms: [20, 40],
            default_rate_limit_cooldown_ms: 500,
        };
        let refiner = CloudAsrRefiner::with_timings(
            AsrSessionConfig {
                base_url,
                api_key: "sk-key-123".into(),
                model: DEFAULT_CLOUD_ASR_MODEL.into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::new(AtomicBool::new(false)),
            timings,
        )
        .unwrap();

        let started = Instant::now();
        let res = refiner
            .refine_pcm_for_segment(
                "seg-000001",
                &vec![400i16; 3_200],
                "前文高精上下文",
                &CancellationToken::new(),
            )
            .await;
        let elapsed = started.elapsed();

        assert!(
            matches!(res, CloudRefineResult::Ok { ref text, .. } if text == "重试命中健康节点"),
            "unexpected outcome: {res:?}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(
            elapsed < Duration::from_millis(900),
            "retry should bypass hung node well within budget, took {elapsed:?}"
        );

        // Verify wire headers and request JSON contract (no language key, enable_itn=true).
        let hdrs = captured_headers.lock().unwrap();
        assert_eq!(
            hdrs.get("x-dashscope-sse").map(String::as_str),
            Some("disable")
        );
        assert_eq!(
            hdrs.get("authorization").map(String::as_str),
            Some("Bearer sk-key-123")
        );
        let body = captured_body.lock().unwrap();
        assert_eq!(body["model"], DEFAULT_CLOUD_ASR_MODEL);
        assert_eq!(body["parameters"]["format"], "wav");
        assert_eq!(body["parameters"]["sample_rate"], "16000");
        assert_eq!(body["parameters"]["asr_options"]["enable_itn"], true);
        assert!(body["parameters"]["asr_options"].get("language").is_none());
        assert_eq!(body["input"]["messages"][0]["role"], "system");
        assert_eq!(
            body["input"]["messages"][0]["content"][0]["text"],
            "前文高精上下文"
        );

        stop.cancel();
        let _ = srv.await;
    }

    #[tokio::test]
    async fn cloud_refiner_http_413_bisects_valley_and_halves_hard_cap() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_bg = Arc::clone(&calls);

        let (base_url, _conns, stop, srv) = spawn_mock_asr_server(move |_| {
            let n = calls_bg.fetch_add(1, Ordering::SeqCst) + 1;
            match n {
                1 => MockHttpResponse::json(413, r#"{"message":"payload too large"}"#),
                2 => MockHttpResponse::json(200, dashscope_ok_json("Hello")),
                3 => MockHttpResponse::json(200, dashscope_ok_json("World")),
                _ => MockHttpResponse::json(500, "unexpected"),
            }
        })
        .await;

        let hard_cap = Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS));
        let refiner = CloudAsrRefiner::new_with_isolated_cooldown(
            AsrSessionConfig {
                base_url,
                api_key: "sk-test".into(),
                model: DEFAULT_CLOUD_ASR_MODEL.into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::clone(&hard_cap),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();

        let res = refiner
            .refine_pcm(&vec![250i16; 16_000], "", &CancellationToken::new())
            .await;
        match res {
            CloudRefineResult::Ok {
                text,
                payload_too_large_msg,
                new_hard_cap_ms,
            } => {
                assert_eq!(text, "Hello World");
                assert!(payload_too_large_msg.is_some());
                assert_eq!(new_hard_cap_ms, Some(MIN_HARD_CAP_MS));
            }
            other => panic!("expected Ok after 413 split, got {other:?}"),
        }
        assert_eq!(hard_cap.load(Ordering::Acquire), MIN_HARD_CAP_MS);
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        stop.cancel();
        let _ = srv.await;
    }

    #[tokio::test]
    async fn cloud_refiner_429_cooldown_and_concurrent_401_single_circuit_breaker() {
        // Part A: 429 cooldown with Retry-After and retry recovery.
        let calls_429 = Arc::new(AtomicUsize::new(0));
        let c429_bg = Arc::clone(&calls_429);
        let (base_429, _conns, stop_429, srv_429) = spawn_mock_asr_server(move |_| {
            let n = c429_bg.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                MockHttpResponse::json(429, r#"{"message":"rate limited"}"#)
                    .with_header("Retry-After", "0.1")
            } else {
                MockHttpResponse::json(200, r#"{"output":{"sentence":{"text":"限流后恢复"}}}"#)
            }
        })
        .await;

        let refiner_429 = CloudAsrRefiner::new_with_isolated_cooldown(
            AsrSessionConfig {
                base_url: base_429,
                api_key: "sk-test".into(),
                model: DEFAULT_CLOUD_ASR_MODEL.into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        let r = refiner_429
            .refine_pcm(&vec![100i16; 3_200], "", &CancellationToken::new())
            .await;
        assert!(matches!(r, CloudRefineResult::Ok { ref text, .. } if text == "限流后恢复"));
        assert!(refiner_429.cooldown_until_ms().load(Ordering::Acquire) > 0);
        stop_429.cancel();
        let _ = srv_429.await;

        // Part B: 3 concurrent 401 calls -> exactly 1 FatalConfig, 2 Fallback, paused=true.
        let (base_401, _conns, stop_401, srv_401) = spawn_mock_asr_server(|_| {
            MockHttpResponse::json(401, r#"{"code":"InvalidApiKey","message":"bad key"}"#)
                .with_delay(Duration::from_millis(30))
        })
        .await;
        let paused = Arc::new(AtomicBool::new(false));
        let refiner_401 = CloudAsrRefiner::new_with_isolated_cooldown(
            AsrSessionConfig {
                base_url: base_401,
                api_key: "sk-bad".into(),
                model: DEFAULT_CLOUD_ASR_MODEL.into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::clone(&paused),
        )
        .unwrap();

        let mut handles = Vec::new();
        for _ in 0..3 {
            let rf = refiner_401.clone();
            handles.push(tokio::spawn(async move {
                rf.refine_pcm(&vec![100i16; 3_200], "", &CancellationToken::new())
                    .await
            }));
        }
        let mut fatal_count = 0usize;
        let mut fallback_count = 0usize;
        for h in handles {
            match h.await.unwrap() {
                CloudRefineResult::FatalConfig { code, .. } => {
                    assert_eq!(code, ERR_ASR_AUTH_FAILED);
                    fatal_count += 1;
                }
                CloudRefineResult::Fallback { .. } => fallback_count += 1,
                other => panic!("unexpected result: {other:?}"),
            }
        }
        assert_eq!(fatal_count, 1);
        assert_eq!(fallback_count, 2);
        assert!(refiner_401.is_paused());

        stop_401.cancel();
        let _ = srv_401.await;
    }

    #[tokio::test]
    async fn background_sem3_and_foreground_sem2_are_isolated() {
        let (base_url, _conns, stop, srv) = spawn_mock_asr_server(|req| {
            let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
            let is_bg = body["input"]["messages"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|m| m["content"][0]["text"].as_str())
                == Some("BG_SLOW");
            if is_bg {
                MockHttpResponse::json(200, dashscope_ok_json("bg"))
                    .with_delay(Duration::from_millis(350))
            } else {
                MockHttpResponse::json(200, dashscope_ok_json("fg_fast"))
            }
        })
        .await;

        let bg_refiner = CloudAsrRefiner::new_with_isolated_cooldown(
            AsrSessionConfig {
                base_url,
                api_key: "sk-test".into(),
                model: DEFAULT_CLOUD_ASR_MODEL.into(),
                language: None,
                hotwords: Vec::new(),
            },
            Arc::new(AtomicU64::new(INITIAL_HARD_CAP_MS)),
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        let fg_refiner = bg_refiner.new_foreground_sibling();

        // Saturate all 3 permits on bg_refiner.
        let mut bg_tasks = Vec::new();
        for _ in 0..CLOUD_ASR_MAX_CONCURRENCY {
            let rf = bg_refiner.clone();
            bg_tasks.push(tokio::spawn(async move {
                rf.refine_pcm(&vec![100i16; 3_200], "BG_SLOW", &CancellationToken::new())
                    .await
            }));
        }
        tokio::time::sleep(Duration::from_millis(25)).await;

        // Foreground Branch B (Semaphore(2)) must finish quickly without waiting on Branch A.
        let fg_start = Instant::now();
        let fg_pcm = vec![100i16; 3_200];
        let fg_cancel = CancellationToken::new();
        let (fg1, fg2) = tokio::join!(
            fg_refiner.refine_pcm(&fg_pcm, "FG", &fg_cancel),
            fg_refiner.refine_pcm(&fg_pcm, "FG", &fg_cancel),
        );
        let fg_elapsed = fg_start.elapsed();
        assert!(matches!(fg1, CloudRefineResult::Ok { ref text, .. } if text == "fg_fast"));
        assert!(matches!(fg2, CloudRefineResult::Ok { ref text, .. } if text == "fg_fast"));
        assert!(
            fg_elapsed < Duration::from_millis(200),
            "foreground Branch-B was blocked by Branch-A saturation ({fg_elapsed:?})"
        );

        for t in bg_tasks {
            let r = t.await.unwrap();
            assert!(matches!(r, CloudRefineResult::Ok { ref text, .. } if text == "bg"));
        }

        stop.cancel();
        let _ = srv.await;
    }

    #[tokio::test]
    async fn cloud_only_asr_actor_emits_interim_and_strictly_ordered_finals() {
        let req_seq = Arc::new(AtomicUsize::new(0));
        let seq_bg = Arc::clone(&req_seq);

        let (base_url, _conns, stop, srv) = spawn_mock_asr_server(move |_| {
            let n = seq_bg.fetch_add(1, Ordering::SeqCst) + 1;
            match n {
                // Interim for seg-000001
                1 => MockHttpResponse::json(200, dashscope_ok_json("第一句预览")),
                // Final for seg-000001 returns SLOWER than seg-000002 to verify strict ordering
                2 => MockHttpResponse::json(200, dashscope_ok_json("第一句完整文本"))
                    .with_delay(Duration::from_millis(140)),
                // Final for seg-000002 returns immediately
                3 => MockHttpResponse::json(200, dashscope_ok_json("第二句完整文本")),
                _ => MockHttpResponse::json(200, dashscope_ok_json("extra")),
            }
        })
        .await;

        let actor = AsrActor::new_with_isolated_cooldown(AsrSessionConfig {
            base_url,
            api_key: "sk-test".into(),
            model: DEFAULT_CLOUD_ASR_MODEL.into(),
            language: None,
            hotwords: Vec::new(),
})
        .unwrap();

        let (in_tx, in_rx) = mpsc::channel(32);
        let (ctx_tx, ctx_rx) = mpsc::channel(8);
        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let cancel = CancellationToken::new();

        let actor_task = tokio::spawn(actor.run(in_rx, ctx_rx, ev_tx, cancel.clone()));

        ctx_tx
            .send(AsrContextUpdate {
                recent_texts: vec!["上一句字幕".into()],
            })
            .await
            .unwrap();

        // Segment 1: feed 640 ms (>= 600 ms interim threshold), wait for interim, then end.
        in_tx.send(AsrInput::SpeechStart).await.unwrap();
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![300i16; 10_240],
            })
            .await
            .unwrap();

        let first_ev = tokio::time::timeout(Duration::from_secs(2), ev_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            first_ev,
            AsrEvent::Interim {
                segment_id: "seg-000001".into(),
                revision: 0,
                text: "第一句预览".into(),
            }
        );

        in_tx
            .send(AsrInput::SpeechEnd {
                trim_tail_samples: 0,
                split_tail_samples: 0,
            })
            .await
            .unwrap();

        // Segment 2 immediately follows; its final finishes before seg-000001's final.
        in_tx.send(AsrInput::SpeechStart).await.unwrap();
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![300i16; 4_800],
            })
            .await
            .unwrap();
        in_tx
            .send(AsrInput::SpeechEnd {
                trim_tail_samples: 0,
                split_tail_samples: 0,
            })
            .await
            .unwrap();

        // Close input to trigger graceful drain.
        drop(in_tx);
        drop(ctx_tx);

        let mut finals = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            if let AsrEvent::UtteranceFinal {
                segment_id,
                revision,
                text,
            } = ev
            {
                finals.push((segment_id, revision, text));
            }
        }
        actor_task.await.unwrap();

        assert_eq!(
            finals,
            vec![
                ("seg-000001".into(), 100, "第一句完整文本".into()),
                ("seg-000002".into(), 100, "第二句完整文本".into()),
            ]
        );

        stop.cancel();
        let _ = srv.await;
    }

    #[test]
    fn http_error_classification_covers_auth_model_data_uri_and_429() {
        let empty_hdrs = reqwest::header::HeaderMap::new();
        assert!(matches!(
            classify_http_error(StatusCode::UNAUTHORIZED, &empty_hdrs, r#"{"message":"bad key"}"#),
            AsrHttpError::Fatal { code: ERR_ASR_AUTH_FAILED, .. }
        ));
        assert!(matches!(
            classify_http_error(StatusCode::PAYMENT_REQUIRED, &empty_hdrs, r#"{"message":"quota"}"#),
            AsrHttpError::Fatal { code: ERR_ASR_AUTH_FAILED, .. }
        ));
        assert!(matches!(
            classify_http_error(StatusCode::FORBIDDEN, &empty_hdrs, r#"{"message":"denied"}"#),
            AsrHttpError::Fatal { code: ERR_ASR_AUTH_FAILED, .. }
        ));
        assert!(matches!(
            classify_http_error(StatusCode::NOT_FOUND, &empty_hdrs, r#"{"message":"not found"}"#),
            AsrHttpError::Fatal { code: ERR_ASR_MODEL_INVALID, .. }
        ));
        assert!(matches!(
            classify_http_error(
                StatusCode::BAD_REQUEST,
                &empty_hdrs,
                r#"{"code":"ModelNotFound","message":"model does not exist"}"#
            ),
            AsrHttpError::Fatal { code: ERR_ASR_MODEL_INVALID, .. }
        ));
        assert!(matches!(
            classify_http_error(
                StatusCode::BAD_REQUEST,
                &empty_hdrs,
                r#"{"code":"InvalidAudioUrl","message":"data: URI base64 is not supported"}"#
            ),
            AsrHttpError::Fatal { code: ERR_ASR_DATA_URI_UNSUPPORTED, .. }
        ));
        // Generic HTTP 400 (bad JSON / DataInspectionFailed / InvalidParameter) is a
        // SINGLE-SEGMENT rejection and must never pause cloud ASR for the session.
        assert!(matches!(
            classify_http_error(StatusCode::BAD_REQUEST, &empty_hdrs, r#"{"message":"bad json"}"#),
            AsrHttpError::PerSegmentRejected { code: ERR_ASR_BAD_REQUEST, .. }
        ));
        assert!(matches!(
            classify_http_error(
                StatusCode::BAD_REQUEST,
                &empty_hdrs,
                r#"{"code":"DataInspectionFailed","message":"inappropriate content"}"#
            ),
            AsrHttpError::PerSegmentRejected { code: ERR_ASR_BAD_REQUEST, .. }
        ));
        assert!(matches!(
            classify_http_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                &empty_hdrs,
                r#"{"code":"InvalidParameter","message":"unprocessable"}"#
            ),
            AsrHttpError::PerSegmentRejected { code: ERR_ASR_BAD_REQUEST, .. }
        ));
        // Explicit global auth/billing codes wrapped in HTTP 400 remain fatal.
        assert!(matches!(
            classify_http_error(
                StatusCode::BAD_REQUEST,
                &empty_hdrs,
                r#"{"code":"InvalidApiKey","message":"bad key"}"#
            ),
            AsrHttpError::Fatal { code: ERR_ASR_AUTH_FAILED, .. }
        ));
        assert!(matches!(
            classify_http_error(
                StatusCode::BAD_REQUEST,
                &empty_hdrs,
                r#"{"code":"Arrearage","message":"account is in arrears"}"#
            ),
            AsrHttpError::Fatal { code: ERR_ASR_AUTH_FAILED, .. }
        ));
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
    }

    #[tokio::test]
    async fn per_segment_400_falls_back_without_pausing_and_next_segment_refines() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);

        let (base_url, _conns, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
            let n = hits_bg.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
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

        match refiner
            .refine_pcm_for_segment("seg-000001", &pcm, "", &cancel)
            .await
        {
            CloudRefineResult::Fallback { reason } => {
                assert!(reason.contains(ERR_ASR_BAD_REQUEST), "reason={reason}");
                assert!(reason.contains("DataInspectionFailed"), "reason={reason}");
            }
            other => panic!("generic 400 must produce Fallback, got {other:?}"),
        }
        assert!(!refiner.is_paused());
        assert!(!paused.load(Ordering::Acquire));

        let second = refiner
            .refine_pcm_for_segment("seg-000002", &pcm, "", &cancel)
            .await;
        assert_eq!(
            second,
            CloudRefineResult::Ok {
                text: "下一句正常识别".into(),
                payload_too_large_msg: None,
                new_hard_cap_ms: None,
            }
        );
        assert_eq!(hits.load(Ordering::SeqCst), 2);
        stop_srv.cancel();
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
            let (base_url, _conns, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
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
        let (base_url, _conns, stop_srv, _srv) = spawn_mock_asr_server(move |_req| {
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
        let (base_url, _conns, stop_srv, _srv) = spawn_mock_asr_server(move |req| {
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

        in_tx.send(AsrInput::SpeechStart).await.unwrap();
        in_tx
            .send(AsrInput::AudioChunk {
                pcm_s16le: vec![100; 16_000],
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
