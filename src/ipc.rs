//! Unified short-path Unix Domain Socket NDJSON IPC server (`<DARWIN_USER_TEMP_DIR>/st-v1/s.sock`,
//! `<= 103 B`, `0700`/`0600`), single-instance `flock` (`st-v1/helper.lock`, with 20 ms × 500 ms
//! bounded handoff retry), `SO_NOSIGPIPE`, in-place `EINTR` non-blocking read/write retries,
//! and immediate `EOF`/`EPIPE` client-disconnect detection.
//!
//! Zero internal module dependencies.

use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::net::UnixListener as StdUnixListener;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::de::{self, DeserializeOwned};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Unified short-path subdirectory under `DARWIN_USER_TEMP_DIR`.
pub const IPC_SUBDIR: &str = "st-v1";
pub const IPC_SUBDIR_NAME: &str = IPC_SUBDIR;

/// Short-path UDS socket filename (full path `<= 103` UTF-8 bytes on macOS `sun_path`).
pub const IPC_SOCKET_NAME: &str = "s.sock";
pub const IPC_SOCKET_FILE_NAME: &str = IPC_SOCKET_NAME;

/// Single-instance `flock` lock filename inside [`IPC_SUBDIR`].
pub const IPC_LOCK_NAME: &str = "helper.lock";
pub const IPC_LOCK_FILE_NAME: &str = IPC_LOCK_NAME;

/// macOS `sockaddr_un.sun_path` safe maximum length excluding NUL terminator.
pub const MAX_SUN_PATH_BYTES: usize = 103;

/// Directory permissions (`0700`) and socket permissions (`0600`).
pub const IPC_DIR_MODE: u32 = 0o700;
pub const IPC_SOCKET_MODE: u32 = 0o600;

/// Bounded `flock` retry budget during clean helper handoff (ADV-02: 20 ms step, up to 500 ms).
pub const DEFAULT_LOCK_RETRY_STEP: Duration = Duration::from_millis(20);
pub const DEFAULT_LOCK_RETRY_MAX_WAIT: Duration = Duration::from_millis(500);

/// Wire protocol version carried in `hello` / `hello_ack`.
pub const PROTOCOL_VERSION: u32 = 1;

const MAX_INBOUND_LINE_BYTES: usize = 1024 * 1024;
const MAX_OUTBOUND_BUFFER_BYTES: usize = 4 * 1024 * 1024;
const READ_CHUNK_BYTES: usize = 16 * 1024;

/// Standardized `ServerEvent::Error.code` constants combining v1 (`mic`) + v2 (`audio`)
/// + unified multi-mode codes.
pub mod error_code {
    // Mic (v1) TCC & audio codes
    pub const TCC_MIC_DENIED: &str = "tcc_mic_denied";
    pub const TCC_TAP_SILENT_ZERO: &str = "tcc_tap_silent_zero";

    // Audio (v2) Tap & GTCRN codes
    pub const TAP_SILENT_ZERO: &str = "tap_silent_zero";
    pub const TAP_TARGET_EXITED: &str = "tap_target_exited";
    pub const GTCRN_UNAVAILABLE: &str = "gtcrn_unavailable";

    // Shared ASR / Corrector / Hardware codes
    pub const LOCAL_ASR_UNAVAILABLE: &str = "local_asr_unavailable";
    pub const AUDIO_DEVICE_ERROR: &str = "audio_device_error";
    pub const ASR_AUTH_FAILED: &str = "asr_auth_failed";
    pub const ASR_MODEL_INVALID: &str = "asr_model_invalid";
    pub const ASR_DATA_URI_UNSUPPORTED: &str = "asr_data_uri_unsupported";
    pub const ASR_BAD_REQUEST: &str = "asr_bad_request";
    pub const ASR_PAYLOAD_TOO_LARGE: &str = "asr_payload_too_large";
    pub const ASR_REQUEST_FAILED: &str = "asr_request_failed";
    /// Global cloud ASR circuit-breaker tripped (401/403/billing/model config). Emacs renders
    /// this non-fatal code as `[MIC·ASR-OFF]` / `[AUDIO·ASR-OFF]` in the mode line instead of
    /// silently black-holing every subsequent utterance.
    pub const ASR_PAUSED: &str = "asr_paused";
    /// The local Apple Silicon MLX `Qwen3-ASR` sidecar could not be started (missing venv/script,
    /// handshake failure, timeout). Emacs treats this as a non-fatal hint: the Helper has already
    /// fallen back to the cloud gateway, or to the pure local Paraformer pipeline when no key is
    /// configured.
    pub const MLX_UNAVAILABLE: &str = "mlx_unavailable";
    pub const CORRECTOR_UNREACHABLE: &str = "corrector_unreachable";
    pub const CORRECTOR_AUTH_FAILED: &str = "corrector_auth_failed";
    pub const CORRECTOR_MODEL_MISSING: &str = "corrector_model_missing";
    pub const CORRECTOR_BAD_REQUEST: &str = "corrector_bad_request";
    pub const INTERNAL_ERROR: &str = "internal_error";

    // Unified multi-mode lifecycle & degradation codes
    pub const SESSION_CONFLICT: &str = "session_conflict";
    pub const MODELS_MISSING: &str = "models_missing";
    pub const OFFLINE_DEGRADED: &str = "offline_degraded";
}

/// Errors produced while resolving IPC paths, acquiring `flock`, or binding/running UDS.
#[derive(Debug, Error)]
pub enum IpcError {
    #[error("confstr(_CS_DARWIN_USER_TEMP_DIR) failed or returned empty path")]
    DarwinTempDirUnavailable,
    #[error("UDS socket path exceeds {MAX_SUN_PATH_BYTES} UTF-8 bytes ({len} bytes): {path}")]
    SocketPathTooLong { path: String, len: usize },
    #[error("UDS socket path is not valid UTF-8")]
    SocketPathNotUtf8,
    #[error("another StenelHelper instance holds helper.lock")]
    LockHeld,
    #[error("failed to create or secure IPC directory: {0}")]
    DirSetup(io::Error),
    #[error("failed to open or lock helper.lock: {0}")]
    LockIo(io::Error),
    #[error("failed to bind UDS socket: {0}")]
    Bind(io::Error),
    #[error("failed to set socket permissions: {0}")]
    Permission(io::Error),
    #[error("UDS runtime error: {0}")]
    Runtime(io::Error),
}

/// Validated paths for the IPC directory (`0700`), lock file, and UDS socket (`0600`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcPaths {
    pub dir: PathBuf,
    pub socket_path: PathBuf,
    pub lock_path: PathBuf,
}

impl IpcPaths {
    /// Resolve macOS user-private temp dir via `confstr(_CS_DARWIN_USER_TEMP_DIR)`
    /// and construct `<DARWIN_USER_TEMP_DIR>st-v1/{s.sock,helper.lock}`.
    pub fn from_default_temp_dir() -> Result<Self, IpcError> {
        let base = resolve_darwin_user_temp_dir()?;
        Self::from_base_dir(base)
    }

    /// Construct `<base_dir>/st-v1/{s.sock,helper.lock}` and assert socket path UTF-8 len `<= 103`.
    pub fn from_base_dir(base_dir: impl AsRef<Path>) -> Result<Self, IpcError> {
        Self::from_socket_dir(base_dir.as_ref().join(IPC_SUBDIR))
    }

    /// Construct `<dir>/{s.sock,helper.lock}` directly and assert socket path UTF-8 len `<= 103`.
    pub fn from_socket_dir(dir: impl AsRef<Path>) -> Result<Self, IpcError> {
        let dir = dir.as_ref().to_path_buf();
        let socket_path = dir.join(IPC_SOCKET_NAME);
        let lock_path = dir.join(IPC_LOCK_NAME);
        validate_socket_path(&socket_path)?;
        Ok(Self {
            dir,
            socket_path,
            lock_path,
        })
    }
}

/// Resolve default unified UDS socket & lock paths under `DARWIN_USER_TEMP_DIR/st-v1`.
pub fn resolve_ipc_paths() -> Result<IpcPaths, IpcError> {
    IpcPaths::from_default_temp_dir()
}

/// Validate that a UDS path is valid UTF-8 and fits macOS `sun_path` (`<= 103` bytes).
pub fn validate_socket_path(socket_path: &Path) -> Result<(), IpcError> {
    let Some(s) = socket_path.to_str() else {
        return Err(IpcError::SocketPathNotUtf8);
    };
    let len = s.len();
    if len > MAX_SUN_PATH_BYTES {
        return Err(IpcError::SocketPathTooLong {
            path: s.to_owned(),
            len,
        });
    }
    Ok(())
}

/// Resolve macOS per-user private temp directory (`0700`) via `libc::confstr`.
#[cfg(target_os = "macos")]
pub fn resolve_darwin_user_temp_dir() -> Result<PathBuf, IpcError> {
    let required = unsafe { libc::confstr(libc::_CS_DARWIN_USER_TEMP_DIR, std::ptr::null_mut(), 0) };
    if required == 0 {
        return Err(IpcError::DarwinTempDirUnavailable);
    }

    let mut buf = vec![0u8; required];
    let written = unsafe {
        libc::confstr(
            libc::_CS_DARWIN_USER_TEMP_DIR,
            buf.as_mut_ptr().cast::<libc::c_char>(),
            buf.len(),
        )
    };
    if written == 0 || written > buf.len() {
        return Err(IpcError::DarwinTempDirUnavailable);
    }

    let slice = &buf[..written];
    let trimmed = slice.split(|&b| b == 0).next().unwrap_or(&[]);
    if trimmed.is_empty() {
        return Err(IpcError::DarwinTempDirUnavailable);
    }

    let path_str = std::str::from_utf8(trimmed).map_err(|_| IpcError::SocketPathNotUtf8)?;
    Ok(PathBuf::from(path_str))
}

#[cfg(not(target_os = "macos"))]
pub fn resolve_darwin_user_temp_dir() -> Result<PathBuf, IpcError> {
    Ok(std::env::temp_dir())
}

/// Exclusive non-blocking `flock` guard held for the lifetime of the Helper instance.
#[derive(Debug)]
pub struct InstanceLock {
    _file: File,
}

impl InstanceLock {
    /// Single non-blocking `LOCK_EX | LOCK_NB` acquisition attempt (retrying in-place on `EINTR`).
    pub fn acquire(lock_path: &Path) -> Result<Self, IpcError> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .mode(IPC_SOCKET_MODE)
            .open(lock_path)
            .map_err(IpcError::LockIo)?;

        loop {
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc == 0 {
                return Ok(Self { _file: file });
            }
            let err = io::Error::last_os_error();
            if err.kind() == ErrorKind::Interrupted {
                continue;
            }
            if err.kind() == ErrorKind::WouldBlock
                || err.raw_os_error() == Some(libc::EWOULDBLOCK)
            {
                return Err(IpcError::LockHeld);
            }
            return Err(IpcError::LockIo(err));
        }
    }

    /// Bounded retry `LOCK_EX | LOCK_NB` acquisition for clean helper process handoff (ADV-02).
    pub fn acquire_with_retry(
        lock_path: &Path,
        max_wait: Duration,
        step: Duration,
    ) -> Result<Self, IpcError> {
        let deadline = Instant::now() + max_wait;
        loop {
            match Self::acquire(lock_path) {
                Ok(lock) => return Ok(lock),
                Err(IpcError::LockHeld) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Err(IpcError::LockHeld);
                    }
                    let sleep_for = step.min(deadline.saturating_duration_since(now));
                    if !sleep_for.is_zero() {
                        std::thread::sleep(sleep_for);
                    }
                }
                Err(other) => return Err(other),
            }
        }
    }
}

fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + DeserializeOwned,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

// ============================================================================
// Wire Protocol Types (Unified Multi-Mode NDJSON)
// ============================================================================

/// Active capture/pipeline mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionMode {
    #[serde(rename = "mic")]
    Mic,
    #[serde(rename = "audio")]
    Audio,
}

/// Process Tap capture target selection mode matching `STENEL_TARGET_*` C ABI constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetMode {
    #[default]
    GlobalExcludeSelf,
    BundleIds,
    Pids,
}

impl TargetMode {
    #[inline]
    pub const fn to_c_abi_mode(self) -> u32 {
        match self {
            TargetMode::GlobalExcludeSelf => 0,
            TargetMode::BundleIds => 1,
            TargetMode::Pids => 2,
        }
    }
}

/// Process Tap target filter payload paired with [`TargetMode`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum TargetFilter {
    #[default]
    None,
    BundleIds(Vec<String>),
    Pids(Vec<u32>),
}

impl TargetFilter {
    pub fn to_c_abi_json(&self) -> String {
        match self {
            TargetFilter::None => String::new(),
            TargetFilter::BundleIds(ids) => serde_json::to_string(ids).unwrap_or_default(),
            TargetFilter::Pids(pids) => serde_json::to_string(pids).unwrap_or_default(),
        }
    }

    fn normalize_for_mode(self, mode: TargetMode) -> Self {
        match (mode, self) {
            (TargetMode::GlobalExcludeSelf, _) => TargetFilter::None,
            (TargetMode::BundleIds, TargetFilter::None) => TargetFilter::BundleIds(Vec::new()),
            (TargetMode::Pids, TargetFilter::None) => TargetFilter::Pids(Vec::new()),
            (_, other) => other,
        }
    }
}

impl Serialize for TargetFilter {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            TargetFilter::None => serializer.serialize_none(),
            TargetFilter::BundleIds(ids) => ids.serialize(serializer),
            TargetFilter::Pids(pids) => pids.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for TargetFilter {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let val = serde_json::Value::deserialize(deserializer)?;
        parse_target_filter_value(val).map_err(de::Error::custom)
    }
}

fn parse_target_filter_value(val: serde_json::Value) -> Result<TargetFilter, String> {
    match val {
        serde_json::Value::Null => Ok(TargetFilter::None),
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(TargetFilter::None);
            }
            let inner: serde_json::Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("invalid JSON in target_filter string: {e}"))?;
            match inner {
                serde_json::Value::Array(_) | serde_json::Value::Null => {
                    parse_target_filter_value(inner)
                }
                _ => Err("target_filter JSON string must encode an array or null".to_owned()),
            }
        }
        serde_json::Value::Array(arr) => {
            if arr.is_empty() {
                return Ok(TargetFilter::None);
            }
            if arr.iter().all(|v| v.is_string()) {
                let ids = arr
                    .into_iter()
                    .map(|v| v.as_str().unwrap().to_owned())
                    .collect();
                return Ok(TargetFilter::BundleIds(ids));
            }
            if arr.iter().all(|v| v.as_u64().is_some()) {
                let mut pids = Vec::with_capacity(arr.len());
                for v in arr {
                    let n = v.as_u64().unwrap();
                    let pid =
                        u32::try_from(n).map_err(|_| format!("PID out of u32 range: {n}"))?;
                    pids.push(pid);
                }
                return Ok(TargetFilter::Pids(pids));
            }
            Err(
                "target_filter array must contain exclusively strings (bundle_ids) or u32 integers (pids)"
                    .to_owned(),
            )
        }
        other => Err(format!(
            "target_filter must be null, array, or JSON string; got {other}"
        )),
    }
}

/// Tagged Process Tap capture target specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum CaptureTarget {
    GlobalExcludeSelf,
    BundleIds { bundle_ids: Vec<String> },
    Pids { pids: Vec<u32> },
}

impl CaptureTarget {
    pub fn from_mode_and_filter(mode: TargetMode, filter: &TargetFilter) -> Self {
        match (mode, filter) {
            (TargetMode::GlobalExcludeSelf, _) => CaptureTarget::GlobalExcludeSelf,
            (TargetMode::BundleIds, TargetFilter::BundleIds(ids)) => CaptureTarget::BundleIds {
                bundle_ids: ids.clone(),
            },
            (TargetMode::BundleIds, _) => CaptureTarget::BundleIds {
                bundle_ids: Vec::new(),
            },
            (TargetMode::Pids, TargetFilter::Pids(pids)) => {
                CaptureTarget::Pids { pids: pids.clone() }
            }
            (TargetMode::Pids, _) => CaptureTarget::Pids { pids: Vec::new() },
        }
    }

    pub fn to_mode_and_filter(&self) -> (TargetMode, TargetFilter) {
        match self {
            CaptureTarget::GlobalExcludeSelf => (TargetMode::GlobalExcludeSelf, TargetFilter::None),
            CaptureTarget::BundleIds { bundle_ids } => (
                TargetMode::BundleIds,
                TargetFilter::BundleIds(bundle_ids.clone()),
            ),
            CaptureTarget::Pids { pids } => (TargetMode::Pids, TargetFilter::Pids(pids.clone())),
        }
    }

    pub fn to_c_abi_args(&self) -> (u32, String) {
        let (mode, filter) = self.to_mode_and_filter();
        (mode.to_c_abi_mode(), filter.to_c_abi_json())
    }
}

/// Active audio-producing process entry returned to Emacs for audio target selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioProcessInfo {
    pub pid: u32,
    pub bundle_id: Option<String>,
    pub name: String,
    pub executable: Option<String>,
    pub is_running_output: bool,
}

pub fn serialize_audio_processes(list: &[AudioProcessInfo]) -> Result<String, serde_json::Error> {
    serde_json::to_string(list)
}

pub fn parse_audio_processes(raw_json: &str) -> Result<Vec<AudioProcessInfo>, serde_json::Error> {
    serde_json::from_str(raw_json)
}

/// Requested ASR backend for a session.
///
/// `Auto` (the default) probes the local MLX installation with a sub-millisecond filesystem check:
/// installed -> local MLX `Qwen3-ASR`; otherwise -> the cloud gateway. `Mlx` forces the local
/// sidecar (a failure surfaces a non-fatal `mlx_unavailable` error and falls back), and `Cloud`
/// never touches MLX at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsrBackend {
    #[default]
    Auto,
    Mlx,
    Cloud,
}

/// `status.asr_backend` label for the local Apple Silicon Metal GPU `Qwen3-ASR` sidecar.
pub const ASR_BACKEND_MLX: &str = "mlx";

/// `status.asr_backend` label for the cloud DashScope-compatible gateway.
pub const ASR_BACKEND_CLOUD: &str = "cloud";

/// `status.asr_backend` label for the pure-local offline Paraformer pipeline (no cloud key).
pub const ASR_BACKEND_LOCAL_ONLY: &str = "local_only";

/// ASR section of `start_session`.
///
/// Every field is `#[serde(default)]` so pre-existing Emacs clients that only send `model` keep
/// deserializing byte-for-byte identically (100% backward compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StartAsrConfig {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub backend: AsrBackend,
    #[serde(default)]
    pub mlx_model: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub hotwords_path: Option<String>,
    #[serde(default)]
    pub hotwords: Vec<String>,
}

/// Corrector section of `start_session` (`model: null` disables D4 LLM correction).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StartCorrectorConfig {
    #[serde(default)]
    pub model: Option<String>,
}

/// Provenance tag for a read-only mic context entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextOrigin {
    User,
    Corrected,
    Asr,
}

/// Single finalized context entry sent by Emacs in `mic` `start_session` or `context_snapshot`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextEntry {
    pub segment_id: String,
    pub origin: ContextOrigin,
    pub text: String,
}

/// Emacs -> Helper NDJSON control & context commands (7 message types).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClientCommand {
    Hello {
        req_id: String,
        client_version: String,
    },
    StartSession {
        session_id: String,
        mode: SessionMode,
        asr: StartAsrConfig,
        corrector: StartCorrectorConfig,
        models_dir: Option<String>,
        credentials_path: Option<String>,
        initial_context: Vec<ContextEntry>,
        target_mode: TargetMode,
        target_filter: TargetFilter,
    },
    StopSession {
        session_id: String,
        drain_corrections: bool,
    },
    ContextSnapshot {
        session_id: String,
        entries: Vec<ContextEntry>,
    },
    ListAudioProcesses {
        req_id: String,
    },
    UpdateTargets {
        session_id: String,
        target_mode: TargetMode,
        target_filter: TargetFilter,
    },
    Shutdown {
        req_id: String,
        reason: String,
    },
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientCommandSerialize<'a> {
    Hello {
        req_id: &'a str,
        client_version: &'a str,
    },
    StartSession {
        session_id: &'a str,
        mode: SessionMode,
        asr: &'a StartAsrConfig,
        corrector: &'a StartCorrectorConfig,
        #[serde(skip_serializing_if = "Option::is_none")]
        models_dir: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        credentials_path: Option<&'a str>,
        #[serde(skip_serializing_if = "slice_is_empty")]
        initial_context: &'a [ContextEntry],
        target_mode: TargetMode,
        target_filter: &'a TargetFilter,
    },
    StopSession {
        session_id: &'a str,
        drain_corrections: bool,
    },
    ContextSnapshot {
        session_id: &'a str,
        entries: &'a [ContextEntry],
    },
    ListAudioProcesses {
        req_id: &'a str,
    },
    UpdateTargets {
        session_id: &'a str,
        target_mode: TargetMode,
        target_filter: &'a TargetFilter,
    },
    Shutdown {
        req_id: &'a str,
        reason: &'a str,
    },
}

fn slice_is_empty<T>(s: &&[T]) -> bool {
    s.is_empty()
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientCommandDeserialize {
    Hello {
        #[serde(default, alias = "request_id")]
        req_id: String,
        #[serde(default)]
        client_version: String,
    },
    StartSession {
        session_id: String,
        mode: SessionMode,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        asr: StartAsrConfig,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        corrector: StartCorrectorConfig,
        #[serde(default)]
        models_dir: Option<String>,
        #[serde(default)]
        credentials_path: Option<String>,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        initial_context: Vec<ContextEntry>,
        #[serde(default, alias = "target")]
        capture_target: Option<CaptureTarget>,
        #[serde(default)]
        target_mode: Option<TargetMode>,
        #[serde(default)]
        target_filter: Option<TargetFilter>,
    },
    StopSession {
        #[serde(default)]
        session_id: String,
        #[serde(default = "default_true")]
        drain_corrections: bool,
    },
    ContextSnapshot {
        session_id: String,
        #[serde(default, deserialize_with = "deserialize_null_default")]
        entries: Vec<ContextEntry>,
    },
    ListAudioProcesses {
        #[serde(default, alias = "request_id")]
        req_id: String,
    },
    UpdateTargets {
        session_id: String,
        #[serde(default, alias = "target")]
        capture_target: Option<CaptureTarget>,
        #[serde(default)]
        target_mode: Option<TargetMode>,
        #[serde(default)]
        target_filter: Option<TargetFilter>,
    },
    Shutdown {
        #[serde(default, alias = "request_id")]
        req_id: String,
        #[serde(default)]
        reason: String,
    },
}

fn default_true() -> bool {
    true
}

impl Serialize for ClientCommand {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            ClientCommand::Hello {
                req_id,
                client_version,
            } => ClientCommandSerialize::Hello {
                req_id,
                client_version,
            }
            .serialize(serializer),
            ClientCommand::StartSession {
                session_id,
                mode,
                asr,
                corrector,
                models_dir,
                credentials_path,
                initial_context,
                target_mode,
                target_filter,
            } => ClientCommandSerialize::StartSession {
                session_id,
                mode: *mode,
                asr,
                corrector,
                models_dir: models_dir.as_deref(),
                credentials_path: credentials_path.as_deref(),
                initial_context,
                target_mode: *target_mode,
                target_filter,
            }
            .serialize(serializer),
            ClientCommand::StopSession {
                session_id,
                drain_corrections,
            } => ClientCommandSerialize::StopSession {
                session_id,
                drain_corrections: *drain_corrections,
            }
            .serialize(serializer),
            ClientCommand::ContextSnapshot {
                session_id,
                entries,
            } => ClientCommandSerialize::ContextSnapshot {
                session_id,
                entries,
            }
            .serialize(serializer),
            ClientCommand::ListAudioProcesses { req_id } => {
                ClientCommandSerialize::ListAudioProcesses { req_id }.serialize(serializer)
            }
            ClientCommand::UpdateTargets {
                session_id,
                target_mode,
                target_filter,
            } => ClientCommandSerialize::UpdateTargets {
                session_id,
                target_mode: *target_mode,
                target_filter,
            }
            .serialize(serializer),
            ClientCommand::Shutdown { req_id, reason } => {
                ClientCommandSerialize::Shutdown { req_id, reason }.serialize(serializer)
            }
        }
    }
}

impl<'de> Deserialize<'de> for ClientCommand {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = ClientCommandDeserialize::deserialize(deserializer)?;
        Ok(match raw {
            ClientCommandDeserialize::Hello {
                req_id,
                client_version,
            } => ClientCommand::Hello {
                req_id,
                client_version,
            },
            ClientCommandDeserialize::StartSession {
                session_id,
                mode,
                asr,
                corrector,
                models_dir,
                credentials_path,
                initial_context,
                capture_target,
                target_mode,
                target_filter,
            } => {
                let (t_mode, t_filter) = if let Some(ct) = capture_target {
                    ct.to_mode_and_filter()
                } else {
                    let tm = target_mode.unwrap_or_default();
                    let tf = target_filter.unwrap_or_default().normalize_for_mode(tm);
                    (tm, tf)
                };
                ClientCommand::StartSession {
                    session_id,
                    mode,
                    asr,
                    corrector,
                    models_dir: models_dir.filter(|s| !s.trim().is_empty()),
                    credentials_path: credentials_path.filter(|s| !s.trim().is_empty()),
                    initial_context,
                    target_mode: t_mode,
                    target_filter: t_filter,
                }
            }
            ClientCommandDeserialize::StopSession {
                session_id,
                drain_corrections,
            } => ClientCommand::StopSession {
                session_id,
                drain_corrections,
            },
            ClientCommandDeserialize::ContextSnapshot {
                session_id,
                entries,
            } => ClientCommand::ContextSnapshot {
                session_id,
                entries,
            },
            ClientCommandDeserialize::ListAudioProcesses { req_id } => {
                ClientCommand::ListAudioProcesses { req_id }
            }
            ClientCommandDeserialize::UpdateTargets {
                session_id,
                capture_target,
                target_mode,
                target_filter,
            } => {
                let (t_mode, t_filter) = if let Some(ct) = capture_target {
                    ct.to_mode_and_filter()
                } else {
                    let tm = target_mode.unwrap_or_default();
                    let tf = target_filter.unwrap_or_default().normalize_for_mode(tm);
                    (tm, tf)
                };
                ClientCommand::UpdateTargets {
                    session_id,
                    target_mode: t_mode,
                    target_filter: t_filter,
                }
            }
            ClientCommandDeserialize::Shutdown { req_id, reason } => {
                ClientCommand::Shutdown { req_id, reason }
            }
        })
    }
}

impl ClientCommand {
    pub fn from_ndjson_line(line: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(line.trim_end_matches(['\r', '\n']))
    }

    pub fn to_ndjson_line(&self) -> Result<String, serde_json::Error> {
        let mut s = serde_json::to_string(self)?;
        s.push('\n');
        Ok(s)
    }

    pub fn capture_target(&self) -> Option<CaptureTarget> {
        match self {
            ClientCommand::StartSession {
                target_mode,
                target_filter,
                ..
            }
            | ClientCommand::UpdateTargets {
                target_mode,
                target_filter,
                ..
            } => Some(CaptureTarget::from_mode_and_filter(
                *target_mode,
                target_filter,
            )),
            _ => None,
        }
    }
}

/// Lifecycle state reported in `status`, `hello`, and `hello_ack`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionState {
    Idle,
    Starting,
    Recording,
    Draining,
    Stopped,
}

/// Microphone TCC authorization state reported in `mic` mode `status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TccMicState {
    Granted,
    Denied,
    Unknown,
}

/// Process Tap reference audio health reported in `mic` mode `status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TccTapState {
    Active,
    SilentZeroSuspected,
}

/// Process Tap capture health state reported in `audio` mode `status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TapState {
    Idle,
    Active,
    WaitingForTarget,
    SilentZeroSuspected,
}

/// Corrector subsystem health reported in `status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrectorState {
    Ready,
    Degraded,
    Disabled,
}

/// Helper -> Emacs NDJSON events.
///
/// - Pushes `Hello` immediately upon UDS accept (with `helper_version`, `executable_path`, `pid`).
/// - Replies `HelloAck` to client `hello` handshake probes (including while `draining`).
/// - Omits `start_ms`/`end_ms` strictly in `audio` mode (`Option::None`).
/// - Omits `aec_active`/`tcc_mic`/`tcc_tap` in `audio` status and `tap_state`/`target_desc`/`gtcrn_active` in `mic` status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerEvent {
    Hello {
        protocol_version: u32,
        helper_version: String,
        executable_path: String,
        pid: u32,
        state: SessionState,
        active_mode: Option<SessionMode>,
    },
    HelloAck {
        req_id: String,
        protocol_version: u32,
        helper_version: String,
        executable_path: String,
        pid: u32,
        state: SessionState,
        active_mode: Option<SessionMode>,
    },
    AudioProcesses {
        #[serde(alias = "request_id")]
        req_id: String,
        processes: Vec<AudioProcessInfo>,
    },
    Status {
        session_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mode: Option<SessionMode>,
        state: SessionState,
        corrector_state: CorrectorState,
        #[serde(default)]
        offline_local_only: bool,
        // Mic-specific fields (strictly omitted in audio mode)
        #[serde(default, skip_serializing_if = "Option::is_none")]
        aec_active: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tcc_mic: Option<TccMicState>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tcc_tap: Option<TccTapState>,
        // Audio-specific fields (strictly omitted in mic mode)
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tap_state: Option<TapState>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_desc: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gtcrn_active: Option<bool>,
        /// Which ASR backend actually serves this session: `"mlx"` / `"cloud"` /
        /// `"local_only"`. `None` (omitted from the wire JSON) while idle or before a session
        /// resolves its backend, so the protocol stays backward compatible.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        asr_backend: Option<String>,
    },
    Interim {
        session_id: String,
        segment_id: String,
        revision: u32,
        text: String,
    },
    UtteranceFinal {
        session_id: String,
        segment_id: String,
        revision: u32,
        text: String,
        will_correct: bool,
        /// Populated in `mic` mode; strictly `None` (omitted from wire JSON) in `audio` mode.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start_ms: Option<u64>,
        /// Populated in `mic` mode; strictly `None` (omitted from wire JSON) in `audio` mode.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        end_ms: Option<u64>,
    },
    Correction {
        session_id: String,
        segment_id: String,
        revision: u32,
        base_text: String,
        corrected_text: String,
        changed: bool,
        #[serde(default, alias = "discard")]
        drop: bool,
    },
    Error {
        #[serde(default)]
        session_id: Option<String>,
        code: String,
        fatal: bool,
        message: String,
    },
    ShutdownAck {
        req_id: String,
        ok: bool,
    },
}

impl ServerEvent {
    pub fn mic_status(
        session_id: String,
        state: SessionState,
        aec_active: bool,
        tcc_mic: TccMicState,
        tcc_tap: TccTapState,
        corrector_state: CorrectorState,
        offline_local_only: bool,
    ) -> Self {
        ServerEvent::Status {
            session_id,
            mode: Some(SessionMode::Mic),
            state,
            corrector_state,
            offline_local_only,
            aec_active: Some(aec_active),
            tcc_mic: Some(tcc_mic),
            tcc_tap: Some(tcc_tap),
            tap_state: None,
            target_desc: None,
            gtcrn_active: None,
            asr_backend: None,
        }
    }

    pub fn audio_status(
        session_id: String,
        state: SessionState,
        tap_state: TapState,
        target_desc: String,
        gtcrn_active: bool,
        corrector_state: CorrectorState,
        offline_local_only: bool,
    ) -> Self {
        ServerEvent::Status {
            session_id,
            mode: Some(SessionMode::Audio),
            state,
            corrector_state,
            offline_local_only,
            aec_active: None,
            tcc_mic: None,
            tcc_tap: None,
            tap_state: Some(tap_state),
            target_desc: Some(target_desc),
            gtcrn_active: Some(gtcrn_active),
            asr_backend: None,
        }
    }

    /// Attach the optional `asr_backend` label (`"mlx"` / `"cloud"` / `"local_only"`).
    ///
    /// A no-op on non-`Status` variants, so call sites can chain it unconditionally.
    pub fn with_asr_backend(mut self, label: Option<String>) -> Self {
        if let ServerEvent::Status { asr_backend, .. } = &mut self {
            *asr_backend = label;
        }
        self
    }

    pub fn to_ndjson_line(&self) -> Result<String, serde_json::Error> {
        let mut s = serde_json::to_string(self)?;
        s.push('\n');
        Ok(s)
    }

    pub fn from_ndjson_line(line: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(line.trim_end_matches(['\r', '\n']))
    }
}

/// Reason an active Emacs IPC client disconnected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisconnectReason {
    ReadEof,
    ReadError(String),
    WriteEpipe,
    WriteError(String),
    Replaced,
    ServerShutdown,
}

impl DisconnectReason {
    /// Returns `true` if this disconnect indicates the owning Emacs client disappeared (EOF/EPIPE/IO error)
    /// rather than being cleanly replaced by a new client or closed by server shutdown.
    #[inline]
    pub fn is_peer_gone(&self) -> bool {
        matches!(
            self,
            DisconnectReason::ReadEof
                | DisconnectReason::WriteEpipe
                | DisconnectReason::ReadError(_)
                | DisconnectReason::WriteError(_)
        )
    }
}

/// Inbound notifications delivered from [`IpcServer`] to the orchestration layer (`lib.rs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IpcInbound {
    ClientConnected {
        client_id: u64,
    },
    Command {
        client_id: u64,
        command: ClientCommand,
    },
    ClientDisconnected {
        client_id: u64,
        reason: DisconnectReason,
    },
}

// ============================================================================
// Single-Instance UDS NDJSON Server
// ============================================================================

struct ActiveClient {
    client_id: u64,
    read_half: OwnedReadHalf,
    write_half: OwnedWriteHalf,
    rx_buf: Vec<u8>,
    tx_buf: Vec<u8>,
    tx_offset: usize,
}

impl ActiveClient {
    fn new(client_id: u64, read_half: OwnedReadHalf, write_half: OwnedWriteHalf) -> Self {
        Self {
            client_id,
            read_half,
            write_half,
            rx_buf: Vec::with_capacity(4096),
            tx_buf: Vec::with_capacity(4096),
            tx_offset: 0,
        }
    }

    fn has_pending_write(&self) -> bool {
        self.tx_offset < self.tx_buf.len()
    }

    fn enqueue_event(&mut self, event: &ServerEvent) -> Result<(), DisconnectReason> {
        let start_len = self.tx_buf.len();
        if let Err(err) = serde_json::to_writer(&mut self.tx_buf, event) {
            self.tx_buf.truncate(start_len);
            eprintln!("stenel-ipc: failed to serialize ServerEvent: {err}");
            return Ok(());
        }
        self.tx_buf.push(b'\n');
        let pending = self.tx_buf.len().saturating_sub(self.tx_offset);
        if pending > MAX_OUTBOUND_BUFFER_BYTES {
            return Err(DisconnectReason::WriteError(
                "outbound IPC buffer exceeded 4 MiB".to_owned(),
            ));
        }
        self.try_flush_writes()
    }

    fn try_flush_writes(&mut self) -> Result<(), DisconnectReason> {
        let write_half = &self.write_half;
        Self::try_flush_writes_with(&mut self.tx_buf, &mut self.tx_offset, |buf| {
            write_half.try_write(buf)
        })
    }

    fn try_flush_writes_with<F>(
        tx_buf: &mut Vec<u8>,
        tx_offset: &mut usize,
        mut write_fn: F,
    ) -> Result<(), DisconnectReason>
    where
        F: FnMut(&[u8]) -> io::Result<usize>,
    {
        while *tx_offset < tx_buf.len() {
            match write_fn(&tx_buf[*tx_offset..]) {
                Ok(0) => return Err(DisconnectReason::WriteEpipe),
                Ok(n) => *tx_offset += n,
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                Err(err)
                    if matches!(
                        err.kind(),
                        ErrorKind::BrokenPipe
                            | ErrorKind::ConnectionReset
                            | ErrorKind::ConnectionAborted
                    ) =>
                {
                    return Err(DisconnectReason::WriteEpipe);
                }
                Err(err) => return Err(DisconnectReason::WriteError(err.to_string())),
            }
        }
        if *tx_offset == tx_buf.len() {
            tx_buf.clear();
            *tx_offset = 0;
        } else if *tx_offset >= 65_536 {
            tx_buf.drain(..*tx_offset);
            *tx_offset = 0;
        }
        Ok(())
    }

    fn drain_readable(&mut self, tmp: &mut [u8]) -> (Vec<ClientCommand>, Option<DisconnectReason>) {
        let read_half = &self.read_half;
        Self::drain_readable_with(&mut self.rx_buf, tmp, |buf| read_half.try_read(buf))
    }

    fn drain_readable_with<F>(
        rx_buf: &mut Vec<u8>,
        tmp: &mut [u8],
        mut read_fn: F,
    ) -> (Vec<ClientCommand>, Option<DisconnectReason>)
    where
        F: FnMut(&mut [u8]) -> io::Result<usize>,
    {
        let mut commands = Vec::new();
        let mut disconnect = None;

        loop {
            match read_fn(tmp) {
                Ok(0) => {
                    disconnect = Some(DisconnectReason::ReadEof);
                    break;
                }
                Ok(n) => {
                    rx_buf.extend_from_slice(&tmp[..n]);
                    if !Self::extract_lines_from(rx_buf, &mut commands) {
                        disconnect = Some(DisconnectReason::ReadError(
                            "inbound NDJSON line exceeded 1 MiB".to_owned(),
                        ));
                        break;
                    }
                }
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                Err(err) => {
                    disconnect = Some(DisconnectReason::ReadError(err.to_string()));
                    break;
                }
            }
        }

        (commands, disconnect)
    }

    fn extract_lines_from(rx_buf: &mut Vec<u8>, out: &mut Vec<ClientCommand>) -> bool {
        let mut consumed = 0usize;
        while let Some(rel_pos) = rx_buf[consumed..].iter().position(|&b| b == b'\n') {
            let line_end = consumed + rel_pos;
            let mut line = &rx_buf[consumed..line_end];
            if line.last() == Some(&b'\r') {
                line = &line[..line.len() - 1];
            }
            consumed = line_end + 1;

            if line.is_empty() {
                continue;
            }
            match serde_json::from_slice::<ClientCommand>(line) {
                Ok(cmd) => out.push(cmd),
                Err(err) => {
                    eprintln!("stenel-ipc: ignoring invalid NDJSON command: {err}");
                }
            }
        }
        if consumed > 0 {
            rx_buf.drain(..consumed);
        }
        rx_buf.len() <= MAX_INBOUND_LINE_BYTES
    }
}

/// Bound single-instance unified UDS NDJSON server (`st-v1/s.sock`).
///
/// Field drop order: `std_listener` drops first, `Drop::drop` unlinks `s.sock` while `_lock`
/// is still held, and `_lock` releases last.
pub struct IpcServer {
    std_listener: Option<StdUnixListener>,
    paths: IpcPaths,
    _lock: InstanceLock,
}

impl IpcServer {
    /// Bind on `<DARWIN_USER_TEMP_DIR>st-v1/s.sock` after acquiring `helper.lock` (500 ms handoff retry).
    pub fn bind_default() -> Result<Self, IpcError> {
        let paths = IpcPaths::from_default_temp_dir()?;
        Self::bind(paths)
    }

    /// Bind inside an explicit short directory `<dir>/{helper.lock,s.sock}`.
    pub fn bind_in_dir(dir: impl AsRef<Path>) -> Result<Self, IpcError> {
        let paths = IpcPaths::from_socket_dir(dir)?;
        Self::bind(paths)
    }

    /// Bind with default 500 ms `flock` handoff retry (ADV-02).
    pub fn bind(paths: IpcPaths) -> Result<Self, IpcError> {
        Self::bind_with_lock_timeout(paths, DEFAULT_LOCK_RETRY_MAX_WAIT)
    }

    /// Bind with an explicit `flock` retry budget (`Duration::ZERO` for non-blocking test checks).
    pub fn bind_with_lock_timeout(paths: IpcPaths, lock_wait: Duration) -> Result<Self, IpcError> {
        validate_socket_path(&paths.socket_path)?;

        fs::create_dir_all(&paths.dir).map_err(IpcError::DirSetup)?;
        fs::set_permissions(&paths.dir, fs::Permissions::from_mode(IPC_DIR_MODE))
            .map_err(IpcError::DirSetup)?;

        // Acquire exclusive single-instance flock BEFORE touching any existing s.sock.
        let lock = if lock_wait.is_zero() {
            InstanceLock::acquire(&paths.lock_path)?
        } else {
            InstanceLock::acquire_with_retry(&paths.lock_path, lock_wait, DEFAULT_LOCK_RETRY_STEP)?
        };

        match fs::remove_file(&paths.socket_path) {
            Ok(()) => {}
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => return Err(IpcError::Bind(err)),
        }

        let listener = StdUnixListener::bind(&paths.socket_path).map_err(IpcError::Bind)?;
        fs::set_permissions(
            &paths.socket_path,
            fs::Permissions::from_mode(IPC_SOCKET_MODE),
        )
        .map_err(IpcError::Permission)?;
        listener.set_nonblocking(true).map_err(IpcError::Bind)?;

        Ok(Self {
            std_listener: Some(listener),
            paths,
            _lock: lock,
        })
    }

    pub fn paths(&self) -> &IpcPaths {
        &self.paths
    }

    pub async fn run(
        mut self,
        mut outbound_rx: mpsc::Receiver<ServerEvent>,
        inbound_tx: mpsc::Sender<IpcInbound>,
        shutdown: CancellationToken,
    ) -> Result<(), IpcError> {
        let std_listener = self
            .std_listener
            .take()
            .ok_or_else(|| IpcError::Runtime(io::Error::other("IPC listener already consumed")))?;
        let listener = UnixListener::from_std(std_listener).map_err(IpcError::Runtime)?;

        let mut next_client_id: u64 = 1;
        let mut active: Option<ActiveClient> = None;
        let mut read_scratch = vec![0u8; READ_CHUNK_BYTES];
        let mut outbound_open = true;

        loop {
            let has_client = active.is_some();
            let has_pending_write = active.as_ref().is_some_and(ActiveClient::has_pending_write);

            tokio::select! {
                biased;

                _ = shutdown.cancelled() => {
                    if let Some(mut client) = active.take() {
                        while let Ok(ev) = outbound_rx.try_recv() {
                            if client.enqueue_event(&ev).is_err() {
                                break;
                            }
                        }
                        if client.has_pending_write() {
                            let _ = client.try_flush_writes();
                        }
                        let _ = inbound_tx.send(IpcInbound::ClientDisconnected {
                            client_id: client.client_id,
                            reason: DisconnectReason::ServerShutdown,
                        }).await;
                    }
                    break;
                }

                write_ready = async {
                    active.as_ref().unwrap().write_half.writable().await
                }, if has_pending_write => {
                    let disconnect_reason = match write_ready {
                        Ok(()) => active.as_mut().unwrap().try_flush_writes().err(),
                        Err(err) => Some(DisconnectReason::WriteError(err.to_string())),
                    };
                    if let Some(reason) = disconnect_reason {
                        let client = active.take().unwrap();
                        if inbound_tx.send(IpcInbound::ClientDisconnected {
                            client_id: client.client_id,
                            reason,
                        }).await.is_err() {
                            break;
                        }
                    }
                }

                read_ready = async {
                    active.as_ref().unwrap().read_half.readable().await
                }, if has_client => {
                    let (commands, disconnect_reason) = match read_ready {
                        Ok(()) => active.as_mut().unwrap().drain_readable(&mut read_scratch),
                        Err(err) => (Vec::new(), Some(DisconnectReason::ReadError(err.to_string()))),
                    };
                    let cid = active.as_ref().unwrap().client_id;
                    let mut closed = false;
                    for command in commands {
                        if inbound_tx.send(IpcInbound::Command { client_id: cid, command }).await.is_err() {
                            closed = true;
                            break;
                        }
                    }
                    if closed {
                        break;
                    }
                    if let Some(reason) = disconnect_reason {
                        active = None;
                        if inbound_tx.send(IpcInbound::ClientDisconnected {
                            client_id: cid,
                            reason,
                        }).await.is_err() {
                            break;
                        }
                    }
                }

                maybe_event = outbound_rx.recv(), if outbound_open => {
                    match maybe_event {
                        Some(event) => {
                            if let Some(client) = active.as_mut()
                                && let Err(reason) = client.enqueue_event(&event)
                            {
                                let cid = client.client_id;
                                active = None;
                                if inbound_tx.send(IpcInbound::ClientDisconnected {
                                    client_id: cid,
                                    reason,
                                }).await.is_err() {
                                    break;
                                }
                            }
                        }
                        None => {
                            outbound_open = false;
                        }
                    }
                }

                accept_res = listener.accept() => {
                    match accept_res {
                        Ok((stream, _addr)) => {
                            if let Some(old) = active.take()
                                && inbound_tx.send(IpcInbound::ClientDisconnected {
                                    client_id: old.client_id,
                                    reason: DisconnectReason::Replaced,
                                }).await.is_err()
                            {
                                break;
                            }
                            let cid = next_client_id;
                            next_client_id += 1;
                            enable_nosigpipe(&stream);
                            let (read_half, write_half) = stream.into_split();
                            active = Some(ActiveClient::new(cid, read_half, write_half));
                            if inbound_tx.send(IpcInbound::ClientConnected { client_id: cid }).await.is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            eprintln!("stenel-ipc: accept error: {err}");
                        }
                    }
                }
            }
        }

        drop(listener);
        Ok(())
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        self.std_listener.take();
        let _ = fs::remove_file(&self.paths.socket_path);
    }
}

#[cfg(target_os = "macos")]
fn enable_nosigpipe(stream: &UnixStream) {
    let val: libc::c_int = 1;
    unsafe {
        let _ = libc::setsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_NOSIGPIPE,
            (&raw const val).cast::<libc::c_void>(),
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        );
    }
}

#[cfg(not(target_os = "macos"))]
fn enable_nosigpipe(_stream: &UnixStream) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempIpcDir(PathBuf);

    impl TempIpcDir {
        fn new(tag: &str) -> Self {
            let base = resolve_darwin_user_temp_dir().expect("DARWIN_USER_TEMP_DIR");
            let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let dir = base.join(format!("es1-{tag}-{pid}-{id}"));
            Self(dir)
        }
    }

    impl Drop for TempIpcDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn uds_socket_path_fits_within_103_bytes() {
        let paths = resolve_ipc_paths().expect("resolve_ipc_paths");
        let sock_str = paths.socket_path.to_str().expect("utf8");
        assert!(sock_str.ends_with("st-v1/s.sock"), "unexpected: {sock_str}");
        assert!(paths.lock_path.ends_with("st-v1/helper.lock"));
        assert!(sock_str.len() <= MAX_SUN_PATH_BYTES);

        let suffix = "/s.sock";
        let ok_dir = format!("/{}", "a".repeat(MAX_SUN_PATH_BYTES - suffix.len() - 1));
        assert!(IpcPaths::from_socket_dir(&ok_dir).is_ok());

        let too_long = format!("/{}", "a".repeat(MAX_SUN_PATH_BYTES - suffix.len()));
        assert!(matches!(
            IpcPaths::from_socket_dir(&too_long),
            Err(IpcError::SocketPathTooLong { len: 104, .. })
        ));
    }

    #[test]
    fn flock_bounded_handoff_retry_succeeds_when_old_owner_exits() {
        let td = TempIpcDir::new("handoff");
        let server1 = IpcServer::bind_in_dir(&td.0).expect("first bind");
        assert!(matches!(
            IpcServer::bind_with_lock_timeout(
                IpcPaths::from_socket_dir(&td.0).unwrap(),
                Duration::ZERO
            ),
            Err(IpcError::LockHeld)
        ));

        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(80));
            drop(server1);
        });

        let server2 = IpcServer::bind_with_lock_timeout(
            IpcPaths::from_socket_dir(&td.0).unwrap(),
            Duration::from_millis(500),
        )
        .expect("bounded retry must succeed once old helper exits");
        releaser.join().unwrap();
        assert!(server2.paths().socket_path.exists());
    }

    #[test]
    fn wire_schema_supports_unified_mic_and_audio_fields_cleanly() {
        // Audio start_session with `target` alias
        let cmd = ClientCommand::from_ndjson_line(
            r#"{"type":"start_session","session_id":"s1","mode":"audio","asr":{"model":"qwen-audio-3.0-asr-flash"},"corrector":{"model":"deepseek-v4.1-flash-1017"},"models_dir":"/tmp/models","credentials_path":"/tmp/creds.env","target":{"mode":"bundle_ids","bundle_ids":["com.google.Chrome"]}}"#,
        )
        .unwrap();
        match cmd {
            ClientCommand::StartSession {
                mode,
                target_mode,
                target_filter,
                models_dir,
                credentials_path,
                ..
            } => {
                assert_eq!(mode, SessionMode::Audio);
                assert_eq!(target_mode, TargetMode::BundleIds);
                assert_eq!(
                    target_filter,
                    TargetFilter::BundleIds(vec!["com.google.Chrome".into()])
                );
                assert_eq!(models_dir.as_deref(), Some("/tmp/models"));
                assert_eq!(credentials_path.as_deref(), Some("/tmp/creds.env"));
            }
            other => panic!("unexpected: {other:?}"),
        }

        // Audio UtteranceFinal MUST omit start_ms / end_ms
        let audio_final = ServerEvent::UtteranceFinal {
            session_id: "s1".into(),
            segment_id: "seg-000001".into(),
            revision: 100,
            text: "你好世界".into(),
            will_correct: true,
            start_ms: None,
            end_ms: None,
        };
        let line = audio_final.to_ndjson_line().unwrap();
        assert!(!line.contains("start_ms"), "audio final leaked start_ms: {line}");
        assert!(!line.contains("end_ms"), "audio final leaked end_ms: {line}");

        // Mic UtteranceFinal carries start_ms / end_ms
        let mtg_final = ServerEvent::UtteranceFinal {
            session_id: "s2".into(),
            segment_id: "seg-000001".into(),
            revision: 100,
            text: "会议开始".into(),
            will_correct: false,
            start_ms: Some(120),
            end_ms: Some(980),
        };
        let line2 = mtg_final.to_ndjson_line().unwrap();
        assert!(line2.contains("\"start_ms\":120"));
        assert!(line2.contains("\"end_ms\":980"));

        // Audio status omits mic/aec fields
        let audio_st = ServerEvent::audio_status(
            "s1".into(),
            SessionState::Recording,
            TapState::Active,
            "all".into(),
            true,
            CorrectorState::Ready,
            false,
        );
        let vst = audio_st.to_ndjson_line().unwrap();
        assert!(!vst.contains("tcc_mic"));
        assert!(!vst.contains("aec_active"));
        assert!(vst.contains("\"tap_state\":\"active\""));
        // Idle / unresolved sessions must omit `asr_backend` entirely (backward compatible).
        assert!(!vst.contains("asr_backend"), "audio status leaked asr_backend: {vst}");

        let mic_st = ServerEvent::mic_status(
            "s2".into(),
            SessionState::Recording,
            true,
            TccMicState::Granted,
            TccTapState::Active,
            CorrectorState::Disabled,
            false,
        )
        .with_asr_backend(Some(ASR_BACKEND_MLX.to_owned()));
        let mst = mic_st.to_ndjson_line().unwrap();
        assert!(mst.contains("\"asr_backend\":\"mlx\""), "{mst}");
        assert_eq!(
            ServerEvent::from_ndjson_line(&mst).unwrap(),
            mic_st,
            "status must round-trip with asr_backend"
        );
    }

    #[test]
    fn start_asr_config_is_fully_backward_compatible_and_round_trips_new_knobs() {
        // Legacy client: only `model` (every new field must default).
        let legacy = ClientCommand::from_ndjson_line(
            r#"{"type":"start_session","session_id":"s1","mode":"mic","asr":{"model":"qwen-audio-3.0-asr-flash"}}"#,
        )
        .unwrap();
        match legacy {
            ClientCommand::StartSession { asr, .. } => {
                assert_eq!(asr.model, "qwen-audio-3.0-asr-flash");
                assert_eq!(asr.backend, AsrBackend::Auto);
                assert!(asr.mlx_model.is_none());
                assert!(asr.language.is_none());
                assert!(asr.hotwords_path.is_none());
                assert!(asr.hotwords.is_empty());
            }
            other => panic!("unexpected: {other:?}"),
        }

        // Missing `asr` section entirely still deserializes (Default).
        let no_asr =
            ClientCommand::from_ndjson_line(r#"{"type":"start_session","session_id":"s1","mode":"mic"}"#)
                .unwrap();
        assert!(matches!(
            no_asr,
            ClientCommand::StartSession { asr, .. } if asr == StartAsrConfig::default()
        ));

        // Emacs (Wave 1B `stenel-core.el`) payload: `backend` is a snake_case symbol string.
        let full = ClientCommand::from_ndjson_line(
            r#"{"type":"start_session","session_id":"s1","mode":"mic","asr":{"model":"qwen-audio-3.0-asr-flash","backend":"mlx","mlx_model":"mlx-community/Qwen3-ASR-1.7B-8bit","language":"zh","hotwords_path":"/tmp/hotwords.txt","hotwords":["Emacs","stenel"]}}"#,
        )
        .unwrap();
        let expected = StartAsrConfig {
            model: "qwen-audio-3.0-asr-flash".into(),
            backend: AsrBackend::Mlx,
            mlx_model: Some("mlx-community/Qwen3-ASR-1.7B-8bit".into()),
            language: Some("zh".into()),
            hotwords_path: Some("/tmp/hotwords.txt".into()),
            hotwords: vec!["Emacs".into(), "stenel".into()],
        };
        assert!(matches!(
            &full,
            ClientCommand::StartSession { asr, .. } if asr == &expected
        ));
        let line = full.to_ndjson_line().unwrap();
        assert!(line.contains("\"backend\":\"mlx\""), "{line}");
        assert_eq!(ClientCommand::from_ndjson_line(&line).unwrap(), full);

        // Cloud / auto backends serialize as snake_case too.
        assert_eq!(
            serde_json::to_string(&AsrBackend::Cloud).unwrap(),
            "\"cloud\""
        );
        assert_eq!(
            serde_json::to_string(&AsrBackend::Auto).unwrap(),
            "\"auto\""
        );
        assert_eq!(
            serde_json::from_str::<AsrBackend>("\"mlx\"").unwrap(),
            AsrBackend::Mlx
        );
    }
}
