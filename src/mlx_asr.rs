//! Managed lifecycle for the local MLX `Qwen3-ASR` sidecar (`scripts/stenel-mlx-asr.py`).
//!
//! The sidecar is a tiny stdlib-friendly Python HTTP service that exposes a
//! DashScope-compatible `POST /v1/services/aigc/multimodal-generation/generation` route on top of
//! `mlx_qwen3_asr` on the Apple Metal GPU. Because the wire protocol is byte-identical to the
//! cloud gateway, the existing `CloudAsrRefiner` state machine (WAV Data URI upload, Branch A/B
//! long-audio splitting, progressive re-write, per-segment rejection) is reused verbatim against a
//! fully local, fully offline backend.
//!
//! This module owns exactly one thing: **the child process lifecycle**. It resolves the isolated
//! `uv` virtualenv interpreter plus the sidecar script, spawns at most one sidecar per process,
//! performs the single-line JSON ready handshake on `stdout`, keeps the `ChildStdin` pipe alive as
//! a liveness lease, and guarantees zero orphans (and therefore zero resident GPU memory) on
//! shutdown or `Drop`:
//!
//! * `POST /shutdown` (500 ms budget) — explicit, graceful;
//! * closing `stdin` — EOF makes the sidecar `os._exit(0)` in milliseconds;
//! * `kill()` + `wait()` — last-resort reaper after a 1 s grace period.
//!
//! The per-process bearer token is generated locally (16 bytes from `/dev/urandom` as 32 hex
//! characters) and handed to the child through the `STENEL_MLX_AUTH_TOKEN` environment variable
//! only, never through `argv`, so it cannot leak via `ps`/`/proc`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use serde::Deserialize;
use thiserror::Error;

/// Default MLX `Qwen3-ASR` model repository (near-lossless 8-bit, ~2.47 GB on disk).
pub const DEFAULT_MLX_ASR_MODEL: &str = "mlx-community/Qwen3-ASR-1.7B-8bit";

/// Environment variable overriding the isolated MLX virtual environment directory.
pub const STENEL_MLX_VENV_DIR_ENV: &str = "STENEL_MLX_VENV_DIR";

/// Environment variable overriding the MLX virtualenv interpreter.
pub const STENEL_MLX_PYTHON_ENV: &str = "STENEL_MLX_PYTHON";

/// Environment variable overriding the sidecar script path.
pub const STENEL_MLX_SCRIPT_ENV: &str = "STENEL_MLX_SCRIPT";

/// Environment variable carrying the per-process bearer token to the sidecar.
pub const STENEL_MLX_AUTH_TOKEN_ENV: &str = "STENEL_MLX_AUTH_TOKEN";

/// How long the sidecar may take to load 2.47 GB of weights, warm Metal and print its handshake.
pub const DEFAULT_MLX_STARTUP_TIMEOUT: Duration = Duration::from_secs(45);

/// Sidecar script file name (`scripts/stenel-mlx-asr.py`, bundled into `Contents/Resources`).
pub const MLX_ASR_SCRIPT_FILE: &str = "stenel-mlx-asr.py";

/// DashScope-compatible ASR generation route served by the sidecar.
pub const MLX_ASR_GENERATION_PATH: &str = "/v1/services/aigc/multimodal-generation/generation";

/// Default idle auto-exit passed to the managed sidecar (`0` = disabled).
///
/// Managed sidecars live inside `StenelHelper` which already owns the 60 s session-idle exit
/// (`trigger_ordered_exit -> MlxAsrManager::shutdown`) plus the kernel-enforced `stdin` EOF pipe
/// lease (`< 50 ms` exit even on `kill -9`). Keeping `--idle-exit-secs 0` prevents the sidecar
/// from self-terminating mid-session during a multi-minute silent meeting or paused video.
pub const DEFAULT_MLX_IDLE_EXIT_SECS: u64 = 0;

/// HTTP budget for the best-effort `POST /shutdown`.
const SHUTDOWN_HTTP_TIMEOUT: Duration = Duration::from_millis(500);

/// Grace period between `stdin` EOF and the `kill()` fallback.
const SHUTDOWN_EXIT_GRACE: Duration = Duration::from_secs(1);

/// Poll interval while waiting for the child to be reaped.
const EXIT_POLL_INTERVAL: Duration = Duration::from_millis(10);

// ============================================================================
// Public types
// ============================================================================

/// A ready-to-use local MLX ASR endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlxEndpoint {
    /// Loopback base URL (`http://127.0.0.1:<port>`), no trailing slash.
    pub base_url: String,
    /// Per-process bearer token (32 hex characters) the sidecar demands on every `POST`.
    pub auth_token: String,
    /// Model repository id or local snapshot path the sidecar actually loaded.
    pub model: String,
    /// PID of the managed sidecar process.
    pub pid: u32,
}

impl MlxEndpoint {
    /// Full DashScope-compatible generation URL for this endpoint.
    pub fn generation_url(&self) -> String {
        format!("{}{}", self.base_url, MLX_ASR_GENERATION_PATH)
    }

    /// Full health-probe URL for this endpoint.
    pub fn health_url(&self) -> String {
        format!("{}/health", self.base_url)
    }
}

/// Failures surfaced while resolving, spawning or handshaking the MLX sidecar.
#[derive(Debug, Error)]
pub enum MlxAsrError {
    /// No usable Python interpreter (missing env override or missing isolated venv).
    #[error("MLX python interpreter not found: {0} (run scripts/install.sh --mlx)")]
    PythonMissing(PathBuf),
    /// None of the candidate sidecar script paths exist.
    #[error("MLX sidecar script not found; searched: {}", format_candidates(.0))]
    ScriptMissing(Vec<PathBuf>),
    /// `Command::spawn` failed (permissions, missing interpreter, resource limits, ...).
    #[error("failed to spawn MLX sidecar: {0}")]
    SpawnFailed(String),
    /// The sidecar printed no/invalid ready JSON on `stdout`.
    #[error("MLX sidecar handshake failed: {0}")]
    HandshakeFailed(String),
    /// The sidecar did not become ready before the configured startup timeout.
    #[error("MLX sidecar did not become ready within {0:?}")]
    StartupTimeout(Duration),
}

/// Result of the local (pure filesystem, sub-millisecond) installation probe.
#[derive(Debug, Clone)]
pub struct MlxAsrPaths {
    /// Resolved interpreter, if any (`STENEL_MLX_PYTHON` -> isolated venv python).
    pub python: Option<PathBuf>,
    /// Resolved sidecar script, if any.
    pub script: Option<PathBuf>,
    /// Every script candidate that was probed, in resolution order (for diagnostics).
    pub searched_scripts: Vec<PathBuf>,
}

/// A managed sidecar child process plus its liveness lease and endpoint.
struct RunningChild {
    child: Child,
    /// Parent-pipe lease: dropped on shutdown so the sidecar sees EOF and exits immediately.
    stdin: Option<ChildStdin>,
    endpoint: MlxEndpoint,
}

/// Thread-safe manager for the single local MLX sidecar process.
///
/// One instance is meant to live inside the `Orchestrator` and be shared across `mic` and `audio`
/// sessions: `ensure_ready` hot-reuses a live child whose model matches, and only restarts when the
/// requested model changes or the child died.
pub struct MlxAsrManager {
    /// Running helper executable, used to locate a bundled `Contents/Resources` script.
    executable_path: Option<PathBuf>,
    /// Explicit interpreter override (tests / advanced users), beats the environment.
    python_override: Option<PathBuf>,
    /// Explicit script override (tests / advanced users), beats the resolution chain.
    script_override: Option<PathBuf>,
    /// Extra sidecar CLI arguments appended after the managed ones (e.g. `--mock`, `--no-warmup`).
    extra_args: Vec<String>,
    /// `--idle-exit-secs` forwarded to the sidecar (0 disables idle auto-exit).
    idle_exit_secs: u64,
    /// How long to wait for the ready handshake.
    startup_timeout: Duration,
    /// The single managed child (never more than one).
    state: Mutex<Option<RunningChild>>,
}

impl MlxAsrManager {
    /// Create a manager that resolves paths from the environment and an optional helper executable.
    ///
    /// `executable_path` is the running `StenelHelper` binary (`Contents/MacOS/stenel-helper`); its
    /// `Contents/Resources` sibling and its ancestor `scripts/` directories are probed for the
    /// sidecar script.
    pub fn new(executable_path: Option<PathBuf>, idle_exit_secs: u64) -> Self {
        Self {
            executable_path,
            python_override: None,
            script_override: None,
            extra_args: Vec::new(),
            idle_exit_secs,
            startup_timeout: DEFAULT_MLX_STARTUP_TIMEOUT,
            state: Mutex::new(None),
        }
    }

    /// Create a fully overridden manager (unit tests, `--mock` integration tests, custom installs).
    pub fn with_overrides(
        python: Option<PathBuf>,
        script: Option<PathBuf>,
        extra_args: Vec<String>,
        idle_exit_secs: u64,
        startup_timeout: Duration,
    ) -> Self {
        Self {
            executable_path: None,
            python_override: python,
            script_override: script,
            extra_args,
            idle_exit_secs,
            startup_timeout,
            state: Mutex::new(None),
        }
    }

    /// Resolve interpreter and script paths without touching the network or the filesystem beyond
    /// `is_file()` / `is_executable()` probes.
    ///
    /// Python: `STENEL_MLX_PYTHON` -> `${STENEL_MLX_VENV_DIR}/bin/python` ->
    /// `${XDG_DATA_HOME:-$HOME/.local/share}/stenel/mlx-venv/bin/python`.
    ///
    /// Script: `STENEL_MLX_SCRIPT` -> `<Helper.app>/Contents/Resources/stenel-mlx-asr.py` ->
    /// `executable_path` ancestors' `scripts/stenel-mlx-asr.py` ->
    /// `${XDG_DATA_HOME:-$HOME/.local/share}/stenel/stenel-mlx-asr.py`.
    pub fn resolve_paths(&self) -> MlxAsrPaths {
        let python = if let Some(override_path) = self.python_override.as_deref() {
            executable_candidate(override_path)
        } else if let Some(raw) = non_empty_env(STENEL_MLX_PYTHON_ENV) {
            executable_candidate(Path::new(&raw))
        } else {
            let candidate = default_python_path();
            is_executable_file(&candidate).then_some(candidate)
        };

        let mut searched_scripts = Vec::new();
        let mut script = None;
        for candidate in self.script_candidates() {
            searched_scripts.push(candidate.clone());
            if candidate.is_file() {
                script = Some(candidate);
                break;
            }
        }

        MlxAsrPaths {
            python,
            script,
            searched_scripts,
        }
    }

    /// Pure local installation probe (`< 0.1 ms`): both interpreter and script must exist.
    ///
    /// Used by the `auto` backend decision — never starts a process and never hits the network.
    pub fn is_installed(&self) -> bool {
        let paths = self.resolve_paths();
        paths.python.is_some() && paths.script.is_some()
    }

    /// Ensure a ready sidecar for `model`, hot-reusing a live child with the same model.
    ///
    /// A model switch, or a child that already exited, tears the old process down first so there is
    /// never more than one sidecar (and never two copies of the 2.49 GB weights in Metal memory).
    pub fn ensure_ready(&self, model: &str) -> Result<MlxEndpoint, MlxAsrError> {
        let mut guard = self.state_lock();
        if let Some(running) = guard.as_mut()
            && running.endpoint.model == model
            && child_is_alive(&mut running.child)
        {
            return Ok(running.endpoint.clone());
        }
        shutdown_running(guard.take());

        let running = self.spawn_sidecar(model)?;
        let endpoint = running.endpoint.clone();
        *guard = Some(running);
        Ok(endpoint)
    }

    /// The endpoint of the currently live sidecar, if any (never spawns, never blocks on I/O).
    pub fn active_endpoint(&self) -> Option<MlxEndpoint> {
        let mut guard = self.state_lock();
        let running = guard.as_mut()?;
        child_is_alive(&mut running.child).then(|| running.endpoint.clone())
    }

    /// Gracefully stop the sidecar: `POST /shutdown`, then `stdin` EOF, then `kill()`.
    ///
    /// Idempotent and safe to call from `Drop`; returns only after the child is reaped (or after the
    /// 1 s grace period plus a successful `wait()`), guaranteeing zero zombie processes.
    pub fn shutdown(&self) {
        let mut guard = self.state_lock();
        shutdown_running(guard.take());
    }

    // -- internals ------------------------------------------------------------

    fn state_lock(&self) -> MutexGuard<'_, Option<RunningChild>> {
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Ordered candidate script paths, deduplicated, preserving precedence.
    ///
    /// An explicit `script_override` or `STENEL_MLX_SCRIPT` is authoritative and never silently
    /// falls through to bundled/default copies if missing.
    fn script_candidates(&self) -> Vec<PathBuf> {
        if let Some(path) = &self.script_override {
            return vec![path.clone()];
        }
        if let Some(raw) = non_empty_env(STENEL_MLX_SCRIPT_ENV) {
            return vec![PathBuf::from(raw)];
        }
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(exe) = &self.executable_path {
            // <Helper.app>/Contents/MacOS/stenel-helper -> <Helper.app>/Contents/Resources/
            if let Some(macos_dir) = exe.parent()
                && let Some(contents_dir) = macos_dir.parent()
            {
                candidates.push(contents_dir.join("Resources").join(MLX_ASR_SCRIPT_FILE));
            }
            // Repository / source-tree layouts above the executable.
            for ancestor in exe.ancestors().skip(1).take(6) {
                candidates.push(ancestor.join("scripts").join(MLX_ASR_SCRIPT_FILE));
            }
        }
        // Never bake compile-time workspace paths (`CARGO_MANIFEST_DIR`) into release binaries:
        // that would leak personal home paths and fail `build-app.sh --release-tarball`.
        #[cfg(test)]
        candidates.push(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("scripts")
                .join(MLX_ASR_SCRIPT_FILE),
        );
        candidates.push(stenel_data_dir().join(MLX_ASR_SCRIPT_FILE));

        dedupe(candidates)
    }

    fn preferred_python_path(&self) -> PathBuf {
        if let Some(path) = &self.python_override {
            return path.clone();
        }
        if let Some(raw) = non_empty_env(STENEL_MLX_PYTHON_ENV) {
            return PathBuf::from(raw);
        }
        default_python_path()
    }

    fn spawn_sidecar(&self, model: &str) -> Result<RunningChild, MlxAsrError> {
        let paths = self.resolve_paths();
        let python = paths
            .python
            .ok_or(MlxAsrError::PythonMissing(self.preferred_python_path()))?;
        let script = paths
            .script
            .ok_or(MlxAsrError::ScriptMissing(paths.searched_scripts))?;

        // Random per-sidecar bearer credential; generated locally, never hardcoded.
        let bearer = generate_auth_token();

        let mut command = Command::new(&python);
        command
            .arg(&script)
            .arg("--model")
            .arg(model)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg("0")
            .arg("--idle-exit-secs")
            .arg(self.idle_exit_secs.to_string())
            .args(&self.extra_args)
            // Token travels via the environment only; it must never appear in argv.
            .env(STENEL_MLX_AUTH_TOKEN_ENV, &bearer)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            // Sidecar diagnostics flow straight into helper.log; stdout stays handshake-only.
            .stderr(Stdio::inherit());

        let mut child = command.spawn().map_err(|err| {
            MlxAsrError::SpawnFailed(format!("{} {}: {err}", python.display(), script.display()))
        })?;
        let pid = child.id();
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();

        let handshake = match stdout {
            Some(stdout) => read_handshake(stdout, self.startup_timeout),
            None => Err(MlxAsrError::HandshakeFailed(
                "sidecar stdout was not piped".to_string(),
            )),
        };

        let ready = match handshake {
            Ok(ready) => ready,
            Err(err) => {
                // Never leak a half-started child (and its GPU memory) on handshake failure.
                reap_child(&mut child);
                return Err(err);
            }
        };

        let (port, reported_model) = ready;
        let loaded_model = match reported_model {
            Some(reported) if !reported.trim().is_empty() => reported,
            _ => model.to_string(),
        };

        Ok(RunningChild {
            child,
            stdin,
            endpoint: MlxEndpoint {
                base_url: format!("http://127.0.0.1:{port}"),
                auth_token: bearer,
                model: loaded_model,
                pid,
            },
        })
    }
}

impl Drop for MlxAsrManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ============================================================================
// Handshake + process reaping
// ============================================================================

/// Single-line ready handshake printed by `scripts/stenel-mlx-asr.py` on `stdout`.
#[derive(Debug, Deserialize)]
struct ReadyHandshake {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    port: Option<u16>,
    #[serde(default)]
    model: Option<String>,
}

/// Read exactly one line from the child's `stdout` with a hard timeout.
///
/// The read happens on a helper thread because `BufRead::read_line` has no timeout; on timeout the
/// caller kills the child, which unblocks and discards the thread.
///
/// Returns the validated OS-assigned port plus the model the sidecar actually loaded.
fn read_handshake(
    stdout: ChildStdout,
    timeout: Duration,
) -> Result<(u16, Option<String>), MlxAsrError> {
    let (tx, rx) = mpsc::channel::<Result<String, String>>();
    std::thread::Builder::new()
        .name("stenel-mlx-handshake".to_string())
        .spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            let outcome = match reader.read_line(&mut line) {
                Ok(0) => Err("sidecar closed stdout before the ready handshake".to_string()),
                Ok(_) => Ok(line),
                Err(err) => Err(format!("failed to read sidecar handshake: {err}")),
            };
            let _ = tx.send(outcome);
        })
        .map_err(|err| MlxAsrError::SpawnFailed(format!("handshake reader thread: {err}")))?;

    let line = match rx.recv_timeout(timeout) {
        Ok(Ok(line)) => line,
        Ok(Err(err)) => return Err(MlxAsrError::HandshakeFailed(err)),
        Err(mpsc::RecvTimeoutError::Timeout) => return Err(MlxAsrError::StartupTimeout(timeout)),
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            return Err(MlxAsrError::HandshakeFailed(
                "handshake reader thread exited without a result".to_string(),
            ));
        }
    };

    let parsed: ReadyHandshake = serde_json::from_str(line.trim()).map_err(|err| {
        MlxAsrError::HandshakeFailed(format!("invalid ready JSON {:?}: {err}", line.trim()))
    })?;

    match parsed.status.as_deref() {
        Some("ready") => {}
        other => {
            return Err(MlxAsrError::HandshakeFailed(format!(
                "unexpected handshake status {other:?}"
            )));
        }
    }
    match parsed.port {
        Some(port) if port > 0 => Ok((port, parsed.model)),
        other => Err(MlxAsrError::HandshakeFailed(format!(
            "handshake carried no usable port ({other:?})"
        ))),
    }
}

/// Tear a child down: graceful `/shutdown` -> `stdin` EOF -> `kill()` after the grace period.
fn shutdown_running(running: Option<RunningChild>) {
    let Some(mut running) = running else {
        return;
    };

    post_shutdown(&running.endpoint, SHUTDOWN_HTTP_TIMEOUT);

    // Dropping the parent-pipe lease makes the sidecar's stdin sentinel exit within milliseconds.
    drop(running.stdin.take());

    if !wait_for_exit(&mut running.child, SHUTDOWN_EXIT_GRACE) {
        let _ = running.child.kill();
        let _ = running.child.wait();
    }
}

/// Aggressive teardown used on error paths (handshake failure, spawn races).
fn reap_child(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// Is the child still running? (`try_wait` also reaps an exited child, which is what we want.)
fn child_is_alive(child: &mut Child) -> bool {
    match child.try_wait() {
        Ok(None) => true,
        Ok(Some(_)) => false,
        // A transient probe error is not evidence of death: keep the handle.
        Err(_) => true,
    }
}

/// Poll `try_wait()` until the child is reaped or `grace` elapses.
fn wait_for_exit(child: &mut Child, grace: Duration) -> bool {
    let deadline = Instant::now() + grace;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) => {}
            Err(_) => return true,
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(EXIT_POLL_INTERVAL);
    }
}

/// Best-effort `POST /shutdown` over a raw loopback socket (no async runtime needed, so it is safe
/// to call from `Drop`). Every failure is ignored: `stdin` EOF is the authoritative kill switch.
fn post_shutdown(endpoint: &MlxEndpoint, timeout: Duration) {
    let authority = endpoint
        .base_url
        .trim_start_matches("http://")
        .trim_end_matches('/');
    let Ok(mut addresses) = authority.to_socket_addrs() else {
        return;
    };
    let Some(socket_addr) = addresses.next() else {
        return;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&socket_addr, timeout) else {
        return;
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let request = format!(
        "POST /shutdown HTTP/1.1\r\n\
         Host: {authority}\r\n\
         Authorization: Bearer {token}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: 0\r\n\
         Connection: close\r\n\r\n",
        token = endpoint.auth_token,
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return;
    }
    let _ = stream.flush();
    // Drain a little so the server is not reset mid-response; content is irrelevant.
    let mut sink = [0u8; 256];
    let _ = stream.read(&mut sink);
}

// ============================================================================
// Path / token helpers
// ============================================================================

fn non_empty_env(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn xdg_data_home() -> PathBuf {
    if let Some(value) = non_empty_env("XDG_DATA_HOME") {
        return PathBuf::from(value);
    }
    match non_empty_env("HOME") {
        Some(home) => PathBuf::from(home).join(".local").join("share"),
        None => PathBuf::from("/tmp"),
    }
}

fn stenel_data_dir() -> PathBuf {
    xdg_data_home().join("stenel")
}

/// `${STENEL_MLX_VENV_DIR}/bin/python` or
/// `${XDG_DATA_HOME:-$HOME/.local/share}/stenel/mlx-venv/bin/python`.
fn default_python_path() -> PathBuf {
    if let Some(venv_dir) = non_empty_env(STENEL_MLX_VENV_DIR_ENV) {
        return PathBuf::from(venv_dir).join("bin").join("python");
    }
    stenel_data_dir().join("mlx-venv").join("bin").join("python")
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    match std::fs::metadata(path) {
        Ok(metadata) => metadata.is_file() && metadata.permissions().mode() & 0o111 != 0,
        Err(_) => false,
    }
}

#[cfg(not(unix))]
fn is_executable_file(path: &Path) -> bool {
    path.is_file()
}

/// Accept an absolute/relative path to an executable, or a bare command name found on `PATH`.
fn executable_candidate(path: &Path) -> Option<PathBuf> {
    if is_executable_file(path) {
        return Some(path.to_path_buf());
    }
    if path.components().count() <= 1 {
        return find_in_path(&path.to_string_lossy());
    }
    None
}

/// Resolve a bare command name against `PATH`.
fn find_in_path(command: &str) -> Option<PathBuf> {
    let raw = std::env::var_os("PATH")?;
    std::env::split_paths(&raw)
        .filter(|dir| !dir.as_os_str().is_empty())
        .map(|dir| dir.join(command))
        .find(|candidate| is_executable_file(candidate))
}

/// Generate the per-process bearer token: 16 bytes from `/dev/urandom` rendered as 32 hex chars.
fn generate_auth_token() -> String {
    let mut bytes = [0u8; 16];
    let urandom_ok = std::fs::File::open("/dev/urandom")
        .and_then(|mut file| file.read_exact(&mut bytes))
        .is_ok();
    if !urandom_ok {
        bytes = fallback_token_bytes();
    }
    hex_encode(&bytes)
}

/// Non-cryptographic fallback for hostile sandboxes without `/dev/urandom`.
fn fallback_token_bytes() -> [u8; 16] {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos() as u64)
        .unwrap_or(0);
    let mut state = (nanos ^ ((std::process::id() as u64) << 32)) | 0x9E37_79B9_7F4A_7C15;
    let mut out = [0u8; 16];
    for chunk in out.chunks_mut(8) {
        // xorshift64*
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let value = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        chunk.copy_from_slice(&value.to_le_bytes()[..chunk.len()]);
    }
    out
}

fn hex_encode(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        // Writing into a String cannot fail.
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn dedupe(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut unique: Vec<PathBuf> = Vec::with_capacity(paths.len());
    for path in paths {
        if !unique.contains(&path) {
            unique.push(path);
        }
    }
    unique
}

fn format_candidates(paths: &[PathBuf]) -> String {
    if paths.is_empty() {
        return "<none>".to_string();
    }
    paths
        .iter()
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
    use serde_json::{Value, json};

    const MOCK_TARGET_SECS: u64 = 60;

    fn repo_script() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("scripts")
            .join(MLX_ASR_SCRIPT_FILE)
    }

    fn system_python() -> PathBuf {
        find_in_path("python3")
            .or_else(|| find_in_path("python"))
            .or_else(|| {
                let candidate = PathBuf::from("/usr/bin/python3");
                is_executable_file(&candidate).then_some(candidate)
            })
            .expect("a system python3 interpreter is required for the MLX sidecar tests")
    }

    /// Manager running `scripts/stenel-mlx-asr.py --mock --no-warmup` (no MLX, no weights).
    fn mock_manager() -> MlxAsrManager {
        let script = repo_script();
        assert!(
            script.is_file(),
            "--mock sidecar script missing at {}",
            script.display()
        );
        MlxAsrManager::with_overrides(
            Some(system_python()),
            Some(script),
            vec!["--mock".to_string(), "--no-warmup".to_string()],
            MOCK_TARGET_SECS,
            Duration::from_secs(30),
        )
    }

    fn test_client() -> reqwest::Client {
        reqwest::Client::builder()
            .http1_only()
            .no_proxy()
            .timeout(Duration::from_secs(30))
            .build()
            .expect("build test HTTP client")
    }

    /// 16 kHz mono 16-bit PCM WAV of `samples` non-silent samples (44-byte canonical header).
    fn build_wav(samples: usize) -> Vec<u8> {
        const RATE: u32 = 16_000;
        const CHANNELS: u16 = 1;
        const WIDTH: u16 = 2;
        let data_len = (samples * usize::from(WIDTH) * usize::from(CHANNELS)) as u32;
        let mut out = Vec::with_capacity(44 + data_len as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&CHANNELS.to_le_bytes());
        out.extend_from_slice(&RATE.to_le_bytes());
        out.extend_from_slice(&(RATE * u32::from(CHANNELS) * u32::from(WIDTH)).to_le_bytes());
        out.extend_from_slice(&(CHANNELS * WIDTH).to_le_bytes());
        out.extend_from_slice(&(WIDTH * 8).to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for index in 0..samples {
            let value = (((index as i64 * 37) % 3000) - 1500) as i16;
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    /// DashScope request with a hotword `system` message and `zh` language hint.
    fn mock_request(samples: usize) -> Value {
        let encoded = BASE64_STANDARD.encode(build_wav(samples));
        json!({
            "model": "qwen3-asr",
            "input": {
                "messages": [
                    {"role": "system", "content": [{"text": "专有名词：Emacs, stenel, Kubernetes"}]},
                    {
                        "role": "user",
                        "content": [{
                            "input_audio": {
                                "data": format!("data:audio/wav;base64,{encoded}")
                            }
                        }]
                    }
                ]
            },
            "parameters": {"asr_options": {"language": "zh"}}
        })
    }

    fn process_alive(pid: u32) -> bool {
        std::process::Command::new("kill")
            .arg("-0")
            .arg(pid.to_string())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }

    fn wait_until_dead(pid: u32, grace: Duration) -> bool {
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline {
            if !process_alive(pid) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        !process_alive(pid)
    }

    #[tokio::test]
    async fn mock_mlx_sidecar_handshake_auth_dashscope_roundtrip_and_hot_reuse() {
        let manager = mock_manager();
        let endpoint = manager
            .ensure_ready(DEFAULT_MLX_ASR_MODEL)
            .expect("mock sidecar must hand shake");

        assert!(endpoint.pid > 0, "sidecar pid must be reported");
        assert!(
            endpoint.base_url.starts_with("http://127.0.0.1:"),
            "unexpected base_url {}",
            endpoint.base_url
        );
        assert_eq!(endpoint.model, DEFAULT_MLX_ASR_MODEL);
        assert_eq!(
            endpoint.auth_token.len(),
            32,
            "auth token must be 32 hex chars"
        );
        assert!(
            endpoint
                .auth_token
                .chars()
                .all(|ch| ch.is_ascii_hexdigit() && !ch.is_ascii_uppercase()),
            "auth token must be lowercase hex: {}",
            endpoint.auth_token
        );

        let client = test_client();

        // 1. Health probes must answer 200 without authentication.
        let health = client
            .get(endpoint.health_url())
            .send()
            .await
            .expect("health probe");
        assert_eq!(health.status().as_u16(), 200);
        let health_body: Value = health.json().await.expect("health json");
        assert_eq!(health_body["status"], "ok");
        assert_eq!(health_body["model"], DEFAULT_MLX_ASR_MODEL);

        // 2. A POST without the bearer token must be rejected (401 InvalidApiKey).
        let unauthorized = client
            .post(endpoint.generation_url())
            .json(&mock_request(8_000))
            .send()
            .await
            .expect("unauthorized request");
        assert_eq!(unauthorized.status().as_u16(), 401);
        let unauthorized_body: Value = unauthorized.json().await.expect("401 json");
        assert_eq!(unauthorized_body["code"], "InvalidApiKey");
        assert_eq!(unauthorized_body["message"], "unauthorized");

        // 3. With the bearer token the DashScope roundtrip must echo language + hotwords.
        let authorized = client
            .post(endpoint.generation_url())
            .bearer_auth(&endpoint.auth_token)
            .json(&mock_request(8_000))
            .send()
            .await
            .expect("authorized request");
        assert_eq!(authorized.status().as_u16(), 200);
        let payload: Value = authorized.json().await.expect("generation json");

        let transcript = payload["output"]["choices"][0]["message"]["content"][0]["text"]
            .as_str()
            .expect("transcript text");
        assert!(
            transcript.contains("mock[Chinese]"),
            "language hint not mapped to Chinese: {transcript}"
        );
        assert!(
            transcript.contains("Emacs"),
            "hotword context was dropped: {transcript}"
        );
        assert!(
            transcript.contains("Kubernetes"),
            "hotword context was dropped: {transcript}"
        );
        assert!(
            transcript.contains("samples=8000"),
            "sample count not reported: {transcript}"
        );
        assert_eq!(payload["usage"]["language"], "Chinese");
        assert!(payload["usage"]["elapsed_ms"].is_number());

        // 4. A short/invalid payload must produce a recoverable 400, not a broken pipe.
        let too_short = client
            .post(endpoint.generation_url())
            .bearer_auth(&endpoint.auth_token)
            .json(&mock_request(100))
            .send()
            .await
            .expect("too-short request");
        assert_eq!(too_short.status().as_u16(), 400);
        let too_short_body: Value = too_short.json().await.expect("400 json");
        assert_eq!(too_short_body["code"], "InvalidParameter");

        // 5. Second ensure_ready must hot-reuse the very same process.
        let reused = manager
            .ensure_ready(DEFAULT_MLX_ASR_MODEL)
            .expect("hot reuse");
        assert_eq!(
            reused.pid, endpoint.pid,
            "ensure_ready must reuse the live sidecar"
        );
        assert_eq!(reused.base_url, endpoint.base_url);
        assert_eq!(reused.auth_token, endpoint.auth_token);
        assert_eq!(
            manager.active_endpoint().map(|active| active.pid),
            Some(endpoint.pid)
        );
        assert!(process_alive(endpoint.pid), "sidecar died while idle");

        manager.shutdown();
        assert!(manager.active_endpoint().is_none());
        assert!(
            wait_until_dead(endpoint.pid, Duration::from_secs(1)),
            "sidecar {} survived shutdown()",
            endpoint.pid
        );
    }

    #[test]
    fn parent_pipe_eof_kills_sidecar_with_zero_orphans() {
        // Explicit shutdown(): POST /shutdown + stdin EOF within the 1 s grace period.
        let manager = mock_manager();
        let endpoint = manager
            .ensure_ready(DEFAULT_MLX_ASR_MODEL)
            .expect("mock sidecar must hand shake");
        assert!(process_alive(endpoint.pid), "sidecar must be running");

        manager.shutdown();
        assert!(
            wait_until_dead(endpoint.pid, Duration::from_secs(1)),
            "sidecar {} stayed alive after shutdown()",
            endpoint.pid
        );

        // Drop path: no explicit shutdown() call at all, the stdin lease alone must kill it.
        let dropped_pid = {
            let manager = mock_manager();
            let endpoint = manager
                .ensure_ready(DEFAULT_MLX_ASR_MODEL)
                .expect("mock sidecar must hand shake");
            assert!(process_alive(endpoint.pid));
            endpoint.pid
        };
        assert!(
            wait_until_dead(dropped_pid, Duration::from_secs(1)),
            "sidecar {dropped_pid} orphaned after Drop"
        );
    }

    #[test]
    fn model_change_restarts_sidecar_cleanly() {
        let manager = mock_manager();
        let first = manager
            .ensure_ready("mlx-community/Qwen3-ASR-0.6B-8bit")
            .expect("first sidecar");
        assert_eq!(first.model, "mlx-community/Qwen3-ASR-0.6B-8bit");
        assert!(process_alive(first.pid));

        let second = manager
            .ensure_ready("mlx-community/Qwen3-ASR-1.7B-8bit")
            .expect("restarted sidecar");
        assert_ne!(second.pid, first.pid, "model change must restart the sidecar");
        assert_eq!(second.model, "mlx-community/Qwen3-ASR-1.7B-8bit");
        assert!(
            wait_until_dead(first.pid, Duration::from_secs(1)),
            "previous sidecar {} was not reaped on model change",
            first.pid
        );
        assert!(process_alive(second.pid), "new sidecar must be alive");
        assert_eq!(
            manager.active_endpoint().map(|active| active.pid),
            Some(second.pid)
        );

        manager.shutdown();
        assert!(
            wait_until_dead(second.pid, Duration::from_secs(1)),
            "sidecar {} survived the final shutdown",
            second.pid
        );
    }

    #[test]
    fn explicit_broken_override_never_falls_through_to_default_install() {
        let missing_py = PathBuf::from("/nonexistent/stenel-mlx-broken/python");
        let missing_script = PathBuf::from("/nonexistent/stenel-mlx-broken/stenel-mlx-asr.py");
        let mgr = MlxAsrManager::with_overrides(
            Some(missing_py.clone()),
            Some(missing_script.clone()),
            vec!["--mock".to_string()],
            0,
            Duration::from_secs(5),
        );
        let paths = mgr.resolve_paths();
        assert!(paths.python.is_none(), "broken python override must not fall through");
        assert!(paths.script.is_none(), "broken script override must not fall through");
        assert_eq!(paths.searched_scripts, vec![missing_script]);
        assert!(!mgr.is_installed());
        assert!(matches!(
            mgr.ensure_ready(DEFAULT_MLX_ASR_MODEL),
            Err(MlxAsrError::PythonMissing(p)) if p == missing_py
        ));
    }
}
