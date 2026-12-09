//! Unified Rust `staticlib` + `rlib` core engine for `StenelHelper.app`.
//!
//! Exports the 12-symbol C ABI declared in `include/stenel_core.h` (`stenel_*` / `STENEL_*`)
//! and orchestrates both zero-regression pipelines under one shared short-path UDS (`st-v1/s.sock`),
//! one shared `SileroModelCache`, one shared `LocalAsrManager` (Paraformer INT8), one shared
//! `credentials` resolver with graceful offline degradation, and one single-loop 60 s warm-residency
//! / UDS EOF lifecycle state machine.

pub mod audio;
pub mod credentials;
pub mod ipc;
pub mod local_asr;
pub mod mic;
pub mod mlx_asr;
pub mod silero;
pub mod smart_turn;

use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use thiserror::Error;
use tokio::runtime::{Builder as RuntimeBuilder, Runtime};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::credentials::{ModelAssetPaths, ResolvedCredentials, resolve_credentials};
use crate::ipc::{
    ASR_BACKEND_CLOUD, ASR_BACKEND_LOCAL_ONLY, ASR_BACKEND_MLX, AsrBackend, AudioProcessInfo,
    CaptureTarget, ClientCommand, CorrectorState, DisconnectReason, IpcError, IpcInbound, IpcPaths,
    IpcServer, PROTOCOL_VERSION, ServerEvent, SessionMode, SessionState, StartAsrConfig, TapState,
    TccMicState, TccTapState, error_code, parse_audio_processes,
};
use crate::local_asr::{LocalAsrConfig, LocalAsrError, LocalAsrManager};
use crate::mlx_asr::MlxAsrManager;
use crate::mic::{
    DEFAULT_STAGE1_DRAIN_TIMEOUT as MIC_STAGE1_TIMEOUT,
    DEFAULT_STAGE2_DRAIN_TIMEOUT as MIC_STAGE2_TIMEOUT, MicDrainingSession,
    MicInternalNotice, MicRunningSession, MicStartParams, start_mic_session,
};
use crate::silero::SileroModelCache;
use crate::audio::{
    STAGE1_DRAIN_TIMEOUT as AUDIO_STAGE1_TIMEOUT, STAGE2_DRAIN_TIMEOUT as AUDIO_STAGE2_TIMEOUT,
    AudioActiveSession, AudioDrainInboundDecision, AudioDrainOutcome, AudioStartParams,
    format_target_desc, start_audio_session,
};

// ============================================================================
// C ABI Constants (`include/stenel_core.h`)
// ============================================================================

pub const STENEL_OK: c_int = 0;
pub const STENEL_ERR_INVALID_ARG: c_int = -1;
pub const STENEL_ERR_ALREADY_STARTED: c_int = -2;
pub const STENEL_ERR_LOCK_HELD: c_int = -3;
pub const STENEL_ERR_IPC_BIND: c_int = -4;

pub const STENEL_TCC_MIC_UNKNOWN: c_int = 0;
pub const STENEL_TCC_MIC_GRANTED: c_int = 1;
pub const STENEL_TCC_MIC_DENIED: c_int = 2;

pub const STENEL_TARGET_GLOBAL_EXCLUDE_SELF: u32 = 0;
pub const STENEL_TARGET_BUNDLE_IDS: u32 = 1;
pub const STENEL_TARGET_PIDS: u32 = 2;

pub const STENEL_STREAM_EVENT_UNKNOWN: u32 = 0;
pub const STENEL_STREAM_EVENT_TOPOLOGY_REBUILD: u32 = 1;
pub const STENEL_STREAM_EVENT_PAUSED: u32 = 2;
pub const STENEL_STREAM_EVENT_RESUMED: u32 = 3;
pub const STENEL_STREAM_EVENT_SEEK: u32 = 4;
pub const STENEL_STREAM_EVENT_TARGETS_UPDATED: u32 = 5;

pub const STENEL_EXIT_REASON_IDLE_TIMEOUT: u32 = 0;
pub const STENEL_EXIT_REASON_CLIENT_EOF: u32 = 1;
pub const STENEL_EXIT_REASON_SHUTDOWN_CMD: u32 = 2;
pub const STENEL_EXIT_REASON_FATAL_INTERNAL: u32 = 3;

/// Optional environment override for UDS socket directory (used by integration tests).
pub const STENEL_IPC_SOCKET_DIR_ENV: &str = "STENEL_IPC_SOCKET_DIR";

/// Environment override for the 60 s idle auto-exit timeout (seconds; supports float e.g. `0.5`).
pub const STENEL_IDLE_EXIT_SECS_ENV: &str = "STENEL_IDLE_EXIT_SECS";

/// Default warm-residency idle auto-exit window (60 s).
pub const DEFAULT_IDLE_EXIT_SECS: u64 = 60;

/// Resolve the idle exit timeout from `STENEL_IDLE_EXIT_SECS` or default 60 s.
pub fn resolve_idle_exit_timeout() -> Duration {
    if let Ok(raw) = std::env::var(STENEL_IDLE_EXIT_SECS_ENV)
        && let Ok(secs) = raw.trim().parse::<f64>()
        && secs.is_finite()
        && secs > 0.0
    {
        return Duration::from_secs_f64(secs.max(0.05));
    }
    Duration::from_secs(DEFAULT_IDLE_EXIT_SECS)
}

fn resolve_canonical_exe_path(explicit: Option<PathBuf>) -> String {
    let candidate = explicit.or_else(|| std::env::current_exe().ok());
    match candidate {
        Some(p) => std::fs::canonicalize(&p)
            .unwrap_or(p)
            .to_string_lossy()
            .into_owned(),
        None => String::new(),
    }
}

fn log_line(log_path: Option<&Path>, msg: &str) {
    if let Some(path) = log_path
        && let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path)
    {
        let _ = writeln!(file, "[StenelHelper] {msg}");
        return;
    }
    eprintln!("[StenelHelper] {msg}");
}

// ============================================================================
// C ABI Callback Struct & Control Bridge Abstraction
// ============================================================================

/// Swift-provided lifecycle & capture callbacks matching `StenelAudioControlCallbacks`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct StenelAudioControlCallbacks {
    pub start_mic_capture: Option<unsafe extern "C" fn(swift_ctx: *mut c_void)>,
    pub start_audio_capture: Option<
        unsafe extern "C" fn(
            swift_ctx: *mut c_void,
            target_mode: u32,
            target_filter_utf8: *const c_char,
        ),
    >,
    pub update_audio_targets: Option<
        unsafe extern "C" fn(
            swift_ctx: *mut c_void,
            target_mode: u32,
            target_filter_utf8: *const c_char,
        ),
    >,
    pub stop_capture: Option<unsafe extern "C" fn(swift_ctx: *mut c_void)>,
    pub list_audio_processes: Option<unsafe extern "C" fn(swift_ctx: *mut c_void)>,
    pub request_process_exit: Option<unsafe extern "C" fn(swift_ctx: *mut c_void, reason_code: u32)>,
}

/// Non-blocking control callbacks invoked by Rust to steer Swift Core Audio bridges & process exit.
pub trait StenelControlBridge: Send + Sync {
    fn start_mic_capture(&self);
    fn start_audio_capture(&self, target: &CaptureTarget);
    fn update_audio_targets(&self, target: &CaptureTarget);
    fn stop_capture(&self);
    fn list_audio_processes(&self);
    fn request_process_exit(&self, reason_code: u32);
}

struct SwiftControlBridge {
    cbs: StenelAudioControlCallbacks,
    swift_ctx: usize,
    enabled: Arc<AtomicBool>,
    exit_sent: AtomicBool,
}

impl SwiftControlBridge {
    fn new(
        cbs: StenelAudioControlCallbacks,
        swift_ctx: *mut c_void,
        enabled: Arc<AtomicBool>,
    ) -> Self {
        Self {
            cbs,
            swift_ctx: swift_ctx as usize,
            enabled,
            exit_sent: AtomicBool::new(false),
        }
    }
}

impl StenelControlBridge for SwiftControlBridge {
    fn start_mic_capture(&self) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        if let Some(cb) = self.cbs.start_mic_capture {
            unsafe { cb(self.swift_ctx as *mut c_void) };
        }
    }

    fn start_audio_capture(&self, target: &CaptureTarget) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        let Some(cb) = self.cbs.start_audio_capture else {
            return;
        };
        let (mode, filter_json) = target.to_c_abi_args();
        let c_filter = CString::new(filter_json).ok();
        let ptr = c_filter.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        unsafe { cb(self.swift_ctx as *mut c_void, mode, ptr) };
    }

    fn update_audio_targets(&self, target: &CaptureTarget) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        let Some(cb) = self.cbs.update_audio_targets else {
            return;
        };
        let (mode, filter_json) = target.to_c_abi_args();
        let c_filter = CString::new(filter_json).ok();
        let ptr = c_filter.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        unsafe { cb(self.swift_ctx as *mut c_void, mode, ptr) };
    }

    fn stop_capture(&self) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        if let Some(cb) = self.cbs.stop_capture {
            unsafe { cb(self.swift_ctx as *mut c_void) };
        }
    }

    fn list_audio_processes(&self) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        if let Some(cb) = self.cbs.list_audio_processes {
            unsafe { cb(self.swift_ctx as *mut c_void) };
        }
    }

    fn request_process_exit(&self, reason_code: u32) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        if self.exit_sent.swap(true, Ordering::AcqRel) {
            return;
        }
        if let Some(cb) = self.cbs.request_process_exit {
            unsafe { cb(self.swift_ctx as *mut c_void, reason_code) };
        }
    }
}

/// No-op control bridge for headless tests.
#[derive(Default)]
pub struct NoopControlBridge;

impl StenelControlBridge for NoopControlBridge {
    fn start_mic_capture(&self) {}
    fn start_audio_capture(&self, _target: &CaptureTarget) {}
    fn update_audio_targets(&self, _target: &CaptureTarget) {}
    fn stop_capture(&self) {}
    fn list_audio_processes(&self) {}
    fn request_process_exit(&self, _reason_code: u32) {}
}

// ============================================================================
// Wait-Free Dual-Mode Audio Ingress Router
// ============================================================================

/// Owns both mode-isolated lock-free SPSC audio ingress handles so Swift IOProcs push
/// directly without dynamic dispatch or locks.
pub struct AudioIngressRouter {
    pub mic: Arc<mic::audio::AudioIngress>,
    pub audio: Arc<audio::audio::AudioIngress>,
}

// ============================================================================
// CoreEngine Configuration & Errors
// ============================================================================

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("IPC error: {0}")]
    Ipc(#[from] IpcError),
    #[error("local ASR manager error: {0}")]
    LocalAsr(#[from] LocalAsrError),
    #[error("failed to create Tokio runtime: {0}")]
    Runtime(#[from] std::io::Error),
    #[error("core engine already started")]
    AlreadyStarted,
}

#[derive(Clone)]
pub struct CoreEngineConfig {
    pub log_path: Option<PathBuf>,
    pub helper_version: String,
    pub executable_path: String,
    pub default_models_dir: Option<PathBuf>,
    pub credentials_override: Option<ResolvedCredentials>,
    pub idle_exit_timeout: Option<Duration>,
    pub mic_audio_config: mic::audio::AudioConfig,
    pub audio_audio_config: audio::audio::AudioConfig,
    pub audio_vad_config_override: Option<audio::vad::VadConfig>,
    pub local_asr_config: Option<LocalAsrConfig>,
    /// Optional pre-built local MLX `Qwen3-ASR` sidecar manager (tests inject a `--mock` manager
    /// here). `None` makes [`CoreEngine::new`] build the default managed one.
    pub mlx_asr_manager: Option<Arc<MlxAsrManager>>,
    pub stage1_drain_timeout: Duration,
    pub stage2_drain_timeout: Duration,
    pub ipc_lock_retry_timeout: Duration,
}

impl CoreEngineConfig {
    pub fn new(helper_version: impl Into<String>, executable_path: Option<PathBuf>) -> Self {
        let exe_str = resolve_canonical_exe_path(executable_path);
        let mut local_cfg = LocalAsrConfig::auto_resolve();
        if !exe_str.is_empty() {
            local_cfg.executable_path = Some(PathBuf::from(&exe_str));
        }
        Self {
            log_path: None,
            helper_version: helper_version.into(),
            executable_path: exe_str,
            default_models_dir: None,
            credentials_override: None,
            idle_exit_timeout: None,
            mic_audio_config: mic::audio::AudioConfig::default(),
            audio_audio_config: audio::audio::AudioConfig::default(),
            audio_vad_config_override: None,
            local_asr_config: Some(local_cfg),
            mlx_asr_manager: None,
            stage1_drain_timeout: MIC_STAGE1_TIMEOUT.max(AUDIO_STAGE1_TIMEOUT),
            stage2_drain_timeout: MIC_STAGE2_TIMEOUT.max(AUDIO_STAGE2_TIMEOUT),
            ipc_lock_retry_timeout: ipc::DEFAULT_LOCK_RETRY_MAX_WAIT,
        }
    }
}

// ============================================================================
// Internal Bridge Notices & Single-Loop Orchestrator State
// ============================================================================

#[derive(Debug)]
enum BridgeNotice {
    AudioStreamEvent {
        kind: audio::audio::StreamEventKind,
        generation: u32,
    },
    Tcc {
        mic_status: i32,
        tap_silent_zero_suspected: bool,
        reason: Option<String>,
    },
    Processes(Vec<AudioProcessInfo>),
    Error {
        code: String,
        fatal: bool,
        message: String,
    },
}

/// Which ASR backend actually serves a freshly started session.
struct ResolvedAsrRoute {
    /// Credentials whose `asr_base_url` / `asr_api_key` point at the resolved backend.
    credentials: ResolvedCredentials,
    /// `Some(model)` when the local MLX sidecar reported the model it actually loaded.
    asr_model_override: Option<String>,
    /// `"mlx"` / `"cloud"` / `"local_only"` reported in every `status.asr_backend`.
    backend_label: String,
}

enum ActiveModeState {
    Idle,
    MicRunning(MicRunningSession),
    MicDraining(MicDrainingSession),
    AudioRunning(AudioActiveSession),
}

impl ActiveModeState {
    fn session_state(&self) -> SessionState {
        match self {
            ActiveModeState::Idle => SessionState::Idle,
            ActiveModeState::MicRunning(_) | ActiveModeState::AudioRunning(_) => {
                SessionState::Recording
            }
            ActiveModeState::MicDraining(_) => SessionState::Draining,
        }
    }

    fn active_mode(&self) -> Option<SessionMode> {
        match self {
            ActiveModeState::Idle => None,
            ActiveModeState::MicRunning(_) | ActiveModeState::MicDraining(_) => {
                Some(SessionMode::Mic)
            }
            ActiveModeState::AudioRunning(_) => Some(SessionMode::Audio),
        }
    }

    fn is_idle(&self) -> bool {
        matches!(self, ActiveModeState::Idle)
    }

    fn active_session_id(&self) -> Option<&str> {
        match self {
            ActiveModeState::Idle => None,
            ActiveModeState::MicRunning(s) => Some(&s.session_id),
            ActiveModeState::MicDraining(s) => Some(&s.session_id),
            ActiveModeState::AudioRunning(s) => Some(&s.session_id),
        }
    }

    fn active_client_id(&self) -> Option<u64> {
        match self {
            ActiveModeState::Idle => None,
            ActiveModeState::MicRunning(s) => Some(s.client_id),
            ActiveModeState::MicDraining(s) => Some(s.client_id),
            ActiveModeState::AudioRunning(s) => Some(s.client_id),
        }
    }
}

struct Orchestrator {
    config: CoreEngineConfig,
    idle_exit_timeout: Duration,
    idle_deadline: Option<tokio::time::Instant>,
    exiting: bool,
    ingress: Arc<AudioIngressRouter>,
    mic_consumers: Option<mic::audio::AudioConsumers>,
    audio_consumers: Option<audio::audio::AudioConsumers>,
    silero_cache: Arc<SileroModelCache>,
    local_asr: Option<Arc<LocalAsrManager>>,
    /// Managed local MLX `Qwen3-ASR` sidecar (0 orphans: explicitly shut down on every exit path).
    mlx_asr: Arc<MlxAsrManager>,
    bridge: Arc<dyn StenelControlBridge>,
    outbound_tx: mpsc::Sender<ServerEvent>,
    mic_internal_tx: mpsc::UnboundedSender<MicInternalNotice>,
    ipc_shutdown: CancellationToken,
    pending_process_reqs: VecDeque<String>,
    tcc_mic: TccMicState,
    tcc_tap: TccTapState,
    last_local_asr_gen: u64,
    active: ActiveModeState,
}

impl Orchestrator {
    fn arm_idle_deadline(&mut self) {
        if !self.exiting && self.active.is_idle() {
            self.idle_deadline = Some(tokio::time::Instant::now() + self.idle_exit_timeout);
        }
    }

    fn disarm_idle_deadline(&mut self) {
        self.idle_deadline = None;
    }

    fn arm_local_asr_idle_unload(&self) {
        if let Some(ref mgr) = self.local_asr {
            let g = self.last_local_asr_gen.max(mgr.current_generation());
            if g > 0 {
                mgr.arm_idle_unload(g);
            }
        }
    }

    async fn send_event(&mut self, ev: ServerEvent) {
        let _ = self.outbound_tx.send(ev).await;
    }

    fn make_hello_event(&self) -> ServerEvent {
        ServerEvent::Hello {
            protocol_version: PROTOCOL_VERSION,
            helper_version: self.config.helper_version.clone(),
            executable_path: self.config.executable_path.clone(),
            pid: std::process::id(),
            state: self.active.session_state(),
            active_mode: self.active.active_mode(),
        }
    }

    fn make_hello_ack_event(&self, req_id: String, state_override: Option<SessionState>, mode_override: Option<SessionMode>) -> ServerEvent {
        ServerEvent::HelloAck {
            req_id,
            protocol_version: PROTOCOL_VERSION,
            helper_version: self.config.helper_version.clone(),
            executable_path: self.config.executable_path.clone(),
            pid: std::process::id(),
            state: state_override.unwrap_or_else(|| self.active.session_state()),
            active_mode: mode_override.or_else(|| self.active.active_mode()),
        }
    }

    /// Zero-TOCTOU ordered self-exit sequence (ADV-01):
    /// 1. Mark `exiting = true`, disarm idle deadline;
    /// 2. Stop hardware capture immediately;
    /// 3. Cancel IPC server (flushes any queued `shutdown_ack`, drops UDS listener, unlinks `s.sock`);
    /// 4. Unload Paraformer INT8 & Silero VAD models;
    /// 5. Invoke `bridge.request_process_exit(reason_code)`.
    async fn trigger_ordered_exit(&mut self, reason_code: u32) {
        if self.exiting {
            return;
        }
        self.exiting = true;
        self.idle_deadline = None;

        self.ingress.mic.set_capturing(false);
        self.ingress.audio.set_capturing(false);
        self.ingress.audio.set_target_output_running(false);
        self.bridge.stop_capture();

        // Abort any still-active session cleanly before dropping models.
        self.abort_active_session_for_exit().await;

        // Close UDS listener immediately so concurrent `connect()` receives ECONNREFUSED.
        self.ipc_shutdown.cancel();

        // Release cached model memory cleanly.
        self.silero_cache.clear();
        if let Some(ref mgr) = self.local_asr {
            mgr.force_unload_now();
        }

        // Zero-orphan MLX teardown on every exit path (shutdown cmd, 60 s idle, UDS EOF):
        // `POST /shutdown` + stdin EOF + reaped child => 0 processes / 0 MB GPU memory.
        Self::shutdown_mlx_sidecar(Arc::clone(&self.mlx_asr)).await;

        log_line(
            self.config.log_path.as_deref(),
            &format!("requesting ordered process exit (reason_code={reason_code})"),
        );
        self.bridge.request_process_exit(reason_code);
    }

    async fn abort_active_session_for_exit(&mut self) {
        let old = std::mem::replace(&mut self.active, ActiveModeState::Idle);
        match old {
            ActiveModeState::Idle => {}
            ActiveModeState::MicRunning(sess) => {
                let outcome = sess.abort_immediately().await;
                self.mic_consumers = Some(outcome.consumers);
            }
            ActiveModeState::MicDraining(sess) => {
                sess.session_cancel.cancel();
                if let Ok(outcome) = sess.drain_handle.await {
                    self.mic_consumers = Some(outcome.consumers);
                }
            }
            ActiveModeState::AudioRunning(sess) => {
                let (_dummy_tx, mut dummy_rx) = mpsc::channel(1);
                let res = sess
                    .stop_and_drain(
                        false,
                        Duration::from_millis(50),
                        Duration::from_millis(50),
                        &mut dummy_rx,
                        |_| async { AudioDrainInboundDecision::ForceStop },
                    )
                    .await;
                if let Some(c) = res.consumers {
                    self.audio_consumers = Some(c);
                }
                self.last_local_asr_gen = res.last_local_asr_gen;
            }
        }
    }

    async fn run(
        mut self,
        mut inbound_rx: mpsc::Receiver<IpcInbound>,
        mut bridge_rx: mpsc::UnboundedReceiver<BridgeNotice>,
        mut mic_internal_rx: mpsc::UnboundedReceiver<MicInternalNotice>,
        shutdown: CancellationToken,
    ) {
        // Arm initial startup grace window so an orphaned helper exits after 60 s even if
        // Emacs crashes before `connect()`/`hello` (ADV-01).
        self.arm_idle_deadline();

        let mut tick = tokio::time::interval(Duration::from_millis(200));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            if self.exiting || shutdown.is_cancelled() {
                break;
            }

            let has_active_future = matches!(
                self.active,
                ActiveModeState::MicDraining(_) | ActiveModeState::AudioRunning(_)
            );
            let is_audio_running = matches!(self.active, ActiveModeState::AudioRunning(_));
            let idle_deadline = if self.active.is_idle() {
                self.idle_deadline
            } else {
                None
            };

            enum Event {
                Shutdown,
                IdleTimeout,
                Inbound(Option<IpcInbound>),
                Bridge(Option<BridgeNotice>),
                MicInternal(Option<MicInternalNotice>),
                MicDrainDone(Result<mic::MicDrainOutcome, tokio::task::JoinError>),
                AudioPipeline(audio::AudioPipelineEvent),
                Tick,
            }

            let ev = tokio::select! {
                biased;

                _ = shutdown.cancelled() => Event::Shutdown,

                _ = async {
                    if let Some(dl) = idle_deadline {
                        tokio::time::sleep_until(dl).await;
                    }
                }, if idle_deadline.is_some() => Event::IdleTimeout,

                msg = inbound_rx.recv() => Event::Inbound(msg),

                notice = bridge_rx.recv() => Event::Bridge(notice),

                m_int = mic_internal_rx.recv() => Event::MicInternal(m_int),

                active_ev = async {
                    match &mut self.active {
                        ActiveModeState::MicDraining(s) => {
                            Event::MicDrainDone((&mut s.drain_handle).await)
                        }
                        ActiveModeState::AudioRunning(s) => {
                            Event::AudioPipeline(s.next_pipeline_event().await)
                        }
                        _ => std::future::pending().await,
                    }
                }, if has_active_future => active_ev,

                _ = tick.tick(), if is_audio_running => Event::Tick,
            };

            match ev {
                Event::Shutdown => {
                    self.abort_active_session_for_exit().await;
                    break;
                }
                Event::IdleTimeout => {
                    self.trigger_ordered_exit(STENEL_EXIT_REASON_IDLE_TIMEOUT).await;
                    break;
                }
                Event::MicDrainDone(drain_res) => {
                    self.finish_mic_drain(drain_res).await;
                }
                Event::Inbound(Some(msg)) => {
                    self.handle_inbound(msg, &mut inbound_rx).await;
                }
                Event::Inbound(None) => {
                    self.abort_active_session_for_exit().await;
                    break;
                }
                Event::Bridge(Some(notice)) => {
                    self.handle_bridge_notice(notice, &mut inbound_rx).await;
                }
                Event::Bridge(None) => {}
                Event::MicInternal(Some(notice)) => {
                    self.handle_mic_internal(notice).await;
                }
                Event::MicInternal(None) => {}
                Event::AudioPipeline(v_ev) => {
                    let fatal = if let ActiveModeState::AudioRunning(ref mut sess) = self.active {
                        sess.dispatch_pipeline_event(v_ev).await
                    } else {
                        false
                    };
                    if fatal {
                        self.stop_audio_session(false, &mut inbound_rx).await;
                    }
                }
                Event::Tick => {
                    if let ActiveModeState::AudioRunning(ref mut sess) = self.active {
                        sess.handle_periodic_tick().await;
                    }
                }
            }
        }
    }

    async fn finish_mic_drain(
        &mut self,
        drain_res: Result<mic::MicDrainOutcome, tokio::task::JoinError>,
    ) {
        let old = std::mem::replace(&mut self.active, ActiveModeState::Idle);
        let ActiveModeState::MicDraining(sess) = old else {
            return;
        };

        match drain_res {
            Ok(outcome) => {
                self.mic_consumers = Some(outcome.consumers);
                self.arm_local_asr_idle_unload();
                if sess.emit_stopped_on_done {
                    self.send_event(
                        ServerEvent::mic_status(
                            outcome.session_id,
                            SessionState::Stopped,
                            false,
                            self.tcc_mic,
                            self.tcc_tap,
                            sess.corrector_state,
                            sess.offline_local_only,
                        )
                        .with_asr_backend(Some(sess.asr_backend_label.clone())),
                    )
                    .await;
                }
            }
            Err(err) => {
                log_line(
                    self.config.log_path.as_deref(),
                    &format!("mic drain join error: {err}"),
                );
            }
        }
        self.arm_idle_deadline();
    }

    /// Tear the local MLX sidecar down off the async reactor (bounded to 3 s total).
    async fn shutdown_mlx_sidecar(mgr: Arc<MlxAsrManager>) {
        let join = tokio::task::spawn_blocking(move || mgr.shutdown());
        let _ = tokio::time::timeout(Duration::from_secs(3), join).await;
    }

    /// Resolve the effective ASR route for a fresh `start_session`.
    ///
    /// - `Mlx` always tries the local sidecar; `Auto` tries it only when
    ///   [`MlxAsrManager::is_installed`] (a sub-millisecond filesystem probe); `Cloud` never does.
    /// - On success the session runs on the loopback MLX endpoint with a local bearer token, so
    ///   **no cloud key is needed** and `offline_local_only` stays `false` (the LLM corrector is
    ///   still independently gated on `correction_api_key`, i.e. gracefully disabled).
    /// - On failure a non-fatal `mlx_unavailable` diagnostic is emitted and the session falls back
    ///   to the cloud gateway (key present) or the pure local Paraformer pipeline.
    async fn resolve_asr_route(
        &mut self,
        creds: ResolvedCredentials,
        asr: &StartAsrConfig,
        session_id: &str,
    ) -> ResolvedAsrRoute {
        let cloud_fallback_label = if creds.asr_api_key.is_some() {
            ASR_BACKEND_CLOUD
        } else {
            ASR_BACKEND_LOCAL_ONLY
        };
        let fallback_desc = if creds.asr_api_key.is_some() {
            "云端 ASR 网关"
        } else {
            "纯本地 Paraformer 离线模式"
        };

        let try_mlx = match asr.backend {
            AsrBackend::Mlx => true,
            AsrBackend::Auto => self.mlx_asr.is_installed(),
            AsrBackend::Cloud => false,
        };
        if !try_mlx {
            return ResolvedAsrRoute {
                credentials: creds,
                asr_model_override: None,
                backend_label: cloud_fallback_label.to_owned(),
            };
        }

        let requested_model = asr
            .mlx_model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .unwrap_or(mlx_asr::DEFAULT_MLX_ASR_MODEL)
            .to_owned();
        let manager = Arc::clone(&self.mlx_asr);
        let model_for_task = requested_model.clone();
        // Weights load (or a hot reuse probe) is blocking I/O: never park the reactor thread.
        let started =
            tokio::task::spawn_blocking(move || manager.ensure_ready(&model_for_task)).await;

        let failure = match started {
            Ok(Ok(endpoint)) => {
                log_line(
                    self.config.log_path.as_deref(),
                    &format!(
                        "ASR backend=mlx session={session_id} pid={} model={} (no cloud key needed)",
                        endpoint.pid, endpoint.model
                    ),
                );
                return ResolvedAsrRoute {
                    credentials: ResolvedCredentials {
                        asr_api_key: Some(endpoint.auth_token),
                        asr_base_url: endpoint.base_url,
                        correction_api_key: creds.correction_api_key,
                        correction_api_base: creds.correction_api_base,
                        matched_file: creds.matched_file,
                    },
                    asr_model_override: Some(endpoint.model),
                    backend_label: ASR_BACKEND_MLX.to_owned(),
                };
            }
            Ok(Err(err)) => err.to_string(),
            Err(join_err) => format!("MLX 侧车启动任务异常: {join_err}"),
        };

        log_line(
            self.config.log_path.as_deref(),
            &format!(
                "ASR backend=mlx unavailable session={session_id} ({failure}); falling back to {cloud_fallback_label}"
            ),
        );
        // Non-fatal: recording must never be blocked by a missing/broken local sidecar.
        self.send_event(ServerEvent::Error {
            session_id: Some(session_id.to_owned()),
            code: error_code::MLX_UNAVAILABLE.to_owned(),
            fatal: false,
            message: format!(
                "本机 MLX Qwen3-ASR 未能启动（{failure}），已回退{fallback_desc}"
            ),
        })
        .await;

        ResolvedAsrRoute {
            credentials: creds,
            asr_model_override: None,
            backend_label: cloud_fallback_label.to_owned(),
        }
    }

    async fn handle_inbound(
        &mut self,
        msg: IpcInbound,
        inbound_rx: &mut mpsc::Receiver<IpcInbound>,
    ) {
        match msg {
            IpcInbound::ClientConnected { client_id } => {
                log_line(
                    self.config.log_path.as_deref(),
                    &format!("IPC client connected (client_id={client_id})"),
                );
                if self.exiting {
                    return;
                }
                // Requirement 3: Push immediate `hello` frame upon UDS connect.
                let hello = self.make_hello_event();
                self.send_event(hello).await;
                if self.active.is_idle() {
                    self.arm_idle_deadline();
                }
            }
            IpcInbound::ClientDisconnected { client_id, reason } => {
                log_line(
                    self.config.log_path.as_deref(),
                    &format!(
                        "IPC client disconnected (client_id={client_id}, reason={reason:?})"
                    ),
                );
                self.pending_process_reqs.clear();
                if reason == DisconnectReason::Replaced {
                    // Lease handed to new client: abort any old client's session, NEVER exit!
                    if self.active.active_client_id() == Some(client_id) {
                        self.stop_active_session_immediately(false, inbound_rx)
                            .await;
                    }
                    self.arm_idle_deadline();
                } else if reason.is_peer_gone() {
                    // Emacs exited or crashed (EOF/EPIPE): 0 ms stop capture + ordered process exit.
                    self.trigger_ordered_exit(STENEL_EXIT_REASON_CLIENT_EOF).await;
                }
            }
            IpcInbound::Command { client_id, command } => match command {
                ClientCommand::Hello { req_id, .. } => {
                    let ack = self.make_hello_ack_event(req_id, None, None);
                    self.send_event(ack).await;
                    if self.active.is_idle() {
                        self.arm_idle_deadline();
                    }
                }
                ClientCommand::ListAudioProcesses { req_id } => {
                    if self.active.is_idle() {
                        self.arm_idle_deadline();
                    }
                    let should_query = self.pending_process_reqs.is_empty();
                    self.pending_process_reqs.push_back(req_id);
                    if should_query {
                        self.bridge.list_audio_processes();
                    }
                }
                ClientCommand::Shutdown { req_id, reason } => {
                    log_line(
                        self.config.log_path.as_deref(),
                        &format!("shutdown command received (req_id={req_id}, reason={reason})"),
                    );
                    self.ingress.mic.set_capturing(false);
                    self.ingress.audio.set_capturing(false);
                    self.ingress.audio.set_target_output_running(false);
                    self.bridge.stop_capture();
                    self.abort_active_session_for_exit().await;
                    self.send_event(ServerEvent::ShutdownAck { req_id, ok: true })
                        .await;
                    self.trigger_ordered_exit(STENEL_EXIT_REASON_SHUTDOWN_CMD).await;
                }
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
                } => {
                    if self.exiting {
                        self.send_event(ServerEvent::Error {
                            session_id: Some(session_id),
                            code: error_code::INTERNAL_ERROR.to_owned(),
                            fatal: true,
                            message: "Helper 正在退出，请重新拉起".to_owned(),
                        })
                        .await;
                        return;
                    }
                    // Strict single-session mutual exclusion across mic & audio (including draining!).
                    if !self.active.is_idle() {
                        self.send_event(ServerEvent::Error {
                            session_id: Some(session_id),
                            code: error_code::SESSION_CONFLICT.to_owned(),
                            fatal: false,
                            message: format!(
                                "当前已有活跃 {:?} 会话 ({:?})，请先停止当前会话再切换模式",
                                self.active.active_mode(),
                                self.active.session_state()
                            ),
                        })
                        .await;
                        return;
                    }

                    // Physically disarm 60 s idle timer while starting/running/draining (ADV-01).
                    self.disarm_idle_deadline();

                    let explicit_models = models_dir
                        .map(PathBuf::from)
                        .or_else(|| self.config.default_models_dir.clone());
                    let exe_path = if self.config.executable_path.is_empty() {
                        None
                    } else {
                        Some(Path::new(&self.config.executable_path))
                    };
                    let assets = ModelAssetPaths::resolve(explicit_models.as_deref(), exe_path);

                    let Some(vad_path) = assets.silero_vad.clone() else {
                        self.send_event(ServerEvent::Error {
                            session_id: Some(session_id.clone()),
                            code: error_code::MODELS_MISSING.to_owned(),
                            fatal: true,
                            message: "未找到 silero_vad_16k.onnx 模型文件，请先运行模型安装"
                                .to_owned(),
                        })
                        .await;
                        self.emit_stopped_for_failed_start(session_id, mode).await;
                        self.arm_idle_deadline();
                        return;
                    };

                    let silero_arc = match self.silero_cache.get_or_load(&vad_path).await {
                        Ok(m) => m,
                        Err(err) => {
                            self.send_event(ServerEvent::Error {
                                session_id: Some(session_id.clone()),
                                code: error_code::MODELS_MISSING.to_owned(),
                                fatal: true,
                                message: format!("加载 Silero VAD ONNX 失败: {err}"),
                            })
                            .await;
                            self.emit_stopped_for_failed_start(session_id, mode).await;
                            self.arm_idle_deadline();
                            return;
                        }
                    };

                    let creds = self.config.credentials_override.clone().unwrap_or_else(|| {
                        let cred_p = credentials_path.as_deref().map(Path::new);
                        resolve_credentials(cred_p)
                    });

                    // Unified hotword glossary: explicit IPC path -> STENEL_HOTWORDS_PATH ->
                    // ${XDG_CONFIG_HOME}/stenel/hotwords.txt, merged with inline `asr.hotwords`
                    // (deduplicated, 200 terms / 1,500 chars caps).
                    let hotwords = credentials::resolve_and_load_hotwords(
                        asr.hotwords_path.as_deref().map(Path::new),
                        &asr.hotwords,
                    );
                    // Normalize the language hint: trim, and treat a blank string as `None`
                    // so the gateway auto-LID behavior is preserved byte-for-byte.
                    let asr_language = asr
                        .language
                        .as_deref()
                        .map(str::trim)
                        .filter(|code| !code.is_empty())
                        .map(str::to_owned);

                    let ResolvedAsrRoute {
                        credentials: creds,
                        asr_model_override,
                        backend_label: asr_backend_label,
                    } = self.resolve_asr_route(creds, &asr, &session_id).await;
                    let asr_model = asr_model_override.unwrap_or_else(|| asr.model.clone());
                    log_line(
                        self.config.log_path.as_deref(),
                        &format!(
                            "start_session session={session_id} mode={mode:?} asr_backend={asr_backend_label} language={asr_language:?} hotwords={} offline_local_only={}",
                            hotwords.len(),
                            creds.is_offline_local_only()
                        ),
                    );

                    match mode {
                        SessionMode::Mic => {
                            let Some(consumers) = self.mic_consumers.take() else {
                                self.send_event(ServerEvent::Error {
                                    session_id: Some(session_id.clone()),
                                    code: error_code::INTERNAL_ERROR.to_owned(),
                                    fatal: true,
                                    message: "Mic AudioConsumers 不可用".to_owned(),
                                })
                                .await;
                                self.emit_stopped_for_failed_start(session_id, mode).await;
                                self.arm_idle_deadline();
                                return;
                            };

                            self.tcc_tap = TccTapState::Active;
                            let params = MicStartParams {
                                session_id,
                                client_id,
                                asr_model: if asr_model.trim().is_empty() {
                                    "qwen-audio-3.0-asr-flash".to_owned()
                                } else {
                                    asr_model
                                },
                                corrector_model: corrector.model,
                                initial_context,
                                credentials: creds,
                                vad_model_path: vad_path,
                                silero_model: (*silero_arc).clone(),
                                gtcrn_model_path: assets.gtcrn,
                                smart_turn_model_path: assets.smart_turn_model,
                                paraformer_dir: assets.paraformer_dir,
                                local_asr: self.local_asr.clone(),
                                audio_config: self.config.mic_audio_config.clone(),
                                ingress: Arc::clone(&self.ingress.mic),
                                consumers,
                                outbound_tx: self.outbound_tx.clone(),
                                internal_tx: self.mic_internal_tx.clone(),
                                tcc_mic: self.tcc_mic,
                                tcc_tap: self.tcc_tap,
                                asr_language: asr_language.clone(),
                                hotwords: hotwords.clone(),
                                asr_backend_label: asr_backend_label.clone(),
                            };

                            match start_mic_session(params).await {
                                Ok(running) => {
                                    if let Some(ref mgr) = self.local_asr {
                                        self.last_local_asr_gen = mgr.current_generation();
                                    }
                                    self.bridge.start_mic_capture();
                                    self.active = ActiveModeState::MicRunning(running);
                                }
                                Err(fail) => {
                                    self.mic_consumers = Some(fail.consumers);
                                    self.arm_idle_deadline();
                                }
                            }
                        }
                        SessionMode::Audio => {
                            let Some(consumers) = self.audio_consumers.take() else {
                                self.send_event(ServerEvent::Error {
                                    session_id: Some(session_id.clone()),
                                    code: error_code::INTERNAL_ERROR.to_owned(),
                                    fatal: true,
                                    message: "Audio AudioConsumers 不可用".to_owned(),
                                })
                                .await;
                                self.emit_stopped_for_failed_start(session_id, mode).await;
                                self.arm_idle_deadline();
                                return;
                            };

                            let target =
                                CaptureTarget::from_mode_and_filter(target_mode, &target_filter);
                            let params = AudioStartParams {
                                session_id,
                                client_id,
                                target: target.clone(),
                                asr_model,
                                correction_model: corrector.model,
                                credentials: creds,
                                vad_model_path: vad_path,
                                silero_model: (*silero_arc).clone(),
                                gtcrn_model_path: assets.gtcrn,
                                paraformer_dir: assets.paraformer_dir,
                                local_asr: self.local_asr.clone(),
                                audio_config: self.config.audio_audio_config.clone(),
                                vad_config_override: self.config.audio_vad_config_override.clone(),
                                ingress: Arc::clone(&self.ingress.audio),
                                consumers,
                                outbound_tx: self.outbound_tx.clone(),
                                log_path: self.config.log_path.clone(),
                                asr_language: asr_language.clone(),
                                hotwords: hotwords.clone(),
                                asr_backend_label: asr_backend_label.clone(),
                            };

                            match start_audio_session(params).await {
                                Ok(running) => {
                                    self.last_local_asr_gen = running.last_local_asr_gen;
                                    self.bridge.start_audio_capture(&target);
                                    self.active = ActiveModeState::AudioRunning(running);
                                }
                                Err(fail) => {
                                    self.audio_consumers = Some(fail.consumers);
                                    self.arm_idle_deadline();
                                }
                            }
                        }
                    }
                }
                ClientCommand::StopSession {
                    session_id,
                    drain_corrections,
                } => {
                    self.handle_stop_session(session_id, drain_corrections, inbound_rx)
                        .await;
                }
                ClientCommand::ContextSnapshot {
                    session_id,
                    entries,
                } => match &self.active {
                    ActiveModeState::MicRunning(s) if s.session_id == session_id => {
                        s.apply_context_snapshot(entries);
                    }
                    ActiveModeState::MicDraining(s) if s.session_id == session_id => {
                        s.apply_context_snapshot(entries);
                    }
                    _ => {}
                },
                ClientCommand::UpdateTargets {
                    session_id,
                    target_mode,
                    target_filter,
                } => {
                    let target = CaptureTarget::from_mode_and_filter(target_mode, &target_filter);
                    if let ActiveModeState::AudioRunning(ref mut sess) = self.active
                        && sess.session_id == session_id
                        && !sess.draining
                    {
                        sess.target_desc = format_target_desc(&target);
                        self.bridge.update_audio_targets(&target);
                        let st = sess.status_event(SessionState::Recording);
                        self.send_event(st).await;
                    }
                }
            },
        }
    }

    async fn emit_stopped_for_failed_start(&mut self, session_id: String, mode: SessionMode) {
        let ev = match mode {
            SessionMode::Mic => ServerEvent::mic_status(
                session_id,
                SessionState::Stopped,
                false,
                self.tcc_mic,
                self.tcc_tap,
                CorrectorState::Disabled,
                false,
            ),
            SessionMode::Audio => ServerEvent::audio_status(
                session_id,
                SessionState::Stopped,
                TapState::Idle,
                String::new(),
                false,
                CorrectorState::Disabled,
                false,
            ),
        };
        self.send_event(ev).await;
    }

    async fn handle_stop_session(
        &mut self,
        session_id: String,
        drain_corrections: bool,
        inbound_rx: &mut mpsc::Receiver<IpcInbound>,
    ) {
        let matches = self
            .active
            .active_session_id()
            .is_some_and(|active_sid| active_sid == session_id || session_id.is_empty());

        if !matches {
            if self.active.is_idle() {
                self.send_event(ServerEvent::Status {
                    session_id,
                    mode: None,
                    state: SessionState::Stopped,
                    corrector_state: CorrectorState::Disabled,
                    offline_local_only: false,
                    aec_active: None,
                    tcc_mic: None,
                    tcc_tap: None,
                    tap_state: None,
                    target_desc: None,
                    gtcrn_active: None,
                    asr_backend: None,
                })
                .await;
            }
            return;
        }

        // 0 ms Hardware Release Invariant: stop capture BEFORE any drain/await!
        self.ingress.mic.set_capturing(false);
        self.ingress.audio.set_capturing(false);
        self.ingress.audio.set_target_output_running(false);
        self.bridge.stop_capture();

        match &mut self.active {
            ActiveModeState::Idle => {}
            ActiveModeState::MicDraining(sess) => {
                if !drain_corrections {
                    sess.session_cancel.cancel();
                }
            }
            ActiveModeState::MicRunning(_) => {
                if drain_corrections {
                    let old = std::mem::replace(&mut self.active, ActiveModeState::Idle);
                    let ActiveModeState::MicRunning(running) = old else {
                        unreachable!();
                    };
                    let sid = running.session_id.clone();
                    let corr_state = running.corrector_state;
                    let offline = running.offline_local_only;
                    let backend = running.asr_backend_label.clone();
                    self.send_event(
                        ServerEvent::mic_status(
                            sid,
                            SessionState::Draining,
                            true,
                            self.tcc_mic,
                            self.tcc_tap,
                            corr_state,
                            offline,
                        )
                        .with_asr_backend(Some(backend)),
                    )
                    .await;
                    let draining = running.into_graceful_drain(
                        self.config.stage1_drain_timeout,
                        self.config.stage2_drain_timeout,
                        true,
                    );
                    self.active = ActiveModeState::MicDraining(draining);
                } else {
                    self.stop_active_session_immediately(true, inbound_rx).await;
                    self.arm_idle_deadline();
                }
            }
            ActiveModeState::AudioRunning(_) => {
                self.stop_audio_session(drain_corrections, inbound_rx).await;
            }
        }
    }

    async fn stop_audio_session(
        &mut self,
        drain_corrections: bool,
        inbound_rx: &mut mpsc::Receiver<IpcInbound>,
    ) {
        self.ingress.audio.set_capturing(false);
        self.ingress.audio.set_target_output_running(false);
        self.bridge.stop_capture();

        let old = std::mem::replace(&mut self.active, ActiveModeState::Idle);
        let ActiveModeState::AudioRunning(sess) = old else {
            return;
        };

        let active_client_id = sess.client_id;
        let out_tx = self.outbound_tx.clone();
        let helper_version = self.config.helper_version.clone();
        let executable_path = self.config.executable_path.clone();
        let bridge = Arc::clone(&self.bridge);
        let pending_reqs = &mut self.pending_process_reqs;

        let res = sess
            .stop_and_drain(
                drain_corrections,
                self.config.stage1_drain_timeout,
                self.config.stage2_drain_timeout,
                inbound_rx,
                |msg| {
                    let out_tx = out_tx.clone();
                    let hv = helper_version.clone();
                    let exe = executable_path.clone();
                    let br = Arc::clone(&bridge);
                    // Handle EVERY inbound frame during Audio Stage 1/2 drain (ADV-01)!
                    let mut list_req_to_push: Option<String> = None;
                    let decision = match msg {
                        IpcInbound::ClientConnected { .. } => {
                            let hello = ServerEvent::Hello {
                                protocol_version: PROTOCOL_VERSION,
                                helper_version: hv,
                                executable_path: exe,
                                pid: std::process::id(),
                                state: SessionState::Draining,
                                active_mode: Some(SessionMode::Audio),
                            };
                            (AudioDrainInboundDecision::Continue, Some(hello))
                        }
                        IpcInbound::ClientDisconnected { client_id, reason } => {
                            if reason == DisconnectReason::Replaced {
                                if client_id == active_client_id {
                                    (
                                        AudioDrainInboundDecision::AbortWith(
                                            AudioDrainOutcome::ReplacedClient,
                                        ),
                                        None,
                                    )
                                } else {
                                    (AudioDrainInboundDecision::Continue, None)
                                }
                            } else if reason.is_peer_gone() {
                                (
                                    AudioDrainInboundDecision::AbortWith(
                                        AudioDrainOutcome::ClientEof,
                                    ),
                                    None,
                                )
                            } else {
                                (AudioDrainInboundDecision::Continue, None)
                            }
                        }
                        IpcInbound::Command { command, .. } => match command {
                            ClientCommand::StartSession { session_id, .. } => (
                                AudioDrainInboundDecision::Continue,
                                Some(ServerEvent::Error {
                                    session_id: Some(session_id),
                                    code: error_code::SESSION_CONFLICT.to_owned(),
                                    fatal: false,
                                    message: "当前语音会话正在排空尾句，请等待排空完成或强制停止"
                                        .to_owned(),
                                }),
                            ),
                            ClientCommand::Hello { req_id, .. } => (
                                AudioDrainInboundDecision::Continue,
                                Some(ServerEvent::HelloAck {
                                    req_id,
                                    protocol_version: PROTOCOL_VERSION,
                                    helper_version: hv,
                                    executable_path: exe,
                                    pid: std::process::id(),
                                    state: SessionState::Draining,
                                    active_mode: Some(SessionMode::Audio),
                                }),
                            ),
                            ClientCommand::ListAudioProcesses { req_id } => {
                                list_req_to_push = Some(req_id);
                                (AudioDrainInboundDecision::Continue, None)
                            }
                            ClientCommand::Shutdown { req_id, .. } => (
                                AudioDrainInboundDecision::AbortWith(
                                    AudioDrainOutcome::ShutdownRequested,
                                ),
                                Some(ServerEvent::ShutdownAck { req_id, ok: true }),
                            ),
                            ClientCommand::StopSession {
                                drain_corrections: false,
                                ..
                            } => (AudioDrainInboundDecision::ForceStop, None),
                            _ => (AudioDrainInboundDecision::Continue, None),
                        },
                    };
                    if let Some(req_id) = list_req_to_push {
                        let was_empty = pending_reqs.is_empty();
                        pending_reqs.push_back(req_id);
                        if was_empty {
                            br.list_audio_processes();
                        }
                    }
                    async move {
                        if let Some(ev) = decision.1 {
                            let _ = out_tx.send(ev).await;
                        }
                        decision.0
                    }
                },
            )
            .await;

        if let Some(c) = res.consumers {
            self.audio_consumers = Some(c);
        }
        self.last_local_asr_gen = res.last_local_asr_gen;
        self.arm_local_asr_idle_unload();

        match res.outcome {
            AudioDrainOutcome::Completed | AudioDrainOutcome::ReplacedClient => {
                self.arm_idle_deadline();
            }
            AudioDrainOutcome::ClientEof => {
                self.trigger_ordered_exit(STENEL_EXIT_REASON_CLIENT_EOF).await;
            }
            AudioDrainOutcome::ShutdownRequested => {
                self.trigger_ordered_exit(STENEL_EXIT_REASON_SHUTDOWN_CMD).await;
            }
        }
    }

    async fn stop_active_session_immediately(
        &mut self,
        emit_stopped: bool,
        inbound_rx: &mut mpsc::Receiver<IpcInbound>,
    ) {
        self.ingress.mic.set_capturing(false);
        self.ingress.audio.set_capturing(false);
        self.ingress.audio.set_target_output_running(false);
        self.bridge.stop_capture();

        let old = std::mem::replace(&mut self.active, ActiveModeState::Idle);
        match old {
            ActiveModeState::Idle => {}
            ActiveModeState::MicRunning(sess) => {
                let sid = sess.session_id.clone();
                let corr_state = sess.corrector_state;
                let offline = sess.offline_local_only;
                let backend = Some(sess.asr_backend_label.clone());
                let outcome = sess.abort_immediately().await;
                self.mic_consumers = Some(outcome.consumers);
                self.arm_local_asr_idle_unload();
                if emit_stopped {
                    self.send_event(
                        ServerEvent::mic_status(
                            sid,
                            SessionState::Stopped,
                            false,
                            self.tcc_mic,
                            self.tcc_tap,
                            corr_state,
                            offline,
                        )
                        .with_asr_backend(backend.clone()),
                    )
                    .await;
                }
            }
            ActiveModeState::MicDraining(sess) => {
                let sid = sess.session_id.clone();
                let corr_state = sess.corrector_state;
                let offline = sess.offline_local_only;
                let backend = Some(sess.asr_backend_label.clone());
                sess.session_cancel.cancel();
                if let Ok(outcome) = sess.drain_handle.await {
                    self.mic_consumers = Some(outcome.consumers);
                }
                self.arm_local_asr_idle_unload();
                if emit_stopped {
                    self.send_event(
                        ServerEvent::mic_status(
                            sid,
                            SessionState::Stopped,
                            false,
                            self.tcc_mic,
                            self.tcc_tap,
                            corr_state,
                            offline,
                        )
                        .with_asr_backend(backend.clone()),
                    )
                    .await;
                }
            }
            ActiveModeState::AudioRunning(sess) => {
                self.active = ActiveModeState::AudioRunning(sess);
                self.stop_audio_session(false, inbound_rx).await;
            }
        }
    }

    async fn handle_mic_internal(&mut self, notice: MicInternalNotice) {
        match notice {
            MicInternalNotice::AsrFatal { session_id } => {
                if self.active.active_session_id() == Some(session_id.as_str()) {
                    let (_dummy_tx, mut dummy_rx) = mpsc::channel(1);
                    self.stop_active_session_immediately(true, &mut dummy_rx)
                        .await;
                    self.arm_idle_deadline();
                }
            }
            MicInternalNotice::CorrectorHealth { session_id, health } => {
                let mapped = match health {
                    mic::corrector::CorrectorHealth::Ready => CorrectorState::Ready,
                    mic::corrector::CorrectorHealth::Degraded => CorrectorState::Degraded,
                };
                match &mut self.active {
                    ActiveModeState::MicRunning(s) if s.session_id == session_id => {
                        if s.corrector_state != mapped {
                            s.corrector_state = mapped;
                            let ev = ServerEvent::mic_status(
                                s.session_id.clone(),
                                SessionState::Recording,
                                true,
                                self.tcc_mic,
                                self.tcc_tap,
                                mapped,
                                s.offline_local_only,
                            )
                            .with_asr_backend(Some(s.asr_backend_label.clone()));
                            self.send_event(ev).await;
                        }
                    }
                    ActiveModeState::MicDraining(s) if s.session_id == session_id => {
                        if s.corrector_state != mapped {
                            s.corrector_state = mapped;
                            let ev = ServerEvent::mic_status(
                                s.session_id.clone(),
                                SessionState::Draining,
                                true,
                                self.tcc_mic,
                                self.tcc_tap,
                                mapped,
                                s.offline_local_only,
                            )
                            .with_asr_backend(Some(s.asr_backend_label.clone()));
                            self.send_event(ev).await;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    async fn handle_bridge_notice(
        &mut self,
        notice: BridgeNotice,
        inbound_rx: &mut mpsc::Receiver<IpcInbound>,
    ) {
        match notice {
            BridgeNotice::Processes(processes) => {
                while let Some(req_id) = self.pending_process_reqs.pop_front() {
                    self.send_event(ServerEvent::AudioProcesses {
                        req_id,
                        processes: processes.clone(),
                    })
                    .await;
                }
            }
            BridgeNotice::AudioStreamEvent { kind, generation } => {
                log_line(
                    self.config.log_path.as_deref(),
                    &format!("audio stream_event kind={kind:?} gen={generation}"),
                );
                if let ActiveModeState::AudioRunning(ref mut sess) = self.active {
                    sess.handle_stream_event(kind, &self.ingress.audio).await;
                }
            }
            BridgeNotice::Tcc {
                mic_status,
                tap_silent_zero_suspected,
                reason,
            } => {
                let mic = match mic_status {
                    STENEL_TCC_MIC_GRANTED => TccMicState::Granted,
                    STENEL_TCC_MIC_DENIED => TccMicState::Denied,
                    _ => TccMicState::Unknown,
                };
                let tap = if tap_silent_zero_suspected {
                    TccTapState::SilentZeroSuspected
                } else {
                    TccTapState::Active
                };
                let changed = self.tcc_mic != mic || self.tcc_tap != tap;
                self.tcc_mic = mic;
                self.tcc_tap = tap;

                match &mut self.active {
                    ActiveModeState::MicRunning(s) if changed => {
                        let ev = ServerEvent::mic_status(
                            s.session_id.clone(),
                            SessionState::Recording,
                            true,
                            self.tcc_mic,
                            self.tcc_tap,
                            s.corrector_state,
                            s.offline_local_only,
                        )
                        .with_asr_backend(Some(s.asr_backend_label.clone()));
                        self.send_event(ev).await;
                    }
                    ActiveModeState::MicDraining(s) if changed => {
                        let ev = ServerEvent::mic_status(
                            s.session_id.clone(),
                            SessionState::Draining,
                            true,
                            self.tcc_mic,
                            self.tcc_tap,
                            s.corrector_state,
                            s.offline_local_only,
                        )
                        .with_asr_backend(Some(s.asr_backend_label.clone()));
                        self.send_event(ev).await;
                    }
                    ActiveModeState::AudioRunning(s) if !s.draining => {
                        let sid = s.session_id.clone();
                        let next_tap = if tap_silent_zero_suspected {
                            TapState::SilentZeroSuspected
                        } else if s.tap_state == TapState::SilentZeroSuspected {
                            TapState::Active
                        } else {
                            s.tap_state
                        };
                        if next_tap != s.tap_state {
                            s.tap_state = next_tap;
                            let ev = s.status_event(SessionState::Recording);
                            self.send_event(ev).await;
                        }
                        if tap_silent_zero_suspected {
                            self.send_event(ServerEvent::Error {
                                session_id: Some(sid),
                                code: error_code::TAP_SILENT_ZERO.to_owned(),
                                fatal: false,
                                message: reason.unwrap_or_else(|| {
                                    "检测到活跃播放进程但连续收到全零静音，请检查系统录音权限或目标进程"
                                        .to_owned()
                                }),
                            })
                            .await;
                        }
                    }
                    _ => {}
                }
            }
            BridgeNotice::Error {
                code,
                fatal,
                message,
            } => {
                let sid = self.active.active_session_id().map(str::to_owned);
                let norm_code = if code.is_empty() {
                    error_code::INTERNAL_ERROR.to_owned()
                } else {
                    code
                };
                if let ActiveModeState::AudioRunning(ref mut sess) = self.active
                    && !sess.draining
                {
                    let mut changed = false;
                    if norm_code == error_code::TAP_TARGET_EXITED {
                        sess.tap_state = TapState::WaitingForTarget;
                        self.ingress.audio.set_target_output_running(false);
                        changed = true;
                    } else if norm_code == error_code::TAP_SILENT_ZERO
                        || norm_code == error_code::TCC_TAP_SILENT_ZERO
                    {
                        sess.tap_state = TapState::SilentZeroSuspected;
                        changed = true;
                    }
                    if changed {
                        let st = sess.status_event(SessionState::Recording);
                        self.send_event(st).await;
                    }
                }
                self.send_event(ServerEvent::Error {
                    session_id: sid,
                    code: norm_code,
                    fatal,
                    message,
                })
                .await;
                if fatal && !self.active.is_idle() {
                    self.stop_active_session_immediately(true, inbound_rx).await;
                    self.arm_idle_deadline();
                }
            }
        }
    }
}

// ============================================================================
// CoreEngine Public Rust Handle
// ============================================================================

struct RunningRuntime {
    runtime: Runtime,
    shutdown: CancellationToken,
    ipc_shutdown: CancellationToken,
    ipc_task: Option<JoinHandle<()>>,
    orch_task: Option<JoinHandle<()>>,
    bridge_tx: mpsc::UnboundedSender<BridgeNotice>,
    callbacks_enabled: Arc<AtomicBool>,
    ipc_paths: IpcPaths,
}

/// Unified Rust multi-mode core engine handle (also exposed opaquely as `StenelCoreHandle` over C ABI).
pub struct CoreEngine {
    config: CoreEngineConfig,
    ingress: Arc<AudioIngressRouter>,
    mic_consumers: Mutex<Option<mic::audio::AudioConsumers>>,
    audio_consumers: Mutex<Option<audio::audio::AudioConsumers>>,
    silero_cache: Arc<SileroModelCache>,
    local_asr: Option<Arc<LocalAsrManager>>,
    mlx_asr: Arc<MlxAsrManager>,
    running: Mutex<Option<RunningRuntime>>,
}

impl CoreEngine {
    /// Construct a new [`CoreEngine`] without loading any `.onnx` models at startup.
    pub fn new(config: CoreEngineConfig) -> Result<Self, CoreError> {
        let (m_ingress, m_consumers) = mic::audio::create_audio_bridge();
        let (v_ingress, v_consumers) =
            audio::audio::create_audio_bridge(&config.audio_audio_config);
        let local_asr = match config.local_asr_config.clone() {
            Some(cfg) => Some(Arc::new(LocalAsrManager::new(cfg)?)),
            None => None,
        };
        // Reuse the injected (test / advanced) manager or build the default managed one.
        let mlx_asr = match config.mlx_asr_manager.clone() {
            Some(mgr) => mgr,
            None => {
                let exe = if config.executable_path.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(&config.executable_path))
                };
                Arc::new(MlxAsrManager::new(
                    exe,
                    mlx_asr::DEFAULT_MLX_IDLE_EXIT_SECS,
                ))
            }
        };

        Ok(Self {
            config,
            ingress: Arc::new(AudioIngressRouter {
                mic: Arc::new(m_ingress),
                audio: Arc::new(v_ingress),
            }),
            mic_consumers: Mutex::new(Some(m_consumers)),
            audio_consumers: Mutex::new(Some(v_consumers)),
            silero_cache: Arc::new(SileroModelCache::new()),
            local_asr,
            mlx_asr,
            running: Mutex::new(None),
        })
    }

    pub fn ingress(&self) -> &Arc<AudioIngressRouter> {
        &self.ingress
    }

    pub fn local_asr_manager(&self) -> Option<&Arc<LocalAsrManager>> {
        self.local_asr.as_ref()
    }

    pub fn silero_cache(&self) -> &Arc<SileroModelCache> {
        &self.silero_cache
    }

    /// Start the background Tokio runtime, bind the single-instance short-path UDS, and launch
    /// the unified single-loop orchestrator.
    pub fn start_ipc(
        &self,
        ipc_paths: IpcPaths,
        bridge: Arc<dyn StenelControlBridge>,
        callbacks_enabled: Arc<AtomicBool>,
    ) -> Result<IpcPaths, CoreError> {
        let mut guard = self.running.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some() {
            return Err(CoreError::AlreadyStarted);
        }

        let server =
            IpcServer::bind_with_lock_timeout(ipc_paths, self.config.ipc_lock_retry_timeout)?;
        let bound_paths = server.paths().clone();

        let runtime = RuntimeBuilder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .thread_name("st-tokio")
            .build()?;

        let shutdown = CancellationToken::new();
        let ipc_shutdown = shutdown.child_token();

        let (inbound_tx, inbound_rx) = mpsc::channel::<IpcInbound>(128);
        let (outbound_tx, outbound_rx) = mpsc::channel::<ServerEvent>(256);
        let (bridge_tx, bridge_rx) = mpsc::unbounded_channel::<BridgeNotice>();
        let (mic_internal_tx, mic_internal_rx) =
            mpsc::unbounded_channel::<MicInternalNotice>();

        let mic_consumers = self
            .mic_consumers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let audio_consumers = self
            .audio_consumers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();

        let idle_exit_timeout = self
            .config
            .idle_exit_timeout
            .unwrap_or_else(resolve_idle_exit_timeout);

        let orchestrator = Orchestrator {
            config: self.config.clone(),
            idle_exit_timeout,
            idle_deadline: None,
            exiting: false,
            ingress: Arc::clone(&self.ingress),
            mic_consumers,
            audio_consumers,
            silero_cache: Arc::clone(&self.silero_cache),
            local_asr: self.local_asr.clone(),
            mlx_asr: Arc::clone(&self.mlx_asr),
            bridge,
            outbound_tx,
            mic_internal_tx,
            ipc_shutdown: ipc_shutdown.clone(),
            pending_process_reqs: VecDeque::new(),
            tcc_mic: TccMicState::Unknown,
            tcc_tap: TccTapState::Active,
            last_local_asr_gen: 0,
            active: ActiveModeState::Idle,
        };

        let ipc_cancel_clone = ipc_shutdown.clone();
        let ipc_task = runtime.spawn(async move {
            if let Err(err) = server.run(outbound_rx, inbound_tx, ipc_cancel_clone).await {
                eprintln!("StenelHelper: IPC server exited with error: {err}");
            }
        });

        let orch_cancel_clone = shutdown.clone();
        let orch_task = runtime.spawn(orchestrator.run(
            inbound_rx,
            bridge_rx,
            mic_internal_rx,
            orch_cancel_clone,
        ));

        *guard = Some(RunningRuntime {
            runtime,
            shutdown,
            ipc_shutdown,
            ipc_task: Some(ipc_task),
            orch_task: Some(orch_task),
            bridge_tx,
            callbacks_enabled,
            ipc_paths: bound_paths.clone(),
        });

        Ok(bound_paths)
    }

    pub fn bound_ipc_paths(&self) -> Option<IpcPaths> {
        let guard = self.running.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|r| r.ipc_paths.clone())
    }

    fn send_bridge_notice(&self, notice: BridgeNotice) {
        let guard = self.running.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref rt) = *guard {
            let _ = rt.bridge_tx.send(notice);
        }
    }

    /// Report audio stream lifecycle event (control queue).
    pub fn report_audio_stream_event(&self, event_kind: u32, generation: u32) {
        let kind = audio::audio::StreamEventKind::from(event_kind);
        self.ingress.audio.report_stream_event(kind, generation);
        self.send_bridge_notice(BridgeNotice::AudioStreamEvent { kind, generation });
    }

    /// Report TCC microphone / tap silent-zero diagnostics (control queue).
    pub fn report_tcc(
        &self,
        mic_status: i32,
        tap_silent_zero_suspected: bool,
        reason: Option<String>,
    ) {
        self.send_bridge_notice(BridgeNotice::Tcc {
            mic_status,
            tap_silent_zero_suspected,
            reason,
        });
    }

    /// Report enumerated audio processes JSON from Swift (control queue).
    pub fn report_processes_json(&self, json: &str) {
        match parse_audio_processes(json) {
            Ok(list) => self.send_bridge_notice(BridgeNotice::Processes(list)),
            Err(err) => {
                log_line(
                    self.config.log_path.as_deref(),
                    &format!("failed to parse audio processes JSON: {err}"),
                );
                self.send_bridge_notice(BridgeNotice::Processes(Vec::new()));
            }
        }
    }

    /// Report hardware/bridge error from Swift (control queue).
    pub fn report_error(&self, code: String, fatal: bool, message: String) {
        self.send_bridge_notice(BridgeNotice::Error {
            code,
            fatal,
            message,
        });
    }

    /// Idempotent graceful shutdown: disables Swift callbacks first, cancels Tokio + IPC,
    /// joins background tasks, releases `s.sock` / `helper.lock`, and unloads models.
    pub fn shutdown(&self) {
        let rt_opt = {
            let mut guard = self.running.lock().unwrap_or_else(|e| e.into_inner());
            guard.take()
        };

        self.ingress.mic.set_capturing(false);
        self.ingress.audio.set_capturing(false);
        self.ingress.audio.set_target_output_running(false);

        if let Some(mut rt) = rt_opt {
            rt.callbacks_enabled.store(false, Ordering::Release);
            rt.ipc_shutdown.cancel();
            rt.shutdown.cancel();
            let teardown = move || {
                rt.runtime.block_on(async {
                    if let Some(t) = rt.orch_task.take() {
                        let _ = tokio::time::timeout(Duration::from_secs(3), t).await;
                    }
                    if let Some(t) = rt.ipc_task.take() {
                        let _ = tokio::time::timeout(Duration::from_secs(3), t).await;
                    }
                });
                rt.runtime.shutdown_timeout(Duration::from_secs(1));
            };
            if tokio::runtime::Handle::try_current().is_ok() {
                let _ = std::thread::spawn(teardown).join();
            } else {
                teardown();
            }
        }

        self.silero_cache.clear();
        if let Some(ref mgr) = self.local_asr {
            mgr.shutdown();
        }
        // Explicit, idempotent sidecar teardown so process exit leaves 0 MLX children behind.
        self.mlx_asr.shutdown();
    }
}

impl Drop for CoreEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ============================================================================
// C ABI Exports (`include/stenel_core.h`, Rust 2024 `#[unsafe(no_mangle)]`)
// ============================================================================

/// Opaque C ABI handle wrapping [`CoreEngine`].
pub struct StenelCoreHandle {
    engine: CoreEngine,
}

unsafe fn c_str_to_optional_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let s = unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stenel_core_create(
    log_path: *const c_char,
    helper_version: *const c_char,
    executable_path: *const c_char,
) -> *mut StenelCoreHandle {
    let Some(version) = (unsafe { c_str_to_optional_string(helper_version) }) else {
        return std::ptr::null_mut();
    };
    let log_pb = unsafe { c_str_to_optional_string(log_path) }.map(PathBuf::from);
    let exe_pb = unsafe { c_str_to_optional_string(executable_path) }.map(PathBuf::from);

    let mut cfg = CoreEngineConfig::new(version, exe_pb);
    cfg.log_path = log_pb;

    match CoreEngine::new(cfg) {
        Ok(engine) => Box::into_raw(Box::new(StenelCoreHandle { engine })),
        Err(err) => {
            eprintln!("stenel_core_create failed: {err}");
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stenel_core_start_ipc(
    h: *mut StenelCoreHandle,
    cbs: StenelAudioControlCallbacks,
    swift_ctx: *mut c_void,
) -> c_int {
    if h.is_null() {
        return STENEL_ERR_INVALID_ARG;
    }
    let handle = unsafe { &*h };

    let paths_res = if let Some(dir) =
        std::env::var_os(STENEL_IPC_SOCKET_DIR_ENV).filter(|v| !v.is_empty())
    {
        let pb = PathBuf::from(dir);
        if pb.file_name().and_then(|s| s.to_str()) == Some(ipc::IPC_SUBDIR) {
            IpcPaths::from_socket_dir(pb)
        } else {
            IpcPaths::from_base_dir(pb)
        }
    } else {
        IpcPaths::from_default_temp_dir()
    };

    let paths = match paths_res {
        Ok(p) => p,
        Err(err) => {
            log_line(
                handle.engine.config.log_path.as_deref(),
                &format!("stenel_core_start_ipc path error: {err}"),
            );
            return STENEL_ERR_IPC_BIND;
        }
    };

    let callbacks_enabled = Arc::new(AtomicBool::new(true));
    let bridge: Arc<dyn StenelControlBridge> = Arc::new(SwiftControlBridge::new(
        cbs,
        swift_ctx,
        Arc::clone(&callbacks_enabled),
    ));

    match handle.engine.start_ipc(paths, bridge, callbacks_enabled) {
        Ok(_) => STENEL_OK,
        Err(CoreError::AlreadyStarted) => STENEL_ERR_ALREADY_STARTED,
        Err(CoreError::Ipc(IpcError::LockHeld)) => STENEL_ERR_LOCK_HELD,
        Err(err) => {
            log_line(
                handle.engine.config.log_path.as_deref(),
                &format!("stenel_core_start_ipc failed: {err}"),
            );
            STENEL_ERR_IPC_BIND
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stenel_audio_push_mic_near(
    h: *mut StenelCoreHandle,
    mono_samples: *const f32,
    frames: u32,
    host_time_ns: u64,
    sample_time: f64,
    sample_rate: u32,
    generation: u32,
) {
    if h.is_null() || mono_samples.is_null() || frames == 0 {
        return;
    }
    let handle = unsafe { &*h };
    let slice = unsafe { std::slice::from_raw_parts(mono_samples, frames as usize) };
    handle.engine.ingress.mic.push_near(
        slice,
        host_time_ns,
        sample_time,
        sample_rate,
        generation,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stenel_audio_push_mic_far(
    h: *mut StenelCoreHandle,
    left_samples: *const f32,
    right_samples: *const f32,
    frames: u32,
    host_time_ns: u64,
    sample_time: f64,
    sample_rate: u32,
    generation: u32,
) {
    if h.is_null() || left_samples.is_null() || frames == 0 {
        return;
    }
    let handle = unsafe { &*h };
    let n = frames as usize;
    let left = unsafe { std::slice::from_raw_parts(left_samples, n) };
    let right = if right_samples.is_null() {
        left
    } else {
        unsafe { std::slice::from_raw_parts(right_samples, n) }
    };
    handle.engine.ingress.mic.push_far(
        left,
        right,
        host_time_ns,
        sample_time,
        sample_rate,
        generation,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stenel_audio_update_mic_latencies(
    h: *mut StenelCoreHandle,
    out_total_ns: u64,
    in_total_ns: u64,
    near_sr: u32,
    far_sr: u32,
    generation: u32,
) {
    if h.is_null() {
        return;
    }
    let handle = unsafe { &*h };
    handle.engine.ingress.mic.update_latencies(
        out_total_ns,
        in_total_ns,
        near_sr,
        far_sr,
        generation,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stenel_audio_push_system_audio(
    h: *mut StenelCoreHandle,
    left_samples: *const f32,
    right_samples: *const f32,
    frames: u32,
    host_time_ns: u64,
    sample_time: f64,
    sample_rate: u32,
    generation: u32,
) {
    if h.is_null() || left_samples.is_null() || frames == 0 {
        return;
    }
    let handle = unsafe { &*h };
    let n = frames as usize;
    let left = unsafe { std::slice::from_raw_parts(left_samples, n) };
    let right = if right_samples.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(right_samples, n) })
    };
    let _ = handle.engine.ingress.audio.push_system(
        left,
        right,
        host_time_ns,
        sample_time,
        sample_rate,
        generation,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stenel_audio_report_stream_event(
    h: *mut StenelCoreHandle,
    event_kind: u32,
    generation: u32,
) {
    if h.is_null() {
        return;
    }
    let handle = unsafe { &*h };
    handle
        .engine
        .report_audio_stream_event(event_kind, generation);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stenel_audio_report_tcc(
    h: *mut StenelCoreHandle,
    mic_status: c_int,
    tap_silent_zero_suspected: c_int,
    reason_utf8: *const c_char,
) {
    if h.is_null() {
        return;
    }
    let handle = unsafe { &*h };
    let reason = unsafe { c_str_to_optional_string(reason_utf8) };
    handle
        .engine
        .report_tcc(mic_status, tap_silent_zero_suspected != 0, reason);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stenel_audio_report_processes(
    h: *mut StenelCoreHandle,
    json_utf8: *const c_char,
) {
    if h.is_null() || json_utf8.is_null() {
        return;
    }
    let handle = unsafe { &*h };
    let raw = unsafe { CStr::from_ptr(json_utf8) }.to_string_lossy();
    handle.engine.report_processes_json(&raw);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stenel_audio_report_error(
    h: *mut StenelCoreHandle,
    code: *const c_char,
    fatal: c_int,
    message: *const c_char,
) {
    if h.is_null() {
        return;
    }
    let handle = unsafe { &*h };
    let code_str = unsafe { c_str_to_optional_string(code) }.unwrap_or_default();
    let msg_str = unsafe { c_str_to_optional_string(message) }.unwrap_or_default();
    handle.engine.report_error(code_str, fatal != 0, msg_str);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stenel_core_shutdown(h: *mut StenelCoreHandle) {
    if h.is_null() {
        return;
    }
    let handle = unsafe { &*h };
    handle.engine.shutdown();
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stenel_core_destroy(h: *mut StenelCoreHandle) {
    if h.is_null() {
        return;
    }
    let boxed = unsafe { Box::from_raw(h) };
    boxed.engine.shutdown();
    drop(boxed);
}
