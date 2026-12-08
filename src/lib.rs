//! Unified Rust `staticlib` + `rlib` core engine for `EmacsSpeechHelper.app`.
//!
//! Exports the 12-symbol C ABI declared in `include/emacs_speech_core.h` (`es_*` / `ES_*`)
//! and orchestrates both zero-regression pipelines under one shared short-path UDS (`es-v1/s.sock`),
//! one shared `SileroModelCache`, one shared `LocalAsrManager` (Paraformer INT8), one shared
//! `credentials` resolver with graceful offline degradation, and one single-loop 60 s warm-residency
//! / UDS EOF lifecycle state machine.

pub mod credentials;
pub mod ipc;
pub mod local_asr;
pub mod meeting;
pub mod silero;
pub mod voice;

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
    AudioProcessInfo, CaptureTarget, ClientCommand, CorrectorState, DisconnectReason, IpcError,
    IpcInbound, IpcPaths, IpcServer, PROTOCOL_VERSION, ServerEvent, SessionMode, SessionState,
    TapState, TccMicState, TccTapState, error_code, parse_audio_processes,
};
use crate::local_asr::{LocalAsrConfig, LocalAsrError, LocalAsrManager};
use crate::meeting::{
    DEFAULT_STAGE1_DRAIN_TIMEOUT as MEETING_STAGE1_TIMEOUT,
    DEFAULT_STAGE2_DRAIN_TIMEOUT as MEETING_STAGE2_TIMEOUT, MeetingDrainingSession,
    MeetingInternalNotice, MeetingRunningSession, MeetingStartParams, start_meeting_session,
};
use crate::silero::SileroModelCache;
use crate::voice::{
    STAGE1_DRAIN_TIMEOUT as VOICE_STAGE1_TIMEOUT, STAGE2_DRAIN_TIMEOUT as VOICE_STAGE2_TIMEOUT,
    VoiceActiveSession, VoiceDrainInboundDecision, VoiceDrainOutcome, VoiceStartParams,
    format_target_desc, start_voice_session,
};

// ============================================================================
// C ABI Constants (`include/emacs_speech_core.h`)
// ============================================================================

pub const ES_OK: c_int = 0;
pub const ES_ERR_INVALID_ARG: c_int = -1;
pub const ES_ERR_ALREADY_STARTED: c_int = -2;
pub const ES_ERR_LOCK_HELD: c_int = -3;
pub const ES_ERR_IPC_BIND: c_int = -4;

pub const ES_TCC_MIC_UNKNOWN: c_int = 0;
pub const ES_TCC_MIC_GRANTED: c_int = 1;
pub const ES_TCC_MIC_DENIED: c_int = 2;

pub const ES_TARGET_GLOBAL_EXCLUDE_SELF: u32 = 0;
pub const ES_TARGET_BUNDLE_IDS: u32 = 1;
pub const ES_TARGET_PIDS: u32 = 2;

pub const ES_STREAM_EVENT_UNKNOWN: u32 = 0;
pub const ES_STREAM_EVENT_TOPOLOGY_REBUILD: u32 = 1;
pub const ES_STREAM_EVENT_PAUSED: u32 = 2;
pub const ES_STREAM_EVENT_RESUMED: u32 = 3;
pub const ES_STREAM_EVENT_SEEK: u32 = 4;
pub const ES_STREAM_EVENT_TARGETS_UPDATED: u32 = 5;

pub const ES_EXIT_REASON_IDLE_TIMEOUT: u32 = 0;
pub const ES_EXIT_REASON_CLIENT_EOF: u32 = 1;
pub const ES_EXIT_REASON_SHUTDOWN_CMD: u32 = 2;
pub const ES_EXIT_REASON_FATAL_INTERNAL: u32 = 3;

/// Optional environment override for UDS socket directory (used by integration tests).
pub const ES_IPC_SOCKET_DIR_ENV: &str = "ES_IPC_SOCKET_DIR";

/// Environment override for the 60 s idle auto-exit timeout (seconds; supports float e.g. `0.5`).
pub const EMACS_SPEECH_IDLE_EXIT_SECS_ENV: &str = "EMACS_SPEECH_IDLE_EXIT_SECS";

/// Default warm-residency idle auto-exit window (60 s).
pub const DEFAULT_IDLE_EXIT_SECS: u64 = 60;

/// Resolve the idle exit timeout from `EMACS_SPEECH_IDLE_EXIT_SECS` or default 60 s.
pub fn resolve_idle_exit_timeout() -> Duration {
    if let Ok(raw) = std::env::var(EMACS_SPEECH_IDLE_EXIT_SECS_ENV)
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
        let _ = writeln!(file, "[emacs-speech-core] {msg}");
        return;
    }
    eprintln!("[emacs-speech-core] {msg}");
}

// ============================================================================
// C ABI Callback Struct & Control Bridge Abstraction
// ============================================================================

/// Swift-provided lifecycle & capture callbacks matching `EsAudioControlCallbacks`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct EsAudioControlCallbacks {
    pub start_meeting_capture: Option<unsafe extern "C" fn(swift_ctx: *mut c_void)>,
    pub start_voice_capture: Option<
        unsafe extern "C" fn(
            swift_ctx: *mut c_void,
            target_mode: u32,
            target_filter_utf8: *const c_char,
        ),
    >,
    pub update_voice_targets: Option<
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
pub trait SpeechControlBridge: Send + Sync {
    fn start_meeting_capture(&self);
    fn start_voice_capture(&self, target: &CaptureTarget);
    fn update_voice_targets(&self, target: &CaptureTarget);
    fn stop_capture(&self);
    fn list_audio_processes(&self);
    fn request_process_exit(&self, reason_code: u32);
}

struct SwiftControlBridge {
    cbs: EsAudioControlCallbacks,
    swift_ctx: usize,
    enabled: Arc<AtomicBool>,
    exit_sent: AtomicBool,
}

impl SwiftControlBridge {
    fn new(
        cbs: EsAudioControlCallbacks,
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

impl SpeechControlBridge for SwiftControlBridge {
    fn start_meeting_capture(&self) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        if let Some(cb) = self.cbs.start_meeting_capture {
            unsafe { cb(self.swift_ctx as *mut c_void) };
        }
    }

    fn start_voice_capture(&self, target: &CaptureTarget) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        let Some(cb) = self.cbs.start_voice_capture else {
            return;
        };
        let (mode, filter_json) = target.to_c_abi_args();
        let c_filter = CString::new(filter_json).ok();
        let ptr = c_filter.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
        unsafe { cb(self.swift_ctx as *mut c_void, mode, ptr) };
    }

    fn update_voice_targets(&self, target: &CaptureTarget) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        let Some(cb) = self.cbs.update_voice_targets else {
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

impl SpeechControlBridge for NoopControlBridge {
    fn start_meeting_capture(&self) {}
    fn start_voice_capture(&self, _target: &CaptureTarget) {}
    fn update_voice_targets(&self, _target: &CaptureTarget) {}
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
    pub meeting: Arc<meeting::audio::AudioIngress>,
    pub voice: Arc<voice::audio::AudioIngress>,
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
    pub meeting_audio_config: meeting::audio::AudioConfig,
    pub voice_audio_config: voice::audio::AudioConfig,
    pub voice_vad_config_override: Option<voice::vad::VadConfig>,
    pub local_asr_config: Option<LocalAsrConfig>,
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
            meeting_audio_config: meeting::audio::AudioConfig::default(),
            voice_audio_config: voice::audio::AudioConfig::default(),
            voice_vad_config_override: None,
            local_asr_config: Some(local_cfg),
            stage1_drain_timeout: MEETING_STAGE1_TIMEOUT.max(VOICE_STAGE1_TIMEOUT),
            stage2_drain_timeout: MEETING_STAGE2_TIMEOUT.max(VOICE_STAGE2_TIMEOUT),
            ipc_lock_retry_timeout: ipc::DEFAULT_LOCK_RETRY_MAX_WAIT,
        }
    }
}

// ============================================================================
// Internal Bridge Notices & Single-Loop Orchestrator State
// ============================================================================

#[derive(Debug)]
enum BridgeNotice {
    VoiceStreamEvent {
        kind: voice::audio::StreamEventKind,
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

enum ActiveModeState {
    Idle,
    MeetingRunning(MeetingRunningSession),
    MeetingDraining(MeetingDrainingSession),
    VoiceRunning(VoiceActiveSession),
}

impl ActiveModeState {
    fn session_state(&self) -> SessionState {
        match self {
            ActiveModeState::Idle => SessionState::Idle,
            ActiveModeState::MeetingRunning(_) | ActiveModeState::VoiceRunning(_) => {
                SessionState::Recording
            }
            ActiveModeState::MeetingDraining(_) => SessionState::Draining,
        }
    }

    fn active_mode(&self) -> Option<SessionMode> {
        match self {
            ActiveModeState::Idle => None,
            ActiveModeState::MeetingRunning(_) | ActiveModeState::MeetingDraining(_) => {
                Some(SessionMode::Meeting)
            }
            ActiveModeState::VoiceRunning(_) => Some(SessionMode::Voice),
        }
    }

    fn is_idle(&self) -> bool {
        matches!(self, ActiveModeState::Idle)
    }

    fn active_session_id(&self) -> Option<&str> {
        match self {
            ActiveModeState::Idle => None,
            ActiveModeState::MeetingRunning(s) => Some(&s.session_id),
            ActiveModeState::MeetingDraining(s) => Some(&s.session_id),
            ActiveModeState::VoiceRunning(s) => Some(&s.session_id),
        }
    }

    fn active_client_id(&self) -> Option<u64> {
        match self {
            ActiveModeState::Idle => None,
            ActiveModeState::MeetingRunning(s) => Some(s.client_id),
            ActiveModeState::MeetingDraining(s) => Some(s.client_id),
            ActiveModeState::VoiceRunning(s) => Some(s.client_id),
        }
    }
}

struct Orchestrator {
    config: CoreEngineConfig,
    idle_exit_timeout: Duration,
    idle_deadline: Option<tokio::time::Instant>,
    exiting: bool,
    ingress: Arc<AudioIngressRouter>,
    meeting_consumers: Option<meeting::audio::AudioConsumers>,
    voice_consumers: Option<voice::audio::AudioConsumers>,
    silero_cache: Arc<SileroModelCache>,
    local_asr: Option<Arc<LocalAsrManager>>,
    bridge: Arc<dyn SpeechControlBridge>,
    outbound_tx: mpsc::Sender<ServerEvent>,
    meeting_internal_tx: mpsc::UnboundedSender<MeetingInternalNotice>,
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

        self.ingress.meeting.set_capturing(false);
        self.ingress.voice.set_capturing(false);
        self.ingress.voice.set_target_output_running(false);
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
            ActiveModeState::MeetingRunning(sess) => {
                let outcome = sess.abort_immediately().await;
                self.meeting_consumers = Some(outcome.consumers);
            }
            ActiveModeState::MeetingDraining(sess) => {
                sess.session_cancel.cancel();
                if let Ok(outcome) = sess.drain_handle.await {
                    self.meeting_consumers = Some(outcome.consumers);
                }
            }
            ActiveModeState::VoiceRunning(sess) => {
                let (_dummy_tx, mut dummy_rx) = mpsc::channel(1);
                let res = sess
                    .stop_and_drain(
                        false,
                        Duration::from_millis(50),
                        Duration::from_millis(50),
                        &mut dummy_rx,
                        |_| async { VoiceDrainInboundDecision::ForceStop },
                    )
                    .await;
                if let Some(c) = res.consumers {
                    self.voice_consumers = Some(c);
                }
                self.last_local_asr_gen = res.last_local_asr_gen;
            }
        }
    }

    async fn run(
        mut self,
        mut inbound_rx: mpsc::Receiver<IpcInbound>,
        mut bridge_rx: mpsc::UnboundedReceiver<BridgeNotice>,
        mut meeting_internal_rx: mpsc::UnboundedReceiver<MeetingInternalNotice>,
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
                ActiveModeState::MeetingDraining(_) | ActiveModeState::VoiceRunning(_)
            );
            let is_voice_running = matches!(self.active, ActiveModeState::VoiceRunning(_));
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
                MeetingInternal(Option<MeetingInternalNotice>),
                MeetingDrainDone(Result<meeting::MeetingDrainOutcome, tokio::task::JoinError>),
                VoicePipeline(voice::VoicePipelineEvent),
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

                m_int = meeting_internal_rx.recv() => Event::MeetingInternal(m_int),

                active_ev = async {
                    match &mut self.active {
                        ActiveModeState::MeetingDraining(s) => {
                            Event::MeetingDrainDone((&mut s.drain_handle).await)
                        }
                        ActiveModeState::VoiceRunning(s) => {
                            Event::VoicePipeline(s.next_pipeline_event().await)
                        }
                        _ => std::future::pending().await,
                    }
                }, if has_active_future => active_ev,

                _ = tick.tick(), if is_voice_running => Event::Tick,
            };

            match ev {
                Event::Shutdown => {
                    self.abort_active_session_for_exit().await;
                    break;
                }
                Event::IdleTimeout => {
                    self.trigger_ordered_exit(ES_EXIT_REASON_IDLE_TIMEOUT).await;
                    break;
                }
                Event::MeetingDrainDone(drain_res) => {
                    self.finish_meeting_drain(drain_res).await;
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
                Event::MeetingInternal(Some(notice)) => {
                    self.handle_meeting_internal(notice).await;
                }
                Event::MeetingInternal(None) => {}
                Event::VoicePipeline(v_ev) => {
                    let fatal = if let ActiveModeState::VoiceRunning(ref mut sess) = self.active {
                        sess.dispatch_pipeline_event(v_ev).await
                    } else {
                        false
                    };
                    if fatal {
                        self.stop_voice_session(false, &mut inbound_rx).await;
                    }
                }
                Event::Tick => {
                    if let ActiveModeState::VoiceRunning(ref mut sess) = self.active {
                        sess.handle_periodic_tick().await;
                    }
                }
            }
        }
    }

    async fn finish_meeting_drain(
        &mut self,
        drain_res: Result<meeting::MeetingDrainOutcome, tokio::task::JoinError>,
    ) {
        let old = std::mem::replace(&mut self.active, ActiveModeState::Idle);
        let ActiveModeState::MeetingDraining(sess) = old else {
            return;
        };

        match drain_res {
            Ok(outcome) => {
                self.meeting_consumers = Some(outcome.consumers);
                self.arm_local_asr_idle_unload();
                if sess.emit_stopped_on_done {
                    self.send_event(ServerEvent::meeting_status(
                        outcome.session_id,
                        SessionState::Stopped,
                        false,
                        self.tcc_mic,
                        self.tcc_tap,
                        sess.corrector_state,
                        sess.offline_local_only,
                    ))
                    .await;
                }
            }
            Err(err) => {
                log_line(
                    self.config.log_path.as_deref(),
                    &format!("meeting drain join error: {err}"),
                );
            }
        }
        self.arm_idle_deadline();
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
                    self.trigger_ordered_exit(ES_EXIT_REASON_CLIENT_EOF).await;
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
                    self.ingress.meeting.set_capturing(false);
                    self.ingress.voice.set_capturing(false);
                    self.ingress.voice.set_target_output_running(false);
                    self.bridge.stop_capture();
                    self.abort_active_session_for_exit().await;
                    self.send_event(ServerEvent::ShutdownAck { req_id, ok: true })
                        .await;
                    self.trigger_ordered_exit(ES_EXIT_REASON_SHUTDOWN_CMD).await;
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
                    // Strict single-session mutual exclusion across meeting & voice (including draining!).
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

                    match mode {
                        SessionMode::Meeting => {
                            let Some(consumers) = self.meeting_consumers.take() else {
                                self.send_event(ServerEvent::Error {
                                    session_id: Some(session_id.clone()),
                                    code: error_code::INTERNAL_ERROR.to_owned(),
                                    fatal: true,
                                    message: "Meeting AudioConsumers 不可用".to_owned(),
                                })
                                .await;
                                self.emit_stopped_for_failed_start(session_id, mode).await;
                                self.arm_idle_deadline();
                                return;
                            };

                            self.tcc_tap = TccTapState::Active;
                            let params = MeetingStartParams {
                                session_id,
                                client_id,
                                asr_model: if asr.model.trim().is_empty() {
                                    "qwen-audio-3.0-asr-flash".to_owned()
                                } else {
                                    asr.model
                                },
                                corrector_model: corrector.model,
                                initial_context,
                                credentials: creds,
                                vad_model_path: vad_path,
                                silero_model: (*silero_arc).clone(),
                                paraformer_dir: assets.paraformer_dir,
                                local_asr: self.local_asr.clone(),
                                audio_config: self.config.meeting_audio_config.clone(),
                                ingress: Arc::clone(&self.ingress.meeting),
                                consumers,
                                outbound_tx: self.outbound_tx.clone(),
                                internal_tx: self.meeting_internal_tx.clone(),
                                tcc_mic: self.tcc_mic,
                                tcc_tap: self.tcc_tap,
                            };

                            match start_meeting_session(params).await {
                                Ok(running) => {
                                    if let Some(ref mgr) = self.local_asr {
                                        self.last_local_asr_gen = mgr.current_generation();
                                    }
                                    self.bridge.start_meeting_capture();
                                    self.active = ActiveModeState::MeetingRunning(running);
                                }
                                Err(fail) => {
                                    self.meeting_consumers = Some(fail.consumers);
                                    self.arm_idle_deadline();
                                }
                            }
                        }
                        SessionMode::Voice => {
                            let Some(consumers) = self.voice_consumers.take() else {
                                self.send_event(ServerEvent::Error {
                                    session_id: Some(session_id.clone()),
                                    code: error_code::INTERNAL_ERROR.to_owned(),
                                    fatal: true,
                                    message: "Voice AudioConsumers 不可用".to_owned(),
                                })
                                .await;
                                self.emit_stopped_for_failed_start(session_id, mode).await;
                                self.arm_idle_deadline();
                                return;
                            };

                            let target =
                                CaptureTarget::from_mode_and_filter(target_mode, &target_filter);
                            let params = VoiceStartParams {
                                session_id,
                                client_id,
                                target: target.clone(),
                                asr_model: asr.model,
                                correction_model: corrector.model,
                                credentials: creds,
                                vad_model_path: vad_path,
                                silero_model: (*silero_arc).clone(),
                                gtcrn_model_path: assets.gtcrn,
                                paraformer_dir: assets.paraformer_dir,
                                local_asr: self.local_asr.clone(),
                                audio_config: self.config.voice_audio_config.clone(),
                                vad_config_override: self.config.voice_vad_config_override.clone(),
                                ingress: Arc::clone(&self.ingress.voice),
                                consumers,
                                outbound_tx: self.outbound_tx.clone(),
                                log_path: self.config.log_path.clone(),
                            };

                            match start_voice_session(params).await {
                                Ok(running) => {
                                    self.last_local_asr_gen = running.last_local_asr_gen;
                                    self.bridge.start_voice_capture(&target);
                                    self.active = ActiveModeState::VoiceRunning(running);
                                }
                                Err(fail) => {
                                    self.voice_consumers = Some(fail.consumers);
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
                    ActiveModeState::MeetingRunning(s) if s.session_id == session_id => {
                        s.apply_context_snapshot(entries);
                    }
                    ActiveModeState::MeetingDraining(s) if s.session_id == session_id => {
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
                    if let ActiveModeState::VoiceRunning(ref mut sess) = self.active
                        && sess.session_id == session_id
                        && !sess.draining
                    {
                        sess.target_desc = format_target_desc(&target);
                        self.bridge.update_voice_targets(&target);
                        let st = sess.status_event(SessionState::Recording);
                        self.send_event(st).await;
                    }
                }
            },
        }
    }

    async fn emit_stopped_for_failed_start(&mut self, session_id: String, mode: SessionMode) {
        let ev = match mode {
            SessionMode::Meeting => ServerEvent::meeting_status(
                session_id,
                SessionState::Stopped,
                false,
                self.tcc_mic,
                self.tcc_tap,
                CorrectorState::Disabled,
                false,
            ),
            SessionMode::Voice => ServerEvent::voice_status(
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
                })
                .await;
            }
            return;
        }

        // 0 ms Hardware Release Invariant: stop capture BEFORE any drain/await!
        self.ingress.meeting.set_capturing(false);
        self.ingress.voice.set_capturing(false);
        self.ingress.voice.set_target_output_running(false);
        self.bridge.stop_capture();

        match &mut self.active {
            ActiveModeState::Idle => {}
            ActiveModeState::MeetingDraining(sess) => {
                if !drain_corrections {
                    sess.session_cancel.cancel();
                }
            }
            ActiveModeState::MeetingRunning(_) => {
                if drain_corrections {
                    let old = std::mem::replace(&mut self.active, ActiveModeState::Idle);
                    let ActiveModeState::MeetingRunning(running) = old else {
                        unreachable!();
                    };
                    let sid = running.session_id.clone();
                    let corr_state = running.corrector_state;
                    let offline = running.offline_local_only;
                    self.send_event(ServerEvent::meeting_status(
                        sid,
                        SessionState::Draining,
                        true,
                        self.tcc_mic,
                        self.tcc_tap,
                        corr_state,
                        offline,
                    ))
                    .await;
                    let draining = running.into_graceful_drain(
                        self.config.stage1_drain_timeout,
                        self.config.stage2_drain_timeout,
                        true,
                    );
                    self.active = ActiveModeState::MeetingDraining(draining);
                } else {
                    self.stop_active_session_immediately(true, inbound_rx).await;
                    self.arm_idle_deadline();
                }
            }
            ActiveModeState::VoiceRunning(_) => {
                self.stop_voice_session(drain_corrections, inbound_rx).await;
            }
        }
    }

    async fn stop_voice_session(
        &mut self,
        drain_corrections: bool,
        inbound_rx: &mut mpsc::Receiver<IpcInbound>,
    ) {
        self.ingress.voice.set_capturing(false);
        self.ingress.voice.set_target_output_running(false);
        self.bridge.stop_capture();

        let old = std::mem::replace(&mut self.active, ActiveModeState::Idle);
        let ActiveModeState::VoiceRunning(sess) = old else {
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
                    // Handle EVERY inbound frame during Voice Stage 1/2 drain (ADV-01)!
                    let mut list_req_to_push: Option<String> = None;
                    let decision = match msg {
                        IpcInbound::ClientConnected { .. } => {
                            let hello = ServerEvent::Hello {
                                protocol_version: PROTOCOL_VERSION,
                                helper_version: hv,
                                executable_path: exe,
                                pid: std::process::id(),
                                state: SessionState::Draining,
                                active_mode: Some(SessionMode::Voice),
                            };
                            (VoiceDrainInboundDecision::Continue, Some(hello))
                        }
                        IpcInbound::ClientDisconnected { client_id, reason } => {
                            if reason == DisconnectReason::Replaced {
                                if client_id == active_client_id {
                                    (
                                        VoiceDrainInboundDecision::AbortWith(
                                            VoiceDrainOutcome::ReplacedClient,
                                        ),
                                        None,
                                    )
                                } else {
                                    (VoiceDrainInboundDecision::Continue, None)
                                }
                            } else if reason.is_peer_gone() {
                                (
                                    VoiceDrainInboundDecision::AbortWith(
                                        VoiceDrainOutcome::ClientEof,
                                    ),
                                    None,
                                )
                            } else {
                                (VoiceDrainInboundDecision::Continue, None)
                            }
                        }
                        IpcInbound::Command { command, .. } => match command {
                            ClientCommand::StartSession { session_id, .. } => (
                                VoiceDrainInboundDecision::Continue,
                                Some(ServerEvent::Error {
                                    session_id: Some(session_id),
                                    code: error_code::SESSION_CONFLICT.to_owned(),
                                    fatal: false,
                                    message: "当前语音会话正在排空尾句，请等待排空完成或强制停止"
                                        .to_owned(),
                                }),
                            ),
                            ClientCommand::Hello { req_id, .. } => (
                                VoiceDrainInboundDecision::Continue,
                                Some(ServerEvent::HelloAck {
                                    req_id,
                                    protocol_version: PROTOCOL_VERSION,
                                    helper_version: hv,
                                    executable_path: exe,
                                    pid: std::process::id(),
                                    state: SessionState::Draining,
                                    active_mode: Some(SessionMode::Voice),
                                }),
                            ),
                            ClientCommand::ListAudioProcesses { req_id } => {
                                list_req_to_push = Some(req_id);
                                (VoiceDrainInboundDecision::Continue, None)
                            }
                            ClientCommand::Shutdown { req_id, .. } => (
                                VoiceDrainInboundDecision::AbortWith(
                                    VoiceDrainOutcome::ShutdownRequested,
                                ),
                                Some(ServerEvent::ShutdownAck { req_id, ok: true }),
                            ),
                            ClientCommand::StopSession {
                                drain_corrections: false,
                                ..
                            } => (VoiceDrainInboundDecision::ForceStop, None),
                            _ => (VoiceDrainInboundDecision::Continue, None),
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
            self.voice_consumers = Some(c);
        }
        self.last_local_asr_gen = res.last_local_asr_gen;
        self.arm_local_asr_idle_unload();

        match res.outcome {
            VoiceDrainOutcome::Completed | VoiceDrainOutcome::ReplacedClient => {
                self.arm_idle_deadline();
            }
            VoiceDrainOutcome::ClientEof => {
                self.trigger_ordered_exit(ES_EXIT_REASON_CLIENT_EOF).await;
            }
            VoiceDrainOutcome::ShutdownRequested => {
                self.trigger_ordered_exit(ES_EXIT_REASON_SHUTDOWN_CMD).await;
            }
        }
    }

    async fn stop_active_session_immediately(
        &mut self,
        emit_stopped: bool,
        inbound_rx: &mut mpsc::Receiver<IpcInbound>,
    ) {
        self.ingress.meeting.set_capturing(false);
        self.ingress.voice.set_capturing(false);
        self.ingress.voice.set_target_output_running(false);
        self.bridge.stop_capture();

        let old = std::mem::replace(&mut self.active, ActiveModeState::Idle);
        match old {
            ActiveModeState::Idle => {}
            ActiveModeState::MeetingRunning(sess) => {
                let sid = sess.session_id.clone();
                let corr_state = sess.corrector_state;
                let offline = sess.offline_local_only;
                let outcome = sess.abort_immediately().await;
                self.meeting_consumers = Some(outcome.consumers);
                self.arm_local_asr_idle_unload();
                if emit_stopped {
                    self.send_event(ServerEvent::meeting_status(
                        sid,
                        SessionState::Stopped,
                        false,
                        self.tcc_mic,
                        self.tcc_tap,
                        corr_state,
                        offline,
                    ))
                    .await;
                }
            }
            ActiveModeState::MeetingDraining(sess) => {
                let sid = sess.session_id.clone();
                let corr_state = sess.corrector_state;
                let offline = sess.offline_local_only;
                sess.session_cancel.cancel();
                if let Ok(outcome) = sess.drain_handle.await {
                    self.meeting_consumers = Some(outcome.consumers);
                }
                self.arm_local_asr_idle_unload();
                if emit_stopped {
                    self.send_event(ServerEvent::meeting_status(
                        sid,
                        SessionState::Stopped,
                        false,
                        self.tcc_mic,
                        self.tcc_tap,
                        corr_state,
                        offline,
                    ))
                    .await;
                }
            }
            ActiveModeState::VoiceRunning(sess) => {
                self.active = ActiveModeState::VoiceRunning(sess);
                self.stop_voice_session(false, inbound_rx).await;
            }
        }
    }

    async fn handle_meeting_internal(&mut self, notice: MeetingInternalNotice) {
        match notice {
            MeetingInternalNotice::AsrFatal { session_id } => {
                if self.active.active_session_id() == Some(session_id.as_str()) {
                    let (_dummy_tx, mut dummy_rx) = mpsc::channel(1);
                    self.stop_active_session_immediately(true, &mut dummy_rx)
                        .await;
                    self.arm_idle_deadline();
                }
            }
            MeetingInternalNotice::CorrectorHealth { session_id, health } => {
                let mapped = match health {
                    meeting::corrector::CorrectorHealth::Ready => CorrectorState::Ready,
                    meeting::corrector::CorrectorHealth::Degraded => CorrectorState::Degraded,
                };
                match &mut self.active {
                    ActiveModeState::MeetingRunning(s) if s.session_id == session_id => {
                        if s.corrector_state != mapped {
                            s.corrector_state = mapped;
                            let ev = ServerEvent::meeting_status(
                                s.session_id.clone(),
                                SessionState::Recording,
                                true,
                                self.tcc_mic,
                                self.tcc_tap,
                                mapped,
                                s.offline_local_only,
                            );
                            self.send_event(ev).await;
                        }
                    }
                    ActiveModeState::MeetingDraining(s) if s.session_id == session_id => {
                        if s.corrector_state != mapped {
                            s.corrector_state = mapped;
                            let ev = ServerEvent::meeting_status(
                                s.session_id.clone(),
                                SessionState::Draining,
                                true,
                                self.tcc_mic,
                                self.tcc_tap,
                                mapped,
                                s.offline_local_only,
                            );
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
            BridgeNotice::VoiceStreamEvent { kind, generation } => {
                log_line(
                    self.config.log_path.as_deref(),
                    &format!("voice stream_event kind={kind:?} gen={generation}"),
                );
                if let ActiveModeState::VoiceRunning(ref mut sess) = self.active {
                    sess.handle_stream_event(kind, &self.ingress.voice).await;
                }
            }
            BridgeNotice::Tcc {
                mic_status,
                tap_silent_zero_suspected,
                reason,
            } => {
                let mic = match mic_status {
                    ES_TCC_MIC_GRANTED => TccMicState::Granted,
                    ES_TCC_MIC_DENIED => TccMicState::Denied,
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
                    ActiveModeState::MeetingRunning(s) if changed => {
                        let ev = ServerEvent::meeting_status(
                            s.session_id.clone(),
                            SessionState::Recording,
                            true,
                            self.tcc_mic,
                            self.tcc_tap,
                            s.corrector_state,
                            s.offline_local_only,
                        );
                        self.send_event(ev).await;
                    }
                    ActiveModeState::MeetingDraining(s) if changed => {
                        let ev = ServerEvent::meeting_status(
                            s.session_id.clone(),
                            SessionState::Draining,
                            true,
                            self.tcc_mic,
                            self.tcc_tap,
                            s.corrector_state,
                            s.offline_local_only,
                        );
                        self.send_event(ev).await;
                    }
                    ActiveModeState::VoiceRunning(s) if !s.draining => {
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
                if let ActiveModeState::VoiceRunning(ref mut sess) = self.active
                    && !sess.draining
                {
                    let mut changed = false;
                    if norm_code == error_code::TAP_TARGET_EXITED {
                        sess.tap_state = TapState::WaitingForTarget;
                        self.ingress.voice.set_target_output_running(false);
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

/// Unified Rust multi-mode core engine handle (also exposed opaquely as `EsCoreHandle` over C ABI).
pub struct CoreEngine {
    config: CoreEngineConfig,
    ingress: Arc<AudioIngressRouter>,
    meeting_consumers: Mutex<Option<meeting::audio::AudioConsumers>>,
    voice_consumers: Mutex<Option<voice::audio::AudioConsumers>>,
    silero_cache: Arc<SileroModelCache>,
    local_asr: Option<Arc<LocalAsrManager>>,
    running: Mutex<Option<RunningRuntime>>,
}

impl CoreEngine {
    /// Construct a new [`CoreEngine`] without loading any `.onnx` models at startup.
    pub fn new(config: CoreEngineConfig) -> Result<Self, CoreError> {
        let (m_ingress, m_consumers) = meeting::audio::create_audio_bridge();
        let (v_ingress, v_consumers) =
            voice::audio::create_audio_bridge(&config.voice_audio_config);
        let local_asr = match config.local_asr_config.clone() {
            Some(cfg) => Some(Arc::new(LocalAsrManager::new(cfg)?)),
            None => None,
        };

        Ok(Self {
            config,
            ingress: Arc::new(AudioIngressRouter {
                meeting: Arc::new(m_ingress),
                voice: Arc::new(v_ingress),
            }),
            meeting_consumers: Mutex::new(Some(m_consumers)),
            voice_consumers: Mutex::new(Some(v_consumers)),
            silero_cache: Arc::new(SileroModelCache::new()),
            local_asr,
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
        bridge: Arc<dyn SpeechControlBridge>,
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
            .thread_name("es-tokio")
            .build()?;

        let shutdown = CancellationToken::new();
        let ipc_shutdown = shutdown.child_token();

        let (inbound_tx, inbound_rx) = mpsc::channel::<IpcInbound>(128);
        let (outbound_tx, outbound_rx) = mpsc::channel::<ServerEvent>(256);
        let (bridge_tx, bridge_rx) = mpsc::unbounded_channel::<BridgeNotice>();
        let (meeting_internal_tx, meeting_internal_rx) =
            mpsc::unbounded_channel::<MeetingInternalNotice>();

        let meeting_consumers = self
            .meeting_consumers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let voice_consumers = self
            .voice_consumers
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
            meeting_consumers,
            voice_consumers,
            silero_cache: Arc::clone(&self.silero_cache),
            local_asr: self.local_asr.clone(),
            bridge,
            outbound_tx,
            meeting_internal_tx,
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
                eprintln!("emacs-speech-core: IPC server exited with error: {err}");
            }
        });

        let orch_cancel_clone = shutdown.clone();
        let orch_task = runtime.spawn(orchestrator.run(
            inbound_rx,
            bridge_rx,
            meeting_internal_rx,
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

    /// Report voice stream lifecycle event (control queue).
    pub fn report_voice_stream_event(&self, event_kind: u32, generation: u32) {
        let kind = voice::audio::StreamEventKind::from(event_kind);
        self.ingress.voice.report_stream_event(kind, generation);
        self.send_bridge_notice(BridgeNotice::VoiceStreamEvent { kind, generation });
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

        self.ingress.meeting.set_capturing(false);
        self.ingress.voice.set_capturing(false);
        self.ingress.voice.set_target_output_running(false);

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
    }
}

impl Drop for CoreEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ============================================================================
// C ABI Exports (`include/emacs_speech_core.h`, Rust 2024 `#[unsafe(no_mangle)]`)
// ============================================================================

/// Opaque C ABI handle wrapping [`CoreEngine`].
pub struct EsCoreHandle {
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
pub unsafe extern "C" fn es_core_create(
    log_path: *const c_char,
    helper_version: *const c_char,
    executable_path: *const c_char,
) -> *mut EsCoreHandle {
    let Some(version) = (unsafe { c_str_to_optional_string(helper_version) }) else {
        return std::ptr::null_mut();
    };
    let log_pb = unsafe { c_str_to_optional_string(log_path) }.map(PathBuf::from);
    let exe_pb = unsafe { c_str_to_optional_string(executable_path) }.map(PathBuf::from);

    let mut cfg = CoreEngineConfig::new(version, exe_pb);
    cfg.log_path = log_pb;

    match CoreEngine::new(cfg) {
        Ok(engine) => Box::into_raw(Box::new(EsCoreHandle { engine })),
        Err(err) => {
            eprintln!("es_core_create failed: {err}");
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn es_core_start_ipc(
    h: *mut EsCoreHandle,
    cbs: EsAudioControlCallbacks,
    swift_ctx: *mut c_void,
) -> c_int {
    if h.is_null() {
        return ES_ERR_INVALID_ARG;
    }
    let handle = unsafe { &*h };

    let paths_res = if let Some(dir) =
        std::env::var_os(ES_IPC_SOCKET_DIR_ENV).filter(|v| !v.is_empty())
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
                &format!("es_core_start_ipc path error: {err}"),
            );
            return ES_ERR_IPC_BIND;
        }
    };

    let callbacks_enabled = Arc::new(AtomicBool::new(true));
    let bridge: Arc<dyn SpeechControlBridge> = Arc::new(SwiftControlBridge::new(
        cbs,
        swift_ctx,
        Arc::clone(&callbacks_enabled),
    ));

    match handle.engine.start_ipc(paths, bridge, callbacks_enabled) {
        Ok(_) => ES_OK,
        Err(CoreError::AlreadyStarted) => ES_ERR_ALREADY_STARTED,
        Err(CoreError::Ipc(IpcError::LockHeld)) => ES_ERR_LOCK_HELD,
        Err(err) => {
            log_line(
                handle.engine.config.log_path.as_deref(),
                &format!("es_core_start_ipc failed: {err}"),
            );
            ES_ERR_IPC_BIND
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn es_audio_push_meeting_near(
    h: *mut EsCoreHandle,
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
    handle.engine.ingress.meeting.push_near(
        slice,
        host_time_ns,
        sample_time,
        sample_rate,
        generation,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn es_audio_push_meeting_far(
    h: *mut EsCoreHandle,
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
    handle.engine.ingress.meeting.push_far(
        left,
        right,
        host_time_ns,
        sample_time,
        sample_rate,
        generation,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn es_audio_update_meeting_latencies(
    h: *mut EsCoreHandle,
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
    handle.engine.ingress.meeting.update_latencies(
        out_total_ns,
        in_total_ns,
        near_sr,
        far_sr,
        generation,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn es_audio_push_voice_system(
    h: *mut EsCoreHandle,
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
    let _ = handle.engine.ingress.voice.push_system(
        left,
        right,
        host_time_ns,
        sample_time,
        sample_rate,
        generation,
    );
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn es_audio_report_voice_stream_event(
    h: *mut EsCoreHandle,
    event_kind: u32,
    generation: u32,
) {
    if h.is_null() {
        return;
    }
    let handle = unsafe { &*h };
    handle
        .engine
        .report_voice_stream_event(event_kind, generation);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn es_audio_report_tcc(
    h: *mut EsCoreHandle,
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
pub unsafe extern "C" fn es_audio_report_processes(
    h: *mut EsCoreHandle,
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
pub unsafe extern "C" fn es_audio_report_error(
    h: *mut EsCoreHandle,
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
pub unsafe extern "C" fn es_core_shutdown(h: *mut EsCoreHandle) {
    if h.is_null() {
        return;
    }
    let handle = unsafe { &*h };
    handle.engine.shutdown();
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn es_core_destroy(h: *mut EsCoreHandle) {
    if h.is_null() {
        return;
    }
    let boxed = unsafe { Box::from_raw(h) };
    boxed.engine.shutdown();
    drop(boxed);
}
