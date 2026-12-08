//! End-to-end Rust integration tests for `emacs_speech_core`:
//! - UDS `hello` push on connect + `hello` -> `hello_ack` + `shutdown` -> `shutdown_ack`
//! - 60 s idle auto-exit (tested with short timeout & `EMACS_SPEECH_IDLE_EXIT_SECS`)
//! - UDS EOF instant `stop_capture` + process exit vs `Replaced` client lease handoff
//! - 0 ms `stop_session` hardware release + Stage 1/2 drain completeness
//! - `meeting` / `voice` mutual exclusion (`session_conflict`) during recording & draining
//! - Graceful offline degradation (`offline_local_only = true`, `corrector_state = disabled`)
//! - `list_audio_processes`, `update_targets`, `context_snapshot`
//! - Real dual-mode pipelines (v1 meeting + v2 voice progressive `rev=101`/`102` + cross-mode Paraformer hot reuse)
//! - Direct C ABI symbol verification (`es_core_create` .. `es_core_destroy`)

use std::ffi::{CString, c_char, c_void};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, UnixStream};

use emacs_speech_core::credentials::{ModelAssetPaths, ResolvedCredentials};
use emacs_speech_core::ipc::{
    AudioProcessInfo, CaptureTarget, ClientCommand, ContextEntry, ContextOrigin, CorrectorState,
    IpcPaths, ServerEvent, SessionMode, SessionState, StartAsrConfig, StartCorrectorConfig,
    TargetFilter, TargetMode, error_code, resolve_darwin_user_temp_dir, serialize_audio_processes,
};
use emacs_speech_core::local_asr::LocalAsrConfig;
use emacs_speech_core::{
    CoreEngine, CoreEngineConfig, ES_EXIT_REASON_CLIENT_EOF, ES_EXIT_REASON_IDLE_TIMEOUT,
    ES_EXIT_REASON_SHUTDOWN_CMD, ES_OK, EsAudioControlCallbacks, SpeechControlBridge,
    es_audio_push_meeting_far, es_audio_push_meeting_near, es_audio_push_voice_system,
    es_audio_report_error, es_audio_report_processes, es_audio_report_tcc,
    es_audio_report_voice_stream_event, es_audio_update_meeting_latencies, es_core_create,
    es_core_destroy, es_core_shutdown, es_core_start_ipc,
};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempIpcDir(PathBuf);

impl TempIpcDir {
    fn new(tag: &str) -> Self {
        let base = resolve_darwin_user_temp_dir().expect("DARWIN_USER_TEMP_DIR");
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("est-{tag}-{}-{id}", std::process::id()));
        Self(dir)
    }
}

impl Drop for TempIpcDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Locate a directory containing `silero_vad_16k.onnx` for pipeline tests without hardcoded usernames.
fn test_models_dir_with_silero() -> Option<PathBuf> {
    if let Some(p) = ModelAssetPaths::resolve(None, None).silero_vad {
        return p.parent().map(Path::to_path_buf);
    }
    let fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()?
        .join("v1")
        .join("helper")
        .join("assets");
    fallback
        .join("silero_vad_16k.onnx")
        .is_file()
        .then_some(fallback)
}

#[derive(Default)]
struct RecordingBridge {
    meeting_starts: AtomicUsize,
    voice_starts: AtomicUsize,
    target_updates: Mutex<Vec<CaptureTarget>>,
    stop_calls: AtomicUsize,
    stop_times: Mutex<Vec<Instant>>,
    list_proc_calls: AtomicUsize,
    exit_reasons: Mutex<Vec<u32>>,
    exit_notify: tokio::sync::Notify,
}

impl RecordingBridge {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn exit_reasons(&self) -> Vec<u32> {
        self.exit_reasons.lock().unwrap().clone()
    }

    async fn wait_for_exit(&self, timeout: Duration) -> Option<u32> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if let Some(&r) = self.exit_reasons.lock().unwrap().first() {
                return Some(r);
            }
            if tokio::time::Instant::now() >= deadline {
                return None;
            }
            let _ = tokio::time::timeout(
                deadline.saturating_duration_since(tokio::time::Instant::now()),
                self.exit_notify.notified(),
            )
            .await;
        }
    }
}

impl SpeechControlBridge for RecordingBridge {
    fn start_meeting_capture(&self) {
        self.meeting_starts.fetch_add(1, Ordering::AcqRel);
    }

    fn start_voice_capture(&self, _target: &CaptureTarget) {
        self.voice_starts.fetch_add(1, Ordering::AcqRel);
    }

    fn update_voice_targets(&self, target: &CaptureTarget) {
        self.target_updates.lock().unwrap().push(target.clone());
    }

    fn stop_capture(&self) {
        self.stop_calls.fetch_add(1, Ordering::AcqRel);
        self.stop_times.lock().unwrap().push(Instant::now());
    }

    fn list_audio_processes(&self) {
        self.list_proc_calls.fetch_add(1, Ordering::AcqRel);
    }

    fn request_process_exit(&self, reason_code: u32) {
        self.exit_reasons.lock().unwrap().push(reason_code);
        self.exit_notify.notify_waiters();
    }
}

struct TestClient {
    stream: UnixStream,
    buf: Vec<u8>,
}

impl TestClient {
    async fn connect(sock: &Path) -> Self {
        let stream = UnixStream::connect(sock).await.expect("connect UDS");
        Self {
            stream,
            buf: Vec::new(),
        }
    }

    async fn send(&mut self, cmd: &ClientCommand) {
        let line = cmd.to_ndjson_line().expect("serialize command");
        let bytes = line.as_bytes();
        let mut offset = 0;
        while offset < bytes.len() {
            self.stream.writable().await.unwrap();
            match self.stream.try_write(&bytes[offset..]) {
                Ok(0) => panic!("write zero"),
                Ok(n) => offset += n,
                Err(e) if e.kind() == ErrorKind::Interrupted || e.kind() == ErrorKind::WouldBlock => {
                    continue
                }
                Err(e) => panic!("write error: {e}"),
            }
        }
    }

    async fn recv_event(&mut self, timeout: Duration) -> Option<ServerEvent> {
        let fut = async {
            let mut tmp = [0u8; 4096];
            loop {
                if let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
                    let line = String::from_utf8(self.buf[..pos].to_vec()).unwrap();
                    self.buf.drain(..=pos);
                    return Some(ServerEvent::from_ndjson_line(&line).expect("parse ServerEvent"));
                }
                self.stream.readable().await.ok()?;
                match self.stream.try_read(&mut tmp) {
                    Ok(0) => return None,
                    Ok(n) => self.buf.extend_from_slice(&tmp[..n]),
                    Err(e)
                        if e.kind() == ErrorKind::Interrupted
                            || e.kind() == ErrorKind::WouldBlock =>
                    {
                        continue
                    }
                    Err(_) => return None,
                }
            }
        };
        tokio::time::timeout(timeout, fut).await.ok().flatten()
    }

    async fn recv_until<F>(&mut self, timeout: Duration, mut pred: F) -> Vec<ServerEvent>
    where
        F: FnMut(&ServerEvent) -> bool,
    {
        let mut events = Vec::new();
        let deadline = tokio::time::Instant::now() + timeout;
        while let Some(rem) = deadline.checked_duration_since(tokio::time::Instant::now()) {
            let Some(ev) = self.recv_event(rem).await else {
                break;
            };
            let matched = pred(&ev);
            events.push(ev);
            if matched {
                break;
            }
        }
        events
    }
}

/// Spawn a minimal HTTP/1.1 mock gateway returning configurable ASR + LLM responses with optional delay.
async fn spawn_mock_gateway(
    asr_text: String,
    asr_delay: Duration,
    llm_body: String,
    llm_delay: Duration,
) -> (String, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let asr_t = asr_text.clone();
            let llm_b = llm_body.clone();
            tokio::spawn(async move {
                let mut req_buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let header_end;
                loop {
                    let Ok(n) = socket.read(&mut tmp).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    req_buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        header_end = pos + 4;
                        break;
                    }
                }
                let header_str = String::from_utf8_lossy(&req_buf[..header_end]).into_owned();
                let content_len: usize = header_str
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while req_buf.len() < header_end + content_len {
                    let Ok(n) = socket.read(&mut tmp).await else {
                        return;
                    };
                    if n == 0 {
                        break;
                    }
                    req_buf.extend_from_slice(&tmp[..n]);
                }

                let first_line = header_str.lines().next().unwrap_or("");
                let body_str = String::from_utf8_lossy(&req_buf[header_end..]);

                if first_line.starts_with("HEAD ") || first_line.starts_with("GET ") {
                    let _ = socket
                        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                    return;
                }

                // Distinguish ASR (input_audio / audio) vs LLM corrector.
                let is_asr = body_str.contains("data:audio/") || body_str.contains("input_audio");
                if is_asr {
                    if !asr_delay.is_zero() {
                        tokio::time::sleep(asr_delay).await;
                    }
                    let resp_json = serde_json::json!({
                        "output": {
                            "choices": [{
                                "message": {
                                    "content": [{ "text": asr_t }]
                                }
                            }]
                        }
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_json.len(),
                        resp_json
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                } else {
                    if !llm_delay.is_zero() {
                        tokio::time::sleep(llm_delay).await;
                    }
                    let resp_json = serde_json::json!({
                        "choices": [{
                            "message": { "content": llm_b }
                        }]
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_json.len(),
                        resp_json
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                }
            });
        }
    });

    (base_url, handle)
}

#[tokio::test]
async fn uds_handshake_hello_push_hello_ack_and_shutdown() {
    let td = TempIpcDir::new("hello");
    let mut cfg = CoreEngineConfig::new("0.9.9-test", None);
    cfg.idle_exit_timeout = Some(Duration::from_secs(30));
    cfg.local_asr_config = None;
    let engine = CoreEngine::new(cfg).unwrap();
    let bridge = RecordingBridge::new();
    let paths = engine
        .start_ipc(
            IpcPaths::from_socket_dir(&td.0).unwrap(),
            bridge.clone(),
            Arc::new(AtomicBool::new(true)),
        )
        .unwrap();

    let mut client = TestClient::connect(&paths.socket_path).await;

    // 1. Immediate server-pushed `hello` frame on connect!
    let ev = client
        .recv_event(Duration::from_secs(2))
        .await
        .expect("immediate hello on connect");
    match ev {
        ServerEvent::Hello {
            protocol_version,
            helper_version,
            executable_path,
            pid,
            state,
            active_mode,
        } => {
            assert_eq!(protocol_version, 1);
            assert_eq!(helper_version, "0.9.9-test");
            assert!(!executable_path.is_empty());
            assert_eq!(pid, std::process::id());
            assert_eq!(state, SessionState::Idle);
            assert_eq!(active_mode, None);
        }
        other => panic!("expected Hello on connect, got {other:?}"),
    }

    // 2. Explicit `hello` probe -> `hello_ack`
    client
        .send(&ClientCommand::Hello {
            req_id: "h-1".into(),
            client_version: "0.9.9-test".into(),
        })
        .await;
    let ack = client
        .recv_event(Duration::from_secs(2))
        .await
        .expect("hello_ack");
    assert!(matches!(
        ack,
        ServerEvent::HelloAck {
            ref req_id,
            helper_version: ref hv,
            state: SessionState::Idle,
            ..
        } if req_id == "h-1" && hv == "0.9.9-test"
    ));

    // 3. `shutdown` command -> `shutdown_ack` + `ES_EXIT_REASON_SHUTDOWN_CMD`
    client
        .send(&ClientCommand::Shutdown {
            req_id: "sd-1".into(),
            reason: "version_mismatch".into(),
        })
        .await;
    let sd_ack = client
        .recv_event(Duration::from_secs(2))
        .await
        .expect("shutdown_ack");
    assert_eq!(
        sd_ack,
        ServerEvent::ShutdownAck {
            req_id: "sd-1".into(),
            ok: true
        }
    );

    let reason = bridge
        .wait_for_exit(Duration::from_secs(2))
        .await
        .expect("ordered exit requested");
    assert_eq!(reason, ES_EXIT_REASON_SHUTDOWN_CMD);
    engine.shutdown();
}

#[tokio::test]
async fn idle_auto_exit_fires_after_timeout_and_closes_listener() {
    let td = TempIpcDir::new("idle");
    let mut cfg = CoreEngineConfig::new("0.1.0", None);
    cfg.idle_exit_timeout = Some(Duration::from_millis(220));
    cfg.local_asr_config = None;
    let engine = CoreEngine::new(cfg).unwrap();
    let bridge = RecordingBridge::new();
    let paths = engine
        .start_ipc(
            IpcPaths::from_socket_dir(&td.0).unwrap(),
            bridge.clone(),
            Arc::new(AtomicBool::new(true)),
        )
        .unwrap();

    // Connect and stay idle — helper must auto-exit after ~220 ms.
    let mut client = TestClient::connect(&paths.socket_path).await;
    let _hello = client.recv_event(Duration::from_secs(1)).await.unwrap();

    let reason = bridge
        .wait_for_exit(Duration::from_secs(2))
        .await
        .expect("idle auto-exit should fire");
    assert_eq!(reason, ES_EXIT_REASON_IDLE_TIMEOUT);

    // UDS listener must be dropped so new connect fails (no TOCTOU window).
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        UnixStream::connect(&paths.socket_path).await.is_err(),
        "UDS listener should be closed after idle timeout"
    );
    engine.shutdown();
}

#[tokio::test]
async fn uds_eof_exits_immediately_while_replaced_client_transfers_lease() {
    let td = TempIpcDir::new("eof");
    let mut cfg = CoreEngineConfig::new("0.1.0", None);
    cfg.idle_exit_timeout = Some(Duration::from_secs(60));
    cfg.local_asr_config = None;
    let engine = CoreEngine::new(cfg).unwrap();
    let bridge = RecordingBridge::new();
    let paths = engine
        .start_ipc(
            IpcPaths::from_socket_dir(&td.0).unwrap(),
            bridge.clone(),
            Arc::new(AtomicBool::new(true)),
        )
        .unwrap();

    // Client 1 connects
    let mut c1 = TestClient::connect(&paths.socket_path).await;
    let _ = c1.recv_event(Duration::from_secs(1)).await.unwrap();

    // Client 2 replaces Client 1 -> MUST NOT trigger process exit!
    let mut c2 = TestClient::connect(&paths.socket_path).await;
    let hello2 = c2.recv_event(Duration::from_secs(1)).await.unwrap();
    assert!(matches!(hello2, ServerEvent::Hello { .. }));
    drop(c1);
    tokio::time::sleep(Duration::from_millis(120)).await;
    assert!(
        bridge.exit_reasons().is_empty(),
        "Replaced client must NOT exit helper"
    );

    // Client 2 drops (EOF) -> MUST immediately trigger ES_EXIT_REASON_CLIENT_EOF (< 250 ms)!
    let t0 = Instant::now();
    drop(c2);
    let reason = bridge
        .wait_for_exit(Duration::from_millis(500))
        .await
        .expect("EOF should trigger immediate exit");
    assert_eq!(reason, ES_EXIT_REASON_CLIENT_EOF);
    assert!(t0.elapsed() < Duration::from_millis(400));
    assert!(bridge.stop_calls.load(Ordering::Acquire) >= 1);
    engine.shutdown();
}

#[tokio::test]
async fn list_audio_processes_and_update_targets_roundtrip() {
    let Some(models_dir) = test_models_dir_with_silero() else {
        eprintln!("skipping test: silero_vad_16k.onnx not present");
        return;
    };
    let td = TempIpcDir::new("procs");
    let mut cfg = CoreEngineConfig::new("0.1.0", None);
    cfg.idle_exit_timeout = Some(Duration::from_secs(60));
    cfg.default_models_dir = Some(models_dir);
    // Provide mock credentials so session starts cleanly even without local Paraformer.
    cfg.credentials_override = Some(ResolvedCredentials {
        asr_api_key: Some("dummy-key".into()),
        asr_base_url: "http://127.0.0.1:1".into(),
        correction_api_key: None,
        correction_api_base: "http://127.0.0.1:1".into(),
        matched_file: None,
    });
    cfg.local_asr_config = None;
    let engine = CoreEngine::new(cfg).unwrap();
    let bridge = RecordingBridge::new();
    let paths = engine
        .start_ipc(
            IpcPaths::from_socket_dir(&td.0).unwrap(),
            bridge.clone(),
            Arc::new(AtomicBool::new(true)),
        )
        .unwrap();

    let mut client = TestClient::connect(&paths.socket_path).await;
    let _ = client.recv_event(Duration::from_secs(1)).await.unwrap();

    // 1. list_audio_processes
    client
        .send(&ClientCommand::ListAudioProcesses {
            req_id: "p-1".into(),
        })
        .await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(bridge.list_proc_calls.load(Ordering::Acquire), 1);

    let fake_procs = vec![AudioProcessInfo {
        pid: 4242,
        bundle_id: Some("com.google.Chrome".into()),
        name: "Google Chrome".into(),
        executable: Some("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome".into()),
        is_running_output: true,
    }];
    engine.report_processes_json(&serialize_audio_processes(&fake_procs).unwrap());

    let ev = client
        .recv_event(Duration::from_secs(2))
        .await
        .expect("audio_processes event");
    assert_eq!(
        ev,
        ServerEvent::AudioProcesses {
            req_id: "p-1".into(),
            processes: fake_procs,
        }
    );

    // 2. Start voice session -> update_targets -> verify session_conflict for meeting!
    client
        .send(&ClientCommand::StartSession {
            session_id: "v-1".into(),
            mode: SessionMode::Voice,
            asr: StartAsrConfig {
                model: "qwen-audio-3.0-asr-flash".into(),
            },
            corrector: StartCorrectorConfig { model: None },
            models_dir: None,
            credentials_path: None,
            initial_context: Vec::new(),
            target_mode: TargetMode::GlobalExcludeSelf,
            target_filter: TargetFilter::None,
        })
        .await;

    let evs = client
        .recv_until(Duration::from_secs(3), |e| {
            matches!(
                e,
                ServerEvent::Status {
                    state: SessionState::Recording,
                    ..
                }
            )
        })
        .await;
    assert!(evs.iter().any(|e| matches!(
        e,
        ServerEvent::Status {
            mode: Some(SessionMode::Voice),
            state: SessionState::Recording,
            aec_active: None,
            tcc_mic: None,
            ..
        }
    )));
    assert_eq!(bridge.voice_starts.load(Ordering::Acquire), 1);
    assert_eq!(bridge.meeting_starts.load(Ordering::Acquire), 0);

    // Try starting meeting while voice is active -> MUST return session_conflict!
    client
        .send(&ClientCommand::StartSession {
            session_id: "m-conflict".into(),
            mode: SessionMode::Meeting,
            asr: StartAsrConfig {
                model: "qwen-audio-3.0-asr-flash".into(),
            },
            corrector: StartCorrectorConfig { model: None },
            models_dir: None,
            credentials_path: None,
            initial_context: Vec::new(),
            target_mode: TargetMode::GlobalExcludeSelf,
            target_filter: TargetFilter::None,
        })
        .await;
    let conflict_evs = client
        .recv_until(Duration::from_secs(2), |e| {
            matches!(e, ServerEvent::Error { code, .. } if code == error_code::SESSION_CONFLICT)
        })
        .await;
    assert!(conflict_evs.iter().any(|e| matches!(
        e,
        ServerEvent::Error {
            code,
            fatal: false,
            ..
        } if code == error_code::SESSION_CONFLICT
    )));

    // update_targets while voice is active
    client
        .send(&ClientCommand::UpdateTargets {
            session_id: "v-1".into(),
            target_mode: TargetMode::BundleIds,
            target_filter: TargetFilter::BundleIds(vec!["com.google.Chrome".into()]),
        })
        .await;
    let upd_evs = client
        .recv_until(Duration::from_secs(2), |e| {
            matches!(
                e,
                ServerEvent::Status {
                    target_desc: Some(d),
                    ..
                } if d.contains("com.google.Chrome")
            )
        })
        .await;
    assert!(!upd_evs.is_empty());
    assert_eq!(bridge.target_updates.lock().unwrap().len(), 1);

    // Stop voice session cleanly
    client
        .send(&ClientCommand::StopSession {
            session_id: "v-1".into(),
            drain_corrections: false,
        })
        .await;
    let stop_evs = client
        .recv_until(Duration::from_secs(3), |e| {
            matches!(
                e,
                ServerEvent::Status {
                    state: SessionState::Stopped,
                    ..
                }
            )
        })
        .await;
    assert!(stop_evs.iter().any(|e| matches!(
        e,
        ServerEvent::Status {
            state: SessionState::Stopped,
            ..
        }
    )));
    assert!(bridge.stop_calls.load(Ordering::Acquire) >= 1);
    engine.shutdown();
}

#[tokio::test]
async fn offline_degradation_meeting_and_voice_reuse_shared_paraformer() {
    let Some(models_dir) = test_models_dir_with_silero() else {
        eprintln!("skipping test: silero_vad_16k.onnx not present");
        return;
    };
    let Some(paraformer_dir) = ModelAssetPaths::resolve(Some(&models_dir), None).paraformer_dir
    else {
        eprintln!("skipping test: Paraformer INT8 model not present on machine");
        return;
    };

    let td = TempIpcDir::new("offline");
    let mut cfg = CoreEngineConfig::new("0.1.0", None);
    cfg.idle_exit_timeout = Some(Duration::from_secs(60));
    cfg.default_models_dir = Some(models_dir);
    // Explicitly empty credentials -> MUST gracefully degrade to offline local-only Paraformer!
    cfg.credentials_override = Some(ResolvedCredentials::default());
    cfg.local_asr_config = Some(LocalAsrConfig::new(paraformer_dir));
    let engine = CoreEngine::new(cfg).unwrap();
    let bridge = RecordingBridge::new();
    let paths = engine
        .start_ipc(
            IpcPaths::from_socket_dir(&td.0).unwrap(),
            bridge.clone(),
            Arc::new(AtomicBool::new(true)),
        )
        .unwrap();

    let mut client = TestClient::connect(&paths.socket_path).await;
    let _ = client.recv_event(Duration::from_secs(1)).await.unwrap();

    // 1. Meeting mode with NO credentials -> offline_local_only = true, corrector_state = disabled
    client
        .send(&ClientCommand::StartSession {
            session_id: "m-off".into(),
            mode: SessionMode::Meeting,
            asr: StartAsrConfig {
                model: "qwen-audio-3.0-asr-flash".into(),
            },
            corrector: StartCorrectorConfig {
                model: Some("deepseek-v4.1-flash-1017".into()),
            },
            models_dir: None,
            credentials_path: None,
            initial_context: vec![ContextEntry {
                segment_id: "seg-000000".into(),
                origin: ContextOrigin::User,
                text: "议题讨论".into(),
            }],
            target_mode: TargetMode::GlobalExcludeSelf,
            target_filter: TargetFilter::None,
        })
        .await;

    let m_evs = client
        .recv_until(Duration::from_secs(5), |e| {
            matches!(e, ServerEvent::Error { code, .. } if code == error_code::OFFLINE_DEGRADED)
        })
        .await;
    assert!(m_evs.iter().any(|e| matches!(
        e,
        ServerEvent::Status {
            mode: Some(SessionMode::Meeting),
            state: SessionState::Recording,
            corrector_state: CorrectorState::Disabled,
            offline_local_only: true,
            ..
        }
    )));
    assert!(m_evs.iter().any(|e| matches!(
        e,
        ServerEvent::Error {
            code,
            fatal: false,
            ..
        } if code == error_code::OFFLINE_DEGRADED
    )));

    // Wait briefly for Paraformer cold load on background thread
    tokio::time::sleep(Duration::from_millis(900)).await;

    // ContextSnapshot during meeting recording
    client
        .send(&ClientCommand::ContextSnapshot {
            session_id: "m-off".into(),
            entries: vec![ContextEntry {
                segment_id: "seg-000001".into(),
                origin: ContextOrigin::User,
                text: "已确认结论".into(),
            }],
        })
        .await;

    // Stop meeting
    client
        .send(&ClientCommand::StopSession {
            session_id: "m-off".into(),
            drain_corrections: true,
        })
        .await;
    let m_stop = client
        .recv_until(Duration::from_secs(5), |e| {
            matches!(
                e,
                ServerEvent::Status {
                    state: SessionState::Stopped,
                    ..
                }
            )
        })
        .await;
    assert!(m_stop.iter().any(|e| matches!(
        e,
        ServerEvent::Status {
            state: SessionState::Stopped,
            ..
        }
    )));
    assert_eq!(bridge.meeting_starts.load(Ordering::Acquire), 1);

    // 2. Switch to Voice mode inside 60 s window -> MUST hot-reuse Paraformer (load_count == 1, hot_reuse >= 1)!
    client
        .send(&ClientCommand::StartSession {
            session_id: "v-off".into(),
            mode: SessionMode::Voice,
            asr: StartAsrConfig {
                model: "qwen-audio-3.0-asr-flash".into(),
            },
            corrector: StartCorrectorConfig {
                model: Some("deepseek-v4.1-flash-1017".into()),
            },
            models_dir: None,
            credentials_path: None,
            initial_context: Vec::new(),
            target_mode: TargetMode::GlobalExcludeSelf,
            target_filter: TargetFilter::None,
        })
        .await;

    let v_evs = client
        .recv_until(Duration::from_secs(5), |e| {
            matches!(
                e,
                ServerEvent::Status {
                    mode: Some(SessionMode::Voice),
                    state: SessionState::Recording,
                    ..
                }
            )
        })
        .await;
    assert!(v_evs.iter().any(|e| matches!(
        e,
        ServerEvent::Status {
            mode: Some(SessionMode::Voice),
            state: SessionState::Recording,
            corrector_state: CorrectorState::Disabled,
            offline_local_only: true,
            aec_active: None,
            tcc_mic: None,
            ..
        }
    )));
    assert_eq!(bridge.meeting_starts.load(Ordering::Acquire), 1);
    assert_eq!(bridge.voice_starts.load(Ordering::Acquire), 1);

    // Wait briefly so es-local-asr processes StartSession and updates hot_reuse_count
    tokio::time::sleep(Duration::from_millis(150)).await;
    let stats = engine.local_asr_manager().unwrap().stats();
    assert_eq!(stats.load_count, 1, "Paraformer must load only ONCE across meeting->voice switch");
    assert!(
        stats.hot_reuse_count >= 1,
        "Paraformer must hot-reuse on mode switch, stats={stats:?}"
    );

    client
        .send(&ClientCommand::StopSession {
            session_id: "v-off".into(),
            drain_corrections: false,
        })
        .await;
    let _ = client
        .recv_until(Duration::from_secs(3), |e| {
            matches!(
                e,
                ServerEvent::Status {
                    state: SessionState::Stopped,
                    ..
                }
            )
        })
        .await;
    engine.shutdown();
}

#[tokio::test]
async fn voice_progressive_rev101_rev102_and_zero_ms_stop_with_drain() {
    let Some(models_dir) = test_models_dir_with_silero() else {
        eprintln!("skipping test: silero_vad_16k.onnx not present");
        return;
    };

    // Mock HTTP gateway: ASR returns refined text after 120 ms, LLM batch corrector returns rev=102 after 120 ms.
    let llm_batch_reply = serde_json::json!({
        "items": [{
            "id": "seg-000001",
            "text": "今天我们测试双模式架构。",
            "drop": false
        }]
    })
    .to_string();
    let (mock_url, mock_task) = spawn_mock_gateway(
        "今天我们测试双模式架构".to_owned(),
        Duration::from_millis(120),
        llm_batch_reply,
        Duration::from_millis(120),
    )
    .await;

    let td = TempIpcDir::new("voice-e2e");
    let mut cfg = CoreEngineConfig::new("0.1.0", None);
    cfg.idle_exit_timeout = Some(Duration::from_secs(60));
    cfg.default_models_dir = Some(models_dir);
    cfg.credentials_override = Some(ResolvedCredentials {
        asr_api_key: Some("test-key".into()),
        asr_base_url: mock_url.clone(),
        correction_api_key: Some("test-key".into()),
        correction_api_base: mock_url,
        matched_file: None,
    });
    // Use cloud-only so we don't depend on speech recognition of synthetic audio by Paraformer
    cfg.local_asr_config = None;
    let engine = CoreEngine::new(cfg).unwrap();
    let bridge = RecordingBridge::new();
    let paths = engine
        .start_ipc(
            IpcPaths::from_socket_dir(&td.0).unwrap(),
            bridge.clone(),
            Arc::new(AtomicBool::new(true)),
        )
        .unwrap();

    let mut client = TestClient::connect(&paths.socket_path).await;
    let _ = client.recv_event(Duration::from_secs(1)).await.unwrap();

    client
        .send(&ClientCommand::StartSession {
            session_id: "v-e2e".into(),
            mode: SessionMode::Voice,
            asr: StartAsrConfig {
                model: "qwen-audio-3.0-asr-flash".into(),
            },
            corrector: StartCorrectorConfig {
                model: Some("deepseek-v4.1-flash-1017".into()),
            },
            models_dir: None,
            credentials_path: None,
            initial_context: Vec::new(),
            target_mode: TargetMode::GlobalExcludeSelf,
            target_filter: TargetFilter::None,
        })
        .await;

    let _ = client
        .recv_until(Duration::from_secs(3), |e| {
            matches!(
                e,
                ServerEvent::Status {
                    state: SessionState::Recording,
                    ..
                }
            )
        })
        .await;

    // Push real speech audio (paced gently so bounded DSP->VAD channel never drops frames).
    let samples = generate_test_speech_16k();
    for (idx, chunk) in samples.chunks(160).enumerate() {
        let host_ns = (idx as u64 + 1) * 10_000_000;
        let _ = engine
            .ingress()
            .voice
            .push_system(chunk, Some(chunk), host_ns, (idx * 160) as f64, 16_000, 1);
        if idx % 16 == 15 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
    tokio::time::sleep(Duration::from_millis(120)).await;

    // Send stop_session(drain_corrections: true) and verify 0 ms hardware stop BEFORE drain completes!
    let stop_sent_at = Instant::now();
    client
        .send(&ClientCommand::StopSession {
            session_id: "v-e2e".into(),
            drain_corrections: true,
        })
        .await;

    // While draining, send a conflicting start_session AND a hello probe (ADV-01 non-swallowing!)
    tokio::time::sleep(Duration::from_millis(40)).await;
    client
        .send(&ClientCommand::StartSession {
            session_id: "m-during-drain".into(),
            mode: SessionMode::Meeting,
            asr: StartAsrConfig {
                model: "qwen-audio-3.0-asr-flash".into(),
            },
            corrector: StartCorrectorConfig { model: None },
            models_dir: None,
            credentials_path: None,
            initial_context: Vec::new(),
            target_mode: TargetMode::GlobalExcludeSelf,
            target_filter: TargetFilter::None,
        })
        .await;
    client
        .send(&ClientCommand::Hello {
            req_id: "h-drain".into(),
            client_version: "0.1.0".into(),
        })
        .await;

    let drain_evs = client
        .recv_until(Duration::from_secs(8), |e| {
            matches!(
                e,
                ServerEvent::Status {
                    state: SessionState::Stopped,
                    ..
                }
            )
        })
        .await;

    // Verify 0 ms hardware stop occurred promptly (before slow cloud+LLM drain finished)
    let first_stop_time = *bridge
        .stop_times
        .lock()
        .unwrap()
        .first()
        .expect("stop_capture must be called");
    assert!(
        first_stop_time.saturating_duration_since(stop_sent_at) < Duration::from_millis(120),
        "stop_capture must fire immediately on stop_session"
    );

    assert!(drain_evs.iter().any(|e| matches!(
        e,
        ServerEvent::Status {
            state: SessionState::Draining,
            ..
        }
    )));
    assert!(
        drain_evs.iter().any(|e| matches!(
            e,
            ServerEvent::Error {
                code,
                fatal: false,
                ..
            } if code == error_code::SESSION_CONFLICT
        )),
        "draining session must reject conflicting start_session with session_conflict, got {drain_evs:?}"
    );
    assert!(
        drain_evs.iter().any(|e| matches!(
            e,
            ServerEvent::HelloAck {
                req_id,
                state: SessionState::Draining,
                ..
            } if req_id == "h-drain"
        )),
        "draining session must answer hello_ack(draining), got {drain_evs:?}"
    );
    assert!(matches!(
        drain_evs.last(),
        Some(ServerEvent::Status {
            state: SessionState::Stopped,
            ..
        })
    ));

    // Verify UtteranceFinal omitted timestamps AND rev=102 correction arrived strictly before Stopped!
    let uf = drain_evs
        .iter()
        .find(|e| matches!(e, ServerEvent::UtteranceFinal { .. }))
        .expect("expected UtteranceFinal during voice drain");
    let line = uf.to_ndjson_line().unwrap();
    assert!(!line.contains("start_ms"));
    assert!(!line.contains("end_ms"));
    assert!(
        drain_evs.iter().any(|e| matches!(
            e,
            ServerEvent::Correction {
                revision: 102,
                corrected_text,
                ..
            } if corrected_text.contains("双模式架构")
        )),
        "expected rev=102 correction before Stopped, got {drain_evs:?}"
    );

    mock_task.abort();
    engine.shutdown();
}

fn generate_test_speech_16k() -> Vec<f32> {
    // Use macOS `say` to produce real 16 kHz human speech so real Silero VAD always triggers!
    let tmp = std::env::temp_dir().join(format!("es-test-speech-{}.wav", std::process::id()));
    let ok = std::process::Command::new("/usr/bin/say")
        .args([
            "-o",
            tmp.to_str().unwrap(),
            "--data-format=LEI16@16000",
            "hello world testing emacs speech core",
        ])
        .status()
        .is_ok_and(|s| s.success());
    if ok && let Ok(bytes) = fs::read(&tmp) {
        let _ = fs::remove_file(&tmp);
        if let Some(pos) = bytes.windows(4).position(|w| w == b"data")
            && pos + 8 <= bytes.len()
        {
            let pcm = &bytes[pos + 8..];
            let mut out = Vec::with_capacity(pcm.len() / 2);
            for c in pcm.chunks_exact(2) {
                let s = i16::from_le_bytes([c[0], c[1]]);
                out.push(s as f32 / 32768.0);
            }
            if out.len() >= 8_000 {
                return out;
            }
        }
    }
    let _ = fs::remove_file(&tmp);
    vec![0.0f32; 16_000]
}

// ============================================================================
// Direct C ABI Symbol Verification Test
// ============================================================================

struct CAbiMockCtx {
    exit_reason: AtomicU32,
    exit_called: AtomicBool,
    stop_called: AtomicUsize,
}

unsafe extern "C" fn cb_start_meeting(_ctx: *mut c_void) {}
unsafe extern "C" fn cb_start_voice(_ctx: *mut c_void, _mode: u32, _filter: *const c_char) {}
unsafe extern "C" fn cb_update_voice(_ctx: *mut c_void, _mode: u32, _filter: *const c_char) {}
unsafe extern "C" fn cb_stop_capture(ctx: *mut c_void) {
    let st = unsafe { &*(ctx as *const CAbiMockCtx) };
    st.stop_called.fetch_add(1, Ordering::AcqRel);
}
unsafe extern "C" fn cb_list_procs(_ctx: *mut c_void) {}
unsafe extern "C" fn cb_request_exit(ctx: *mut c_void, reason: u32) {
    let st = unsafe { &*(ctx as *const CAbiMockCtx) };
    st.exit_reason.store(reason, Ordering::Release);
    st.exit_called.store(true, Ordering::Release);
}

#[test]
fn c_abi_full_lifecycle_smoke_test() {
    let td = TempIpcDir::new("cabi");
    // SAFETY: Test binary runs single-threaded for env mutation or isolated env keys.
    unsafe {
        std::env::set_var("ES_IPC_SOCKET_DIR", &td.0);
        std::env::set_var("EMACS_SPEECH_IDLE_EXIT_SECS", "0.25");
    }

    let ver = CString::new("0.1.0-cabi").unwrap();
    let handle = unsafe { es_core_create(std::ptr::null(), ver.as_ptr(), std::ptr::null()) };
    assert!(!handle.is_null(), "es_core_create must return non-null");

    let ctx = Box::new(CAbiMockCtx {
        exit_reason: AtomicU32::new(99),
        exit_called: AtomicBool::new(false),
        stop_called: AtomicUsize::new(0),
    });
    let ctx_ptr = (&*ctx as *const CAbiMockCtx) as *mut c_void;

    let cbs = EsAudioControlCallbacks {
        start_meeting_capture: Some(cb_start_meeting),
        start_voice_capture: Some(cb_start_voice),
        update_voice_targets: Some(cb_update_voice),
        stop_capture: Some(cb_stop_capture),
        list_audio_processes: Some(cb_list_procs),
        request_process_exit: Some(cb_request_exit),
    };

    let rc = unsafe { es_core_start_ipc(handle, cbs, ctx_ptr) };
    assert_eq!(rc, ES_OK);

    // Exercise all C ABI ingress & diagnostic entry points safely (zero crash / UB).
    let samples = [0.0f32; 160];
    let code = CString::new("test_notice").unwrap();
    let msg = CString::new("ok").unwrap();
    let empty_procs = CString::new("[]").unwrap();
    unsafe {
        es_audio_push_meeting_near(handle, samples.as_ptr(), 160, 1_000, 0.0, 48_000, 1);
        es_audio_push_meeting_far(
            handle,
            samples.as_ptr(),
            samples.as_ptr(),
            160,
            1_000,
            0.0,
            48_000,
            1,
        );
        es_audio_update_meeting_latencies(handle, 10_000, 5_000, 48_000, 48_000, 1);
        es_audio_push_voice_system(
            handle,
            samples.as_ptr(),
            samples.as_ptr(),
            160,
            1_000,
            0.0,
            48_000,
            1,
        );
        es_audio_report_voice_stream_event(handle, 3, 1);
        es_audio_report_tcc(handle, 1, 0, std::ptr::null());
        es_audio_report_processes(handle, empty_procs.as_ptr());
        es_audio_report_error(handle, code.as_ptr(), 0, msg.as_ptr());
    }

    // Verify EMACS_SPEECH_IDLE_EXIT_SECS=0.25 fires request_process_exit(ES_EXIT_REASON_IDLE_TIMEOUT)
    let start = Instant::now();
    while !ctx.exit_called.load(Ordering::Acquire) && start.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        ctx.exit_called.load(Ordering::Acquire),
        "idle timeout via EMACS_SPEECH_IDLE_EXIT_SECS should trigger request_process_exit"
    );
    assert_eq!(
        ctx.exit_reason.load(Ordering::Acquire),
        ES_EXIT_REASON_IDLE_TIMEOUT
    );

    unsafe {
        es_core_shutdown(handle);
        es_core_destroy(handle);
        std::env::remove_var("ES_IPC_SOCKET_DIR");
        std::env::remove_var("EMACS_SPEECH_IDLE_EXIT_SECS");
    }
}
