/* Unified C ABI for EmacsSpeechHelper (meeting v1 + voice v2 multi-mode Rust core) */
#ifndef EMACS_SPEECH_CORE_H
#define EMACS_SPEECH_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by es_core_start_ipc */
#define ES_OK                   0
#define ES_ERR_INVALID_ARG     -1
#define ES_ERR_ALREADY_STARTED -2
#define ES_ERR_LOCK_HELD       -3
#define ES_ERR_IPC_BIND        -4

/* TCC microphone authorization status values (meeting mode only) */
#define ES_TCC_MIC_UNKNOWN 0
#define ES_TCC_MIC_GRANTED 1
#define ES_TCC_MIC_DENIED  2

/* Voice Process Tap target selection modes */
#define ES_TARGET_GLOBAL_EXCLUDE_SELF 0u
#define ES_TARGET_BUNDLE_IDS          1u
#define ES_TARGET_PIDS                2u

/* Voice stream lifecycle / transient event kinds */
#define ES_STREAM_EVENT_UNKNOWN          0u
#define ES_STREAM_EVENT_TOPOLOGY_REBUILD 1u
#define ES_STREAM_EVENT_PAUSED           2u
#define ES_STREAM_EVENT_RESUMED          3u
#define ES_STREAM_EVENT_SEEK             4u
#define ES_STREAM_EVENT_TARGETS_UPDATED  5u

/* Ordered self-exit reasons passed from Rust to Swift request_process_exit */
#define ES_EXIT_REASON_IDLE_TIMEOUT    0u
#define ES_EXIT_REASON_CLIENT_EOF      1u
#define ES_EXIT_REASON_SHUTDOWN_CMD    2u
#define ES_EXIT_REASON_FATAL_INTERNAL  3u

/* Opaque Rust multi-mode core engine handle */
typedef struct EsCoreHandle EsCoreHandle;

/*
 * Swift-provided lifecycle & capture callbacks invoked by Rust Tokio threads.
 *
 * Swift 6 Concurrency & Deadlock Invariants:
 *   1. EVERY function pointer MUST be a `nonisolated` top-level free function
 *      in `SpeechBridgeTrampolines.swift` (NEVER a closure in `main.swift`).
 *   2. Every capture callback MUST dispatch asynchronously onto `controlQueue`
 *      and return immediately without synchronously calling back into Rust.
 *   3. `request_process_exit` MUST dispatch onto `@MainActor` to invoke
 *      idempotent `HelperLifecycle.requestOrderedExit(reason:)` (honoring
 *      `pendingExitBeforeRun` when invoked before `applicationDidFinishLaunching`).
 *   4. Any `const char*` argument is valid ONLY during the callback invocation;
 *      Swift MUST copy it into an owned `String` before returning.
 *   5. `start_voice_capture` MUST NEVER touch any microphone / AVCaptureDevice API.
 */
typedef struct EsAudioControlCallbacks {
    void (*start_meeting_capture)(void* swift_ctx);
    void (*start_voice_capture)(
        void* swift_ctx,
        uint32_t target_mode,
        const char* target_filter_utf8
    );
    void (*update_voice_targets)(
        void* swift_ctx,
        uint32_t target_mode,
        const char* target_filter_utf8
    );
    void (*stop_capture)(void* swift_ctx);
    void (*list_audio_processes)(void* swift_ctx);
    void (*request_process_exit)(void* swift_ctx, uint32_t reason_code);
} EsAudioControlCallbacks;

/*
 * Create Rust core handle.
 *
 * - log_path:        UTF-8 path to helper log file (nullable -> stderr).
 * - helper_version:  UTF-8 SemVer string from Bundle Info.plist / VERSION (required, non-null).
 * - executable_path: UTF-8 canonical executable path (nullable -> resolved by std::env::current_exe).
 *
 * Note: Silero VAD ONNX is NOT loaded at startup; it is lazily resolved and cached
 * via `tokio::task::spawn_blocking` on `start_session` using `models_dir` (or unified
 * model search chain) so Helper can always answer `hello`, `list_audio_processes`,
 * and `shutdown` before models land.
 */
EsCoreHandle* es_core_create(
    const char* log_path,
    const char* helper_version,
    const char* executable_path
);

/*
 * Acquire single-instance flock (<DARWIN_USER_TEMP_DIR>/es-v1/helper.lock, with
 * 20 ms bounded retry up to 500 ms for clean handoff), bind short-path UDS
 * (<DARWIN_USER_TEMP_DIR>/es-v1/s.sock), and start the background Tokio runtime.
 *
 * Ordering invariant: Swift MUST install `HelperLifecycle` onto `NSApplication.shared.delegate`
 * and wire `onRequestProcessExit` BEFORE calling `es_core_start_ipc`.
 */
int es_core_start_ipc(
    EsCoreHandle* h,
    EsAudioControlCallbacks cbs,
    void* swift_ctx
);

/* --- Meeting Mode Hard Real-Time Audio Ingress (v1 zero-regression) --- */
void es_audio_push_meeting_near(
    EsCoreHandle* h,
    const float* mono_samples,
    uint32_t frames,
    uint64_t host_time_ns,
    double sample_time,
    uint32_t sample_rate,
    uint32_t generation
);

void es_audio_push_meeting_far(
    EsCoreHandle* h,
    const float* left_samples,
    const float* right_samples,
    uint32_t frames,
    uint64_t host_time_ns,
    double sample_time,
    uint32_t sample_rate,
    uint32_t generation
);

void es_audio_update_meeting_latencies(
    EsCoreHandle* h,
    uint64_t out_total_ns,
    uint64_t in_total_ns,
    uint32_t near_sr,
    uint32_t far_sr,
    uint32_t generation
);

/* --- Voice Mode Hard Real-Time Audio Ingress (v2 zero-regression) --- */
void es_audio_push_voice_system(
    EsCoreHandle* h,
    const float* left_samples,
    const float* right_samples,
    uint32_t frames,
    uint64_t host_time_ns,
    double sample_time,
    uint32_t sample_rate,
    uint32_t generation
);

void es_audio_report_voice_stream_event(
    EsCoreHandle* h,
    uint32_t event_kind,
    uint32_t generation
);

/* --- Shared Diagnostics & Enumeration Reports (Control Queue Only) --- */
void es_audio_report_tcc(
    EsCoreHandle* h,
    int mic_status,
    int tap_silent_zero_suspected,
    const char* reason_utf8
);

void es_audio_report_processes(
    EsCoreHandle* h,
    const char* json_utf8
);

void es_audio_report_error(
    EsCoreHandle* h,
    const char* code,
    int fatal,
    const char* message
);

/* Idempotent graceful shutdown & teardown (must stop all IOProcs before destroy). */
void es_core_shutdown(EsCoreHandle* h);
void es_core_destroy(EsCoreHandle* h);

#ifdef __cplusplus
}
#endif

#endif /* EMACS_SPEECH_CORE_H */
