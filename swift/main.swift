import AppKit
import Darwin
import Dispatch
import Foundation

// All C ABI audio control & exit callbacks live in `MicCaptureBridge.swift` as explicit
// `nonisolated` top-level free functions (`stenel*Trampoline`) because top-level closures in
// `main.swift` inherit `@MainActor` isolation under Swift 6 and trap on Rust Tokio threads.

// MARK: - CLI Argument Parsing (Non-Sensitive Arguments Only)

private struct HelperOptions {
    var logFilePath: String
}

private func defaultHelperLogPath() -> String {
    let baseDir = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(".config/emacs/var/stenel.noindex", isDirectory: true)
    return baseDir.appendingPathComponent("helper.log").path
}

/// Parses strictly non-sensitive CLI arguments (`--log-file <path>` / `--log-file=<path>`).
/// Refuses any secret/API-key CLI flag so credentials never enter the process argument table.
private func parseHelperOptions(arguments: [String]) -> HelperOptions {
    var logPath = defaultHelperLogPath()
    var idx = 1
    while idx < arguments.count {
        let arg = arguments[idx]
        if arg == "--log-file" {
            if idx + 1 < arguments.count {
                let candidate = (arguments[idx + 1] as NSString).expandingTildeInPath
                if !candidate.isEmpty {
                    logPath = candidate
                }
                idx += 2
                continue
            }
            idx += 1
            continue
        }
        if arg.hasPrefix("--log-file=") {
            let rawVal = String(arg.dropFirst("--log-file=".count))
            let candidate = (rawVal as NSString).expandingTildeInPath
            if !candidate.isEmpty {
                logPath = candidate
            }
            idx += 1
            continue
        }
        let lower = arg.lowercased()
        if lower.contains("api-key") || lower.contains("api_key") || lower.contains("secret") || lower.contains("token") {
            logStderr("fatal: sensitive credentials must not be passed via command-line arguments; use credentials.env (0600)")
            exit(2)
        }
        idx += 1
    }
    return HelperOptions(logFilePath: logPath)
}

// MARK: - Logging & Stderr Redirection

private func logStderr(_ message: String) {
    let line = "[StenelHelper] \(message)\n"
    if let data = line.data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

/// Ensures the parent directory exists (`0700`) and redirects `STDERR_FILENO` via `dup2`
/// to `logPath` (`0600`) so both Swift and Rust/C stderr diagnostics are persisted cleanly.
private func redirectStderrToLogFile(at logPath: String) {
    let url = URL(fileURLWithPath: logPath)
    let parentDir = url.deletingLastPathComponent()
    let fm = FileManager.default
    do {
        try fm.createDirectory(
            at: parentDir,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
    } catch {
        logStderr("warning: failed to create log directory \(parentDir.path): \(error.localizedDescription)")
        return
    }

    let fd = logPath.withCString { cPath in
        open(cPath, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, S_IRUSR | S_IWUSR)
    }
    guard fd >= 0 else {
        logStderr("warning: failed to open log file \(logPath) (errno=\(errno))")
        return
    }
    _ = fchmod(fd, S_IRUSR | S_IWUSR)
    _ = dup2(fd, STDERR_FILENO)
    if fd != STDERR_FILENO {
        _ = close(fd)
    }
}

private func resolveHelperVersion() -> String {
    if let ver = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String {
        let trimmed = ver.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            return trimmed
        }
    }
    return "0.1.0"
}

private func resolveCanonicalExecutablePath() -> String {
    if let bundleExec = Bundle.main.executablePath, !bundleExec.isEmpty {
        return URL(fileURLWithPath: bundleExec).resolvingSymlinksInPath().path
    }
    if let arg0 = CommandLine.arguments.first, !arg0.isEmpty {
        return URL(fileURLWithPath: arg0).resolvingSymlinksInPath().path
    }
    return ""
}

// MARK: - Ordered Lifecycle Coordinator & NSApplicationDelegate

@MainActor
private final class HelperLifecycle: NSObject, NSApplicationDelegate {
    private var coreHandle: OpaquePointer?
    private var coordinator: StenelAudioCoordinator?
    private var retainedSwiftCtx: UnsafeMutableRawPointer?
    private var didFinishLaunching = false
    private var pendingExitBeforeRun = false
    private var didShutdown = false
    private var signalSources: [DispatchSourceSignal] = []

    init(
        coreHandle: OpaquePointer,
        coordinator: StenelAudioCoordinator,
        retainedSwiftCtx: UnsafeMutableRawPointer
    ) {
        self.coreHandle = coreHandle
        self.coordinator = coordinator
        self.retainedSwiftCtx = retainedSwiftCtx
        super.init()
    }

    func installSignalHandlers() {
        signal(SIGPIPE, SIG_IGN)
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)

        for sig in [SIGINT, SIGTERM] {
            let source = DispatchSource.makeSignalSource(signal: sig, queue: .main)
            source.setEventHandler { [weak self] in
                MainActor.assumeIsolated {
                    self?.requestOrderedExit(reason: UInt32(STENEL_EXIT_REASON_SHUTDOWN_CMD))
                }
            }
            source.resume()
            signalSources.append(source)
        }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        didFinishLaunching = true
        if pendingExitBeforeRun {
            pendingExitBeforeRun = false
            performOrderedShutdown()
            NSApplication.shared.terminate(nil)
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        performOrderedShutdown()
    }

    /// Invoked on `@MainActor` from Rust `request_process_exit` callback or POSIX signals.
    /// Honors `pendingExitBeforeRun` when an exit trigger arrives before `app.run()` finishes
    /// launching (ADV-07).
    func requestOrderedExit(reason: UInt32) {
        logStderr("ordered exit requested (reason=\(reason))")
        if !didFinishLaunching {
            pendingExitBeforeRun = true
            coordinator?.beginShutdown()
            return
        }
        performOrderedShutdown()
        NSApplication.shared.terminate(nil)
    }

    /// Idempotent 4-step ordered teardown:
    ///   1. Signal coordinator & bridges to refuse new starts and detach `coreHandle`;
    ///   2. Stop Rust IPC / Tokio workers so Rust stops invoking callbacks;
    ///   3. Synchronously stop & destroy all Core Audio IOProcs, listeners, Tap/aggregates & App Nap;
    ///   4. Destroy Rust `StenelCoreHandle` and release `swift_ctx`.
    func performOrderedShutdown() {
        guard !didShutdown else { return }
        didShutdown = true

        for source in signalSources {
            source.cancel()
        }
        signalSources.removeAll()

        coordinator?.beginShutdown()

        if let handle = coreHandle {
            stenel_core_shutdown(handle)
        }

        coordinator?.stopCaptureSynchronously()

        if let handle = coreHandle {
            stenel_core_destroy(handle)
            coreHandle = nil
        }

        if let ctx = retainedSwiftCtx {
            Unmanaged<StenelAudioCoordinator>.fromOpaque(ctx).release()
            retainedSwiftCtx = nil
        }
        coordinator = nil
    }
}

// MARK: - Entry Point (Main Thread AppKit LSUIElement RunLoop)

@MainActor
private func runHelperMain() -> Never {
    let options = parseHelperOptions(arguments: CommandLine.arguments)
    redirectStderrToLogFile(at: options.logFilePath)

    // Initialize AppKit as an accessory (LSUIElement) agent so macOS attributes TCC
    // Microphone & System Audio Capture prompts to StenelHelper.app with zero Dock icon.
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)

    let helperVersion = resolveHelperVersion()
    let executablePath = resolveCanonicalExecutablePath()

    guard let coreHandle = options.logFilePath.withCString({ logPtr in
        helperVersion.withCString { verPtr in
            executablePath.withCString { exePtr in
                stenel_core_create(logPtr, verPtr, exePtr)
            }
        }
    }) else {
        logStderr("fatal: stenel_core_create failed (version=\(helperVersion), log=\(options.logFilePath))")
        exit(1)
    }

    let coordinator = StenelAudioCoordinator(coreHandle: coreHandle)
    let swiftCtx = Unmanaged.passRetained(coordinator).toOpaque()

    // ADV-07 ordering invariant: install HelperLifecycle onto NSApplication.shared.delegate
    // and wire `onRequestProcessExit` BEFORE calling `stenel_core_start_ipc`.
    let lifecycle = HelperLifecycle(
        coreHandle: coreHandle,
        coordinator: coordinator,
        retainedSwiftCtx: swiftCtx
    )
    app.delegate = lifecycle
    lifecycle.installSignalHandlers()
    coordinator.setRequestExitHandler { [weak lifecycle] reasonCode in
        lifecycle?.requestOrderedExit(reason: reasonCode)
    }

    let callbacks = StenelAudioControlCallbacks(
        start_mic_capture: stenelStartMicCaptureTrampoline,
        start_audio_capture: stenelStartAudioCaptureTrampoline,
        update_audio_targets: stenelUpdateAudioTargetsTrampoline,
        stop_capture: stenelStopCaptureTrampoline,
        list_audio_processes: stenelListAudioProcessesTrampoline,
        request_process_exit: stenelRequestProcessExitTrampoline
    )

    let startStatus = stenel_core_start_ipc(coreHandle, callbacks, swiftCtx)
    if startStatus == STENEL_ERR_LOCK_HELD {
        // Another StenelHelper instance already holds the single-instance flock.
        lifecycle.performOrderedShutdown()
        exit(0)
    }
    if startStatus != STENEL_OK {
        logStderr("fatal: stenel_core_start_ipc failed with status \(startStatus)")
        lifecycle.performOrderedShutdown()
        exit(1)
    }

    withExtendedLifetime(lifecycle) {
        app.run()
    }
    exit(0)
}

MainActor.assumeIsolated {
    runHelperMain()
}
