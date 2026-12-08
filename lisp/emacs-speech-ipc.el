;;; emacs-speech-ipc.el --- UDS NDJSON IPC client for EmacsSpeechHelper -*- lexical-binding: t; -*-

;;; Commentary:
;; Leaf IPC client module (zero project-internal `require's).
;; Responsibilities:
;; - Resolve deterministic macOS user temp dir via `getconf DARWIN_USER_TEMP_DIR'
;;   (honoring `ES_IPC_SOCKET_DIR' for isolated tests) and construct
;;   `<dir>es-v1/s.sock' asserting UTF-8 byte length <= 103.
;; - Launch `EmacsSpeechHelper.app' asynchronously via
;;   `open -g -a (file-truename helper-app) --args --log-file <log-path>'
;;   (NEVER passing API keys or secrets on CLI arguments).
;; - Connect via `make-network-process' (`:family 'local :nowait t :coding 'binary
;;   :noquery t') with synchronous `failed' detection and bounded backoff retry
;;   (100 -> 200 -> 500 ms, cap 3.0 s).
;; - Prevent `bug#60088' filter reentrancy and split multi-byte UTF-8 corruption
;;   via per-process O(1) FIFO `rx-queue', hidden unibyte undo-disabled
;;   `rx-buffer', per-line UTF-8 decoding, and `in-filter' drain loop.
;; - Perform mandatory `hello' handshake verifying `helper_version' and
;;   `executable_path'.  On mismatch, send `shutdown(reason="version_mismatch")',
;;   asynchronously poll `hello_ack.pid' exit + socket removal (50 ms step,
;;   2.0 s cap), then relaunch the new `.app' (at most 1 retry).
;; - Support warm 60 s idle residency: silent EOF cleanup while `idle', and
;;   transparent 1-time reconnect/relaunch if an in-flight EOF races with
;;   Helper idle self-exit before the first response.
;; - Support `list_audio_processes' async RPC and `shutdown-and-wait' for
;;   pre-upgrade teardown.

;;; Code:

(require 'cl-lib)
(require 'subr-x)

;;; Internal State

(defvar emacs-speech-ipc--darwin-temp-dir nil
  "Cached output of `getconf DARWIN_USER_TEMP_DIR'.")

(defvar emacs-speech-ipc--socket-path-override nil
  "Internal override for UDS socket path (used by automated tests).")

(defvar emacs-speech-ipc--active-proc nil
  "Currently active UDS network process, or nil.")

(defvar emacs-speech-ipc--connected-p nil
  "Non-nil once `emacs-speech-ipc--active-proc' socket is open.")

(defvar emacs-speech-ipc--handshake-done-p nil
  "Non-nil once `hello' / `hello_ack' verification has succeeded.")

(defvar emacs-speech-ipc--idle-p nil
  "Non-nil while connection is held open in warm idle residency state.")

(defvar emacs-speech-ipc--awaiting-first-response-p nil
  "Non-nil between waking from idle and receiving the first server frame.")

(defvar emacs-speech-ipc--eof-retry-done-p nil
  "Non-nil once the single transparent in-flight EOF reconnect has been used.")

(defvar emacs-speech-ipc--reconnect-timer nil
  "Active timer scheduling the next UDS reconnect attempt, or nil.")

(defvar emacs-speech-ipc--hello-timer nil
  "Active timer bounding `hello' handshake response, or nil.")

(defvar emacs-speech-ipc--pid-wait-timer nil
  "Active timer polling old Helper PID exit during handoff/upgrade, or nil.")

(defvar emacs-speech-ipc--shutdown-fallback-timer nil
  "Active timer bounding wait for `shutdown_ack'/EOF before PID polling.")

(defvar emacs-speech-ipc--reconnect-start-time nil
  "Timestamp (`float-time') when connection attempts began.")

(defvar emacs-speech-ipc--reconnect-attempt 0
  "Number of reconnect attempts scheduled for the current connect cycle.")

(defvar emacs-speech-ipc--pending-sock-path nil
  "Target socket path for the current connect cycle.")

(defvar emacs-speech-ipc--pending-helper-app nil
  "Helper `.app' bundle path for the current connect cycle.")

(defvar emacs-speech-ipc--expected-version nil
  "Expected Helper SemVer string for `hello' handshake verification.")

(defvar emacs-speech-ipc--log-file nil
  "Optional `--log-file' path passed when launching Helper via `open -g -a'.")

(defvar emacs-speech-ipc--launched-helper-p nil
  "Non-nil if `open -g -a' has been triggered during current connect cycle.")

(defvar emacs-speech-ipc--skip-launch-p nil
  "Non-nil when Helper launching via `open -g -a' is suppressed.")

(defvar emacs-speech-ipc--mismatch-retry-count 0
  "Number of version/path mismatch restarts attempted in current connect cycle.")

(defvar emacs-speech-ipc--pending-hello-req-id nil
  "Active `hello' request ID awaiting `hello_ack', or nil.")

(defvar emacs-speech-ipc--shutting-down-p nil
  "Non-nil while waiting for a Helper `shutdown' to complete.")

(defvar emacs-speech-ipc--shutdown-continuation nil
  "Zero-arg callback invoked once Helper shutdown + PID exit completes.")

(defvar emacs-speech-ipc--helper-pid nil
  "PID reported by the connected Helper in `hello_ack', or nil.")

(defvar emacs-speech-ipc--helper-version nil
  "Version reported by the connected Helper in `hello_ack', or nil.")

(defvar emacs-speech-ipc--helper-executable-path nil
  "Executable path reported by the connected Helper in `hello_ack', or nil.")

(defvar emacs-speech-ipc--on-connected nil
  "Callback invoked with no arguments once UDS open + `hello' verify succeed.")

(defvar emacs-speech-ipc--on-event nil
  "Callback invoked with parsed event plist for each incoming NDJSON line.")

(defvar emacs-speech-ipc--on-disconnect nil
  "Callback invoked with reason string on unexpected disconnect or failure.")

(defvar emacs-speech-ipc--req-seq 0
  "Monotonic request counter for `hello', `shutdown', and `list_audio_processes'.")

(defvar emacs-speech-ipc--pending-process-reqs (make-hash-table :test #'equal)
  "Map from `req_id' string to plist (:timer :on-result :on-error).")

(defconst emacs-speech-ipc--backoff-schedule '(0.1 0.2 0.5)
  "Reconnect retry intervals in seconds (100 ms -> 200 ms -> 500 ms).")

(defconst emacs-speech-ipc--reconnect-timeout 3.0
  "Maximum total retry duration in seconds when waiting for Helper UDS.")

(defconst emacs-speech-ipc--hello-timeout 3.0
  "Maximum seconds to wait for `hello_ack' after UDS open.")

(defconst emacs-speech-ipc--pid-wait-interval 0.05
  "Polling interval in seconds (50 ms) when waiting for old Helper PID exit.")

(defconst emacs-speech-ipc--pid-wait-timeout 2.0
  "Maximum seconds (2.0 s) to poll for old Helper PID exit and socket removal.")

(defconst emacs-speech-ipc--rpc-timeout 3.0
  "Default timeout in seconds for `list_audio_processes' RPC.")

;;; Socket Path & Log Path Resolution (Strictly Runtime)

(defun emacs-speech-ipc--resolve-darwin-temp-dir ()
  "Resolve and cache macOS private temp dir via `getconf DARWIN_USER_TEMP_DIR'."
  (or emacs-speech-ipc--darwin-temp-dir
      (let* ((default-directory temporary-file-directory)
             (dir (string-trim (shell-command-to-string "getconf DARWIN_USER_TEMP_DIR"))))
        (when (string-empty-p dir)
          (error "emacs-speech-ipc: getconf DARWIN_USER_TEMP_DIR 返回空目录"))
        (setq emacs-speech-ipc--darwin-temp-dir (file-name-as-directory dir)))))

(defun emacs-speech-ipc-socket-path ()
  "Return the validated `es-v1/s.sock' UDS path, asserting UTF-8 <= 103 bytes."
  (let* ((env-dir (let ((d (getenv "ES_IPC_SOCKET_DIR")))
                    (and (stringp d) (not (string-empty-p d)) d)))
         (path (cond
                (emacs-speech-ipc--socket-path-override
                 emacs-speech-ipc--socket-path-override)
                (env-dir
                 (concat (file-name-as-directory env-dir) "es-v1/s.sock"))
                (t
                 (concat (emacs-speech-ipc--resolve-darwin-temp-dir)
                         "es-v1/s.sock"))))
         (byte-len (string-bytes (encode-coding-string path 'utf-8-unix))))
    (when (> byte-len 103)
      (error "emacs-speech-ipc: UDS 路径 UTF-8 字节数超过 103 上限 (%d): %s"
             byte-len path))
    path))

(defun emacs-speech-ipc--default-log-file ()
  "Return runtime-resolved default Helper log file path."
  (let ((dir (expand-file-name "~/Library/Logs/EmacsSpeechHelper")))
    (ignore-errors (make-directory dir t))
    (expand-file-name "helper.log" dir)))

(defun emacs-speech-ipc--next-req-id (prefix)
  "Generate a monotonic request ID with PREFIX."
  (format "%s-%d" prefix (cl-incf emacs-speech-ipc--req-seq)))

;;; O(1) FIFO Queue Helpers

(defun emacs-speech-ipc--queue-create ()
  "Create an empty O(1) FIFO queue represented as (HEAD . TAIL)."
  (cons nil nil))

(defsubst emacs-speech-ipc--queue-push (queue item)
  "Append ITEM to tail of QUEUE in O(1) time."
  (let ((cell (list item)))
    (if (cdr queue)
        (setcdr (cdr queue) cell)
      (setcar queue cell))
    (setcdr queue cell)))

(defsubst emacs-speech-ipc--queue-pop (queue)
  "Pop and return the head item of QUEUE, or nil if empty."
  (let ((head (car queue)))
    (when head
      (setcar queue (cdr head))
      (unless (car queue)
        (setcdr queue nil))
      (car head))))

;;; Timer & Pending RPC Helpers

(defun emacs-speech-ipc--cancel-timer-var (sym)
  "Cancel timer stored in variable SYM and set SYM to nil."
  (let ((tm (symbol-value sym)))
    (when (timerp tm)
      (cancel-timer tm))
    (set sym nil)))

(defun emacs-speech-ipc--cancel-all-timers ()
  "Cancel all internal IPC timers."
  (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--reconnect-timer)
  (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--hello-timer)
  (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--pid-wait-timer)
  (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--shutdown-fallback-timer))

(defun emacs-speech-ipc--cancel-pending-process-reqs (&optional error-reason)
  "Cancel all pending `list_audio_processes' timers and clear table.
When ERROR-REASON is non-nil, invoke each request's error callback with it."
  (let ((entries nil))
    (maphash (lambda (_id entry) (push entry entries))
             emacs-speech-ipc--pending-process-reqs)
    (clrhash emacs-speech-ipc--pending-process-reqs)
    (dolist (entry (nreverse entries))
      (let ((timer (plist-get entry :timer))
            (on-err (plist-get entry :on-error)))
        (when (timerp timer)
          (cancel-timer timer))
        (when (and error-reason on-err)
          (funcall on-err error-reason))))))

(defun emacs-speech-ipc--resolve-process-req (msg)
  "Resolve a matching pending `list_audio_processes' RPC for MSG, if any."
  (when (equal (plist-get msg :type) "audio_processes")
    (let* ((req-id (or (plist-get msg :req_id)
                       (plist-get msg :request_id)))
           (entry (and req-id
                       (gethash req-id emacs-speech-ipc--pending-process-reqs))))
      ;; Fallback: if backend omitted req_id and exactly 1 request is pending, match it.
      (when (and (null entry)
                 (= (hash-table-count emacs-speech-ipc--pending-process-reqs) 1))
        (maphash (lambda (k v)
                   (setq req-id k
                         entry v))
                 emacs-speech-ipc--pending-process-reqs))
      (when entry
        (remhash req-id emacs-speech-ipc--pending-process-reqs)
        (let ((timer (plist-get entry :timer))
              (on-result (plist-get entry :on-result)))
          (when (timerp timer)
            (cancel-timer timer))
          (when on-result
            (funcall on-result (plist-get msg :processes))))))))

;;; Process State & PID Polling Helpers

(defun emacs-speech-ipc--init-proc-state (proc)
  "Attach FIFO `rx-queue', unibyte `rx-buffer', and `in-filter' to PROC."
  (let ((rx-buf (generate-new-buffer " *emacs-speech-ipc-rx*")))
    (with-current-buffer rx-buf
      (set-buffer-multibyte nil)
      (buffer-disable-undo))
    (process-put proc 'rx-queue (emacs-speech-ipc--queue-create))
    (process-put proc 'rx-buffer rx-buf)
    (process-put proc 'in-filter nil)))

(defun emacs-speech-ipc--cleanup-proc (proc)
  "Silently kill PROC's `rx-buffer' and delete PROC without firing sentinel."
  (when proc
    (let ((rx-buf (process-get proc 'rx-buffer)))
      (process-put proc 'rx-buffer nil)
      (when (buffer-live-p rx-buf)
        (kill-buffer rx-buf)))
    (set-process-sentinel proc #'ignore)
    (set-process-filter proc #'ignore)
    (delete-process proc)))

(defun emacs-speech-ipc--pid-alive-p (pid)
  "Return non-nil if OS process PID is still alive (`kill -0 PID' == 0)."
  (and (integerp pid)
       (> pid 0)
       (let ((default-directory temporary-file-directory))
         (eql 0 (call-process "kill" nil nil nil "-0" (number-to-string pid))))))

(defun emacs-speech-ipc--wait-for-pid-exit (pid sock-path on-exited)
  "Poll asynchronously until PID exits and SOCK-PATH is gone, then ON-EXITED.
Uses 50 ms polling step capped at 2.0 s."
  (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--pid-wait-timer)
  (let ((deadline (+ (float-time) emacs-speech-ipc--pid-wait-timeout)))
    (cl-labels
        ((check ()
           (setq emacs-speech-ipc--pid-wait-timer nil)
           (let ((alive (emacs-speech-ipc--pid-alive-p pid))
                 (sock-exists (and (stringp sock-path) (file-exists-p sock-path))))
             (if (or (and (not alive) (not sock-exists))
                     (>= (float-time) deadline))
                 (funcall on-exited)
               (setq emacs-speech-ipc--pid-wait-timer
                     (run-at-time emacs-speech-ipc--pid-wait-interval nil #'check))))))
      (check))))

;;; Handshake Verification & Mismatch Handoff

(defun emacs-speech-ipc--send-raw (proc obj)
  "Serialize OBJ as UTF-8 NDJSON line and send directly over PROC."
  (when (and proc (eq (process-status proc) 'open))
    (let* ((json-str (concat (json-serialize obj :null-object nil :false-object :false)
                             "\n"))
           (bytes (encode-coding-string json-str 'utf-8-unix)))
      (condition-case nil
          (progn
            (process-send-string proc bytes)
            t)
        (error nil)))))

(defun emacs-speech-ipc--executable-matches-app-p (helper-exe helper-app)
  "Return non-nil if HELPER-EXE resides under `(file-truename HELPER-APP)'."
  (cond
   ((or (null helper-app) (string-empty-p helper-app)) t)
   ((or (null helper-exe) (not (stringp helper-exe)) (string-empty-p helper-exe)) nil)
   (t
    (let* ((norm-app (file-name-as-directory
                      (if (file-exists-p helper-app)
                          (file-truename helper-app)
                        (expand-file-name helper-app))))
           (norm-exe (if (file-exists-p helper-exe)
                         (file-truename helper-exe)
                       (expand-file-name helper-exe))))
      (string-prefix-p norm-app norm-exe)))))

(defun emacs-speech-ipc--begin-shutdown-handoff (reason on-done)
  "Send `shutdown' with REASON to active Helper, wait for exit, then call ON-DONE."
  (let ((proc emacs-speech-ipc--active-proc)
        (old-pid emacs-speech-ipc--helper-pid)
        (sock-path (or emacs-speech-ipc--pending-sock-path
                       (ignore-errors (emacs-speech-ipc-socket-path)))))
    (setq emacs-speech-ipc--shutting-down-p t
          emacs-speech-ipc--shutdown-continuation
          (lambda ()
            (setq emacs-speech-ipc--shutting-down-p nil
                  emacs-speech-ipc--shutdown-continuation nil)
            (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--shutdown-fallback-timer)
            (let ((cur emacs-speech-ipc--active-proc))
              (setq emacs-speech-ipc--active-proc nil
                    emacs-speech-ipc--connected-p nil
                    emacs-speech-ipc--handshake-done-p nil
                    emacs-speech-ipc--idle-p nil
                    emacs-speech-ipc--helper-pid nil)
              (when cur
                (emacs-speech-ipc--cleanup-proc cur)))
            (emacs-speech-ipc--wait-for-pid-exit old-pid sock-path on-done)))
    (if (and proc (eq (process-status proc) 'open))
        (progn
          (emacs-speech-ipc--send-raw
           proc
           (list :type "shutdown"
                 :req_id (emacs-speech-ipc--next-req-id "sd")
                 :reason (or reason "upgrade")))
          ;; Fallback timer in case old Helper exits without sending shutdown_ack.
          (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--shutdown-fallback-timer)
          (setq emacs-speech-ipc--shutdown-fallback-timer
                (run-at-time
                 0.4 nil
                 (lambda ()
                   (setq emacs-speech-ipc--shutdown-fallback-timer nil)
                   (when (and emacs-speech-ipc--shutting-down-p
                              emacs-speech-ipc--shutdown-continuation)
                     (funcall emacs-speech-ipc--shutdown-continuation))))))
      (funcall emacs-speech-ipc--shutdown-continuation))))

(defun emacs-speech-ipc--send-hello (proc)
  "Send mandatory `hello' handshake frame over PROC and arm timeout."
  (let ((req-id (emacs-speech-ipc--next-req-id "hello")))
    (setq emacs-speech-ipc--pending-hello-req-id req-id
          emacs-speech-ipc--handshake-done-p nil)
    (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--hello-timer)
    (setq emacs-speech-ipc--hello-timer
          (run-at-time
           emacs-speech-ipc--hello-timeout nil
           (lambda ()
             (setq emacs-speech-ipc--hello-timer nil)
             (when (and (eq proc emacs-speech-ipc--active-proc)
                        (not emacs-speech-ipc--handshake-done-p))
               (let ((cb emacs-speech-ipc--on-disconnect))
                 (emacs-speech-ipc-disconnect)
                 (when cb
                   (funcall cb "Helper hello 握手超时")))))))
    (unless (emacs-speech-ipc--send-raw
             proc
             (list :type "hello"
                   :req_id req-id
                   :client_version (or emacs-speech-ipc--expected-version "0.1.0")))
      (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--hello-timer)
      (emacs-speech-ipc--cleanup-proc proc)
      (setq emacs-speech-ipc--active-proc nil
            emacs-speech-ipc--connected-p nil)
      (emacs-speech-ipc--schedule-reconnect))))

(defun emacs-speech-ipc--handle-hello-ack (msg)
  "Verify Helper version and executable path from `hello_ack' plist MSG."
  (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--hello-timer)
  (setq emacs-speech-ipc--pending-hello-req-id nil)
  (let* ((helper-ver (plist-get msg :helper_version))
         (helper-exe (plist-get msg :executable_path))
         (helper-pid (plist-get msg :pid))
         (expected-ver emacs-speech-ipc--expected-version)
         (expected-app emacs-speech-ipc--pending-helper-app)
         (ver-ok (or (null expected-ver) (equal helper-ver expected-ver)))
         (path-ok (emacs-speech-ipc--executable-matches-app-p helper-exe expected-app)))
    (setq emacs-speech-ipc--helper-pid helper-pid
          emacs-speech-ipc--helper-version helper-ver
          emacs-speech-ipc--helper-executable-path helper-exe)
    (if (and ver-ok path-ok)
        (progn
          (setq emacs-speech-ipc--handshake-done-p t
                emacs-speech-ipc--eof-retry-done-p nil
                emacs-speech-ipc--awaiting-first-response-p nil)
          (when emacs-speech-ipc--on-connected
            (funcall emacs-speech-ipc--on-connected)))
      ;; Version or executable path mismatch.
      (if (< emacs-speech-ipc--mismatch-retry-count 1)
          (progn
            (setq emacs-speech-ipc--mismatch-retry-count
                  (1+ emacs-speech-ipc--mismatch-retry-count))
            (message "emacs-speech-ipc: 检测到旧版/异路径 Helper (ver=%s, exe=%s)，正在平滑重启..."
                     (or helper-ver "?") (or helper-exe "?"))
            (emacs-speech-ipc--begin-shutdown-handoff
             "version_mismatch"
             (lambda ()
               (setq emacs-speech-ipc--launched-helper-p nil
                     emacs-speech-ipc--reconnect-start-time (float-time)
                     emacs-speech-ipc--reconnect-attempt 0)
               (emacs-speech-ipc--attempt-connect))))
        (let ((cb emacs-speech-ipc--on-disconnect)
              (reason (format "Helper 版本或路径不匹配 (期望 ver=%s app=%s，实际 ver=%s exe=%s)"
                              (or expected-ver "?") (or expected-app "?")
                              (or helper-ver "?") (or helper-exe "?"))))
          (emacs-speech-ipc-disconnect)
          (when cb
            (funcall cb reason)))))))

;;; Filter & Sentinel (Anti-bug#60088 Strict FIFO Byte Drain)

(defun emacs-speech-ipc--filter (proc chunk)
  "Process incoming binary CHUNK from PROC in strict FIFO order.
Accumulates raw bytes in a hidden unibyte undo-disabled buffer so multi-byte
UTF-8 codepoints split across socket reads decode cleanly on `\\n' boundaries."
  (when (eq proc emacs-speech-ipc--active-proc)
    (let ((queue (process-get proc 'rx-queue)))
      (when queue
        (emacs-speech-ipc--queue-push queue chunk)
        (unless (process-get proc 'in-filter)
          (process-put proc 'in-filter t)
          (unwind-protect
              (let ((rx-buf (process-get proc 'rx-buffer)))
                (while (and (eq proc emacs-speech-ipc--active-proc)
                            (buffer-live-p rx-buf)
                            (car queue))
                  (let ((next-chunk (emacs-speech-ipc--queue-pop queue))
                        (raw-lines nil))
                    (with-current-buffer rx-buf
                      (goto-char (point-max))
                      (insert next-chunk)
                      (goto-char (point-min))
                      (while (search-forward "\n" nil t)
                        (push (buffer-substring-no-properties
                               (point-min) (1- (point)))
                              raw-lines)
                        (delete-region (point-min) (point))))
                    (dolist (raw-line (nreverse raw-lines))
                      (when (and (eq proc emacs-speech-ipc--active-proc)
                                 (> (length raw-line) 0))
                        (condition-case err
                            (let* ((utf8-line (decode-coding-string raw-line 'utf-8-unix))
                                   (msg (json-parse-string
                                         utf8-line
                                         :object-type 'plist
                                         :array-type 'list
                                         :null-object nil
                                         :false-object :false))
                                   (type (plist-get msg :type)))
                              (setq emacs-speech-ipc--awaiting-first-response-p nil)
                              (cond
                               ((equal type "hello_ack")
                                (emacs-speech-ipc--handle-hello-ack msg))
                               ((equal type "shutdown_ack")
                                (when (and emacs-speech-ipc--shutting-down-p
                                           emacs-speech-ipc--shutdown-continuation)
                                  (funcall emacs-speech-ipc--shutdown-continuation)))
                               (t
                                (emacs-speech-ipc--resolve-process-req msg)
                                (when emacs-speech-ipc--on-event
                                  (funcall emacs-speech-ipc--on-event msg)))))
                          (error
                           (message "emacs-speech-ipc: NDJSON 解析/派发异常: %s"
                                    (error-message-string err)))))))))
            (process-put proc 'in-filter nil)))))))

(defun emacs-speech-ipc--on-proc-open (proc)
  "Mark PROC socket open, stop reconnect timer, and initiate `hello' handshake."
  (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--reconnect-timer)
  (setq emacs-speech-ipc--active-proc proc
        emacs-speech-ipc--connected-p t
        emacs-speech-ipc--awaiting-first-response-p t)
  (emacs-speech-ipc--send-hello proc))

(defun emacs-speech-ipc--transparent-eof-reconnect ()
  "Transparently relaunch and reconnect once after an in-flight idle-exit EOF."
  (setq emacs-speech-ipc--eof-retry-done-p t
        emacs-speech-ipc--launched-helper-p nil
        emacs-speech-ipc--handshake-done-p nil
        emacs-speech-ipc--awaiting-first-response-p nil
        emacs-speech-ipc--reconnect-start-time (float-time)
        emacs-speech-ipc--reconnect-attempt 0)
  (emacs-speech-ipc--attempt-connect))

(defun emacs-speech-ipc--sentinel (proc event)
  "Handle socket open, idle self-exit, and unexpected disconnects for PROC."
  (when (eq proc emacs-speech-ipc--active-proc)
    (pcase (process-status proc)
      ('open
       (unless emacs-speech-ipc--connected-p
         (emacs-speech-ipc--on-proc-open proc)))
      ((or 'closed 'failed 'exit 'signal)
       (let ((was-connected emacs-speech-ipc--connected-p)
             (was-handshake emacs-speech-ipc--handshake-done-p)
             (was-idle emacs-speech-ipc--idle-p)
             (was-shutting-down emacs-speech-ipc--shutting-down-p)
             (was-awaiting-first emacs-speech-ipc--awaiting-first-response-p)
             (reason (string-trim event)))
         (setq emacs-speech-ipc--active-proc nil
               emacs-speech-ipc--connected-p nil
               emacs-speech-ipc--handshake-done-p nil
               emacs-speech-ipc--helper-pid nil)
         (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--hello-timer)
         (emacs-speech-ipc--cleanup-proc proc)
         (cond
          ;; Intentional shutdown handoff in progress.
          (was-shutting-down
           (when emacs-speech-ipc--shutdown-continuation
             (funcall emacs-speech-ipc--shutdown-continuation)))
          ;; Helper exited cleanly after 60 s idle residency window: silent cleanup.
          (was-idle
           (setq emacs-speech-ipc--idle-p nil
                 emacs-speech-ipc--awaiting-first-response-p nil)
           (emacs-speech-ipc--cancel-pending-process-reqs nil))
          ;; Socket closed before connect completed -> normal backoff reconnect.
          ((not was-connected)
           (emacs-speech-ipc--schedule-reconnect))
          ;; In-flight EOF during hello or first-packet wake race -> transparent 1x retry.
          ((and (or (not was-handshake) was-awaiting-first)
                (not emacs-speech-ipc--eof-retry-done-p))
           (emacs-speech-ipc--transparent-eof-reconnect))
          ;; Genuine unexpected disconnect during active session.
          (t
           (let ((cb emacs-speech-ipc--on-disconnect))
             (emacs-speech-ipc--cancel-all-timers)
             (emacs-speech-ipc--cancel-pending-process-reqs reason)
             (when cb
               (funcall cb reason))))))))))

;;; Helper Launch & Bounded Reconnect State Machine

(defun emacs-speech-ipc--launch-helper (helper-app &optional log-file)
  "Launch macOS Helper bundle HELPER-APP asynchronously via `open -g -a'.
Resolves `(file-truename HELPER-APP)' and passes only `--log-file <path>'.
NEVER passes API keys or secrets on CLI arguments."
  (let* ((read-process-output-max (max read-process-output-max 65536))
         (default-directory temporary-file-directory)
         (true-app (file-truename helper-app))
         (log-path (or log-file (emacs-speech-ipc--default-log-file))))
    (make-process
     :name "emacs-speech-helper-launch"
     :command (list "open" "-g" "-a" true-app "--args" "--log-file" log-path)
     :noquery t
     :connection-type 'pipe)))

(cl-defun emacs-speech-ipc--schedule-reconnect ()
  "Schedule next UDS reconnect with 100->200->500 ms backoff up to 3 seconds."
  (emacs-speech-ipc--cancel-timer-var 'emacs-speech-ipc--reconnect-timer)
  (let ((elapsed (if emacs-speech-ipc--reconnect-start-time
                     (- (float-time) emacs-speech-ipc--reconnect-start-time)
                   0.0)))
    (if (>= elapsed emacs-speech-ipc--reconnect-timeout)
        (let ((cb emacs-speech-ipc--on-disconnect))
          (setq emacs-speech-ipc--reconnect-start-time nil)
          (emacs-speech-ipc--cancel-pending-process-reqs
           "连接 EmacsSpeechHelper UDS 超时 (3s)")
          (when cb
            (funcall cb "连接 EmacsSpeechHelper UDS 超时 (3s)")))
      ;; Launch Helper once on first connection failure unless suppressed.
      (when (and (not emacs-speech-ipc--launched-helper-p)
                 (not emacs-speech-ipc--skip-launch-p))
        (let ((app emacs-speech-ipc--pending-helper-app))
          (if (and app (file-exists-p app))
              (progn
                (setq emacs-speech-ipc--launched-helper-p t)
                (emacs-speech-ipc--launch-helper app emacs-speech-ipc--log-file))
            (let ((cb emacs-speech-ipc--on-disconnect))
              (setq emacs-speech-ipc--reconnect-start-time nil)
              (emacs-speech-ipc--cancel-pending-process-reqs
               (format "未找到 Helper 应用包: %s" (or app "<nil>")))
              (when cb
                (funcall cb (format "未找到 Helper 应用包: %s" (or app "<nil>"))))
              (cl-return-from emacs-speech-ipc--schedule-reconnect nil)))))
      (let* ((idx (min emacs-speech-ipc--reconnect-attempt
                       (1- (length emacs-speech-ipc--backoff-schedule))))
             (delay (min (nth idx emacs-speech-ipc--backoff-schedule)
                         (max 0.01 (- emacs-speech-ipc--reconnect-timeout elapsed)))))
        (setq emacs-speech-ipc--reconnect-attempt (1+ emacs-speech-ipc--reconnect-attempt)
              emacs-speech-ipc--reconnect-timer
              (run-at-time delay nil #'emacs-speech-ipc--attempt-connect))))))

(defun emacs-speech-ipc--attempt-connect ()
  "Attempt a non-blocking UDS connection to the pending socket path."
  (setq emacs-speech-ipc--reconnect-timer nil)
  (let* ((sock-path emacs-speech-ipc--pending-sock-path)
         (read-process-output-max (max read-process-output-max 65536))
         (default-directory temporary-file-directory)
         (proc (make-network-process
                :name "emacs-speech-ipc"
                :family 'local
                :service sock-path
                :nowait t
                :coding 'binary
                :noquery t
                :buffer nil
                :filter #'emacs-speech-ipc--filter
                :sentinel #'emacs-speech-ipc--sentinel)))
    (pcase (process-status proc)
      ('failed
       ;; Emacs 31.1 verified: :local + :nowait t returns 'failed synchronously
       ;; without firing :sentinel until `delete-process' is called.
       (set-process-sentinel proc #'ignore)
       (delete-process proc)
       (emacs-speech-ipc--schedule-reconnect))
      ('open
       (emacs-speech-ipc--init-proc-state proc)
       (emacs-speech-ipc--on-proc-open proc))
      ('connect
       (emacs-speech-ipc--init-proc-state proc)
       (setq emacs-speech-ipc--active-proc proc
             emacs-speech-ipc--connected-p nil
             emacs-speech-ipc--handshake-done-p nil))
      (_
       (set-process-sentinel proc #'ignore)
       (delete-process proc)
       (emacs-speech-ipc--schedule-reconnect)))))

;;; Public API

(defun emacs-speech-ipc-connected-p ()
  "Return non-nil if the IPC UDS connection is open and `hello' verified."
  (and emacs-speech-ipc--connected-p
       emacs-speech-ipc--handshake-done-p
       emacs-speech-ipc--active-proc
       (eq (process-status emacs-speech-ipc--active-proc) 'open)))

(defun emacs-speech-ipc-set-idle-p (flag)
  "Mark the active UDS connection as warm-idle (FLAG non-nil) or active (nil).
While idle, Helper's 60 s timeout EOF is cleaned up silently.  When leaving
idle for a new session, arms single-retry transparent EOF recovery."
  (setq emacs-speech-ipc--idle-p (and flag t))
  (if flag
      (setq emacs-speech-ipc--awaiting-first-response-p nil)
    (setq emacs-speech-ipc--awaiting-first-response-p t
          emacs-speech-ipc--eof-retry-done-p nil)))

(defun emacs-speech-ipc-connect (helper-app expected-version on-connected on-event on-disconnect &optional skip-launch log-file)
  "Connect asynchronously to Helper UDS, launching HELPER-APP if needed.
Performs mandatory `hello' handshake verifying EXPECTED-VERSION and
HELPER-APP executable path before invoking ON-CONNECTED.
ON-EVENT is called with each decoded plist message.
ON-DISCONNECT is called with a reason string on failure or unexpected EOF.
When SKIP-LAUNCH is non-nil, do not invoke `open -g -a'.
Optional LOG-FILE overrides `--log-file' when launching Helper."
  (emacs-speech-ipc-disconnect)
  (let ((sock-path (emacs-speech-ipc-socket-path)))
    (setq emacs-speech-ipc--pending-sock-path sock-path
          emacs-speech-ipc--pending-helper-app helper-app
          emacs-speech-ipc--expected-version expected-version
          emacs-speech-ipc--log-file log-file
          emacs-speech-ipc--launched-helper-p nil
          emacs-speech-ipc--skip-launch-p skip-launch
          emacs-speech-ipc--mismatch-retry-count 0
          emacs-speech-ipc--eof-retry-done-p nil
          emacs-speech-ipc--idle-p nil
          emacs-speech-ipc--awaiting-first-response-p nil
          emacs-speech-ipc--reconnect-start-time (float-time)
          emacs-speech-ipc--reconnect-attempt 0
          emacs-speech-ipc--on-connected on-connected
          emacs-speech-ipc--on-event on-event
          emacs-speech-ipc--on-disconnect on-disconnect)
    (emacs-speech-ipc--attempt-connect)))

(defun emacs-speech-ipc-send (obj)
  "Serialize OBJ as a single UTF-8 NDJSON line and send over active UDS.
Returns non-nil if sent, nil if not currently connected."
  (when (emacs-speech-ipc-connected-p)
    (emacs-speech-ipc--send-raw emacs-speech-ipc--active-proc obj)))

(defun emacs-speech-ipc-list-audio-processes (on-result &optional on-error timeout-secs)
  "Query active audio-producing processes over UDS asynchronously.
ON-RESULT is called with a list of process plists upon receiving
`audio_processes'.  ON-ERROR is called with a diagnostic string on timeout
or send failure.  TIMEOUT-SECS defaults to `emacs-speech-ipc--rpc-timeout'."
  (if (not (emacs-speech-ipc-connected-p))
      (when on-error
        (funcall on-error "未连接到 EmacsSpeechHelper UDS"))
    (let* ((req-id (emacs-speech-ipc--next-req-id "proc"))
           (timeout (or timeout-secs emacs-speech-ipc--rpc-timeout))
           (timer (run-at-time
                   timeout nil
                   (lambda (id)
                     (let ((entry (gethash id emacs-speech-ipc--pending-process-reqs)))
                       (when entry
                         (remhash id emacs-speech-ipc--pending-process-reqs)
                         (let ((err-cb (plist-get entry :on-error)))
                           (when err-cb
                             (funcall err-cb "查询活跃音频进程超时"))))))
                   req-id)))
      (puthash req-id
               (list :timer timer :on-result on-result :on-error on-error)
               emacs-speech-ipc--pending-process-reqs)
      (unless (emacs-speech-ipc-send (list :type "list_audio_processes"
                                           :req_id req-id))
        (remhash req-id emacs-speech-ipc--pending-process-reqs)
        (when (timerp timer)
          (cancel-timer timer))
        (when on-error
          (funcall on-error "发送 list_audio_processes 请求失败"))))))

(defun emacs-speech-ipc-shutdown-and-wait (on-done &optional reason)
  "Gracefully shut down a running Helper and wait for PID exit before ON-DONE.
Used before replacing or rebuilding `EmacsSpeechHelper.app'."
  (if (not (and emacs-speech-ipc--active-proc
                (eq (process-status emacs-speech-ipc--active-proc) 'open)))
      (progn
        (emacs-speech-ipc-disconnect)
        (funcall on-done))
    (emacs-speech-ipc--begin-shutdown-handoff
     (or reason "upgrade")
     (lambda ()
       (emacs-speech-ipc-disconnect)
       (funcall on-done)))))

(defun emacs-speech-ipc-disconnect ()
  "Intentionally close the UDS connection without triggering reconnects."
  (emacs-speech-ipc--cancel-all-timers)
  (emacs-speech-ipc--cancel-pending-process-reqs nil)
  (let ((proc emacs-speech-ipc--active-proc))
    (setq emacs-speech-ipc--active-proc nil
          emacs-speech-ipc--connected-p nil
          emacs-speech-ipc--handshake-done-p nil
          emacs-speech-ipc--idle-p nil
          emacs-speech-ipc--awaiting-first-response-p nil
          emacs-speech-ipc--eof-retry-done-p nil
          emacs-speech-ipc--reconnect-start-time nil
          emacs-speech-ipc--reconnect-attempt 0
          emacs-speech-ipc--pending-sock-path nil
          emacs-speech-ipc--pending-helper-app nil
          emacs-speech-ipc--expected-version nil
          emacs-speech-ipc--log-file nil
          emacs-speech-ipc--launched-helper-p nil
          emacs-speech-ipc--skip-launch-p nil
          emacs-speech-ipc--mismatch-retry-count 0
          emacs-speech-ipc--pending-hello-req-id nil
          emacs-speech-ipc--shutting-down-p nil
          emacs-speech-ipc--shutdown-continuation nil
          emacs-speech-ipc--helper-pid nil
          emacs-speech-ipc--helper-version nil
          emacs-speech-ipc--helper-executable-path nil
          emacs-speech-ipc--on-connected nil
          emacs-speech-ipc--on-event nil
          emacs-speech-ipc--on-disconnect nil)
    (when proc
      ;; Clear sentinel before delete-process so "deleted\n" never triggers reconnect.
      (emacs-speech-ipc--cleanup-proc proc))))

(provide 'emacs-speech-ipc)
;;; emacs-speech-ipc.el ends here
