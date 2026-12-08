;;; stenel-ipc.el --- UDS NDJSON IPC client for StenelHelper -*- lexical-binding: t; -*-

;;; Commentary:
;; Leaf IPC client module (zero project-internal `require's).
;; Responsibilities:
;; - Resolve deterministic macOS user temp dir via `getconf DARWIN_USER_TEMP_DIR'
;;   (honoring `STENEL_IPC_SOCKET_DIR' for isolated tests) and construct
;;   `<dir>st-v1/s.sock' asserting UTF-8 byte length <= 103.
;; - Launch `StenelHelper.app' asynchronously via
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

(defvar stenel-ipc--darwin-temp-dir nil
  "Cached output of `getconf DARWIN_USER_TEMP_DIR'.")

(defvar stenel-ipc--socket-path-override nil
  "Internal override for UDS socket path (used by automated tests).")

(defvar stenel-ipc--active-proc nil
  "Currently active UDS network process, or nil.")

(defvar stenel-ipc--connected-p nil
  "Non-nil once `stenel-ipc--active-proc' socket is open.")

(defvar stenel-ipc--handshake-done-p nil
  "Non-nil once `hello' / `hello_ack' verification has succeeded.")

(defvar stenel-ipc--idle-p nil
  "Non-nil while connection is held open in warm idle residency state.")

(defvar stenel-ipc--awaiting-first-response-p nil
  "Non-nil between waking from idle and receiving the first server frame.")

(defvar stenel-ipc--eof-retry-done-p nil
  "Non-nil once the single transparent in-flight EOF reconnect has been used.")

(defvar stenel-ipc--reconnect-timer nil
  "Active timer scheduling the next UDS reconnect attempt, or nil.")

(defvar stenel-ipc--hello-timer nil
  "Active timer bounding `hello' handshake response, or nil.")

(defvar stenel-ipc--pid-wait-timer nil
  "Active timer polling old Helper PID exit during handoff/upgrade, or nil.")

(defvar stenel-ipc--shutdown-fallback-timer nil
  "Active timer bounding wait for `shutdown_ack'/EOF before PID polling.")

(defvar stenel-ipc--reconnect-start-time nil
  "Timestamp (`float-time') when connection attempts began.")

(defvar stenel-ipc--reconnect-attempt 0
  "Number of reconnect attempts scheduled for the current connect cycle.")

(defvar stenel-ipc--pending-sock-path nil
  "Target socket path for the current connect cycle.")

(defvar stenel-ipc--pending-helper-app nil
  "Helper `.app' bundle path for the current connect cycle.")

(defvar stenel-ipc--expected-version nil
  "Expected Helper SemVer string for `hello' handshake verification.")

(defvar stenel-ipc--log-file nil
  "Optional `--log-file' path passed when launching Helper via `open -g -a'.")

(defvar stenel-ipc--launched-helper-p nil
  "Non-nil if `open -g -a' has been triggered during current connect cycle.")

(defvar stenel-ipc--skip-launch-p nil
  "Non-nil when Helper launching via `open -g -a' is suppressed.")

(defvar stenel-ipc--mismatch-retry-count 0
  "Number of version/path mismatch restarts attempted in current connect cycle.")

(defvar stenel-ipc--pending-hello-req-id nil
  "Active `hello' request ID awaiting `hello_ack', or nil.")

(defvar stenel-ipc--shutting-down-p nil
  "Non-nil while waiting for a Helper `shutdown' to complete.")

(defvar stenel-ipc--shutdown-continuation nil
  "Zero-arg callback invoked once Helper shutdown + PID exit completes.")

(defvar stenel-ipc--helper-pid nil
  "PID reported by the connected Helper in `hello_ack', or nil.")

(defvar stenel-ipc--helper-version nil
  "Version reported by the connected Helper in `hello_ack', or nil.")

(defvar stenel-ipc--helper-executable-path nil
  "Executable path reported by the connected Helper in `hello_ack', or nil.")

(defvar stenel-ipc--on-connected nil
  "Callback invoked with no arguments once UDS open + `hello' verify succeed.")

(defvar stenel-ipc--on-event nil
  "Callback invoked with parsed event plist for each incoming NDJSON line.")

(defvar stenel-ipc--on-disconnect nil
  "Callback invoked with reason string on unexpected disconnect or failure.")

(defvar stenel-ipc--req-seq 0
  "Monotonic request counter for `hello', `shutdown', and `list_audio_processes'.")

(defvar stenel-ipc--pending-process-reqs (make-hash-table :test #'equal)
  "Map from `req_id' string to plist (:timer :on-result :on-error).")

(defconst stenel-ipc--backoff-schedule '(0.1 0.2 0.5)
  "Reconnect retry intervals in seconds (100 ms -> 200 ms -> 500 ms).")

(defconst stenel-ipc--reconnect-timeout 3.0
  "Maximum total retry duration in seconds when waiting for Helper UDS.")

(defconst stenel-ipc--hello-timeout 3.0
  "Maximum seconds to wait for `hello_ack' after UDS open.")

(defconst stenel-ipc--pid-wait-interval 0.05
  "Polling interval in seconds (50 ms) when waiting for old Helper PID exit.")

(defconst stenel-ipc--pid-wait-timeout 2.0
  "Maximum seconds (2.0 s) to poll for old Helper PID exit and socket removal.")

(defconst stenel-ipc--rpc-timeout 3.0
  "Default timeout in seconds for `list_audio_processes' RPC.")

;;; Socket Path & Log Path Resolution (Strictly Runtime)

(defun stenel-ipc--resolve-darwin-temp-dir ()
  "Resolve and cache macOS private temp dir via `getconf DARWIN_USER_TEMP_DIR'."
  (or stenel-ipc--darwin-temp-dir
      (let* ((default-directory temporary-file-directory)
             (dir (string-trim (shell-command-to-string "getconf DARWIN_USER_TEMP_DIR"))))
        (when (string-empty-p dir)
          (error "stenel-ipc: getconf DARWIN_USER_TEMP_DIR 返回空目录"))
        (setq stenel-ipc--darwin-temp-dir (file-name-as-directory dir)))))

(defun stenel-ipc-socket-path ()
  "Return the validated `st-v1/s.sock' UDS path, asserting UTF-8 <= 103 bytes."
  (let* ((env-dir (let ((d (getenv "STENEL_IPC_SOCKET_DIR")))
                    (and (stringp d) (not (string-empty-p d)) d)))
         (path (cond
                (stenel-ipc--socket-path-override
                 stenel-ipc--socket-path-override)
                (env-dir
                 (concat (file-name-as-directory env-dir) "st-v1/s.sock"))
                (t
                 (concat (stenel-ipc--resolve-darwin-temp-dir)
                         "st-v1/s.sock"))))
         (byte-len (string-bytes (encode-coding-string path 'utf-8-unix))))
    (when (> byte-len 103)
      (error "stenel-ipc: UDS 路径 UTF-8 字节数超过 103 上限 (%d): %s"
             byte-len path))
    path))

(defun stenel-ipc--default-log-file ()
  "Return the runtime-resolved default Helper log file path.
Always the same hidden `.noindex' directory the Helper bundle lives in,
so `*-install*' logs, `stenel-doctor' output and the Helper's own
`--log-file' never drift apart."
  (let ((dir (expand-file-name "var/stenel.noindex" user-emacs-directory)))
    (ignore-errors (make-directory dir t))
    (expand-file-name "helper.log" dir)))

(defun stenel-ipc--next-req-id (prefix)
  "Generate a monotonic request ID with PREFIX."
  (format "%s-%d" prefix (cl-incf stenel-ipc--req-seq)))

;;; O(1) FIFO Queue Helpers

(defun stenel-ipc--queue-create ()
  "Create an empty O(1) FIFO queue represented as (HEAD . TAIL)."
  (cons nil nil))

(defsubst stenel-ipc--queue-push (queue item)
  "Append ITEM to tail of QUEUE in O(1) time."
  (let ((cell (list item)))
    (if (cdr queue)
        (setcdr (cdr queue) cell)
      (setcar queue cell))
    (setcdr queue cell)))

(defsubst stenel-ipc--queue-pop (queue)
  "Pop and return the head item of QUEUE, or nil if empty."
  (let ((head (car queue)))
    (when head
      (setcar queue (cdr head))
      (unless (car queue)
        (setcdr queue nil))
      (car head))))

;;; Timer & Pending RPC Helpers

(defun stenel-ipc--cancel-timer-var (sym)
  "Cancel timer stored in variable SYM and set SYM to nil."
  (let ((tm (symbol-value sym)))
    (when (timerp tm)
      (cancel-timer tm))
    (set sym nil)))

(defun stenel-ipc--cancel-all-timers ()
  "Cancel all internal IPC timers."
  (stenel-ipc--cancel-timer-var 'stenel-ipc--reconnect-timer)
  (stenel-ipc--cancel-timer-var 'stenel-ipc--hello-timer)
  (stenel-ipc--cancel-timer-var 'stenel-ipc--pid-wait-timer)
  (stenel-ipc--cancel-timer-var 'stenel-ipc--shutdown-fallback-timer))

(defun stenel-ipc--cancel-pending-process-reqs (&optional error-reason)
  "Cancel all pending `list_audio_processes' timers and clear table.
When ERROR-REASON is non-nil, invoke each request's error callback with it."
  (let ((entries nil))
    (maphash (lambda (_id entry) (push entry entries))
             stenel-ipc--pending-process-reqs)
    (clrhash stenel-ipc--pending-process-reqs)
    (dolist (entry (nreverse entries))
      (let ((timer (plist-get entry :timer))
            (on-err (plist-get entry :on-error)))
        (when (timerp timer)
          (cancel-timer timer))
        (when (and error-reason on-err)
          (funcall on-err error-reason))))))

(defun stenel-ipc--resolve-process-req (msg)
  "Resolve a matching pending `list_audio_processes' RPC for MSG, if any."
  (when (equal (plist-get msg :type) "audio_processes")
    (let* ((req-id (or (plist-get msg :req_id)
                       (plist-get msg :request_id)))
           (entry (and req-id
                       (gethash req-id stenel-ipc--pending-process-reqs))))
      ;; Fallback: if backend omitted req_id and exactly 1 request is pending, match it.
      (when (and (null entry)
                 (= (hash-table-count stenel-ipc--pending-process-reqs) 1))
        (maphash (lambda (k v)
                   (setq req-id k
                         entry v))
                 stenel-ipc--pending-process-reqs))
      (when entry
        (remhash req-id stenel-ipc--pending-process-reqs)
        (let ((timer (plist-get entry :timer))
              (on-result (plist-get entry :on-result)))
          (when (timerp timer)
            (cancel-timer timer))
          (when on-result
            (funcall on-result (plist-get msg :processes))))))))

;;; Process State & PID Polling Helpers

(defun stenel-ipc--init-proc-state (proc)
  "Attach FIFO `rx-queue', unibyte `rx-buffer', and `in-filter' to PROC."
  (let ((rx-buf (generate-new-buffer " *stenel-ipc-rx*")))
    (with-current-buffer rx-buf
      (set-buffer-multibyte nil)
      (buffer-disable-undo))
    (process-put proc 'rx-queue (stenel-ipc--queue-create))
    (process-put proc 'rx-buffer rx-buf)
    (process-put proc 'in-filter nil)))

(defun stenel-ipc--cleanup-proc (proc)
  "Silently kill PROC's `rx-buffer' and delete PROC without firing sentinel."
  (when proc
    (let ((rx-buf (process-get proc 'rx-buffer)))
      (process-put proc 'rx-buffer nil)
      (when (buffer-live-p rx-buf)
        (kill-buffer rx-buf)))
    (set-process-sentinel proc #'ignore)
    (set-process-filter proc #'ignore)
    (delete-process proc)))

(defun stenel-ipc--pid-alive-p (pid)
  "Return non-nil if OS process PID is still alive (`kill -0 PID' == 0)."
  (and (integerp pid)
       (> pid 0)
       (let ((default-directory temporary-file-directory))
         (eql 0 (call-process "kill" nil nil nil "-0" (number-to-string pid))))))

(defun stenel-ipc--wait-for-pid-exit (pid sock-path on-exited)
  "Poll asynchronously until PID exits and SOCK-PATH is gone, then ON-EXITED.
Uses 50 ms polling step capped at 2.0 s."
  (stenel-ipc--cancel-timer-var 'stenel-ipc--pid-wait-timer)
  (let ((deadline (+ (float-time) stenel-ipc--pid-wait-timeout)))
    (cl-labels
        ((check ()
           (setq stenel-ipc--pid-wait-timer nil)
           (let ((alive (stenel-ipc--pid-alive-p pid))
                 (sock-exists (and (stringp sock-path) (file-exists-p sock-path))))
             (if (or (and (not alive) (not sock-exists))
                     (>= (float-time) deadline))
                 (funcall on-exited)
               (setq stenel-ipc--pid-wait-timer
                     (run-at-time stenel-ipc--pid-wait-interval nil #'check))))))
      (check))))

;;; Handshake Verification & Mismatch Handoff

(defun stenel-ipc--send-raw (proc obj)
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

(defun stenel-ipc--executable-matches-app-p (helper-exe helper-app)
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

(defun stenel-ipc--begin-shutdown-handoff (reason on-done)
  "Send `shutdown' with REASON to active Helper, wait for exit, then call ON-DONE."
  (let ((proc stenel-ipc--active-proc)
        (old-pid stenel-ipc--helper-pid)
        (sock-path (or stenel-ipc--pending-sock-path
                       (ignore-errors (stenel-ipc-socket-path)))))
    (setq stenel-ipc--shutting-down-p t
          stenel-ipc--shutdown-continuation
          (lambda ()
            (setq stenel-ipc--shutting-down-p nil
                  stenel-ipc--shutdown-continuation nil)
            (stenel-ipc--cancel-timer-var 'stenel-ipc--shutdown-fallback-timer)
            (let ((cur stenel-ipc--active-proc))
              (setq stenel-ipc--active-proc nil
                    stenel-ipc--connected-p nil
                    stenel-ipc--handshake-done-p nil
                    stenel-ipc--idle-p nil
                    stenel-ipc--helper-pid nil)
              (when cur
                (stenel-ipc--cleanup-proc cur)))
            (stenel-ipc--wait-for-pid-exit old-pid sock-path on-done)))
    (if (and proc (eq (process-status proc) 'open))
        (progn
          (stenel-ipc--send-raw
           proc
           (list :type "shutdown"
                 :req_id (stenel-ipc--next-req-id "sd")
                 :reason (or reason "upgrade")))
          ;; Fallback timer in case old Helper exits without sending shutdown_ack.
          (stenel-ipc--cancel-timer-var 'stenel-ipc--shutdown-fallback-timer)
          (setq stenel-ipc--shutdown-fallback-timer
                (run-at-time
                 0.4 nil
                 (lambda ()
                   (setq stenel-ipc--shutdown-fallback-timer nil)
                   (when (and stenel-ipc--shutting-down-p
                              stenel-ipc--shutdown-continuation)
                     (funcall stenel-ipc--shutdown-continuation))))))
      (funcall stenel-ipc--shutdown-continuation))))

(defun stenel-ipc--send-hello (proc)
  "Send mandatory `hello' handshake frame over PROC and arm timeout."
  (let ((req-id (stenel-ipc--next-req-id "hello")))
    (setq stenel-ipc--pending-hello-req-id req-id
          stenel-ipc--handshake-done-p nil)
    (stenel-ipc--cancel-timer-var 'stenel-ipc--hello-timer)
    (setq stenel-ipc--hello-timer
          (run-at-time
           stenel-ipc--hello-timeout nil
           (lambda ()
             (setq stenel-ipc--hello-timer nil)
             (when (and (eq proc stenel-ipc--active-proc)
                        (not stenel-ipc--handshake-done-p))
               (let ((cb stenel-ipc--on-disconnect))
                 (stenel-ipc-disconnect)
                 (when cb
                   (funcall cb "Helper hello 握手超时")))))))
    (unless (stenel-ipc--send-raw
             proc
             (list :type "hello"
                   :req_id req-id
                   :client_version (or stenel-ipc--expected-version "0.1.0")))
      (stenel-ipc--cancel-timer-var 'stenel-ipc--hello-timer)
      (stenel-ipc--cleanup-proc proc)
      (setq stenel-ipc--active-proc nil
            stenel-ipc--connected-p nil)
      (stenel-ipc--schedule-reconnect))))

(defun stenel-ipc--handle-hello-ack (msg)
  "Verify Helper version and executable path from `hello_ack' plist MSG."
  (stenel-ipc--cancel-timer-var 'stenel-ipc--hello-timer)
  (setq stenel-ipc--pending-hello-req-id nil)
  (let* ((helper-ver (plist-get msg :helper_version))
         (helper-exe (plist-get msg :executable_path))
         (helper-pid (plist-get msg :pid))
         (expected-ver stenel-ipc--expected-version)
         (expected-app stenel-ipc--pending-helper-app)
         (ver-ok (or (null expected-ver) (equal helper-ver expected-ver)))
         (path-ok (stenel-ipc--executable-matches-app-p helper-exe expected-app)))
    (setq stenel-ipc--helper-pid helper-pid
          stenel-ipc--helper-version helper-ver
          stenel-ipc--helper-executable-path helper-exe)
    (if (and ver-ok path-ok)
        (progn
          (setq stenel-ipc--handshake-done-p t
                stenel-ipc--eof-retry-done-p nil
                stenel-ipc--awaiting-first-response-p nil)
          (when stenel-ipc--on-connected
            (funcall stenel-ipc--on-connected)))
      ;; Version or executable path mismatch.
      (if (< stenel-ipc--mismatch-retry-count 1)
          (progn
            (setq stenel-ipc--mismatch-retry-count
                  (1+ stenel-ipc--mismatch-retry-count))
            (message "stenel-ipc: 检测到旧版/异路径 Helper (ver=%s, exe=%s)，正在平滑重启..."
                     (or helper-ver "?") (or helper-exe "?"))
            (stenel-ipc--begin-shutdown-handoff
             "version_mismatch"
             (lambda ()
               (setq stenel-ipc--launched-helper-p nil
                     stenel-ipc--reconnect-start-time (float-time)
                     stenel-ipc--reconnect-attempt 0)
               (stenel-ipc--attempt-connect))))
        (let ((cb stenel-ipc--on-disconnect)
              (reason (format "Helper 版本或路径不匹配 (期望 ver=%s app=%s，实际 ver=%s exe=%s)"
                              (or expected-ver "?") (or expected-app "?")
                              (or helper-ver "?") (or helper-exe "?"))))
          (stenel-ipc-disconnect)
          (when cb
            (funcall cb reason)))))))

;;; Filter & Sentinel (Anti-bug#60088 Strict FIFO Byte Drain)

(defun stenel-ipc--filter (proc chunk)
  "Process incoming binary CHUNK from PROC in strict FIFO order.
Accumulates raw bytes in a hidden unibyte undo-disabled buffer so multi-byte
UTF-8 codepoints split across socket reads decode cleanly on `\\n' boundaries."
  (when (eq proc stenel-ipc--active-proc)
    (let ((queue (process-get proc 'rx-queue)))
      (when queue
        (stenel-ipc--queue-push queue chunk)
        (unless (process-get proc 'in-filter)
          (process-put proc 'in-filter t)
          (unwind-protect
              (let ((rx-buf (process-get proc 'rx-buffer)))
                (while (and (eq proc stenel-ipc--active-proc)
                            (buffer-live-p rx-buf)
                            (car queue))
                  (let ((next-chunk (stenel-ipc--queue-pop queue))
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
                      (when (and (eq proc stenel-ipc--active-proc)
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
                              (setq stenel-ipc--awaiting-first-response-p nil)
                              (cond
                               ((equal type "hello_ack")
                                (stenel-ipc--handle-hello-ack msg))
                               ((equal type "shutdown_ack")
                                (when (and stenel-ipc--shutting-down-p
                                           stenel-ipc--shutdown-continuation)
                                  (funcall stenel-ipc--shutdown-continuation)))
                               (t
                                (stenel-ipc--resolve-process-req msg)
                                (when stenel-ipc--on-event
                                  (funcall stenel-ipc--on-event msg)))))
                          (error
                           (message "stenel-ipc: NDJSON 解析/派发异常: %s"
                                    (error-message-string err)))))))))
            (process-put proc 'in-filter nil)))))))

(defun stenel-ipc--on-proc-open (proc)
  "Mark PROC socket open, stop reconnect timer, and initiate `hello' handshake."
  (stenel-ipc--cancel-timer-var 'stenel-ipc--reconnect-timer)
  (setq stenel-ipc--active-proc proc
        stenel-ipc--connected-p t
        stenel-ipc--awaiting-first-response-p t)
  (stenel-ipc--send-hello proc))

(defun stenel-ipc--transparent-eof-reconnect ()
  "Transparently relaunch and reconnect once after an in-flight idle-exit EOF."
  (setq stenel-ipc--eof-retry-done-p t
        stenel-ipc--launched-helper-p nil
        stenel-ipc--handshake-done-p nil
        stenel-ipc--awaiting-first-response-p nil
        stenel-ipc--reconnect-start-time (float-time)
        stenel-ipc--reconnect-attempt 0)
  (stenel-ipc--attempt-connect))

(defun stenel-ipc--sentinel (proc event)
  "Handle socket open, idle self-exit, and unexpected disconnects for PROC."
  (when (eq proc stenel-ipc--active-proc)
    (pcase (process-status proc)
      ('open
       (unless stenel-ipc--connected-p
         (stenel-ipc--on-proc-open proc)))
      ((or 'closed 'failed 'exit 'signal)
       (let ((was-connected stenel-ipc--connected-p)
             (was-handshake stenel-ipc--handshake-done-p)
             (was-idle stenel-ipc--idle-p)
             (was-shutting-down stenel-ipc--shutting-down-p)
             (was-awaiting-first stenel-ipc--awaiting-first-response-p)
             (reason (string-trim event)))
         (setq stenel-ipc--active-proc nil
               stenel-ipc--connected-p nil
               stenel-ipc--handshake-done-p nil
               stenel-ipc--helper-pid nil)
         (stenel-ipc--cancel-timer-var 'stenel-ipc--hello-timer)
         (stenel-ipc--cleanup-proc proc)
         (cond
          ;; Intentional shutdown handoff in progress.
          (was-shutting-down
           (when stenel-ipc--shutdown-continuation
             (funcall stenel-ipc--shutdown-continuation)))
          ;; Helper exited cleanly after 60 s idle residency window: silent cleanup.
          (was-idle
           (setq stenel-ipc--idle-p nil
                 stenel-ipc--awaiting-first-response-p nil)
           (stenel-ipc--cancel-pending-process-reqs nil))
          ;; Socket closed before connect completed -> normal backoff reconnect.
          ((not was-connected)
           (stenel-ipc--schedule-reconnect))
          ;; In-flight EOF during hello or first-packet wake race -> transparent 1x retry.
          ((and (or (not was-handshake) was-awaiting-first)
                (not stenel-ipc--eof-retry-done-p))
           (stenel-ipc--transparent-eof-reconnect))
          ;; Genuine unexpected disconnect during active session.
          (t
           (let ((cb stenel-ipc--on-disconnect))
             (stenel-ipc--cancel-all-timers)
             (stenel-ipc--cancel-pending-process-reqs reason)
             (when cb
               (funcall cb reason))))))))))

;;; Helper Launch & Bounded Reconnect State Machine

(defun stenel-ipc--launch-helper (helper-app &optional log-file)
  "Launch macOS Helper bundle HELPER-APP asynchronously via `open -g -a'.
Resolves `(file-truename HELPER-APP)' and passes only `--log-file <path>'.
NEVER passes API keys or secrets on CLI arguments."
  (let* ((read-process-output-max (max read-process-output-max 65536))
         (default-directory temporary-file-directory)
         (true-app (file-truename helper-app))
         (log-path (or log-file (stenel-ipc--default-log-file))))
    (make-process
     :name "stenel-helper-launch"
     :command (list "open" "-g" "-a" true-app "--args" "--log-file" log-path)
     :noquery t
     :connection-type 'pipe)))

(cl-defun stenel-ipc--schedule-reconnect ()
  "Schedule next UDS reconnect with 100->200->500 ms backoff up to 3 seconds."
  (stenel-ipc--cancel-timer-var 'stenel-ipc--reconnect-timer)
  (let ((elapsed (if stenel-ipc--reconnect-start-time
                     (- (float-time) stenel-ipc--reconnect-start-time)
                   0.0)))
    (if (>= elapsed stenel-ipc--reconnect-timeout)
        (let ((cb stenel-ipc--on-disconnect))
          (setq stenel-ipc--reconnect-start-time nil)
          (stenel-ipc--cancel-pending-process-reqs
           "连接 StenelHelper UDS 超时 (3s)")
          (when cb
            (funcall cb "连接 StenelHelper UDS 超时 (3s)")))
      ;; Launch Helper once on first connection failure unless suppressed.
      (when (and (not stenel-ipc--launched-helper-p)
                 (not stenel-ipc--skip-launch-p))
        (let ((app stenel-ipc--pending-helper-app))
          (if (and app (file-exists-p app))
              (progn
                (setq stenel-ipc--launched-helper-p t)
                (stenel-ipc--launch-helper app stenel-ipc--log-file))
            (let ((cb stenel-ipc--on-disconnect))
              (setq stenel-ipc--reconnect-start-time nil)
              (stenel-ipc--cancel-pending-process-reqs
               (format "未找到 Helper 应用包: %s" (or app "<nil>")))
              (when cb
                (funcall cb (format "未找到 Helper 应用包: %s" (or app "<nil>"))))
              (cl-return-from stenel-ipc--schedule-reconnect nil)))))
      (let* ((idx (min stenel-ipc--reconnect-attempt
                       (1- (length stenel-ipc--backoff-schedule))))
             (delay (min (nth idx stenel-ipc--backoff-schedule)
                         (max 0.01 (- stenel-ipc--reconnect-timeout elapsed)))))
        (setq stenel-ipc--reconnect-attempt (1+ stenel-ipc--reconnect-attempt)
              stenel-ipc--reconnect-timer
              (run-at-time delay nil #'stenel-ipc--attempt-connect))))))

(defun stenel-ipc--attempt-connect ()
  "Attempt a non-blocking UDS connection to the pending socket path."
  (setq stenel-ipc--reconnect-timer nil)
  (let* ((sock-path stenel-ipc--pending-sock-path)
         (read-process-output-max (max read-process-output-max 65536))
         (default-directory temporary-file-directory)
         (proc (make-network-process
                :name "stenel-ipc"
                :family 'local
                :service sock-path
                :nowait t
                :coding 'binary
                :noquery t
                :buffer nil
                :filter #'stenel-ipc--filter
                :sentinel #'stenel-ipc--sentinel)))
    (pcase (process-status proc)
      ('failed
       ;; Emacs 31.1 verified: :local + :nowait t returns 'failed synchronously
       ;; without firing :sentinel until `delete-process' is called.
       (set-process-sentinel proc #'ignore)
       (delete-process proc)
       (stenel-ipc--schedule-reconnect))
      ('open
       (stenel-ipc--init-proc-state proc)
       (stenel-ipc--on-proc-open proc))
      ('connect
       (stenel-ipc--init-proc-state proc)
       (setq stenel-ipc--active-proc proc
             stenel-ipc--connected-p nil
             stenel-ipc--handshake-done-p nil))
      (_
       (set-process-sentinel proc #'ignore)
       (delete-process proc)
       (stenel-ipc--schedule-reconnect)))))

;;; Public API

(defun stenel-ipc-connected-p ()
  "Return non-nil if the IPC UDS connection is open and `hello' verified."
  (and stenel-ipc--connected-p
       stenel-ipc--handshake-done-p
       stenel-ipc--active-proc
       (eq (process-status stenel-ipc--active-proc) 'open)))

(defun stenel-ipc-set-idle-p (flag)
  "Mark the active UDS connection as warm-idle (FLAG non-nil) or active (nil).
While idle, Helper's 60 s timeout EOF is cleaned up silently.  When leaving
idle for a new session, arms single-retry transparent EOF recovery."
  (setq stenel-ipc--idle-p (and flag t))
  (if flag
      (setq stenel-ipc--awaiting-first-response-p nil)
    (setq stenel-ipc--awaiting-first-response-p t
          stenel-ipc--eof-retry-done-p nil)))

(defun stenel-ipc-connect (helper-app expected-version on-connected on-event on-disconnect &optional skip-launch log-file)
  "Connect asynchronously to Helper UDS, launching HELPER-APP if needed.
Performs mandatory `hello' handshake verifying EXPECTED-VERSION and
HELPER-APP executable path before invoking ON-CONNECTED.
ON-EVENT is called with each decoded plist message.
ON-DISCONNECT is called with a reason string on failure or unexpected EOF.
When SKIP-LAUNCH is non-nil, do not invoke `open -g -a'.
Optional LOG-FILE overrides `--log-file' when launching Helper."
  (stenel-ipc-disconnect)
  (let ((sock-path (stenel-ipc-socket-path)))
    (setq stenel-ipc--pending-sock-path sock-path
          stenel-ipc--pending-helper-app helper-app
          stenel-ipc--expected-version expected-version
          stenel-ipc--log-file log-file
          stenel-ipc--launched-helper-p nil
          stenel-ipc--skip-launch-p skip-launch
          stenel-ipc--mismatch-retry-count 0
          stenel-ipc--eof-retry-done-p nil
          stenel-ipc--idle-p nil
          stenel-ipc--awaiting-first-response-p nil
          stenel-ipc--reconnect-start-time (float-time)
          stenel-ipc--reconnect-attempt 0
          stenel-ipc--on-connected on-connected
          stenel-ipc--on-event on-event
          stenel-ipc--on-disconnect on-disconnect)
    (stenel-ipc--attempt-connect)))

(defun stenel-ipc-send (obj)
  "Serialize OBJ as a single UTF-8 NDJSON line and send over active UDS.
Returns non-nil if sent, nil if not currently connected."
  (when (stenel-ipc-connected-p)
    (stenel-ipc--send-raw stenel-ipc--active-proc obj)))

(defun stenel-ipc-list-audio-processes (on-result &optional on-error timeout-secs)
  "Query active audio-producing processes over UDS asynchronously.
ON-RESULT is called with a list of process plists upon receiving
`audio_processes'.  ON-ERROR is called with a diagnostic string on timeout
or send failure.  TIMEOUT-SECS defaults to `stenel-ipc--rpc-timeout'."
  (if (not (stenel-ipc-connected-p))
      (when on-error
        (funcall on-error "未连接到 StenelHelper UDS"))
    (let* ((req-id (stenel-ipc--next-req-id "proc"))
           (timeout (or timeout-secs stenel-ipc--rpc-timeout))
           (timer (run-at-time
                   timeout nil
                   (lambda (id)
                     (let ((entry (gethash id stenel-ipc--pending-process-reqs)))
                       (when entry
                         (remhash id stenel-ipc--pending-process-reqs)
                         (let ((err-cb (plist-get entry :on-error)))
                           (when err-cb
                             (funcall err-cb "查询活跃音频进程超时"))))))
                   req-id)))
      (puthash req-id
               (list :timer timer :on-result on-result :on-error on-error)
               stenel-ipc--pending-process-reqs)
      (unless (stenel-ipc-send (list :type "list_audio_processes"
                                           :req_id req-id))
        (remhash req-id stenel-ipc--pending-process-reqs)
        (when (timerp timer)
          (cancel-timer timer))
        (when on-error
          (funcall on-error "发送 list_audio_processes 请求失败"))))))

(defun stenel-ipc-shutdown-and-wait (on-done &optional reason)
  "Gracefully shut down a running Helper and wait for PID exit before ON-DONE.
Used before replacing or rebuilding `StenelHelper.app'."
  (if (not (and stenel-ipc--active-proc
                (eq (process-status stenel-ipc--active-proc) 'open)))
      (progn
        (stenel-ipc-disconnect)
        (funcall on-done))
    (stenel-ipc--begin-shutdown-handoff
     (or reason "upgrade")
     (lambda ()
       (stenel-ipc-disconnect)
       (funcall on-done)))))

(defun stenel-ipc-disconnect ()
  "Intentionally close the UDS connection without triggering reconnects."
  (stenel-ipc--cancel-all-timers)
  (stenel-ipc--cancel-pending-process-reqs nil)
  (let ((proc stenel-ipc--active-proc))
    (setq stenel-ipc--active-proc nil
          stenel-ipc--connected-p nil
          stenel-ipc--handshake-done-p nil
          stenel-ipc--idle-p nil
          stenel-ipc--awaiting-first-response-p nil
          stenel-ipc--eof-retry-done-p nil
          stenel-ipc--reconnect-start-time nil
          stenel-ipc--reconnect-attempt 0
          stenel-ipc--pending-sock-path nil
          stenel-ipc--pending-helper-app nil
          stenel-ipc--expected-version nil
          stenel-ipc--log-file nil
          stenel-ipc--launched-helper-p nil
          stenel-ipc--skip-launch-p nil
          stenel-ipc--mismatch-retry-count 0
          stenel-ipc--pending-hello-req-id nil
          stenel-ipc--shutting-down-p nil
          stenel-ipc--shutdown-continuation nil
          stenel-ipc--helper-pid nil
          stenel-ipc--helper-version nil
          stenel-ipc--helper-executable-path nil
          stenel-ipc--on-connected nil
          stenel-ipc--on-event nil
          stenel-ipc--on-disconnect nil)
    (when proc
      ;; Clear sentinel before delete-process so "deleted\n" never triggers reconnect.
      (stenel-ipc--cleanup-proc proc))))

(provide 'stenel-ipc)
;;; stenel-ipc.el ends here
