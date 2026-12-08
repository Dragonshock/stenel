;;; emacs-speech-core.el --- Multi-mode session coordinator for emacs-speech -*- lexical-binding: t; -*-

;;; Commentary:
;; Central coordinator assembling `emacs-speech-ipc', `emacs-speech-buffer',
;; and `emacs-speech-install' (strict unidirectional DAG).
;; Responsibilities:
;; - Define the 3 model selection `defcustom's (under `emacs-speech' group
;;   owned by `emacs-speech-install').
;; - Maintain the explicit 7-state single-session mutex state machine:
;;     `idle' / `installing' / `connecting' / `picking-app' /
;;     `starting' / `recording' / `draining'.
;; - Provide unified `global-mode-string' status badges for both `meeting'
;;   and `voice' modes (including `OFFLINE', `FOLDED', `NARROWED', `CORR-OFF').
;; - Trigger non-blocking async installation automatically on first `start'
;;   when `(emacs-speech-install-ready-p)' is nil, resuming seamlessly once ready.
;; - Keep UDS connected in warm `idle' state after `stop_session' completes
;;   (matching Helper's 60 s warm-residency window) and disconnect cleanly on
;;   `kill-emacs-hook' so Helper exits immediately with 0 orphan processes.
;; - Register pre-upgrade guard on `emacs-speech-install-before-replace-hook'.

;;; Code:

(require 'cl-lib)
(require 'subr-x)
(require 'emacs-speech-ipc)
(require 'emacs-speech-buffer)
(require 'emacs-speech-install)

;;; Model Selection Customization (Belongs to `emacs-speech' Group)

(defcustom emacs-speech-asr-model "qwen-audio-3.0-asr-flash"
  "Cloud ASR model identifier forwarded to the Helper gateway."
  :type 'string
  :group 'emacs-speech)

(defcustom emacs-speech-meeting-correction-model nil
  "LLM model identifier for `meeting' mode sentence correction, or nil to disable."
  :type '(choice (const :tag "Disable LLM correction" nil)
                 (string :tag "Correction model ID"))
  :group 'emacs-speech)

(defcustom emacs-speech-voice-correction-model "deepseek-v4.1-flash-1017"
  "Video-domain LLM model for `voice' mode second-stage batch refinement.
Set to nil to run single-step cloud ASR refinement only."
  :type '(choice (const :tag "Disable LLM correction (cloud ASR only)" nil)
                 (string :tag "Correction model ID"))
  :group 'emacs-speech)

;;; 7-State Single-Session State Machine

(defvar emacs-speech--state 'idle
  "Current lifecycle state in the 7-state mutex machine.
One of: `idle', `installing', `connecting', `picking-app',
`starting', `recording', or `draining'.")

(defvar emacs-speech--active-mode nil
  "Active session mode (`meeting' or `voice'), or nil when idle.")

(defvar emacs-speech--session nil
  "Active `emacs-speech--session' locked on the target buffer, or nil.")

(defvar emacs-speech--session-id nil
  "Active session identifier string, or nil when idle.")

(defvar emacs-speech--session-seq 0
  "Monotonic session counter for generating unique session IDs.")

(defvar emacs-speech--current-target nil
  "Capture target plist for active or pending `voice' session.")

(defvar emacs-speech--pending-mode nil
  "Pending mode (`meeting' or `voice') while installing/connecting/picking.")

(defvar emacs-speech--pending-action nil
  "Pending action once connected: `start' or `pick-app'.")

(defvar emacs-speech--pending-target-marker nil
  "Marker capturing original target buffer and point before async setup.")

(defvar emacs-speech--tcc-tap "active"
  "Latest `meeting' Process Tap status: \"active\" or \"silent_zero_suspected\".")

(defvar emacs-speech--tap-state nil
  "Latest `voice' `tap_state' string or nil.
One of \"idle\", \"active\", \"waiting_for_target\", or
\"silent_zero_suspected\".")

(defvar emacs-speech--gtcrn-active nil
  "Non-nil when Helper reports GTCRN sidechain denoiser active in `voice' mode.")

(defvar emacs-speech--corrector-state nil
  "Latest Helper `corrector_state': \"ready\", \"degraded\", or \"disabled\".")

(defvar emacs-speech--offline-local-only nil
  "Non-nil when Helper is running in pure local offline Paraformer mode.")

(defvar emacs-speech--skip-helper-launch nil
  "Internal test hook: when non-nil, suppress `open -g -a' on IPC connect.")

(defvar emacs-speech--skip-install-check nil
  "Internal test hook: when non-nil, bypass `(emacs-speech-install-ready-p)'.")

;;; Mode-Line Indicator

(defun emacs-speech--mode-line-string ()
  "Return lightweight `global-mode-string' status badge, or \"\" when idle."
  (pcase emacs-speech--state
    ('idle "")
    ('installing " [SPEECH·INSTALL…]")
    ('connecting " [SPEECH·CONN…]")
    ('picking-app " [SUB·PICK…]")
    ('starting
     (if (eq emacs-speech--active-mode 'meeting)
         " [REC…]"
       " [SUB…]"))
    ('draining
     (if (eq emacs-speech--active-mode 'meeting)
         " [REC·STOP…]"
       " [SUB·STOP…]"))
    ('recording
     (let ((tags nil))
       (if (eq emacs-speech--active-mode 'meeting)
           (let ((base (cond
                        (emacs-speech--offline-local-only "REC·OFFLINE")
                        ((equal emacs-speech--tcc-tap "silent_zero_suspected") "REC·TAP?")
                        (t "REC·AEC"))))
             (when (and emacs-speech--offline-local-only
                        (equal emacs-speech--tcc-tap "silent_zero_suspected"))
               (push "TAP?" tags))
             (when (emacs-speech-buffer-anchor-folded-p emacs-speech--session)
               (push "FOLDED" tags))
             (when (emacs-speech-buffer-anchor-narrowed-p emacs-speech--session)
               (push "NARROWED" tags))
             (when (and (not emacs-speech--offline-local-only)
                        (or (null emacs-speech-meeting-correction-model)
                            (equal emacs-speech--corrector-state "disabled")
                            (equal emacs-speech--corrector-state "degraded")))
               (push "CORR-OFF" tags))
             (format " [%s]" (mapconcat #'identity (cons base (nreverse tags)) "·")))
         ;; `voice' mode badge.
         (when emacs-speech--offline-local-only
           (push "OFFLINE" tags))
         (cond
          ((equal emacs-speech--tap-state "silent_zero_suspected")
           (push "SILENT?" tags))
          ((equal emacs-speech--tap-state "waiting_for_target")
           (push "WAIT" tags)))
         (when (emacs-speech-buffer-anchor-folded-p emacs-speech--session)
           (push "FOLDED" tags))
         (when (emacs-speech-buffer-anchor-narrowed-p emacs-speech--session)
           (push "NARROWED" tags))
         (when (and (not emacs-speech--offline-local-only)
                    (or (null emacs-speech-voice-correction-model)
                        (equal emacs-speech--corrector-state "disabled")
                        (equal emacs-speech--corrector-state "degraded")))
           (push "CORR-OFF" tags))
         (format " [%s]" (mapconcat #'identity (cons "SUB" (nreverse tags)) "·")))))
    (_ "")))

(defconst emacs-speech--mode-line-entry
  '(:eval (emacs-speech--mode-line-string))
  "Mode-line entry installed in `global-mode-string'.")

(defun emacs-speech--ensure-mode-line ()
  "Ensure the speech status entry is installed in `global-mode-string'."
  (unless (boundp 'global-mode-string)
    (setq global-mode-string nil))
  (unless (member emacs-speech--mode-line-entry global-mode-string)
    (setq global-mode-string
          (append global-mode-string (list emacs-speech--mode-line-entry)))))

(defun emacs-speech--refresh-mode-line ()
  "Force mode-line update across windows."
  (force-mode-line-update t))

;;; Internal Helpers

(defsubst emacs-speech-core--json-true-p (val)
  "Return non-nil when JSON decoded VAL represents boolean true."
  (and val (not (eq val :false))))

(defun emacs-speech-core--assert-darwin ()
  "Signal `user-error' on non-macOS platforms."
  (unless (eq system-type 'darwin)
    (user-error "emacs-speech 仅支持 macOS (Apple Silicon)")))

(defun emacs-speech-core--next-session-id (mode)
  "Generate a deterministic unique session ID for MODE."
  (format "es-%s-%s-%d"
          (if (eq mode 'meeting) "mtg" "voi")
          (format-time-string "%Y%m%d-%H%M%S")
          (cl-incf emacs-speech--session-seq)))

(defun emacs-speech-core--clear-pending-target-marker ()
  "Release `emacs-speech--pending-target-marker' if present."
  (when (markerp emacs-speech--pending-target-marker)
    (set-marker emacs-speech--pending-target-marker nil))
  (setq emacs-speech--pending-target-marker nil))

(defun emacs-speech-core--teardown-session ()
  "Destroy active buffer session state and reset coordinator to `idle'."
  (let ((sess emacs-speech--session))
    (setq emacs-speech--session nil
          emacs-speech--state 'idle
          emacs-speech--active-mode nil
          emacs-speech--session-id nil
          emacs-speech--pending-mode nil
          emacs-speech--pending-action nil
          emacs-speech--tcc-tap "active"
          emacs-speech--tap-state nil
          emacs-speech--gtcrn-active nil
          emacs-speech--corrector-state nil
          emacs-speech--offline-local-only nil)
    (emacs-speech-core--clear-pending-target-marker)
    (when sess
      (emacs-speech-buffer-destroy-session sess))
    (emacs-speech--refresh-mode-line)))

(defun emacs-speech-core--correction-model-for-mode (mode)
  "Return the configured correction model for MODE (`meeting' or `voice')."
  (if (eq mode 'meeting)
      emacs-speech-meeting-correction-model
    emacs-speech-voice-correction-model))

(defun emacs-speech-core--build-start-session-cmd (session-id mode initial-context capture-target)
  "Construct the `start_session' NDJSON command plist for MODE.
Forwards `models_dir' and `credentials_path' (never secret literals)."
  (let* ((corr-model (emacs-speech-core--correction-model-for-mode mode))
         (base (list :type "start_session"
                     :session_id session-id
                     :mode (if (eq mode 'meeting) "meeting" "voice")
                     :asr (list :model emacs-speech-asr-model)
                     :corrector (list :model corr-model)
                     :models_dir (emacs-speech-models-dir-path)
                     :credentials_path (emacs-speech-credentials-file-path))))
    (if (eq mode 'meeting)
        (append base (list :initial_context (or initial-context [])))
      (append base (list :target (or capture-target '(:mode "global_exclude_self")))))))

(defun emacs-speech-core--send-start-for-active-session ()
  "Send `start_session' command for the currently locked `emacs-speech--session'."
  (when (and emacs-speech--session emacs-speech--session-id)
    (let* ((mode emacs-speech--active-mode)
           (initial-ctx (when (eq mode 'meeting)
                          (emacs-speech-buffer-extract-initial-context
                           emacs-speech--session)))
           (cmd (emacs-speech-core--build-start-session-cmd
                 emacs-speech--session-id
                 mode
                 initial-ctx
                 emacs-speech--current-target)))
      (emacs-speech-ipc-send cmd))))

(defun emacs-speech-core--begin-session (target-buf target-pos mode capture-target)
  "Lock TARGET-BUF at TARGET-POS for MODE and transmit `start_session'.
Assumes UDS IPC is connected and `hello' verified."
  (let* ((sid (emacs-speech-core--next-session-id mode))
         (sess (emacs-speech-buffer-create-session
                sid
                :mode mode
                :target-buffer target-buf
                :target-pos target-pos
                :on-status-change #'emacs-speech--refresh-mode-line
                :on-context-snapshot
                (when (eq mode 'meeting)
                  (lambda (entries-vec)
                    (when (and emacs-speech--session
                               (equal (emacs-speech--session-session-id
                                       emacs-speech--session)
                                      sid))
                      (emacs-speech-ipc-send
                       (list :type "context_snapshot"
                             :session_id sid
                             :entries entries-vec)))))
                :on-buffer-killed
                (lambda ()
                  (when (and emacs-speech--session
                             (equal (emacs-speech--session-session-id
                                     emacs-speech--session)
                                    sid))
                    (ignore-errors
                      (emacs-speech-ipc-send
                       (list :type "stop_session"
                             :session_id sid
                             :drain_corrections :false)))
                    (emacs-speech-ipc-set-idle-p t)
                    (setq emacs-speech--session nil
                          emacs-speech--state 'idle
                          emacs-speech--active-mode nil
                          emacs-speech--session-id nil
                          emacs-speech--pending-mode nil
                          emacs-speech--pending-action nil
                          emacs-speech--tcc-tap "active"
                          emacs-speech--tap-state nil
                          emacs-speech--gtcrn-active nil
                          emacs-speech--corrector-state nil
                          emacs-speech--offline-local-only nil)
                    (emacs-speech-core--clear-pending-target-marker)
                    (emacs-speech--refresh-mode-line)
                    (message "emacs-speech: 目标 buffer 已关闭，转写会话已自动停止")))))
         (corr-model (emacs-speech-core--correction-model-for-mode mode)))
    (setq emacs-speech--session sess
          emacs-speech--session-id sid
          emacs-speech--active-mode mode
          emacs-speech--state 'starting
          emacs-speech--current-target capture-target
          emacs-speech--tcc-tap "active"
          emacs-speech--tap-state nil
          emacs-speech--gtcrn-active nil
          emacs-speech--offline-local-only nil
          emacs-speech--corrector-state (if corr-model "ready" "disabled"))
    (emacs-speech--ensure-mode-line)
    (emacs-speech--refresh-mode-line)
    (unless (emacs-speech-core--send-start-for-active-session)
      (emacs-speech-core--teardown-session)
      (message "emacs-speech: 发送 start_session 失败，IPC 未连接"))))

;;; Active Audio Process Selection (`voice' start-for-app)

(defun emacs-speech-core--format-process-candidate (proc)
  "Format process plist PROC as a `completing-read' candidate string."
  (let* ((name (or (plist-get proc :name) "Unknown"))
         (bid (plist-get proc :bundle_id))
         (pid (plist-get proc :pid))
         (exec (plist-get proc :executable))
         (detail (cond
                  ((and (stringp bid) (not (string-empty-p bid)))
                   (format "%s · PID %s" bid (or pid "?")))
                  ((and (stringp exec) (not (string-empty-p exec)))
                   (format "%s · PID %s" exec (or pid "?")))
                  (t
                   (format "PID %s" (or pid "?"))))))
    (format "%s [%s]" name detail)))

(defun emacs-speech-core--process-to-capture-target (proc)
  "Convert chosen process plist PROC into a protocol `target' plist."
  (let ((bid (plist-get proc :bundle_id))
        (pid (plist-get proc :pid)))
    (if (and (stringp bid) (not (string-empty-p bid)))
        (list :mode "bundle_ids" :bundle_ids (vector bid))
      (list :mode "pids" :pids (vector pid)))))

(defun emacs-speech-core--prompt-and-start-for-processes (processes)
  "Prompt via `completing-read' over PROCESSES and start whitelist capture.
Uses the original target buffer and cursor position captured before
`completing-read' was opened."
  (if (not (eq emacs-speech--state 'picking-app))
      (emacs-speech-core--clear-pending-target-marker)
    (if (null processes)
        (progn
          (emacs-speech-core--teardown-session)
          (emacs-speech-ipc-set-idle-p t)
          (message "emacs-speech: 当前未检测到活跃发声进程，请先点击播放，或改用 M-x emacs-voice-start 全局捕获"))
      (let* ((table (mapcar (lambda (proc)
                              (cons (emacs-speech-core--format-process-candidate proc) proc))
                            processes))
             (choice (condition-case nil
                         (completing-read "选择要捕获字幕的视频播放器/浏览器: "
                                          (mapcar #'car table)
                                          nil t)
                       (quit nil)))
             (mk emacs-speech--pending-target-marker))
        (setq emacs-speech--pending-target-marker nil)
        (unwind-protect
            (cond
             ((or (null choice) (string-empty-p choice))
              (emacs-speech-core--teardown-session)
              (emacs-speech-ipc-set-idle-p t)
              (message "emacs-speech: 已取消选择捕获目标"))
             ((not (and (markerp mk) (buffer-live-p (marker-buffer mk))))
              (emacs-speech-core--teardown-session)
              (emacs-speech-ipc-set-idle-p t)
              (message "emacs-speech: 原始目标 buffer 已关闭，已取消启动"))
             (t
              (let* ((target-buf (marker-buffer mk))
                     (target-pos (marker-position mk))
                     (proc (cdr (assoc choice table)))
                     (target (emacs-speech-core--process-to-capture-target proc))
                     (started nil))
                (unwind-protect
                    (progn
                      (emacs-speech-core--begin-session target-buf target-pos 'voice target)
                      (setq started t))
                  (unless started
                    (emacs-speech-core--teardown-session)
                    (emacs-speech-ipc-set-idle-p t))))))
          (when (markerp mk)
            (set-marker mk nil)))))))

(defun emacs-speech-core--query-processes-and-start ()
  "Transition to `picking-app', send `list_audio_processes', and prompt user."
  (setq emacs-speech--state 'picking-app)
  (emacs-speech--ensure-mode-line)
  (emacs-speech--refresh-mode-line)
  (emacs-speech-ipc-list-audio-processes
   #'emacs-speech-core--prompt-and-start-for-processes
   (lambda (err)
     (when (eq emacs-speech--state 'picking-app)
       (emacs-speech-core--teardown-session)
       (emacs-speech-ipc-set-idle-p t)
       (message "emacs-speech: 获取活跃音频进程失败: %s" err)))))

;;; Connection & Event Dispatch

(defun emacs-speech-core--on-connected ()
  "Execute pending action once UDS is open and `hello' handshake succeeded."
  (cond
   ;; Transparent in-flight EOF reconnect while already locked in `starting'.
   ((and emacs-speech--session
         emacs-speech--session-id
         (eq emacs-speech--state 'starting))
    (unless (emacs-speech-core--send-start-for-active-session)
      (emacs-speech-core--teardown-session)
      (message "emacs-speech: 重连后发送 start_session 失败")))
   ((eq emacs-speech--pending-action 'pick-app)
    (setq emacs-speech--pending-action nil)
    (emacs-speech-core--query-processes-and-start))
   ((eq emacs-speech--pending-action 'start)
    (let ((mode emacs-speech--pending-mode)
          (target emacs-speech--current-target)
          (mk emacs-speech--pending-target-marker))
      (setq emacs-speech--pending-action nil
            emacs-speech--pending-mode nil
            emacs-speech--pending-target-marker nil)
      (unwind-protect
          (if (not (and (markerp mk) (buffer-live-p (marker-buffer mk))))
              (progn
                (emacs-speech-core--teardown-session)
                (emacs-speech-ipc-set-idle-p t)
                (message "emacs-speech: 原始目标 buffer 已关闭，已取消启动"))
            (emacs-speech-core--begin-session
             (marker-buffer mk) (marker-position mk) mode target))
        (when (markerp mk)
          (set-marker mk nil)))))))

(defun emacs-speech-core--proceed-after-ready ()
  "Connect to Helper (or reuse warm idle UDS) and continue pending action."
  (let ((ok nil))
    (unwind-protect
        (progn
          (if (emacs-speech-ipc-connected-p)
              (progn
                (emacs-speech-ipc-set-idle-p nil)
                (emacs-speech-core--on-connected))
            (setq emacs-speech--state 'connecting)
            (emacs-speech--ensure-mode-line)
            (emacs-speech--refresh-mode-line)
            (emacs-speech-ipc-connect
             (emacs-speech-helper-app-path)
             emacs-speech-helper-version
             #'emacs-speech-core--on-connected
             #'emacs-speech-core--handle-event
             #'emacs-speech-core--on-disconnect
             emacs-speech--skip-helper-launch))
          (setq ok t))
      (unless ok
        (emacs-speech-core--teardown-session)))))

(defun emacs-speech-core--handle-status (msg)
  "Handle Helper `status' event plist MSG with monotonic `draining' guard."
  (let ((sess emacs-speech--session)
        (sid (plist-get msg :session_id))
        (state-str (plist-get msg :state))
        (tcc-tap (plist-get msg :tcc_tap))
        (tap-state (plist-get msg :tap_state))
        (gtcrn (plist-get msg :gtcrn_active))
        (corr-state (plist-get msg :corrector_state))
        (offline (plist-get msg :offline_local_only)))
    (when (and sess
               (or (null sid)
                   (equal sid (emacs-speech--session-session-id sess))))
      (when (stringp tcc-tap)
        (setq emacs-speech--tcc-tap tcc-tap))
      (when (stringp tap-state)
        (setq emacs-speech--tap-state tap-state))
      (when (plist-member msg :gtcrn_active)
        (setq emacs-speech--gtcrn-active (emacs-speech-core--json-true-p gtcrn)))
      (when (stringp corr-state)
        (setq emacs-speech--corrector-state corr-state))
      (when (plist-member msg :offline_local_only)
        (setq emacs-speech--offline-local-only
              (emacs-speech-core--json-true-p offline)))
      (pcase state-str
        ("starting"
         ;; Monotonic guard: never regress from `recording' or `draining'.
         (unless (memq emacs-speech--state '(recording draining))
           (setq emacs-speech--state 'starting)))
        ("recording"
         ;; Monotonic guard: late `recording' status must never overwrite `draining'.
         (unless (eq emacs-speech--state 'draining)
           (setq emacs-speech--state 'recording)))
        ("draining"
         (setq emacs-speech--state 'draining))
        ((or "stopped" "idle")
         ;; Keep UDS connection warm in `idle' state for 60 s residency reuse.
         (emacs-speech-core--teardown-session)
         (emacs-speech-ipc-set-idle-p t)))
      (emacs-speech--refresh-mode-line))))

(defun emacs-speech-core--handle-error (msg)
  "Handle Helper `error' event plist MSG."
  (let ((sess emacs-speech--session)
        (sid (plist-get msg :session_id))
        (code (or (plist-get msg :code) "internal_error"))
        (text (or (plist-get msg :message) "未知错误"))
        (fatal (emacs-speech-core--json-true-p (plist-get msg :fatal))))
    (when (or (null sid)
              (null emacs-speech--session-id)
              (equal sid emacs-speech--session-id))
      (cond
       ((equal code "offline_degraded")
        (setq emacs-speech--offline-local-only t
              emacs-speech--corrector-state "disabled"))
       ((member code '("tap_silent_zero" "tcc_tap_silent_zero"))
        (setq emacs-speech--tcc-tap "silent_zero_suspected"
              emacs-speech--tap-state "silent_zero_suspected"))
       ((equal code "tap_target_exited")
        (setq emacs-speech--tap-state "waiting_for_target"))
       ((string-prefix-p "corrector_" code)
        (setq emacs-speech--corrector-state "degraded")))
      (if fatal
          (progn
            (when sess
              (ignore-errors
                (emacs-speech-ipc-send
                 (list :type "stop_session"
                       :session_id (emacs-speech--session-session-id sess)
                       :drain_corrections :false))))
            (emacs-speech-core--teardown-session)
            (emacs-speech-ipc-disconnect)
            (message "emacs-speech [%s] 致命错误: %s%s"
                     code text
                     (if (equal code "models_missing")
                         "（可运行 M-x emacs-speech-install 自动补全模型）"
                       "")))
        (emacs-speech--refresh-mode-line)
        (message "emacs-speech [%s]: %s" code text)))))

(defun emacs-speech-core--handle-event (msg)
  "Dispatch decoded NDJSON event plist MSG from Helper."
  (let ((sess emacs-speech--session)
        (type (plist-get msg :type))
        (sid (plist-get msg :session_id)))
    (pcase type
      ("status"
       (emacs-speech-core--handle-status msg))
      ("interim"
       (when (and sess
                  (memq emacs-speech--state '(starting recording draining))
                  (or (null sid)
                      (equal sid (emacs-speech--session-session-id sess))))
         (emacs-speech-buffer-handle-interim
          sess
          (or (plist-get msg :segment_id) "")
          (or (plist-get msg :text) ""))))
      ("utterance_final"
       (when (and sess
                  (memq emacs-speech--state '(starting recording draining))
                  (or (null sid)
                      (equal sid (emacs-speech--session-session-id sess))))
         (emacs-speech-buffer-handle-final
          sess
          (or (plist-get msg :segment_id) "")
          (or (plist-get msg :revision) 100)
          (or (plist-get msg :text) "")
          (plist-get msg :will_correct))))
      ("correction"
       (when (and sess
                  (or (null sid)
                      (equal sid (emacs-speech--session-session-id sess))))
         (let ((expect-llm (and (eq emacs-speech--active-mode 'voice)
                                (not (null emacs-speech-voice-correction-model))
                                (not emacs-speech--offline-local-only))))
           (emacs-speech-buffer-handle-correction
            sess
            (or (plist-get msg :segment_id) "")
            (or (plist-get msg :revision) 101)
            (or (plist-get msg :base_text) "")
            (or (plist-get msg :corrected_text) "")
            (plist-get msg :changed)
            (or (emacs-speech-core--json-true-p (plist-get msg :drop))
                (emacs-speech-core--json-true-p (plist-get msg :discard)))
            expect-llm))))
      ("error"
       (emacs-speech-core--handle-error msg))
      ("audio_processes"
       ;; Handled directly by `emacs-speech-ipc-list-audio-processes'.
       nil))))

(defun emacs-speech-core--on-disconnect (reason)
  "Handle unexpected UDS disconnect or connect timeout with REASON."
  (let ((was-active (not (eq emacs-speech--state 'idle))))
    (emacs-speech-core--teardown-session)
    (when (or was-active reason)
      (message "emacs-speech: 与 Helper 断开连接 (%s)" (or reason "closed")))))

;;; Entry Points Used by `emacs-voice.el' & `emacs-meeting.el'

(defun emacs-speech-core--start-entry (mode action &optional capture-target)
  "Validate platform, mutex, and target buffer; auto-install if needed, then run."
  (emacs-speech-core--assert-darwin)
  (unless (eq emacs-speech--state 'idle)
    (user-error "emacs-speech: 当前处于 %s 状态%s，请先等待完成或停止当前会话"
                emacs-speech--state
                (if emacs-speech--active-mode
                    (format " (%s)" emacs-speech--active-mode)
                  "")))
  (let ((orig-buf (current-buffer)))
    (emacs-speech-buffer-validate-target orig-buf)
    (emacs-speech-core--clear-pending-target-marker)
    (setq emacs-speech--pending-target-marker (copy-marker (point) t)
          emacs-speech--pending-mode mode
          emacs-speech--pending-action action
          emacs-speech--current-target capture-target))
  (if (or emacs-speech--skip-install-check
          (emacs-speech-install-ready-p))
      (emacs-speech-core--proceed-after-ready)
    ;; First-time or outdated Helper/models: async non-blocking install then resume.
    (setq emacs-speech--state 'installing)
    (emacs-speech--ensure-mode-line)
    (emacs-speech--refresh-mode-line)
    (message "emacs-speech: 检测到 Helper 或模型未就绪，正在后台异步安装（详见 *emacs-speech-install*），完成后将自动继续...")
    (condition-case err
        (emacs-speech-install
         (lambda (ok msg)
           (when (eq emacs-speech--state 'installing)
             (if (not ok)
                 (progn
                   (emacs-speech-core--teardown-session)
                   (message "emacs-speech: 自动安装失败，已取消启动 (%s)" msg))
               (if (not (and (markerp emacs-speech--pending-target-marker)
                             (buffer-live-p (marker-buffer emacs-speech--pending-target-marker))))
                   (progn
                     (emacs-speech-core--teardown-session)
                     (message "emacs-speech: 安装已完成，但原目标 buffer 已关闭"))
                 (emacs-speech-core--proceed-after-ready))))))
      (error
       (emacs-speech-core--teardown-session)
       (signal (car err) (cdr err))))))

(defun emacs-speech-core-start (mode)
  "Start a live transcription session in MODE (`meeting' or `voice')."
  (emacs-speech-core--start-entry
   mode
   'start
   (when (eq mode 'voice) '(:mode "global_exclude_self"))))

(defun emacs-speech-core-start-for-app ()
  "Query active audio processes and start `voice' whitelist capture."
  (emacs-speech-core--start-entry 'voice 'pick-app nil))

(defun emacs-speech-core-stop (&optional expected-mode)
  "Stop the active session (or cancel pending startup).
When EXPECTED-MODE is non-nil and the other mode is active, signals
`user-error'.  First call during `recording' requests graceful draining
\(`drain_corrections: true'); a second call while `draining' forces an
immediate stop (`drain_corrections: false')."
  (emacs-speech-core--assert-darwin)
  (let ((owner-mode (or emacs-speech--active-mode emacs-speech--pending-mode)))
    (when (and expected-mode
               (not (eq emacs-speech--state 'idle))
               owner-mode
               (not (eq owner-mode expected-mode)))
      (user-error "emacs-speech: 当前运行的是 %s 会话，请使用 M-x emacs-%s-stop 停止"
                  owner-mode owner-mode)))
  (pcase emacs-speech--state
    ('idle
     (emacs-speech-core--clear-pending-target-marker)
     (emacs-speech--refresh-mode-line)
     (message "emacs-speech: 当前无活动会话"))
    ('installing
     (emacs-speech-core--teardown-session)
     (message "emacs-speech: 已取消安装完成后的自动启动（后台安装任务将继续完成）"))
    ((or 'connecting 'picking-app)
     (if (emacs-speech-ipc-connected-p)
         (emacs-speech-ipc-set-idle-p t)
       (emacs-speech-ipc-disconnect))
     (emacs-speech-core--teardown-session)
     (message "emacs-speech: 已取消启动"))
    ('draining
     (let ((sid emacs-speech--session-id))
       (when (and sid (emacs-speech-ipc-connected-p))
         (ignore-errors
           (emacs-speech-ipc-send
            (list :type "stop_session"
                  :session_id sid
                  :drain_corrections :false))))
       (emacs-speech-core--teardown-session)
       (emacs-speech-ipc-set-idle-p t)
       (message "emacs-speech: 已立即强制停止会话")))
    ((or 'starting 'recording)
     (let ((sid emacs-speech--session-id)
           (mode emacs-speech--active-mode))
       (if (and sid (emacs-speech-ipc-connected-p))
           (progn
             (setq emacs-speech--state 'draining)
             (emacs-speech--refresh-mode-line)
             (emacs-speech-ipc-send
              (list :type "stop_session"
                    :session_id sid
                    :drain_corrections t))
             (message "emacs-speech: 硬件已停采，正在排空尾部精修（再次调用 M-x emacs-%s-stop 可立即强停）"
                      (if (eq mode 'meeting) "meeting" "voice")))
         (emacs-speech-ipc-disconnect)
         (emacs-speech-core--teardown-session)
         (message "emacs-speech: 已取消启动"))))))

(defun emacs-speech-core-toggle (mode)
  "Toggle live transcription for MODE (`meeting' or `voice')."
  (emacs-speech-core--assert-darwin)
  (if (eq emacs-speech--state 'idle)
      (emacs-speech-core-start mode)
    (let ((owner-mode (or emacs-speech--active-mode emacs-speech--pending-mode)))
      (if (and owner-mode (not (eq owner-mode mode)))
          (user-error "emacs-speech: 当前运行的是 %s 会话，请先使用 M-x emacs-%s-stop 停止"
                      owner-mode owner-mode)
        (emacs-speech-core-stop mode)))))

;;; Pre-Upgrade Hook & Emacs Exit Cleanup

(defun emacs-speech-core--before-replace (on-ready)
  "Pre-replace hook: refuse upgrade during active sessions; stop idle Helper."
  (when (memq emacs-speech--state '(connecting picking-app starting recording draining))
    (user-error "emacs-speech: 当前处于 %s 状态，请先停止当前会话再安装或升级 Helper"
                emacs-speech--state))
  (if (emacs-speech-ipc-connected-p)
      (emacs-speech-ipc-shutdown-and-wait on-ready "upgrade")
    (funcall on-ready)))

(add-hook 'emacs-speech-install-before-replace-hook #'emacs-speech-core--before-replace)

(defun emacs-speech-core--on-kill-emacs ()
  "Abort any active session and close UDS socket so Helper exits immediately."
  (when (and emacs-speech--session (emacs-speech-ipc-connected-p))
    (let ((sid (emacs-speech--session-session-id emacs-speech--session)))
      (ignore-errors
        (emacs-speech-ipc-send
         (list :type "stop_session"
               :session_id sid
               :drain_corrections :false)))))
  (ignore-errors (emacs-speech-ipc-disconnect))
  (emacs-speech-core--teardown-session))

(add-hook 'kill-emacs-hook #'emacs-speech-core--on-kill-emacs)

(provide 'emacs-speech-core)
;;; emacs-speech-core.el ends here
