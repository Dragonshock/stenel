;;; stenel-core.el --- Session coordinator for stenel (mic & audio modes) -*- lexical-binding: t; -*-

;;; Commentary:
;; Central coordinator assembling `stenel-ipc', `stenel-buffer',
;; and `stenel-install' (strict unidirectional DAG).
;; Responsibilities:
;; - Define the 10 user-facing `defcustom's (under `stenel' group owned by
;;   `stenel-install'): ASR model, ASR backend (`auto' / `mlx' / `cloud'),
;;   local MLX model, per-mode ASR language (Mandarin-first `mic'), shared
;;   hotwords file + inline hotwords, mic correction model, audio correction
;;   model, and the default mode used by `stenel-toggle'.
;; - Maintain the explicit 7-state single-session mutex state machine:
;;     `idle' / `installing' / `connecting' / `picking-app' /
;;     `starting' / `recording' / `draining'.
;; - Provide unified `global-mode-string' status badges for both `mic'
;;   and `audio' modes (including `MLX', `OFFLINE', `ASR-OFF', `TAP?',
;;   `FOLDED', `NARROWED', `CORR-OFF').
;; - Trigger non-blocking async installation automatically on first `start'
;;   when `(stenel-install-ready-p)' is nil, resuming seamlessly once ready.
;; - Keep UDS connected in warm `idle' state after `stop_session' completes
;;   (matching Helper's 60 s warm-residency window) and disconnect cleanly on
;;   `kill-emacs-hook' so Helper exits immediately with 0 orphan processes.
;; - Register pre-upgrade guard on `stenel-install-before-replace-hook'.

;;; Code:

(require 'cl-lib)
(require 'subr-x)
(require 'stenel-ipc)
(require 'stenel-buffer)
(require 'stenel-install)

;;; Model Selection Customization (Belongs to `stenel' Group)

(defcustom stenel-asr-model "qwen-audio-3.0-asr-flash"
  "Cloud ASR model identifier forwarded to the Helper gateway."
  :type 'string
  :group 'stenel)

(defcustom stenel-asr-backend 'auto
  "ASR backend requested from the Helper for both `mic' and `audio' modes.
`auto' prefers the local MLX Metal GPU runtime when installed and falls back
to the cloud HTTP gateway (then to pure local Paraformer) transparently;
`mlx' forces the local Apple Silicon Metal GPU `Qwen3-ASR' sidecar (a
non-fatal `mlx_unavailable' hint is surfaced when it cannot start);
`cloud' keeps the original cloud gateway behaviour."
  :type '(choice (const :tag "Auto (prefer local MLX, fallback cloud)" auto)
                 (const :tag "Local MLX Metal GPU" mlx)
                 (const :tag "Cloud HTTP gateway" cloud))
  :group 'stenel)

(defcustom stenel-mlx-asr-model "mlx-community/Qwen3-ASR-1.7B-8bit"
  "Local MLX ASR model repo or path used by the managed MLX sidecar.
Defaults to the near-lossless 8-bit `Qwen3-ASR-1.7B' quantisation; any
`mlx-community' repo (for example the 4-bit or 0.6B variants) also works."
  :type 'string
  :group 'stenel)

(defcustom stenel-mic-asr-language "zh"
  "ASR language code for `mic' mode, or nil to auto-detect.
Mandarin-first by default (`\"zh\"'): the local `Qwen3-ASR' runtime anchors on
Mandarin while still transcribing embedded English proper nouns verbatim.
Set to nil for auto-detect, or to a code such as `\"en\"' / `\"yue\"'."
  :type '(choice (const :tag "Mandarin-first (zh)" "zh")
                 (const :tag "Auto-detect" nil)
                 (string :tag "Language code"))
  :group 'stenel)

(defcustom stenel-audio-asr-language nil
  "ASR language code for `audio' mode, or nil to auto-detect.
`audio' captures mixed-language video, so auto-detect is the default."
  :type '(choice (const :tag "Auto-detect" nil)
                 (const :tag "Mandarin-first (zh)" "zh")
                 (string :tag "Language code"))
  :group 'stenel)

(defcustom stenel-hotwords-file nil
  "Path to the shared hotword list used to bias ASR and LLM correction.
When nil, the Helper falls back to
`~/.config/stenel/hotwords.txt' (`$XDG_CONFIG_HOME/stenel/hotwords.txt'
when set, overridable with `STENEL_HOTWORDS_PATH').  One term per line or
comma/semicolon separated; `#' comment lines and blank lines are ignored
by the Helper.  Only the path is forwarded (never any credentials)."
  :type '(choice (const :tag "Default (~/.config/stenel/hotwords.txt)" nil)
                 (file :tag "Custom hotwords.txt path"))
  :group 'stenel)

(defcustom stenel-hotwords nil
  "Extra English proper nouns injected into ASR and correction prompts.
Merged on top of `stenel-hotwords-file' by the Helper (deduplicated, capped
at 200 terms).  Example: `(\"Emacs\" \"stenel\" \"Kubernetes\")'."
  :type '(repeat string)
  :group 'stenel)

(defcustom stenel-mic-correction-model nil
  "LLM model identifier for `mic' mode sentence correction, or nil to disable."
  :type '(choice (const :tag "Disable LLM correction" nil)
                 (string :tag "Correction model ID"))
  :group 'stenel)

(defcustom stenel-audio-correction-model "deepseek-v4.1-flash-1017"
  "Video-domain LLM model for `audio' mode second-stage batch refinement.
Set to nil to run single-step cloud ASR refinement only."
  :type '(choice (const :tag "Disable LLM correction (cloud ASR only)" nil)
                 (string :tag "Correction model ID"))
  :group 'stenel)

(defcustom stenel-default-mode 'mic
  "Session mode started by `stenel-toggle' before any mode has run.
`mic' captures the physical microphone with 48 kHz AEC3; `audio' captures
system/video/browser audio through a Process Tap with zero microphone access."
  :type '(choice (const :tag "Microphone + AEC3 (mic)" mic)
                 (const :tag "System/output audio tap (audio)" audio))
  :group 'stenel)

;;; 7-State Single-Session State Machine

(defvar stenel--state 'idle
  "Current lifecycle state in the 7-state mutex machine.
One of: `idle', `installing', `connecting', `picking-app',
`starting', `recording', or `draining'.")

(defvar stenel--active-mode nil
  "Active session mode (`mic' or `audio'), or nil when idle.")

(defvar stenel--last-mode nil
  "Last started session mode (`mic' or `audio'), or nil before the first start.
Used by `stenel-toggle' so one command returns to the mode most recently run
instead of always falling back to `stenel-default-mode'.")

(defvar stenel--session nil
  "Active `stenel--session' locked on the target buffer, or nil.")

(defvar stenel--session-id nil
  "Active session identifier string, or nil when idle.")

(defvar stenel--session-seq 0
  "Monotonic session counter for generating unique session IDs.")

(defvar stenel--current-target nil
  "Capture target plist for active or pending `audio' session.")

(defvar stenel--pending-mode nil
  "Pending mode (`mic' or `audio') while installing/connecting/picking.")

(defvar stenel--pending-action nil
  "Pending action once connected: `start' or `pick-app'.")

(defvar stenel--pending-target-marker nil
  "Marker capturing original target buffer and point before async setup.")

(defvar stenel--tcc-tap "active"
  "Latest `mic' Process Tap status: \"active\" or \"silent_zero_suspected\".")

(defvar stenel--tap-state nil
  "Latest `audio' `tap_state' string or nil.
One of \"idle\", \"active\", \"waiting_for_target\", or
\"silent_zero_suspected\".")

(defvar stenel--gtcrn-active nil
  "Non-nil when Helper reports GTCRN sidechain denoiser active in `audio' mode.")

(defvar stenel--corrector-state nil
  "Latest Helper `corrector_state': \"ready\", \"degraded\", or \"disabled\".")

(defvar stenel--offline-local-only nil
  "Non-nil when Helper is running in pure local offline Paraformer mode.")

(defvar stenel--asr-paused nil
  "Non-nil when Helper reported global cloud ASR pause (`asr_paused').")

(defvar stenel--asr-backend nil
  "Latest ASR backend reported by the Helper: \"mlx\", \"cloud\" or \"local_only\".
Nil until the Helper reports `asr_backend', and reset to nil on every session
boundary (begin/teardown/target-buffer kill).")

(defvar stenel--skip-helper-launch nil
  "Internal test hook: when non-nil, suppress `open -g -a' on IPC connect.")

(defvar stenel--skip-install-check nil
  "Internal test hook: when non-nil, bypass `(stenel-install-ready-p)'.")

;;; Mode-Line Indicator

(defun stenel--mode-line-string ()
  "Return lightweight `global-mode-string' status badge, or \"\" when idle."
  (pcase stenel--state
    ('idle "")
    ('installing " [STENEL·INSTALL…]")
    ('connecting " [STENEL·CONN…]")
    ('picking-app " [AUDIO·PICK…]")
    ('starting
     (if (eq stenel--active-mode 'mic)
         " [MIC…]"
       " [AUDIO…]"))
    ('draining
     (if (eq stenel--active-mode 'mic)
         " [MIC·STOP…]"
       " [AUDIO·STOP…]"))
    ('recording
     (let ((tags nil))
       (if (eq stenel--active-mode 'mic)
           (let ((base (cond
                        (stenel--offline-local-only "MIC·OFFLINE")
                        (stenel--asr-paused "MIC·ASR-OFF")
                        ((equal stenel--asr-backend "mlx") "MIC·MLX")
                        ((equal stenel--tcc-tap "silent_zero_suspected") "MIC·TAP?")
                        (t "MIC·AEC"))))
             ;; `TAP?' stacks onto OFFLINE / ASR-OFF / MLX bases (alert priority).
             (when (and (or stenel--offline-local-only
                            stenel--asr-paused
                            (equal stenel--asr-backend "mlx"))
                        (equal stenel--tcc-tap "silent_zero_suspected"))
               (push "TAP?" tags))
             (when (stenel-buffer-anchor-folded-p stenel--session)
               (push "FOLDED" tags))
             (when (stenel-buffer-anchor-narrowed-p stenel--session)
               (push "NARROWED" tags))
             (when (and (not stenel--offline-local-only)
                        (or (null stenel-mic-correction-model)
                            (equal stenel--corrector-state "disabled")
                            (equal stenel--corrector-state "degraded")))
               (push "CORR-OFF" tags))
             (format " [%s]" (mapconcat #'identity (cons base (nreverse tags)) "·")))
         ;; `audio' mode badge.
         (when stenel--offline-local-only
           (push "OFFLINE" tags))
         (when (and (not stenel--offline-local-only)
                    stenel--asr-paused)
           (push "ASR-OFF" tags))
         ;; Local Apple Silicon Metal GPU backend tag (`[AUDIO·MLX]').
         (when (and (not stenel--offline-local-only)
                    (not stenel--asr-paused)
                    (equal stenel--asr-backend "mlx"))
           (push "MLX" tags))
         (cond
          ((equal stenel--tap-state "silent_zero_suspected")
           (push "SILENT?" tags))
          ((equal stenel--tap-state "waiting_for_target")
           (push "WAIT" tags)))
         (when (stenel-buffer-anchor-folded-p stenel--session)
           (push "FOLDED" tags))
         (when (stenel-buffer-anchor-narrowed-p stenel--session)
           (push "NARROWED" tags))
         (when (and (not stenel--offline-local-only)
                    (or (null stenel-audio-correction-model)
                        (equal stenel--corrector-state "disabled")
                        (equal stenel--corrector-state "degraded")))
           (push "CORR-OFF" tags))
         (format " [%s]" (mapconcat #'identity (cons "AUDIO" (nreverse tags)) "·")))))
    (_ "")))

(defconst stenel--mode-line-entry
  '(:eval (stenel--mode-line-string))
  "Mode-line entry installed in `global-mode-string'.")

(defun stenel--ensure-mode-line ()
  "Ensure the stenel status entry is installed in `global-mode-string'."
  (unless (boundp 'global-mode-string)
    (setq global-mode-string nil))
  (unless (member stenel--mode-line-entry global-mode-string)
    (setq global-mode-string
          (append global-mode-string (list stenel--mode-line-entry)))))

(defun stenel--refresh-mode-line ()
  "Force mode-line update across windows."
  (force-mode-line-update t))

;;; Internal Helpers

(defsubst stenel-core--json-true-p (val)
  "Return non-nil when JSON decoded VAL represents boolean true."
  (and val (not (eq val :false))))

(defun stenel-core--assert-darwin ()
  "Signal `user-error' on non-macOS platforms."
  (unless (eq system-type 'darwin)
    (user-error "stenel 仅支持 macOS (Apple Silicon)")))

(defun stenel-core--next-session-id (mode)
  "Generate a deterministic unique session ID for MODE.
IDs have the form `st-mic-<timestamp>-<n>' or `st-aud-<timestamp>-<n>'."
  (format "st-%s-%s-%d"
          (if (eq mode 'mic) "mic" "aud")
          (format-time-string "%Y%m%d-%H%M%S")
          (cl-incf stenel--session-seq)))

(defun stenel-core--clear-pending-target-marker ()
  "Release `stenel--pending-target-marker' if present."
  (when (markerp stenel--pending-target-marker)
    (set-marker stenel--pending-target-marker nil))
  (setq stenel--pending-target-marker nil))

(defun stenel-core--teardown-session ()
  "Destroy active buffer session state and reset coordinator to `idle'."
  (let ((sess stenel--session))
    (setq stenel--session nil
          stenel--state 'idle
          stenel--active-mode nil
          stenel--session-id nil
          stenel--pending-mode nil
          stenel--pending-action nil
          stenel--tcc-tap "active"
          stenel--tap-state nil
          stenel--gtcrn-active nil
          stenel--corrector-state nil
          stenel--offline-local-only nil
          stenel--asr-paused nil
          stenel--asr-backend nil)
    (stenel-core--clear-pending-target-marker)
    (when sess
      (stenel-buffer-destroy-session sess))
    (stenel--refresh-mode-line)))

(defun stenel-core--correction-model-for-mode (mode)
  "Return the configured correction model for MODE (`mic' or `audio')."
  (if (eq mode 'mic)
      stenel-mic-correction-model
    stenel-audio-correction-model))

(defun stenel-core--asr-language-for-mode (mode)
  "Return the configured non-empty ASR language code for MODE, or nil.
`mic' reads `stenel-mic-asr-language' (Mandarin-first by default) and
`audio' reads `stenel-audio-asr-language' (auto-detect by default)."
  (let ((lang (if (eq mode 'mic)
                  stenel-mic-asr-language
                stenel-audio-asr-language)))
    (and (stringp lang)
         (not (string-empty-p lang))
         lang)))

(defun stenel-core--build-asr-config (mode)
  "Build the `:asr' plist of `start_session' for MODE.
Always forwards `model', `backend' and `mlx_model'; only adds `language',
`hotwords_path' and `hotwords' when actually configured, so the Helper sees
exactly the same JSON as before when the new knobs stay at their defaults
\(fully backward compatible)."
  (let* ((lang (stenel-core--asr-language-for-mode mode))
         (hotwords-path
          (and (stringp stenel-hotwords-file)
               (not (string-empty-p stenel-hotwords-file))
               (expand-file-name stenel-hotwords-file)))
         (hotwords (and (listp stenel-hotwords)
                        stenel-hotwords
                        (vconcat stenel-hotwords)))
         (cfg (list :model stenel-asr-model
                    :backend (symbol-name (or stenel-asr-backend 'auto))
                    :mlx_model stenel-mlx-asr-model)))
    (when lang
      (setq cfg (append cfg (list :language lang))))
    (when hotwords-path
      (setq cfg (append cfg (list :hotwords_path hotwords-path))))
    (when (and hotwords (> (length hotwords) 0))
      (setq cfg (append cfg (list :hotwords hotwords))))
    cfg))

(defun stenel-core--build-start-session-cmd (session-id mode initial-context capture-target)
  "Construct the `start_session' NDJSON command plist for MODE.
Forwards the ASR backend/language/hotword knobs, `models_dir' and
`credentials_path' (never secret literals)."
  (let* ((corr-model (stenel-core--correction-model-for-mode mode))
         (base (list :type "start_session"
                     :session_id session-id
                     :mode (if (eq mode 'mic) "mic" "audio")
                     :asr (stenel-core--build-asr-config mode)
                     :corrector (list :model corr-model)
                     :models_dir (stenel-models-dir-path)
                     :credentials_path (stenel-credentials-file-path))))
    (if (eq mode 'mic)
        (append base (list :initial_context (or initial-context [])))
      (append base (list :target (or capture-target '(:mode "global_exclude_self")))))))

(defun stenel-core--send-start-for-active-session ()
  "Send `start_session' command for the currently locked `stenel--session'."
  (when (and stenel--session stenel--session-id)
    (let* ((mode stenel--active-mode)
           (initial-ctx (when (eq mode 'mic)
                          (stenel-buffer-extract-initial-context
                           stenel--session)))
           (cmd (stenel-core--build-start-session-cmd
                 stenel--session-id
                 mode
                 initial-ctx
                 stenel--current-target)))
      (stenel-ipc-send cmd))))

(defun stenel-core--begin-session (target-buf target-pos mode capture-target)
  "Lock TARGET-BUF at TARGET-POS for MODE and transmit `start_session'.
Assumes UDS IPC is connected and `hello' verified."
  (let* ((sid (stenel-core--next-session-id mode))
         (sess (stenel-buffer-create-session
                sid
                :mode mode
                :target-buffer target-buf
                :target-pos target-pos
                :on-status-change #'stenel--refresh-mode-line
                :on-context-snapshot
                (when (eq mode 'mic)
                  (lambda (entries-vec)
                    (when (and stenel--session
                               (equal (stenel--session-session-id
                                       stenel--session)
                                      sid))
                      (stenel-ipc-send
                       (list :type "context_snapshot"
                             :session_id sid
                             :entries entries-vec)))))
                :on-buffer-killed
                (lambda ()
                  (when (and stenel--session
                             (equal (stenel--session-session-id
                                     stenel--session)
                                    sid))
                    (ignore-errors
                      (stenel-ipc-send
                       (list :type "stop_session"
                             :session_id sid
                             :drain_corrections :false)))
                    (stenel-ipc-set-idle-p t)
                    (setq stenel--session nil
                          stenel--state 'idle
                          stenel--active-mode nil
                          stenel--session-id nil
                          stenel--pending-mode nil
                          stenel--pending-action nil
                          stenel--tcc-tap "active"
                          stenel--tap-state nil
                          stenel--gtcrn-active nil
                          stenel--corrector-state nil
                          stenel--offline-local-only nil
                          stenel--asr-paused nil
                          stenel--asr-backend nil)
                    (stenel-core--clear-pending-target-marker)
                    (stenel--refresh-mode-line)
                    (message "stenel: 目标 buffer 已关闭，转写会话已自动停止")))))
         (corr-model (stenel-core--correction-model-for-mode mode)))
    (setq stenel--session sess
          stenel--session-id sid
          stenel--active-mode mode
          stenel--last-mode mode
          stenel--state 'starting
          stenel--current-target capture-target
          stenel--tcc-tap "active"
          stenel--tap-state nil
          stenel--gtcrn-active nil
          stenel--offline-local-only nil
          stenel--asr-paused nil
          stenel--asr-backend nil
          stenel--corrector-state (if corr-model "ready" "disabled"))
    (stenel--ensure-mode-line)
    (stenel--refresh-mode-line)
    (unless (stenel-core--send-start-for-active-session)
      (stenel-core--teardown-session)
      (message "stenel: 发送 start_session 失败，IPC 未连接"))))

;;; Active Audio Process Selection (`audio' start-for-app)

(defun stenel-core--format-process-candidate (proc)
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

(defun stenel-core--process-to-capture-target (proc)
  "Convert chosen process plist PROC into a protocol `target' plist."
  (let ((bid (plist-get proc :bundle_id))
        (pid (plist-get proc :pid)))
    (if (and (stringp bid) (not (string-empty-p bid)))
        (list :mode "bundle_ids" :bundle_ids (vector bid))
      (list :mode "pids" :pids (vector pid)))))

(defun stenel-core--prompt-and-start-for-processes (processes)
  "Prompt via `completing-read' over PROCESSES and start whitelist capture.
Uses the original target buffer and cursor position captured before
`completing-read' was opened."
  (if (not (eq stenel--state 'picking-app))
      (stenel-core--clear-pending-target-marker)
    (if (null processes)
        (progn
          (stenel-core--teardown-session)
          (stenel-ipc-set-idle-p t)
          (message "stenel: 当前未检测到活跃发声进程，请先点击播放，或改用 M-x stenel-audio 全局捕获"))
      (let* ((table (mapcar (lambda (proc)
                              (cons (stenel-core--format-process-candidate proc) proc))
                            processes))
             (choice (condition-case nil
                         (completing-read "选择要捕获字幕的视频播放器/浏览器: "
                                          (mapcar #'car table)
                                          nil t)
                       (quit nil)))
             (mk stenel--pending-target-marker))
        (setq stenel--pending-target-marker nil)
        (unwind-protect
            (cond
             ((or (null choice) (string-empty-p choice))
              (stenel-core--teardown-session)
              (stenel-ipc-set-idle-p t)
              (message "stenel: 已取消选择捕获目标"))
             ((not (and (markerp mk) (buffer-live-p (marker-buffer mk))))
              (stenel-core--teardown-session)
              (stenel-ipc-set-idle-p t)
              (message "stenel: 原始目标 buffer 已关闭，已取消启动"))
             (t
              (let* ((target-buf (marker-buffer mk))
                     (target-pos (marker-position mk))
                     (proc (cdr (assoc choice table)))
                     (target (stenel-core--process-to-capture-target proc))
                     (started nil))
                (unwind-protect
                    (progn
                      (stenel-core--begin-session target-buf target-pos 'audio target)
                      (setq started t))
                  (unless started
                    (stenel-core--teardown-session)
                    (stenel-ipc-set-idle-p t))))))
          (when (markerp mk)
            (set-marker mk nil)))))))

(defun stenel-core--query-processes-and-start ()
  "Transition to `picking-app', send `list_audio_processes', and prompt user."
  (setq stenel--state 'picking-app)
  (stenel--ensure-mode-line)
  (stenel--refresh-mode-line)
  (stenel-ipc-list-audio-processes
   #'stenel-core--prompt-and-start-for-processes
   (lambda (err)
     (when (eq stenel--state 'picking-app)
       (stenel-core--teardown-session)
       (stenel-ipc-set-idle-p t)
       (message "stenel: 获取活跃音频进程失败: %s" err)))))

;;; Connection & Event Dispatch

(defun stenel-core--on-connected ()
  "Execute pending action once UDS is open and `hello' handshake succeeded."
  (cond
   ;; Transparent in-flight EOF reconnect while already locked in `starting'.
   ((and stenel--session
         stenel--session-id
         (eq stenel--state 'starting))
    (unless (stenel-core--send-start-for-active-session)
      (stenel-core--teardown-session)
      (message "stenel: 重连后发送 start_session 失败")))
   ((eq stenel--pending-action 'pick-app)
    (setq stenel--pending-action nil)
    (stenel-core--query-processes-and-start))
   ((eq stenel--pending-action 'start)
    (let ((mode stenel--pending-mode)
          (target stenel--current-target)
          (mk stenel--pending-target-marker))
      (setq stenel--pending-action nil
            stenel--pending-mode nil
            stenel--pending-target-marker nil)
      (unwind-protect
          (if (not (and (markerp mk) (buffer-live-p (marker-buffer mk))))
              (progn
                (stenel-core--teardown-session)
                (stenel-ipc-set-idle-p t)
                (message "stenel: 原始目标 buffer 已关闭，已取消启动"))
            (stenel-core--begin-session
             (marker-buffer mk) (marker-position mk) mode target))
        (when (markerp mk)
          (set-marker mk nil)))))))

(defun stenel-core--proceed-after-ready ()
  "Connect to Helper (or reuse warm idle UDS) and continue pending action."
  (let ((ok nil))
    (unwind-protect
        (progn
          (if (stenel-ipc-connected-p)
              (progn
                (stenel-ipc-set-idle-p nil)
                (stenel-core--on-connected))
            (setq stenel--state 'connecting)
            (stenel--ensure-mode-line)
            (stenel--refresh-mode-line)
            (stenel-ipc-connect
             (stenel-helper-app-path)
             stenel-helper-version
             #'stenel-core--on-connected
             #'stenel-core--handle-event
             #'stenel-core--on-disconnect
             stenel--skip-helper-launch
             (expand-file-name "helper.log" (stenel-helper-install-dir))))
          (setq ok t))
      (unless ok
        (stenel-core--teardown-session)))))

(defun stenel-core--handle-status (msg)
  "Handle Helper `status' event plist MSG with monotonic `draining' guard."
  (let ((sess stenel--session)
        (sid (plist-get msg :session_id))
        (state-str (plist-get msg :state))
        (tcc-tap (plist-get msg :tcc_tap))
        (tap-state (plist-get msg :tap_state))
        (gtcrn (plist-get msg :gtcrn_active))
        (corr-state (plist-get msg :corrector_state))
        (offline (plist-get msg :offline_local_only))
        (asr-backend (plist-get msg :asr_backend)))
    (when (and sess
               (or (null sid)
                   (equal sid (stenel--session-session-id sess))))
      (when (stringp tcc-tap)
        (setq stenel--tcc-tap tcc-tap))
      (when (stringp tap-state)
        (setq stenel--tap-state tap-state))
      (when (plist-member msg :gtcrn_active)
        (setq stenel--gtcrn-active (stenel-core--json-true-p gtcrn)))
      (when (stringp corr-state)
        (setq stenel--corrector-state corr-state))
      (when (plist-member msg :offline_local_only)
        (setq stenel--offline-local-only
              (stenel-core--json-true-p offline)))
      ;; Optional field (absent by default): "mlx" / "cloud" / "local_only".
      (when (and (stringp asr-backend)
                 (not (string-empty-p asr-backend)))
        (setq stenel--asr-backend asr-backend))
      (pcase state-str
        ("starting"
         ;; Monotonic guard: never regress from `recording' or `draining'.
         (unless (memq stenel--state '(recording draining))
           (setq stenel--state 'starting)))
        ("recording"
         ;; Monotonic guard: late `recording' status must never overwrite `draining'.
         (unless (eq stenel--state 'draining)
           (setq stenel--state 'recording)))
        ("draining"
         (setq stenel--state 'draining))
        ((or "stopped" "idle")
         ;; Keep UDS connection warm in `idle' state for 60 s residency reuse.
         (stenel-core--teardown-session)
         (stenel-ipc-set-idle-p t)))
      (stenel--refresh-mode-line))))

(defun stenel-core--handle-error (msg)
  "Handle Helper `error' event plist MSG."
  (let ((sess stenel--session)
        (sid (plist-get msg :session_id))
        (code (or (plist-get msg :code) "internal_error"))
        (text (or (plist-get msg :message) "未知错误"))
        (fatal (stenel-core--json-true-p (plist-get msg :fatal))))
    (when (or (null sid)
              (null stenel--session-id)
              (equal sid stenel--session-id))
      (cond
       ((equal code "offline_degraded")
        (setq stenel--offline-local-only t
              stenel--corrector-state "disabled"))
       ((equal code "asr_paused")
        ;; Helper permanently locked cloud ASR (global Fatal); surface it loudly.
        (setq stenel--asr-paused t))
       ((member code '("tap_silent_zero" "tcc_tap_silent_zero"))
        (setq stenel--tcc-tap "silent_zero_suspected"
              stenel--tap-state "silent_zero_suspected"))
       ((equal code "tap_target_exited")
        (setq stenel--tap-state "waiting_for_target"))
       ((equal code "mlx_unavailable")
        ;; Non-fatal local MLX probe failure: the Helper already fell back to
        ;; the cloud gateway or pure local Paraformer.  Never locks ASR off.
        (setq stenel--asr-backend nil))
       ((string-prefix-p "corrector_" code)
        (setq stenel--corrector-state "degraded")))
      (if fatal
          (progn
            (when sess
              (ignore-errors
                (stenel-ipc-send
                 (list :type "stop_session"
                       :session_id (stenel--session-session-id sess)
                       :drain_corrections :false))))
            (stenel-core--teardown-session)
            (stenel-ipc-disconnect)
            (message "stenel [%s] 致命错误: %s%s"
                     code text
                     (if (equal code "models_missing")
                         "（可运行 M-x stenel-install 自动补全模型）"
                       "")))
        (stenel--refresh-mode-line)
        (message "stenel [%s]: %s" code text)))))

(defun stenel-core--handle-event (msg)
  "Dispatch decoded NDJSON event plist MSG from Helper."
  (let ((sess stenel--session)
        (type (plist-get msg :type))
        (sid (plist-get msg :session_id)))
    (pcase type
      ("status"
       (stenel-core--handle-status msg))
      ("interim"
       (when (and sess
                  (memq stenel--state '(starting recording draining))
                  (or (null sid)
                      (equal sid (stenel--session-session-id sess))))
         (stenel-buffer-handle-interim
          sess
          (or (plist-get msg :segment_id) "")
          (or (plist-get msg :text) ""))))
      ("utterance_final"
       (when (and sess
                  (memq stenel--state '(starting recording draining))
                  (or (null sid)
                      (equal sid (stenel--session-session-id sess))))
         (stenel-buffer-handle-final
          sess
          (or (plist-get msg :segment_id) "")
          (or (plist-get msg :revision) 100)
          (or (plist-get msg :text) "")
          (plist-get msg :will_correct))))
      ("correction"
       (when (and sess
                  (or (null sid)
                      (equal sid (stenel--session-session-id sess))))
         (let ((expect-llm (and (not (null (stenel-core--correction-model-for-mode
                                            stenel--active-mode)))
                                (not stenel--offline-local-only)
                                (not (member stenel--corrector-state
                                             '("disabled" "degraded"))))))
           (stenel-buffer-handle-correction
            sess
            (or (plist-get msg :segment_id) "")
            (or (plist-get msg :revision) 101)
            (or (plist-get msg :base_text) "")
            (or (plist-get msg :corrected_text) "")
            (plist-get msg :changed)
            (or (stenel-core--json-true-p (plist-get msg :drop))
                (stenel-core--json-true-p (plist-get msg :discard)))
            expect-llm))))
      ("error"
       (stenel-core--handle-error msg))
      ("audio_processes"
       ;; Handled directly by `stenel-ipc-list-audio-processes'.
       nil))))

(defun stenel-core--on-disconnect (reason)
  "Handle unexpected UDS disconnect or connect timeout with REASON."
  (let ((was-active (not (eq stenel--state 'idle))))
    (stenel-core--teardown-session)
    (when (or was-active reason)
      (message "stenel: 与 Helper 断开连接 (%s)" (or reason "closed")))))

;;; Public Core Entry Points Used by `stenel.el'

(defun stenel-core--start-entry (mode action &optional capture-target)
  "Validate platform, mutex, and target buffer; auto-install if needed, then run."
  (stenel-core--assert-darwin)
  (unless (eq stenel--state 'idle)
    (user-error "stenel: 当前处于 %s 状态%s，请先等待完成或停止当前会话"
                stenel--state
                (if stenel--active-mode
                    (format " (%s)" stenel--active-mode)
                  "")))
  (let ((orig-buf (current-buffer)))
    (stenel-buffer-validate-target orig-buf)
    (stenel-core--clear-pending-target-marker)
    (setq stenel--pending-target-marker (copy-marker (point) t)
          stenel--pending-mode mode
          stenel--pending-action action
          stenel--current-target capture-target))
  (if (or stenel--skip-install-check
          (stenel-install-ready-p))
      (stenel-core--proceed-after-ready)
    ;; First-time or outdated Helper/models: async non-blocking install then resume.
    (setq stenel--state 'installing)
    (stenel--ensure-mode-line)
    (stenel--refresh-mode-line)
    (message "stenel: 检测到 Helper 或模型未就绪，正在后台异步安装（详见 *stenel-install*），完成后将自动继续...")
    (condition-case err
        (stenel-install
         (lambda (ok msg)
           (when (eq stenel--state 'installing)
             (if (not ok)
                 (progn
                   (stenel-core--teardown-session)
                   (message "stenel: 自动安装失败，已取消启动 (%s)" msg))
               (if (not (and (markerp stenel--pending-target-marker)
                             (buffer-live-p (marker-buffer stenel--pending-target-marker))))
                   (progn
                     (stenel-core--teardown-session)
                     (message "stenel: 安装已完成，但原目标 buffer 已关闭"))
                 (stenel-core--proceed-after-ready))))))
      (error
       (stenel-core--teardown-session)
       (signal (car err) (cdr err))))))

(defun stenel-core-start (mode)
  "Start a live transcription session in MODE (`mic' or `audio')."
  (stenel-core--start-entry
   mode
   'start
   (when (eq mode 'audio) '(:mode "global_exclude_self"))))

(defun stenel-core-start-for-app ()
  "Query active audio processes and start `audio' whitelist capture."
  (stenel-core--start-entry 'audio 'pick-app nil))

(defun stenel-core-stop ()
  "Stop the active session (or cancel a pending startup).
Stops whatever mode is active or pending with zero mode-mismatch errors.
The first call during `recording' requests graceful tail draining
\(`drain_corrections: true'); a second call while `draining' force-stops
immediately (`drain_corrections: false')."
  (stenel-core--assert-darwin)
  (pcase stenel--state
    ('idle
     (stenel-core--clear-pending-target-marker)
     (stenel--refresh-mode-line)
     (message "stenel: 当前无活动会话"))
    ('installing
     (stenel-core--teardown-session)
     (message "stenel: 已取消安装完成后的自动启动（后台安装任务将继续完成）"))
    ((or 'connecting 'picking-app)
     (if (stenel-ipc-connected-p)
         (stenel-ipc-set-idle-p t)
       (stenel-ipc-disconnect))
     (stenel-core--teardown-session)
     (message "stenel: 已取消启动"))
    ('draining
     (let ((sid stenel--session-id))
       (when (and sid (stenel-ipc-connected-p))
         (ignore-errors
           (stenel-ipc-send
            (list :type "stop_session"
                  :session_id sid
                  :drain_corrections :false))))
       (stenel-core--teardown-session)
       (stenel-ipc-set-idle-p t)
       (message "stenel: 已立即强制停止会话")))
    ((or 'starting 'recording)
     (let ((sid stenel--session-id))
       (if (and sid (stenel-ipc-connected-p))
           (progn
             (setq stenel--state 'draining)
             (stenel--refresh-mode-line)
             (stenel-ipc-send
              (list :type "stop_session"
                    :session_id sid
                    :drain_corrections t))
             (message "stenel: 硬件已停采，正在排空尾部精修（再次调用 M-x stenel-stop 可立即强停）"))
         (stenel-ipc-disconnect)
         (stenel-core--teardown-session)
         (message "stenel: 已取消启动"))))))

(defun stenel-core-toggle ()
  "Toggle live transcription in the current buffer.
Stops any active or pending session; when idle, starts the most recently used
mode (tracked in `stenel--last-mode') or `stenel-default-mode' before the
first session of this Emacs run."
  (stenel-core--assert-darwin)
  (if (not (eq stenel--state 'idle))
      (stenel-core-stop)
    (stenel-core-start (or stenel--last-mode stenel-default-mode))))

;;; Pre-Upgrade Hook & Emacs Exit Cleanup

(defun stenel-core--before-replace (on-ready)
  "Pre-replace hook: refuse upgrade during active sessions; stop idle Helper."
  (when (memq stenel--state '(connecting picking-app starting recording draining))
    (user-error "stenel: 当前处于 %s 状态，请先停止当前会话再安装或升级 Helper"
                stenel--state))
  (if (stenel-ipc-connected-p)
      (stenel-ipc-shutdown-and-wait on-ready "upgrade")
    (funcall on-ready)))

(add-hook 'stenel-install-before-replace-hook #'stenel-core--before-replace)

(defun stenel-core--on-kill-emacs ()
  "Abort any active session and close UDS socket so Helper exits immediately."
  (when (and stenel--session (stenel-ipc-connected-p))
    (let ((sid (stenel--session-session-id stenel--session)))
      (ignore-errors
        (stenel-ipc-send
         (list :type "stop_session"
               :session_id sid
               :drain_corrections :false)))))
  (ignore-errors (stenel-ipc-disconnect))
  (stenel-core--teardown-session))

(add-hook 'kill-emacs-hook #'stenel-core--on-kill-emacs)

(provide 'stenel-core)
;;; stenel-core.el ends here
