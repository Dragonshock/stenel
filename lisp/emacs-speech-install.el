;;; emacs-speech-install.el --- Helper/model installer, source builder & doctor -*- lexical-binding: t; -*-

;;; Commentary:
;; Leaf module (zero project-internal `require's) providing:
;; - `defgroup emacs-speech' and the 3 path `defcustom's (all defaulting to
;;   nil and resolved strictly at runtime so `.elc' never bakes local paths).
;; - Single-source version constant `emacs-speech-helper-version'.
;; - Symlink-piercing `(emacs-speech-package-root)' for straight.el layouts.
;; - Sub-0.1ms `(emacs-speech-install-ready-p)' check (zero subprocesses).
;; - `emacs-speech-install-before-replace-hook' for graceful pre-upgrade
;;   Helper shutdown without breaking the acyclic DAG.
;; - Three plain `M-x' commands (`emacs-speech-install',
;;   `emacs-speech-build-from-source', `emacs-speech-doctor'), all non-blocking
;;   and gated for macOS (Apple Silicon) at runtime.

;;; Code:

(require 'cl-lib)
(require 'subr-x)

;;; Customization Group & Runtime-Resolved Path Knobs

(defgroup emacs-speech nil
  "Real-time meeting and media speech transcription directly in Emacs."
  :group 'multimedia
  :prefix "emacs-speech-")

(defconst emacs-speech-helper-version "0.1.0"
  "Expected SemVer of `EmacsSpeechHelper.app' matching repository `VERSION'.")

(defconst emacs-speech-helper-release-sha256
  "a78d0b24f74808f0468e5d7a99aaeb477c57368f15bf6db3cd686335b9ae6a11"
  "Expected SHA-256 hex digest of the v0.1.0 arm64 macOS Helper tarball.")

(defcustom emacs-speech-helper-app nil
  "Path to `EmacsSpeechHelper.app', or nil to use the hidden default directory.
When nil, resolved at runtime to
`EmacsSpeechHelper.app' inside `(emacs-speech-helper-install-dir)'."
  :type '(choice (const :tag "Default hidden .noindex directory" nil)
                 (file :tag "Custom EmacsSpeechHelper.app path"))
  :group 'emacs-speech)

(defcustom emacs-speech-models-dir nil
  "Root directory holding ONNX models, or nil for the runtime default.
When nil, resolved at runtime to `~/.local/share/emacs-speech/models'
\(or `$XDG_DATA_HOME/emacs-speech/models' if set)."
  :type '(choice (const :tag "Default (~/.local/share/emacs-speech/models)" nil)
                 (directory :tag "Custom models directory"))
  :group 'emacs-speech)

(defcustom emacs-speech-credentials-file nil
  "Path to `credentials.env', or nil for the runtime default chain.
When nil, resolves to `~/.config/emacs-speech/credentials.env', falling back
to `~/.config/emacs-meeting/credentials.env' when the primary file does not
exist.  Only the path is forwarded to the Helper; secret contents are never
read into the Emacs Lisp heap."
  :type '(choice (const :tag "Default (~/.config/emacs-speech/credentials.env)" nil)
                 (file :tag "Custom credentials.env path"))
  :group 'emacs-speech)

;;; Hooks & Single-Process Install Lock

(defvar emacs-speech-install-before-replace-hook nil
  "Abnormal hook run before replacing or building `EmacsSpeechHelper.app'.
Each function receives one argument, ON-READY, a zero-argument continuation
callback.  Hook functions may signal `user-error' to abort replacement (for
example when a recording session is active), or shut down an idle Helper
asynchronously before invoking ON-READY.")

(defvar emacs-speech-install--active-proc nil
  "Currently running async installation/build process, or nil.")

(defvar emacs-speech-install--doctor-proc nil
  "Currently running async doctor diagnostic process, or nil.")

(defconst emacs-speech-install--buffer-name "*emacs-speech-install*"
  "Buffer name used to display live async install/build output.")

(defconst emacs-speech-install--doctor-buffer-name "*emacs-speech-doctor*"
  "Read-only buffer name used to display `emacs-speech-doctor' diagnostics.")

;;; Runtime Path Resolution (Never Evaluated at Load/Compile Time)

(defun emacs-speech-helper-install-dir ()
  "Return the runtime-resolved hidden `.noindex' directory for the Helper."
  (expand-file-name "var/emacs-speech.noindex" user-emacs-directory))

(defun emacs-speech-helper-app-path ()
  "Return the runtime-resolved path to `EmacsSpeechHelper.app'."
  (if (and (stringp emacs-speech-helper-app)
           (not (string-empty-p emacs-speech-helper-app)))
      (expand-file-name emacs-speech-helper-app)
    (expand-file-name "EmacsSpeechHelper.app"
                      (emacs-speech-helper-install-dir))))

(defun emacs-speech-models-dir-path ()
  "Return the runtime-resolved root directory for ONNX models."
  (if (and (stringp emacs-speech-models-dir)
           (not (string-empty-p emacs-speech-models-dir)))
      (expand-file-name emacs-speech-models-dir)
    (let ((xdg (getenv "XDG_DATA_HOME")))
      (if (and (stringp xdg) (not (string-empty-p xdg)))
          (expand-file-name "emacs-speech/models" xdg)
        (expand-file-name "~/.local/share/emacs-speech/models")))))

(defun emacs-speech-credentials-file-path ()
  "Return the runtime-resolved path to `credentials.env'.
Never reads secret contents into Emacs; only checks file existence to fall
back from `~/.config/emacs-speech/credentials.env' to
`~/.config/emacs-meeting/credentials.env'."
  (if (and (stringp emacs-speech-credentials-file)
           (not (string-empty-p emacs-speech-credentials-file)))
      (expand-file-name emacs-speech-credentials-file)
    (let* ((xdg (getenv "XDG_CONFIG_HOME"))
           (cfg-root (if (and (stringp xdg) (not (string-empty-p xdg)))
                         xdg
                       "~/.config"))
           (primary (expand-file-name "emacs-speech/credentials.env" cfg-root))
           (fallback (expand-file-name "emacs-meeting/credentials.env" cfg-root)))
      (cond
       ((file-exists-p primary) primary)
       ((file-exists-p fallback) fallback)
       (t primary)))))

(defun emacs-speech-install--locate-el-source (lib-name)
  "Locate `.el' source file for LIB-NAME, piercing `.elc' to straight symlinks."
  (let ((direct (locate-library (concat lib-name ".el") t)))
    (or direct
        (let ((any (locate-library lib-name)))
          (when any
            (if (string-suffix-p ".elc" any)
                (let ((el (concat (substring any 0 -4) ".el")))
                  (if (file-exists-p el) el any))
              any))))))

(defun emacs-speech-install--walk-up-repo-root (start-dir require-helper-source)
  "Walk upward from START-DIR to locate the `emacs-speech' repository root.
When REQUIRE-HELPER-SOURCE is non-nil, also require `Cargo.toml' (at root or
under `helper/')."
  (let ((dir (file-name-as-directory start-dir))
        (found nil))
    (while (and dir (not found))
      (let ((has-scripts (file-directory-p (expand-file-name "scripts" dir)))
            (has-version (file-exists-p (expand-file-name "VERSION" dir)))
            (has-bundle (file-directory-p (expand-file-name "bundle" dir)))
            (has-cargo (or (file-exists-p (expand-file-name "Cargo.toml" dir))
                           (file-exists-p (expand-file-name "helper/Cargo.toml" dir)))))
        (if (and has-scripts
                 (or has-version has-bundle)
                 (or (not require-helper-source) has-cargo))
            (setq found (directory-file-name dir))
          (let ((parent (file-name-directory (directory-file-name dir))))
            (if (or (null parent) (equal parent dir))
                (setq dir nil)
              (setq dir parent))))))
    found))

(defun emacs-speech-package-root (&optional require-helper-source)
  "Locate the physical `emacs-speech' repository root, piercing symlinks.
Uses `(file-truename (locate-library ...))' to pierce `straight/build/'
symlinks back to `straight/repos/emacs-speech/'.
When REQUIRE-HELPER-SOURCE is non-nil, requires `helper/Cargo.toml' to exist."
  (let* ((lib-path (or (emacs-speech-install--locate-el-source "emacs-speech-core")
                       (emacs-speech-install--locate-el-source "emacs-speech-install")))
         (true-path (and lib-path (file-truename lib-path)))
         (true-dir (and true-path (file-name-directory true-path)))
         (raw-dir (and lib-path (file-name-directory lib-path))))
    (or (and true-dir
             (emacs-speech-install--walk-up-repo-root true-dir require-helper-source))
        (and (not require-helper-source)
             raw-dir
             (emacs-speech-install--walk-up-repo-root raw-dir nil))
        (and (not require-helper-source)
             true-dir
             ;; Fallback: parent of `lisp/' when repository metadata files are absent.
             (let ((base (file-name-nondirectory (directory-file-name true-dir))))
               (if (equal base "lisp")
                   (directory-file-name
                    (file-name-directory (directory-file-name true-dir)))
                 (directory-file-name true-dir)))))))

;;; Fast (< 0.1 ms) Readiness & Version Check (Zero Subprocesses)

(defun emacs-speech-install--read-version-file (dir)
  "Read and trim `VERSION' text file inside DIR, or return nil if missing."
  (let ((vfile (expand-file-name "VERSION" dir)))
    (when (file-readable-p vfile)
      (condition-case nil
          (with-temp-buffer
            (insert-file-contents vfile nil 0 64)
            (let ((txt (string-trim (buffer-string))))
              (unless (string-empty-p txt) txt)))
        (error nil)))))

(defun emacs-speech-install--vad-model-present-p (&optional app-path models-dir)
  "Return non-nil if `silero_vad_16k.onnx' is present in MODELS-DIR or APP-PATH."
  (let ((mdir (or models-dir (emacs-speech-models-dir-path)))
        (app (or app-path (emacs-speech-helper-app-path))))
    (or (file-exists-p (expand-file-name "silero_vad_16k.onnx" mdir))
        (file-exists-p (expand-file-name "Contents/Resources/silero_vad_16k.onnx" app)))))

(defun emacs-speech-install-ready-p ()
  "Return non-nil if Helper `.app' matches expected version and VAD exists.
Performs only local `file-exists-p' and small `VERSION' text read (< 0.1 ms,
zero subprocesses, zero network)."
  (let* ((app (emacs-speech-helper-app-path))
         (app-dir (file-name-directory (directory-file-name app)))
         (exe (expand-file-name "Contents/MacOS/emacs-speech-helper" app))
         (installed-ver (emacs-speech-install--read-version-file app-dir)))
    (and (file-exists-p exe)
         (equal installed-ver emacs-speech-helper-version)
         (emacs-speech-install--vad-model-present-p app))))

(defun emacs-speech-install-running-p ()
  "Return non-nil if an async install or source build process is currently active."
  (and (processp emacs-speech-install--active-proc)
       (process-live-p emacs-speech-install--active-proc)))

;;; Pre-Replace Hook Chaining & Async Process Runner

(defun emacs-speech-install--run-before-replace-hooks (hooks on-ready)
  "Run HOOKS sequentially; each hook calls its continuation before the next.
Invokes ON-READY once all hooks complete."
  (if (null hooks)
      (funcall on-ready)
    (funcall (car hooks)
             (lambda ()
               (emacs-speech-install--run-before-replace-hooks
                (cdr hooks) on-ready)))))

(defun emacs-speech-install--prepare-log-buffer (title)
  "Prepare and display `*emacs-speech-install*' buffer with header TITLE."
  (let ((buf (get-buffer-create emacs-speech-install--buffer-name)))
    (with-current-buffer buf
      (setq buffer-read-only nil)
      (goto-char (point-max))
      (unless (bobp)
        (insert "\n"))
      (insert (format "=== %s [%s] ===\n"
                      title (format-time-string "%Y-%m-%d %H:%M:%S"))))
    (unless noninteractive
      (display-buffer buf))
    buf))

(defun emacs-speech-install--append-log (buf text)
  "Append TEXT to install log buffer BUF safely."
  (when (buffer-live-p buf)
    (with-current-buffer buf
      (let ((at-end (= (point) (point-max))))
        (save-excursion
          (goto-char (point-max))
          (insert text))
        (when at-end
          (goto-char (point-max)))))))

(defun emacs-speech-install--start-bash-process (title root script-body &optional on-complete)
  "Run SCRIPT-BODY asynchronously via `/bin/bash -euo pipefail -c' in ROOT.
Streams output into `*emacs-speech-install*'.  Calls ON-COMPLETE with
\(OK-P STATUS-MSG) when finished."
  (when (emacs-speech-install-running-p)
    (user-error "emacs-speech: 已有安装或构建任务正在运行（详见 %s）"
                emacs-speech-install--buffer-name))
  (let* ((buf (emacs-speech-install--prepare-log-buffer title))
         (default-directory (file-name-as-directory root))
         (proc (make-process
                :name "emacs-speech-install"
                :buffer buf
                :command (list "/bin/bash" "-euo" "pipefail" "-c" script-body)
                :connection-type 'pipe
                :noquery t
                :sentinel
                (lambda (p event)
                  (when (memq (process-status p) '(exit signal))
                    (when (eq p emacs-speech-install--active-proc)
                      (setq emacs-speech-install--active-proc nil))
                    (let* ((code (process-exit-status p))
                           (ok (and (eq (process-status p) 'exit) (= code 0)))
                           (trimmed (string-trim event))
                           (msg (if ok
                                    (format "%s完成" title)
                                  (format "%s失败 (%s，exit=%d)" title trimmed code))))
                      (emacs-speech-install--append-log
                       buf (format "\n=== %s ===\n" msg))
                      (message "emacs-speech: %s" msg)
                      (when on-complete
                        (funcall on-complete ok msg))))))))
    (setq emacs-speech-install--active-proc proc)
    proc))

;;; Platform Guard Helper

(defun emacs-speech-install--assert-darwin ()
  "Signal `user-error' on non-macOS platforms."
  (unless (eq system-type 'darwin)
    (user-error "emacs-speech 仅支持 macOS (Apple Silicon)")))

;;; Public Interactive Commands (Plain M-x, Zero Keybindings)

;;;###autoload
(defun emacs-speech-install (&optional on-complete)
  "Asynchronously install `EmacsSpeechHelper.app' and required ONNX models.
Runs `emacs-speech-install-before-replace-hook' first to ensure no active
recording session is running and any warm idle Helper is shut down cleanly.
Streams output into `*emacs-speech-install*' without blocking Emacs.
Optional ON-COMPLETE is called with (OK-P MESSAGE) upon completion."
  (interactive)
  (emacs-speech-install--assert-darwin)
  (when (emacs-speech-install-running-p)
    (user-error "emacs-speech: 已有安装或构建任务正在运行（详见 %s）"
                emacs-speech-install--buffer-name))
  (let* ((root (or (emacs-speech-package-root nil)
                   (user-error "emacs-speech: 无法定位仓库根目录，请检查安装路径")))
         (install-dir (emacs-speech-helper-install-dir))
         (models-dir (emacs-speech-models-dir-path))
         (install-sh (expand-file-name "scripts/install.sh" root))
         (helper-sh (expand-file-name "scripts/install-helper.sh" root))
         (models-sh (expand-file-name "scripts/download-models.sh" root))
         (cmd
          (cond
           ((file-exists-p install-sh)
            (format "EMACS_SPEECH_INSTALL_DIR=%s EMACS_SPEECH_MODELS_DIR=%s %s"
                    (shell-quote-argument install-dir)
                    (shell-quote-argument models-dir)
                    (shell-quote-argument install-sh)))
           ((and (file-exists-p helper-sh) (file-exists-p models-sh))
            (format "%s --install-dir %s && %s --dir %s"
                    (shell-quote-argument helper-sh)
                    (shell-quote-argument install-dir)
                    (shell-quote-argument models-sh)
                    (shell-quote-argument models-dir)))
           (t
            (user-error "emacs-speech: 在 %s/scripts 下未找到 install.sh 或 install-helper.sh"
                        root)))))
    (emacs-speech-install--run-before-replace-hooks
     emacs-speech-install-before-replace-hook
     (lambda ()
       (message "emacs-speech: 开始后台安装 Helper 与模型（详见 %s）..."
                emacs-speech-install--buffer-name)
       (emacs-speech-install--start-bash-process
        "安装 EmacsSpeechHelper 与模型" root cmd on-complete)))))

;;;###autoload
(defun emacs-speech-build-from-source (&optional on-complete)
  "Asynchronously build `EmacsSpeechHelper.app' from local source and install it.
Locates the physical source repository containing `helper/Cargo.toml',
stops any idle Helper via `emacs-speech-install-before-replace-hook', then
runs `fetch-sherpa-onnx.sh' (if needed), `build-app.sh', and
`download-models.sh' in `*emacs-speech-install*' without blocking Emacs."
  (interactive)
  (emacs-speech-install--assert-darwin)
  (when (emacs-speech-install-running-p)
    (user-error "emacs-speech: 已有安装或构建任务正在运行（详见 %s）"
                emacs-speech-install--buffer-name))
  (let* ((root (or (emacs-speech-package-root t)
                   (user-error "emacs-speech: 未找到含 helper/Cargo.toml 的源码仓库根目录")))
         (install-dir (emacs-speech-helper-install-dir))
         (models-dir (emacs-speech-models-dir-path))
         (fetch-sh (expand-file-name "scripts/fetch-sherpa-onnx.sh" root))
         (build-sh (expand-file-name "scripts/build-app.sh" root))
         (install-sh (expand-file-name "scripts/install.sh" root))
         (models-sh (expand-file-name "scripts/download-models.sh" root))
         (sherpa-lib-root (expand-file-name
                           "vendor/sherpa-onnx/lib/libsherpa-onnx-c-api.a" root))
         (sherpa-lib-legacy (expand-file-name
                             "helper/vendor/sherpa-onnx/lib/libsherpa-onnx-c-api.a" root)))
    (unless (file-exists-p build-sh)
      (user-error "emacs-speech: 未找到源码构建脚本 %s" build-sh))
    (let* ((steps nil))
      (when (and (not (file-exists-p sherpa-lib-root))
                 (not (file-exists-p sherpa-lib-legacy))
                 (file-exists-p fetch-sh))
        (push (shell-quote-argument fetch-sh) steps))
      (push (format "%s --install-dir %s"
                    (shell-quote-argument build-sh)
                    (shell-quote-argument install-dir))
            steps)
      (cond
       ((file-exists-p models-sh)
        (push (format "%s --dir %s"
                      (shell-quote-argument models-sh)
                      (shell-quote-argument models-dir))
              steps))
       ((file-exists-p install-sh)
        (push (format "%s --models-only --models-dir %s"
                      (shell-quote-argument install-sh)
                      (shell-quote-argument models-dir))
              steps)))
      (let ((cmd (mapconcat #'identity (nreverse steps) " && ")))
        (emacs-speech-install--run-before-replace-hooks
         emacs-speech-install-before-replace-hook
         (lambda ()
           (message "emacs-speech: 开始后台源码构建 Helper（详见 %s）..."
                    emacs-speech-install--buffer-name)
           (emacs-speech-install--start-bash-process
            "源码构建 EmacsSpeechHelper" root cmd on-complete)))))))

;;; Doctor Diagnostics

(defun emacs-speech-doctor--collect-local-summary ()
  "Collect fast local diagnostic facts (paths, files, permissions) as a plist.
Never reads secret contents of `credentials.env'."
  (let* ((root (emacs-speech-package-root nil))
         (install-dir (emacs-speech-helper-install-dir))
         (app (emacs-speech-helper-app-path))
         (exe (expand-file-name "Contents/MacOS/emacs-speech-helper" app))
         (app-dir (file-name-directory (directory-file-name app)))
         (installed-ver (emacs-speech-install--read-version-file app-dir))
         (models-dir (emacs-speech-models-dir-path))
         (vad-path (expand-file-name "silero_vad_16k.onnx" models-dir))
         (gtcrn-path (expand-file-name "gtcrn_simple.onnx" models-dir))
         (pf-dir (expand-file-name
                  "sherpa-onnx-streaming-paraformer-trilingual-zh-cantonese-en"
                  models-dir))
         (pf-ok (and (file-exists-p (expand-file-name "encoder.int8.onnx" pf-dir))
                     (file-exists-p (expand-file-name "decoder.int8.onnx" pf-dir))
                     (file-exists-p (expand-file-name "tokens.txt" pf-dir))))
         (cred-path (emacs-speech-credentials-file-path))
         (cred-exists (file-exists-p cred-path))
         (cred-readable (and cred-exists (file-readable-p cred-path)))
         (cred-modes (when cred-exists
                       (file-modes cred-path))))
    (list :repo-root root
          :install-dir install-dir
          :helper-app app
          :helper-exe exe
          :helper-exists (file-exists-p exe)
          :expected-version emacs-speech-helper-version
          :installed-version installed-ver
          :version-match (equal installed-ver emacs-speech-helper-version)
          :models-dir models-dir
          :vad-exists (file-exists-p vad-path)
          :gtcrn-exists (file-exists-p gtcrn-path)
          :paraformer-exists pf-ok
          :credentials-path cred-path
          :credentials-exists cred-exists
          :credentials-readable cred-readable
          :credentials-modes cred-modes)))

(defun emacs-speech-doctor--render-buffer (content)
  "Render diagnostic report CONTENT into read-only `*emacs-speech-doctor*'."
  (let ((buf (get-buffer-create emacs-speech-install--doctor-buffer-name)))
    (with-current-buffer buf
      (setq buffer-read-only nil)
      (erase-buffer)
      (insert content)
      (goto-char (point-min))
      (special-mode))
    (unless noninteractive
      (display-buffer buf))
    buf))

(defun emacs-speech-doctor--format-static-section (info)
  "Format local diagnostic plist INFO into structured report text."
  (let* ((app (plist-get info :helper-app))
         (helper-ok (plist-get info :helper-exists))
         (exp-ver (plist-get info :expected-version))
         (inst-ver (plist-get info :installed-version))
         (ver-ok (plist-get info :version-match))
         (models-dir (plist-get info :models-dir))
         (cred-path (plist-get info :credentials-path))
         (cred-exists (plist-get info :credentials-exists))
         (cred-readable (plist-get info :credentials-readable))
         (cred-modes (plist-get info :credentials-modes)))
    (concat
     (format "Emacs Speech Doctor Report (%s)\n"
             (format-time-string "%Y-%m-%d %H:%M:%S"))
     "============================================================\n\n"
     "[1] Helper Bundle & Version\n"
     (format "  Repo root        : %s\n" (or (plist-get info :repo-root) "<not found>"))
     (format "  Install dir      : %s\n" (plist-get info :install-dir))
     (format "  Helper .app      : %s (%s)\n" app (if helper-ok "FOUND" "MISSING"))
     (format "  Expected version : %s\n" exp-ver)
     (format "  Installed version: %s (%s)\n\n"
             (or inst-ver "<missing>")
             (if ver-ok "MATCH" "MISMATCH"))
     "[2] Models Directory\n"
     (format "  Models dir       : %s\n" models-dir)
     (format "  silero_vad_16k   : %s\n"
             (if (plist-get info :vad-exists) "OK" "MISSING"))
     (format "  gtcrn_simple     : %s\n"
             (if (plist-get info :gtcrn-exists) "OK" "MISSING (voice will degrade to raw PCM VAD)"))
     (format "  Paraformer INT8  : %s\n\n"
             (if (plist-get info :paraformer-exists) "OK" "MISSING"))
     "[3] Credentials & Cloud/Offline Mode (values never printed)\n"
     (format "  Credentials path : %s\n" cred-path)
     (format "  File status      : %s%s\n"
             (cond
              (cred-readable "READABLE")
              (cred-exists "EXISTS (NOT READABLE)")
              (t "NOT FOUND (will run in offline local Paraformer mode)"))
             (if cred-modes (format " (mode %04o)" cred-modes) ""))
     "\n")))

;;;###autoload
(defun emacs-speech-doctor ()
  "Run asynchronous environment diagnostics and display `*emacs-speech-doctor*'.
Checks Helper path/version/codesign/`otool -L', Spotlight `.noindex'
exclusion, model checksums, credentials path/readability, and UDS socket."
  (interactive)
  (emacs-speech-install--assert-darwin)
  (when (and (processp emacs-speech-install--doctor-proc)
             (process-live-p emacs-speech-install--doctor-proc))
    (delete-process emacs-speech-install--doctor-proc)
    (setq emacs-speech-install--doctor-proc nil))
  (let* ((info (emacs-speech-doctor--collect-local-summary))
         (header (emacs-speech-doctor--format-static-section info))
         (app (plist-get info :helper-app))
         (exe (plist-get info :helper-exe))
         (install-dir (plist-get info :install-dir))
         (models-dir (plist-get info :models-dir))
         (root (plist-get info :repo-root))
         (install-sh (and root (expand-file-name "scripts/install.sh" root)))
         (models-sh (and root (expand-file-name "scripts/download-models.sh" root)))
         (script
          (mapconcat
           #'identity
           (list
            "echo '[4] Code Signing & Dynamic Libraries'"
            (format "if [ -e %s ]; then" (shell-quote-argument exe))
            (format "  cs_out=$(codesign -dv --verbose=2 %s 2>&1 || true)"
                    (shell-quote-argument app))
            "  auth=$(printf '%s\n' \"$cs_out\" | grep -E '^(Authority=|Signature=|Identifier=)' || true)"
            "  if printf '%s\n' \"$cs_out\" | grep -q 'Signature=adhoc'; then"
            "    echo '  Codesign status  : AD-HOC (consider running scripts/setup-codesign.sh for stable TCC)'"
            "  elif printf '%s\n' \"$cs_out\" | grep -q 'Authority='; then"
            "    echo '  Codesign status  : SIGNED (Keychain certificate)'"
            "  else"
            "    echo '  Codesign status  : UNKNOWN'"
            "  fi"
            "  printf '%s\n' \"$auth\" | sed 's/^/    /'"
            (format "  if codesign --verify --deep --strict %s 2>/dev/null; then"
                    (shell-quote-argument app))
            "    echo '  Codesign verify  : PASS'"
            "  else"
            "    echo '  Codesign verify  : FAIL'"
            "  fi"
            (format "  bad_libs=$(otool -L %s | tail -n +2 | awk '{print $1}' | grep -v -E '^(/System/Library/|/usr/lib/)' || true)"
                    (shell-quote-argument exe))
            "  if [ -z \"$bad_libs\" ]; then"
            "    echo '  otool -L gate    : PASS (0 external dylibs)'"
            "  else"
            "    echo '  otool -L gate    : FAIL'"
            "    printf '%s\n' \"$bad_libs\" | sed 's/^/    /'"
            "  fi"
            "else"
            "  echo '  Skipped (Helper executable missing)'"
            "fi"
            "echo ''"
            "echo '[5] Spotlight / Alfred .noindex Exclusion'"
            (format "if [ -d %s ]; then" (shell-quote-argument install-dir))
            (format "  hits=$(mdfind -onlyin %s 'kMDItemFSName == \"*\"' 2>/dev/null | wc -l | tr -d ' ')"
                    (shell-quote-argument install-dir))
            "  echo \"  mdfind hits      : ${hits} (expected 0)\""
            "else"
            "  echo '  Install dir does not exist yet'"
            "fi"
            "echo ''"
            "echo '[6] Model Checksum Verification'"
            (cond
             ((and models-sh (file-exists-p models-sh))
              (format "if %s --verify-only --dir %s 2>&1 | sed 's/^/  /'; then echo '  Checksums        : PASS'; else echo '  Checksums        : INCOMPLETE / MISMATCH'; fi"
                      (shell-quote-argument models-sh)
                      (shell-quote-argument models-dir)))
             ((and install-sh (file-exists-p install-sh))
              (format "if %s --verify-only --models-dir %s 2>&1 | sed 's/^/  /'; then echo '  Checksums        : PASS'; else echo '  Checksums        : INCOMPLETE / MISMATCH'; fi"
                      (shell-quote-argument install-sh)
                      (shell-quote-argument models-dir)))
             (t
              "echo '  install.sh not found; skipped SHA-256 verification'"))
            "echo ''"
            "echo '[7] UDS Socket & Live Helper Status'"
            "tmp_dir=${ES_IPC_SOCKET_DIR:-$(getconf DARWIN_USER_TEMP_DIR)}"
            "sock=\"${tmp_dir%/}/es-v1/s.sock\""
            "sock_bytes=$(printf '%s' \"$sock\" | wc -c | tr -d ' ')"
            "echo \"  UDS socket path  : ${sock} (${sock_bytes} bytes, max 103)\""
            "if [ -S \"$sock\" ]; then"
            "  echo '  Socket state     : LISTENING (warm or active Helper)'"
            "else"
            "  echo '  Socket state     : IDLE (no Helper running, 0 MB RSS)'"
            "fi")
           "\n"))
         (out-buf (generate-new-buffer " *emacs-speech-doctor-out*"))
         (default-directory temporary-file-directory))
    (emacs-speech-doctor--render-buffer
     (concat header "正在异步执行 codesign / otool / mdfind / 模型与 UDS 探测...\n"))
    (setq emacs-speech-install--doctor-proc
          (make-process
           :name "emacs-speech-doctor"
           :buffer out-buf
           :command (list "/bin/bash" "-c" script)
           :connection-type 'pipe
           :noquery t
           :sentinel
           (lambda (p _event)
             (when (memq (process-status p) '(exit signal))
               (when (eq p emacs-speech-install--doctor-proc)
                 (setq emacs-speech-install--doctor-proc nil))
               (let ((dyn (if (buffer-live-p out-buf)
                              (with-current-buffer out-buf (buffer-string))
                            "")))
                 (when (buffer-live-p out-buf)
                   (kill-buffer out-buf))
                 (emacs-speech-doctor--render-buffer (concat header dyn)))))))))

(provide 'emacs-speech-install)
;;; emacs-speech-install.el ends here
