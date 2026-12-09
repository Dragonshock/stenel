;;; stenel-install.el --- Helper/model installer, source builder & doctor -*- lexical-binding: t; -*-

;;; Commentary:
;; Leaf module (zero project-internal `require's) providing:
;; - `defgroup stenel' and the 3 path `defcustom's (all defaulting to
;;   nil and resolved strictly at runtime so `.elc' never bakes local paths).
;; - Single-source version constant `stenel-helper-version'.
;; - Symlink-piercing `(stenel-package-root)' for straight.el layouts.
;; - Sub-0.1ms `(stenel-install-ready-p)' check (zero subprocesses).
;; - `stenel-install-before-replace-hook' for graceful pre-upgrade
;;   Helper shutdown without breaking the acyclic DAG.
;; - Runtime path helpers for the optional local MLX `uv' venv
;;   (`stenel-mlx-venv-dir-path') and the shared hotword list
;;   (`stenel-hotwords-file-path').
;; - Four plain `M-x' commands (`stenel-install',
;;   `stenel-build-from-source', `stenel-install-mlx', `stenel-doctor'), all
;;   non-blocking and gated for macOS (Apple Silicon) at runtime.

;;; Code:

(require 'cl-lib)
(require 'subr-x)

;;; Customization Group & Runtime-Resolved Path Knobs

(defgroup stenel nil
  "Live speech transcription (microphone and system audio) directly in Emacs."
  :group 'multimedia
  :prefix "stenel-")

(defconst stenel-helper-version "0.3.0"
  "Expected SemVer of `StenelHelper.app' matching repository `VERSION'.")

(defconst stenel-helper-release-sha256
  "ed4bb8101557b1c6dd504f1071c43707dfc507cd3f9ae49df65bf70e88410fcd"
  "Expected SHA-256 hex digest of the v0.3.0 arm64 macOS Helper tarball.")

(defcustom stenel-helper-app nil
  "Path to `StenelHelper.app', or nil to use the hidden default directory.
When nil, resolved at runtime to
`StenelHelper.app' inside `(stenel-helper-install-dir)'."
  :type '(choice (const :tag "Default hidden .noindex directory" nil)
                 (file :tag "Custom StenelHelper.app path"))
  :group 'stenel)

(defcustom stenel-models-dir nil
  "Root directory holding ONNX models, or nil for the runtime default.
When nil, resolved at runtime to `~/.local/share/stenel/models'
\(or `$XDG_DATA_HOME/stenel/models' if set)."
  :type '(choice (const :tag "Default (~/.local/share/stenel/models)" nil)
                 (directory :tag "Custom models directory"))
  :group 'stenel)

(defcustom stenel-credentials-file nil
  "Path to `credentials.env', or nil for the runtime default chain.
When nil, resolves to `~/.config/stenel/credentials.env', falling back to
`~/.config/emacs-speech/credentials.env' and then to
`~/.config/emacs-meeting/credentials.env' when the preferred file does not
exist.  Only the path is forwarded to the Helper; secret contents are never
read into the Emacs Lisp heap."
  :type '(choice (const :tag "Default (~/.config/stenel/credentials.env)" nil)
                 (file :tag "Custom credentials.env path"))
  :group 'stenel)

;;; Hooks & Single-Process Install Lock

(defvar stenel-install-before-replace-hook nil
  "Abnormal hook run before replacing or building `StenelHelper.app'.
Each function receives one argument, ON-READY, a zero-argument continuation
callback.  Hook functions may signal `user-error' to abort replacement (for
example when a recording session is active), or shut down an idle Helper
asynchronously before invoking ON-READY.")

(defvar stenel-install--active-proc nil
  "Currently running async installation/build process, or nil.")

(defvar stenel-install--doctor-proc nil
  "Currently running async doctor diagnostic process, or nil.")

(defconst stenel-install--buffer-name "*stenel-install*"
  "Buffer name used to display live async install/build output.")

(defconst stenel-install--doctor-buffer-name "*stenel-doctor*"
  "Read-only buffer name used to display `stenel-doctor' diagnostics.")

;;; Runtime Path Resolution (Never Evaluated at Load/Compile Time)

(defun stenel-helper-install-dir ()
  "Return the runtime-resolved hidden `.noindex' directory for the Helper."
  (expand-file-name "var/stenel.noindex" user-emacs-directory))

(defun stenel-helper-app-path ()
  "Return the runtime-resolved path to `StenelHelper.app'."
  (if (and (stringp stenel-helper-app)
           (not (string-empty-p stenel-helper-app)))
      (expand-file-name stenel-helper-app)
    (expand-file-name "StenelHelper.app"
                      (stenel-helper-install-dir))))

(defun stenel-models-dir-path ()
  "Return the runtime-resolved root directory for ONNX models."
  (if (and (stringp stenel-models-dir)
           (not (string-empty-p stenel-models-dir)))
      (expand-file-name stenel-models-dir)
    (let ((xdg (getenv "XDG_DATA_HOME")))
      (if (and (stringp xdg) (not (string-empty-p xdg)))
          (expand-file-name "stenel/models" xdg)
        (expand-file-name "~/.local/share/stenel/models")))))

(defun stenel-credentials-file-path ()
  "Return the runtime-resolved path to `credentials.env'.
Resolution is strictly runtime and three levels deep: the explicit
`stenel-credentials-file', then `${XDG_CONFIG_HOME:-~/.config}/stenel/`,
then `emacs-speech/', then `emacs-meeting/' (first existing file wins,
defaulting to the `stenel/' path when none exists yet).
Never reads secret contents into Emacs; only checks file existence so the
legacy `emacs-speech' and `emacs-meeting' installations keep working."
  (if (and (stringp stenel-credentials-file)
           (not (string-empty-p stenel-credentials-file)))
      (expand-file-name stenel-credentials-file)
    (let* ((xdg (getenv "XDG_CONFIG_HOME"))
           (cfg-root (if (and (stringp xdg) (not (string-empty-p xdg)))
                         xdg
                       "~/.config"))
           (primary (expand-file-name "stenel/credentials.env" cfg-root))
           (speech (expand-file-name "emacs-speech/credentials.env" cfg-root))
           (meeting (expand-file-name "emacs-meeting/credentials.env" cfg-root)))
      (cond
       ((file-exists-p primary) primary)
       ((file-exists-p speech) speech)
       ((file-exists-p meeting) meeting)
       (t primary)))))

(defun stenel-install--data-root ()
  "Return the XDG data/home root directory used by the MLX runtime."
  (let ((xdg (getenv "XDG_DATA_HOME")))
    (if (and (stringp xdg) (not (string-empty-p xdg)))
        (expand-file-name xdg)
      (expand-file-name "~/.local/share"))))

(defun stenel-install--config-root ()
  "Return the XDG config/home root directory used by `hotwords.txt'."
  (let ((xdg (getenv "XDG_CONFIG_HOME")))
    (if (and (stringp xdg) (not (string-empty-p xdg)))
        (expand-file-name xdg)
      (expand-file-name "~/.config"))))

(defun stenel-mlx-venv-dir-path ()
  "Return the runtime-resolved isolated `uv' venv dir for local MLX ASR.
Honours `STENEL_MLX_VENV_DIR', otherwise
`${XDG_DATA_HOME:-~/.local/share}/stenel/mlx-venv'."
  (let ((override (getenv "STENEL_MLX_VENV_DIR")))
    (if (and (stringp override) (not (string-empty-p override)))
        (expand-file-name override)
      (expand-file-name "stenel/mlx-venv" (stenel-install--data-root)))))

(defun stenel-hotwords-file-path ()
  "Return the runtime-resolved shared hotword list path.
Resolution order: the `stenel-hotwords-file' user option (when bound and
non-empty), then `$STENEL_HOTWORDS_PATH', then
`${XDG_CONFIG_HOME:-~/.config}/stenel/hotwords.txt'.
The `stenel-hotwords-file' option lives in `stenel-core' (loaded after this
leaf module), so it is read through `symbol-value' to keep the DAG acyclic."
  (let ((custom (and (boundp 'stenel-hotwords-file)
                     (symbol-value 'stenel-hotwords-file)))
        (env (getenv "STENEL_HOTWORDS_PATH")))
    (cond
     ((and (stringp custom) (not (string-empty-p custom)))
      (expand-file-name custom))
     ((and (stringp env) (not (string-empty-p env)))
      (expand-file-name env))
     (t
      (expand-file-name "stenel/hotwords.txt" (stenel-install--config-root))))))

(defun stenel-install--locate-el-source (lib-name)
  "Locate `.el' source file for LIB-NAME, piercing `.elc' to straight symlinks."
  (let ((direct (locate-library (concat lib-name ".el") t)))
    (or direct
        (let ((any (locate-library lib-name)))
          (when any
            (if (string-suffix-p ".elc" any)
                (let ((el (concat (substring any 0 -4) ".el")))
                  (if (file-exists-p el) el any))
              any))))))

(defun stenel-install--walk-up-repo-root (start-dir require-helper-source)
  "Walk upward from START-DIR to locate the `stenel' repository root.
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

(defun stenel-package-root (&optional require-helper-source)
  "Locate the physical `stenel' repository root, piercing symlinks.
Uses `(file-truename (locate-library ...))' to pierce `straight/build/'
symlinks back to `straight/repos/stenel/'.
When REQUIRE-HELPER-SOURCE is non-nil, requires `helper/Cargo.toml' to exist."
  (let* ((lib-path (or (stenel-install--locate-el-source "stenel-core")
                       (stenel-install--locate-el-source "stenel-install")
                       (stenel-install--locate-el-source "stenel")))
         (true-path (and lib-path (file-truename lib-path)))
         (true-dir (and true-path (file-name-directory true-path)))
         (raw-dir (and lib-path (file-name-directory lib-path))))
    (or (and true-dir
             (stenel-install--walk-up-repo-root true-dir require-helper-source))
        (and (not require-helper-source)
             raw-dir
             (stenel-install--walk-up-repo-root raw-dir nil))
        (and (not require-helper-source)
             true-dir
             ;; Fallback: parent of `lisp/' when repository metadata files are absent.
             (let ((base (file-name-nondirectory (directory-file-name true-dir))))
               (if (equal base "lisp")
                   (directory-file-name
                    (file-name-directory (directory-file-name true-dir)))
                 (directory-file-name true-dir)))))))

;;; Fast (< 0.1 ms) Readiness & Version Check (Zero Subprocesses)

(defun stenel-install--read-version-file (dir)
  "Read and trim `VERSION' text file inside DIR, or return nil if missing."
  (let ((vfile (expand-file-name "VERSION" dir)))
    (when (file-readable-p vfile)
      (condition-case nil
          (with-temp-buffer
            (insert-file-contents vfile nil 0 64)
            (let ((txt (string-trim (buffer-string))))
              (unless (string-empty-p txt) txt)))
        (error nil)))))

(defun stenel-install--vad-model-present-p (&optional app-path models-dir)
  "Return non-nil if `silero_vad_16k.onnx' is present in MODELS-DIR or APP-PATH."
  (let ((mdir (or models-dir (stenel-models-dir-path)))
        (app (or app-path (stenel-helper-app-path))))
    (or (file-exists-p (expand-file-name "silero_vad_16k.onnx" mdir))
        (file-exists-p (expand-file-name "Contents/Resources/silero_vad_16k.onnx" app)))))

(defun stenel-install--smart-turn-model-present-p (&optional app-path models-dir)
  "Return non-nil if `smart-turn-v3.2-cpu.onnx' is present in MODELS-DIR
or APP-PATH."
  (let ((mdir (or models-dir (stenel-models-dir-path)))
        (app (or app-path (stenel-helper-app-path))))
    (or (file-exists-p (expand-file-name "smart-turn-v3.2-cpu.onnx" mdir))
        (file-exists-p (expand-file-name "Contents/Resources/smart-turn-v3.2-cpu.onnx" app)))))

(defun stenel-install-ready-p ()
  "Return non-nil if Helper `.app' matches expected version and models exist.
Requires `silero_vad_16k.onnx' (VAD) and `smart-turn-v3.2-cpu.onnx' (semantic
end-of-turn) in addition to the Helper executable and `VERSION' file.
Performs only local `file-exists-p' and small `VERSION' text read (< 0.1 ms,
zero subprocesses, zero network)."
  (let* ((app (stenel-helper-app-path))
         (app-dir (file-name-directory (directory-file-name app)))
         (exe (expand-file-name "Contents/MacOS/stenel-helper" app))
         (installed-ver (stenel-install--read-version-file app-dir)))
    (and (file-exists-p exe)
         (equal installed-ver stenel-helper-version)
         (stenel-install--vad-model-present-p app)
         (stenel-install--smart-turn-model-present-p app))))

(defun stenel-install-running-p ()
  "Return non-nil if an async install or source build process is currently active."
  (and (processp stenel-install--active-proc)
       (process-live-p stenel-install--active-proc)))

;;; Pre-Replace Hook Chaining & Async Process Runner

(defun stenel-install--run-before-replace-hooks (hooks on-ready)
  "Run HOOKS sequentially; each hook calls its continuation before the next.
Invokes ON-READY once all hooks complete."
  (if (null hooks)
      (funcall on-ready)
    (funcall (car hooks)
             (lambda ()
               (stenel-install--run-before-replace-hooks
                (cdr hooks) on-ready)))))

(defun stenel-install--prepare-log-buffer (title)
  "Prepare and display `*stenel-install*' buffer with header TITLE."
  (let ((buf (get-buffer-create stenel-install--buffer-name)))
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

(defun stenel-install--append-log (buf text)
  "Append TEXT to install log buffer BUF safely."
  (when (buffer-live-p buf)
    (with-current-buffer buf
      (let ((at-end (= (point) (point-max))))
        (save-excursion
          (goto-char (point-max))
          (insert text))
        (when at-end
          (goto-char (point-max)))))))

(defun stenel-install--start-bash-process (title root script-body &optional on-complete)
  "Run SCRIPT-BODY asynchronously via `/bin/bash -euo pipefail -c' in ROOT.
Streams output into `*stenel-install*'.  Calls ON-COMPLETE with
\(OK-P STATUS-MSG) when finished."
  (when (stenel-install-running-p)
    (user-error "stenel: 已有安装或构建任务正在运行（详见 %s）"
                stenel-install--buffer-name))
  (let* ((buf (stenel-install--prepare-log-buffer title))
         (default-directory (file-name-as-directory root))
         (proc (make-process
                :name "stenel-install"
                :buffer buf
                :command (list "/bin/bash" "-euo" "pipefail" "-c" script-body)
                :connection-type 'pipe
                :noquery t
                :sentinel
                (lambda (p event)
                  (when (memq (process-status p) '(exit signal))
                    (when (eq p stenel-install--active-proc)
                      (setq stenel-install--active-proc nil))
                    (let* ((code (process-exit-status p))
                           (ok (and (eq (process-status p) 'exit) (= code 0)))
                           (trimmed (string-trim event))
                           (msg (if ok
                                    (format "%s完成" title)
                                  (format "%s失败 (%s，exit=%d)" title trimmed code))))
                      (stenel-install--append-log
                       buf (format "\n=== %s ===\n" msg))
                      (message "stenel: %s" msg)
                      (when on-complete
                        (funcall on-complete ok msg))))))))
    (setq stenel-install--active-proc proc)
    proc))

;;; Platform Guard Helper

(defun stenel-install--assert-darwin ()
  "Signal `user-error' on non-macOS platforms."
  (unless (eq system-type 'darwin)
    (user-error "stenel 仅支持 macOS (Apple Silicon)")))

;;; Public Interactive Commands (Plain M-x, Zero Keybindings)

;;;###autoload
(defun stenel-install (&optional on-complete)
  "Asynchronously install `StenelHelper.app' and required ONNX models.
Runs `stenel-install-before-replace-hook' first to ensure no active
recording session is running and any warm idle Helper is shut down cleanly.
Streams output into `*stenel-install*' without blocking Emacs.
Optional ON-COMPLETE is called with (OK-P MESSAGE) upon completion."
  (interactive)
  (stenel-install--assert-darwin)
  (when (stenel-install-running-p)
    (user-error "stenel: 已有安装或构建任务正在运行（详见 %s）"
                stenel-install--buffer-name))
  (let* ((root (or (stenel-package-root nil)
                   (user-error "stenel: 无法定位仓库根目录，请检查安装路径")))
         (install-dir (stenel-helper-install-dir))
         (models-dir (stenel-models-dir-path))
         (install-sh (expand-file-name "scripts/install.sh" root))
         (helper-sh (expand-file-name "scripts/install-helper.sh" root))
         (models-sh (expand-file-name "scripts/download-models.sh" root))
         (cmd
          (cond
           ((file-exists-p install-sh)
            (format "STENEL_INSTALL_DIR=%s STENEL_MODELS_DIR=%s %s"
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
            (user-error "stenel: 在 %s/scripts 下未找到 install.sh 或 install-helper.sh"
                        root)))))
    (stenel-install--run-before-replace-hooks
     stenel-install-before-replace-hook
     (lambda ()
       (message "stenel: 开始后台安装 Helper 与模型（详见 %s）..."
                stenel-install--buffer-name)
       (stenel-install--start-bash-process
        "安装 StenelHelper 与模型" root cmd on-complete)))))

;;;###autoload
(defun stenel-build-from-source (&optional on-complete)
  "Asynchronously build `StenelHelper.app' from local source and install it.
Locates the physical source repository containing `helper/Cargo.toml',
stops any idle Helper via `stenel-install-before-replace-hook', then
runs `fetch-sherpa-onnx.sh' (if needed), `build-app.sh', and
`download-models.sh' in `*stenel-install*' without blocking Emacs."
  (interactive)
  (stenel-install--assert-darwin)
  (when (stenel-install-running-p)
    (user-error "stenel: 已有安装或构建任务正在运行（详见 %s）"
                stenel-install--buffer-name))
  (let* ((root (or (stenel-package-root t)
                   (user-error "stenel: 未找到含 helper/Cargo.toml 的源码仓库根目录")))
         (install-dir (stenel-helper-install-dir))
         (models-dir (stenel-models-dir-path))
         (fetch-sh (expand-file-name "scripts/fetch-sherpa-onnx.sh" root))
         (build-sh (expand-file-name "scripts/build-app.sh" root))
         (install-sh (expand-file-name "scripts/install.sh" root))
         (models-sh (expand-file-name "scripts/download-models.sh" root))
         (sherpa-lib-root (expand-file-name
                           "vendor/sherpa-onnx/lib/libsherpa-onnx-c-api.a" root))
         (sherpa-lib-legacy (expand-file-name
                             "helper/vendor/sherpa-onnx/lib/libsherpa-onnx-c-api.a" root)))
    (unless (file-exists-p build-sh)
      (user-error "stenel: 未找到源码构建脚本 %s" build-sh))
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
        (stenel-install--run-before-replace-hooks
         stenel-install-before-replace-hook
         (lambda ()
           (message "stenel: 开始后台源码构建 Helper（详见 %s）..."
                    stenel-install--buffer-name)
           (stenel-install--start-bash-process
            "源码构建 StenelHelper" root cmd on-complete)))))))

;;; Local MLX (Apple Silicon Metal GPU) Runtime Installer

;;;###autoload
(defun stenel-install-mlx (&optional model)
  "Asynchronously install the optional local MLX `Qwen3-ASR' runtime.
Creates an isolated `uv' virtual environment at
`(stenel-mlx-venv-dir-path)' and pre-downloads the 8-bit MLX weights by
running `scripts/install.sh --mlx' in `*stenel-install*' — completely
non-blocking, reusing the single async install mutex.
Optional MODEL (a `mlx-community' repo or local path) is forwarded as
`--mlx-model MODEL'; interactively, pass a `C-u' prefix argument to prompt
for a custom model repo or local snapshot path.  When nil the script default
\(`stenel-mlx-asr-model') is used."
  (interactive
   (list (when current-prefix-arg
           (read-string "MLX 模型（mlx-community repo 或本地目录）: "
                        (and (boundp 'stenel-mlx-asr-model)
                             (symbol-value 'stenel-mlx-asr-model))))))
  (stenel-install--assert-darwin)
  (when (stenel-install-running-p)
    (user-error "stenel: 已有安装或构建任务正在运行（详见 %s）"
                stenel-install--buffer-name))
  (let* ((root (or (stenel-package-root nil)
                   (user-error "stenel: 无法定位仓库根目录，请检查安装路径")))
         (install-sh (expand-file-name "scripts/install.sh" root))
         (venv-dir (stenel-mlx-venv-dir-path))
         (model-arg (and (stringp model) (not (string-empty-p model)) model)))
    (unless (file-exists-p install-sh)
      (user-error "stenel: 未找到 %s" install-sh))
    (stenel-install--start-bash-process
     "安装本地 MLX Qwen3-ASR 运行时"
     root
     (concat
      (format "STENEL_MLX_VENV_DIR=%s " (shell-quote-argument venv-dir))
      (shell-quote-argument install-sh)
      " --mlx"
      (if model-arg
          (format " --mlx-model %s" (shell-quote-argument model-arg))
        "")))))

;;; Doctor Diagnostics

(defun stenel-doctor--collect-local-summary ()
  "Collect fast local diagnostic facts (paths, files, permissions) as a plist.
Never reads secret contents of `credentials.env' nor any hotword term."
  (let* ((root (stenel-package-root nil))
         (install-dir (stenel-helper-install-dir))
         (app (stenel-helper-app-path))
         (exe (expand-file-name "Contents/MacOS/stenel-helper" app))
         (app-dir (file-name-directory (directory-file-name app)))
         (installed-ver (stenel-install--read-version-file app-dir))
         (models-dir (stenel-models-dir-path))
         (vad-path (expand-file-name "silero_vad_16k.onnx" models-dir))
         (smart-turn-path (expand-file-name "smart-turn-v3.2-cpu.onnx" models-dir))
         (gtcrn-path (expand-file-name "gtcrn_simple.onnx" models-dir))
         (pf-dir (expand-file-name
                  "sherpa-onnx-streaming-paraformer-trilingual-zh-cantonese-en"
                  models-dir))
         (pf-ok (and (file-exists-p (expand-file-name "encoder.int8.onnx" pf-dir))
                     (file-exists-p (expand-file-name "decoder.int8.onnx" pf-dir))
                     (file-exists-p (expand-file-name "tokens.txt" pf-dir))))
         (cred-path (stenel-credentials-file-path))
         (cred-exists (file-exists-p cred-path))
         (cred-readable (and cred-exists (file-readable-p cred-path)))
         (cred-modes (when cred-exists
                       (file-modes cred-path)))
         (mlx-venv-dir (stenel-mlx-venv-dir-path))
         (mlx-python (expand-file-name "bin/python" mlx-venv-dir))
         (mlx-script-candidates
          (delq nil
                (list (expand-file-name "Contents/Resources/stenel-mlx-asr.py" app)
                      (and root (expand-file-name "scripts/stenel-mlx-asr.py" root))
                      (expand-file-name "stenel/stenel-mlx-asr.py"
                                        (stenel-install--data-root)))))
         (mlx-script (cl-find-if #'file-exists-p mlx-script-candidates))
         (hotwords-path (stenel-hotwords-file-path)))
    (list :repo-root root
          :install-dir install-dir
          :helper-app app
          :helper-exe exe
          :helper-exists (file-exists-p exe)
          :expected-version stenel-helper-version
          :installed-version installed-ver
          :version-match (equal installed-ver stenel-helper-version)
          :models-dir models-dir
          :vad-exists (file-exists-p vad-path)
          :smart-turn-exists (file-exists-p smart-turn-path)
          :gtcrn-exists (file-exists-p gtcrn-path)
          :paraformer-exists pf-ok
          :mlx-venv-dir mlx-venv-dir
          :mlx-venv-exists (file-exists-p mlx-python)
          :mlx-script mlx-script
          :mlx-script-exists (and mlx-script t)
          :hotwords-path hotwords-path
          :hotwords-exists (file-exists-p hotwords-path)
          :credentials-path cred-path
          :credentials-exists cred-exists
          :credentials-readable cred-readable
          :credentials-modes cred-modes)))

(defun stenel-doctor--render-buffer (content)
  "Render diagnostic report CONTENT into read-only `*stenel-doctor*'."
  (let ((buf (get-buffer-create stenel-install--doctor-buffer-name)))
    (with-current-buffer buf
      (setq buffer-read-only nil)
      (erase-buffer)
      (insert content)
      (goto-char (point-min))
      (special-mode))
    (unless noninteractive
      (display-buffer buf))
    buf))

(defun stenel-doctor--format-static-section (info)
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
     (format "Stenel Doctor Report (%s)\n"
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
     "[2] Models, Local MLX Runtime & Hotwords\n"
     (format "  Models dir       : %s\n" models-dir)
     (format "  silero_vad_16k   : %s\n"
             (if (plist-get info :vad-exists) "OK" "MISSING"))
     (format "  smart-turn-v3.2  : %s\n"
             (if (plist-get info :smart-turn-exists)
                 "OK"
               "MISSING (mic VAD will fall back to fixed hangover)"))
     (format "  gtcrn_simple     : %s\n"
             (if (plist-get info :gtcrn-exists) "OK" "MISSING (audio will degrade to raw PCM VAD)"))
     (format "  Paraformer INT8  : %s\n"
             (if (plist-get info :paraformer-exists) "OK" "MISSING"))
     (format "  MLX runtime venv : %s (%s)\n"
             (plist-get info :mlx-venv-dir)
             (if (plist-get info :mlx-venv-exists)
                 "OK"
               "MISSING (optional: M-x stenel-install-mlx)"))
     (format "  MLX sidecar script: %s (%s)\n"
             (or (plist-get info :mlx-script) "<not found>")
             (if (plist-get info :mlx-script-exists) "OK" "MISSING"))
     (format "  hotwords file    : %s (%s)\n\n"
             (plist-get info :hotwords-path)
             (if (plist-get info :hotwords-exists)
                 "OK"
               "NOT FOUND (optional shared English proper-noun list)"))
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
(defun stenel-doctor ()
  "Run asynchronous environment diagnostics and display `*stenel-doctor*'.
Checks Helper path/version/codesign/`otool -L', Spotlight `.noindex'
exclusion, model checksums, optional MLX venv/sidecar script and shared
`hotwords.txt' presence, credentials path/readability, and UDS socket."
  (interactive)
  (stenel-install--assert-darwin)
  (when (and (processp stenel-install--doctor-proc)
             (process-live-p stenel-install--doctor-proc))
    (delete-process stenel-install--doctor-proc)
    (setq stenel-install--doctor-proc nil))
  (let* ((info (stenel-doctor--collect-local-summary))
         (header (stenel-doctor--format-static-section info))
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
            (format "  hits=$(mdfind -onlyin %s 'kMDItemFSName == \"*Stenel*\"' 2>/dev/null | wc -l | tr -d ' ')"
                    (shell-quote-argument install-dir))
            "  echo \"  mdfind *Stenel*  : ${hits} (expected 0)\""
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
            "tmp_dir=${STENEL_IPC_SOCKET_DIR:-$(getconf DARWIN_USER_TEMP_DIR)}"
            "sock=\"${tmp_dir%/}/st-v1/s.sock\""
            "sock_bytes=$(printf '%s' \"$sock\" | wc -c | tr -d ' ')"
            "echo \"  UDS socket path  : ${sock} (${sock_bytes} bytes, max 103)\""
            "if [ -S \"$sock\" ]; then"
            "  echo '  Socket state     : LISTENING (warm or active Helper)'"
            "else"
            "  echo '  Socket state     : IDLE (no Helper running, 0 MB RSS)'"
            "fi")
           "\n"))
         (out-buf (generate-new-buffer " *stenel-doctor-out*"))
         (default-directory temporary-file-directory))
    (stenel-doctor--render-buffer
     (concat header "正在异步执行 codesign / otool / mdfind / 模型与 UDS 探测...\n"))
    (setq stenel-install--doctor-proc
          (make-process
           :name "stenel-doctor"
           :buffer out-buf
           :command (list "/bin/bash" "-c" script)
           :connection-type 'pipe
           :noquery t
           :sentinel
           (lambda (p _event)
             (when (memq (process-status p) '(exit signal))
               (when (eq p stenel-install--doctor-proc)
                 (setq stenel-install--doctor-proc nil))
               (let ((dyn (if (buffer-live-p out-buf)
                              (with-current-buffer out-buf (buffer-string))
                            "")))
                 (when (buffer-live-p out-buf)
                   (kill-buffer out-buf))
                 (stenel-doctor--render-buffer (concat header dyn)))))))))

(provide 'stenel-install)
;;; stenel-install.el ends here
