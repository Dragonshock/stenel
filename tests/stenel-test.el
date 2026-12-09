;;; stenel-test.el --- Comprehensive ERT test suite for stenel -*- lexical-binding: t; -*-

;;; Commentary:
;; Automated ERT verification suite covering:
;; 1. Strict 6-file unidirectional acyclic DAG, exact 15 autoloaded commands,
;;    zero default keybindings/minor modes/forbidden forms, zero
;;    `<home>/<name>' in `.el' and compiled `.elc', zero compile/load-time
;;    path baking, and zero startup feature loading.
;; 2. Non-macOS runtime platform guard and simulated `gnu/linux' byte-compile
;;    of all 6 files with `byte-compile-error-on-warn' (6/6 `.elc', 0 warnings).
;; 3. Runtime path single-source resolution, 3-level `credentials.env'
;;    fallback (`stenel' -> `emacs-speech' -> `emacs-meeting'), straight.el
;;    `straight/repos/stenel' symlink piercing, sub-0.1ms `VERSION' check,
;;    async first-start auto-install, pre-replace hook, and `stenel-doctor'.
;; 4. Trilingual 3-way merge engine, canonical left-shift, transitive closure,
;;    zero-width pure-insert overlays, two-level lookup, and 6 merge commands.
;; 5. Unified buffer engine: zero-undo preview, auto-newline without ghost
;;    blank lines, Org 9.8 folded subtree safety, narrowing safety, read-only
;;    rejection & runtime skip, paired undo boundaries, `audio' progressive
;;    two-step `rev=101->102', `drop=true' watermark deletion, bounded FIFO
;;    eviction preserving conflicts, and `mic' `context_snapshot' history.
;; 6. 7-state mutex coordinator, complete mode-line badge matrix (incl. the
;;    local MLX `[MIC·MLX]' / `[AUDIO·MLX]' badges), `stenel-toggle'
;;    last-mode memory, graceful drain / force-stop, warm idle UDS reuse,
;;    `stenel-app' buffer locking, and `kill-emacs-hook'.
;; 7. Real local Python AF_UNIX UDS end-to-end tests over `<dir>/st-v1/s.sock':
;;    binary split multi-byte UTF-8 framing, anti-bug#60088 FIFO ordering,
;;    `hello' version/path mismatch -> `shutdown' -> PID exit wait -> relaunch,
;;    `list_audio_processes', `mic' & `audio' sessions with live mode-line
;;    badges, warm idle silent EOF, and in-flight EOF transparent 1x reconnect.

;;; Code:

(require 'ert)
(require 'cl-lib)
(require 'subr-x)
(require 'org)
(require 'stenel)
(require 'stenel-merge)

(defconst stenel-test--repo-root
  (directory-file-name
   (file-name-directory
    (directory-file-name
     (file-name-directory (or load-file-name buffer-file-name)))))
  "Absolute path to the `stenel' repository root during test runs.")

(defconst stenel-test--lisp-dir
  (expand-file-name "lisp" stenel-test--repo-root)
  "Absolute path to the `lisp/' directory.")

(defconst stenel-test--files
  '("stenel-merge.el"
    "stenel-install.el"
    "stenel-ipc.el"
    "stenel-buffer.el"
    "stenel-core.el"
    "stenel.el")
  "The strict 6-file module set (unidirectional acyclic DAG).")

(defconst stenel-test--commands
  '("stenel-accept-hunk"
    "stenel-reject-hunk"
    "stenel-accept-clean-hunks"
    "stenel-reject-segment"
    "stenel-next-hunk"
    "stenel-prev-hunk"
    "stenel-install"
    "stenel-build-from-source"
    "stenel-install-mlx"
    "stenel-doctor"
    "stenel-mic"
    "stenel-audio"
    "stenel-app"
    "stenel-stop"
    "stenel-toggle")
  "The exact 15 public `;;;###autoload' commands exposed by stenel.")

(defun stenel-test--reset-all ()
  "Reset all global IPC, coordinator, and install state cleanly between tests."
  (stenel-ipc-disconnect)
  (stenel-core--teardown-session)
  (when (and (processp stenel-install--active-proc)
             (process-live-p stenel-install--active-proc))
    (delete-process stenel-install--active-proc))
  (setq stenel-install--active-proc nil
        stenel-ipc--socket-path-override nil
        stenel--skip-helper-launch nil
        stenel--skip-install-check nil
        stenel--current-target nil
        stenel--last-mode nil
        stenel--asr-paused nil
        stenel--asr-backend nil
        stenel-buffer--max-live-segments 32
        stenel-mic-correction-model nil
        stenel-audio-correction-model "deepseek-v4.1-flash-1017"
        stenel-default-mode 'mic
        stenel-asr-backend 'auto
        stenel-mlx-asr-model "mlx-community/Qwen3-ASR-1.7B-8bit"
        stenel-mic-asr-language "zh"
        stenel-audio-asr-language nil
        stenel-hotwords-file nil
        stenel-hotwords nil
        stenel-asr-model "qwen-audio-3.0-asr-flash"))

(defun stenel-test--stenel-requires (src)
  "Return the sorted list of internal `stenel-*' features SRC requires."
  (let ((res nil)
        (pos 0))
    (while (string-match "(require[ \t\n]+'\\(stenel[^ \t\n)]*\\)" src pos)
      (push (match-string 1 src) res)
      (setq pos (match-end 0)))
    (sort res #'string<)))

(defun stenel-test--read-file-string (path)
  "Read entire UTF-8 file contents at PATH as a string."
  (with-temp-buffer
    (insert-file-contents path)
    (buffer-string)))

(defun stenel-test--wait-until (pred &optional timeout-secs)
  "Pump process events until PRED returns non-nil or TIMEOUT-SECS elapses."
  (let ((deadline (+ (float-time) (or timeout-secs 5.0))))
    (while (and (not (funcall pred))
                (< (float-time) deadline))
      (accept-process-output nil 0.02))
    (funcall pred)))

(defmacro stenel-test--with-writable-buffer (name init-text &rest body)
  "Run BODY in a writable buffer NAME with INIT-TEXT and undo enabled."
  (declare (indent 2))
  `(let ((buf (generate-new-buffer ,name)))
     (unwind-protect
         (with-current-buffer buf
           (setq buffer-undo-list nil)
           (when ,init-text
             (insert ,init-text))
           (undo-boundary)
           ,@body)
       (stenel-test--reset-all)
       (when (buffer-live-p buf)
         (kill-buffer buf)))))

;;; 1. Static Hygiene: Strict 6-File Acyclic DAG, 14 Autoloads, Zero Paths

(ert-deftest stenel-test-dag-autoloads-and-hygiene ()
  "Verify strict 6-file DAG, exact 15 autoloads, zero bindings/forbidden forms."
  (let* ((srcs (mapcar (lambda (f)
                         (cons f (stenel-test--read-file-string
                                  (expand-file-name f stenel-test--lisp-dir))))
                       stenel-test--files))
         (merge-src (cdr (assoc "stenel-merge.el" srcs)))
         (inst-src (cdr (assoc "stenel-install.el" srcs)))
         (ipc-src (cdr (assoc "stenel-ipc.el" srcs)))
         (buf-src (cdr (assoc "stenel-buffer.el" srcs)))
         (core-src (cdr (assoc "stenel-core.el" srcs)))
         (entry-src (cdr (assoc "stenel.el" srcs)))
         (home-path-re (concat "/[U]" "sers/[A-Za-z0-9._-]+\\|/[h]" "ome/[A-Za-z0-9._-]+")))

    ;; Exactly 6 files ship in lisp/.
    (should (equal (sort (mapcar #'car srcs) #'string<)
                   (sort (copy-sequence stenel-test--files) #'string<)))
    (should (= (length (directory-files stenel-test--lisp-dir nil "\\.el\\'")) 6))

    ;; Leaf modules: ZERO project-internal requires.
    (dolist (leaf (list merge-src inst-src ipc-src))
      (should-not (stenel-test--stenel-requires leaf)))

    ;; buffer: ONLY requires stenel-merge.
    (should (equal (stenel-test--stenel-requires buf-src) '("stenel-merge")))

    ;; core: ONLY requires ipc, buffer and install (never merge).
    (should (equal (stenel-test--stenel-requires core-src)
                   '("stenel-buffer" "stenel-install" "stenel-ipc")))

    ;; entry point: ONLY requires stenel-core.
    (should (equal (stenel-test--stenel-requires entry-src) '("stenel-core")))
    (should (string-match-p "(provide 'stenel)" entry-src))

    ;; Hygiene across all 6 files.
    (dolist (pair srcs)
      (let ((src (cdr pair)))
        (should-not (string-match-p "\\bdefine-key\\b" src))
        (should-not (string-match-p "\\bkeymap-set\\b" src))
        (should-not (string-match-p "\\bdefvar-keymap\\b" src))
        (should-not (string-match-p "\\bglobal-set-key\\b" src))
        (should-not (string-match-p "\\blocal-set-key\\b" src))
        (should-not (string-match-p "\\bmake-sparse-keymap\\b" src))
        (should-not (string-match-p "\\bkeymap\\b" src))
        (should-not (string-match-p "\\bdefine-minor-mode\\b" src))
        (should-not (string-match-p "\\binhibit-read-only\\b" src))
        (should-not (string-match-p "\\binhibit-modification-hooks\\b" src))
        (should-not (string-match-p "\\borg-fold-show-entry\\b" src))
        (should-not (string-match-p "\\borg-reveal\\b" src))
        (should-not (string-match-p "\\bbuffer-undo-list\\b" src))
        (should-not (string-match-p "\\bwith-silent-modifications\\b" src))
        (should-not (string-match-p "\\beval-when-compile\\b" src))
        (should-not (string-match-p "emacs-video-sub" src))
        (should-not (string-match-p "emacs-speech-" src))
        (should-not (string-match-p home-path-re src))
        ;; Never autoload defgroup / defcustom / defvar / defconst.
        (should-not (string-match-p ";;;###autoload\n(def\\(group\\|custom\\|var\\|const\\)" src))
        ;; Path knobs must never be resolved at compile time.
        (should-not (string-match-p "(defcustom stenel-\\(helper-app\\|models-dir\\|credentials-file\\)[^)]*expand-file-name" src))))

    ;; Extract all ;;;###autoload symbols and assert the exact 15-command set.
    (let ((found-autoloads nil))
      (dolist (pair srcs)
        (let ((src (cdr pair))
              (pos 0))
          (while (string-match ";;;###autoload\n(defun \\([^ \t\n(]+\\)" src pos)
            (push (match-string 1 src) found-autoloads)
            (setq pos (match-end 0)))))
      (should (equal (sort found-autoloads #'string<)
                     (sort (copy-sequence stenel-test--commands) #'string<)))
      (dolist (name stenel-test--commands)
        (should (commandp (intern name)))))

    ;; Wire protocol modes MUST be `mic' / `audio' (Lane 1 Rust SessionMode).
    (should (string-match-p ":mode (if (eq mode 'mic) \"mic\" \"audio\")" core-src))
    (should-not (string-match-p "\"meeting\"\\|\"voice\"" core-src))
    (should (string-match-p "(format \"st-%s-%s-%d\"" core-src))
    (should (string-match-p "(if (eq mode 'mic) \"mic\" \"aud\")" core-src))

    ;; Path defcustoms must default to nil (never baked at compile/load time).
    (should (null (default-value 'stenel-helper-app)))
    (should (null (default-value 'stenel-models-dir)))
    (should (null (default-value 'stenel-credentials-file)))
    (should (equal (default-value 'stenel-asr-model)
                   "qwen-audio-3.0-asr-flash"))
    (should (null (default-value 'stenel-mic-correction-model)))
    (should (equal (default-value 'stenel-audio-correction-model)
                   "deepseek-v4.1-flash-1017"))
    (should (eq (default-value 'stenel-default-mode) 'mic))))

(ert-deftest stenel-test-elc-zero-home-paths-and-zero-startup-load ()
  "Verify 6/6 strict `.elc' compile, zero home paths, and 0 startup features."
  (let* ((tmp-dir (make-temp-file "st-elc-test-" t))
         (home-path-re (concat "/[U]" "sers/[A-Za-z0-9._-]+\\|/[h]" "ome/[A-Za-z0-9._-]+"))
         (emacs-bin (expand-file-name invocation-name invocation-directory)))
    (unwind-protect
        (progn
          ;; Copy lisp/*.el to temp dir and byte-compile under simulated gnu/linux.
          (dolist (f (directory-files stenel-test--lisp-dir t "\\.el\\'"))
            (copy-file f (expand-file-name (file-name-nondirectory f) tmp-dir) t))
          (should (= (length (directory-files tmp-dir nil "\\.el\\'")) 6))
          (let* ((default-directory (file-name-as-directory tmp-dir))
                 (rc (call-process
                      emacs-bin nil nil nil
                      "-Q" "--batch" "-L" tmp-dir
                      "--eval"
                      "(progn (require 'bytecomp) (setq system-type 'gnu/linux byte-compile-error-on-warn t) (dolist (f (directory-files default-directory t \"\\\\.el\\\\'\")) (unless (byte-compile-file f) (kill-emacs 1))))")))
            (should (eql rc 0)))
          ;; Every compiled .elc must exist (6/6) with zero <home>/<name> paths.
          (let ((elcs (directory-files tmp-dir t "\\.elc\\'")))
            (should (= (length elcs) 6))
            (dolist (elc elcs)
              (let ((raw (with-temp-buffer
                           (set-buffer-multibyte nil)
                           (insert-file-contents-literally elc)
                           (buffer-string))))
                (should-not (string-match-p home-path-re raw)))))
          ;; Simulate straight.el autoload-only startup: 0 features loaded!
          (let ((out (with-output-to-string
                       (with-current-buffer standard-output
                         (should
                          (eql 0
                               (call-process
                                emacs-bin nil t nil
                                "-Q" "--batch" "-L" tmp-dir
                                "--eval"
                                (prin1-to-string
                                 '(progn
                                    (autoload 'stenel-mic "stenel" nil t)
                                    (autoload 'stenel-audio "stenel" nil t)
                                    (autoload 'stenel-doctor "stenel-install" nil t)
                                    (autoload 'stenel-accept-hunk "stenel-merge" nil t)
                                    (princ
                                     (format "loaded=%S"
                                             (delq nil
                                                   (mapcar
                                                    (lambda (f) (when (featurep f) f))
                                                    '(stenel stenel-core
                                                            stenel-buffer stenel-ipc
                                                            stenel-install stenel-merge))))))))))))))
            (should (equal out "loaded=nil"))))
      (delete-directory tmp-dir t))))

(ert-deftest stenel-test-require-provides-all-15-commands ()
  "Verify `(require 'stenel)' makes all 15 commands `commandp' and `fboundp'."
  (should (featurep 'stenel))
  (should (featurep 'stenel-core))
  (should (featurep 'stenel-merge))
  (should (featurep 'stenel-install))
  (should (featurep 'stenel-ipc))
  (should (featurep 'stenel-buffer))
  (should (= (length stenel-test--commands) 15))
  (dolist (name stenel-test--commands)
    (let ((sym (intern name)))
      (should (fboundp sym))
      (should (commandp sym))
      (should (interactive-form sym))
      ;; Autoload entries are resolved to the real definitions now.
      (should-not (autoloadp (symbol-function sym))))))

;;; 2. Non-macOS Platform Guard

(ert-deftest stenel-test-non-macos-interception ()
  "Verify every macOS interactive command rejects non-darwin with `user-error'."
  (let ((system-type 'gnu/linux))
    (dolist (cmd '(stenel-mic
                   stenel-audio
                   stenel-app
                   stenel-stop
                   stenel-toggle
                   stenel-install
                   stenel-build-from-source
                   stenel-install-mlx
                   stenel-doctor))
      (should-error (funcall cmd) :type 'user-error))))

;;; 3. Path Single-Source Resolution, Symlink Piercing, Install & Doctor

(ert-deftest stenel-test-paths-symlink-piercing-and-credentials-fallback ()
  "Verify runtime path resolvers, 3-level credentials fallback, and symlink piercing."
  (let* ((tmp (make-temp-file "st-paths-" t))
         (fake-emacs-dir (expand-file-name "emacs.d" tmp))
         (fake-xdg-cfg (expand-file-name "xdg-cfg" tmp))
         (fake-xdg-data (expand-file-name "xdg-data" tmp))
         (user-emacs-directory (file-name-as-directory fake-emacs-dir))
         (stenel-helper-app nil)
         (stenel-models-dir nil)
         (stenel-credentials-file nil)
         (process-environment
          (append (list (concat "XDG_CONFIG_HOME=" fake-xdg-cfg)
                        (concat "XDG_DATA_HOME=" fake-xdg-data))
                  process-environment)))
    (unwind-protect
        (progn
          ;; Hidden .noindex helper dir & StenelHelper.app path.
          (should (equal (stenel-helper-install-dir)
                         (expand-file-name "var/stenel.noindex" fake-emacs-dir)))
          (should (equal (stenel-helper-app-path)
                         (expand-file-name "var/stenel.noindex/StenelHelper.app"
                                           fake-emacs-dir)))
          ;; Unified helper log lives next to the bundle (no ~/Library/Logs drift).
          (should (equal (stenel-ipc--default-log-file)
                         (expand-file-name "var/stenel.noindex/helper.log"
                                           fake-emacs-dir)))
          ;; Models dir respects XDG_DATA_HOME.
          (should (equal (stenel-models-dir-path)
                         (expand-file-name "stenel/models" fake-xdg-data)))
          ;; Credentials fallback: primary missing, fallbacks missing -> primary.
          (let ((primary (expand-file-name "stenel/credentials.env" fake-xdg-cfg))
                (speech (expand-file-name "emacs-speech/credentials.env" fake-xdg-cfg))
                (meeting (expand-file-name "emacs-meeting/credentials.env" fake-xdg-cfg)))
            (should (equal (stenel-credentials-file-path) primary))
            ;; Legacy 2nd level: only emacs-speech exists -> used.
            (make-directory (file-name-directory speech) t)
            (with-temp-file speech (insert "CTAIGW_API_KEY=dummy-speech-key\n"))
            (should (equal (stenel-credentials-file-path) speech))
            ;; Legacy 3rd level: emacs-speech removed, emacs-meeting used.
            (delete-file speech)
            (make-directory (file-name-directory meeting) t)
            (with-temp-file meeting (insert "CTAIGW_API_KEY=dummy-meeting-key\n"))
            (should (equal (stenel-credentials-file-path) meeting))
            ;; Native level wins once present.
            (make-directory (file-name-directory primary) t)
            (with-temp-file primary (insert "CTAIGW_API_KEY=primary-secret\n"))
            (should (equal (stenel-credentials-file-path) primary))
            ;; Explicit defcustom beats the whole chain.
            (let ((stenel-credentials-file (expand-file-name "custom.env" tmp)))
              (should (equal (stenel-credentials-file-path)
                             (expand-file-name "custom.env" tmp)))))

          ;; Simulate straight/repos/stenel vs straight/build/stenel symlinks.
          (let* ((repo-dir (expand-file-name "straight/repos/stenel" tmp))
                 (build-dir (expand-file-name "straight/build/stenel" tmp))
                 (repo-el (expand-file-name "lisp/stenel-core.el" repo-dir))
                 (build-el (expand-file-name "stenel-core.el" build-dir)))
            (make-directory (expand-file-name "lisp" repo-dir) t)
            (make-directory (expand-file-name "scripts" repo-dir) t)
            (make-directory (expand-file-name "helper" repo-dir) t)
            (make-directory build-dir t)
            (with-temp-file (expand-file-name "VERSION" repo-dir) (insert "0.3.0\n"))
            (with-temp-file (expand-file-name "helper/Cargo.toml" repo-dir)
              (insert "[package]\n"))
            (with-temp-file repo-el (insert ";; dummy\n"))
            (make-symbolic-link repo-el build-el)
            (let ((load-path (cons build-dir load-path)))
              (should (equal (file-truename (stenel-package-root t))
                             (file-truename repo-dir)))
              ;; Build-only symlink dir must still pierce back to the repo root.
              (should (equal (file-truename (stenel-package-root))
                             (file-truename repo-dir))))))
      (delete-directory tmp t))))

(ert-deftest stenel-test-install-ready-auto-install-and-doctor ()
  "Verify <0.1ms readiness check, async first-start auto-install, and doctor."
  (let* ((tmp (make-temp-file "st-inst-" t))
         (fake-emacs-dir (expand-file-name "emacs.d" tmp))
         (fake-repo (expand-file-name "repo" tmp))
         (fake-models (expand-file-name "models" tmp))
         (fake-cred (expand-file-name "credentials.env" tmp))
         (user-emacs-directory (file-name-as-directory fake-emacs-dir))
         (stenel-helper-app nil)
         (stenel-models-dir fake-models)
         (stenel-credentials-file fake-cred)
         (system-type 'darwin)
         (connect-called nil))
    (unwind-protect
        (progn
          (make-directory (expand-file-name "scripts" fake-repo) t)
          (with-temp-file (expand-file-name "VERSION" fake-repo)
            (insert stenel-helper-version "\n"))
          (with-temp-file fake-cred
            (insert "CTAIGW_API_KEY=SUPER_SECRET_TOKEN_12345\n"))
          ;; Dummy scripts/install.sh populating Helper + VERSION + VAD model.
          (let ((inst-sh (expand-file-name "scripts/install.sh" fake-repo)))
            (with-temp-file inst-sh
              (insert "#!/bin/bash\n"
                      "set -euo pipefail\n"
                      "mkdir -p \"$STENEL_INSTALL_DIR/StenelHelper.app/Contents/MacOS\"\n"
                      "touch \"$STENEL_INSTALL_DIR/StenelHelper.app/Contents/MacOS/stenel-helper\"\n"
                      (format "printf '%s\\n' > \"$STENEL_INSTALL_DIR/VERSION\"\n"
                              stenel-helper-version)
                      "mkdir -p \"$STENEL_MODELS_DIR\"\n"
                      "touch \"$STENEL_MODELS_DIR/silero_vad_16k.onnx\"\n"
                      "touch \"$STENEL_MODELS_DIR/smart-turn-v3.2-cpu.onnx\"\n"
                      "echo 'INSTALL_DUMMY_OK'\n"))
            (set-file-modes inst-sh #o755))

          ;; Before install: not ready.
          (should-not (stenel-install-ready-p))

          ;; Trigger first-start auto-install on a writable buffer.
          (stenel-test--with-writable-buffer " *st-auto-inst*" "笔记\n"
            (cl-letf (((symbol-function 'stenel-package-root)
                       (lambda (&optional _req) fake-repo))
                      ((symbol-function 'stenel-ipc-connect)
                       (lambda (&rest _args)
                         (setq connect-called t))))
              (stenel-audio)
              (should (eq stenel--state 'installing))
              (should (eq stenel--pending-mode 'audio))
              (should (equal (stenel--mode-line-string) " [STENEL·INSTALL…]"))
              ;; Mutex: a second start during installing must fail.
              (should-error (stenel-mic) :type 'user-error)
              ;; Wait for the async install script then resume into connecting.
              (should (stenel-test--wait-until (lambda () connect-called) 5.0))
              (should (eq stenel--state 'connecting))
              (should (stenel-install-ready-p))
              (let ((ibuf (get-buffer stenel-install--buffer-name)))
                (should (buffer-live-p ibuf))
                (should (string-match-p "INSTALL_DUMMY_OK"
                                        (with-current-buffer ibuf (buffer-string)))))))

          ;; Doctor local summary & formatted report must NEVER leak secrets.
          (cl-letf (((symbol-function 'stenel-package-root)
                     (lambda (&optional _req) fake-repo)))
            (let* ((info (stenel-doctor--collect-local-summary))
                   (text (stenel-doctor--format-static-section info)))
              (should (plist-get info :helper-exists))
              (should (plist-get info :version-match))
              (should (plist-get info :vad-exists))
              (should (plist-get info :smart-turn-exists))
              (should (plist-get info :credentials-readable))
              (should (string-match-p "MATCH" text))
              (should (string-match-p "READABLE" text))
              (should (string-match-p "smart-turn-v3\\.2" text))
              (should-not (string-match-p
                           "MISSING (mic VAD will fall back to fixed hangover)" text))
              (should-not (string-match-p "SUPER_SECRET_TOKEN_12345" text))))

          ;; Removing the Smart Turn model must invalidate readiness (doctor MISSING).
          (let ((smart-turn (expand-file-name "smart-turn-v3.2-cpu.onnx" fake-models)))
            (should (file-exists-p smart-turn))
            (should (stenel-install-ready-p))
            (delete-file smart-turn)
            (should-not (stenel-install-ready-p))
            (cl-letf (((symbol-function 'stenel-package-root)
                       (lambda (&optional _req) fake-repo)))
              (let* ((info (stenel-doctor--collect-local-summary))
                     (text (stenel-doctor--format-static-section info)))
                (should-not (plist-get info :smart-turn-exists))
                (should (string-match-p
                         "MISSING (mic VAD will fall back to fixed hangover)" text))))))
      (when (get-buffer stenel-install--buffer-name)
        (kill-buffer stenel-install--buffer-name))
      (delete-directory tmp t))))

;;; 3b. Local MLX Runtime Paths, Doctor MLX Fields & `stenel-install-mlx'

(ert-deftest stenel-test-mlx-runtime-paths-doctor-and-install-command ()
  "Verify MLX venv/hotwords path resolution, doctor MLX fields, install-mlx."
  (let* ((tmp (make-temp-file "st-mlx-" t))
         (fake-emacs-dir (expand-file-name "emacs.d" tmp))
         (fake-repo (expand-file-name "repo" tmp))
         (fake-xdg-cfg (expand-file-name "xdg-cfg" tmp))
         (fake-xdg-data (expand-file-name "xdg-data" tmp))
         (fake-venv (expand-file-name "stenel/mlx-venv" fake-xdg-data))
         (fake-script (expand-file-name "scripts/stenel-mlx-asr.py" fake-repo))
         (fake-hotwords (expand-file-name "stenel/hotwords.txt" fake-xdg-cfg))
         (user-emacs-directory (file-name-as-directory fake-emacs-dir))
         (stenel-helper-app nil)
         (stenel-models-dir nil)
         (stenel-credentials-file nil)
         (stenel-hotwords-file nil)
         (stenel-hotwords nil)
         (process-environment
          (append (list (concat "XDG_CONFIG_HOME=" fake-xdg-cfg)
                        (concat "XDG_DATA_HOME=" fake-xdg-data)
                        "STENEL_MLX_VENV_DIR="
                        "STENEL_HOTWORDS_PATH=")
                  process-environment)))
    (unwind-protect
        (progn
          ;; Defaults follow XDG: `${XDG_DATA_HOME}/stenel/mlx-venv' and
          ;; `${XDG_CONFIG_HOME}/stenel/hotwords.txt'.
          (should (equal (stenel-mlx-venv-dir-path) fake-venv))
          (should (equal (stenel-hotwords-file-path) fake-hotwords))
          ;; `STENEL_HOTWORDS_PATH' beats the default location.
          (let ((process-environment
                 (cons (concat "STENEL_HOTWORDS_PATH="
                               (expand-file-name "env-hotwords.txt" tmp))
                       process-environment)))
            (should (equal (stenel-hotwords-file-path)
                           (expand-file-name "env-hotwords.txt" tmp))))
          ;; The `stenel-hotwords-file' option beats both.
          (let ((stenel-hotwords-file (expand-file-name "custom-hotwords.txt" tmp)))
            (should (equal (stenel-hotwords-file-path)
                           (expand-file-name "custom-hotwords.txt" tmp))))
          ;; `STENEL_MLX_VENV_DIR' overrides the XDG default.
          (let ((process-environment
                 (cons (concat "STENEL_MLX_VENV_DIR="
                               (expand-file-name "custom-venv" tmp))
                       process-environment)))
            (should (equal (stenel-mlx-venv-dir-path)
                           (expand-file-name "custom-venv" tmp))))

          ;; Populate a fake venv python, sidecar script and hotwords file.
          (make-directory (expand-file-name "bin" fake-venv) t)
          (with-temp-file (expand-file-name "bin/python" fake-venv)
            (insert "# mock python\n"))
          (make-directory (file-name-directory fake-script) t)
          (with-temp-file fake-script (insert "# mock MLX sidecar\n"))
          (with-temp-file (expand-file-name "scripts/install.sh" fake-repo)
            (insert "#!/bin/bash\n"))
          (make-directory (file-name-directory fake-hotwords) t)
          (with-temp-file fake-hotwords
            (insert "# 专有名词\nEmacs, stenel, straight.el\n"))

          (cl-letf (((symbol-function 'stenel-package-root)
                     (lambda (&optional _req) fake-repo)))
            (let* ((info (stenel-doctor--collect-local-summary))
                   (text (stenel-doctor--format-static-section info)))
              (should (equal (plist-get info :mlx-venv-dir) fake-venv))
              (should (plist-get info :mlx-venv-exists))
              (should (equal (plist-get info :mlx-script) fake-script))
              (should (plist-get info :mlx-script-exists))
              (should (equal (plist-get info :hotwords-path) fake-hotwords))
              (should (plist-get info :hotwords-exists))
              ;; Report carries the new diagnostic lines, never the terms.
              (should (string-match-p "MLX runtime" text))
              (should (string-match-p "MLX sidecar script" text))
              (should (string-match-p "hotwords file" text))
              (should (string-match-p (regexp-quote fake-venv) text))
              (should (string-match-p (regexp-quote fake-hotwords) text))
              (should-not (string-match-p "straight\\.el" text))
              (should-not (string-match-p
                           "MISSING (optional: M-x stenel-install-mlx)" text)))

            ;; Missing python/hotwords downgrades to MISSING hints.
            (delete-file (expand-file-name "bin/python" fake-venv))
            (delete-file fake-hotwords)
            (let* ((info (stenel-doctor--collect-local-summary))
                   (text (stenel-doctor--format-static-section info)))
              (should-not (plist-get info :mlx-venv-exists))
              (should-not (plist-get info :hotwords-exists))
              (should (string-match-p
                       "MISSING (optional: M-x stenel-install-mlx)" text))
              (should (string-match-p
                       "NOT FOUND (optional shared English proper-noun list)"
                       text))))

          ;; `stenel-install-mlx' is an autoloaded plain `M-x' command.
          (should (commandp 'stenel-install-mlx))
          (should (interactive-form 'stenel-install-mlx))
          (should (string-match-p
                   ";;;###autoload\n(defun stenel-install-mlx"
                   (stenel-test--read-file-string
                    (expand-file-name "stenel-install.el" stenel-test--lisp-dir))))
          (let ((system-type 'gnu/linux))
            (should-error (stenel-install-mlx) :type 'user-error))

          ;; macOS: forwards `--mlx' (and `--mlx-model MODEL') to install.sh.
          (let ((captured nil))
            (cl-letf (((symbol-function 'stenel-package-root)
                       (lambda (&optional _req) fake-repo))
                      ((symbol-function 'stenel-install--start-bash-process)
                       (lambda (title root body &optional _on-complete)
                         (setq captured (list title root body))
                         'fake-install-proc)))
              (let ((system-type 'darwin))
                (stenel-install-mlx)
                (should (equal (nth 1 captured) fake-repo))
                (should (string-match-p "--mlx" (nth 2 captured)))
                (should-not (string-match-p "--mlx-model" (nth 2 captured)))
                (should (string-match-p
                         (concat "STENEL_MLX_VENV_DIR=" (regexp-quote fake-venv))
                         (nth 2 captured)))
                (setq captured nil)
                (stenel-install-mlx "mlx-community/Qwen3-ASR-1.7B-4bit")
                (should (string-match-p
                         "--mlx-model" (nth 2 captured)))
                (should (string-match-p
                         (regexp-quote "mlx-community/Qwen3-ASR-1.7B-4bit")
                         (nth 2 captured)))))))
      (delete-directory tmp t))))

;;; 4. Trilingual 3-Way Merge Engine & 6 Plain M-x Commands

(ert-deftest stenel-test-merge-engine-and-6-commands ()
  "Verify tokenization, left-shift, clustering, zero-width insert, and 6 commands."
  ;; Tokenization preserves hyphenated/dotted ASCII identifiers and splits CJK.
  (let* ((toks (stenel-merge--tokenize "我们用 qwen-audio-3.0 测一下"))
         (texts (mapcar (lambda (v) (aref v 0)) (append toks nil))))
    (should (equal texts '("我" "们" "用" " " "qwen-audio-3.0" " " "测" "一" "下"))))

  ;; Canonical left-shift for stutter.
  (let ((hunks (stenel-merge-compute-hunks "我我我觉得可以" "我我我觉得行" "我觉得可以")))
    (should (= (length hunks) 1))
    (should (= (stenel-merge--hunk-beg (car hunks)) 0))
    (should (= (stenel-merge--hunk-end (car hunks)) 2))
    (should (equal (stenel-merge--hunk-new-text (car hunks)) ""))
    (should (eq (stenel-merge--hunk-kind (car hunks)) 'clean-suggestion)))

  ;; Leading/trailing pure insertion inside a merged `theirs' op.
  (let ((hunks (stenel-merge-compute-hunks "今天开会" "今天开会了" "嗯，今天开会")))
    (should (= (length hunks) 1))
    (should (= (stenel-merge--hunk-beg (car hunks)) 0))
    (should (= (stenel-merge--hunk-end (car hunks)) 0))
    (should (equal (stenel-merge--hunk-new-text (car hunks)) "嗯，")))

  ;; Same-point newline preservation vs substantive text conflict.
  (let ((h-nl (stenel-merge-compute-hunks "你好世界" "你好\n世界" "你好，世界")))
    (should (= (length h-nl) 1))
    (should (= (stenel-merge--hunk-beg (car h-nl)) 2))
    (should (= (stenel-merge--hunk-end (car h-nl)) 2))
    (should (equal (stenel-merge--hunk-new-text (car h-nl)) "，")))

  ;; Over 60% rewrite -> single segment conflict hunk.
  (let ((h-big (stenel-merge-compute-hunks "一二三四五" "完全不同内容啦啦" "一二三四六")))
    (should (= (length h-big) 1))
    (should (eq (stenel-merge--hunk-kind (car h-big)) 'conflict-suggestion)))

  ;; Mount clean + conflict hunks and exercise all 6 M-x commands + hook cleanup.
  (stenel-test--with-writable-buffer " *st-merge-6*" "今天会议讨论K8s架构的按排\n"
    (let* ((seg-ov (make-overlay 1 15 (current-buffer) t nil))
           (emptied nil))
      (overlay-put seg-ov 'evaporate t)
      (overlay-put seg-ov 'stenel-segment-id "seg-000001")
      ;; base:   "今天会议讨论k8s架构的按排"
      ;; ours:   "今天会议讨论K8s架构的按排" (user capitalized K8s)
      ;; theirs: "今天会议讨论Kubernetes架构的安排。"
      (let ((ovs (stenel-merge-mount-conflict
                  seg-ov "seg-000001" 101
                  "今天会议讨论k8s架构的按排"
                  "今天会议讨论K8s架构的按排"
                  "今天会议讨论Kubernetes架构的安排。"
                  (lambda (sid) (setq emptied sid)))))
        (should (= (length ovs) 2))
        (should (memq #'stenel-merge--after-change after-change-functions))
        ;; Navigate with next-hunk / prev-hunk.
        (goto-char (point-min))
        (stenel-next-hunk)
        (let ((first-pos (point)))
          (stenel-next-hunk)
          (should (> (point) first-pos))
          (stenel-prev-hunk)
          (should (= (point) first-pos)))
        ;; Accept clean hunks only (fixes 按排 -> 安排。, keeps K8s conflict).
        (stenel-accept-clean-hunks)
        (should (equal (buffer-string) "今天会议讨论K8s架构的安排。\n"))
        (should-not emptied)
        ;; Reject the remaining conflict hunk -> finalizes record & drops hooks.
        (goto-char (point-min))
        (stenel-next-hunk)
        (stenel-reject-hunk)
        (should (equal emptied "seg-000001"))
        (should-not (memq #'stenel-merge--after-change after-change-functions))
        (should-not (overlay-buffer seg-ov))))))

;;; 5. Unified Buffer Engine: Audio + Mic Core Behaviors

(ert-deftest stenel-test-buffer-preview-newline-org-fold-and-undo ()
  "Verify zero-undo preview, auto-newline, seg-ov excl. `\\n', Org fold, and undo."
  ;; Auto-newline & zero-undo preview & paired undo-boundary.
  (stenel-test--with-writable-buffer " *st-buf-nl*" "已有标题"
    (goto-char (point-max))
    (let* ((sess (stenel-buffer-create-session "s1" :mode 'audio))
           (undo-before (copy-sequence buffer-undo-list)))
      (stenel-buffer-handle-interim sess "seg-000001" "临时灰字")
      (should (equal (buffer-string) "已有标题"))
      (should (equal buffer-undo-list undo-before))
      (stenel-buffer-handle-final sess "seg-000001" 100 "第一句测试" t)
      (should (equal (buffer-string) "已有标题\n第一句测试\n"))
      ;; seg-ov must NOT include the trailing newline.
      (let* ((seg (gethash "seg-000001" (stenel--session-segments sess)))
             (ov (stenel--segment-overlay seg)))
        (should (equal (buffer-substring-no-properties (overlay-start ov) (overlay-end ov))
                       "第一句测试")))
      ;; Path A correction keeps preview-overlay aligned and leaves clean undo.
      (stenel-buffer-handle-correction sess "seg-000001" 101 "第一句测试" "第一句精修。" t nil nil)
      (should (equal (buffer-string) "已有标题\n第一句精修。\n"))
      (should (= (overlay-start (stenel--session-preview-overlay sess))
                 (marker-position (stenel--session-insert-marker sess))))
      (stenel-buffer-destroy-session sess)))

  ;; Org 9.8 folded subtree: never unexpands on insert or correction.
  (stenel-test--with-writable-buffer " *st-org-fold*"
      "* 折叠标题\n旧正文行\n* 下一个标题\n"
    (org-mode)
    (goto-char (point-min))
    (org-fold-subtree t)
    (should (org-fold-folded-p (line-end-position)))
    (goto-char (line-end-position))
    (let ((sess (stenel-buffer-create-session "s-org" :mode 'mic)))
      (should (stenel-buffer-anchor-folded-p sess))
      (stenel-buffer-handle-interim sess "seg-000001" "折叠中不显示")
      (should-not (overlay-get (stenel--session-preview-overlay sess) 'after-string))
      (stenel-buffer-handle-final sess "seg-000001" 100 "新落盘句子" t)
      ;; Subtree body must remain folded!
      (save-excursion
        (goto-char (point-min))
        (search-forward "新落盘句子")
        (should (org-fold-folded-p (match-beginning 0))))
      (stenel-buffer-handle-correction sess "seg-000001" 101 "新落盘句子" "新落盘精修！" t)
      (save-excursion
        (goto-char (point-min))
        (search-forward "新落盘精修！")
        (should (org-fold-folded-p (match-beginning 0))))
      (stenel-buffer-destroy-session sess))))

(ert-deftest stenel-test-buffer-readonly-narrowing-drop-eviction-and-mic-ctx ()
  "Verify read-only skip, narrowing, audio two-step/drop/FIFO, and mic context."
  ;; Read-only startup rejection & runtime skip.
  (stenel-test--with-writable-buffer " *st-ro*" "初始\n"
    (setq buffer-read-only t)
    (should-error (stenel-buffer-create-session "ro1" :mode 'audio) :type 'user-error)
    (setq buffer-read-only nil)
    (let ((sess (stenel-buffer-create-session "ro2" :mode 'audio)))
      (setq buffer-read-only t)
      (stenel-buffer-handle-final sess "seg-000001" 100 "只读跳过" t)
      (should (equal (buffer-string) "初始\n"))
      (should (= (stenel-buffer-live-seg-overlay-count sess) 0))
      (stenel-buffer-destroy-session sess)))

  ;; Audio mode: progressive rev=101 -> rev=102, watermark drop=true, FIFO cap.
  (stenel-test--with-writable-buffer " *st-audio-feat*" ""
    (let* ((stenel-buffer--max-live-segments 2)
           (sess (stenel-buffer-create-session "v1" :mode 'audio)))
      ;; Seg 1: progressive rev=101 keeps seg-ov alive for rev=102.
      (stenel-buffer-handle-final sess "seg-000001" 100 "草稿一" t)
      (stenel-buffer-handle-correction sess "seg-000001" 101 "草稿一" "云端一" t nil t)
      (should (equal (buffer-string) "云端一\n"))
      (should (gethash "seg-000001" (stenel--session-segments sess)))
      (stenel-buffer-handle-correction sess "seg-000001" 102 "云端一" "精修一。" t nil t)
      (should (equal (buffer-string) "精修一。\n"))
      (should-not (gethash "seg-000001" (stenel--session-segments sess)))

      ;; Seg 2: watermark drop=true on an unmodified segment removes the line.
      (stenel-buffer-handle-final sess "seg-000002" 100 "请订阅点赞关注" t)
      (stenel-buffer-handle-final sess "seg-000003" 100 "保留的下一句" t)
      (should (equal (buffer-string) "精修一。\n请订阅点赞关注\n保留的下一句\n"))
      (stenel-buffer-handle-correction sess "seg-000002" 101 "请订阅点赞关注" "" t t t)
      (should (equal (buffer-string) "精修一。\n保留的下一句\n"))

      ;; Seg 3: a manually edited segment MUST NOT be deleted by drop=true!
      (save-excursion
        (goto-char (point-min))
        (search-forward "保留的下一句")
        (replace-match "我手改的正文"))
      (stenel-buffer-handle-correction sess "seg-000003" 101 "保留的下一句" "" t t t)
      (should (equal (buffer-string) "精修一。\n我手改的正文\n"))

      ;; Bounded FIFO eviction (cap 2) evicts oldest finalized, NEVER conflict.
      (stenel-buffer-handle-final sess "seg-000004" 100 "冲突原句" t)
      (save-excursion
        (goto-char (point-min))
        (search-forward "冲突原句")
        (replace-match "冲突手改"))
      (stenel-buffer-handle-correction sess "seg-000004" 101 "冲突原句" "冲突精修" t nil nil)
      (should (eq (stenel--segment-state
                   (gethash "seg-000004" (stenel--session-segments sess)))
                  'conflict))
      (stenel-buffer-handle-final sess "seg-000005" 100 "句五" t)
      (stenel-buffer-handle-final sess "seg-000006" 100 "句六" t)
      (stenel-buffer-handle-final sess "seg-000007" 100 "句七" t)
      ;; seg-000005 evicted, seg-000004 (conflict) preserved!
      (should-not (gethash "seg-000005" (stenel--session-segments sess)))
      (should (gethash "seg-000004" (stenel--session-segments sess)))
      (should (gethash "seg-000006" (stenel--session-segments sess)))
      (should (gethash "seg-000007" (stenel--session-segments sess)))
      (stenel-buffer-destroy-session sess)))

  ;; Mic mode: initial_context + recent_history + manual edit context_snapshot.
  (stenel-test--with-writable-buffer " *st-mic-ctx*" "议程一\n议程二\n"
    (goto-char (point-max))
    (let* ((snaps nil)
           (sess (stenel-buffer-create-session
                  "m1"
                  :mode 'mic
                  :on-context-snapshot (lambda (vec) (push vec snaps)))))
      (let ((init (stenel-buffer-extract-initial-context sess)))
        (should (= (length init) 2))
        (should (equal (plist-get (aref init 0) :text) "议程一"))
        (should (equal (plist-get (aref init 1) :origin) "user")))
      (stenel-buffer-handle-final sess "seg-000001" 100 "开会内容" t)
      (should (= (length snaps) 1))
      (let ((latest (car snaps)))
        (should (= (length latest) 3))
        (should (equal (plist-get (aref latest 2) :origin) "asr")))
      ;; Narrow away from anchor: anchor-narrowed-p must be true, writes still work.
      (narrow-to-region 1 4)
      (should (stenel-buffer-anchor-narrowed-p sess))
      (stenel-buffer-handle-correction sess "seg-000001" 101 "开会内容" "开会精修。" t)
      (widen)
      (should (equal (buffer-string) "议程一\n议程二\n开会精修。\n"))
      (stenel-buffer-destroy-session sess))))

;;; 6. 7-State Mutex, Mode-Line Badge Matrix, Toggle, Warm Reuse & `stenel-app'

(ert-deftest stenel-test-mode-line-badge-matrix ()
  "Verify every documented mode-line badge (idle/install/conn/pick/start/drain/rec)."
  (let ((stenel--session nil)
        (stenel--asr-paused nil))
    (setq stenel--state 'idle)
    (should (equal (stenel--mode-line-string) ""))

    (dolist (badge-case '((installing " [STENEL·INSTALL…]")
                          (connecting " [STENEL·CONN…]")
                          (picking-app " [AUDIO·PICK…]")))
      (setq stenel--state (car badge-case))
      (should (equal (stenel--mode-line-string) (cadr badge-case))))

    (setq stenel--state 'starting)
    (setq stenel--active-mode 'mic)
    (should (equal (stenel--mode-line-string) " [MIC…]"))
    (setq stenel--active-mode 'audio)
    (should (equal (stenel--mode-line-string) " [AUDIO…]"))

    (setq stenel--state 'draining)
    (setq stenel--active-mode 'mic)
    (should (equal (stenel--mode-line-string) " [MIC·STOP…]"))
    (setq stenel--active-mode 'audio)
    (should (equal (stenel--mode-line-string) " [AUDIO·STOP…]"))

    ;; Mic recording: base AEC / TAP? / OFFLINE + optional tags.
    (setq stenel--state 'recording
          stenel--active-mode 'mic
          stenel-mic-correction-model "corr"
          stenel--corrector-state "ready"
          stenel--tcc-tap "active"
          stenel--offline-local-only nil)
    (should (equal (stenel--mode-line-string) " [MIC·AEC]"))
    (setq stenel--tcc-tap "silent_zero_suspected")
    (should (equal (stenel--mode-line-string) " [MIC·TAP?]"))
    (setq stenel--offline-local-only t)
    (should (equal (stenel--mode-line-string) " [MIC·OFFLINE·TAP?]"))
    ;; Cloud ASR 全局熔断（`asr_paused'）-> `ASR-OFF' 徽标（可叠加 `TAP?'）。
    (setq stenel--offline-local-only nil
          stenel--asr-paused t)
    (should (equal (stenel--mode-line-string) " [MIC·ASR-OFF·TAP?]"))
    (setq stenel--tcc-tap "active")
    (should (equal (stenel--mode-line-string) " [MIC·ASR-OFF]"))
    (setq stenel--asr-paused nil
          stenel-mic-correction-model nil)
    (should (equal (stenel--mode-line-string) " [MIC·AEC·CORR-OFF]"))
    (cl-letf (((symbol-function 'stenel-buffer-anchor-folded-p) (lambda (_s) t))
              ((symbol-function 'stenel-buffer-anchor-narrowed-p) (lambda (_s) t)))
      (setq stenel-mic-correction-model "corr")
      (should (equal (stenel--mode-line-string)
                     " [MIC·AEC·FOLDED·NARROWED]")))

    ;; Audio recording: AUDIO base + optional OFFLINE / SILENT? / WAIT / tags.
    (setq stenel--active-mode 'audio
          stenel-audio-correction-model "corr"
          stenel--corrector-state "ready"
          stenel--tap-state "active")
    (should (equal (stenel--mode-line-string) " [AUDIO]"))
    (setq stenel--tap-state "silent_zero_suspected")
    (should (equal (stenel--mode-line-string) " [AUDIO·SILENT?]"))
    (setq stenel--tap-state "waiting_for_target")
    (should (equal (stenel--mode-line-string) " [AUDIO·WAIT]"))
    (setq stenel--offline-local-only t)
    (should (equal (stenel--mode-line-string) " [AUDIO·OFFLINE·WAIT]"))
    (setq stenel--offline-local-only nil
          stenel--asr-paused t
          stenel--tap-state "active")
    (should (equal (stenel--mode-line-string) " [AUDIO·ASR-OFF]"))
    (setq stenel--offline-local-only t)
    (should (equal (stenel--mode-line-string) " [AUDIO·OFFLINE]"))
    (setq stenel--offline-local-only nil
          stenel--asr-paused nil
          stenel--tap-state nil
          stenel-audio-correction-model nil)
    (should (equal (stenel--mode-line-string) " [AUDIO·CORR-OFF]"))
    (cl-letf (((symbol-function 'stenel-buffer-anchor-folded-p) (lambda (_s) t))
              ((symbol-function 'stenel-buffer-anchor-narrowed-p) (lambda (_s) t)))
      (setq stenel-audio-correction-model "corr")
      (should (equal (stenel--mode-line-string)
                     " [AUDIO·FOLDED·NARROWED]")))
    (stenel-test--reset-all)))

(ert-deftest stenel-test-mode-line-mlx-badge-matrix ()
  "Verify `[MIC·MLX]' / `[MIC·MLX·TAP?]' / `[AUDIO·MLX]' badges and priorities."
  (let ((stenel--session nil)
        (stenel--state 'recording)
        (stenel--active-mode 'mic)
        (stenel-mic-correction-model "corr")
        (stenel-audio-correction-model "corr")
        (stenel--corrector-state "ready")
        (stenel--tcc-tap "active")
        (stenel--tap-state "active")
        (stenel--offline-local-only nil)
        (stenel--asr-paused nil)
        (stenel--asr-backend "mlx"))
    ;; Mic: local Metal GPU backend replaces the AEC badge.
    (should (equal (stenel--mode-line-string) " [MIC·MLX]"))
    ;; `TAP?' stacks onto the MLX base exactly like OFFLINE / ASR-OFF.
    (setq stenel--tcc-tap "silent_zero_suspected")
    (should (equal (stenel--mode-line-string) " [MIC·MLX·TAP?]"))
    ;; OFFLINE / ASR-OFF keep priority over MLX.
    (setq stenel--offline-local-only t)
    (should (equal (stenel--mode-line-string) " [MIC·OFFLINE·TAP?]"))
    (setq stenel--offline-local-only nil
          stenel--asr-paused t)
    (should (equal (stenel--mode-line-string) " [MIC·ASR-OFF·TAP?]"))
    ;; Cloud / pure-local backends keep the classic AEC badge.
    (setq stenel--asr-paused nil
          stenel--tcc-tap "active"
          stenel--asr-backend "cloud")
    (should (equal (stenel--mode-line-string) " [MIC·AEC]"))
    (setq stenel--asr-backend "local_only")
    (should (equal (stenel--mode-line-string) " [MIC·AEC]"))
    (setq stenel--asr-backend nil)
    (should (equal (stenel--mode-line-string) " [MIC·AEC]"))

    ;; Audio: `[AUDIO·MLX]' composes with the anomaly tags.
    (setq stenel--active-mode 'audio
          stenel--asr-backend "mlx")
    (should (equal (stenel--mode-line-string) " [AUDIO·MLX]"))
    (setq stenel--tap-state "waiting_for_target")
    (should (equal (stenel--mode-line-string) " [AUDIO·MLX·WAIT]"))
    (setq stenel--tap-state "active"
          stenel--offline-local-only t)
    (should (equal (stenel--mode-line-string) " [AUDIO·OFFLINE]"))
    (setq stenel--offline-local-only nil
          stenel--asr-paused t)
    (should (equal (stenel--mode-line-string) " [AUDIO·ASR-OFF]"))
    (setq stenel--asr-paused nil
          stenel--asr-backend nil)
    (should (equal (stenel--mode-line-string) " [AUDIO]"))
  (stenel-test--reset-all)))

(ert-deftest stenel-test-asr-backend-status-nonfatal-mlx-and-session-reset ()
  "Verify `asr_backend' status ingestion, non-fatal `mlx_unavailable' & resets."
  (stenel-test--with-writable-buffer " *st-asr-backend*" "笔记\n"
    (let ((system-type 'darwin)
          (sent nil)
          (stenel-mic-correction-model "corr"))
      (cl-letf (((symbol-function 'stenel-ipc-send)
                 (lambda (obj) (push obj sent) t))
                ((symbol-function 'stenel-ipc-set-idle-p) #'ignore))
        (stenel-core--begin-session (current-buffer) (point) 'mic nil)
        ;; A new session always starts with an unknown backend.
        (should-not stenel--asr-backend)
        (let ((sid stenel--session-id))
          (stenel-core--handle-event
           (list :type "status" :session_id sid :state "recording"
                 :tcc_tap "active" :corrector_state "ready"
                 :offline_local_only :false))
          ;; Absent field must not clobber the state.
          (should-not stenel--asr-backend)
          (should (equal (stenel--mode-line-string) " [MIC·AEC]"))
          ;; Helper reports the local MLX backend -> `[MIC·MLX]'.
          (stenel-core--handle-event
           (list :type "status" :session_id sid :state "recording"
                 :asr_backend "mlx"))
          (should (equal stenel--asr-backend "mlx"))
          (should (equal (stenel--mode-line-string) " [MIC·MLX]"))
          ;; An empty string never overwrites a known backend.
          (stenel-core--handle-event
           (list :type "status" :session_id sid :state "recording"
                 :asr_backend ""))
          (should (equal stenel--asr-backend "mlx"))
          ;; `mlx_unavailable' is non-fatal: no `ASR-OFF', session keeps running.
          (stenel-core--handle-event
           (list :type "error" :session_id sid :code "mlx_unavailable"
                 :fatal :false :message "local MLX not installed"))
          (should-not stenel--asr-paused)
          (should-not stenel--asr-backend)
          (should (eq stenel--state 'recording))
          (should (equal (stenel--mode-line-string) " [MIC·AEC]"))
          ;; Teardown resets the reported backend.
          (setq stenel--asr-backend "mlx")
          (stenel-core--teardown-session)
          (should-not stenel--asr-backend)
          (should (equal (stenel--mode-line-string) ""))
          ;; Killing the target buffer resets it too.
          (stenel-core--begin-session (current-buffer) (point) 'mic nil)
          (setq stenel--asr-backend "mlx")
          (kill-buffer (current-buffer))
          (should-not stenel--asr-backend)
          (should (eq stenel--state 'idle)))
      )))
  (stenel-test--reset-all))

(ert-deftest stenel-test-start-session-asr-backend-language-hotwords ()
  "Verify `start_session' ASR serialization of backend/language/hotwords."
  (stenel-test--with-writable-buffer " *st-asr-cfg*" "笔记\n"
    (let ((system-type 'darwin)
          (sent nil)
          (stenel-asr-model "qwen-audio-3.0-asr-flash")
          (stenel-asr-backend 'auto)
          (stenel-mlx-asr-model "mlx-community/Qwen3-ASR-1.7B-8bit")
          (stenel-mic-asr-language "zh")
          (stenel-audio-asr-language nil)
          (stenel-hotwords-file nil)
          (stenel-hotwords nil))
      (cl-letf (((symbol-function 'stenel-ipc-send)
                 (lambda (obj) (push obj sent) t))
                ((symbol-function 'stenel-ipc-set-idle-p) #'ignore))
        ;; (a) `mic' defaults: auto + 8-bit MLX model + Mandarin-first `zh'.
        (stenel-core--begin-session (current-buffer) (point) 'mic nil)
        (let* ((cmd (car sent))
               (asr (plist-get cmd :asr))
               (json (json-serialize cmd :null-object nil :false-object :false)))
          (should (equal (plist-get cmd :type) "start_session"))
          (should (equal (plist-get cmd :mode) "mic"))
          (should (equal (plist-get asr :model) "qwen-audio-3.0-asr-flash"))
          (should (equal (plist-get asr :backend) "auto"))
          (should (equal (plist-get asr :mlx_model)
                         "mlx-community/Qwen3-ASR-1.7B-8bit"))
          (should (equal (plist-get asr :language) "zh"))
          ;; Optional knobs stay absent when unconfigured (backward compatible).
          (should-not (plist-member asr :hotwords))
          (should-not (plist-member asr :hotwords_path))
          (should (string-match-p "\"backend\":\"auto\"" json))
          (should (string-match-p "\"language\":\"zh\"" json))
          (should (string-match-p
                   "\"mlx_model\":\"mlx-community/Qwen3-ASR-1.7B-8bit\"" json)))

        ;; (b) `audio' default omits `language' entirely (auto-detect).
        (stenel-core--teardown-session)
        (setq sent nil)
        (stenel-core--begin-session (current-buffer) (point) 'audio
                                    '(:mode "global_exclude_self"))
        (let ((asr (plist-get (car sent) :asr)))
          (should (equal (plist-get (car sent) :mode) "audio"))
          (should-not (plist-member asr :language)))

        ;; (c) Explicit cloud + language + hotwords file + inline terms.
        (stenel-core--teardown-session)
        (setq sent nil
              stenel-asr-backend 'cloud
              stenel-audio-asr-language "en"
              stenel-hotwords-file "~/.config/stenel/hotwords.txt"
              stenel-hotwords '("Emacs" "stenel"))
        (stenel-core--begin-session (current-buffer) (point) 'audio
                                    '(:mode "global_exclude_self"))
        (let* ((cmd (car sent))
               (asr (plist-get cmd :asr))
               (json (json-serialize cmd :null-object nil :false-object :false)))
          (should (equal (plist-get asr :backend) "cloud"))
          (should (equal (plist-get asr :language) "en"))
          (should (equal (plist-get asr :hotwords_path)
                         (expand-file-name "~/.config/stenel/hotwords.txt")))
          (should (equal (plist-get asr :hotwords) ["Emacs" "stenel"]))
          (should (string-match-p "\"backend\":\"cloud\"" json))
          (should (string-match-p
                   (regexp-quote "\"hotwords\":[\"Emacs\",\"stenel\"]") json))
          ;; Only the hotword PATH is forwarded; no credentials ever travel.
          (should (stringp (plist-get cmd :credentials_path))))

        ;; (d) `mlx' backend plus a nil language => no `language' key.
        (stenel-core--teardown-session)
        (setq sent nil
              stenel-asr-backend 'mlx
              stenel-audio-asr-language nil
              stenel-hotwords-file nil
              stenel-hotwords nil)
        (stenel-core--begin-session (current-buffer) (point) 'audio
                                    '(:mode "global_exclude_self"))
        (let ((asr (plist-get (car sent) :asr)))
          (should (equal (plist-get asr :backend) "mlx"))
          (should-not (plist-member asr :language))))
      (stenel-test--reset-all))))

(ert-deftest stenel-test-toggle-last-mode-and-default-mode ()
  "Verify `stenel-toggle' idle default (`mic'), last-mode memory, and stop path."
  (let ((system-type 'darwin)
        (started nil)
        (stopped 0))
    (cl-letf (((symbol-function 'stenel-core-start)
               (lambda (mode) (push mode started)))
              ((symbol-function 'stenel-core-stop)
               (lambda () (cl-incf stopped))))
      ;; Idle with no history -> `stenel-default-mode' (`mic').
      (setq stenel--state 'idle
            stenel--last-mode nil
            stenel-default-mode 'mic)
      (stenel-toggle)
      (should (equal started '(mic)))
      ;; Remembers the last started mode (`audio').
      (setq stenel--last-mode 'audio)
      (stenel-toggle)
      (should (equal started '(audio mic)))
      ;; Changing the user option is honoured when nothing ran yet.
      (setq stenel--last-mode nil
            stenel-default-mode 'audio)
      (stenel-toggle)
      (should (equal started '(audio audio mic)))
      ;; Not idle -> toggle stops instead of starting.
      (setq stenel--state 'recording
            stenel--active-mode 'mic)
      (stenel-toggle)
      (should (= stopped 1))
      (should (equal started '(audio audio mic)))
      (setq stenel--state 'idle
            stenel--last-mode 'audio
            stenel-default-mode 'mic)))
  (stenel-test--reset-all))

(ert-deftest stenel-test-core-mutex-badges-draining-and-warm-reuse ()
  "Verify mutex, badge updates, drain guard, warm idle reuse, and kill hook."
  (let ((system-type 'darwin)
        (sent-cmds nil)
        (connected t)
        (idle-flags nil)
        (disconnect-called 0)
        (log-file-seen nil))
    (stenel-test--with-writable-buffer " *st-core*" "笔记\n"
      (setq stenel--skip-install-check t)
      (cl-letf (((symbol-function 'stenel-ipc-connected-p) (lambda () connected))
                ((symbol-function 'stenel-ipc-set-idle-p)
                 (lambda (flag) (push flag idle-flags)))
                ((symbol-function 'stenel-ipc-send)
                 (lambda (obj) (push obj sent-cmds) t))
                ((symbol-function 'stenel-ipc-disconnect)
                 (lambda () (setq connected nil) (cl-incf disconnect-called))))
        ;; Idle badge must be "".
        (should (equal (stenel--mode-line-string) ""))

        ;; Start a mic session on the warm connection.
        (stenel-mic)
        (should (eq stenel--state 'starting))
        (should (eq stenel--active-mode 'mic))
        (should (eq stenel--last-mode 'mic))
        (should (equal (stenel--mode-line-string) " [MIC…]"))
        (should (string-prefix-p "st-mic-" stenel--session-id))
        (let ((start-cmd (car sent-cmds)))
          (should (equal (plist-get start-cmd :type) "start_session"))
          (should (equal (plist-get start-cmd :mode) "mic"))
          (should (stringp (plist-get start-cmd :models_dir)))
          (should (stringp (plist-get start-cmd :credentials_path))))

        ;; Mutex: cannot start audio while mic is active; stop is never mismatched.
        (should-error (stenel-audio) :type 'user-error)

        ;; Recording & offline badges.
        (let ((sid stenel--session-id))
          (stenel-core--handle-event
           (list :type "status" :session_id sid :state "recording"
                 :tcc_tap "active" :corrector_state "disabled" :offline_local_only :false))
          (should (equal (stenel--mode-line-string) " [MIC·AEC·CORR-OFF]"))

          (stenel-core--handle-event
           (list :type "error" :session_id sid :code "offline_degraded"
                 :fatal :false :message "离线模式"))
          (should (equal (stenel--mode-line-string) " [MIC·OFFLINE]"))

          ;; Stop -> monotonic draining (late recording status ignored).
          (stenel-stop)
          (should (eq stenel--state 'draining))
          (should (equal (stenel--mode-line-string) " [MIC·STOP…]"))
          (stenel-core--handle-event
           (list :type "status" :session_id sid :state "recording"))
          (should (eq stenel--state 'draining))

          ;; Status stopped -> teardown, KEEP UDS warm (`idle-p = t'), no disconnect.
          (stenel-core--handle-event
           (list :type "status" :session_id sid :state "stopped"))
          (should (eq stenel--state 'idle))
          (should (equal (stenel--mode-line-string) ""))
          (should (= disconnect-called 0))
          (should (eq (car idle-flags) t))

          ;; Warm switch directly to audio mode on the same UDS!
          (stenel-audio)
          (should (eq stenel--active-mode 'audio))
          (should (eq stenel--last-mode 'audio))
          (should (string-prefix-p "st-aud-" stenel--session-id))
          (let ((v-sid stenel--session-id))
            (stenel-core--handle-event
             (list :type "status" :session_id v-sid :state "recording"
                   :tap_state "waiting_for_target" :corrector_state "ready"))
            (should (equal (stenel--mode-line-string) " [AUDIO·WAIT]"))
            ;; Double-stop forces an immediate stop (`drain_corrections: :false').
            (stenel-stop)
            (should (eq stenel--state 'draining))
            (stenel-stop)
            (should (eq stenel--state 'idle))
            (should (eq (plist-get (car sent-cmds) :drain_corrections) :false))))
        ;; `stenel-core--proceed-after-ready' forwards the unified helper log path.
        (cl-letf (((symbol-function 'stenel-ipc-connected-p) (lambda () nil))
                  ((symbol-function 'stenel-ipc-connect)
                   (lambda (_app _ver _on-conn _on-ev _on-disc &optional _skip log)
                     (setq log-file-seen log))))
          (setq stenel--state 'idle)
          (stenel-mic)
          (should (equal log-file-seen
                         (expand-file-name "helper.log" (stenel-helper-install-dir)))))

        ;; kill-emacs-hook must disconnect even when idle.
        (setq disconnect-called 0)
        (stenel-core--on-kill-emacs)
        (should (= disconnect-called 1))))))

(ert-deftest stenel-test-start-for-app-locks-original-buffer ()
  "Verify `stenel-app' locks the original buffer & point across `completing-read'."
  (let ((system-type 'darwin)
        (other-buf (generate-new-buffer " *st-other*"))
        (sent-cmds nil))
    (unwind-protect
        (stenel-test--with-writable-buffer " *st-target*" "视频标题\n"
          (goto-char (point-max))
          (let ((orig-buf (current-buffer)))
            (setq stenel--skip-install-check t)
            (cl-letf (((symbol-function 'stenel-ipc-connected-p) (lambda () t))
                      ((symbol-function 'stenel-ipc-set-idle-p) #'ignore)
                      ((symbol-function 'stenel-ipc-send)
                       (lambda (obj) (push obj sent-cmds) t))
                      ((symbol-function 'stenel-ipc-list-audio-processes)
                       (lambda (on-result &rest _args)
                         (with-current-buffer other-buf
                           (funcall on-result
                                    (list (list :pid 4321
                                                :bundle_id "com.google.Chrome"
                                                :name "Google Chrome"
                                                :is_running_output t))))))
                      ((symbol-function 'completing-read)
                       (lambda (_prompt collection &rest _args)
                         (car collection))))
              (stenel-app)
              (should (eq stenel--state 'starting))
              (should (eq (stenel--session-target-buffer stenel--session)
                          orig-buf))
              (let ((cmd (car sent-cmds)))
                (should (equal (plist-get cmd :mode) "audio"))
                (should (equal (plist-get (plist-get cmd :target) :mode) "bundle_ids"))
                (should (equal (plist-get (plist-get cmd :target) :bundle_ids)
                               ["com.google.Chrome"])))
              (stenel-stop))))
      (when (buffer-live-p other-buf)
        (kill-buffer other-buf)))))

;;; 7. IPC Socket Path, Launch Command, FIFO Reentrancy & Real Python UDS E2E

(ert-deftest stenel-test-ipc-path-launch-args-and-fifo-order ()
  "Verify `st-v1/s.sock' <= 103 B, safe `open -g -a --args --log-file', and FIFO."
  ;; Path assertion > 103 bytes raises an error.
  (let ((stenel-ipc--socket-path-override (concat "/" (make-string 105 ?a))))
    (should-error (stenel-ipc-socket-path)))

  ;; STENEL_IPC_SOCKET_DIR override produces `<dir>/st-v1/s.sock'.
  (let ((stenel-ipc--socket-path-override nil)
        (process-environment (cons "STENEL_IPC_SOCKET_DIR=/tmp/st-test"
                                   process-environment)))
    (should (equal (stenel-ipc-socket-path) "/tmp/st-test/st-v1/s.sock")))

  ;; Launch MUST use `open -g -a (file-truename app) --args --log-file ...' (0 secrets).
  (let* ((tmp (make-temp-file "st-launch-" t))
         (real-app (expand-file-name "RealHelper.app" tmp))
         (link-app (expand-file-name "LinkHelper.app" tmp))
         (captured-cmd nil))
    (unwind-protect
        (progn
          (make-directory real-app t)
          (make-symbolic-link real-app link-app)
          (cl-letf (((symbol-function 'make-process)
                     (lambda (&rest plist)
                       (setq captured-cmd (plist-get plist :command))
                       nil)))
            (stenel-ipc--launch-helper link-app "/tmp/test-helper.log")
            (should (equal captured-cmd
                           (list "open" "-g" "-a" (file-truename real-app)
                                 "--args" "--log-file" "/tmp/test-helper.log")))))
      (delete-directory tmp t)))

  ;; Anti-bug#60088 FIFO order under reentrant filter delivery.
  (let* ((events nil)
         (dummy-proc (make-process :name "st-fifo-dummy"
                                   :command (list "true")
                                   :noquery t)))
    (unwind-protect
        (progn
          (stenel-ipc--init-proc-state dummy-proc)
          (setq stenel-ipc--active-proc dummy-proc
                stenel-ipc--on-event
                (lambda (msg)
                  (let ((seq (plist-get msg :seq)))
                    (push seq events)
                    ;; Trigger a reentrant filter call during event #1!
                    (when (= seq 1)
                      (stenel-ipc--filter
                       dummy-proc
                       (encode-coding-string "{\"type\":\"t\",\"seq\":3}\n" 'utf-8-unix))))))
          (stenel-ipc--filter
           dummy-proc
           (encode-coding-string
            "{\"type\":\"t\",\"seq\":1}\n{\"type\":\"t\",\"seq\":2}\n"
            'utf-8-unix))
          (should (equal (nreverse events) '(1 2 3))))
      (stenel-ipc-disconnect))))

(ert-deftest stenel-test-e2e-real-uds-split-utf8-hello-mismatch-and-idle ()
  "Real Python AF_UNIX UDS E2E over `<dir>/st-v1/s.sock':
1. Version mismatch in `hello_ack' -> client sends `shutdown(version_mismatch)',
   waits for old PID exit + socket removal, relaunches and reconnects.
2. Split multi-byte UTF-8 JSON across socket reads decodes without corruption.
3. `list_audio_processes' async RPC succeeds.
4. Warm idle EOF closes silently without error."
  (let* ((tmp-dir (make-temp-file "st-uds-" t))
         (sock-dir (expand-file-name "st-v1" tmp-dir))
         (sock-path (expand-file-name "s.sock" sock-dir))
         (fake-app (expand-file-name "StenelHelper.app" tmp-dir))
         (fake-exe (expand-file-name "Contents/MacOS/stenel-helper" fake-app))
         (py-script (expand-file-name "mock_helper.py" tmp-dir))
         (relaunch-count 0)
         (connected-count 0)
         (disconnect-reasons nil)
         (received-events nil)
         (rpc-procs nil)
         (py-proc nil)
         (process-environment
          (cons (concat "STENEL_IPC_SOCKET_DIR=" tmp-dir) process-environment)))
    (unwind-protect
        (progn
          (make-directory sock-dir t)
          (make-directory (file-name-directory fake-exe) t)
          (with-temp-file fake-exe (insert "#!/bin/sh\n"))
          (with-temp-file py-script
            (insert
             "import json, os, socket, sys, time\n"
             "sock_path = sys.argv[1]\n"
             "exe_path = sys.argv[2]\n"
             "mode = sys.argv[3]\n"
             "sock_dir = os.path.dirname(sock_path)\n"
             "os.makedirs(sock_dir, exist_ok=True)\n"
             "if os.path.exists(sock_path):\n"
             "    os.unlink(sock_path)\n"
             "srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
             "srv.bind(sock_path)\n"
             "srv.listen(4)\n"
             "conn, _ = srv.accept()\n"
             "f = conn.makefile('rwb', buffering=0)\n"
             "def recv_msg():\n"
             "    line = f.readline()\n"
             "    return json.loads(line.decode('utf-8')) if line else None\n"
             "def send_msg(obj, split_utf8=False):\n"
             "    raw = (json.dumps(obj, ensure_ascii=False) + '\\n').encode('utf-8')\n"
             "    if split_utf8:\n"
             "        # Split right inside a 3-byte Chinese UTF-8 character!\n"
             "        idx = raw.find('粤'.encode('utf-8')) + 1\n"
             "        conn.sendall(raw[:idx])\n"
             "        time.sleep(0.03)\n"
             "        conn.sendall(raw[idx:])\n"
             "    else:\n"
             "        conn.sendall(raw)\n"
             "if mode == 'old':\n"
             "    hello = recv_msg()\n"
             "    send_msg({'type': 'hello_ack', 'req_id': hello['req_id'], 'protocol_version': 1,\n"
             "              'helper_version': '0.0.1', 'executable_path': '/tmp/old/exe',\n"
             "              'pid': os.getpid(), 'state': 'idle', 'active_mode': None})\n"
             "    sd = recv_msg()\n"
             "    if sd and sd.get('type') == 'shutdown' and sd.get('reason') == 'version_mismatch':\n"
             "        send_msg({'type': 'shutdown_ack', 'req_id': sd['req_id'], 'ok': True})\n"
             "    conn.close()\n"
             "    srv.close()\n"
             "    if os.path.exists(sock_path):\n"
             "        os.unlink(sock_path)\n"
             "    sys.exit(0)\n"
             "else:\n"
             "    hello = recv_msg()\n"
             "    send_msg({'type': 'hello_ack', 'req_id': hello['req_id'], 'protocol_version': 1,\n"
             "              'helper_version': '0.3.0', 'executable_path': exe_path,\n"
             "              'pid': os.getpid(), 'state': 'idle', 'active_mode': None})\n"
             "    req = recv_msg()\n"
             "    if req and req.get('type') == 'list_audio_processes':\n"
             "        send_msg({'type': 'audio_processes', 'req_id': req['req_id'],\n"
             "                  'processes': [{'pid': 99, 'bundle_id': 'org.mpv', 'name': 'mpv'}]})\n"
             "    # Split multi-byte UTF-8 Chinese/Cantonese interim event.\n"
             "    send_msg({'type': 'interim', 'session_id': 's1', 'segment_id': 'seg-000001',\n"
             "              'revision': 0, 'text': '你好粤语测试🚀'}, split_utf8=True)\n"
             "    # Wait briefly then close the socket to simulate the 60 s idle self-exit.\n"
             "    time.sleep(0.25)\n"
             "    conn.close()\n"
             "    srv.close()\n"
             "    if os.path.exists(sock_path):\n"
             "        os.unlink(sock_path)\n"))

          ;; Start the OLD server with a mismatched helper version 0.0.1.
          (setq py-proc (make-process :name "st-py-old"
                                      :command (list "python3" py-script sock-path fake-exe "old")
                                      :noquery t))
          (should (stenel-test--wait-until (lambda () (file-exists-p sock-path)) 3.0))

          (cl-letf (((symbol-function 'stenel-ipc--launch-helper)
                     (lambda (_app &optional _log)
                       (cl-incf relaunch-count)
                       ;; Spawn the NEW server with the matching version/exe path.
                       (setq py-proc
                             (make-process
                              :name "st-py-new"
                              :command (list "python3" py-script sock-path fake-exe "new")
                              :noquery t)))))
            (stenel-ipc-connect
             fake-app
             "0.3.0"
             (lambda () (cl-incf connected-count))
             (lambda (msg) (push msg received-events))
             (lambda (reason) (push reason disconnect-reasons))
             nil)

            ;; Mismatch shutdown -> PID exit -> relaunch -> matching hello_ack!
            (should (stenel-test--wait-until (lambda () (= connected-count 1)) 5.0))
            (should (= relaunch-count 1))
            (should (null disconnect-reasons))
            (should (equal stenel-ipc--helper-version "0.3.0"))

            ;; `list_audio_processes' RPC + split multi-byte UTF-8 frame.
            (stenel-ipc-list-audio-processes
             (lambda (procs) (setq rpc-procs procs)))
            (should (stenel-test--wait-until
                     (lambda ()
                       (and rpc-procs
                            (cl-find-if (lambda (m) (equal (plist-get m :type) "interim"))
                                        received-events)))
                     4.0))
            (should (equal (plist-get (car rpc-procs) :bundle_id) "org.mpv"))
            (let ((interim (cl-find-if (lambda (m) (equal (plist-get m :type) "interim"))
                                       received-events)))
              (should interim)
              (should (equal (plist-get interim :text) "你好粤语测试🚀")))

            ;; Warm idle: when the server closes the socket, NO error fires!
            (stenel-ipc-set-idle-p t)
            (should (stenel-test--wait-until
                     (lambda () (not (stenel-ipc-connected-p)))
                     4.0))
            (should (null disconnect-reasons))))
      (stenel-test--reset-all)
      (when (and (processp py-proc) (process-live-p py-proc))
        (delete-process py-proc))
      (delete-directory tmp-dir t))))

(ert-deftest stenel-test-e2e-core-mic-audio-sessions-and-badges ()
  "Real Python UDS E2E: full mic + audio sessions and live mode-line badges."
  (let* ((tmp-dir (make-temp-file "st-uds-core-" t))
         (sock-dir (expand-file-name "st-v1" tmp-dir))
         (sock-path (expand-file-name "s.sock" sock-dir))
         (modes-file (expand-file-name "modes.txt" tmp-dir))
         (fake-app (expand-file-name "StenelHelper.app" tmp-dir))
         (fake-exe (expand-file-name "Contents/MacOS/stenel-helper" fake-app))
         (py-script (expand-file-name "mock_core.py" tmp-dir))
         (system-type 'darwin)
         (py-proc nil)
         (stenel-mic-correction-model "corr-model")
         (stenel-audio-correction-model "corr-model")
         (process-environment
          (cons (concat "STENEL_IPC_SOCKET_DIR=" tmp-dir) process-environment)))
    (unwind-protect
        (stenel-test--with-writable-buffer " *st-e2e-core*" "会议记录\n"
          (goto-char (point-max))
          (make-directory sock-dir t)
          (make-directory (file-name-directory fake-exe) t)
          (with-temp-file fake-exe (insert "#!/bin/sh\n"))
          (with-temp-file py-script
            (insert
             "import json, os, socket, sys, time\n"
             "sock_path, exe_path, modes_file = sys.argv[1], sys.argv[2], sys.argv[3]\n"
             "os.makedirs(os.path.dirname(sock_path), exist_ok=True)\n"
             "if os.path.exists(sock_path):\n"
             "    os.unlink(sock_path)\n"
             "srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
             "srv.bind(sock_path)\n"
             "srv.listen(4)\n"
             "conn, _ = srv.accept()\n"
             "f = conn.makefile('rwb', buffering=0)\n"
             "def recv_msg():\n"
             "    line = f.readline()\n"
             "    return json.loads(line.decode('utf-8')) if line else None\n"
             "def send_msg(obj):\n"
             "    conn.sendall((json.dumps(obj, ensure_ascii=False) + '\\n').encode('utf-8'))\n"
             "hello = recv_msg()\n"
             "send_msg({'type': 'hello_ack', 'req_id': hello['req_id'], 'protocol_version': 1,\n"
             "          'helper_version': '0.3.0', 'executable_path': exe_path,\n"
             "          'pid': os.getpid(), 'state': 'idle', 'active_mode': None})\n"
             "while True:\n"
             "    msg = recv_msg()\n"
             "    if msg is None:\n"
             "        break\n"
             "    kind = msg.get('type')\n"
             "    if kind == 'start_session':\n"
             "        with open(modes_file, 'a') as fh:\n"
             "            fh.write(msg.get('mode', '?') + '\\n')\n"
             "        send_msg({'type': 'status', 'session_id': msg['session_id'],\n"
             "                  'state': 'recording', 'tcc_tap': 'active',\n"
             "                  'tap_state': 'active', 'corrector_state': 'ready',\n"
             "                  'offline_local_only': False})\n"
             "    elif kind == 'stop_session':\n"
             "        send_msg({'type': 'status', 'session_id': msg.get('session_id'),\n"
             "                  'state': 'stopped'})\n"
             "    elif kind == 'shutdown':\n"
             "        send_msg({'type': 'shutdown_ack', 'req_id': msg.get('req_id'), 'ok': True})\n"
             "        break\n"
             "conn.close()\n"
             "srv.close()\n"
             "if os.path.exists(sock_path):\n"
             "    os.unlink(sock_path)\n"))

          (setq py-proc (make-process :name "st-py-core"
                                      :command (list "python3" py-script sock-path fake-exe modes-file)
                                      :noquery t))
          (should (stenel-test--wait-until (lambda () (file-exists-p sock-path)) 3.0))

          (setq stenel--skip-install-check t)
          (cl-letf (((symbol-function 'stenel-helper-app-path) (lambda () fake-app))
                    ((symbol-function 'stenel-ipc--launch-helper) #'ignore))
            ;; --- MIC session ---
            (stenel-mic)
            (should (stenel-test--wait-until (lambda () (eq stenel--state 'recording)) 5.0))
            (should (eq stenel--active-mode 'mic))
            (should (string-prefix-p "st-mic-" stenel--session-id))
            (should (equal (stenel--mode-line-string) " [MIC·AEC]"))
            (should (equal (with-temp-buffer
                             (insert-file-contents modes-file)
                             (string-trim (buffer-string)))
                           "mic"))
            ;; Graceful drain on the 1st stop.
            (stenel-stop)
            (should (eq stenel--state 'draining))
            (should (equal (stenel--mode-line-string) " [MIC·STOP…]"))
            (should (stenel-test--wait-until (lambda () (eq stenel--state 'idle)) 5.0))
            (should (equal (stenel--mode-line-string) ""))
            ;; UDS stays warm for the next mode.
            (should (stenel-ipc-connected-p))

            ;; --- AUDIO session on the same warm connection ---
            (stenel-audio)
            (should (stenel-test--wait-until (lambda () (eq stenel--state 'recording)) 5.0))
            (should (eq stenel--active-mode 'audio))
            (should (eq stenel--last-mode 'audio))
            (should (string-prefix-p "st-aud-" stenel--session-id))
            (should (equal (stenel--mode-line-string) " [AUDIO]"))
            (should (equal (with-temp-buffer
                             (insert-file-contents modes-file)
                             (string-trim (buffer-string)))
                           "mic\naudio"))
            (stenel-stop)
            (should (eq stenel--state 'draining))
            (should (equal (stenel--mode-line-string) " [AUDIO·STOP…]"))
            (should (stenel-test--wait-until (lambda () (eq stenel--state 'idle)) 5.0))

            ;; --- `stenel-toggle' returns to the last mode (`audio') ---
            (stenel-toggle)
            (should (stenel-test--wait-until (lambda () (eq stenel--state 'recording)) 5.0))
            (should (eq stenel--active-mode 'audio))
            (should (equal (with-temp-buffer
                             (insert-file-contents modes-file)
                             (string-trim (buffer-string)))
                           "mic\naudio\naudio"))
            (stenel-stop)
            (should (stenel-test--wait-until (lambda () (eq stenel--state 'idle)) 5.0))))
      (stenel-test--reset-all)
      (when (and (processp py-proc) (process-live-p py-proc))
        (delete-process py-proc))
      (delete-directory tmp-dir t))))

(ert-deftest stenel-test-before-replace-hook-and-inflight-eof-recovery ()
  "Verify the pre-replace hook blocks active sessions & shuts down idle Helper,
and verify ADV-01 in-flight EOF triggers a 1x transparent reconnect."
  ;; 1. Pre-replace hook refuses during an active recording.
  (let ((stenel--state 'recording)
        (ready-called nil))
    (should-error
     (stenel-core--before-replace (lambda () (setq ready-called t)))
     :type 'user-error)
    (should-not ready-called))

  ;; 2. Pre-replace hook shuts down the warm idle Helper before continuing.
  (let ((stenel--state 'idle)
        (shutdown-called nil)
        (ready-called nil))
    (cl-letf (((symbol-function 'stenel-ipc-connected-p) (lambda () t))
              ((symbol-function 'stenel-ipc-shutdown-and-wait)
               (lambda (on-done reason)
                 (setq shutdown-called reason)
                 (funcall on-done))))
      (stenel-core--before-replace (lambda () (setq ready-called t)))
      (should (equal shutdown-called "upgrade"))
      (should ready-called)))

  ;; 3. ADV-01: in-flight EOF after leaving idle triggers a transparent 1x retry.
  (let ((retried 0)
        (disconnect-called nil)
        (dummy (make-process :name "st-eof-dummy" :command (list "true") :noquery t)))
    (unwind-protect
        (cl-letf (((symbol-function 'stenel-ipc--attempt-connect)
                   (lambda () (cl-incf retried))))
          (stenel-ipc--init-proc-state dummy)
          (setq stenel-ipc--active-proc dummy
                stenel-ipc--connected-p t
                stenel-ipc--handshake-done-p t
                stenel-ipc--on-disconnect
                (lambda (r) (setq disconnect-called r)))
          ;; Leaving idle arms awaiting-first-response-p = t.
          (stenel-ipc-set-idle-p nil)
          (should stenel-ipc--awaiting-first-response-p)
          ;; Simulate an unexpected EOF right after waking from idle.
          (cl-letf (((symbol-function 'process-status) (lambda (_p) 'closed)))
            (stenel-ipc--sentinel dummy "connection broken by remote peer\n"))
          (should (= retried 1))
          (should-not disconnect-called)
          (should stenel-ipc--eof-retry-done-p))
      (stenel-test--reset-all))))

;;; 8. `mic' Two-Step Writeback (`rev=101' -> `rev=102'), `asr_paused' & Conflict

(ert-deftest stenel-test-mic-two-step-rev101-to-rev102-writeback ()
  "Verify `mic' two-step writeback: `rev=101' keeps `seg-ov', `rev=102' releases it."
  ;; (a) A configured `mic' correction model enables the two-step path.
  (stenel-test--with-writable-buffer " *st-mic-2step*" "会议\n"
    (goto-char (point-max))
    (let ((stenel-mic-correction-model "corr-model")
          (stenel--state 'recording)
          (stenel--active-mode 'mic)
          (stenel--offline-local-only nil))
      (let ((sess (stenel-buffer-create-session "st-mic-2step" :mode 'mic)))
        (setq stenel--session sess
              stenel--session-id "st-mic-2step"
              stenel--corrector-state "ready")
        ;; Cloud/local ASR draft lands (`rev=100').
        (stenel-core--handle-event
         (list :type "utterance_final" :segment_id "seg-000001"
               :revision 100 :text "云端草稿" :will_correct t))
        (should (equal (buffer-string) "会议\n云端草稿\n"))
        (should (gethash "seg-000001" (stenel--session-segments sess)))
        ;; `rev=101': cloud ASR refinement MUST keep `seg-ov' alive for `rev=102'.
        (stenel-core--handle-event
         (list :type "correction" :segment_id "seg-000001" :revision 101
               :base_text "云端草稿" :corrected_text "云端精修" :changed t))
        (should (equal (buffer-string) "会议\n云端精修\n"))
        (let ((rec (gethash "seg-000001" (stenel--session-segments sess))))
          (should rec)
          (should (= (stenel--segment-revision rec) 101))
          (should (overlay-buffer (stenel--segment-overlay rec)))
          (should (equal (buffer-substring-no-properties
                          (overlay-start (stenel--segment-overlay rec))
                          (overlay-end (stenel--segment-overlay rec)))
                         "云端精修")))
        ;; `rev=102': cross-sentence LLM batch refinement releases `seg-ov'.
        (stenel-core--handle-event
         (list :type "correction" :segment_id "seg-000001" :revision 102
               :base_text "云端精修" :corrected_text "云端精修。" :changed t))
        (should (equal (buffer-string) "会议\n云端精修。\n"))
        (should-not (gethash "seg-000001" (stenel--session-segments sess)))
        (should (= (stenel-buffer-live-seg-overlay-count sess) 0))
        (stenel-buffer-destroy-session sess))))
  ;; (b) Without a `mic' correction model, `rev=101' releases immediately.
  (stenel-test--with-writable-buffer " *st-mic-1step*" "会议\n"
    (goto-char (point-max))
    (let ((stenel-mic-correction-model nil)
          (stenel--state 'recording)
          (stenel--active-mode 'mic)
          (stenel--offline-local-only nil))
      (let ((sess (stenel-buffer-create-session "st-mic-1step" :mode 'mic)))
        (setq stenel--session sess
              stenel--session-id "st-mic-1step")
        (stenel-core--handle-event
         (list :type "utterance_final" :segment_id "seg-000001"
               :revision 100 :text "单步草稿" :will_correct t))
        (stenel-core--handle-event
         (list :type "correction" :segment_id "seg-000001" :revision 101
               :base_text "单步草稿" :corrected_text "单步精修。" :changed t))
        (should (equal (buffer-string) "会议\n单步精修。\n"))
        (should-not (gethash "seg-000001" (stenel--session-segments sess)))
        (stenel-buffer-destroy-session sess)))))

(ert-deftest stenel-test-mic-drop-true-removes-filler-preserves-edits ()
  "Verify `drop=true' works in `mic' mode: filler removed, user text preserved."
  (stenel-test--with-writable-buffer " *st-mic-drop*" ""
    (let ((stenel-mic-correction-model "corr-model")
          (stenel--state 'recording)
          (stenel--active-mode 'mic)
          (stenel--offline-local-only nil))
      (let ((sess (stenel-buffer-create-session "st-mic-drop" :mode 'mic)))
        (setq stenel--session sess
              stenel--session-id "st-mic-drop")
        ;; `drop' support is ON by default for `mic' too.
        (should (stenel--session-enable-drop sess))
        (stenel-core--handle-event
         (list :type "utterance_final" :segment_id "seg-000001"
               :revision 100 :text "请订阅点赞关注" :will_correct t))
        (stenel-core--handle-event
         (list :type "utterance_final" :segment_id "seg-000002"
               :revision 100 :text "保留的下一句" :will_correct t))
        (should (equal (buffer-string) "请订阅点赞关注\n保留的下一句\n"))
        ;; User manually rewrites the second line.
        (goto-char (point-min))
        (search-forward "保留的下一句")
        (replace-match "我手改的正文")
        (should (equal (buffer-string) "请订阅点赞关注\n我手改的正文\n"))
        ;; Pure-filler / hard-cut overlap `drop=true' deletes the whole line cleanly.
        (stenel-core--handle-event
         (list :type "correction" :segment_id "seg-000001" :revision 101
               :base_text "请订阅点赞关注" :corrected_text "" :changed t
               :drop t))
        (should (equal (buffer-string) "我手改的正文\n"))
        (should-not (gethash "seg-000001" (stenel--session-segments sess)))
        ;; A user-edited segment is NEVER force-deleted by `drop=true'.
        (stenel-core--handle-event
         (list :type "correction" :segment_id "seg-000002" :revision 101
               :base_text "保留的下一句" :corrected_text "" :changed t
               :drop t))
        (should (equal (buffer-string) "我手改的正文\n"))
        (should-not (gethash "seg-000002" (stenel--session-segments sess)))
        (stenel-buffer-destroy-session sess)))))

(ert-deftest stenel-test-asr-paused-badge-and-session-reset ()
  "Verify `asr_paused' surfaces `ASR-OFF' badges and resets on session boundaries."
  (let ((stenel--session nil)
        (stenel--session-id "st-mic-asr")
        (stenel--state 'recording)
        (stenel--active-mode 'mic)
        (stenel-mic-correction-model "corr-model")
        (stenel-audio-correction-model "corr-model")
        (stenel--corrector-state "ready")
        (stenel--tcc-tap "active")
        (stenel--tap-state "active")
        (stenel--offline-local-only nil))
    (should-not stenel--asr-paused)
    (should (equal (stenel--mode-line-string) " [MIC·AEC]"))
    ;; Global cloud ASR pause reported by Helper -> immediate visible badge.
    (stenel-core--handle-error
     (list :type "error" :session_id "st-mic-asr" :code "asr_paused"
           :fatal :false :message "cloud ASR paused"))
    (should stenel--asr-paused)
    (should (equal (stenel--mode-line-string) " [MIC·ASR-OFF]"))
    ;; Silent-zero Process Tap must stack with the ASR-OFF base.
    (setq stenel--tcc-tap "silent_zero_suspected")
    (should (equal (stenel--mode-line-string) " [MIC·ASR-OFF·TAP?]"))
    ;; `audio' mode badge.
    (setq stenel--tcc-tap "active"
          stenel--active-mode 'audio)
    (should (equal (stenel--mode-line-string) " [AUDIO·ASR-OFF]"))
    ;; `draining'/teardown clears the badge.
    (setq stenel--state 'draining)
    (stenel-core--teardown-session)
    (should-not stenel--asr-paused)
    (should (equal (stenel--mode-line-string) "")))
  ;; A new session starts clean, and killing the target buffer resets it again.
  (stenel-test--with-writable-buffer " *st-asr-reset*" "笔记\n"
    (let ((stenel--asr-paused t))
      (cl-letf (((symbol-function 'stenel-ipc-send) (lambda (_obj) t))
                ((symbol-function 'stenel-ipc-set-idle-p) #'ignore))
        (stenel-core--begin-session (current-buffer) (point) 'mic nil)
        (should (eq stenel--state 'starting))
        (should-not stenel--asr-paused)
        (setq stenel--asr-paused t)
        (kill-buffer (current-buffer))
        (should-not stenel--asr-paused)
        (should (eq stenel--state 'idle))))))

(ert-deftest stenel-test-two-step-conflict-survives-rev102-unchanged ()
  "Verify a `rev=101' user conflict survives `rev=102' with `changed=:false'."
  (stenel-test--with-writable-buffer " *st-2step-conflict*" ""
    (let ((stenel-mic-correction-model "corr-model")
          (stenel--state 'recording)
          (stenel--active-mode 'mic)
          (stenel--offline-local-only nil))
      (let ((sess (stenel-buffer-create-session "st-mic-conf" :mode 'mic)))
        (setq stenel--session sess
              stenel--session-id "st-mic-conf")
        (stenel-core--handle-event
         (list :type "utterance_final" :segment_id "seg-000001"
               :revision 100 :text "今天会议讨论k8s架构的按排" :will_correct t))
        (should (equal (buffer-string) "今天会议讨论k8s架构的按排\n"))
        ;; User capitalizes `k8s' -> manual edit.
        (goto-char (point-min))
        (search-forward "k8s")
        (replace-match "K8s")
        (should (equal (buffer-string) "今天会议讨论K8s架构的按排\n"))
        ;; `rev=101' with `changed=t' -> conflict + mounted `stenel-merge' hunks.
        (stenel-core--handle-event
         (list :type "correction" :segment_id "seg-000001" :revision 101
               :base_text "今天会议讨论k8s架构的按排"
               :corrected_text "今天会议讨论Kubernetes架构的安排。"
               :changed t))
        (let ((rec (gethash "seg-000001" (stenel--session-segments sess))))
          (should rec)
          (should (eq (stenel--segment-state rec) 'conflict))
          (should (= (stenel--segment-revision rec) 101)))
        (let* ((seg-ov (stenel--segment-overlay
                        (gethash "seg-000001" (stenel--session-segments sess))))
               (hunks (cl-remove-if-not
                       (lambda (ov) (overlay-get ov 'stenel-suggestion-p))
                       (overlays-in (point-min) (point-max)))))
          (should (overlay-buffer seg-ov))
          (should (= (length hunks) 2))
          ;; `rev=102' + `changed=:false' MUST only advance the revision: the
          ;; pending conflict hunks and the `conflict' segment stay alive.
          (stenel-core--handle-event
           (list :type "correction" :segment_id "seg-000001" :revision 102
                 :base_text "今天会议讨论K8s架构的按排"
                 :corrected_text ""
                 :changed :false))
          (let ((rec2 (gethash "seg-000001" (stenel--session-segments sess))))
            (should rec2)
            (should (eq (stenel--segment-state rec2) 'conflict))
            (should (= (stenel--segment-revision rec2) 102))
            (should (overlay-buffer (stenel--segment-overlay rec2)))
            (should (equal (cl-remove-if-not
                            (lambda (ov) (overlay-get ov 'stenel-suggestion-p))
                            (overlays-in (point-min) (point-max)))
                           hunks)))
          ;; Resolution still works cleanly after the unchanged `rev=102'.
          (goto-char (point-min))
          (stenel-next-hunk)
          (stenel-accept-hunk)
          (let ((left (cl-remove-if-not
                       (lambda (ov) (overlay-get ov 'stenel-suggestion-p))
                       (overlays-in (point-min) (point-max)))))
            (should (= (length left) 1))
            (goto-char (overlay-start (car left)))
            (stenel-reject-hunk))
          (should-not (gethash "seg-000001" (stenel--session-segments sess)))
          (should-not (overlay-buffer seg-ov))
          (should-not (cl-remove-if-not
                       (lambda (ov) (overlay-get ov 'stenel-suggestion-p))
                       (overlays-in (point-min) (point-max)))))
        (stenel-buffer-destroy-session sess)))))

(ert-deftest stenel-test-mic-drop-syncs-and-preserves-context-history ()
  "Verify `mic' `drop=true' purges unmodified filler from history and keeps edited text."
  (stenel-test--with-writable-buffer " *st-mic-drop-ctx*" ""
    (let* ((snapshots nil)
           (sess (stenel-buffer-create-session
                  "st-mic-drop"
                  :mode 'mic
                  :on-context-snapshot (lambda (vec) (push vec snapshots)))))
      ;; seg-1: unmodified pure filler -> `drop=true' deletes line AND syncs empty context.
      (stenel-buffer-handle-final sess "seg-000001" 100 "嗯" t)
      (should (equal (buffer-string) "嗯\n"))
      (should (= (length (stenel-buffer-build-context-snapshot sess)) 1))
      (setq snapshots nil)
      (stenel-buffer-handle-correction sess "seg-000001" 102 "嗯" "" t t t)
      (should (equal (buffer-string) ""))
      (should (= (length (stenel-buffer-build-context-snapshot sess)) 0))
      (should (= (length snapshots) 1))
      (should (= (length (car snapshots)) 0))
      ;; seg-2: user manually edits -> `drop=true' preserves buffer text AND recent-history.
      (stenel-buffer-handle-final sess "seg-000002" 100 "那个" t)
      (goto-char (point-min))
      (search-forward "那个")
      (replace-match "那个方案已确定")
      (stenel-buffer-handle-correction sess "seg-000002" 102 "那个" "" t t t)
      (should (equal (buffer-string) "那个方案已确定\n"))
      (let ((ctx (stenel-buffer-build-context-snapshot sess)))
        (should (= (length ctx) 1))
        (should (equal (plist-get (aref ctx 0) :segment_id) "seg-000002"))
        (should (equal (plist-get (aref ctx 0) :text) "那个方案已确定")))
      (stenel-buffer-destroy-session sess))))

(ert-deftest stenel-test-degraded-corrector-releases-overlay-on-rev101 ()
  "Verify degraded corrector does not leak `seg-ov' waiting for `rev=102'."
  (stenel-test--with-writable-buffer " *st-corr-deg*" ""
    (let ((stenel-mic-correction-model "corr-model")
          (stenel--state 'recording)
          (stenel--active-mode 'mic)
          (stenel--offline-local-only nil)
          (stenel--corrector-state "degraded"))
      (let ((sess (stenel-buffer-create-session "st-mic-deg" :mode 'mic)))
        (setq stenel--session sess
              stenel--session-id "st-mic-deg")
        (stenel-core--handle-event
         (list :type "utterance_final" :segment_id "seg-000001"
               :revision 100 :text "本地草稿" :will_correct t))
        (should (gethash "seg-000001" (stenel--session-segments sess)))
        (stenel-core--handle-event
         (list :type "correction" :segment_id "seg-000001"
               :revision 101 :base_text "本地草稿"
               :corrected_text "云端高精转写。" :changed t))
        (should (equal (buffer-string) "云端高精转写。\n"))
        (should-not (gethash "seg-000001" (stenel--session-segments sess)))
        (stenel-buffer-destroy-session sess)))))

(provide 'stenel-test)
;;; stenel-test.el ends here
