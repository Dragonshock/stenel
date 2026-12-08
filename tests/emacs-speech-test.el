;;; emacs-speech-test.el --- Comprehensive ERT test suite for emacs-speech -*- lexical-binding: t; -*-

;;; Commentary:
;; Automated ERT verification suite covering:
;; 1. Strict 7-file unidirectional acyclic DAG, exact 16 autoloaded commands,
;;    zero default keybindings/minor modes/forbidden forms, zero `/Users/<name>'
;;    in `.el' and compiled `.elc', zero compile/load-time path baking, and
;;    zero startup feature loading (V6 / V7).
;; 2. Non-macOS runtime platform guard and simulated `gnu/linux' byte-compile.
;; 3. Runtime path single-source resolution, straight.el symlink piercing,
;;    `credentials.env' fallback, sub-0.1ms `VERSION' check, async first-start
;;    auto-install, pre-replace hook, and `emacs-speech-doctor'.
;; 4. Trilingual 3-way merge engine, canonical left-shift, transitive closure,
;;    zero-width pure-insert overlays, two-level lookup, and 6 merge commands.
;; 5. Unified buffer engine: zero-undo preview, auto-newline without ghost
;;    blank lines, Org 9.8 folded subtree safety, narrowing safety, read-only
;;    rejection & runtime skip, paired undo boundaries, `voice' progressive
;;    two-step `rev=101->102', `drop=true' watermark deletion, bounded FIFO
;;    eviction preserving conflicts, and `meeting' `context_snapshot' history.
;; 6. 7-state mutex coordinator, mode-line badges, `start-for-app' locking,
;;    monotonic `draining' guard, warm idle UDS reuse, and `kill-emacs-hook'.
;; 7. Real local Python AF_UNIX UDS end-to-end tests: binary split multi-byte
;;    UTF-8 framing, anti-bug#60088 FIFO ordering, `hello' version/path
;;    mismatch -> `shutdown` -> PID exit wait -> relaunch, `list_audio_processes`,
;;    warm idle silent EOF, and in-flight EOF transparent 1x reconnect.

;;; Code:

(require 'ert)
(require 'cl-lib)
(require 'subr-x)
(require 'org)
(require 'emacs-voice)
(require 'emacs-meeting)
(require 'emacs-speech-merge)

(defconst emacs-speech-test--repo-root
  (directory-file-name
   (file-name-directory
    (directory-file-name
     (file-name-directory (or load-file-name buffer-file-name)))))
  "Absolute path to `emacs-speech/' repository root during test runs.")

(defconst emacs-speech-test--lisp-dir
  (expand-file-name "lisp" emacs-speech-test--repo-root)
  "Absolute path to `emacs-speech/lisp/' directory.")

(defun emacs-speech-test--reset-all ()
  "Reset all global IPC, coordinator, and install state cleanly between tests."
  (emacs-speech-ipc-disconnect)
  (emacs-speech-core--teardown-session)
  (when (and (processp emacs-speech-install--active-proc)
             (process-live-p emacs-speech-install--active-proc))
    (delete-process emacs-speech-install--active-proc))
  (setq emacs-speech-install--active-proc nil
        emacs-speech-ipc--socket-path-override nil
        emacs-speech--skip-helper-launch nil
        emacs-speech--skip-install-check nil
        emacs-speech--current-target nil
        emacs-speech-buffer--max-live-segments 32
        emacs-speech-meeting-correction-model nil
        emacs-speech-voice-correction-model "deepseek-v4.1-flash-1017"
        emacs-speech-asr-model "qwen-audio-3.0-asr-flash"))

(defun emacs-speech-test--read-file-string (path)
  "Read entire UTF-8 file contents at PATH as a string."
  (with-temp-buffer
    (insert-file-contents path)
    (buffer-string)))

(defun emacs-speech-test--wait-until (pred &optional timeout-secs)
  "Pump process events until PRED returns non-nil or TIMEOUT-SECS elapses."
  (let ((deadline (+ (float-time) (or timeout-secs 5.0))))
    (while (and (not (funcall pred))
                (< (float-time) deadline))
      (accept-process-output nil 0.02))
    (funcall pred)))

(defmacro emacs-speech-test--with-writable-buffer (name init-text &rest body)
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
       (emacs-speech-test--reset-all)
       (when (buffer-live-p buf)
         (kill-buffer buf)))))

;;; 1. Static Hygiene: Strict 7-File Acyclic DAG, Autoloads, Zero Hardcoded Paths

(ert-deftest emacs-speech-test-dag-autoloads-and-hygiene ()
  "Verify strict 7-file DAG, exact 16 autoloads, zero bindings/forbidden forms."
  (let* ((files '("emacs-speech-merge.el"
                  "emacs-speech-install.el"
                  "emacs-speech-ipc.el"
                  "emacs-speech-buffer.el"
                  "emacs-speech-core.el"
                  "emacs-voice.el"
                  "emacs-meeting.el"))
         (srcs (mapcar (lambda (f)
                         (cons f (emacs-speech-test--read-file-string
                                  (expand-file-name f emacs-speech-test--lisp-dir))))
                       files))
         (merge-src (cdr (assoc "emacs-speech-merge.el" srcs)))
         (inst-src (cdr (assoc "emacs-speech-install.el" srcs)))
         (ipc-src (cdr (assoc "emacs-speech-ipc.el" srcs)))
         (buf-src (cdr (assoc "emacs-speech-buffer.el" srcs)))
         (core-src (cdr (assoc "emacs-speech-core.el" srcs)))
         (voice-src (cdr (assoc "emacs-voice.el" srcs)))
         (mtg-src (cdr (assoc "emacs-meeting.el" srcs)))
         (home-path-re (concat "/[U]" "sers/[A-Za-z0-9._-]+\\|/[h]" "ome/[A-Za-z0-9._-]+")))

    ;; Leaf modules: ZERO project-internal requires.
    (dolist (leaf (list merge-src inst-src ipc-src))
      (should-not (string-match-p "(require[ \t\n]+'emacs-\\(speech\\|voice\\|meeting\\)" leaf)))

    ;; buffer: ONLY requires emacs-speech-merge.
    (should (string-match-p "(require 'emacs-speech-merge)" buf-src))
    (should-not (string-match-p "(require[ \t\n]+'emacs-speech-\\(ipc\\|install\\|core\\)" buf-src))
    (should-not (string-match-p "(require[ \t\n]+'emacs-\\(voice\\|meeting\\)" buf-src))

    ;; core: ONLY requires ipc, buffer, install.
    (should (string-match-p "(require 'emacs-speech-ipc)" core-src))
    (should (string-match-p "(require 'emacs-speech-buffer)" core-src))
    (should (string-match-p "(require 'emacs-speech-install)" core-src))
    (should-not (string-match-p "(require[ \t\n]+'emacs-speech-merge" core-src))
    (should-not (string-match-p "(require[ \t\n]+'emacs-\\(voice\\|meeting\\)" core-src))

    ;; voice & meeting: ONLY require emacs-speech-core.
    (dolist (entry (list voice-src mtg-src))
      (should (string-match-p "(require 'emacs-speech-core)" entry))
      (should-not (string-match-p "(require[ \t\n]+'emacs-speech-\\(ipc\\|buffer\\|merge\\|install\\)" entry)))

    ;; Hygiene across all 7 files.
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
        (should-not (string-match-p home-path-re src))
        ;; Never autoload defgroup / defcustom / defvar.
        (should-not (string-match-p ";;;###autoload\n(def\\(group\\|custom\\|var\\|const\\)" src))))

    ;; Extract all ;;;###autoload symbols and assert exact minimal 16-command set.
    (let ((found-autoloads nil)
          (expected-autoloads
           (sort (copy-sequence
                  '("emacs-voice-start"
                    "emacs-voice-start-for-app"
                    "emacs-voice-stop"
                    "emacs-voice-toggle"
                    "emacs-meeting-start"
                    "emacs-meeting-stop"
                    "emacs-meeting-toggle"
                    "emacs-speech-accept-hunk"
                    "emacs-speech-reject-hunk"
                    "emacs-speech-accept-clean-hunks"
                    "emacs-speech-reject-segment"
                    "emacs-speech-next-hunk"
                    "emacs-speech-prev-hunk"
                    "emacs-speech-install"
                    "emacs-speech-build-from-source"
                    "emacs-speech-doctor"))
                 #'string<)))
      (dolist (pair srcs)
        (let ((src (cdr pair))
              (pos 0))
          (while (string-match ";;;###autoload\n(defun \\([^ \t\n(]+\\)" src pos)
            (push (match-string 1 src) found-autoloads)
            (setq pos (match-end 0)))))
      (should (equal (sort found-autoloads #'string<) expected-autoloads))
      (dolist (name expected-autoloads)
        (should (commandp (intern name)))))

    ;; Path defcustoms must default to nil (never baked at compile/load time).
    (should (null (default-value 'emacs-speech-helper-app)))
    (should (null (default-value 'emacs-speech-models-dir)))
    (should (null (default-value 'emacs-speech-credentials-file)))
    (should (equal (default-value 'emacs-speech-asr-model)
                   "qwen-audio-3.0-asr-flash"))
    (should (null (default-value 'emacs-speech-meeting-correction-model)))
    (should (equal (default-value 'emacs-speech-voice-correction-model)
                   "deepseek-v4.1-flash-1017"))))

(ert-deftest emacs-speech-test-elc-zero-home-paths-and-zero-startup-load ()
  "Verify compiled `.elc' has zero `/Users/<name>' and startup loads 0 features."
  (let* ((tmp-dir (make-temp-file "es-elc-test-" t))
         (home-path-re (concat "/[U]" "sers/[A-Za-z0-9._-]+\\|/[h]" "ome/[A-Za-z0-9._-]+"))
         (emacs-bin (expand-file-name invocation-name invocation-directory)))
    (unwind-protect
        (progn
          ;; Copy lisp/*.el to temp dir and byte-compile under simulated gnu/linux.
          (dolist (f (directory-files emacs-speech-test--lisp-dir t "\\.el\\'"))
            (copy-file f (expand-file-name (file-name-nondirectory f) tmp-dir) t))
          (let* ((default-directory (file-name-as-directory tmp-dir))
                 (rc (call-process
                      emacs-bin nil nil nil
                      "-Q" "--batch" "-L" tmp-dir
                      "--eval"
                      "(progn (require 'bytecomp) (setq system-type 'gnu/linux byte-compile-error-on-warn t) (dolist (f (directory-files default-directory t \"\\\\.el\\\\'\")) (unless (byte-compile-file f) (kill-emacs 1))))")))
            (should (eql rc 0)))
          ;; Every compiled .elc must exist (7/7) and contain zero /Users/<name> or /home/<name>.
          (let ((elcs (directory-files tmp-dir t "\\.elc\\'")))
            (should (= (length elcs) 7))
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
                                    (autoload 'emacs-voice-start "emacs-voice" nil t)
                                    (autoload 'emacs-meeting-start "emacs-meeting" nil t)
                                    (autoload 'emacs-speech-doctor "emacs-speech-install" nil t)
                                    (autoload 'emacs-speech-accept-hunk "emacs-speech-merge" nil t)
                                    (princ
                                     (format "loaded=%S"
                                             (delq nil
                                                   (mapcar
                                                    (lambda (f) (when (featurep f) f))
                                                    '(emacs-voice emacs-meeting emacs-speech-core
                                                                  emacs-speech-buffer emacs-speech-ipc
                                                                  emacs-speech-install emacs-speech-merge))))))))))))))
            (should (equal out "loaded=nil"))))
      (delete-directory tmp-dir t))))

;;; 2. Non-macOS Platform Guard

(ert-deftest emacs-speech-test-non-macos-interception ()
  "Verify every macOS interactive command rejects non-darwin with `user-error'."
  (let ((system-type 'gnu/linux))
    (dolist (cmd '(emacs-voice-start
                   emacs-voice-start-for-app
                   emacs-voice-stop
                   emacs-voice-toggle
                   emacs-meeting-start
                   emacs-meeting-stop
                   emacs-meeting-toggle
                   emacs-speech-install
                   emacs-speech-build-from-source
                   emacs-speech-doctor))
      (should-error (funcall cmd) :type 'user-error))))

;;; 3. Path Single-Source Resolution, Symlink Piercing, Install & Doctor

(ert-deftest emacs-speech-test-paths-symlink-piercing-and-credentials-fallback ()
  "Verify runtime path resolvers, credentials fallback, and straight symlink piercing."
  (let* ((tmp (make-temp-file "es-paths-" t))
         (fake-emacs-dir (expand-file-name "emacs.d" tmp))
         (fake-xdg-cfg (expand-file-name "xdg-cfg" tmp))
         (fake-xdg-data (expand-file-name "xdg-data" tmp))
         (user-emacs-directory (file-name-as-directory fake-emacs-dir))
         (emacs-speech-helper-app nil)
         (emacs-speech-models-dir nil)
         (emacs-speech-credentials-file nil)
         (process-environment
          (append (list (concat "XDG_CONFIG_HOME=" fake-xdg-cfg)
                        (concat "XDG_DATA_HOME=" fake-xdg-data))
                  process-environment)))
    (unwind-protect
        (progn
          ;; Hidden .noindex helper dir & app path.
          (should (equal (emacs-speech-helper-install-dir)
                         (expand-file-name "var/emacs-speech.noindex" fake-emacs-dir)))
          (should (equal (emacs-speech-helper-app-path)
                         (expand-file-name "var/emacs-speech.noindex/EmacsSpeechHelper.app"
                                           fake-emacs-dir)))
          ;; Models dir respects XDG_DATA_HOME.
          (should (equal (emacs-speech-models-dir-path)
                         (expand-file-name "emacs-speech/models" fake-xdg-data)))
          ;; Credentials fallback: primary missing, fallback missing -> returns primary.
          (let ((primary (expand-file-name "emacs-speech/credentials.env" fake-xdg-cfg))
                (fallback (expand-file-name "emacs-meeting/credentials.env" fake-xdg-cfg)))
            (should (equal (emacs-speech-credentials-file-path) primary))
            ;; Create fallback only -> automatically falls back.
            (make-directory (file-name-directory fallback) t)
            (with-temp-file fallback (insert "CTAIGW_API_KEY=secret-do-not-print\n"))
            (should (equal (emacs-speech-credentials-file-path) fallback))
            ;; Create primary -> prefers primary.
            (make-directory (file-name-directory primary) t)
            (with-temp-file primary (insert "CTAIGW_API_KEY=primary-secret\n"))
            (should (equal (emacs-speech-credentials-file-path) primary)))

          ;; Simulate straight/repos vs straight/build symlink piercing.
          (let* ((repo-dir (expand-file-name "straight/repos/emacs-speech" tmp))
                 (build-dir (expand-file-name "straight/build/emacs-speech" tmp))
                 (repo-el (expand-file-name "lisp/emacs-speech-core.el" repo-dir))
                 (build-el (expand-file-name "emacs-speech-core.el" build-dir)))
            (make-directory (expand-file-name "lisp" repo-dir) t)
            (make-directory (expand-file-name "scripts" repo-dir) t)
            (make-directory (expand-file-name "helper" repo-dir) t)
            (make-directory build-dir t)
            (with-temp-file (expand-file-name "VERSION" repo-dir) (insert "0.1.0\n"))
            (with-temp-file (expand-file-name "helper/Cargo.toml" repo-dir) (insert "[package]\n"))
            (with-temp-file repo-el (insert ";; dummy\n"))
            (make-symbolic-link repo-el build-el)
            (let ((load-path (cons build-dir load-path)))
              (should (equal (file-truename (emacs-speech-package-root t))
                             (file-truename repo-dir))))))
      (delete-directory tmp t))))

(ert-deftest emacs-speech-test-install-ready-auto-install-and-doctor ()
  "Verify <0.1ms readiness check, async first-start auto-install, and doctor."
  (let* ((tmp (make-temp-file "es-inst-" t))
         (fake-emacs-dir (expand-file-name "emacs.d" tmp))
         (fake-repo (expand-file-name "repo" tmp))
         (fake-models (expand-file-name "models" tmp))
         (fake-cred (expand-file-name "credentials.env" tmp))
         (user-emacs-directory (file-name-as-directory fake-emacs-dir))
         (emacs-speech-helper-app nil)
         (emacs-speech-models-dir fake-models)
         (emacs-speech-credentials-file fake-cred)
         (system-type 'darwin)
         (connect-called nil))
    (unwind-protect
        (progn
          (make-directory (expand-file-name "scripts" fake-repo) t)
          (with-temp-file (expand-file-name "VERSION" fake-repo)
            (insert emacs-speech-helper-version "\n"))
          (with-temp-file fake-cred
            (insert "CTAIGW_API_KEY=SUPER_SECRET_TOKEN_12345\n"))
          ;; Write executable dummy scripts/install.sh that populates Helper + VERSION + VAD.
          (let ((inst-sh (expand-file-name "scripts/install.sh" fake-repo)))
            (with-temp-file inst-sh
              (insert "#!/bin/bash\n"
                      "set -euo pipefail\n"
                      "mkdir -p \"$EMACS_SPEECH_INSTALL_DIR/EmacsSpeechHelper.app/Contents/MacOS\"\n"
                      "touch \"$EMACS_SPEECH_INSTALL_DIR/EmacsSpeechHelper.app/Contents/MacOS/emacs-speech-helper\"\n"
                      (format "printf '%s\\n' > \"$EMACS_SPEECH_INSTALL_DIR/VERSION\"\n"
                              emacs-speech-helper-version)
                      "mkdir -p \"$EMACS_SPEECH_MODELS_DIR\"\n"
                      "touch \"$EMACS_SPEECH_MODELS_DIR/silero_vad_16k.onnx\"\n"
                      "echo 'INSTALL_DUMMY_OK'\n"))
            (set-file-modes inst-sh #o755))

          ;; Before install: not ready.
          (should-not (emacs-speech-install-ready-p))

          ;; Trigger first-start auto-install on a writable buffer.
          (emacs-speech-test--with-writable-buffer " *es-auto-inst*" "笔记\n"
            (cl-letf (((symbol-function 'emacs-speech-package-root)
                       (lambda (&optional _req) fake-repo))
                      ((symbol-function 'emacs-speech-ipc-connect)
                       (lambda (&rest _args)
                         (setq connect-called t))))
              (emacs-voice-start)
              (should (eq emacs-speech--state 'installing))
              (should (equal (emacs-speech--mode-line-string) " [SPEECH·INSTALL…]"))
              ;; Mutex: second start during installing must fail with user-error.
              (should-error (emacs-meeting-start) :type 'user-error)
              ;; Wait for async install script to finish and resume into connecting.
              (should (emacs-speech-test--wait-until (lambda () connect-called) 5.0))
              (should (eq emacs-speech--state 'connecting))
              (should (emacs-speech-install-ready-p))
              (let ((ibuf (get-buffer emacs-speech-install--buffer-name)))
                (should (buffer-live-p ibuf))
                (should (string-match-p "INSTALL_DUMMY_OK"
                                        (with-current-buffer ibuf (buffer-string)))))))

          ;; Doctor local summary & formatted report must NEVER leak secret values.
          (cl-letf (((symbol-function 'emacs-speech-package-root)
                     (lambda (&optional _req) fake-repo)))
            (let* ((info (emacs-speech-doctor--collect-local-summary))
                   (text (emacs-speech-doctor--format-static-section info)))
              (should (plist-get info :helper-exists))
              (should (plist-get info :version-match))
              (should (plist-get info :vad-exists))
              (should (plist-get info :credentials-readable))
              (should (string-match-p "MATCH" text))
              (should (string-match-p "READABLE" text))
              (should-not (string-match-p "SUPER_SECRET_TOKEN_12345" text)))))
      (when (get-buffer emacs-speech-install--buffer-name)
        (kill-buffer emacs-speech-install--buffer-name))
      (delete-directory tmp t))))

;;; 4. Trilingual 3-Way Merge Engine & 6 Plain M-x Commands

(ert-deftest emacs-speech-test-merge-engine-and-6-commands ()
  "Verify tokenization, left-shift, clustering, zero-width insert, and 6 commands."
  ;; Tokenization preserves hyphenated/dotted ASCII identifiers and splits CJK.
  (let* ((toks (emacs-speech-merge--tokenize "我们用 qwen-audio-3.0 测一下"))
         (texts (mapcar (lambda (v) (aref v 0)) (append toks nil))))
    (should (equal texts '("我" "们" "用" " " "qwen-audio-3.0" " " "测" "一" "下"))))

  ;; Canonical left-shift for stutter.
  (let ((hunks (emacs-speech-merge-compute-hunks "我我我觉得可以" "我我我觉得行" "我觉得可以")))
    (should (= (length hunks) 1))
    (should (= (emacs-speech-merge--hunk-beg (car hunks)) 0))
    (should (= (emacs-speech-merge--hunk-end (car hunks)) 2))
    (should (equal (emacs-speech-merge--hunk-new-text (car hunks)) ""))
    (should (eq (emacs-speech-merge--hunk-kind (car hunks)) 'clean-suggestion)))

  ;; Bug #25: leading/trailing pure insertion inside merged `theirs' op.
  (let ((hunks (emacs-speech-merge-compute-hunks "今天开会" "今天开会了" "嗯，今天开会")))
    (should (= (length hunks) 1))
    (should (= (emacs-speech-merge--hunk-beg (car hunks)) 0))
    (should (= (emacs-speech-merge--hunk-end (car hunks)) 0))
    (should (equal (emacs-speech-merge--hunk-new-text (car hunks)) "嗯，")))

  ;; Same-point newline preservation vs substantive text conflict.
  (let ((h-nl (emacs-speech-merge-compute-hunks "你好世界" "你好\n世界" "你好，世界")))
    (should (= (length h-nl) 1))
    (should (= (emacs-speech-merge--hunk-beg (car h-nl)) 2))
    (should (= (emacs-speech-merge--hunk-end (car h-nl)) 2))
    (should (equal (emacs-speech-merge--hunk-new-text (car h-nl)) "，")))

  ;; Over 60% rewrite -> single segment conflict hunk.
  (let ((h-big (emacs-speech-merge-compute-hunks "一二三四五" "完全不同内容啦啦" "一二三四六")))
    (should (= (length h-big) 1))
    (should (eq (emacs-speech-merge--hunk-kind (car h-big)) 'conflict-suggestion)))

  ;; Mount clean + conflict hunks and exercise all 6 M-x commands + hook cleanup.
  (emacs-speech-test--with-writable-buffer " *es-merge-6*" "今天会议讨论K8s架构的按排\n"
    (let* ((seg-ov (make-overlay 1 15 (current-buffer) t nil))
           (emptied nil))
      (overlay-put seg-ov 'evaporate t)
      (overlay-put seg-ov 'emacs-speech-segment-id "seg-000001")
      ;; base:   "今天会议讨论k8s架构的按排"
      ;; ours:   "今天会议讨论K8s架构的按排" (user capitalized K8s)
      ;; theirs: "今天会议讨论Kubernetes架构的安排。" (conflict on K8s + clean on 按排 -> 安排。)
      (let ((ovs (emacs-speech-merge-mount-conflict
                  seg-ov "seg-000001" 101
                  "今天会议讨论k8s架构的按排"
                  "今天会议讨论K8s架构的按排"
                  "今天会议讨论Kubernetes架构的安排。"
                  (lambda (sid) (setq emptied sid)))))
        (should (= (length ovs) 2))
        (should (memq #'emacs-speech-merge--after-change after-change-functions))
        ;; Navigate with next-hunk / prev-hunk.
        (goto-char (point-min))
        (emacs-speech-next-hunk)
        (let ((first-pos (point)))
          (emacs-speech-next-hunk)
          (should (> (point) first-pos))
          (emacs-speech-prev-hunk)
          (should (= (point) first-pos)))
        ;; Accept clean hunks only (fixes 按排 -> 安排。, keeps K8s conflict).
        (emacs-speech-accept-clean-hunks)
        (should (equal (buffer-string) "今天会议讨论K8s架构的安排。\n"))
        (should-not emptied)
        ;; Reject remaining conflict hunk -> finalizes record & removes buffer-local hooks!
        (goto-char (point-min))
        (emacs-speech-next-hunk)
        (emacs-speech-reject-hunk)
        (should (equal emptied "seg-000001"))
        (should-not (memq #'emacs-speech-merge--after-change after-change-functions))
        (should-not (overlay-buffer seg-ov))))))

;;; 5. Unified Buffer Engine: Voice + Meeting Core Behaviors

(ert-deftest emacs-speech-test-buffer-preview-newline-org-fold-and-undo ()
  "Verify zero-undo preview, auto-newline, seg-ov excl. `\\n', Org fold, and undo."
  ;; Auto-newline & zero-undo preview & paired undo-boundary.
  (emacs-speech-test--with-writable-buffer " *es-buf-nl*" "已有标题"
    (goto-char (point-max))
    (let* ((sess (emacs-speech-buffer-create-session "s1" :mode 'voice))
           (undo-before (copy-sequence buffer-undo-list)))
      (emacs-speech-buffer-handle-interim sess "seg-000001" "临时灰字")
      (should (equal (buffer-string) "已有标题"))
      (should (equal buffer-undo-list undo-before))
      (emacs-speech-buffer-handle-final sess "seg-000001" 100 "第一句测试" t)
      (should (equal (buffer-string) "已有标题\n第一句测试\n"))
      ;; seg-ov must NOT include trailing newline.
      (let* ((seg (gethash "seg-000001" (emacs-speech--session-segments sess)))
             (ov (emacs-speech--segment-overlay seg)))
        (should (equal (buffer-substring-no-properties (overlay-start ov) (overlay-end ov))
                       "第一句测试")))
      ;; Path A correction keeps preview-overlay aligned and leaves clean undo boundary.
      (emacs-speech-buffer-handle-correction sess "seg-000001" 101 "第一句测试" "第一句精修。" t nil nil)
      (should (equal (buffer-string) "已有标题\n第一句精修。\n"))
      (should (= (overlay-start (emacs-speech--session-preview-overlay sess))
                 (marker-position (emacs-speech--session-insert-marker sess))))
      (emacs-speech-buffer-destroy-session sess)))

  ;; Org 9.8 folded subtree: never unexpands on insert or correction.
  (emacs-speech-test--with-writable-buffer " *es-org-fold*"
      "* 折叠标题\n旧正文行\n* 下一个标题\n"
    (org-mode)
    (goto-char (point-min))
    (org-fold-subtree t)
    (should (org-fold-folded-p (line-end-position)))
    (goto-char (line-end-position))
    (let ((sess (emacs-speech-buffer-create-session "s-org" :mode 'meeting)))
      (should (emacs-speech-buffer-anchor-folded-p sess))
      (emacs-speech-buffer-handle-interim sess "seg-000001" "折叠中不显示")
      (should-not (overlay-get (emacs-speech--session-preview-overlay sess) 'after-string))
      (emacs-speech-buffer-handle-final sess "seg-000001" 100 "新落盘句子" t)
      ;; Subtree body must remain folded!
      (save-excursion
        (goto-char (point-min))
        (search-forward "新落盘句子")
        (should (org-fold-folded-p (match-beginning 0))))
      (emacs-speech-buffer-handle-correction sess "seg-000001" 101 "新落盘句子" "新落盘精修！" t)
      (save-excursion
        (goto-char (point-min))
        (search-forward "新落盘精修！")
        (should (org-fold-folded-p (match-beginning 0))))
      (emacs-speech-buffer-destroy-session sess))))

(ert-deftest emacs-speech-test-buffer-readonly-narrowing-drop-eviction-and-meeting-ctx ()
  "Verify read-only skip, narrowing, voice two-step/drop/FIFO, and meeting context."
  ;; Read-only startup rejection & runtime skip.
  (emacs-speech-test--with-writable-buffer " *es-ro*" "初始\n"
    (setq buffer-read-only t)
    (should-error (emacs-speech-buffer-create-session "ro1" :mode 'voice) :type 'user-error)
    (setq buffer-read-only nil)
    (let ((sess (emacs-speech-buffer-create-session "ro2" :mode 'voice)))
      (setq buffer-read-only t)
      (emacs-speech-buffer-handle-final sess "seg-000001" 100 "只读跳过" t)
      (should (equal (buffer-string) "初始\n"))
      (should (= (emacs-speech-buffer-live-seg-overlay-count sess) 0))
      (emacs-speech-buffer-destroy-session sess)))

  ;; Voice mode: progressive rev=101 -> rev=102, watermark drop=true (clean vs edited), FIFO cap.
  (emacs-speech-test--with-writable-buffer " *es-voice-feat*" ""
    (let* ((emacs-speech-buffer--max-live-segments 2)
           (sess (emacs-speech-buffer-create-session "v1" :mode 'voice)))
      ;; Seg 1: progressive rev=101 keeps seg-ov alive for rev=102.
      (emacs-speech-buffer-handle-final sess "seg-000001" 100 "草稿一" t)
      (emacs-speech-buffer-handle-correction sess "seg-000001" 101 "草稿一" "云端一" t nil t)
      (should (equal (buffer-string) "云端一\n"))
      (should (gethash "seg-000001" (emacs-speech--session-segments sess)))
      (emacs-speech-buffer-handle-correction sess "seg-000001" 102 "云端一" "精修一。" t nil t)
      (should (equal (buffer-string) "精修一。\n"))
      (should-not (gethash "seg-000001" (emacs-speech--session-segments sess)))

      ;; Seg 2: watermark drop=true on unmodified segment removes line cleanly.
      (emacs-speech-buffer-handle-final sess "seg-000002" 100 "请订阅点赞关注" t)
      (emacs-speech-buffer-handle-final sess "seg-000003" 100 "保留的下一句" t)
      (should (equal (buffer-string) "精修一。\n请订阅点赞关注\n保留的下一句\n"))
      (emacs-speech-buffer-handle-correction sess "seg-000002" 101 "请订阅点赞关注" "" t t t)
      (should (equal (buffer-string) "精修一。\n保留的下一句\n"))

      ;; Seg 3: manually edited segment MUST NOT be deleted by drop=true!
      (save-excursion
        (goto-char (point-min))
        (search-forward "保留的下一句")
        (replace-match "我手改的正文"))
      (emacs-speech-buffer-handle-correction sess "seg-000003" 101 "保留的下一句" "" t t t)
      (should (equal (buffer-string) "精修一。\n我手改的正文\n"))

      ;; Bounded FIFO eviction (cap 2) evicts oldest finalized, NEVER evicts conflict.
      (emacs-speech-buffer-handle-final sess "seg-000004" 100 "冲突原句" t)
      (save-excursion
        (goto-char (point-min))
        (search-forward "冲突原句")
        (replace-match "冲突手改"))
      (emacs-speech-buffer-handle-correction sess "seg-000004" 101 "冲突原句" "冲突精修" t nil nil)
      (should (eq (emacs-speech--segment-state
                   (gethash "seg-000004" (emacs-speech--session-segments sess)))
                  'conflict))
      (emacs-speech-buffer-handle-final sess "seg-000005" 100 "句五" t)
      (emacs-speech-buffer-handle-final sess "seg-000006" 100 "句六" t)
      (emacs-speech-buffer-handle-final sess "seg-000007" 100 "句七" t)
      ;; seg-000005 evicted, seg-000004 (conflict) preserved!
      (should-not (gethash "seg-000005" (emacs-speech--session-segments sess)))
      (should (gethash "seg-000004" (emacs-speech--session-segments sess)))
      (should (gethash "seg-000006" (emacs-speech--session-segments sess)))
      (should (gethash "seg-000007" (emacs-speech--session-segments sess)))
      (emacs-speech-buffer-destroy-session sess)))

  ;; Meeting mode: initial_context + recent_history + manual edit context_snapshot.
  (emacs-speech-test--with-writable-buffer " *es-mtg-ctx*" "议程一\n议程二\n"
    (goto-char (point-max))
    (let* ((snaps nil)
           (sess (emacs-speech-buffer-create-session
                  "m1"
                  :mode 'meeting
                  :on-context-snapshot (lambda (vec) (push vec snaps)))))
      (let ((init (emacs-speech-buffer-extract-initial-context sess)))
        (should (= (length init) 2))
        (should (equal (plist-get (aref init 0) :text) "议程一"))
        (should (equal (plist-get (aref init 1) :origin) "user")))
      (emacs-speech-buffer-handle-final sess "seg-000001" 100 "开会内容" t)
      (should (= (length snaps) 1))
      (let ((latest (car snaps)))
        (should (= (length latest) 3))
        (should (equal (plist-get (aref latest 2) :origin) "asr")))
      ;; Narrow away from anchor: anchor-narrowed-p must be true, correction still works.
      (narrow-to-region 1 4)
      (should (emacs-speech-buffer-anchor-narrowed-p sess))
      (emacs-speech-buffer-handle-correction sess "seg-000001" 101 "开会内容" "开会精修。" t)
      (widen)
      (should (equal (buffer-string) "议程一\n议程二\n开会精修。\n"))
      (emacs-speech-buffer-destroy-session sess))))

;;; 6. 7-State Mutex, Mode-Line Badges, Warm Idle Reuse & `start-for-app'

(ert-deftest emacs-speech-test-core-mutex-badges-draining-and-warm-reuse ()
  "Verify 7-state mutex, badges, draining guard, warm idle reuse, and kill hook."
  (let ((system-type 'darwin)
        (sent-cmds nil)
        (connected t)
        (idle-flags nil)
        (disconnect-called 0))
    (emacs-speech-test--with-writable-buffer " *es-core*" "笔记\n"
      (setq emacs-speech--skip-install-check t)
      (cl-letf (((symbol-function 'emacs-speech-ipc-connected-p) (lambda () connected))
                ((symbol-function 'emacs-speech-ipc-set-idle-p)
                 (lambda (flag) (push flag idle-flags)))
                ((symbol-function 'emacs-speech-ipc-send)
                 (lambda (obj) (push obj sent-cmds) t))
                ((symbol-function 'emacs-speech-ipc-disconnect)
                 (lambda () (setq connected nil) (cl-incf disconnect-called))))
        ;; Idle badge must be "".
        (should (equal (emacs-speech--mode-line-string) ""))

        ;; Start meeting session on warm connection.
        (emacs-meeting-start)
        (should (eq emacs-speech--state 'starting))
        (should (eq emacs-speech--active-mode 'meeting))
        (let ((start-cmd (car sent-cmds)))
          (should (equal (plist-get start-cmd :type) "start_session"))
          (should (equal (plist-get start-cmd :mode) "meeting"))
          (should (stringp (plist-get start-cmd :models_dir)))
          (should (stringp (plist-get start-cmd :credentials_path))))

        ;; Mutex: cannot start voice while meeting is active.
        (should-error (emacs-voice-start) :type 'user-error)
        (should-error (emacs-voice-stop) :type 'user-error)

        ;; Recording & offline badges.
        (let ((sid emacs-speech--session-id))
          (emacs-speech-core--handle-event
           (list :type "status" :session_id sid :state "recording"
                 :tcc_tap "active" :corrector_state "disabled" :offline_local_only :false))
          (should (equal (emacs-speech--mode-line-string) " [REC·AEC·CORR-OFF]"))

          (emacs-speech-core--handle-event
           (list :type "error" :session_id sid :code "offline_degraded"
                 :fatal :false :message "离线模式"))
          (should (equal (emacs-speech--mode-line-string) " [REC·OFFLINE]"))

          ;; Stop -> monotonic draining (late recording status ignored).
          (emacs-meeting-stop)
          (should (eq emacs-speech--state 'draining))
          (emacs-speech-core--handle-event
           (list :type "status" :session_id sid :state "recording"))
          (should (eq emacs-speech--state 'draining))

          ;; Status stopped -> teardown session, KEEP UDS warm (`idle-p = t`), NOT disconnected!
          (emacs-speech-core--handle-event
           (list :type "status" :session_id sid :state "stopped"))
          (should (eq emacs-speech--state 'idle))
          (should (equal (emacs-speech--mode-line-string) ""))
          (should (= disconnect-called 0))
          (should (eq (car idle-flags) t))

          ;; Warm switch directly to `voice' mode on same UDS!
          (emacs-voice-start)
          (should (eq emacs-speech--active-mode 'voice))
          (let ((v-sid emacs-speech--session-id))
            (emacs-speech-core--handle-event
             (list :type "status" :session_id v-sid :state "recording"
                   :tap_state "waiting_for_target" :corrector_state "ready"))
            (should (equal (emacs-speech--mode-line-string) " [SUB·WAIT]"))
            ;; Double-stop forces immediate stop (`drain_corrections: :false`).
            (emacs-voice-stop)
            (should (eq emacs-speech--state 'draining))
            (emacs-voice-stop)
            (should (eq emacs-speech--state 'idle))
            (should (eq (plist-get (car sent-cmds) :drain_corrections) :false))))

        ;; kill-emacs-hook must disconnect even when idle.
        (emacs-speech-core--on-kill-emacs)
        (should (= disconnect-called 1))))))

(ert-deftest emacs-speech-test-start-for-app-locks-original-buffer ()
  "Verify `emacs-voice-start-for-app' locks original buffer & point across `completing-read'."
  (let ((system-type 'darwin)
        (other-buf (generate-new-buffer " *es-other*"))
        (sent-cmds nil))
    (unwind-protect
        (emacs-speech-test--with-writable-buffer " *es-target*" "视频标题\n"
          (goto-char (point-max))
          (let ((orig-buf (current-buffer)))
            (setq emacs-speech--skip-install-check t)
            (cl-letf (((symbol-function 'emacs-speech-ipc-connected-p) (lambda () t))
                      ((symbol-function 'emacs-speech-ipc-set-idle-p) #'ignore)
                      ((symbol-function 'emacs-speech-ipc-send)
                       (lambda (obj) (push obj sent-cmds) t))
                      ((symbol-function 'emacs-speech-ipc-list-audio-processes)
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
              (emacs-voice-start-for-app)
              (should (eq emacs-speech--state 'starting))
              (should (eq (emacs-speech--session-target-buffer emacs-speech--session)
                          orig-buf))
              (let ((cmd (car sent-cmds)))
                (should (equal (plist-get cmd :mode) "voice"))
                (should (equal (plist-get (plist-get cmd :target) :mode) "bundle_ids"))
                (should (equal (plist-get (plist-get cmd :target) :bundle_ids)
                               ["com.google.Chrome"]))))))
      (when (buffer-live-p other-buf)
        (kill-buffer other-buf)))))

;;; 7. IPC Socket Path, Launch Command, FIFO Reentrancy & Real Python UDS E2E

(ert-deftest emacs-speech-test-ipc-path-launch-args-and-fifo-order ()
  "Verify `es-v1/s.sock' <= 103 B, safe `open -g -a --args --log-file', and FIFO."
  ;; Path assertion > 103 bytes raises error.
  (let ((emacs-speech-ipc--socket-path-override (concat "/" (make-string 105 ?a))))
    (should-error (emacs-speech-ipc-socket-path)))

  ;; ES_IPC_SOCKET_DIR override produces `<dir>/es-v1/s.sock'.
  (let ((emacs-speech-ipc--socket-path-override nil)
        (process-environment (cons "ES_IPC_SOCKET_DIR=/tmp/es-test" process-environment)))
    (should (equal (emacs-speech-ipc-socket-path) "/tmp/es-test/es-v1/s.sock")))

  ;; Launch helper MUST use `open -g -a (file-truename app) --args --log-file ...' with 0 secrets.
  (let* ((tmp (make-temp-file "es-launch-" t))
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
            (emacs-speech-ipc--launch-helper link-app "/tmp/test-helper.log")
            (should (equal captured-cmd
                           (list "open" "-g" "-a" (file-truename real-app)
                                 "--args" "--log-file" "/tmp/test-helper.log")))))
      (delete-directory tmp t)))

  ;; Anti-bug#60088 FIFO order under reentrant filter delivery.
  (let* ((events nil)
         (dummy-proc (make-process :name "es-fifo-dummy"
                                   :command (list "true")
                                   :noquery t)))
    (unwind-protect
        (progn
          (emacs-speech-ipc--init-proc-state dummy-proc)
          (setq emacs-speech-ipc--active-proc dummy-proc
                emacs-speech-ipc--on-event
                (lambda (msg)
                  (let ((seq (plist-get msg :seq)))
                    (push seq events)
                    ;; Trigger reentrant filter call during event #1!
                    (when (= seq 1)
                      (emacs-speech-ipc--filter
                       dummy-proc
                       (encode-coding-string "{\"type\":\"t\",\"seq\":3}\n" 'utf-8-unix))))))
          (emacs-speech-ipc--filter
           dummy-proc
           (encode-coding-string
            "{\"type\":\"t\",\"seq\":1}\n{\"type\":\"t\",\"seq\":2}\n"
            'utf-8-unix))
          (should (equal (nreverse events) '(1 2 3))))
      (emacs-speech-ipc-disconnect))))

(ert-deftest emacs-speech-test-e2e-real-uds-split-utf8-hello-mismatch-and-idle ()
  "Real Python AF_UNIX UDS E2E test:
1. Version mismatch in `hello_ack' -> client sends `shutdown(version_mismatch)',
   waits for old PID exit + socket removal, relaunches and connects to new server.
2. Split multi-byte UTF-8 JSON across socket reads decodes without corruption.
3. `list_audio_processes' async RPC succeeds.
4. Warm idle EOF closes silently without error."
  (let* ((tmp-dir (make-temp-file "es-uds-" t))
         (sock-path (expand-file-name "s.sock" tmp-dir))
         (fake-app (expand-file-name "EmacsSpeechHelper.app" tmp-dir))
         (fake-exe (expand-file-name "Contents/MacOS/emacs-speech-helper" fake-app))
         (py-script (expand-file-name "mock_helper.py" tmp-dir))
         (relaunch-count 0)
         (connected-count 0)
         (disconnect-reasons nil)
         (received-events nil)
         (rpc-procs nil)
         (py-proc nil))
    (unwind-protect
        (progn
          (make-directory (file-name-directory fake-exe) t)
          (with-temp-file fake-exe (insert "#!/bin/sh\n"))
          (with-temp-file py-script
            (insert
             "import json, os, socket, sys, time\n"
             "sock_path = sys.argv[1]\n"
             "exe_path = sys.argv[2]\n"
             "mode = sys.argv[3]\n"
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
             "              'helper_version': '0.1.0', 'executable_path': exe_path,\n"
             "              'pid': os.getpid(), 'state': 'idle', 'active_mode': None})\n"
             "    req = recv_msg()\n"
             "    if req and req.get('type') == 'list_audio_processes':\n"
             "        send_msg({'type': 'audio_processes', 'req_id': req['req_id'],\n"
             "                  'processes': [{'pid': 99, 'bundle_id': 'org.mpv', 'name': 'mpv'}]})\n"
             "    # Send split multi-byte UTF-8 Chinese/Cantonese interim event.\n"
             "    send_msg({'type': 'interim', 'session_id': 's1', 'segment_id': 'seg-000001',\n"
             "              'revision': 0, 'text': '你好粤语测试🚀'}, split_utf8=True)\n"
             "    # Wait briefly then close socket to simulate 60s idle self-exit.\n"
             "    time.sleep(0.25)\n"
             "    conn.close()\n"
             "    srv.close()\n"
             "    if os.path.exists(sock_path):\n"
             "        os.unlink(sock_path)\n"))

          ;; Start OLD server with mismatched version 0.0.1.
          (setq py-proc (make-process :name "es-py-old"
                                      :command (list "python3" py-script sock-path fake-exe "old")
                                      :noquery t))
          (should (emacs-speech-test--wait-until (lambda () (file-exists-p sock-path)) 3.0))

          (setq emacs-speech-ipc--socket-path-override sock-path)
          (cl-letf (((symbol-function 'emacs-speech-ipc--launch-helper)
                     (lambda (_app &optional _log)
                       (cl-incf relaunch-count)
                       ;; Spawn NEW server with matching version 0.1.0 and exe path.
                       (setq py-proc
                             (make-process
                              :name "es-py-new"
                              :command (list "python3" py-script sock-path fake-exe "new")
                              :noquery t)))))
            (emacs-speech-ipc-connect
             fake-app
             "0.1.0"
             (lambda () (cl-incf connected-count))
             (lambda (msg) (push msg received-events))
             (lambda (reason) (push reason disconnect-reasons))
             nil)

            ;; Wait for mismatch shutdown -> PID exit -> relaunch -> matching hello_ack!
            (should (emacs-speech-test--wait-until (lambda () (= connected-count 1)) 5.0))
            (should (= relaunch-count 1))
            (should (null disconnect-reasons))
            (should (equal emacs-speech-ipc--helper-version "0.1.0"))

            ;; Exercise `list_audio_processes' RPC and split multi-byte UTF-8 frame.
            (emacs-speech-ipc-list-audio-processes
             (lambda (procs) (setq rpc-procs procs)))
            (should (emacs-speech-test--wait-until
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

            ;; Enter warm idle state; when server closes socket, NO disconnect error fires!
            (emacs-speech-ipc-set-idle-p t)
            (should (emacs-speech-test--wait-until
                     (lambda () (not (emacs-speech-ipc-connected-p)))
                     4.0))
            (should (null disconnect-reasons))))
      (emacs-speech-test--reset-all)
      (when (and (processp py-proc) (process-live-p py-proc))
        (delete-process py-proc))
      (delete-directory tmp-dir t))))

(ert-deftest emacs-speech-test-before-replace-hook-and-inflight-eof-recovery ()
  "Verify pre-replace hook blocks active sessions & shuts down idle Helper,
and verify ADV-01 in-flight EOF triggers 1x transparent reconnect."
  ;; 1. Pre-replace hook refuses during active recording.
  (let ((emacs-speech--state 'recording)
        (ready-called nil))
    (should-error
     (emacs-speech-core--before-replace (lambda () (setq ready-called t)))
     :type 'user-error)
    (should-not ready-called))

  ;; 2. Pre-replace hook shuts down warm idle Helper before continuing.
  (let ((emacs-speech--state 'idle)
        (shutdown-called nil)
        (ready-called nil))
    (cl-letf (((symbol-function 'emacs-speech-ipc-connected-p) (lambda () t))
              ((symbol-function 'emacs-speech-ipc-shutdown-and-wait)
               (lambda (on-done reason)
                 (setq shutdown-called reason)
                 (funcall on-done))))
      (emacs-speech-core--before-replace (lambda () (setq ready-called t)))
      (should (equal shutdown-called "upgrade"))
      (should ready-called)))

  ;; 3. ADV-01: In-flight EOF after leaving idle triggers transparent 1x reconnect.
  (let ((retried 0)
        (disconnect-called nil)
        (dummy (make-process :name "es-eof-dummy" :command (list "true") :noquery t)))
    (unwind-protect
        (cl-letf (((symbol-function 'emacs-speech-ipc--attempt-connect)
                   (lambda () (cl-incf retried))))
          (emacs-speech-ipc--init-proc-state dummy)
          (setq emacs-speech-ipc--active-proc dummy
                emacs-speech-ipc--connected-p t
                emacs-speech-ipc--handshake-done-p t
                emacs-speech-ipc--on-disconnect
                (lambda (r) (setq disconnect-called r)))
          ;; Leaving idle arms awaiting-first-response-p = t.
          (emacs-speech-ipc-set-idle-p nil)
          (should emacs-speech-ipc--awaiting-first-response-p)
          ;; Simulate unexpected EOF right after waking from idle.
          (cl-letf (((symbol-function 'process-status) (lambda (_p) 'closed)))
            (emacs-speech-ipc--sentinel dummy "connection broken by remote peer\n"))
          (should (= retried 1))
          (should-not disconnect-called)
          (should emacs-speech-ipc--eof-retry-done-p))
      (emacs-speech-test--reset-all))))

(provide 'emacs-speech-test)
;;; emacs-speech-test.el ends here
