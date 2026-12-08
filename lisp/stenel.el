;;; stenel.el --- Live transcription straight into the current Emacs buffer -*- lexical-binding: t; -*-

;;; Commentary:
;; Single public entry point for `stenel' (helper, IPC, buffer and merge
;; modules are all loaded through `stenel-core').
;; Exposes exactly 5 plain `M-x' commands with zero default keybindings and
;; zero minor modes:
;; - `stenel-mic'   : physical microphone + 48 kHz AEC3
;; - `stenel-audio' : system/video/browser Process Tap audio (no mic access)
;; - `stenel-app'   : pick one active audio-producing app to capture
;; - `stenel-stop'  : graceful stop with tail draining (2nd call force-stops)
;; - `stenel-toggle': start or stop whichever mode ran last

;;; Code:

(require 'stenel-core)

;;;###autoload
(defun stenel-mic ()
  "Start live microphone transcription in the current writable buffer."
  (interactive)
  (unless (eq system-type 'darwin)
    (user-error "stenel 仅支持 macOS (Apple Silicon)"))
  (stenel-core-start 'mic))

;;;###autoload
(defun stenel-audio ()
  "Start live host/video audio transcription in the current writable buffer.
Captures global system audio (excluding the Helper) with zero microphone access."
  (interactive)
  (unless (eq system-type 'darwin)
    (user-error "stenel 仅支持 macOS (Apple Silicon)"))
  (stenel-core-start 'audio))

;;;###autoload
(defun stenel-app ()
  "Capture one selected audio-producing app into the current buffer.
Queries active audio-producing apps, then validates and locks the current
writable buffer and point BEFORE opening `completing-read'."
  (interactive)
  (unless (eq system-type 'darwin)
    (user-error "stenel 仅支持 macOS (Apple Silicon)"))
  (stenel-core-start-for-app))

;;;###autoload
(defun stenel-stop ()
  "Stop live transcription gracefully with tail draining.
Calling a second time while draining forces an immediate stop."
  (interactive)
  (unless (eq system-type 'darwin)
    (user-error "stenel 仅支持 macOS (Apple Silicon)"))
  (stenel-core-stop))

;;;###autoload
(defun stenel-toggle ()
  "Toggle live transcription in the current buffer.
Starts the most recently used mode (or `stenel-default-mode') when idle."
  (interactive)
  (unless (eq system-type 'darwin)
    (user-error "stenel 仅支持 macOS (Apple Silicon)"))
  (stenel-core-toggle))

(provide 'stenel)
;;; stenel.el ends here
