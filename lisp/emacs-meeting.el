;;; emacs-meeting.el --- Live meeting transcription with AEC3 in current buffer -*- lexical-binding: t; -*-

;;; Commentary:
;; Thin user-facing entry point for `meeting' mode (physical microphone +
;; Process Tap far-end reference + 48 kHz AEC3).
;; Exposes exactly 3 plain `M-x' commands with zero default keybindings and
;; zero minor modes:
;; - `emacs-meeting-start'
;; - `emacs-meeting-stop'
;; - `emacs-meeting-toggle'

;;; Code:

(require 'emacs-speech-core)

;;;###autoload
(defun emacs-meeting-start ()
  "Start live meeting transcription directly in the current writable buffer."
  (interactive)
  (unless (eq system-type 'darwin)
    (user-error "emacs-speech 仅支持 macOS (Apple Silicon)"))
  (emacs-speech-core-start 'meeting))

;;;###autoload
(defun emacs-meeting-stop ()
  "Stop live `meeting' transcription gracefully with tail draining.
Calling a second time while draining forces an immediate stop."
  (interactive)
  (unless (eq system-type 'darwin)
    (user-error "emacs-speech 仅支持 macOS (Apple Silicon)"))
  (emacs-speech-core-stop 'meeting))

;;;###autoload
(defun emacs-meeting-toggle ()
  "Toggle live `meeting' transcription in the current buffer."
  (interactive)
  (unless (eq system-type 'darwin)
    (user-error "emacs-speech 仅支持 macOS (Apple Silicon)"))
  (emacs-speech-core-toggle 'meeting))

(provide 'emacs-meeting)
;;; emacs-meeting.el ends here
