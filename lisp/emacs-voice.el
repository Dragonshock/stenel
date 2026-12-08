;;; emacs-voice.el --- Live host/video audio subtitles in current Emacs buffer -*- lexical-binding: t; -*-

;;; Commentary:
;; Thin user-facing entry point for `voice' mode (system/video/browser audio
;; Process Tap capture, zero microphone APIs).
;; Exposes exactly 4 plain `M-x' commands with zero default keybindings and
;; zero minor modes:
;; - `emacs-voice-start'
;; - `emacs-voice-start-for-app'
;; - `emacs-voice-stop'
;; - `emacs-voice-toggle'

;;; Code:

(require 'emacs-speech-core)

;;;###autoload
(defun emacs-voice-start ()
  "Start live host/video audio transcription directly in the current buffer.
Captures global system audio (excluding Helper) with zero microphone access."
  (interactive)
  (unless (eq system-type 'darwin)
    (user-error "emacs-speech 仅支持 macOS (Apple Silicon)"))
  (emacs-speech-core-start 'voice))

;;;###autoload
(defun emacs-voice-start-for-app ()
  "Query active audio-producing apps and start whitelist capture in current buffer.
Validates and locks the current writable buffer and point BEFORE opening
`completing-read'."
  (interactive)
  (unless (eq system-type 'darwin)
    (user-error "emacs-speech 仅支持 macOS (Apple Silicon)"))
  (emacs-speech-core-start-for-app))

;;;###autoload
(defun emacs-voice-stop ()
  "Stop live `voice' transcription gracefully with tail draining.
Calling a second time while draining forces an immediate stop."
  (interactive)
  (unless (eq system-type 'darwin)
    (user-error "emacs-speech 仅支持 macOS (Apple Silicon)"))
  (emacs-speech-core-stop 'voice))

;;;###autoload
(defun emacs-voice-toggle ()
  "Toggle live `voice' transcription in the current buffer."
  (interactive)
  (unless (eq system-type 'darwin)
    (user-error "emacs-speech 仅支持 macOS (Apple Silicon)"))
  (emacs-speech-core-toggle 'voice))

(provide 'emacs-voice)
;;; emacs-voice.el ends here
