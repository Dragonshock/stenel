# emacs-speech

Unified macOS (Apple Silicon) real-time speech & system audio transcription package for Emacs, backed by a single hidden multi-mode helper bundle (`EmacsSpeechHelper.app`):

- **`emacs-voice`**: Tap-Only host/system audio capture (zero microphone APIs) with GTCRN denoising sidechain, streaming Paraformer INT8 preview, cloud ASR refinement, and cross-sentence LLM subtitle correction.
- **`emacs-meeting`**: Physical microphone HAL capture + isolated Process Tap speaker reference with WebRTC AEC3 echo cancellation, streaming Paraformer INT8 preview, and meeting-domain LLM correction.
- **Zero Emacs startup overhead**: pure Elisp autoloaded commands (`:defer t`), zero `:pre-build`, and automatic 60 s idle helper self-exit back to 0 background processes / 0 MB RSS.
- **Spotlight & Alfred invisible**: built strictly inside `.noindex` directories (`build.noindex/`, `dist.noindex/`) and installed into `~/.config/emacs/var/emacs-speech.noindex/EmacsSpeechHelper.app` with `LSUIElement = true`.

## Requirements

- macOS 14.2+ on Apple Silicon (`arm64`)
- Emacs 29+ / 31+ on macOS
- Optional (for local source builds): Rust toolchain (`cargo`), Xcode Command Line Tools (`swiftc`)

## Quick Install

### 1. Emacs Configuration (`straight.el` + `use-package`, 0 ms startup cost)

```elisp
(when (eq system-type 'darwin)
  (straight-use-package
   '(emacs-speech
     :type git
     :host github
     :repo "Dragonshock/emacs-speech"
     :files (:defaults "assets.sha256" "scripts" "bundle")))

  (use-package emacs-voice
    :straight nil
    :defer t
    :commands (emacs-voice-start
               emacs-voice-start-for-app
               emacs-voice-stop
               emacs-voice-toggle))

  (use-package emacs-meeting
    :straight nil
    :defer t
    :commands (emacs-meeting-start
               emacs-meeting-stop
               emacs-meeting-toggle))

  (use-package emacs-speech-merge
    :straight nil
    :defer t
    :commands (emacs-speech-accept-hunk
               emacs-speech-reject-hunk
               emacs-speech-accept-clean-hunks
               emacs-speech-reject-segment
               emacs-speech-next-hunk
               emacs-speech-prev-hunk))

  (use-package emacs-speech-install
    :straight nil
    :defer t
    :commands (emacs-speech-install
               emacs-speech-build-from-source
               emacs-speech-doctor)))
```

### 2. Install Prebuilt Helper & Models

```bash
# Download verified Release tarball + models (reuses matching local models via hard/symlink)
./scripts/install.sh

# Only download/verify models into ${XDG_DATA_HOME:-~/.local/share}/emacs-speech/models
./scripts/install.sh --models-only

# Fall back to local source build if a prebuilt Release tarball is not yet available
./scripts/install.sh --source-fallback
```

`install.sh` checks `~/Library/Application Support/EmacsMeetingHelper/models` and `~/Library/Application Support/EmacsVideoSubHelper/models` before downloading; hash-matching files are hard-linked (or symlinked across volumes) with zero duplicate download.

### 3. Build From Source (First-Class Local Build)

```bash
# Fetch sherpa-onnx v2.0.3 arm64 static libraries (skipped automatically if already vendored)
./scripts/fetch-sherpa-onnx.sh

# Build inside build.noindex/ and atomically install into ~/.config/emacs/var/emacs-speech.noindex/
./scripts/build-app.sh --install

# Build and package release tarball + .sha256 inside dist.noindex/
./scripts/build-app.sh --release-tarball
```

Static library resolution order: `SHERPA_ONNX_VENDOR_DIR` -> `vendor/sherpa-onnx` -> `../v1/helper/vendor/sherpa-onnx`.

## Stable Local Code Signing (Preserves macOS TCC Grants)

Ad-hoc signatures (`-`) change their CDHash on every rebuild, which can require re-granting macOS Microphone / System Audio Recording permissions. Create a reusable local Keychain certificate once:

```bash
./scripts/setup-codesign.sh
```

`scripts/build-app.sh` and `scripts/install.sh` automatically detect the `Emacs Speech Local Signer` SHA-1 fingerprint (or `EMACS_SPEECH_CODESIGN_ID` if explicitly set) and sign without `--options runtime`.

## Cloud Credentials & Offline Mode

Create `~/.config/emacs-speech/credentials.env` (`chmod 600`):

```dotenv
CTAIGW_BASE_URL=https://api.example.com/v1
CTAIGW_API_KEY=your-asr-api-key-placeholder
CORRECTION_API_BASE=https://api.example.com/v1
CORRECTION_API_KEY=your-llm-api-key-placeholder
```

- If `~/.config/emacs-speech/credentials.env` is absent, the helper automatically checks `~/.config/emacs-meeting/credentials.env` (read-only fallback).
- If no API key is configured, both `emacs-voice` and `emacs-meeting` gracefully degrade to pure offline local Paraformer INT8 transcription without blocking recording.
- Credentials are never passed on the helper command line (`--log-file` is the only supported runtime flag).

## Repository Hygiene (Pre-Push Hook)

Enable the privacy and clean-repository gate once per clone:

```bash
ln -sf ../../scripts/pre-push .git/hooks/pre-push
```

The hook rejects commits containing personal absolute home paths, real e-mail addresses, hardcoded secrets, `.app` / `.a` / `.dylib` / `.onnx` / `credentials.env` files, or single files over 512 KB.

## Troubleshooting

- Run `M-x emacs-speech-doctor` inside Emacs to inspect helper version, code signature, `otool -L` dependencies, `.noindex` Spotlight status, model SHA-256 digests, and IPC socket health.
- Check helper logs at `~/.config/emacs/var/emacs-speech.noindex/helper.log`.
- macOS privacy permissions live under **System Settings -> Privacy & Security -> Microphone** (`emacs-meeting` only) and **Screen & System Audio Recording -> System Audio Recording Only** (`Emacs Speech Helper`).
