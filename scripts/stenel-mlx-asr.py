#!/usr/bin/env python3
"""Stenel local MLX ``Qwen3-ASR`` sidecar.

A tiny, dependency-light loopback HTTP service that exposes a DashScope-compatible
``POST /v1/services/aigc/multimodal-generation/generation`` route on top of
``mlx_qwen3_asr`` (Apple Metal GPU) so the Rust ``CloudAsrRefiner`` state machine can be
reused verbatim against a fully local, fully offline ASR backend.

Protocol / lifecycle contract (see ``src/mlx_asr.rs``):

* ``GET /``, ``HEAD /``, ``GET /health`` -> ``200 {"status":"ok","model":"<id>"}``
* ``POST /v1/services/aigc/multimodal-generation/generation`` -> DashScope 200 JSON
* ``POST /shutdown`` -> ``200 {"ok":true}`` then immediate graceful exit
* every ``POST`` requires ``Authorization: Bearer $STENEL_MLX_AUTH_TOKEN`` when that
  environment variable is non-empty (HTTP 401 ``InvalidApiKey`` otherwise);
  the token is **never** accepted from argv so it cannot leak via ``ps``.
* ``stdin`` EOF (parent pipe lease closed, including ``kill -9`` of the parent) ->
  ``os._exit(0)`` within milliseconds, so no orphan process can ever hold GPU memory.
* ``--idle-exit-secs N`` -> self-exit after N seconds without requests and without
  in-flight inference (second, independent anti-orphan guard).
* the single ready handshake line is written to ``stdout`` and flushed; every
  diagnostic line goes to ``stderr`` so the handshake can never be polluted.

``--mock`` keeps the whole server runnable with the standard library only (no
``mlx``, no ``mlx_qwen3_asr``, no ``numpy``) for Rust integration tests and CI.

Usage:
    python3 scripts/stenel-mlx-asr.py [--model ID] [--host 127.0.0.1] [--port 0]
                                      [--idle-exit-secs 120] [--no-warmup] [--mock]
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hmac
import io
import json
import os
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

DEFAULT_MODEL = "mlx-community/Qwen3-ASR-1.7B-8bit"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_IDLE_EXIT_SECS = 120

GENERATION_PATH = "/v1/services/aigc/multimodal-generation/generation"
SHUTDOWN_PATH = "/shutdown"
HEALTH_PATHS = ("/", "/health")

AUTH_TOKEN_ENV = "STENEL_MLX_AUTH_TOKEN"
MOCK_TEXT_ENV = "STENEL_MLX_MOCK_TEXT"

TARGET_SAMPLE_RATE = 16_000
MIN_SAMPLES = 400  # 25 ms @ 16 kHz: anything shorter is "too short" -> HTTP 400
CACHE_CLEAR_EVERY = 16
MAX_REQUEST_BYTES = 64 * 1024 * 1024
WARMUP_SAMPLES = 8_000  # 0.5 s of silence to compile the Metal shaders

LANGUAGE_MAP = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
    "cmn": "Chinese",
    "mandarin": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "en-us": "English",
    "en-gb": "English",
    "english": "English",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
}


def log(message: str) -> None:
    """Diagnostics only ever go to stderr; stdout is reserved for the handshake."""
    try:
        sys.stderr.write("[stenel-mlx-asr] %s\n" % message)
        sys.stderr.flush()
    except Exception:  # pragma: no cover - stderr closed by the parent
        pass


def map_language(raw) -> "str | None":
    """Map a DashScope / BCP-47-ish language hint onto a Qwen3-ASR language name."""
    if not isinstance(raw, str):
        return None
    key = raw.strip().lower()
    if not key:
        return None
    return LANGUAGE_MAP.get(key)


# ---------------------------------------------------------------------------
# DashScope payload helpers
# ---------------------------------------------------------------------------


def _content_text(content) -> str:
    """Flatten a DashScope ``content`` value (string or list of ``{"text": ...}``)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text
    return ""


def _iter_dicts(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _iter_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_dicts(child)


def _find_input_audio(content) -> "str | None":
    """Return the ``input_audio.data`` string anywhere inside a user message content."""
    for node in _iter_dicts(content):
        audio = node.get("input_audio")
        if isinstance(audio, dict):
            data = audio.get("data")
            if isinstance(data, str) and data.strip():
                return data
        data = node.get("input_audio")
        if isinstance(data, str) and data.strip():
            return data
    return None


def _strip_data_uri(data: str) -> bytes:
    """``data:audio/wav;base64,<...>`` -> raw WAV bytes (also accepts bare base64)."""
    payload = data.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    payload = "".join(payload.split())
    try:
        return base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid base64 audio payload: %s" % exc) from exc


# ---------------------------------------------------------------------------
# WAV decoding (stdlib only for --mock; numpy only for the real MLX path)
# ---------------------------------------------------------------------------


def decode_wav(raw: bytes):
    """Validate a PCM WAV payload -> ``(frames, channels, width, rate, pcm_bytes)``."""
    if not raw:
        raise ValueError("empty audio payload")
    try:
        with wave.open(io.BytesIO(raw), "rb") as handle:
            if handle.getcomptype() != "NONE":
                raise ValueError("compressed WAV payloads are not supported")
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.getnframes()
            data = handle.readframes(frames)
    except ValueError:
        raise
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError("invalid WAV payload: %s" % exc) from exc

    if channels < 1:
        raise ValueError("invalid channel count %d" % channels)
    if width not in (1, 2, 3, 4):
        raise ValueError("unsupported sample width %d bytes" % width)
    if rate <= 0:
        raise ValueError("invalid sample rate %d" % rate)
    if frames <= 0 or not data:
        raise ValueError("empty audio payload")
    if frames < MIN_SAMPLES:
        raise ValueError("audio too short: %d frames < %d" % (frames, MIN_SAMPLES))
    expected = frames * channels * width
    if len(data) < expected:
        raise ValueError("truncated PCM data: %d < %d bytes" % (len(data), expected))
    return frames, channels, width, rate, data


def to_float32_mono(frames: int, channels: int, width: int, rate: int, data: bytes):
    """Convert interleaved PCM bytes into a contiguous 16 kHz mono float32 array."""
    import numpy as np  # imported lazily so --mock never needs numpy

    if width == 1:
        samples = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        triplets = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        wide = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
        wide = np.where(wide >= 0x800000, wide - 0x1000000, wide)
        samples = wide.astype(np.float32) / 8388608.0
    else:
        samples = np.frombuffer(data, dtype="<i4").astype(np.float32) / 2147483648.0

    total = frames * channels
    samples = samples[:total]
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    if rate != TARGET_SAMPLE_RATE and samples.size:
        out_len = int(round(samples.size * TARGET_SAMPLE_RATE / float(rate)))
        out_len = max(out_len, 1)
        src = np.linspace(0.0, 1.0, samples.size, endpoint=False)
        dst = np.linspace(0.0, 1.0, out_len, endpoint=False)
        samples = np.interp(dst, src, samples)

    return np.ascontiguousarray(samples, dtype=np.float32)


def _extract_transcript(result) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        for key in ("text", "transcript", "transcription"):
            value = result.get(key)
            if isinstance(value, str):
                return value
        return ""
    for attr in ("text", "transcript", "transcription"):
        value = getattr(result, attr, None)
        if isinstance(value, str):
            return value
    if isinstance(result, (list, tuple)) and result:
        return _extract_transcript(result[0])
    return str(result)


def _extract_language(result, fallback: "str | None") -> str:
    for source in (result, getattr(result, "__dict__", None)):
        if isinstance(source, dict):
            for key in ("language", "lang"):
                value = source.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    for attr in ("language", "lang"):
        value = getattr(result, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return fallback or "auto"


# ---------------------------------------------------------------------------
# Sidecar state
# ---------------------------------------------------------------------------


class Sidecar:
    """Model session + serialized inference + lifecycle bookkeeping."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.model_id: str = str(args.model)
        self.token: str = (os.environ.get(AUTH_TOKEN_ENV) or "").strip()
        self.mock: bool = bool(args.mock)
        self.session = None
        self.mx = None
        # One lock serializes every Metal inference call: concurrent requests sharing
        # MLX command buffers can abort the process.
        self.infer_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.in_flight = 0
        self.inference_count = 0
        self.last_request_ts = time.monotonic()

    # -- lifecycle bookkeeping ------------------------------------------------

    def touch(self) -> None:
        with self.state_lock:
            self.last_request_ts = time.monotonic()

    def request_started(self) -> None:
        with self.state_lock:
            self.in_flight += 1
            self.last_request_ts = time.monotonic()

    def request_finished(self) -> None:
        with self.state_lock:
            if self.in_flight > 0:
                self.in_flight -= 1
            self.last_request_ts = time.monotonic()

    def is_idle_for(self, idle_secs: float) -> bool:
        with self.state_lock:
            if self.in_flight > 0:
                return False
            return (time.monotonic() - self.last_request_ts) >= idle_secs

    # -- model loading --------------------------------------------------------

    def load(self) -> "tuple[int, int]":
        """Load the model (offline-first) and warm the Metal shaders."""
        if self.mock:
            log("mock mode: skipping MLX model load entirely")
            return 0, 0

        import numpy as np  # local import: real path only
        import mlx.core as mx
        import mlx_qwen3_asr

        self.mx = mx

        load_started = time.monotonic()
        resolved = self.model_id
        if os.path.isdir(self.model_id):
            log("resolved model from local directory: %s" % resolved)
        else:
            try:
                from huggingface_hub import snapshot_download

                try:
                    resolved = snapshot_download(self.model_id, local_files_only=True)
                    log("resolved model from local HuggingFace cache: %s" % resolved)
                except Exception as exc:  # not cached yet -> let the session download it
                    log("model not cached (%s); loading %s online" % (exc, self.model_id))
                    resolved = self.model_id
            except ImportError:
                log("huggingface_hub unavailable; loading %s directly" % self.model_id)

        self.session = mlx_qwen3_asr.Session(resolved)
        load_ms = int(round((time.monotonic() - load_started) * 1000))
        log("model loaded in %d ms (%s)" % (load_ms, resolved))

        warmup_ms = 0
        if not self.args.no_warmup:
            warmup_started = time.monotonic()
            try:
                silence = np.zeros(WARMUP_SAMPLES, dtype=np.float32)
                self.session.transcribe(silence, language="Chinese")
            except Exception as exc:  # warmup is strictly best-effort
                log("warmup transcribe failed (ignored): %s" % exc)
            warmup_ms = int(round((time.monotonic() - warmup_started) * 1000))
            log("metal warmup in %d ms" % warmup_ms)
        else:
            log("warmup skipped (--no-warmup)")

        return load_ms, warmup_ms

    # -- inference ------------------------------------------------------------

    def _maybe_clear_cache(self) -> None:
        if self.mx is None:
            return
        self.inference_count += 1
        if self.inference_count % CACHE_CLEAR_EVERY != 0:
            return
        try:
            clear = getattr(self.mx, "clear_cache", None)
            if callable(clear):
                clear()
        except Exception as exc:  # version differences must never break inference
            log("mx.clear_cache() failed (ignored): %s" % exc)

    def transcribe_wav(self, raw_wav: bytes, language: "str | None", context: str) -> "tuple[str, str]":
        """Decode a WAV payload and transcribe it; raises ValueError on bad audio."""
        frames, channels, width, rate, pcm = decode_wav(raw_wav)

        if self.mock:
            override = (os.environ.get(MOCK_TEXT_ENV) or "").strip()
            if override:
                text = override
            else:
                text = "mock[%s]:ctx=%s:samples=%d" % (
                    language or "auto",
                    context[:60],
                    frames,
                )
            return text, language or "auto"

        import numpy as np  # noqa: F401  (ensure the real path has numpy)

        samples = to_float32_mono(frames, channels, width, rate, pcm)

        with self.infer_lock:
            result = self.session.transcribe(samples, language=language, context=context or "")
            self._maybe_clear_cache()

        text = _extract_transcript(result)
        return text, _extract_language(result, language)


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------


class SidecarHandler(BaseHTTPRequestHandler):
    server_version = "StenelMlxAsr/1.0"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    # Injected by make_server()
    state: Sidecar

    # -- plumbing -------------------------------------------------------------

    def log_message(self, fmt: str, *args) -> None:  # keep the default quiet, stderr only
        log("http %s - %s" % (self.address_string(), fmt % args))

    def _send_json(self, status: int, payload, include_body: bool = True) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if include_body:
                self.wfile.write(body)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _error(self, status: int, code: str, message: str, include_body: bool = True) -> None:
        self._send_json(status, {"code": code, "message": message}, include_body)

    def _path(self) -> str:
        try:
            return urlsplit(self.path).path or "/"
        except Exception:
            return "/"

    def _read_body(self) -> bytes:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return b""
        try:
            length = int(raw_length)
        except (TypeError, ValueError):
            raise ValueError("invalid Content-Length header")
        if length < 0:
            raise ValueError("negative Content-Length header")
        if length > MAX_REQUEST_BYTES:
            raise ValueError("request body too large (%d bytes)" % length)
        return self.rfile.read(length) if length else b""

    def _authorized(self) -> bool:
        token = self.state.token
        if not token:
            return True
        header = (self.headers.get("Authorization") or "").strip()
        scheme, _, value = header.partition(" ")
        if scheme.lower() != "bearer":
            return False
        return hmac.compare_digest(value.strip().encode("utf-8"), token.encode("utf-8"))

    # -- routes ---------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        path = self._path()
        if path in HEALTH_PATHS:
            self.state.touch()
            self._send_json(200, {"status": "ok", "model": self.state.model_id})
            return
        self._error(404, "NotFound", "unknown route: %s" % path)

    def do_HEAD(self) -> None:  # noqa: N802
        path = self._path()
        if path in HEALTH_PATHS:
            self.state.touch()
            self._send_json(200, {"status": "ok", "model": self.state.model_id}, include_body=False)
            return
        self._error(404, "NotFound", "unknown route: %s" % path, include_body=False)

    def do_POST(self) -> None:  # noqa: N802
        path = self._path()
        known = path in (GENERATION_PATH, SHUTDOWN_PATH)

        # Always drain the body first so HTTP/1.1 keep-alive framing stays intact.
        try:
            body = self._read_body()
        except ValueError as exc:
            self.close_connection = True
            self._error(400, "InvalidParameter", str(exc))
            return

        if not self._authorized():
            log("rejecting unauthorized POST %s" % path)
            self._error(401, "InvalidApiKey", "unauthorized")
            return

        if path == GENERATION_PATH:
            self._handle_generation(body)
            return
        if path == SHUTDOWN_PATH:
            self._handle_shutdown()
            return
        if not known:
            self._error(404, "NotFound", "unknown route: %s" % path)
            return

    def _handle_shutdown(self) -> None:
        log("shutdown requested over HTTP")
        self._send_json(200, {"ok": True})
        server = self.server

        def _delayed_exit() -> None:
            time.sleep(0.02)
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
            os._exit(0)

        threading.Thread(target=_delayed_exit, name="stenel-shutdown", daemon=True).start()

    def _handle_generation(self, body: bytes) -> None:
        started = time.monotonic()
        self.state.request_started()
        try:
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._error(400, "InvalidParameter", "invalid JSON body: %s" % exc)
                return
            if not isinstance(payload, dict):
                self._error(400, "InvalidParameter", "JSON body must be an object")
                return

            try:
                context, audio_ref, language = self._parse_request(payload)
            except ValueError as exc:
                self._error(400, "InvalidParameter", str(exc))
                return

            if audio_ref is None:
                self._error(400, "InvalidParameter", "missing input.messages[].content[].input_audio.data")
                return

            try:
                raw_wav = _strip_data_uri(audio_ref)
            except ValueError as exc:
                self._error(400, "InvalidParameter", str(exc))
                return

            try:
                text, detected = self.state.transcribe_wav(raw_wav, language, context)
            except ValueError as exc:
                self._error(400, "InvalidParameter", str(exc))
                return
            except Exception as exc:  # inference failure -> 500, Rust retries/degraded
                log("inference failed: %s" % exc)
                self._error(500, "InternalError", "inference failed: %s" % exc)
                return

            elapsed_ms = int(round((time.monotonic() - started) * 1000))
            self._send_json(
                200,
                {
                    "output": {"choices": [{"message": {"content": [{"text": text}]}}]},
                    "usage": {"language": detected, "elapsed_ms": elapsed_ms},
                },
            )
        finally:
            self.state.request_finished()

    def _parse_request(self, payload: dict) -> "tuple[str, str | None, str | None]":
        inputs = payload.get("input")
        messages = inputs.get("messages") if isinstance(inputs, dict) else None
        if messages is None:
            messages = payload.get("messages")
        if messages is None:
            messages = []
        if not isinstance(messages, list):
            raise ValueError("input.messages must be a list")

        context_parts = []
        audio_ref = None
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role") or "").strip().lower()
            content = message.get("content")
            if role == "system":
                text = _content_text(content)
                if text:
                    context_parts.append(text)
            elif role == "user" and audio_ref is None:
                audio_ref = _find_input_audio(content)

        parameters = payload.get("parameters")
        asr_options = parameters.get("asr_options") if isinstance(parameters, dict) else None
        language = None
        if isinstance(asr_options, dict):
            language = map_language(asr_options.get("language"))

        return "\n".join(context_parts).strip(), audio_ref, language


class SidecarServer(ThreadingHTTPServer):
    """Threaded loopback server with daemon worker threads."""

    daemon_threads = True
    allow_reuse_address = True


# ---------------------------------------------------------------------------
# Anti-orphan guards
# ---------------------------------------------------------------------------


def start_stdin_sentinel() -> None:
    """Exit as soon as the parent's pipe lease closes (EOF) or breaks."""

    def _watch() -> None:
        try:
            stream = sys.stdin.buffer
            while True:
                chunk = stream.read(1)
                if not chunk:
                    log("parent stdin pipe closed (EOF); exiting")
                    break
        except Exception as exc:
            log("parent stdin pipe sentinel failed (%s); exiting" % exc)
        os._exit(0)

    threading.Thread(target=_watch, name="stenel-stdin-sentinel", daemon=True).start()


def start_idle_watchdog(state: Sidecar, server: ThreadingHTTPServer, idle_exit_secs: float) -> None:
    """Exit when no request arrived for ``idle_exit_secs`` and nothing is in flight."""
    if idle_exit_secs <= 0:
        log("idle auto-exit disabled (--idle-exit-secs 0)")
        return

    def _watch() -> None:
        while True:
            time.sleep(min(1.0, max(idle_exit_secs / 4.0, 0.1)))
            try:
                if not state.is_idle_for(idle_exit_secs):
                    continue
                log("idle for %.0f s (> %.0f s); exiting" % (idle_exit_secs, idle_exit_secs))
                try:
                    server.shutdown()
                except Exception:
                    pass
                try:
                    server.server_close()
                except Exception:
                    pass
            except Exception as exc:
                log("idle watchdog error: %s" % exc)
            os._exit(0)

    threading.Thread(target=_watch, name="stenel-idle-watchdog", daemon=True).start()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv: "list[str] | None" = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="stenel-mlx-asr",
        description="Stenel local MLX Qwen3-ASR sidecar (DashScope-compatible loopback service)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="MLX model repo id or local path")
    parser.add_argument("--host", default=DEFAULT_HOST, help="bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=0, help="bind port (0 = OS-assigned free port)")
    parser.add_argument(
        "--idle-exit-secs",
        type=float,
        default=DEFAULT_IDLE_EXIT_SECS,
        help="self-exit after N idle seconds (0 disables)",
    )
    parser.add_argument("--no-warmup", action="store_true", help="skip the Metal shader warmup")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="stdlib-only mock mode (no mlx/numpy); echoes the parsed request",
    )
    return parser.parse_args(argv)


def main(argv: "list[str] | None" = None) -> int:
    args = parse_args(argv)
    state = Sidecar(args)

    if state.token:
        log("bearer-token authentication enabled")
    else:
        log("no %s set; POST routes are unauthenticated (loopback only)" % AUTH_TOKEN_ENV)

    # Start the stdin EOF sentinel BEFORE loading weights so a parent exit/crash mid-load
    # immediately aborts instead of finishing a 2.5 GB Metal allocation as an orphan.
    start_stdin_sentinel()

    try:
        load_ms, warmup_ms = state.load()
    except Exception as exc:
        log("failed to load MLX model %s: %s" % (state.model_id, exc))
        return 1

    try:
        server = SidecarServer((args.host, args.port), SidecarHandler)
    except OSError as exc:
        log("failed to bind %s:%d: %s" % (args.host, args.port, exc))
        return 1

    SidecarHandler.state = state
    port = int(server.server_address[1])

    handshake = {
        "status": "ready",
        "port": port,
        "model": state.model_id,
        "load_ms": load_ms,
        "warmup_ms": warmup_ms,
    }
    sys.stdout.write(json.dumps(handshake, ensure_ascii=False) + "\n")
    sys.stdout.flush()

    start_idle_watchdog(state, server, float(args.idle_exit_secs))

    log("serving on http://%s:%d (model=%s, mock=%s)" % (args.host, port, state.model_id, state.mock))
    try:
        server.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:
        log("interrupted; shutting down")
    finally:
        try:
            server.server_close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
