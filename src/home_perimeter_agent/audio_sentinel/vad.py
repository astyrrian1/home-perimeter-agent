from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

LOGGER = logging.getLogger(__name__)

_SESSION_CACHE_LOCK = threading.Lock()
_SHARED_SESSIONS: dict[tuple[Path, str, bool], Any] = {}


def _get_or_create_ort_session(
    path: Path,
    *,
    verify_sha256: bool,
    expected_sha256: str,
) -> Any:
    resolved = path.resolve()
    key = (resolved, expected_sha256, verify_sha256)
    with _SESSION_CACHE_LOCK:
        cached = _SHARED_SESSIONS.get(key)
        if cached is not None:
            return cached
        if not resolved.is_file():
            raise FileNotFoundError(
                f"Silero VAD v5 ONNX model not found at {resolved}. "
                "Download from https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
            )
        if verify_sha256:
            digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
            if digest != expected_sha256:
                raise ValueError(
                    f"Silero VAD v5 SHA256 mismatch: expected {expected_sha256}, got {digest}"
                )

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        session = ort.InferenceSession(
            str(resolved),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        _SHARED_SESSIONS[key] = session
        return session


SILERO_VAD_SHA256 = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"
SILERO_SAMPLE_RATE = 16000
SILERO_WINDOW_SAMPLES = 512  # 32 ms @ 16 kHz
SILERO_WINDOW_BYTES = SILERO_WINDOW_SAMPLES * 2
SILERO_CONTEXT_SAMPLES = 64
SILERO_FRAME_MS = 32
_INT16_SCALE = np.float32(1.0 / 32768.0)

DEFAULT_SILERO_MODEL_PATH = Path(__file__).resolve().parents[3] / "assets" / "silero_vad_v5.onnx"
CONTAINER_SILERO_MODEL_PATH = Path("/app/assets/silero_vad_v5.onnx")


def resolve_silero_model_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_override = os.environ.get("SILERO_VAD_MODEL_PATH", "").strip()
    if env_override:
        return Path(env_override)
    if DEFAULT_SILERO_MODEL_PATH.is_file():
        return DEFAULT_SILERO_MODEL_PATH
    if CONTAINER_SILERO_MODEL_PATH.is_file():
        return CONTAINER_SILERO_MODEL_PATH
    return DEFAULT_SILERO_MODEL_PATH


class SpeechProbabilityGate(Protocol):
    def reset(self) -> None: ...

    def speech_probability(self, pcm16_16k: bytes) -> float: ...


class SileroVadGate:
    """Local CPU Silero VAD v5 ONNX gate (~0.34% CPU per 16 kHz stream)."""

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        verify_sha256: bool = True,
        expected_sha256: str = SILERO_VAD_SHA256,
        vad_sample_rate: int = SILERO_SAMPLE_RATE,
    ) -> None:
        if vad_sample_rate not in (8000, SILERO_SAMPLE_RATE):
            raise ValueError(
                f"vad_sample_rate must be 8000 or {SILERO_SAMPLE_RATE}, got {vad_sample_rate}"
            )
        path = resolve_silero_model_path(model_path)
        self.model_path = path
        self.vad_sample_rate = int(vad_sample_rate)
        self._session: Any = _get_or_create_ort_session(
            path,
            verify_sha256=verify_sha256,
            expected_sha256=expected_sha256,
        )
        self._ctx_samples = 32 if self.vad_sample_rate == 8000 else SILERO_CONTEXT_SAMPLES
        self._model_win_samples = 256 if self.vad_sample_rate == 8000 else SILERO_WINDOW_SAMPLES
        self._sr = np.array(self.vad_sample_rate, dtype=np.int64)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._ctx_samples), dtype=np.float32)
        self._inp = np.zeros((1, self._ctx_samples + self._model_win_samples), dtype=np.float32)
        self._pending = np.empty(0, dtype=np.float32)
        self._last_prob = 0.0

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context.fill(0.0)
        self._inp.fill(0.0)
        self._pending = np.empty(0, dtype=np.float32)
        self._last_prob = 0.0

    def speech_probability(self, pcm16_16k: bytes) -> float:
        even = len(pcm16_16k) - (len(pcm16_16k) % 2)
        if even <= 0:
            return self._last_prob
        samples = np.frombuffer(pcm16_16k[:even], dtype="<i2").astype(np.float32)
        samples *= _INT16_SCALE
        buf = np.concatenate([self._pending, samples]) if self._pending.size > 0 else samples

        peak_prob: float | None = None
        offset = 0
        inp = self._inp
        ctx_n = self._ctx_samples
        win_n = SILERO_WINDOW_SAMPLES
        decimate = self.vad_sample_rate == 8000
        while offset + win_n <= buf.size:
            window = buf[offset : offset + win_n]
            model_window = 0.5 * (window[0::2] + window[1::2]) if decimate else window
            inp[0, :ctx_n] = self._context[0]
            inp[0, ctx_n:] = model_window
            out, next_state = self._session.run(
                None,
                {"input": inp, "state": self._state, "sr": self._sr},
            )
            self._state = next_state
            self._context[0, :] = model_window[-ctx_n:]
            prob = float(out.squeeze())
            self._last_prob = prob
            peak_prob = prob if peak_prob is None else max(peak_prob, prob)
            offset += win_n

        self._pending = buf[offset:].copy() if offset < buf.size else np.empty(0, dtype=np.float32)
        return self._last_prob if peak_prob is None else peak_prob


def try_create_silero_vad_gate(
    *,
    model_path: Path | None = None,
    verify_sha256: bool = True,
    vad_sample_rate: int = SILERO_SAMPLE_RATE,
) -> SileroVadGate | None:
    """Create SileroVadGate or log clearly and return None if unavailable."""
    try:
        return SileroVadGate(
            model_path=model_path,
            verify_sha256=verify_sha256,
            vad_sample_rate=vad_sample_rate,
        )
    except Exception as exc:
        LOGGER.error("Silero VAD v5 unavailable (%s); audio sentinel degraded", exc)
        return None


@dataclass(frozen=True)
class SpeechSegment:
    pcm16_16k: bytes
    duration_ms: int
    speech_ms: int
    vad_peak: float
    frame_count: int
    ended_by: Literal["silence", "max_clip"]


class SpeechSegmenter:
    """Frame-level speech segmenter with pre-roll, min-speech, silence hangover, and max clip."""

    def __init__(
        self,
        *,
        threshold: float = 0.58,
        min_speech_ms: int = 400,
        end_silence_ms: int = 600,
        max_clip_ms: int = 8000,
        pre_roll_ms: int = 300,
        frame_ms: int = SILERO_FRAME_MS,
    ) -> None:
        self.threshold = float(threshold)
        self.min_speech_ms = int(min_speech_ms)
        self.end_silence_ms = int(end_silence_ms)
        self.max_clip_ms = int(max_clip_ms)
        self.pre_roll_ms = int(pre_roll_ms)
        self.frame_ms = int(frame_ms)

        pre_roll_frames = math.ceil(self.pre_roll_ms / self.frame_ms) if self.pre_roll_ms > 0 else 0
        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_frames)
        self._frames: list[bytes] = []
        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._vad_peak = 0.0

    def reset(self) -> None:
        self._pre_roll.clear()
        self._frames.clear()
        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._vad_peak = 0.0

    def feed(self, frame_pcm16: bytes, probability: float) -> SpeechSegment | None:
        """Feed one 32 ms PCM16 frame and its VAD probability. Returns a finalized segment if closed."""
        is_speech = probability >= self.threshold

        if not self._in_speech:
            if is_speech:
                self._in_speech = True
                self._frames = [*self._pre_roll, frame_pcm16]
                self._pre_roll.clear()
                self._speech_ms = self.frame_ms
                self._silence_ms = 0
                self._vad_peak = probability
                if len(self._frames) * self.frame_ms >= self.max_clip_ms:
                    return self._finalize(ended_by="max_clip")
            else:
                self._pre_roll.append(frame_pcm16)
            return None

        self._frames.append(frame_pcm16)
        self._vad_peak = max(self._vad_peak, probability)
        if is_speech:
            self._speech_ms += self.frame_ms
            self._silence_ms = 0
        else:
            self._silence_ms += self.frame_ms

        total_ms = len(self._frames) * self.frame_ms
        if total_ms >= self.max_clip_ms:
            return self._finalize(ended_by="max_clip")
        if self._silence_ms >= self.end_silence_ms:
            return self._finalize(ended_by="silence")
        return None

    def _finalize(self, *, ended_by: Literal["silence", "max_clip"]) -> SpeechSegment | None:
        frames = self._frames
        speech_ms = self._speech_ms
        vad_peak = self._vad_peak
        self._frames = []
        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._vad_peak = 0.0

        if speech_ms < self.min_speech_ms or not frames:
            return None
        return SpeechSegment(
            pcm16_16k=b"".join(frames),
            duration_ms=len(frames) * self.frame_ms,
            speech_ms=speech_ms,
            vad_peak=vad_peak,
            frame_count=len(frames),
            ended_by=ended_by,
        )
