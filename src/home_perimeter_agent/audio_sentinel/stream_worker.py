from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from ..settings import AudioSentinelConfig, CameraConfig
from ..triage.policy import AudioAnomalyEvent
from .dsp import ButterworthHighPass2
from .stt_client import GraniteSttClient, TranscriptionResult
from .vad import (
    SILERO_SAMPLE_RATE,
    SILERO_WINDOW_BYTES,
    SpeechProbabilityGate,
    SpeechSegment,
    SpeechSegmenter,
)

LOGGER = logging.getLogger(__name__)

AnomalyCallback = Callable[[AudioAnomalyEvent], Awaitable[None]]
ActiveWindowFn = Callable[[], bool]
SttResultCallback = Callable[[TranscriptionResult], None]

# Batch ~128 ms (4 x 32 ms Silero frames) per reader->loop wakeup to cut epoll overhead.
_DEFAULT_MIN_ENQUEUE_BYTES = SILERO_WINDOW_BYTES * 4
_COMPACT_THRESHOLD_BYTES = SILERO_WINDOW_BYTES * 16
_WINDOW_POLL_INTERVAL_SECONDS = 0.25


class CameraAudioStreamWorker:
    """Per-camera PyAV RTSP AAC -> 16 kHz mono PCM16 -> HPF -> Silero VAD -> Granite STT."""

    def __init__(
        self,
        *,
        camera: str,
        cam_cfg: CameraConfig,
        audio_cfg: AudioSentinelConfig,
        vad_gate: SpeechProbabilityGate,
        stt_client: GraniteSttClient,
        is_audio_enabled: ActiveWindowFn,
        is_window_active: ActiveWindowFn,
        on_anomaly: AnomalyCallback,
        on_stt_result: SttResultCallback | None = None,
        queue_maxsize: int = 64,
        min_enqueue_bytes: int = _DEFAULT_MIN_ENQUEUE_BYTES,
        stt_reject_cooldown_seconds: float = 2.0,
    ) -> None:
        self.camera = camera
        self.cam_cfg = cam_cfg
        self.audio_cfg = audio_cfg
        self._vad = vad_gate
        self._stt = stt_client
        self._is_audio_enabled = is_audio_enabled
        self._is_window_active = is_window_active
        self._on_anomaly = on_anomaly
        self._on_stt_result = on_stt_result
        self._queue_maxsize = queue_maxsize
        self._min_enqueue_bytes = max(SILERO_WINDOW_BYTES, int(min_enqueue_bytes))
        self._hpf = ButterworthHighPass2(
            cutoff_hz=audio_cfg.hpf_cutoff_hz,
            sample_rate_hz=SILERO_SAMPLE_RATE,
        )
        self._segmenter = SpeechSegmenter(
            threshold=audio_cfg.vad_threshold,
            min_speech_ms=audio_cfg.min_speech_ms,
            end_silence_ms=audio_cfg.end_silence_ms,
            max_clip_ms=audio_cfg.max_clip_ms,
            pre_roll_ms=audio_cfg.pre_roll_ms,
        )
        self._frame_buf = bytearray()
        self._frame_offset = 0
        self._window_open_event = threading.Event()
        self._stt_task: asyncio.Task[None] | None = None
        self._stt_reject_cooldown_seconds = max(0.0, float(stt_reject_cooldown_seconds))
        self._stt_reject_cooldown_until: float = 0.0
        self.connected: bool = False
        self.frames_received: int = 0
        self.segments_emitted = 0
        self.anomalies_emitted = 0
        self.stream_errors = 0
        self.dropped_frames = 0

    def active_window_open(self) -> bool:
        """Check opt-in toggle first; always_on never bypasses an OFF/unhydrated toggle."""
        if not self._is_audio_enabled():
            self._window_open_event.clear()
            return False
        is_open = bool(self.cam_cfg.audio.always_on or self._is_window_active())
        if is_open:
            self._window_open_event.set()
        else:
            self._window_open_event.clear()
        return is_open

    def _on_stt_task_done(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self.stream_errors += 1
            LOGGER.warning(
                "[audio:%s] background STT task failed: %s",
                self.camera,
                exc,
                exc_info=exc,
            )

    async def drain_stt(self) -> None:
        """Await any in-flight background STT task."""
        task = self._stt_task
        if task is not None and not task.done():
            await task

    def reset_pipeline(self) -> None:
        self._hpf.reset()
        self._vad.reset()
        self._segmenter.reset()
        self._frame_buf.clear()
        self._frame_offset = 0

    def _enqueue_frame(self, queue: asyncio.Queue[bytes | None], item: bytes | None) -> None:
        try:
            queue.put_nowait(item)
        except asyncio.QueueFull:
            if item is None:
                # Make room for EOF sentinel so consumer never deadlocks waiting for reader exit.
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    queue.put_nowait(None)
                return
            self.dropped_frames += 1

    async def process_pcm16_chunk(self, pcm16_16k: bytes, *, await_stt: bool = True) -> None:
        """Process decoded 16 kHz mono PCM16 bytes through HPF, VAD, and segmenter."""
        if not self.active_window_open():
            if self._frame_buf:
                self.reset_pipeline()
            return

        filtered = self._hpf.process_pcm16(pcm16_16k)
        buf = self._frame_buf
        buf.extend(filtered)
        offset = self._frame_offset
        buf_len = len(buf)

        while (buf_len - offset) >= SILERO_WINDOW_BYTES:
            end = offset + SILERO_WINDOW_BYTES
            frame = bytes(buf[offset:end])
            offset = end
            prob = self._vad.speech_probability(frame)
            segment = self._segmenter.feed(frame, prob)
            if segment is not None:
                self._frame_offset = offset
                if await_stt:
                    await self._handle_segment(segment)
                elif self._stt_task is not None and not self._stt_task.done():
                    LOGGER.debug("[audio:%s] skipping overlapping segment (STT busy)", self.camera)
                elif time.monotonic() < self._stt_reject_cooldown_until:
                    LOGGER.debug(
                        "[audio:%s] skipping segment during reject cooldown", self.camera
                    )
                else:
                    self._stt_task = asyncio.create_task(self._handle_segment(segment))
                    self._stt_task.add_done_callback(self._on_stt_task_done)
                offset = self._frame_offset
                buf_len = len(buf)
                if not self.active_window_open():
                    self.reset_pipeline()
                    return

        if offset >= buf_len:
            buf.clear()
            self._frame_offset = 0
        elif offset >= _COMPACT_THRESHOLD_BYTES:
            del buf[:offset]
            self._frame_offset = 0
        else:
            self._frame_offset = offset

    async def _handle_segment(self, segment: SpeechSegment) -> None:
        if not self.active_window_open():
            return
        self.segments_emitted += 1
        result = await self._stt.transcribe_and_gate(segment.pcm16_16k)
        if self._on_stt_result is not None:
            self._on_stt_result(result)
        if not result.accepted:
            if result.reason in {"nospeech_or_empty", "below_min_words"} and (
                self._stt_reject_cooldown_seconds > 0.0
            ):
                self._stt_reject_cooldown_until = (
                    time.monotonic() + self._stt_reject_cooldown_seconds
                )
            LOGGER.debug(
                "[audio:%s] dropped segment (%dms, reason=%s, word_count=%d, char_len=%d)",
                self.camera,
                segment.duration_ms,
                result.reason,
                len(result.words),
                len(result.raw_text),
            )
            return

        self.anomalies_emitted += 1
        event = AudioAnomalyEvent(
            camera=self.camera,
            transcript=result.transcript,
            duration_ms=segment.duration_ms,
            vad_peak=segment.vad_peak,
            timestamp_iso=datetime.now(UTC).isoformat(),
            snapshot_url=self.cam_cfg.audio.snapshot_url,
        )
        LOGGER.info(
            "[audio:%s] anomaly accepted (%.1f ms STT, %dms clip, word_count=%d, char_len=%d)",
            self.camera,
            result.latency_ms,
            segment.duration_ms,
            len(result.words),
            len(result.transcript),
        )
        await self._on_anomaly(event)

    async def run(self, stop_event: asyncio.Event) -> None:
        """Stream RTSP audio via PyAV with exponential backoff reconnect."""
        rtsp_url = self.cam_cfg.audio.effective_stream_url
        if not self.cam_cfg.audio.enabled or not rtsp_url:
            LOGGER.info(
                "[audio:%s] disabled (no stream_url/rtsp_url or audio.enabled=false)", self.camera
            )
            return

        backoff = self.audio_cfg.reconnect_initial_seconds
        while not stop_event.is_set():
            if not self.active_window_open():
                self.reset_pipeline()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=2.0)
                continue

            queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=self._queue_maxsize)
            session_stop = threading.Event()
            loop = asyncio.get_running_loop()
            reader_task = asyncio.create_task(
                asyncio.to_thread(
                    self._read_rtsp_blocking,
                    rtsp_url,
                    session_stop,
                    loop,
                    queue,
                )
            )
            received_frames = False
            try:
                while not stop_event.is_set():
                    try:
                        chunk = await asyncio.wait_for(
                            queue.get(), timeout=_WINDOW_POLL_INTERVAL_SECONDS
                        )
                    except TimeoutError:
                        if not self.active_window_open():
                            break
                        continue
                    if chunk is None:
                        break
                    received_frames = True
                    await self.process_pcm16_chunk(chunk, await_stt=False)
                if received_frames:
                    backoff = self.audio_cfg.reconnect_initial_seconds
            except asyncio.CancelledError:
                session_stop.set()
                raise
            except Exception as exc:
                self.stream_errors += 1
                LOGGER.warning(
                    "[audio:%s] stream error (%s); retrying in %.1fs", self.camera, exc, backoff
                )
            finally:
                session_stop.set()
                if self._stt_task is not None and not self._stt_task.done():
                    self._stt_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await self._stt_task
                self._stt_task = None
                if not reader_task.done():
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await reader_task
                self.reset_pipeline()

            if not stop_event.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                backoff = min(backoff * 2.0, self.audio_cfg.reconnect_max_seconds)

    def _read_rtsp_blocking(
        self,
        rtsp_url: str,
        session_stop: threading.Event,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[bytes | None],
    ) -> None:
        import av

        container: Any = None
        try:
            container = av.open(
                rtsp_url,
                options={"rtsp_transport": "tcp", "timeout": "5000000"},
            )
            if not container.streams.audio:
                raise RuntimeError("RTSP stream has no audio track")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SILERO_SAMPLE_RATE)
            pending = bytearray()
            min_enqueue = self._min_enqueue_bytes
            next_window_check = time.monotonic() + _WINDOW_POLL_INTERVAL_SECONDS
            self.connected = True

            for packet in container.demux(stream):
                if session_stop.is_set():
                    break
                now = time.monotonic()
                if now >= next_window_check:
                    if not self._window_open_event.is_set():
                        self.connected = False
                        break
                    next_window_check = now + _WINDOW_POLL_INTERVAL_SECONDS
                try:
                    frames = packet.decode()
                except av.FFmpegError as exc:
                    self.dropped_frames += 1
                    LOGGER.debug("[audio:%s] skipping corrupt audio packet: %s", self.camera, exc)
                    continue
                for frame in frames:
                    for resampled in resampler.resample(frame):
                        pcm = resampled.to_ndarray().tobytes()
                        if pcm:
                            pending.extend(pcm)
                            if len(pending) >= min_enqueue:
                                chunk = bytes(pending)
                                pending.clear()
                                self.frames_received += 1
                                with contextlib.suppress(RuntimeError):
                                    loop.call_soon_threadsafe(self._enqueue_frame, queue, chunk)
        except Exception as exc:
            self.stream_errors += 1
            LOGGER.warning("[audio:%s] RTSP reader exited: %s", self.camera, exc)
        finally:
            self.connected = False
            if container is not None:
                with contextlib.suppress(Exception):
                    container.close()
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._enqueue_frame, queue, None)
