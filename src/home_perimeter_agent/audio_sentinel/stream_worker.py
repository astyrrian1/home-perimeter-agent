from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from ..settings import AudioSentinelConfig, CameraConfig
from ..triage.policy import AudioAnomalyEvent
from .dsp import ButterworthHighPass2
from .stt_client import GraniteSttClient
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
        queue_maxsize: int = 64,
    ) -> None:
        self.camera = camera
        self.cam_cfg = cam_cfg
        self.audio_cfg = audio_cfg
        self._vad = vad_gate
        self._stt = stt_client
        self._is_audio_enabled = is_audio_enabled
        self._is_window_active = is_window_active
        self._on_anomaly = on_anomaly
        self._queue_maxsize = queue_maxsize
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
        self.segments_emitted = 0
        self.anomalies_emitted = 0
        self.stream_errors = 0
        self.dropped_frames = 0

    def active_window_open(self) -> bool:
        """Check opt-in toggle first; always_on never bypasses an OFF/unhydrated toggle."""
        if not self._is_audio_enabled():
            return False
        return bool(self.cam_cfg.audio.always_on or self._is_window_active())

    def reset_pipeline(self) -> None:
        self._hpf.reset()
        self._vad.reset()
        self._segmenter.reset()
        self._frame_buf.clear()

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

    async def process_pcm16_chunk(self, pcm16_16k: bytes) -> None:
        """Process decoded 16 kHz mono PCM16 bytes through HPF, VAD, and segmenter."""
        if not self.active_window_open():
            if self._frame_buf:
                self.reset_pipeline()
            return

        filtered = self._hpf.process_pcm16(pcm16_16k)
        self._frame_buf.extend(filtered)

        while len(self._frame_buf) >= SILERO_WINDOW_BYTES:
            frame = bytes(self._frame_buf[:SILERO_WINDOW_BYTES])
            del self._frame_buf[:SILERO_WINDOW_BYTES]
            prob = self._vad.speech_probability(frame)
            segment = self._segmenter.feed(frame, prob)
            if segment is not None:
                await self._handle_segment(segment)

    async def _handle_segment(self, segment: SpeechSegment) -> None:
        if not self.active_window_open():
            return
        self.segments_emitted += 1
        result = await self._stt.transcribe_and_gate(segment.pcm16_16k)
        if not result.accepted:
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
                    chunk = await queue.get()
                    if chunk is None:
                        break
                    received_frames = True
                    await self.process_pcm16_chunk(chunk)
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

            for packet in container.demux(stream):
                if session_stop.is_set() or not self.active_window_open():
                    break
                for frame in packet.decode():
                    for resampled in resampler.resample(frame):
                        pcm = resampled.to_ndarray().tobytes()
                        if pcm:
                            with contextlib.suppress(RuntimeError):
                                loop.call_soon_threadsafe(self._enqueue_frame, queue, pcm)
        except Exception as exc:
            self.stream_errors += 1
            LOGGER.warning("[audio:%s] RTSP reader exited: %s", self.camera, exc)
        finally:
            if container is not None:
                with contextlib.suppress(Exception):
                    container.close()
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._enqueue_frame, queue, None)
