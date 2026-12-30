from __future__ import annotations

import asyncio
import contextlib
import logging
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
        is_window_active: ActiveWindowFn,
        on_anomaly: AnomalyCallback,
    ) -> None:
        self.camera = camera
        self.cam_cfg = cam_cfg
        self.audio_cfg = audio_cfg
        self._vad = vad_gate
        self._stt = stt_client
        self._is_window_active = is_window_active
        self._on_anomaly = on_anomaly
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

    def active_window_open(self) -> bool:
        return bool(self.cam_cfg.audio.always_on or self._is_window_active())

    def reset_pipeline(self) -> None:
        self._hpf.reset()
        self._vad.reset()
        self._segmenter.reset()
        self._frame_buf.clear()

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
        self.segments_emitted += 1
        result = await self._stt.transcribe_and_gate(segment.pcm16_16k)
        if not result.accepted:
            LOGGER.debug(
                "[audio:%s] dropped segment (%dms, reason=%s, raw=%r)",
                self.camera,
                segment.duration_ms,
                result.reason,
                result.raw_text,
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
            "[audio:%s] anomaly accepted (%.1f ms STT, %dms clip): %r",
            self.camera,
            result.latency_ms,
            segment.duration_ms,
            result.transcript,
        )
        await self._on_anomaly(event)

    async def run(self, stop_event: asyncio.Event) -> None:
        """Stream RTSP audio via PyAV with exponential backoff reconnect."""
        rtsp_url = (self.cam_cfg.audio.rtsp_url or "").strip()
        if not self.cam_cfg.audio.enabled or not rtsp_url:
            LOGGER.info("[audio:%s] disabled (no rtsp_url or audio.enabled=false)", self.camera)
            return

        backoff = self.audio_cfg.reconnect_initial_seconds
        while not stop_event.is_set():
            if not self.active_window_open():
                self.reset_pipeline()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=2.0)
                continue

            queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=64)
            loop = asyncio.get_running_loop()
            reader_task = asyncio.create_task(
                asyncio.to_thread(self._read_rtsp_blocking, rtsp_url, stop_event, loop, queue)
            )
            try:
                while not stop_event.is_set():
                    chunk = await queue.get()
                    if chunk is None:
                        break
                    await self.process_pcm16_chunk(chunk)
                backoff = self.audio_cfg.reconnect_initial_seconds
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.stream_errors += 1
                LOGGER.warning(
                    "[audio:%s] stream error (%s); retrying in %.1fs", self.camera, exc, backoff
                )
            finally:
                if not reader_task.done():
                    reader_task.cancel()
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
        stop_event: asyncio.Event,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[bytes | None],
    ) -> None:
        import av

        container: Any = None
        try:
            container = av.open(
                rtsp_url,
                options={"rtsp_transport": "tcp", "stimeout": "5000000"},
            )
            if not container.streams.audio:
                raise RuntimeError("RTSP stream has no audio track")
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SILERO_SAMPLE_RATE)

            for packet in container.demux(stream):
                if stop_event.is_set() or not self.active_window_open():
                    break
                for frame in packet.decode():
                    for resampled in resampler.resample(frame):
                        pcm = resampled.to_ndarray().tobytes()
                        if pcm:
                            asyncio.run_coroutine_threadsafe(queue.put(pcm), loop)
        except Exception as exc:
            self.stream_errors += 1
            LOGGER.warning("[audio:%s] RTSP reader exited: %s", self.camera, exc)
        finally:
            if container is not None:
                with contextlib.suppress(Exception):
                    container.close()
            asyncio.run_coroutine_threadsafe(queue.put(None), loop)
