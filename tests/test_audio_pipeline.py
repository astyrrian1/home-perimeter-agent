from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
from pathlib import Path

import httpx
import numpy as np
import pytest
from pydantic import ValidationError

from home_perimeter_agent.audio_sentinel.dsp import ButterworthHighPass2
from home_perimeter_agent.audio_sentinel.mqtt_publisher import AudioMqttPublisher
from home_perimeter_agent.audio_sentinel.stream_worker import CameraAudioStreamWorker
from home_perimeter_agent.audio_sentinel.stt_client import (
    GraniteSttClient,
    clean_stt_transcript,
    passes_word_gate,
)
from home_perimeter_agent.audio_sentinel.vad import (
    SILERO_FRAME_MS,
    SILERO_VAD_SHA256,
    SILERO_WINDOW_BYTES,
    SILERO_WINDOW_SAMPLES,
    SileroVadGate,
    SpeechSegmenter,
    try_create_silero_vad_gate,
)
from home_perimeter_agent.settings import AudioSentinelConfig, CameraAudioConfig, CameraConfig
from home_perimeter_agent.triage.policy import AudioAnomalyEvent

ASSET_PATH = Path(__file__).resolve().parents[1] / "assets" / "silero_vad_v5.onnx"


def _sine_wave(freq_hz: float, duration_s: float = 1.0, sample_rate: int = 16000) -> np.ndarray:
    t = np.arange(int(sample_rate * duration_s), dtype=np.float32) / sample_rate
    return (0.5 * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


def test_hpf_attenuates_dc_and_wind_and_passes_speech() -> None:
    hpf = ButterworthHighPass2(cutoff_hz=250.0, sample_rate_hz=16000)

    # DC offset settles near zero
    dc = np.full(16000, 0.5, dtype=np.float32)
    dc_out = hpf.process_float32(dc)
    assert np.abs(dc_out[4000:]).max() < 0.01

    # Low-frequency wind rumble (40 Hz) heavily attenuated
    hpf.reset()
    wind = _sine_wave(40.0)
    wind_out = hpf.process_float32(wind)
    wind_ratio = float(np.sqrt(np.mean(wind_out[4000:] ** 2)) / np.sqrt(np.mean(wind[4000:] ** 2)))
    assert wind_ratio < 0.05

    # Speech band (1500 Hz) preserved near unity gain
    hpf.reset()
    speech = _sine_wave(1500.0)
    speech_out = hpf.process_float32(speech)
    speech_ratio = float(
        np.sqrt(np.mean(speech_out[4000:] ** 2)) / np.sqrt(np.mean(speech[4000:] ** 2))
    )
    assert speech_ratio > 0.98

    # Streaming chunk continuity matches single-shot processing
    hpf_chunk = ButterworthHighPass2(cutoff_hz=250.0, sample_rate_hz=16000)
    part1 = hpf_chunk.process_float32(speech[:333])
    part2 = hpf_chunk.process_float32(speech[333:])
    assert np.allclose(np.concatenate([part1, part2]), speech_out, atol=1e-6)


def test_segmenter_pre_roll_min_speech_and_max_clip() -> None:
    seg = SpeechSegmenter(
        threshold=0.58,
        min_speech_ms=400,
        end_silence_ms=600,
        max_clip_ms=8000,
        pre_roll_ms=300,
    )

    def frame(tag: int) -> bytes:
        return bytes([tag & 0xFF]) * SILERO_WINDOW_BYTES

    # 12 silence frames (pre-roll holds ceil(300/32) = 10 frames)
    for i in range(12):
        assert seg.feed(frame(i), 0.1) is None

    # 13 speech frames (416 ms >= 400 ms)
    for i in range(13):
        assert seg.feed(frame(100 + i), 0.9) is None

    # Trailing silence until 600 ms (ceil(600/32) = 19 frames)
    emitted = None
    for i in range(19):
        emitted = seg.feed(frame(200 + i), 0.1)
        if emitted is not None:
            break

    assert emitted is not None
    assert emitted.ended_by == "silence"
    assert emitted.speech_ms == 13 * SILERO_FRAME_MS
    # Includes 10 pre-roll frames + 13 speech + 19 silence
    assert emitted.frame_count == 10 + 13 + 19
    assert emitted.pcm16_16k[:SILERO_WINDOW_BYTES] == frame(2)
    assert emitted.vad_peak == pytest.approx(0.9)

    # Short burst (3 frames = 96 ms < 400 ms) is discarded cleanly
    seg.reset()
    for _ in range(3):
        assert seg.feed(frame(1), 0.85) is None
    for _ in range(25):
        assert seg.feed(frame(0), 0.05) is None

    # Continuous speech hits max_clip_ms = 8000
    seg.reset()
    max_emitted = None
    for _ in range(300):
        res = seg.feed(frame(5), 0.95)
        if res is not None:
            max_emitted = res
            break
    assert max_emitted is not None
    assert max_emitted.ended_by == "max_clip"
    assert max_emitted.duration_ms >= 8000


def test_silero_vad_v5_onnx_loads_and_scores_silence() -> None:
    if not ASSET_PATH.is_file():
        pytest.skip("silero_vad_v5.onnx asset absent")
    gate = SileroVadGate(
        model_path=ASSET_PATH,
        verify_sha256=True,
        expected_sha256=SILERO_VAD_SHA256,
    )
    silence = np.zeros(SILERO_WINDOW_SAMPLES * 4, dtype="<i2").tobytes()
    prob = gate.speech_probability(silence)
    assert 0.0 <= prob < 0.5


@pytest.mark.parametrize(
    ("raw", "expected_accepted", "expected_clean"),
    [
        ("<|nospeech|>", False, ""),
        ("<|en|><|nospeech|>  ", False, ""),
        ("hello", False, "hello"),
        ("uh um hmm", False, "uh um hmm"),
        ("a I", False, "a I"),
        ("I just.", False, "I just."),
        ("it is.", False, "it is."),
        ("to the", False, "to the"),
        ("a car", False, "a car"),
        ("I am", False, "I am"),
        ("that is", False, "that is"),
        ("<|nospeech|> yeah", False, "yeah"),
        ("check that gate", True, "check that gate"),
        ("<|en|> I'm here.", True, "I'm here."),
        ("Yes, sir.", True, "Yes, sir."),
        ("who is there", True, "who is there"),
        ("have a great day.", True, "have a great day."),
        ("call 911", True, "call 911"),
    ],
)
def test_granite_token_stripping_and_word_gate(
    raw: str,
    expected_accepted: bool,
    expected_clean: str,
) -> None:
    assert clean_stt_transcript(raw) == expected_clean
    accepted, _, _ = passes_word_gate(raw, min_words=2)
    assert accepted is expected_accepted


def test_word_gate_respects_min_chars_override() -> None:
    assert passes_word_gate("Yes, sir.", min_words=2, min_chars=6)[0] is True
    assert passes_word_gate("Yes, sir.", min_words=2, min_chars=8)[0] is False
    assert passes_word_gate("call 911", min_words=2, min_chars=7)[0] is True
    assert passes_word_gate("call 911", min_words=2, min_chars=8)[0] is False


async def test_granite_stt_client_and_doorbell_yield() -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        assert request.headers["content-type"].startswith("multipart/form-data; boundary=")
        assert b"ibm-granite/granite-speech-5.0-470m-turboctc" in request.content
        return httpx.Response(200, json={"text": "<|en|> check the side gate"})

    client = GraniteSttClient(
        "http://127.0.0.1:13320",
        transport=httpx.MockTransport(handler),
    )
    pcm = b"\x00\x00" * 1600
    res = await client.transcribe_and_gate(pcm)
    assert res.accepted is True
    assert res.transcript == "check the side gate"
    assert res.words == ("check", "the", "side", "gate")
    assert seen_paths == ["/v1/audio/transcriptions"]
    await client.aclose()

    # Doorbell active -> yield without calling STT
    async def busy() -> bool:
        return True

    yielded = GraniteSttClient(
        "http://127.0.0.1:13320",
        doorbell_busy_check=busy,
        transport=httpx.MockTransport(handler),
    )
    y_res = await yielded.transcribe_and_gate(pcm)
    assert y_res.accepted is False
    assert y_res.reason == "deferred_doorbell_active"
    assert len(seen_paths) == 1
    await yielded.aclose()


def test_audio_mqtt_publisher_discovery_and_event() -> None:
    published: list[tuple[str, str, bool, int]] = []

    def pub(topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> None:
        published.append((topic, payload, retain, qos))

    publisher = AudioMqttPublisher(pub)
    publisher.publish_discovery("backyard", "Backyard")
    publisher.publish_anomaly(
        AudioAnomalyEvent(
            camera="backyard",
            transcript="check that gate",
            duration_ms=1500,
            vad_peak=0.89,
            timestamp_iso="2026-12-30T02:14:00+00:00",
            speech_ms=640,
        )
    )
    assert len(published) == 2
    assert published[0][0] == "homeassistant/sensor/home_perimeter_agent/backyard_audio/config"
    assert published[0][2] is True
    disc = json.loads(published[0][1])
    assert disc["state_topic"] == "perimeter/audio/backyard"
    assert published[1][0] == "perimeter/audio/backyard"
    assert published[1][2] is True
    body = json.loads(published[1][1])
    assert body["transcript"] == "check that gate"
    assert body["speech_ms"] == 640

    publisher.publish_idle("backyard")
    assert len(published) == 3
    assert published[2][0] == "perimeter/audio/backyard"
    assert published[2][2] is True
    assert published[2][3] == 1
    idle_body = json.loads(published[2][1])
    assert idle_body["camera"] == "backyard"
    assert idle_body["transcript"] == "Listening"
    assert idle_body["status"] == "idle"
    assert idle_body["timestamp"]


async def test_mqtt_idle_seeding_preserves_retained_and_live_states() -> None:
    from home_perimeter_agent.main import PerimeterSupervisor
    from home_perimeter_agent.settings import (
        CameraAudioConfig,
        CameraConfig,
        PerimeterConfig,
        Settings,
    )

    cfg = PerimeterConfig(
        cameras={
            "cam_a": CameraConfig(
                display_name="Cam A",
                audio=CameraAudioConfig(enabled=True, rtsp_url="rtsp://198.51.100.1/a"),
            ),
            "cam_b": CameraConfig(
                display_name="Cam B",
                audio=CameraAudioConfig(enabled=True, rtsp_url="rtsp://198.51.100.1/b"),
            ),
            "cam_c": CameraConfig(
                display_name="Cam C",
                audio=CameraAudioConfig(enabled=True, rtsp_url="rtsp://198.51.100.1/c"),
            ),
        }
    )
    sup = PerimeterSupervisor(Settings(_env_file=None, ha_url="", mqtt_host=""), cfg)  # type: ignore[call-arg]
    published: list[tuple[str, str, bool, int]] = []

    def _capture_publish(t: str, p: str, *, retain: bool = False, qos: int = 0) -> None:
        published.append((t, p, retain, qos))

    sup.audio_publisher._publish = _capture_publish
    sup.lpr_publisher._publish = _capture_publish
    sup._loop = asyncio.get_running_loop()
    # Mark cam_a and cam_b as having active audio workers (idle seeding skips cameras without one).
    sup.audio_workers = [
        type("_StubWorker", (), {"camera": "cam_a"})(),  # type: ignore[list-item]
        type("_StubWorker", (), {"camera": "cam_b"})(),  # type: ignore[list-item]
    ]
    # Cam B already has a retained message from broker; Cam C emits live anomaly during grace window
    sup._on_retained_state(sup.audio_publisher.state_topic("cam_b"))
    await asyncio.sleep(0)
    sup.ha_client._hydrated = True
    sup.ha_client.store.update(cfg.house.toggles.audio_sentinel_enabled, "on")
    sup.ha_client.store.update(cfg.house.quiet_hours_entity, "on")
    live_event = AudioAnomalyEvent(
        camera="cam_c",
        transcript="hello there neighbor",
        duration_ms=1100,
        vad_peak=0.88,
        timestamp_iso="2026-12-30T23:00:00+00:00",
    )

    async def fake_duplex() -> bool:
        return False

    sup.voice_client.is_duplex_active = fake_duplex  # type: ignore[method-assign]
    await sup._on_audio_anomaly(live_event)
    await sup._seed_missing_idle_states(delay_seconds=0.0)

    audio_topics = [t for t, _, _, _ in published]
    assert audio_topics.count("perimeter/audio/cam_a") == 1
    assert json.loads(published[1][1])["transcript"] == "Listening"
    assert "perimeter/audio/cam_b" not in audio_topics
    assert audio_topics.count("perimeter/audio/cam_c") == 1
    assert json.loads(published[0][1])["transcript"] == "hello there neighbor"

    # Reconnect clears stale retained tracking before retained frames arrive
    sup._on_mqtt_connect()
    await asyncio.sleep(0)
    assert sup._seen_retained_topics == set()
    assert sup._idle_seed_task is not None

    # After stop(), reconnect does not schedule a new idle-seed task
    await sup.stop()
    assert sup._idle_seed_task is None
    sup._on_mqtt_connect()
    await asyncio.sleep(0)
    assert sup._idle_seed_task is None


def test_silero_missing_asset_fallback_and_shared_session(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.onnx"
    assert try_create_silero_vad_gate(model_path=missing) is None

    if not ASSET_PATH.is_file():
        pytest.skip("silero_vad_v5.onnx asset absent")
    gate1 = SileroVadGate(model_path=ASSET_PATH)
    gate2 = SileroVadGate(model_path=ASSET_PATH)
    assert gate1._session is gate2._session
    assert gate1._state is not gate2._state


def test_reconnect_bounds_validation() -> None:
    with pytest.raises(ValidationError):
        AudioSentinelConfig(reconnect_initial_seconds=10.0, reconnect_max_seconds=2.0)


async def test_granite_stt_http_error_and_recheck_inside_semaphore() -> None:
    def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="service unavailable")

    err_client = GraniteSttClient(
        "http://127.0.0.1:13320",
        transport=httpx.MockTransport(failing_handler),
    )
    res = await err_client.transcribe_and_gate(b"\x00\x00" * 1600)
    assert res.accepted is False
    assert res.reason == "stt_error"
    await err_client.aclose()

    # Busy check flips True after semaphore acquisition -> still yields without POST
    checks = 0
    post_count = 0

    async def flip_busy() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 2

    def ok_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal post_count
        post_count += 1
        return httpx.Response(200, json={"text": "hello world"})

    recheck_client = GraniteSttClient(
        "http://127.0.0.1:13320",
        doorbell_busy_check=flip_busy,
        transport=httpx.MockTransport(ok_handler),
    )
    y_res = await recheck_client.transcribe_and_gate(b"\x00\x00" * 1600)
    assert y_res.accepted is False
    assert y_res.reason == "deferred_doorbell_active"
    assert checks == 2
    assert post_count == 0
    await recheck_client.aclose()


async def test_stt_fresh_duplex_check_stale_retry_and_metrics_observability() -> None:
    from home_perimeter_agent.audio_sentinel.stt_client import TranscriptionResult
    from home_perimeter_agent.main import AgentMetrics

    fresh_calls = 0
    cached_calls = 0
    post_calls = 0

    async def cached_busy() -> bool:
        nonlocal cached_calls
        cached_calls += 1
        return False

    async def fresh_busy() -> bool:
        nonlocal fresh_calls
        fresh_calls += 1
        return False

    def retry_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal post_calls
        post_calls += 1
        if post_calls == 1:
            raise httpx.RemoteProtocolError("stale socket")
        return httpx.Response(200, json={"text": "hello neighbor"})

    stt = GraniteSttClient(
        "http://127.0.0.1:13320",
        doorbell_busy_check=cached_busy,
        doorbell_busy_fresh_check=fresh_busy,
        transport=httpx.MockTransport(retry_handler),
    )
    res = await stt.transcribe_and_gate(b"\x00\x00" * 1600)
    assert res.accepted is True
    assert cached_calls == 1
    assert fresh_calls == 2  # post-lock + pre-retry
    assert post_calls == 2
    await stt.aclose()

    # If fresh check flips True right before retry, defer instead of retrying
    flip_count = 0
    post_calls2 = 0

    async def fresh_flip() -> bool:
        nonlocal flip_count
        flip_count += 1
        return flip_count >= 2

    def fail_once(_request: httpx.Request) -> httpx.Response:
        nonlocal post_calls2
        post_calls2 += 1
        raise httpx.RemoteProtocolError("stale socket")

    stt2 = GraniteSttClient(
        "http://127.0.0.1:13320",
        doorbell_busy_check=cached_busy,
        doorbell_busy_fresh_check=fresh_flip,
        transport=httpx.MockTransport(fail_once),
    )
    res2 = await stt2.transcribe_and_gate(b"\x00\x00" * 1600)
    assert res2.accepted is False
    assert res2.reason == "deferred_doorbell_active"
    assert post_calls2 == 1
    await stt2.aclose()

    # AgentMetrics exports deferred, stt_errors, duplex_check_errors, and per-worker metrics
    m = AgentMetrics()
    m.record_duplex_check_error()
    m.record_stt_result(
        TranscriptionResult(
            accepted=False,
            transcript="",
            raw_text="",
            words=(),
            latency_ms=0.0,
            reason="deferred_doorbell_active",
        )
    )
    m.record_stt_result(
        TranscriptionResult(
            accepted=False,
            transcript="",
            raw_text="",
            words=(),
            latency_ms=12.5,
            reason="stt_error",
        )
    )
    assert m.audio_stt_deferred == 1
    assert m.audio_stt_errors == 1
    assert m.audio_stt_requests == 1
    assert m.voice_duplex_check_errors == 1

    class ZeroVad:
        def reset(self) -> None:
            pass

        def speech_probability(self, _pcm: bytes) -> float:
            return 0.0

    async def _noop(_ev: AudioAnomalyEvent) -> None:
        return None

    worker = CameraAudioStreamWorker(
        camera="garage",
        cam_cfg=CameraConfig(
            display_name="Driveway",
            audio=CameraAudioConfig(
                enabled=True, always_on=True, rtsp_url="rtsp://198.51.100.10/a"
            ),
        ),
        audio_cfg=AudioSentinelConfig(),
        vad_gate=ZeroVad(),
        stt_client=GraniteSttClient("http://127.0.0.1:13320"),
        is_audio_enabled=lambda: True,
        is_window_active=lambda: True,
        on_anomaly=_noop,
    )
    worker.connected = True
    worker.frames_received = 42
    prom = m.render_prometheus(state_connected=True, mqtt_connected=True, audio_workers=[worker])
    assert "perimeter_audio_stt_deferred_total 1" in prom
    assert "perimeter_audio_stt_errors_total 1" in prom
    assert "perimeter_voice_duplex_check_errors_total 1" in prom
    assert 'perimeter_audio_worker_connected{camera="garage"} 1' in prom
    assert 'perimeter_audio_worker_frames_total{camera="garage"} 42' in prom
    await worker._stt.aclose()


async def test_stream_worker_bounded_queue_drop_backoff_and_clean_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ZeroVad:
        def reset(self) -> None:
            pass

        def speech_probability(self, _pcm: bytes) -> float:
            return 0.0

    anomalies: list[AudioAnomalyEvent] = []

    async def on_anomaly(ev: AudioAnomalyEvent) -> None:
        anomalies.append(ev)

    worker = CameraAudioStreamWorker(
        camera="backyard",
        cam_cfg=CameraConfig(
            display_name="Backyard",
            audio=CameraAudioConfig(
                enabled=True, always_on=True, rtsp_url="rtsp://198.51.100.10/a"
            ),
        ),
        audio_cfg=AudioSentinelConfig(
            reconnect_initial_seconds=0.05,
            reconnect_max_seconds=0.2,
        ),
        vad_gate=ZeroVad(),
        stt_client=GraniteSttClient("http://127.0.0.1:13320"),
        is_audio_enabled=lambda: True,
        is_window_active=lambda: True,
        on_anomaly=on_anomaly,
        queue_maxsize=2,
    )

    # Bounded queue drop counter works and EOF sentinel never deadlocks when full
    q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=2)
    worker._enqueue_frame(q, b"a")
    worker._enqueue_frame(q, b"b")
    worker._enqueue_frame(q, b"c")
    assert worker.dropped_frames == 1
    worker._enqueue_frame(q, None)
    assert q.get_nowait() == b"b"
    assert q.get_nowait() is None

    # Immediate reader failure must not reset backoff and stops cleanly on stop_event
    seen_stops: list[threading.Event] = []

    def fake_reader(
        _rtsp_url: str,
        session_stop: threading.Event,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[bytes | None],
    ) -> None:
        seen_stops.append(session_stop)
        worker.stream_errors += 1
        loop.call_soon_threadsafe(worker._enqueue_frame, queue, None)

    monkeypatch.setattr(worker, "_read_rtsp_blocking", fake_reader)
    stop_event = asyncio.Event()
    task = asyncio.create_task(worker.run(stop_event))
    await asyncio.sleep(0.18)
    stop_event.set()
    await asyncio.wait_for(task, timeout=2.0)

    assert len(seen_stops) >= 2
    assert all(ev.is_set() for ev in seen_stops)
    await worker._stt.aclose()


async def test_always_on_does_not_bypass_audio_toggle_and_zero_stt_calls() -> None:
    stt_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal stt_calls
        stt_calls += 1
        return httpx.Response(200, json={"text": "secret spoken words"})

    class AlwaysSpeechVad:
        def reset(self) -> None:
            pass

        def speech_probability(self, _pcm: bytes) -> float:
            return 0.99

    anomalies: list[AudioAnomalyEvent] = []

    async def on_anomaly(ev: AudioAnomalyEvent) -> None:
        anomalies.append(ev)

    toggle_enabled = False
    stt_client = GraniteSttClient(
        "http://127.0.0.1:13320",
        transport=httpx.MockTransport(handler),
    )
    worker = CameraAudioStreamWorker(
        camera="backyard",
        cam_cfg=CameraConfig(
            display_name="Backyard",
            audio=CameraAudioConfig(
                enabled=True,
                always_on=True,
                rtsp_url="rtsp://198.51.100.10/a",
            ),
        ),
        audio_cfg=AudioSentinelConfig(min_speech_ms=64, end_silence_ms=64, pre_roll_ms=0),
        vad_gate=AlwaysSpeechVad(),
        stt_client=stt_client,
        is_audio_enabled=lambda: toggle_enabled,
        is_window_active=lambda: False,
        on_anomaly=on_anomaly,
    )

    assert worker.active_window_open() is False
    # Feed enough PCM16 audio to trigger multiple segments if active.
    pcm = b"\x10\x00" * (SILERO_WINDOW_SAMPLES * 20)
    await worker.process_pcm16_chunk(pcm)
    assert stt_calls == 0
    assert worker.segments_emitted == 0
    assert anomalies == []

    # Direct segment handling also respects toggle OFF.
    from home_perimeter_agent.audio_sentinel.vad import SpeechSegment

    seg = SpeechSegment(
        pcm16_16k=b"\x10\x00" * SILERO_WINDOW_SAMPLES * 4,
        speech_ms=128,
        duration_ms=128,
        vad_peak=0.99,
        frame_count=4,
        ended_by="silence",
    )
    await worker._handle_segment(seg)
    assert stt_calls == 0
    assert anomalies == []

    # Flipping toggle ON opens always_on window even when quiet/armed window is False.
    toggle_enabled = True
    assert worker.active_window_open() is True
    await stt_client.aclose()


async def test_stream_worker_logs_redact_raw_transcript(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_phrase = "meet me behind the red shed at midnight"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": secret_phrase})

    class ZeroVad:
        def reset(self) -> None:
            pass

        def speech_probability(self, _pcm: bytes) -> float:
            return 0.0

    anomalies: list[AudioAnomalyEvent] = []

    async def on_anomaly(ev: AudioAnomalyEvent) -> None:
        anomalies.append(ev)

    stt_client = GraniteSttClient(
        "http://127.0.0.1:13320",
        transport=httpx.MockTransport(handler),
    )
    worker = CameraAudioStreamWorker(
        camera="backyard",
        cam_cfg=CameraConfig(
            display_name="Backyard",
            audio=CameraAudioConfig(enabled=True, always_on=True),
        ),
        audio_cfg=AudioSentinelConfig(),
        vad_gate=ZeroVad(),
        stt_client=stt_client,
        is_audio_enabled=lambda: True,
        is_window_active=lambda: True,
        on_anomaly=on_anomaly,
    )

    from home_perimeter_agent.audio_sentinel.vad import SpeechSegment

    seg = SpeechSegment(
        pcm16_16k=b"\x10\x00" * SILERO_WINDOW_SAMPLES * 4,
        speech_ms=512,
        duration_ms=512,
        vad_peak=0.95,
        frame_count=16,
        ended_by="silence",
    )
    with caplog.at_level(logging.DEBUG, logger="home_perimeter_agent.audio_sentinel.stream_worker"):
        await worker._handle_segment(seg)

    assert len(anomalies) == 1
    assert anomalies[0].transcript == secret_phrase
    assert anomalies[0].speech_ms == 512
    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_phrase not in combined_logs
    assert "red shed" not in combined_logs
    assert "word_count=8" in combined_logs
    assert f"char_len={len(secret_phrase)}" in combined_logs
    await stt_client.aclose()


async def test_granite_stt_fails_closed_when_busy_check_raises() -> None:
    post_count = 0

    def ok_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal post_count
        post_count += 1
        return httpx.Response(200, json={"text": "hello world"})

    async def broken_busy_check() -> bool:
        raise RuntimeError("voice-agent unreachable")

    client = GraniteSttClient(
        "http://127.0.0.1:13320",
        doorbell_busy_check=broken_busy_check,
        transport=httpx.MockTransport(ok_handler),
    )
    res = await client.transcribe_and_gate(b"\x00\x00" * 1600)
    assert res.accepted is False
    assert res.reason == "deferred_doorbell_active"
    assert post_count == 0
    await client.aclose()


async def test_stream_worker_batched_offset_buffer_and_stt_metrics() -> None:
    from home_perimeter_agent.audio_sentinel.stt_client import TranscriptionResult
    from home_perimeter_agent.main import AgentMetrics

    class AlwaysSpeechVad:
        def __init__(self) -> None:
            self.calls = 0

        def reset(self) -> None:
            self.calls = 0

        def speech_probability(self, pcm: bytes) -> float:
            self.calls += 1
            assert len(pcm) == SILERO_WINDOW_BYTES
            return 0.95

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "hello neighbor"})

    stt_results: list[TranscriptionResult] = []
    anomalies: list[AudioAnomalyEvent] = []
    metrics = AgentMetrics()

    def on_stt(res: TranscriptionResult) -> None:
        stt_results.append(res)
        metrics.record_stt_result(res)

    async def on_anomaly(ev: AudioAnomalyEvent) -> None:
        anomalies.append(ev)

    vad = AlwaysSpeechVad()
    stt = GraniteSttClient("http://127.0.0.1:13320", transport=httpx.MockTransport(handler))
    worker = CameraAudioStreamWorker(
        camera="backyard",
        cam_cfg=CameraConfig(
            display_name="Backyard",
            audio=CameraAudioConfig(enabled=True, always_on=True),
        ),
        audio_cfg=AudioSentinelConfig(
            min_speech_ms=64,
            end_silence_ms=64,
            max_clip_ms=500,
            pre_roll_ms=0,
        ),
        vad_gate=vad,
        stt_client=stt,
        is_audio_enabled=lambda: True,
        is_window_active=lambda: True,
        on_anomaly=on_anomaly,
        on_stt_result=on_stt,
    )

    # Feed unaligned + multi-frame chunks spanning > max_clip_ms and verify compaction boundary
    half = b"\x05\x00" * (SILERO_WINDOW_SAMPLES // 2)
    quad = b"\x05\x00" * (SILERO_WINDOW_SAMPLES * 4)
    await worker.process_pcm16_chunk(half)
    assert vad.calls == 0
    assert worker._frame_offset == 0
    assert bytes(worker._frame_buf) == worker._hpf.process_pcm16(b"") or len(
        worker._frame_buf
    ) == len(half)
    for _ in range(4):
        await worker.process_pcm16_chunk(quad)
    # 16 full windows processed; compaction threshold (16 * SILERO_WINDOW_BYTES) cleared prefix
    assert vad.calls == 16
    assert worker._frame_offset == 0
    assert len(worker._frame_buf) == len(half)
    await worker.process_pcm16_chunk(quad)
    assert vad.calls == 20
    assert len(stt_results) >= 1
    assert metrics.audio_stt_requests == len(stt_results)
    assert metrics.audio_stt_latency_ms_last >= 0.0
    # Deferred/empty STT results must not count as issued STT requests
    metrics.record_stt_result(
        TranscriptionResult(
            accepted=False,
            transcript="",
            raw_text="",
            words=(),
            latency_ms=0.0,
            reason="deferred_doorbell_active",
        )
    )
    assert metrics.audio_stt_requests == len(stt_results)
    prom = metrics.render_prometheus(state_connected=True, mqtt_connected=True)
    assert "perimeter_audio_stt_requests_total" in prom
    worker.reset_pipeline()
    assert worker._frame_offset == 0
    assert len(worker._frame_buf) == 0
    await stt.aclose()


def test_silero_vad_preallocated_input_and_reset() -> None:
    if not ASSET_PATH.is_file():
        pytest.skip("silero_vad_v5.onnx asset absent")
    gate = SileroVadGate(model_path=ASSET_PATH)
    frame = (np.sin(np.linspace(0, 8, SILERO_WINDOW_SAMPLES)) * 4000).astype("<i2").tobytes()
    p1 = gate.speech_probability(frame)
    p2 = gate.speech_probability(frame)
    assert 0.0 <= p1 <= 1.0
    assert 0.0 <= p2 <= 1.0
    gate.reset()
    assert float(np.abs(gate._context).max()) == 0.0
    assert float(np.abs(gate._inp).max()) == 0.0
    p1_again = gate.speech_probability(frame)
    assert p1_again == pytest.approx(p1, abs=1e-6)


def test_silero_vad_8khz_mode_validation_decimation_and_config() -> None:
    from pydantic import ValidationError

    # Config defaults to 16000, accepts 8000, rejects unsupported rates.
    assert AudioSentinelConfig().vad_sample_rate == 16000
    assert AudioSentinelConfig(vad_sample_rate=8000).vad_sample_rate == 8000
    with pytest.raises(ValidationError):
        AudioSentinelConfig(vad_sample_rate=22050)  # type: ignore[arg-type]

    if not ASSET_PATH.is_file():
        pytest.skip("silero_vad_v5.onnx asset absent")

    with pytest.raises(ValueError, match="vad_sample_rate"):
        SileroVadGate(model_path=ASSET_PATH, vad_sample_rate=22050)

    gate = SileroVadGate(model_path=ASSET_PATH, vad_sample_rate=8000)
    assert gate._context.shape == (1, 32)
    assert gate._inp.shape == (1, 288)
    assert int(gate._sr) == 8000

    # Spy on ONNX session inputs to verify 2:1 decimation and sr=8000.
    captured: list[tuple[np.ndarray, int]] = []
    real_run = gate._session.run

    def _spy_run(output_names: object, feed: dict[str, np.ndarray]) -> object:
        captured.append((feed["input"].copy(), int(feed["sr"])))
        return real_run(output_names, feed)

    gate._session.run = _spy_run
    frame = (np.sin(np.linspace(0, 8, SILERO_WINDOW_SAMPLES)) * 4000).astype("<i2").tobytes()
    p1 = gate.speech_probability(frame)
    p2 = gate.speech_probability(frame)
    assert 0.0 <= p1 <= 1.0
    assert 0.0 <= p2 <= 1.0
    assert len(captured) == 2
    assert captured[0][0].shape == (1, 288)
    assert captured[0][1] == 8000
    assert captured[1][1] == 8000
    # Second frame's leading 32-sample context equals trailing 32 samples of first decimated frame.
    assert np.allclose(captured[1][0][0, :32], captured[0][0][0, -32:], atol=1e-6)

    gate.reset()
    assert float(np.abs(gate._context).max()) == 0.0
    assert float(np.abs(gate._inp).max()) == 0.0
    assert gate.speech_probability(frame) == pytest.approx(p1, abs=1e-6)


@pytest.mark.asyncio
async def test_mqtt_consumer_skips_retained_idle_but_preserves_real_and_non_json() -> None:
    from home_perimeter_agent.triage.mqtt_consumer import FrigateMqttConsumer

    seen: list[str] = []
    consumer = FrigateMqttConsumer(
        host="",
        port=1883,
        on_retained_state=seen.append,
    )
    consumer._loop = asyncio.get_running_loop()

    def _msg(topic: str, payload: bytes, *, retain: bool = True) -> object:
        return type(
            "_Msg",
            (),
            {"topic": topic, "payload": payload, "retain": retain},
        )()

    # Retained idle payload is skipped so startup refreshes idle timestamp.
    consumer._handle_message(
        None,  # type: ignore[arg-type]
        None,
        _msg(  # type: ignore[arg-type]
            "perimeter/audio/cam_a",
            json.dumps(
                {
                    "transcript": "Listening",
                    "status": "idle",
                    "timestamp": "2026-12-30T00:00:00+00:00",
                }
            ).encode(),
        ),
    )
    # Retained real transcript is preserved.
    consumer._handle_message(
        None,  # type: ignore[arg-type]
        None,
        _msg(  # type: ignore[arg-type]
            "perimeter/audio/cam_b",
            json.dumps({"transcript": "hello there", "duration_ms": 900}).encode(),
        ),
    )
    # Retained non-JSON bytes are preserved (fail-safe).
    consumer._handle_message(
        None,  # type: ignore[arg-type]
        None,
        _msg("perimeter/audio/cam_c", b"raw-opaque-state"),  # type: ignore[arg-type]
    )

    assert seen == ["perimeter/audio/cam_b", "perimeter/audio/cam_c"]
