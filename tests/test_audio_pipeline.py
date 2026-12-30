from __future__ import annotations

import json
import math
from pathlib import Path

import httpx
import numpy as np
import pytest

from home_perimeter_agent.audio_sentinel.dsp import ButterworthHighPass2
from home_perimeter_agent.audio_sentinel.mqtt_publisher import AudioMqttPublisher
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
)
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
        ("<|nospeech|> yeah", False, "yeah"),
        ("check that gate", True, "check that gate"),
        ("<|en|> I'm here.", True, "I'm here."),
        ("who is there", True, "who is there"),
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
        )
    )
    assert len(published) == 2
    assert published[0][0] == "homeassistant/sensor/home_perimeter_agent/backyard_audio/config"
    assert published[0][2] is True
    disc = json.loads(published[0][1])
    assert disc["state_topic"] == "perimeter/audio/backyard"
    assert published[1][0] == "perimeter/audio/backyard"
    body = json.loads(published[1][1])
    assert body["transcript"] == "check that gate"
