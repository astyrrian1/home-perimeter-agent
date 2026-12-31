from __future__ import annotations

import asyncio
import io
import json
import logging
from pathlib import Path

import av
import httpx
import numpy as np
import pytest

from home_perimeter_agent.main import PerimeterSupervisor, create_app
from home_perimeter_agent.settings import (
    CameraConfig,
    LprVlmConfig,
    Settings,
    load_perimeter_config,
)
from home_perimeter_agent.triage.lpr_vlm import (
    LprMqttPublisher,
    LprVlmClient,
    LprVlmResult,
    crop_car_snapshot_for_lpr,
    crop_frame_for_lpr,
    parse_vlm_plate_response,
)
from home_perimeter_agent.triage.mqtt_consumer import parse_event_payload
from home_perimeter_agent.triage.policy import PersonEvent
from home_perimeter_agent.voice_agent_client import VoiceAgentClient

EXAMPLE_CONFIG = Path(__file__).resolve().parents[1] / "config" / "perimeter.example.yaml"


def _make_jpeg(width: int, height: int) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = 60
    arr[:, :, 1] = 120
    arr[:, :, 2] = 180
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mjpeg") as container:
        stream = container.add_stream("mjpeg", rate=1)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuvj420p"
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return buf.getvalue()


def _jpeg_size(jpeg_bytes: bytes) -> tuple[int, int]:
    with av.open(io.BytesIO(jpeg_bytes)) as container:
        frame = next(container.decode(video=0))
        return frame.width, frame.height


def test_parse_event_payload_extracts_plate_score_and_box() -> None:
    payload = json.dumps(
        {
            "type": "update",
            "after": {
                "id": "evt-car-1",
                "camera": "driveway_side",
                "label": "car",
                "current_zones": ["driveway_approach"],
                "recognized_license_plate": ["ABC1234", 0.72],
                "box": [100, 200, 900, 700],
            },
        }
    )
    ev = parse_event_payload(payload)
    assert ev is not None
    assert ev.license_plate == "ABC1234"
    assert ev.license_plate_score == pytest.approx(0.72)
    assert ev.box == (100.0, 200.0, 900.0, 700.0)

    # Fallback recognized_license_plate_score field + string plate
    payload_str = json.dumps(
        {
            "type": "new",
            "after": {
                "id": "evt-car-2",
                "camera": "driveway_side",
                "label": "car",
                "recognized_license_plate": "XYZ-9876",
                "recognized_license_plate_score": 0.91,
                "box": [0.1, 0.2, 0.8, 0.9],
            },
        }
    )
    ev2 = parse_event_payload(payload_str)
    assert ev2 is not None
    assert ev2.license_plate == "XYZ-9876"
    assert ev2.license_plate_score == pytest.approx(0.91)
    assert ev2.box == (0.1, 0.2, 0.8, 0.9)


@pytest.mark.parametrize(
    ("box", "detect_w", "detect_h"),
    [
        ((0.2, 0.3, 0.7, 0.8), 1920, 1080),  # normalized box
        ((200, 150, 1400, 900), 1920, 1080),  # pixel box scaled to 4K
        (None, 1920, 1080),  # fallback center-lower band
        ((-50, -50, 9999, 9999), 1920, 1080),  # out-of-bounds clamped
    ],
)
def test_crop_frame_for_lpr_always_within_max_bounds(
    box: tuple[float, float, float, float] | None, detect_w: int, detect_h: int
) -> None:
    src = _make_jpeg(1280, 720)
    cropped, (out_w, out_h) = crop_frame_for_lpr(
        src,
        box=box,
        detect_width=detect_w,
        detect_height=detect_h,
        max_width=512,
        max_height=256,
        padding_ratio=0.15,
    )
    w, h = _jpeg_size(cropped)
    assert (w, h) == (out_w, out_h)
    assert 16 <= w <= 512
    assert 16 <= h <= 256


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"plate": "ABC1234", "confidence": 0.92}', ("ABC1234", 0.92)),
        ('```json\n{"plate": "ab-c 1234", "confidence": 0.81}\n```', ("ABC1234", 0.81)),
        ('{"plate": null, "confidence": 0.0}', None),
        ('{"plate": "", "confidence": 0.0}', None),
        ("null", None),
        ('{"plate": "UNKNOWN", "confidence": 0.95}', None),
        ('{"plate": "NULL", "confidence": 0.95}', None),
        ('{"plate": "NONE", "confidence": 0.95}', None),
        ('{"plate": "UNREADABLE", "confidence": 0.95}', None),
        ('{"plate": "ABC1234", "confidence": 0.45}', None),  # below min_confidence
        ('{"plate": "4X4", "confidence": 0.99}', None),  # fails regex
        ("not json at all", None),
    ],
)
def test_parse_vlm_plate_response(content: str, expected: tuple[str, float] | None) -> None:
    assert (
        parse_vlm_plate_response(
            content,
            plate_regex=r"^[A-Z0-9]{5,8}$",
            min_confidence=0.70,
        )
        == expected
    )


async def test_lpr_vlm_client_reads_plate_and_redacts_info_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[str] = []
    src_jpg = _make_jpeg(640, 360)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=src_jpg)
        body = json.loads(request.content.decode())
        assert body["reasoning_effort"] == "none"
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["max_tokens"] == 64
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"plate": "KLM8421", "confidence": 0.88}'}}]
            },
        )

    cfg = LprVlmConfig(
        enabled=True,
        snapshot_source="go2rtc",
        base_url="http://127.0.0.1:13324",
        go2rtc_base_url="http://192.0.2.20:1984",
    )
    client = LprVlmClient(cfg, transport=httpx.MockTransport(handler))
    with caplog.at_level(logging.INFO, logger="home_perimeter_agent.triage.lpr_vlm"):
        result = await client.read_plate(
            camera="driveway_side",
            event_id="evt-1",
            stream="driveway_side",
            box=(0.1, 0.2, 0.9, 0.8),
            detect_width=1920,
            detect_height=1080,
        )
    assert result is not None
    assert result.plate == "KLM8421"
    assert result.confidence == pytest.approx(0.88)
    assert calls == ["GET /api/frame.jpeg", "POST /v1/chat/completions"]
    logs = "\n".join(r.getMessage() for r in caplog.records)
    assert "KLM8421" not in logs
    assert "plate_present=True" in logs
    await client.aclose()


async def test_lpr_vlm_client_yields_when_disabled_or_doorbell_busy() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, content=b"")

    async def busy_true() -> bool:
        return True

    disabled_client = LprVlmClient(
        LprVlmConfig(enabled=False, go2rtc_base_url="http://192.0.2.20:1984"),
        transport=httpx.MockTransport(handler),
    )
    assert (
        await disabled_client.read_plate(camera="cam", event_id="e1", stream="cam", box=None)
        is None
    )

    busy_client = LprVlmClient(
        LprVlmConfig(enabled=True, go2rtc_base_url="http://192.0.2.20:1984"),
        doorbell_busy_check=busy_true,
        transport=httpx.MockTransport(handler),
    )
    assert await busy_client.read_plate(camera="cam", event_id="e1", stream="cam", box=None) is None
    assert calls == []
    await disabled_client.aclose()
    await busy_client.aclose()


def test_lpr_mqtt_publisher_discovery_and_state_payload() -> None:
    published: list[tuple[str, str, bool, int]] = []

    def pub(topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> None:
        published.append((topic, payload, retain, qos))

    publisher = LprMqttPublisher(pub, model_id="custom-vlm-2b")
    publisher.publish_discovery("driveway_side", "Side Driveway")
    publisher.publish_plate(
        LprVlmResult(
            camera="driveway_side",
            event_id="evt-7",
            plate="ABC1234",
            confidence=0.91,
            latency_ms=285.5,
            crop_size=(512, 256),
            timestamp_iso="2026-12-30T22:00:00+00:00",
        )
    )
    assert len(published) == 2
    disc_topic, disc_body, disc_retain, disc_qos = published[0]
    assert disc_topic == "homeassistant/sensor/home_perimeter_agent/driveway_side_lpr/config"
    assert disc_retain is True
    assert disc_qos == 1
    disc = json.loads(disc_body)
    assert disc["name"] == "Side Driveway VLM License Plate"
    assert disc["state_topic"] == "perimeter/lpr/driveway_side"
    assert disc["value_template"] == "{{ value_json.plate }}"
    assert "custom-vlm-2b" in disc["device"]["model"]

    # Empty discovery_prefix skips HA MQTT Discovery cleanly
    no_disc_pub: list[tuple[str, str, bool, int]] = []
    LprMqttPublisher(
        lambda t, p, *, retain=False, qos=0: no_disc_pub.append((t, p, retain, qos)),
        discovery_prefix="",
    ).publish_discovery("driveway_side", "Side Driveway")
    assert no_disc_pub == []

    state_topic, state_body, state_retain, state_qos = published[1]
    assert state_topic == "perimeter/lpr/driveway_side"
    assert state_retain is True
    assert state_qos == 1
    state = json.loads(state_body)
    assert state["plate"] == "ABC1234"
    assert state["source"] == "vlm_4k"

    publisher.publish_idle("driveway_side")
    assert len(published) == 3
    idle_topic, idle_body, idle_retain, idle_qos = published[2]
    assert idle_topic == "perimeter/lpr/driveway_side"
    assert idle_retain is True
    assert idle_qos == 1
    idle_state = json.loads(idle_body)
    assert idle_state["camera"] == "driveway_side"
    assert idle_state["plate"] == "Idle"
    assert idle_state["status"] == "idle"
    assert idle_state["timestamp"]


async def test_supervisor_schedules_vlm_second_pass_and_gates_context_push() -> None:
    base_cfg = load_perimeter_config(EXAMPLE_CONFIG)
    cam = base_cfg.cameras["driveway_side"].model_copy(
        update={
            "lpr_vlm_stream": "driveway_side",
            "detect_width": 1920,
            "detect_height": 1080,
            "arrival_context_source": True,
        }
    )
    cfg = base_cfg.model_copy(
        update={
            "lpr_vlm": LprVlmConfig(
                enabled=True,
                snapshot_source="go2rtc",
                base_url="http://127.0.0.1:13324",
                go2rtc_base_url="http://192.0.2.20:1984",
                min_frigate_score=0.85,
                cooldown_seconds=15.0,
            ),
            "cameras": {**base_cfg.cameras, "driveway_side": cam},
        }
    )

    published: list[tuple[str, str]] = []
    context_calls: list[dict[str, str]] = []
    vlm_calls = 0
    src_jpg = _make_jpeg(640, 360)

    def vlm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal vlm_calls
        if request.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=src_jpg)
        vlm_calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"plate": "TEX9081", "confidence": 0.93}'}}]
            },
        )

    def voice_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/zones":
            return httpx.Response(200, json={"active_session_id": None, "zones": []})
        if request.url.path.startswith("/v1/context/"):
            context_calls.append(json.loads(request.content.decode()))
        return httpx.Response(200, json={"ok": True})

    app = create_app(settings=Settings(_env_file=None), config=cfg)  # type: ignore[call-arg]
    sup: PerimeterSupervisor = app.state.supervisor
    old_voice = sup.voice_client
    sup.voice_client = VoiceAgentClient(
        "http://127.0.0.1:8189",
        token="tok",
        transport=httpx.MockTransport(voice_handler),
    )
    sup.context_sync._voice = sup.voice_client
    sup.lpr_vlm_client = LprVlmClient(
        cfg.lpr_vlm,
        doorbell_busy_check=sup.voice_client.is_duplex_active,
        transport=httpx.MockTransport(vlm_handler),
    )
    sup.lpr_publisher = LprMqttPublisher(
        lambda t, p, **_kw: published.append((t, p)),
        mqtt_prefix=cfg.lpr_vlm.mqtt_prefix,
        discovery_prefix=cfg.lpr_vlm.ha_discovery_prefix,
    )
    await old_voice.aclose()

    # High-confidence Frigate plate -> skipped
    await sup._on_person_event(
        PersonEvent(
            event_id="evt-high",
            camera="driveway_side",
            event_type="new",
            label="car",
            zones=("driveway_approach",),
            license_plate="GOOD123",
            license_plate_score=0.95,
        )
    )
    await asyncio.sleep(0.05)
    assert vlm_calls == 0

    # Missing plate with garage_voice toggle OFF -> rescues MQTT plate, NO context push
    sup.ha_client._hydrated = True
    sup.ha_client.store.update(cfg.house.toggles.garage_voice_enabled, "off")
    await sup._on_person_event(
        PersonEvent(
            event_id="evt-miss-1",
            camera="driveway_side",
            event_type="update",
            label="car",
            zones=("driveway_approach",),
            box=(0.1, 0.2, 0.8, 0.9),
        )
    )
    await asyncio.gather(*list(sup._lpr_tasks))
    assert vlm_calls == 1
    assert sup.metrics.lpr_vlm_rescued == 1
    assert len(published) == 1
    assert context_calls == []

    # Missing plate with garage_voice toggle ON after cooldown reset -> pushes plate context
    sup._lpr_last_run.clear()
    sup.ha_client.store.update(cfg.house.toggles.garage_voice_enabled, "on")
    await sup._on_person_event(
        PersonEvent(
            event_id="evt-miss-2",
            camera="driveway_side",
            event_type="end",
            label="car",
            zones=("driveway_approach",),
            box=(0.1, 0.2, 0.8, 0.9),
        )
    )
    await asyncio.gather(*list(sup._lpr_tasks))
    assert vlm_calls == 2
    assert sup.metrics.lpr_vlm_rescued == 2
    assert any("plate=TEX9081" in c.get("note", "") for c in context_calls)

    # Confirm CameraConfig accepts new fields cleanly
    assert isinstance(cam, CameraConfig)
    await sup.lpr_vlm_client.aclose()
    await sup.voice_client.aclose()
    await sup.stt_client.aclose()
    await sup.ha_client.aclose()


def test_crop_car_snapshot_crops_lower_bumper_band_without_upscaling() -> None:
    large = _make_jpeg(1600, 1000)
    cropped_large, (w1, h1) = crop_car_snapshot_for_lpr(
        large, bumper_band_start_ratio=0.35, max_width=768, max_height=384
    )
    assert _jpeg_size(cropped_large) == (w1, h1)
    assert 16 <= w1 <= 768
    assert 16 <= h1 <= 384

    small = _make_jpeg(320, 200)
    cropped_small, (w2, h2) = crop_car_snapshot_for_lpr(
        small, bumper_band_start_ratio=0.35, max_width=768, max_height=384
    )
    assert _jpeg_size(cropped_small) == (w2, h2)
    assert w2 <= 320
    assert h2 <= 130  # lower 65% of 200px


async def test_lpr_vlm_prefers_ha_frigate_proxy_and_falls_back_to_go2rtc() -> None:
    requests_seen: list[str] = []
    snap_jpg = _make_jpeg(900, 600)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(f"{request.method} {request.url.path}?{request.url.query.decode()}")
        if request.url.path.endswith("/snapshot.jpg"):
            assert request.headers.get("authorization") == "Bearer test-ha-token"
            return httpx.Response(200, content=snap_jpg)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"plate": "XYT9128", "confidence": 0.94}'}}]
            },
        )

    cfg = LprVlmConfig(
        enabled=True,
        snapshot_source="ha_frigate_proxy",
        base_url="http://127.0.0.1:13324",
        go2rtc_base_url="http://192.0.2.20:1984",
        crop_max_width=768,
        crop_max_height=384,
    )
    client = LprVlmClient(
        cfg,
        ha_base_url="http://192.0.2.10:8123",
        ha_token="test-ha-token",
        transport=httpx.MockTransport(ok_handler),
    )
    res = await client.read_plate(
        camera="street_ptz",
        event_id="evt-proxy-1",
        stream="street_ptz",
        box=None,
    )
    assert res is not None
    assert res.plate == "XYT9128"
    assert res.source == "vlm_ha_snapshot"
    assert requests_seen[0] == (
        "GET /api/frigate/notifications/evt-proxy-1/snapshot.jpg?crop=1&quality=95"
    )
    await client.aclose()

    # When HA proxy returns 404, gracefully fall back to go2rtc
    fallback_seen: list[str] = []

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        fallback_seen.append(request.url.path)
        if request.url.path.endswith("/snapshot.jpg"):
            return httpx.Response(404)
        if request.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=snap_jpg)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"plate": "HYG2132", "confidence": 0.91}'}}]
            },
        )

    fb_client = LprVlmClient(
        cfg,
        ha_base_url="http://192.0.2.10:8123",
        ha_token="test-ha-token",
        transport=httpx.MockTransport(fallback_handler),
    )
    fb_res = await fb_client.read_plate(
        camera="street_ptz",
        event_id="evt-proxy-404",
        stream="street_ptz",
        box=(0.1, 0.2, 0.8, 0.9),
    )
    assert fb_res is not None
    assert fb_res.plate == "HYG2132"
    assert fb_res.source == "vlm_4k"
    assert fallback_seen == [
        "/api/frigate/notifications/evt-proxy-404/snapshot.jpg",
        "/api/frame.jpeg",
        "/v1/chat/completions",
    ]
    await fb_client.aclose()


async def test_supervisor_filters_new_tiny_and_outside_private_zone_cars() -> None:
    base_cfg = load_perimeter_config(EXAMPLE_CONFIG)
    cam = base_cfg.cameras["driveway_side"].model_copy(
        update={
            "lpr_vlm_stream": "driveway_side",
            "lpr_vlm_require_private_zones": True,
            "private_zones": ["driveway_approach"],
            "detect_width": 1920,
            "detect_height": 1080,
        }
    )
    cfg = base_cfg.model_copy(
        update={
            "lpr_vlm": LprVlmConfig(
                enabled=True,
                snapshot_source="ha_frigate_proxy",
                min_car_area_ratio=0.02,
            ),
            "cameras": {**base_cfg.cameras, "driveway_side": cam},
        }
    )
    vlm_calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal vlm_calls
        vlm_calls += 1
        return httpx.Response(200, content=_make_jpeg(400, 300))

    app = create_app(
        settings=Settings(_env_file=None, ha_url="http://192.0.2.10:8123", ha_token="tok"),  # type: ignore[call-arg]
        config=cfg,
    )
    sup: PerimeterSupervisor = app.state.supervisor
    sup.lpr_vlm_client = LprVlmClient(
        cfg.lpr_vlm,
        ha_base_url="http://192.0.2.10:8123",
        ha_token="tok",
        transport=httpx.MockTransport(handler),
    )

    # 1. 'new' event skipped (wait for update/end peak-score snapshot)
    await sup._on_person_event(
        PersonEvent(
            event_id="evt-new",
            camera="driveway_side",
            event_type="new",
            label="car",
            zones=("driveway_approach",),
            box=(0.1, 0.2, 0.7, 0.8),
        )
    )
    # 2. Outside private_zones skipped when lpr_vlm_require_private_zones=True
    await sup._on_person_event(
        PersonEvent(
            event_id="evt-street",
            camera="driveway_side",
            event_type="update",
            label="car",
            zones=(),
            box=(0.1, 0.2, 0.7, 0.8),
        )
    )
    # 3. Tiny distant car (< 2% of 1920x1080 = 41472 px^2) skipped
    await sup._on_person_event(
        PersonEvent(
            event_id="evt-tiny",
            camera="driveway_side",
            event_type="update",
            label="car",
            zones=("driveway_approach",),
            box=(100.0, 100.0, 200.0, 200.0),  # 10,000 px^2 = 0.48%
        )
    )
    await asyncio.sleep(0.05)
    assert len(sup._lpr_tasks) == 0
    assert vlm_calls == 0

    await sup.lpr_vlm_client.aclose()
    await sup.voice_client.aclose()
    await sup.stt_client.aclose()
    await sup.ha_client.aclose()


async def test_lpr_vlm_retries_transient_read_timeout_and_succeeds() -> None:
    snap_jpg = _make_jpeg(640, 360)
    vlm_attempts = 0
    retries = 0
    completions: list[tuple[float, bool]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal vlm_attempts
        if request.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=snap_jpg)
        vlm_attempts += 1
        if vlm_attempts == 1:
            raise httpx.ReadTimeout("simulated transient stall")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"plate": "RTR4821", "confidence": 0.91}'}}]
            },
        )

    cfg = LprVlmConfig(
        enabled=True,
        snapshot_source="go2rtc",
        go2rtc_base_url="http://192.0.2.20:1984",
        max_retries=1,
        retry_backoff_seconds=0.01,
    )
    client = LprVlmClient(cfg, transport=httpx.MockTransport(handler))
    res = await client.read_plate(
        camera="street_ptz",
        event_id="evt-retry-ok",
        stream="street_ptz",
        box=(0.1, 0.2, 0.9, 0.8),
        on_retry=lambda: None,
        on_complete=lambda ms, found: completions.append((ms, found)),
    )
    assert res is not None
    assert res.plate == "RTR4821"
    assert vlm_attempts == 2
    assert len(completions) == 1
    assert completions[0][1] is True

    # Verify on_retry callback fires once
    vlm_attempts = 0

    def _inc_retry() -> None:
        nonlocal retries
        retries += 1

    res2 = await client.read_plate(
        camera="street_ptz",
        event_id="evt-retry-ok-2",
        stream="street_ptz",
        box=(0.1, 0.2, 0.9, 0.8),
        on_retry=_inc_retry,
    )
    assert res2 is not None
    assert retries == 1
    await client.aclose()


async def test_lpr_vlm_aborts_retry_when_doorbell_busy_or_stopping() -> None:
    snap_jpg = _make_jpeg(640, 360)
    busy = False
    vlm_attempts = 0
    retries = 0

    async def busy_check() -> bool:
        return busy

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal busy, vlm_attempts
        if request.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=snap_jpg)
        vlm_attempts += 1
        busy = True  # doorbell becomes active during first attempt
        raise httpx.ReadTimeout("timed out")

    def _inc_retry() -> None:
        nonlocal retries
        retries += 1

    cfg = LprVlmConfig(
        enabled=True,
        snapshot_source="go2rtc",
        go2rtc_base_url="http://192.0.2.20:1984",
        max_retries=2,
        retry_backoff_seconds=0.01,
    )
    client = LprVlmClient(
        cfg,
        doorbell_busy_check=busy_check,
        transport=httpx.MockTransport(handler),
    )
    res = await client.read_plate(
        camera="street_ptz",
        event_id="evt-retry-busy",
        stream="street_ptz",
        box=None,
        on_retry=_inc_retry,
    )
    assert res is None
    assert vlm_attempts == 1
    assert retries == 0

    # Stop event set before backoff completes aborts retry immediately
    busy = False
    vlm_attempts = 0
    stop_event = asyncio.Event()

    def stop_handler(request: httpx.Request) -> httpx.Response:
        nonlocal vlm_attempts
        if request.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=snap_jpg)
        vlm_attempts += 1
        stop_event.set()
        raise httpx.ConnectError("transient reset")

    stop_client = LprVlmClient(cfg, transport=httpx.MockTransport(stop_handler))
    res_stop = await stop_client.read_plate(
        camera="street_ptz",
        event_id="evt-retry-stop",
        stream="street_ptz",
        box=None,
        stop_event=stop_event,
        on_retry=_inc_retry,
    )
    assert res_stop is None
    assert vlm_attempts == 1
    assert retries == 0
    await client.aclose()
    await stop_client.aclose()


async def test_supervisor_lpr_retry_exhausted_and_disabled_no_side_effects() -> None:
    snap_jpg = _make_jpeg(640, 360)
    base_cfg = load_perimeter_config(EXAMPLE_CONFIG)
    cam = base_cfg.cameras["street_ptz"].model_copy(update={"lpr_vlm_stream": "street_ptz"})
    cfg = base_cfg.model_copy(
        update={
            "lpr_vlm": LprVlmConfig(
                enabled=True,
                snapshot_source="go2rtc",
                go2rtc_base_url="http://192.0.2.20:1984",
                max_retries=1,
                retry_backoff_seconds=0.01,
                cooldown_seconds=0.0,
            ),
            "cameras": {**base_cfg.cameras, "street_ptz": cam},
        }
    )
    vlm_calls = 0

    def fail_handler(request: httpx.Request) -> httpx.Response:
        nonlocal vlm_calls
        if request.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=snap_jpg)
        vlm_calls += 1
        raise httpx.ReadTimeout("persistent timeout")

    app = create_app(settings=Settings(_env_file=None), config=cfg)  # type: ignore[call-arg]
    sup: PerimeterSupervisor = app.state.supervisor
    sup.lpr_vlm_client = LprVlmClient(cfg.lpr_vlm, transport=httpx.MockTransport(fail_handler))
    await sup._run_lpr_vlm_second_pass(
        PersonEvent(event_id="evt-exhaust", camera="street_ptz", event_type="update", label="car"),
        cam,
    )
    assert vlm_calls == 2
    assert sup.metrics.lpr_vlm_retries == 1
    assert sup.metrics.errors == 1
    prom = sup.metrics.render_prometheus(state_connected=True, mqtt_connected=True)
    assert "perimeter_lpr_vlm_retries_total 1" in prom
    assert "perimeter_lpr_vlm_requests_total 0" in prom
    await sup.lpr_vlm_client.aclose()
    await sup.voice_client.aclose()
    await sup.stt_client.aclose()
    await sup.ha_client.aclose()

    # Disabled LPR config triggers zero requests and zero metric mutations
    dis_cfg = base_cfg.model_copy(
        update={
            "lpr_vlm": LprVlmConfig(enabled=False, go2rtc_base_url="http://192.0.2.20:1984"),
            "cameras": {**base_cfg.cameras, "street_ptz": cam},
        }
    )
    dis_calls = 0

    def dis_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal dis_calls
        dis_calls += 1
        return httpx.Response(500)

    dis_app = create_app(settings=Settings(_env_file=None), config=dis_cfg)  # type: ignore[call-arg]
    dis_sup: PerimeterSupervisor = dis_app.state.supervisor
    dis_sup.lpr_vlm_client = LprVlmClient(
        dis_cfg.lpr_vlm, transport=httpx.MockTransport(dis_handler)
    )
    await dis_sup._on_person_event(
        PersonEvent(event_id="evt-dis", camera="street_ptz", event_type="update", label="car")
    )
    await asyncio.sleep(0.02)
    assert dis_calls == 0
    assert dis_sup.metrics.lpr_vlm_retries == 0
    assert dis_sup.metrics.lpr_vlm_requests == 0
    assert dis_sup.metrics.errors == 0
    await dis_sup.lpr_vlm_client.aclose()
    await dis_sup.voice_client.aclose()
    await dis_sup.stt_client.aclose()
    await dis_sup.ha_client.aclose()


async def test_lpr_vlm_post_lock_fresh_checks_backoff_stop_and_status_errors() -> None:
    snap_jpg = _make_jpeg(640, 360)
    cfg = LprVlmConfig(
        enabled=True,
        snapshot_source="go2rtc",
        go2rtc_base_url="http://192.0.2.20:1984",
        max_retries=2,
        retry_backoff_seconds=0.05,
    )

    # 1. Pre-lock busy=False allows snapshot pre-fetch outside the lock; fresh post-lock busy=True prevents VLM POST
    vlm_post_calls = 0
    snapshot_get_calls = 0

    def ok_handler(request: httpx.Request) -> httpx.Response:
        nonlocal vlm_post_calls, snapshot_get_calls
        if request.url.path == "/api/frame.jpeg":
            snapshot_get_calls += 1
            return httpx.Response(200, content=snap_jpg)
        vlm_post_calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"plate": "ABC1234", "confidence": 0.9}'}}]},
        )

    pre_calls = 0
    fresh_calls = 0

    async def pre_busy() -> bool:
        nonlocal pre_calls
        pre_calls += 1
        return False

    async def fresh_busy() -> bool:
        nonlocal fresh_calls
        fresh_calls += 1
        return True

    post_lock_client = LprVlmClient(
        cfg,
        doorbell_busy_check=pre_busy,
        doorbell_busy_fresh_check=fresh_busy,
        transport=httpx.MockTransport(ok_handler),
    )
    res_post = await post_lock_client.read_plate(
        camera="street_ptz",
        event_id="evt-post-lock",
        stream="street_ptz",
        box=None,
    )
    assert res_post is None
    assert pre_calls == 1
    assert fresh_calls == 1
    assert snapshot_get_calls == 1
    assert vlm_post_calls == 0
    await post_lock_client.aclose()

    # 2. Uncached fresh check runs pre-retry after fast failure and aborts retry when busy
    fresh_seq = [False, True]
    fresh_idx = 0
    vlm_attempts = 0
    retries = 0

    async def fresh_toggle() -> bool:
        nonlocal fresh_idx
        val = fresh_seq[min(fresh_idx, len(fresh_seq) - 1)]
        fresh_idx += 1
        return val

    def fast_fail_handler(request: httpx.Request) -> httpx.Response:
        nonlocal vlm_attempts
        if request.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=snap_jpg)
        vlm_attempts += 1
        raise httpx.ConnectError("fast reset")

    retry_client = LprVlmClient(
        cfg,
        doorbell_busy_check=pre_busy,
        doorbell_busy_fresh_check=fresh_toggle,
        transport=httpx.MockTransport(fast_fail_handler),
    )
    res_retry = await retry_client.read_plate(
        camera="street_ptz",
        event_id="evt-fresh-retry",
        stream="street_ptz",
        box=None,
        on_retry=lambda: None,
    )
    assert res_retry is None
    assert fresh_idx == 2
    assert vlm_attempts == 1
    await retry_client.aclose()

    # 3. stop_event set DURING backoff wakes wait_for and aborts without calling on_retry
    stop_event = asyncio.Event()
    vlm_attempts = 0

    def fail_then_ok(request: httpx.Request) -> httpx.Response:
        nonlocal vlm_attempts
        if request.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=snap_jpg)
        vlm_attempts += 1
        raise httpx.ConnectError("transient")

    backoff_cfg = cfg.model_copy(update={"retry_backoff_seconds": 0.5})
    stop_client = LprVlmClient(backoff_cfg, transport=httpx.MockTransport(fail_then_ok))

    async def _trigger_stop() -> None:
        await asyncio.sleep(0.03)
        stop_event.set()

    stopper = asyncio.create_task(_trigger_stop())
    res_stop = await stop_client.read_plate(
        camera="street_ptz",
        event_id="evt-backoff-stop",
        stream="street_ptz",
        box=None,
        stop_event=stop_event,
        on_retry=lambda: (_ for _ in ()).throw(AssertionError("on_retry must not fire")),
    )
    await stopper
    assert res_stop is None
    assert vlm_attempts == 1
    await stop_client.aclose()

    # 4. HTTPStatusError (4xx/5xx) is NOT retried; RemoteProtocolError IS retried
    status_calls = 0

    def bad_status_handler(request: httpx.Request) -> httpx.Response:
        nonlocal status_calls
        if request.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=snap_jpg)
        status_calls += 1
        return httpx.Response(400, json={"error": "bad"})

    status_client = LprVlmClient(cfg, transport=httpx.MockTransport(bad_status_handler))
    with pytest.raises(httpx.HTTPStatusError):
        await status_client.read_plate(
            camera="street_ptz",
            event_id="evt-400",
            stream="street_ptz",
            box=None,
            on_retry=lambda: (_ for _ in ()).throw(AssertionError("400 must not retry")),
        )
    assert status_calls == 1
    await status_client.aclose()

    proto_calls = 0

    def proto_handler(request: httpx.Request) -> httpx.Response:
        nonlocal proto_calls
        if request.url.path == "/api/frame.jpeg":
            return httpx.Response(200, content=snap_jpg)
        proto_calls += 1
        if proto_calls == 1:
            raise httpx.RemoteProtocolError("server closed keep-alive socket")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"plate": "XYZ789", "confidence": 0.92}'}}]},
        )

    def _bump() -> None:
        nonlocal retries
        retries += 1

    proto_client = LprVlmClient(
        cfg.model_copy(update={"retry_backoff_seconds": 0.01}),
        transport=httpx.MockTransport(proto_handler),
    )
    res_proto = await proto_client.read_plate(
        camera="street_ptz",
        event_id="evt-proto",
        stream="street_ptz",
        box=None,
        on_retry=_bump,
    )
    assert res_proto is not None
    assert res_proto.plate == "XYZ789"
    assert proto_calls == 2
    assert retries == 1
    await proto_client.aclose()


async def test_lpr_vlm_circuit_breaker_opens_skips_and_recovers() -> None:
    snap_jpg = _make_jpeg(320, 240)
    snap_calls = 0
    vlm_calls = 0
    should_timeout = True

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal snap_calls, vlm_calls
        if request.url.path == "/api/frame.jpeg":
            snap_calls += 1
            return httpx.Response(200, content=snap_jpg)
        vlm_calls += 1
        if should_timeout:
            raise httpx.ReadTimeout("vlm wedged")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "plate": "",
                                    "plate_confidence": 0.0,
                                    "color": "silver",
                                    "make": "Toyota",
                                    "model": "Camry",
                                    "body_style": "sedan",
                                    "commercial_brand": "",
                                    "distinguishing_marks": "",
                                    "prose": "Silver Toyota Camry passing.",
                                }
                            )
                        }
                    }
                ]
            },
        )

    cfg = LprVlmConfig(
        enabled=True,
        snapshot_source="go2rtc",
        go2rtc_base_url="http://192.0.2.20:1984",
        base_url="http://127.0.0.1:13324",
        max_retries=0,
        circuit_breaker_threshold=2,
        circuit_breaker_cooldown_seconds=0.05,
    )
    client = LprVlmClient(cfg, transport=httpx.MockTransport(handler))

    # Two consecutive timeouts open the circuit breaker.
    with pytest.raises(httpx.ReadTimeout):
        await client.identify_vehicle(
            camera="street_ptz", event_id="cb-1", stream="street_ptz", box=None
        )
    assert client.is_circuit_open() is False
    with pytest.raises(httpx.ReadTimeout):
        await client.identify_vehicle(
            camera="street_ptz", event_id="cb-2", stream="street_ptz", box=None
        )
    assert client.is_circuit_open() is True
    assert snap_calls == 2
    assert vlm_calls == 2

    # While open, calls return None without fetching snapshots or hitting VLM.
    assert (
        await client.identify_vehicle(
            camera="street_ptz", event_id="cb-3", stream="street_ptz", box=None
        )
        is None
    )
    assert (
        await client.read_plate(camera="street_ptz", event_id="cb-4", stream="street_ptz", box=None)
        is None
    )
    assert snap_calls == 2
    assert vlm_calls == 2

    # After cooldown expires, half-open call succeeds and closes/resets the circuit.
    await asyncio.sleep(0.06)
    assert client.is_circuit_open() is False
    should_timeout = False
    recovered = await client.identify_vehicle(
        camera="street_ptz", event_id="cb-5", stream="street_ptz", box=None
    )
    assert recovered is not None
    assert recovered.make == "Toyota"
    assert client.is_circuit_open() is False
    assert snap_calls == 3
    assert vlm_calls == 3
    await client.aclose()

    # threshold=0 disables the circuit breaker.
    disabled_cfg = cfg.model_copy(update={"circuit_breaker_threshold": 0})
    should_timeout = True
    disabled = LprVlmClient(disabled_cfg, transport=httpx.MockTransport(handler))
    for i in range(3):
        with pytest.raises(httpx.ReadTimeout):
            await disabled.identify_vehicle(
                camera="street_ptz", event_id=f"dis-{i}", stream="street_ptz", box=None
            )
    assert disabled.is_circuit_open() is False
    await disabled.aclose()


async def test_supervisor_vlm_circuit_open_suppresses_vlm_and_keeps_plate_ocr() -> None:
    import time

    from home_perimeter_agent.settings import PlateOcrConfig, VehicleIdentifierConfig
    from home_perimeter_agent.triage.plate_ocr import PlateOcrResult

    base_cfg = load_perimeter_config(EXAMPLE_CONFIG)
    cam = base_cfg.cameras["street_ptz"].model_copy(
        update={"vehicle_id_enabled": True, "lpr_vlm_stream": "street_ptz"}
    )
    cfg = base_cfg.model_copy(
        update={
            "lpr_vlm": LprVlmConfig(
                enabled=True,
                snapshot_source="go2rtc",
                go2rtc_base_url="http://192.0.2.20:1984",
                base_url="http://127.0.0.1:13324",
                max_retries=0,
                circuit_breaker_threshold=1,
                circuit_breaker_cooldown_seconds=60.0,
            ),
            "vehicle_identifier": VehicleIdentifierConfig(enabled=True),
            "plate_ocr": PlateOcrConfig(enabled=True, shadow_mode=False),
            "cameras": {**base_cfg.cameras, "street_ptz": cam},
        }
    )
    sup = PerimeterSupervisor(Settings(_env_file=None, ha_url="", mqtt_host=""), cfg)  # type: ignore[call-arg]
    sup.lpr_vlm_client._consecutive_vlm_failures = 1
    sup.lpr_vlm_client._circuit_open_until = time.monotonic() + 60.0

    ocr_calls = 0

    async def fake_ocr(**_kw: object) -> PlateOcrResult:
        nonlocal ocr_calls
        ocr_calls += 1
        return PlateOcrResult(
            plate="ABC1234",
            min_char_confidence=0.98,
            mean_char_confidence=0.99,
            raw_plate_width=120,
            raw_plate_height=48,
            latency_ms=12.0,
        )

    sup.plate_ocr_client.read_plate = fake_ocr  # type: ignore[method-assign]
    ev = PersonEvent(
        event_id="evt-cb-ocr",
        camera="street_ptz",
        event_type="end",
        label="car",
        license_plate_box=(0.4, 0.5, 0.5, 0.55),
        license_plate_box_score=0.9,
    )
    await sup._run_vehicle_identification(
        ev,
        cam,
        direction="left_to_right",
        entered_driveway=False,
        plate_box_entry=((0.4, 0.5, 0.5, 0.55), 0.9),
    )
    assert sup.metrics.actions_suppressed_by_reason.get("vlm_circuit_open") == 1
    assert ocr_calls == 1
    await sup.stop()
