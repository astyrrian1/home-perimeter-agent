from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from home_perimeter_agent.adapters.voice_backends import NullVoiceBackend, WebhookVoiceBackend
from home_perimeter_agent.main import create_app, run_config_check
from home_perimeter_agent.settings import (
    CameraAudioConfig,
    LprVlmConfig,
    PerimeterConfig,
    Settings,
    load_perimeter_config,
)
from home_perimeter_agent.triage.lpr_vlm import LprVlmClient
from tests.test_lpr_vlm import _make_jpeg

REPO_ROOT = Path(__file__).resolve().parents[1]
STANDALONE_EXAMPLE = REPO_ROOT / "config" / "perimeter.standalone.example.yaml"


async def test_standalone_static_state_and_webhook_events_and_sinks() -> None:
    webhook_calls: list[tuple[str, str, str | None, dict[str, Any]]] = []

    def sink_handler(request: httpx.Request) -> httpx.Response:
        webhook_calls.append(
            (
                request.method,
                str(request.url),
                request.headers.get("authorization"),
                json.loads(request.content.decode("utf-8")),
            )
        )
        return httpx.Response(200, json={"ok": True})

    raw_cfg: dict[str, Any] = {
        "state": {
            "backend": "static",
            "defaults": {
                "alarm_state": "armed_night",
                "quiet_hours": "on",
                "occupied": "on",
                "guest_mode": "off",
                "party_mode": "off",
                "housekeeper_timer": "idle",
                "garage_door": "closed",
                "notifications_enabled": "on",
                "lighting_enabled": "on",
                "garage_voice_enabled": "off",
                "front_yard_announce_enabled": "off",
                "delivery_announce_enabled": "off",
                "audio_sentinel_enabled": "on",
            },
        },
        "event_source": {"backend": "webhook"},
        "notifications": {
            "backend": "webhook",
            "webhook_url": "https://hooks.example.test/notify",
            "frigate_proxy_base": "https://nvr.example.test/events",
        },
        "lighting": {
            "backend": "webhook",
            "webhook_url": "https://hooks.example.test/lights",
        },
        "voice_agent": {"backend": "none"},
        "cameras": {
            "front_entry": {
                "display_name": "Front Entry",
                "private_zones": ["walkway"],
                "exterior_light_entity": "light.front_entry",
            }
        },
    }
    cfg = PerimeterConfig.model_validate(raw_cfg)
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ha_url="",
        ha_token="",
        mqtt_host="",
        event_api_token="standalone-secret-token",
        notification_webhook_token="notify-bearer-tok",
        lighting_webhook_token="lights-bearer-tok",
    )
    app = create_app(settings=settings, config=cfg)
    sup = app.state.supervisor
    # Inject mock HTTP transport onto webhook action sink
    sup.action_sink._client = httpx.AsyncClient(transport=httpx.MockTransport(sink_handler))

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Standalone ready with zero HA and zero MQTT
        ready = await client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["ok"] is True

        # Missing or bad Bearer token -> 401 fail-closed
        for path, body in (
            (
                "/v1/events/detection",
                {"event_id": "e0", "camera": "front_entry", "label": "person"},
            ),
            (
                "/v1/events/review",
                {"review_id": "r0", "camera": "front_entry", "threat_level": 1},
            ),
            ("/v1/state", {"states": {"notifications_enabled": "off"}}),
        ):
            assert (await client.post(path, json=body)).status_code == 401
            assert (
                await client.post(
                    path,
                    json=body,
                    headers={"Authorization": "Bearer wrong-token"},
                )
            ).status_code == 401

        auth_headers = {"Authorization": "Bearer " + "standalone-secret-token"}

        # Person inside private zone at night -> notification webhook + light webhook
        det_resp = await client.post(
            "/v1/events/detection",
            headers=auth_headers,
            json={
                "event_id": "det-100",
                "camera": "front_entry",
                "event_type": "new",
                "label": "person",
                "zones": ["walkway"],
                "dwell_seconds": 1.0,
            },
        )
        assert det_resp.status_code == 200
        urls = [u for _, u, _, _ in webhook_calls]
        assert "https://hooks.example.test/notify" in urls
        assert "https://hooks.example.test/lights" in urls
        notify_call = next(c for c in webhook_calls if c[1].endswith("/notify"))
        light_call = next(c for c in webhook_calls if c[1].endswith("/lights"))
        assert notify_call[2] == "Bearer notify-bearer-tok"
        assert light_call[2] == "Bearer lights-bearer-tok"
        assert notify_call[3]["camera"] == "front_entry"
        assert light_call[3]["entity_ids"] == ["light.front_entry"]

        # Review L1 event for same event_id shares alert dedupe key with person event -> suppressed
        rev_resp = await client.post(
            "/v1/events/review",
            headers=auth_headers,
            json={
                "review_id": "rev-100",
                "camera": "front_entry",
                "event_type": "new",
                "threat_level": 1,
                "title": "Motion near walkway",
                "short_summary": "Person lingered near front entry.",
                "zones": ["walkway"],
                "event_id": "det-100",
            },
        )
        assert rev_resp.status_code == 200
        assert sum(1 for c in webhook_calls if c[1].endswith("/notify")) == 1

        # Escalating to L2 uses a distinct critical key -> fires a second notify
        rev_l2_resp = await client.post(
            "/v1/events/review",
            headers=auth_headers,
            json={
                "review_id": "rev-100",
                "camera": "front_entry",
                "event_type": "update",
                "threat_level": 2,
                "title": "Escalated threat near walkway",
                "short_summary": "Person attempted door handle.",
                "zones": ["walkway"],
                "event_id": "det-100",
            },
        )
        assert rev_l2_resp.status_code == 200
        assert sum(1 for c in webhook_calls if c[1].endswith("/notify")) == 2

        # Flip notifications & lighting OFF via /v1/state -> zero new webhook calls
        before_count = len(webhook_calls)
        state_resp = await client.post(
            "/v1/state",
            headers=auth_headers,
            json={
                "states": {
                    "notifications_enabled": "off",
                    "lighting_enabled": "off",
                }
            },
        )
        assert state_resp.status_code == 200
        det_off = await client.post(
            "/v1/events/detection",
            headers=auth_headers,
            json={
                "event_id": "det-101",
                "camera": "front_entry",
                "event_type": "new",
                "label": "person",
                "zones": ["walkway"],
            },
        )
        assert det_off.status_code == 200
        assert len(webhook_calls) == before_count

    await sup.stop()


async def test_webhook_endpoints_fail_closed_when_token_unset() -> None:
    cfg = PerimeterConfig.model_validate(
        {
            "state": {"backend": "static"},
            "event_source": {"backend": "webhook"},
            "voice_agent": {"backend": "none"},
            "notifications": {"backend": "log"},
            "lighting": {"backend": "log"},
        }
    )
    app = create_app(
        settings=Settings(_env_file=None, ha_url="", mqtt_host="", event_api_token=""),  # type: ignore[call-arg]
        config=cfg,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/events/detection",
            json={"event_id": "e1", "camera": "cam1", "label": "person"},
        )
        assert resp.status_code == 401
    await app.state.supervisor.stop()


async def test_null_voice_backend_allows_audio_and_lpr_without_voice_agent() -> None:
    backend = NullVoiceBackend()
    assert await backend.is_duplex_active() is False
    assert (await backend.put_context("k", "note")).ok is True
    assert (await backend.start_session(zone_id="z", event_id="e")).ok is True
    assert (await backend.stop_session("s")).ok is True
    assert (await backend.announce(zone_id="z", mode="verbatim", text="hi")).ok is True
    assert (await backend.get_zones()).active_session_id is None
    await backend.aclose()


async def test_webhook_voice_backend_posts_announcements() -> None:
    seen: list[tuple[str, str | None, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            (
                str(request.url),
                request.headers.get("authorization"),
                json.loads(request.content.decode("utf-8")),
            )
        )
        return httpx.Response(200, json={"ok": True, "detail": "sent"})

    backend = WebhookVoiceBackend(
        "https://hooks.example.test/voice",
        token="voice-tok",
        transport=httpx.MockTransport(handler),
    )
    assert await backend.is_duplex_active() is False
    resp = await backend.announce(
        zone_id="entry",
        mode="verbatim",
        text="Cameras are recording.",
        tone="firm",
        event_id="ev-9",
    )
    assert resp.ok is True
    assert len(seen) == 1
    assert seen[0][0] == "https://hooks.example.test/voice"
    assert seen[0][1] == "Bearer voice-tok"
    assert seen[0][2]["action"] == "announce"
    assert seen[0][2]["zone_id"] == "entry"
    assert seen[0][2]["text"] == "Cameras are recording."
    await backend.aclose()


async def test_lpr_vlm_direct_url_snapshot_without_ha_or_go2rtc() -> None:
    requests_seen: list[tuple[str, str | None]] = []
    snap_jpg = _make_jpeg(800, 500)

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((str(request.url), request.headers.get("authorization")))
        if "snapshots.example.test" in str(request.url):
            return httpx.Response(200, content=snap_jpg)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"plate": "DRV4829", "confidence": 0.92}'}}]
            },
        )

    cfg = LprVlmConfig(
        enabled=True,
        snapshot_source="direct_url",
        snapshot_url_template="https://snapshots.example.test/cam/{camera}/latest.jpg",
        base_url="http://127.0.0.1:13324",
        crop_max_width=640,
        crop_max_height=320,
    )
    client = LprVlmClient(
        cfg,
        snapshot_auth_token="cam-snap-tok",
        transport=httpx.MockTransport(handler),
    )
    result = await client.read_plate(
        camera="gate_cam",
        event_id="evt-1",
        stream="gate_cam",
        box=(0.1, 0.2, 0.9, 0.85),
    )
    assert result is not None
    assert result.plate == "DRV4829"
    assert result.source == "vlm_direct_url"
    assert requests_seen[0] == (
        "https://snapshots.example.test/cam/gate_cam/latest.jpg",
        "Bearer cam-snap-tok",
    )
    await client.aclose()


def test_camera_audio_stream_url_and_rtsp_url_compat() -> None:
    a1 = CameraAudioConfig(enabled=True, stream_url="rtsp://198.51.100.20:554/stream1")
    assert a1.effective_stream_url == "rtsp://198.51.100.20:554/stream1"
    assert a1.rtsp_url == "rtsp://198.51.100.20:554/stream1"

    a2 = CameraAudioConfig(enabled=True, rtsp_url="rtsp://198.51.100.21:554/sub")
    assert a2.effective_stream_url == "rtsp://198.51.100.21:554/sub"
    assert a2.stream_url == "rtsp://198.51.100.21:554/sub"


def test_standalone_example_config_loads_and_passes_config_check(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = load_perimeter_config(STANDALONE_EXAMPLE)
    assert cfg.state.backend == "static"
    assert cfg.event_source.backend == "webhook"
    assert cfg.voice_agent.backend == "none"

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        perimeter_config_path=STANDALONE_EXAMPLE,
        notification_webhook_token="super-secret-notify-123",
        lighting_webhook_token="super-secret-light-456",
        voice_webhook_token="super-secret-voice-789",
        snapshot_auth_token="super-secret-snap-000",
    )
    assert run_config_check(settings) == 0
    captured = capsys.readouterr()
    for secret in (
        "super-secret-notify-123",
        "super-secret-light-456",
        "super-secret-voice-789",
        "super-secret-snap-000",
    ):
        assert secret not in captured.out
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["state_backend"] == "static"
    assert payload["event_source_backend"] == "webhook"
    assert payload["voice_backend"] == "none"


async def test_tier2_adversarial_edge_cases() -> None:
    from home_perimeter_agent.adapters.static_state import StaticStateBackend
    from home_perimeter_agent.adapters.webhook_sink import WebhookActionSink
    from home_perimeter_agent.settings import HouseEntitiesConfig
    from home_perimeter_agent.triage.policy import NotifyAction

    # 1. StaticStateBackend defaults all 6 opt-in toggles to "off" when omitted
    house = HouseEntitiesConfig()
    static_state = StaticStateBackend(house)
    for ent in (
        house.toggles.notifications_enabled,
        house.toggles.garage_voice_enabled,
        house.toggles.front_yard_announce_enabled,
        house.toggles.delivery_announce_enabled,
        house.toggles.lighting_enabled,
        house.toggles.audio_sentinel_enabled,
    ):
        assert static_state.store.raw(ent) == "off"

    # 2. WebhookVoiceBackend with empty URL returns ok=False (never fakes success)
    empty_voice = WebhookVoiceBackend("")
    resp = await empty_voice.announce(zone_id="entry", mode="verbatim", text="hi")
    assert resp.ok is False
    assert resp.detail == "webhook_url_unset"
    await empty_voice.aclose()

    # 3. WebhookActionSink does NOT mark tag sent when POST fails (transient 5xx retry works)
    attempts = 0

    def flaky_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503)
        return httpx.Response(200)

    sink = WebhookActionSink(
        notify_webhook_url="https://hooks.example.test/notify",
        transport=httpx.MockTransport(flaky_handler),
    )
    action = NotifyAction(
        tag="retry-tag",
        title="Alert",
        message="msg",
        priority="high",
        channels=("mobile",),
        camera="cam1",
    )
    with pytest.raises(httpx.HTTPStatusError):
        await sink.notify(action)
    assert await sink.notify(action) is True
    assert await sink.notify(action) is False  # deduped only after success
    assert attempts == 2
    await sink.aclose()

    # 4. direct_url escapes untrusted path segments and rejects non-http schemes
    seen_urls: list[str] = []
    snap_jpg = _make_jpeg(320, 200)

    def url_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if "cam.example.test" in str(request.url):
            return httpx.Response(200, content=snap_jpg)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"plate": "ESC1234", "confidence": 0.9}'}}]},
        )

    lpr_cfg = LprVlmConfig(
        enabled=True,
        snapshot_source="direct_url",
        snapshot_url_template="https://cam.example.test/{camera}/{event_id}.jpg",
        base_url="http://127.0.0.1:13324",
    )
    lpr = LprVlmClient(lpr_cfg, transport=httpx.MockTransport(url_handler))
    res = await lpr.read_plate(camera="gate", event_id="../admin?foo=bar", stream="gate", box=None)
    assert res is not None
    assert "..%2Fadmin%3Ffoo%3Dbar" in seen_urls[0]
    bad_scheme = await lpr.read_plate(
        camera="gate",
        event_id="e1",
        stream="gate",
        snapshot_url="file:///etc/passwd",
        box=None,
    )
    assert bad_scheme is None
    await lpr.aclose()

    # 5. Non-ASCII Authorization header -> 401 (not 500); Infinity dwell -> 422
    from fastapi import HTTPException

    from home_perimeter_agent.main import _require_bearer_auth

    with pytest.raises(HTTPException) as auth_exc:
        _require_bearer_auth("ascii-secret", "Bearer sécrét-π")
    assert auth_exc.value.status_code == 401

    app = create_app(
        settings=Settings(_env_file=None, ha_url="", mqtt_host="", event_api_token="ascii-secret"),  # type: ignore[call-arg]
        config=PerimeterConfig.model_validate(
            {
                "state": {"backend": "static"},
                "event_source": {"backend": "webhook"},
                "voice_agent": {"backend": "none"},
                "notifications": {"backend": "log"},
                "lighting": {"backend": "log"},
            }
        ),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        inf_resp = await client.post(
            "/v1/events/detection",
            headers={"Authorization": "Bearer ascii-secret"},
            content='{"event_id":"e1","camera":"cam1","label":"person","dwell_seconds":Infinity}',
        )
        assert inf_resp.status_code == 422
    await app.state.supervisor.stop()
