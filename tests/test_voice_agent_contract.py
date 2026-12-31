from __future__ import annotations

import json

import httpx
import pytest

from home_perimeter_agent.voice_agent_client import VoiceAgentClient


async def test_voice_agent_openapi_contract_and_auth() -> None:
    captured: list[tuple[str, str, str | None, dict[str, object] | None, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        captured.append(
            (
                request.method,
                request.url.raw_path.decode("ascii").split("?", 1)[0],
                request.headers.get("authorization"),
                body,
                str(request.url.query),
            )
        )
        if request.url.path == "/v1/sessions" and request.method == "POST":
            return httpx.Response(
                200,
                json={"ok": True, "active_session_id": "sess/42", "detail": "session_started"},
            )
        if request.url.path == "/v1/events/announce":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "announce_id": "ann-1",
                    "zone_id": "front_yard",
                    "spoken_text": "Cameras are recording.",
                    "detail": "announced",
                },
            )
        if request.url.path == "/v1/zones":
            return httpx.Response(
                200,
                json={
                    "default_zone_id": "front_door",
                    "active_zone_id": "garage",
                    "active_session_id": "sess/42",
                    "zones": [
                        {
                            "zone_id": "front_door",
                            "display_name": "Front Door",
                            "priority": 100,
                            "capabilities": ["duplex", "announce"],
                            "active": False,
                        },
                        {
                            "zone_id": "garage",
                            "display_name": "Driveway",
                            "priority": 50,
                            "capabilities": ["duplex", "announce"],
                            "active": True,
                        },
                    ],
                },
            )
        return httpx.Response(
            200,
            json={"ok": True, "active_session_id": None, "detail": "context_updated"},
        )

    client = VoiceAgentClient(
        "http://127.0.0.1:8189",
        token="test-bearer-token",
        zones_cache_seconds=10.0,
        transport=httpx.MockTransport(handler),
    )

    ctx_resp = await client.put_context("driveway/arrival", "Amazon van entered", ttl_seconds=90.0)
    assert ctx_resp.ok is True

    sess_resp = await client.start_session(
        zone_id="garage",
        event_id="evt-1",
        trigger_reason="driveway_person_dwell",
        context="Amazon van entered",
    )
    assert sess_resp.ok is True
    assert sess_resp.active_session_id == "sess/42"

    ann_resp = await client.announce(
        zone_id="front_yard",
        mode="styled",
        directive="Warn visitor cameras are recording",
        tone="firm",
        include_snapshot=True,
        if_busy="skip",
        event_id="rev-9",
    )
    assert ann_resp.ok is True
    assert ann_resp.announce_id == "ann-1"
    assert ann_resp.latency_ms >= 0

    assert await client.is_duplex_active() is True
    # Cached hit should not emit a second /v1/zones request
    assert await client.is_duplex_active() is True

    stop_resp = await client.stop_session("sess/42", reason="person_departed")
    assert stop_resp.ok is True

    del_ctx = await client.delete_context("driveway/arrival")
    assert del_ctx.ok is True

    await client.aclose()

    assert len(captured) == 6
    assert all(auth == "Bearer test-bearer-token" for _, _, auth, _, _ in captured)

    assert captured[0][0] == "PUT"
    assert captured[0][1] == "/v1/context/driveway%2Farrival"
    assert captured[0][3] == {"note": "Amazon van entered", "ttl_seconds": 90.0}

    assert captured[1][0] == "POST"
    assert captured[1][1] == "/v1/sessions"
    assert captured[1][3] == {
        "zone_id": "garage",
        "event_id": "evt-1",
        "trigger_reason": "driveway_person_dwell",
        "context": "Amazon van entered",
    }

    assert captured[2][0] == "POST"
    assert captured[2][1] == "/v1/events/announce"
    assert captured[2][3] == {
        "zone_id": "front_yard",
        "mode": "styled",
        "text": "",
        "directive": "Warn visitor cameras are recording",
        "tone": "firm",
        "include_snapshot": True,
        "context": "",
        "if_busy": "skip",
        "event_id": "rev-9",
    }

    assert captured[3][0] == "GET"
    assert captured[3][1] == "/v1/zones"
    assert captured[4][0] == "DELETE"
    assert captured[4][1] == "/v1/sessions/sess%2F42"
    assert "reason=person_departed" in captured[4][4]
    assert captured[5][0] == "DELETE"
    assert captured[5][1] == "/v1/context/driveway%2Farrival"


async def test_is_duplex_active_fails_closed_on_error_or_timeout() -> None:
    def failing_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="service unavailable")

    err_client = VoiceAgentClient(
        "http://127.0.0.1:8189",
        transport=httpx.MockTransport(failing_handler),
    )
    assert await err_client.is_duplex_active() is True
    await err_client.aclose()

    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    timeout_client = VoiceAgentClient(
        "http://127.0.0.1:8189",
        transport=httpx.MockTransport(timeout_handler),
    )
    assert await timeout_client.is_duplex_active() is True
    await timeout_client.aclose()


async def test_voice_and_ha_clients_keepalive_retry_and_duplex_error_callback() -> None:
    from home_perimeter_agent.ha_client import HomeAssistantClient

    voice_calls = 0
    duplex_errors = 0

    def _on_err() -> None:
        nonlocal duplex_errors
        duplex_errors += 1

    def _voice_handler(req: httpx.Request) -> httpx.Response:
        nonlocal voice_calls
        voice_calls += 1
        if req.url.path == "/v1/zones" and voice_calls == 1:
            raise httpx.RemoteProtocolError("stale socket")
        return httpx.Response(200, json={"default_zone_id": "front_door", "zones": []})

    vc = VoiceAgentClient(
        "http://127.0.0.1:8189",
        on_duplex_check_error=_on_err,
        transport=httpx.MockTransport(_voice_handler),
    )
    assert vc._get_client()._transport is not None
    assert await vc.is_duplex_active(use_cache=False) is False
    assert voice_calls == 2
    assert duplex_errors == 0
    await vc.aclose()

    vc_fail = VoiceAgentClient(
        "http://127.0.0.1:8189",
        on_duplex_check_error=_on_err,
        transport=httpx.MockTransport(lambda _r: httpx.Response(503, text="down")),
    )
    assert await vc_fail.is_duplex_active(use_cache=False) is True
    assert duplex_errors == 1
    await vc_fail.aclose()

    ha_calls = 0

    def _ha_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal ha_calls
        ha_calls += 1
        if ha_calls == 1:
            raise httpx.RemoteProtocolError("Server disconnected")
        return httpx.Response(200, json=[])

    ha = HomeAssistantClient("http://127.0.0.1:8123", "tok", transport=httpx.MockTransport(_ha_handler))
    await ha.call_service("light", "turn_on", {"entity_id": "light.test"})
    assert ha_calls == 2
    await ha.aclose()

    ha_500_calls = 0

    def _ha_500(_req: httpx.Request) -> httpx.Response:
        nonlocal ha_500_calls
        ha_500_calls += 1
        return httpx.Response(500, text="boom")

    ha2 = HomeAssistantClient("http://127.0.0.1:8123", "tok", transport=httpx.MockTransport(_ha_500))
    with pytest.raises(httpx.HTTPStatusError):
        await ha2.call_service("light", "turn_on", {"entity_id": "light.test"})
    assert ha_500_calls == 1
    await ha2.aclose()

    # Check keepalive_expiry=4.5 on fresh default clients (no custom transport)
    vc_lim = VoiceAgentClient("http://127.0.0.1:8189")
    assert vc_lim._get_client()._transport._pool._keepalive_expiry == 4.5  # type: ignore[union-attr]
    await vc_lim.aclose()
    ha_lim = HomeAssistantClient("http://127.0.0.1:8123", "tok")
    assert ha_lim._get_client()._transport._pool._keepalive_expiry == 4.5  # type: ignore[union-attr]
    await ha_lim.aclose()
