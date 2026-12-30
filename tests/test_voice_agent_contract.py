from __future__ import annotations

import json

import httpx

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
                    "zone_id": "front_yard_side",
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
        zone_id="front_yard_side",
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
        "zone_id": "front_yard_side",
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
