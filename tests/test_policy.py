from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import httpx
import pytest

from home_perimeter_agent.ha_client import EntityStateStore, HomeAssistantClient
from home_perimeter_agent.main import BoundedTtlDedupe, PerimeterSupervisor, create_app
from home_perimeter_agent.settings import PerimeterConfig, Settings, load_perimeter_config
from home_perimeter_agent.triage.context_sync import ContextSync
from home_perimeter_agent.triage.mqtt_consumer import parse_event_payload, parse_review_payload
from home_perimeter_agent.triage.notifier import PerimeterNotifier
from home_perimeter_agent.triage.policy import (
    AnnounceAction,
    AudioAnomalyEvent,
    HouseSnapshot,
    LightAction,
    NotifyAction,
    PersonEvent,
    PolicyToggles,
    ReviewEvent,
    SetContextAction,
    StartVoiceSessionAction,
    StopVoiceSessionAction,
    evaluate_audio_anomaly,
    evaluate_garage_door_change,
    evaluate_person_event,
    evaluate_review,
)
from home_perimeter_agent.voice_agent_client import VoiceAgentClient

EXAMPLE_CONFIG = Path(__file__).resolve().parents[1] / "config" / "perimeter.example.yaml"


@pytest.fixture
def cfg() -> PerimeterConfig:
    return load_perimeter_config(EXAMPLE_CONFIG)


def _all_on_toggles() -> PolicyToggles:
    return PolicyToggles(
        notifications_enabled="on",
        garage_voice_enabled="on",
        front_yard_announce_enabled="on",
        delivery_announce_enabled="on",
        lighting_enabled="on",
        audio_sentinel_enabled="on",
    )


def _all_off_toggles() -> PolicyToggles:
    return PolicyToggles(
        notifications_enabled="off",
        garage_voice_enabled="off",
        front_yard_announce_enabled="off",
        delivery_announce_enabled="off",
        lighting_enabled="off",
        audio_sentinel_enabled="off",
    )


def _daytime_clear_snapshot(**overrides: object) -> HouseSnapshot:
    base: dict[str, object] = {
        "alarm_state": "disarmed",
        "occupied": "on",
        "guest_mode": "off",
        "party_mode": "off",
        "quiet_hours": "off",
        "housekeeper_timer": "idle",
        "garage_door": "closed",
        "toggles": _all_on_toggles(),
    }
    base.update(overrides)
    return HouseSnapshot(**base)  # type: ignore[arg-type]


def test_all_toggles_off_produces_zero_actions_everywhere(cfg: PerimeterConfig) -> None:
    for alarm in ("disarmed", "armed_away", "armed_night"):
        for quiet in ("off", "on"):
            snap = _daytime_clear_snapshot(
                alarm_state=alarm,
                quiet_hours=quiet,
                toggles=_all_off_toggles(),
            )
            for level in (0, 1, 2):
                rev = ReviewEvent(
                    review_id=f"rev-{level}",
                    camera="garage",
                    event_type="new",
                    threat_level=level,
                    title="Test",
                    short_summary="Test summary",
                    zones=("driveway",),
                    objects=("person",),
                    event_id="evt-1",
                )
                assert evaluate_review(rev, snap, cfg).actions == ()

            for cam, zone in (
                ("garage", ("driveway",)),
                ("front_yard", ("front_yard",)),
                ("backyard", ()),
                ("alley", ()),
                ("driveway_side", ("driveway_approach",)),
            ):
                person = PersonEvent(
                    event_id="evt-p1",
                    camera=cam,
                    event_type="new",
                    label="person",
                    zones=zone,
                    dwell_seconds=10.0,
                )
                assert evaluate_person_event(person, snap, cfg).actions == ()

            for arrival_label in ("car", "amazon"):
                arrival = PersonEvent(
                    event_id=f"evt-arr-{arrival_label}",
                    camera="driveway_side",
                    event_type="new",
                    label=arrival_label,
                    zones=("driveway_approach",),
                )
                assert evaluate_person_event(arrival, snap, cfg).actions == ()

            audio = AudioAnomalyEvent(
                camera="backyard",
                transcript="check that gate",
                duration_ms=1400,
                vad_peak=0.92,
                timestamp_iso="2026-12-30T08:00:00+00:00",
            )
            assert evaluate_audio_anomaly(audio, snap, cfg).actions == ()


@pytest.mark.parametrize("bad_state", [None, "", "unknown", "unavailable"])
def test_unknown_or_unavailable_toggles_fail_closed(
    cfg: PerimeterConfig, bad_state: str | None
) -> None:
    toggles = PolicyToggles(
        notifications_enabled=bad_state,
        garage_voice_enabled=bad_state,
        front_yard_announce_enabled=bad_state,
        delivery_announce_enabled=bad_state,
        lighting_enabled=bad_state,
        audio_sentinel_enabled=bad_state,
    )
    snap = _daytime_clear_snapshot(alarm_state="armed_night", quiet_hours="on", toggles=toggles)
    rev = ReviewEvent(
        review_id="r2",
        camera="front_yard",
        event_type="new",
        threat_level=2,
        zones=("front_yard",),
        event_id="e2",
    )
    assert evaluate_review(rev, snap, cfg).actions == ()


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("alarm_state", "unknown"),
        ("alarm_state", "unavailable"),
        ("alarm_state", "armed_home"),
        ("quiet_hours", "unknown"),
        ("quiet_hours", "on"),
        ("guest_mode", "on"),
        ("guest_mode", "unknown"),
        ("party_mode", "on"),
        ("party_mode", "unavailable"),
        ("housekeeper_timer", "active"),
        ("housekeeper_timer", "unknown"),
        ("garage_door", "open"),
        ("garage_door", "opening"),
        ("garage_door", "unknown"),
        ("garage_door", "unavailable"),
    ],
)
def test_daytime_garage_duplex_fails_closed_on_blocking_or_unknown_states(
    cfg: PerimeterConfig,
    field_name: str,
    bad_value: str,
) -> None:
    snap = _daytime_clear_snapshot(**{field_name: bad_value})
    event = PersonEvent(
        event_id="ev-garage",
        camera="garage",
        event_type="update",
        label="person",
        zones=("driveway",),
        dwell_seconds=5.0,
    )
    decision = evaluate_person_event(event, snap, cfg)
    assert not any(isinstance(a, StartVoiceSessionAction) for a in decision.actions)


def test_daytime_garage_duplex_starts_and_stops(cfg: PerimeterConfig) -> None:
    snap = _daytime_clear_snapshot()
    too_short = PersonEvent(
        event_id="ev-1",
        camera="garage",
        event_type="new",
        zones=("driveway",),
        dwell_seconds=1.5,
    )
    assert evaluate_person_event(too_short, snap, cfg).suppressed

    recognized = PersonEvent(
        event_id="ev-2",
        camera="garage",
        event_type="update",
        zones=("driveway",),
        dwell_seconds=6.0,
        recognized_face="Alice",
    )
    # Fail-closed when recognized_residents allowlist is empty: Alice is NOT suppressed
    assert evaluate_person_event(recognized, snap, cfg).suppressed is False
    # Allowlisted resident matches case-insensitively with whitespace trimmed
    cfg_with_alice = cfg.model_copy(update={"recognized_residents": ["alice"]})
    assert (
        evaluate_person_event(
            PersonEvent(
                event_id="ev-2b",
                camera="garage",
                event_type="update",
                zones=("driveway",),
                dwell_seconds=6.0,
                recognized_face="  Alice  ",
            ),
            snap,
            cfg_with_alice,
        ).suppressed
        is True
    )
    # Unlisted / ambiguous sub_labels never bypass deterrence
    for bogus_label in ("Unknown", "delivery", "person"):
        bogus_ev = PersonEvent(
            event_id=f"ev-bogus-{bogus_label}",
            camera="garage",
            event_type="update",
            zones=("driveway",),
            dwell_seconds=6.0,
            recognized_face=bogus_label,
        )
        assert evaluate_person_event(bogus_ev, snap, cfg_with_alice).suppressed is False

    qualifies = PersonEvent(
        event_id="ev-3",
        camera="garage",
        event_type="update",
        zones=("driveway",),
        dwell_seconds=4.0,
    )
    start_dec = evaluate_person_event(
        qualifies,
        snap,
        cfg,
        arrival_context="amazon entered driveway (Side Driveway)",
    )
    assert len(start_dec.actions) == 1
    assert isinstance(start_dec.actions[0], StartVoiceSessionAction)
    assert start_dec.actions[0].zone_id == "garage"
    assert "amazon" in start_dec.actions[0].context

    # Already active -> do not double-start
    dup = evaluate_person_event(
        qualifies,
        snap,
        cfg,
        active_session_id="sess-1",
        active_voice_zone="garage",
    )
    assert dup.actions == ()

    # Departure stops active session
    departed = PersonEvent(
        event_id="ev-3",
        camera="garage",
        event_type="end",
        label="person",
        zones=("driveway",),
    )
    stop_dec = evaluate_person_event(
        departed,
        snap,
        cfg,
        active_session_id="sess-1",
        active_voice_zone="garage",
    )
    assert stop_dec.actions == (
        StopVoiceSessionAction(session_id="sess-1", reason="person_departed"),
    )

    # Garage door opening stops active session immediately
    door_dec = evaluate_garage_door_change(
        "open",
        active_session_id="sess-1",
        active_voice_zone="garage",
    )
    assert door_dec.actions == (
        StopVoiceSessionAction(session_id="sess-1", reason="garage_door_opened"),
    )
    assert (
        evaluate_garage_door_change(
            "closed",
            active_session_id="sess-1",
            active_voice_zone="garage",
        ).actions
        == ()
    )


def test_l0_l1_l2_review_routing_and_speakerless_spillover(cfg: PerimeterConfig) -> None:
    day_snap = _daytime_clear_snapshot()
    night_snap = _daytime_clear_snapshot(alarm_state="armed_night", quiet_hours="on")

    # L0 suppressed on garage
    l0 = ReviewEvent(
        review_id="r0",
        camera="garage",
        event_type="end",
        threat_level=0,
        zones=("driveway",),
        objects=("person",),
        event_id="e0",
    )
    assert evaluate_review(l0, day_snap, cfg).suppressed

    # L0 package allowed on front_doorbell
    l0_pkg = ReviewEvent(
        review_id="r0p",
        camera="front_doorbell",
        event_type="end",
        threat_level=0,
        zones=("porch",),
        objects=("package",),
        event_id="e0p",
    )
    pkg_dec = evaluate_review(l0_pkg, day_snap, cfg)
    assert len(pkg_dec.actions) == 1
    assert isinstance(pkg_dec.actions[0], NotifyAction)
    assert pkg_dec.actions[0].priority == "normal"
    assert pkg_dec.actions[0].channels == ("mobile",)

    # L1 on speakerless driveway_side during daytime: notify only (no spillover)
    l1_side = ReviewEvent(
        review_id="r1-day",
        camera="driveway_side",
        event_type="new",
        threat_level=1,
        title="Person probing vehicle",
        short_summary="Unknown person checked car handle",
        zones=("driveway_approach",),
        event_id="e1d",
    )
    dec_day = evaluate_review(l1_side, day_snap, cfg)
    assert any(isinstance(a, NotifyAction) and a.priority == "high" for a in dec_day.actions)
    assert not any(isinstance(a, AnnounceAction) for a in dec_day.actions)

    # L1 on speakerless driveway_side during armed_night: spillover announce to garage + light
    dec_night = evaluate_review(l1_side, night_snap, cfg)
    announce = [a for a in dec_night.actions if isinstance(a, AnnounceAction)]
    assert len(announce) == 1
    assert announce[0].zone_id == "garage"
    assert announce[0].mode == "styled"
    assert announce[0].tone == "firm"
    assert announce[0].include_snapshot is True
    assert announce[0].if_busy == "skip"
    assert any(isinstance(a, LightAction) for a in dec_night.actions)

    # L1 on backyard (spillover_on_night_or_armed=false): notify + light, NO spillover
    l1_back = ReviewEvent(
        review_id="r1-back",
        camera="backyard",
        event_type="new",
        threat_level=1,
        title="Backyard person",
        event_id="e1b",
    )
    dec_back = evaluate_review(l1_back, night_snap, cfg)
    assert any(isinstance(a, NotifyAction) for a in dec_back.actions)
    assert any(isinstance(a, LightAction) for a in dec_back.actions)
    assert not any(isinstance(a, AnnounceAction) for a in dec_back.actions)

    # L2 on alley: critical notify + spillover deterrence on garage + all exterior lights & warm LEDs
    l2_alley = ReviewEvent(
        review_id="r2-alley",
        camera="alley",
        event_type="new",
        threat_level=2,
        title="Forced entry tool",
        short_summary="Person carrying crowbar near gate",
        event_id="e2a",
    )
    dec_l2 = evaluate_review(l2_alley, day_snap, cfg)
    notifs = [a for a in dec_l2.actions if isinstance(a, NotifyAction)]
    assert len(notifs) == 1
    assert notifs[0].priority == "critical"
    assert notifs[0].snapshot_url == "/api/frigate/notifications/e2a/snapshot.jpg"
    assert notifs[0].clip_url == "/api/frigate/notifications/e2a/clip.mp4"
    ann = [a for a in dec_l2.actions if isinstance(a, AnnounceAction)]
    assert len(ann) == 1
    assert ann[0].zone_id == "garage"
    lights = [a for a in dec_l2.actions if isinstance(a, LightAction)]
    assert len(lights) == 1
    assert lights[0].area_id == "exterior"
    assert lights[0].warm_leds_switch == "switch.exterior_floodlights"


def test_delivery_and_arrival_context(cfg: PerimeterConfig) -> None:
    snap = _daytime_clear_snapshot()
    arrival = PersonEvent(
        event_id="ev-arr",
        camera="driveway_side",
        event_type="new",
        label="amazon",
        zones=("driveway_approach",),
        license_plate="ABC123",
    )
    arr_dec = evaluate_person_event(arrival, snap, cfg)
    assert len(arr_dec.actions) == 1
    assert isinstance(arr_dec.actions[0], SetContextAction)
    assert arr_dec.actions[0].key == "driveway_arrival"
    assert "ABC123" in arr_dec.actions[0].note

    # Street-only vehicle ignored
    road_arr = PersonEvent(
        event_id="ev-road",
        camera="driveway_side",
        event_type="new",
        label="car",
        zones=("road",),
    )
    assert evaluate_person_event(road_arr, snap, cfg).suppressed

    # Daytime delivery courtesy announce
    deliv = PersonEvent(
        event_id="ev-ups",
        camera="front_yard",
        event_type="new",
        label="ups",
        zones=("front_yard",),
    )
    deliv_dec = evaluate_person_event(deliv, snap, cfg)
    assert len(deliv_dec.actions) == 1
    assert isinstance(deliv_dec.actions[0], AnnounceAction)
    assert deliv_dec.actions[0].mode == "verbatim"
    assert deliv_dec.actions[0].tone == "friendly"

    # Suppressed during guest_mode
    guest_snap = _daytime_clear_snapshot(guest_mode="on")
    assert evaluate_person_event(deliv, guest_snap, cfg).suppressed


def test_mqtt_parsers_and_entity_store(cfg: PerimeterConfig) -> None:
    rev = parse_review_payload(
        '{"type":"new","after":{"id":"rev1","camera":"garage","severity":"alert",'
        '"data":{"zones":["driveway"],"objects":["person"],"detections":["det1"],'
        '"metadata":{"potential_threat_level":1,"title":"Loitering","shortSummary":"At door","confidence":0.85}}}}'
    )
    assert rev is not None
    assert rev.threat_level == 1
    assert rev.event_id == "det1"
    assert rev.zones == ("driveway",)

    ev = parse_event_payload(
        '{"type":"update","after":{"id":"ev1","camera":"garage","label":"person",'
        '"current_zones":["driveway"],"start_time":100.0,"frame_time":104.5,'
        '"sub_label":["Bob",0.9]}}'
    )
    assert ev is not None
    assert ev.dwell_seconds == pytest.approx(4.5)
    assert ev.recognized_face == "Bob"

    assert parse_review_payload("not-json") is None
    assert parse_event_payload("{}") is None

    store = EntityStateStore(watched=frozenset(cfg.house.watched_entities()))
    changed, _ = store.update(cfg.house.alarm_entity, "armed_away")
    assert changed is True
    assert store.get(cfg.house.alarm_entity) == "armed_away"
    store.update(cfg.house.alarm_entity, "unavailable")
    assert store.get(cfg.house.alarm_entity) is None


async def test_notifier_dedupes_and_formats_urls(cfg: PerimeterConfig) -> None:
    calls: list[tuple[str, str, str, dict[str, object] | None]] = []

    class FakeHA:
        async def send_notification(
            self,
            service_name: str,
            *,
            title: str,
            message: str,
            data: dict[str, object] | None = None,
        ) -> None:
            calls.append((service_name, title, message, data))

    notifier = PerimeterNotifier(FakeHA(), cfg.notifications)  # type: ignore[arg-type]
    action = NotifyAction(
        tag="perimeter-rev-123",
        title="[Driveway] Suspicious",
        message="Checking handles",
        priority="high",
        channels=("mobile", "signal"),
        camera="garage",
        event_id="evt-123",
        snapshot_url="/api/frigate/notifications/evt-123/snapshot.jpg",
        clip_url="/api/frigate/notifications/evt-123/clip.mp4",
    )
    assert await notifier.dispatch(action) is True
    assert await notifier.dispatch(action) is False
    assert len(calls) == 2
    assert calls[0][0] == "notify.mobile_app_resident"
    assert calls[0][3] is not None
    assert calls[0][3]["image"] == "/api/frigate/notifications/evt-123/snapshot.jpg"
    # Relative /api/... paths must never appear as broken text in Signal.
    assert "Snapshot:" not in calls[1][2]
    assert "Clip:" not in calls[1][2]
    assert "/api/" not in calls[1][2]

    # Absolute HTTP(S) URLs are preserved in Signal text when no attachment was sent.
    abs_action = NotifyAction(
        tag="perimeter-rev-abs",
        title="Driveway Alert",
        message="Checking handles",
        priority="high",
        channels=("signal",),
        camera="garage",
        event_id="evt-abs",
        snapshot_url="https://example.invalid/evt-abs/snapshot.jpg",
        clip_url="https://example.invalid/evt-abs/clip.mp4",
    )
    abs_msg = notifier.build_signal_message(abs_action, snapshot_attached=False)
    assert "Snapshot: https://example.invalid/evt-abs/snapshot.jpg" in abs_msg
    assert "Clip: https://example.invalid/evt-abs/clip.mp4" in abs_msg
    abs_msg_attached = notifier.build_signal_message(abs_action, snapshot_attached=True)
    assert "Snapshot:" not in abs_msg_attached
    assert "Clip: https://example.invalid/evt-abs/clip.mp4" in abs_msg_attached
    await notifier.aclose()


async def test_notifier_signal_direct_attachment_and_fallbacks(cfg: PerimeterConfig) -> None:
    import base64
    import json

    fake_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 32
    ha_notify_calls: list[tuple[str, str, str]] = []
    fetched_paths: list[str] = []
    signal_payloads: list[dict[str, object]] = []
    fail_signal_post = False
    ha_fetch_mode = "jpeg"

    class FakeHA:
        async def send_notification(
            self,
            service_name: str,
            *,
            title: str,
            message: str,
            data: dict[str, object] | None = None,
        ) -> None:
            del data
            ha_notify_calls.append((service_name, title, message))

        async def fetch_bytes(
            self,
            path: str,
            *,
            timeout_seconds: float = 5.0,
            max_bytes: int = 5 * 1024 * 1024,
        ) -> tuple[bytes, str]:
            del timeout_seconds, max_bytes
            fetched_paths.append(path)
            if ha_fetch_mode == "error":
                raise RuntimeError("ha snapshot timeout")
            if ha_fetch_mode == "html":
                return b"<html>not an image</html>", "text/html"
            if ha_fetch_mode == "oversized":
                raise ValueError("HA response exceeds max_bytes")
            return fake_jpeg, "image/jpeg"

    def signal_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/send"
        assert "authorization" not in request.headers
        body = json.loads(request.content.decode("utf-8"))
        signal_payloads.append(body)
        if fail_signal_post:
            return httpx.Response(503, text="signal-api unavailable")
        return httpx.Response(201, json={"timestamp": "1"})

    notifier = PerimeterNotifier(
        FakeHA(),  # type: ignore[arg-type]
        cfg.notifications,
        signal_api_url="http://192.0.2.30:8080",
        signal_number="+15555550100",
        signal_recipients=["group.test-id"],
        signal_transport=httpx.MockTransport(signal_handler),
    )

    # 1. Valid JPEG snapshot fetched via HA auth -> base64_attachments + clean text.
    action = NotifyAction(
        tag="perimeter-audio-backyard",
        title="Backyard Audio Alert",
        message='Heard: "check that gate"',
        priority="high",
        channels=("signal",),
        camera="backyard",
        snapshot_url="/api/camera_proxy/camera.backyard",
    )
    assert await notifier.dispatch(action) is True
    assert fetched_paths == ["/api/camera_proxy/camera.backyard"]
    assert len(signal_payloads) == 1
    assert signal_payloads[0]["number"] == "+15555550100"
    assert signal_payloads[0]["recipients"] == ["group.test-id"]
    assert signal_payloads[0]["message"] == 'Backyard Audio Alert\nHeard: "check that gate"'
    attachments = signal_payloads[0]["base64_attachments"]
    assert isinstance(attachments, list)
    assert len(attachments) == 1
    expected_b64 = base64.b64encode(fake_jpeg).decode("ascii")
    assert attachments[0] == f"data:image/jpeg;filename=snapshot.jpg;base64,{expected_b64}"
    assert ha_notify_calls == []

    # 2. Fetch error, non-image, and oversized responses degrade cleanly to text-only Signal.
    for idx, mode in enumerate(("error", "html", "oversized")):
        ha_fetch_mode = mode
        err_action = NotifyAction(
            tag=f"perimeter-audio-fallback-{idx}",
            title="Backyard Audio Alert",
            message='Heard: "hello neighbor"',
            priority="high",
            channels=("signal",),
            camera="backyard",
            snapshot_url="/api/camera_proxy/camera.backyard",
        )
        assert await notifier.dispatch(err_action) is True
        sent = signal_payloads[-1]
        assert "base64_attachments" not in sent
        assert "/api/" not in str(sent["message"])
        assert ha_notify_calls == []

    # 3. Direct signal-api failure falls back to HA notify.signal without relative paths.
    ha_fetch_mode = "jpeg"
    fail_signal_post = True
    fb_action = NotifyAction(
        tag="perimeter-audio-ha-fallback",
        title="Backyard Audio Alert",
        message='Heard: "who is there"',
        priority="high",
        channels=("signal",),
        camera="backyard",
        snapshot_url="/api/camera_proxy/camera.backyard",
    )
    assert await notifier.dispatch(fb_action) is True
    assert len(ha_notify_calls) == 1
    assert ha_notify_calls[0][0] == "notify.secondary_alert"
    assert "/api/" not in ha_notify_calls[0][2]
    assert ha_notify_calls[0][2] == 'Backyard Audio Alert\nHeard: "who is there"'
    await notifier.aclose()


async def test_notifier_absolute_snapshot_fetch_does_not_leak_ha_auth(
    cfg: PerimeterConfig,
) -> None:
    import json

    fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    seen_auth_headers: list[str | None] = []
    sent_payloads: list[dict[str, object]] = []

    def transport_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/snap.png":
            seen_auth_headers.append(request.headers.get("authorization"))
            return httpx.Response(200, content=fake_png, headers={"content-type": "image/png"})
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(201, json={"timestamp": "2"})

    ha_client = HomeAssistantClient("http://192.0.2.10:8123", "secret-ha-token")
    notifier = PerimeterNotifier(
        ha_client,
        cfg.notifications,
        signal_api_url="http://192.0.2.30:8080",
        signal_number="+15555550100",
        signal_recipients=["group.test-id"],
        signal_transport=httpx.MockTransport(transport_handler),
    )
    action = NotifyAction(
        tag="perimeter-abs-snap",
        title="Driveway Alert",
        message="Motion detected",
        priority="high",
        channels=("signal",),
        camera="garage",
        snapshot_url="http://192.0.2.50/snap.png",
    )
    assert await notifier.dispatch(action) is True
    assert seen_auth_headers == [None]
    assert len(sent_payloads) == 1
    att = sent_payloads[0]["base64_attachments"]
    assert isinstance(att, list)
    assert str(att[0]).startswith("data:image/png;filename=snapshot.png;base64,")
    await notifier.aclose()
    await ha_client.aclose()


def test_review_empty_zones_fails_closed_and_end_ignored(cfg: PerimeterConfig) -> None:
    night_snap = _daytime_clear_snapshot(alarm_state="armed_night", quiet_hours="on")

    empty_zones_l1 = ReviewEvent(
        review_id="r-empty",
        camera="garage",
        event_type="new",
        threat_level=1,
        zones=(),
        event_id="e-empty",
    )
    assert evaluate_review(empty_zones_l1, night_snap, cfg).suppressed

    end_l1 = ReviewEvent(
        review_id="r-end1",
        camera="garage",
        event_type="end",
        threat_level=1,
        zones=("driveway",),
        event_id="e-end1",
    )
    assert evaluate_review(end_l1, night_snap, cfg).suppressed

    end_l2 = ReviewEvent(
        review_id="r-end2",
        camera="garage",
        event_type="end",
        threat_level=2,
        zones=("driveway",),
        event_id="e-end2",
    )
    assert evaluate_review(end_l2, night_snap, cfg).suppressed


def test_review_dedupe_allows_l1_to_l2_escalation() -> None:
    dedupe = BoundedTtlDedupe(ttl_seconds=60.0, max_entries=16)
    assert dedupe.seen_or_mark(("review", "rev-1", "1")) is False
    assert dedupe.seen_or_mark(("review", "rev-1", "1")) is True
    # Escalation from L1 -> L2 is not suppressed
    assert dedupe.seen_or_mark(("review", "rev-1", "2")) is False
    assert dedupe.seen_or_mark(("review", "rev-1", "2")) is True


async def test_ha_client_disconnect_clears_hydrated_and_states(cfg: PerimeterConfig) -> None:
    client = HomeAssistantClient(
        "http://192.0.2.10:8123",
        "dummy-token",
        watched_entities=cfg.house.watched_entities(),
    )
    client._connected = True
    await client.handle_ws_message(
        {
            "id": 1,
            "type": "result",
            "success": True,
            "result": [
                {"entity_id": cfg.house.alarm_entity, "state": "disarmed"},
                {"entity_id": cfg.house.toggles.garage_voice_enabled, "state": "on"},
            ],
        },
        states_req_id=1,
    )
    assert client.hydrated is True
    assert client.get_state(cfg.house.alarm_entity) == "disarmed"

    client._mark_disconnected()
    assert client.connected is False
    assert client.hydrated is False
    assert client.get_state(cfg.house.alarm_entity) is None
    assert client.store.states == {}


async def test_supervisor_audio_anomaly_off_state_suppresses_mqtt_publish(
    cfg: PerimeterConfig,
) -> None:
    published: list[tuple[str, str]] = []
    supervisor = PerimeterSupervisor(Settings(ha_url="", mqtt_host=""), cfg)
    supervisor.audio_publisher._publish = lambda topic, payload, **_kw: published.append(
        (topic, payload)
    )

    # Toggles OFF (default empty store) -> zero MQTT publishes, zero anomaly count
    event = AudioAnomalyEvent(
        camera="backyard",
        transcript="check that gate",
        duration_ms=1400,
        vad_peak=0.91,
        timestamp_iso="2026-12-30T02:14:00+00:00",
    )
    await supervisor._on_audio_anomaly(event)
    assert published == []
    assert supervisor.metrics.audio_anomalies == 0
    assert supervisor.metrics.actions_suppressed == 1
    await supervisor.voice_client.aclose()
    await supervisor.stt_client.aclose()
    await supervisor.ha_client.aclose()


async def test_supervisor_review_dedupe_and_escalation(cfg: PerimeterConfig) -> None:
    supervisor = PerimeterSupervisor(Settings(ha_url="", mqtt_host=""), cfg)
    executed: list[tuple[object, ...]] = []

    async def fake_execute(
        actions: tuple[object, ...], keys: list[tuple[str, ...] | None]
    ) -> list[tuple[str, ...]]:
        executed.append(actions)
        return [k for k in keys if k is not None]

    supervisor._execute_actions_split = fake_execute  # type: ignore[method-assign]
    supervisor.ha_client.store.update(cfg.house.alarm_entity, "armed_night")
    supervisor.ha_client.store.update(cfg.house.quiet_hours_entity, "on")
    supervisor.ha_client.store.update(cfg.house.toggles.notifications_enabled, "on")

    rev_l1 = ReviewEvent(
        review_id="rev-esc",
        camera="garage",
        event_type="new",
        threat_level=1,
        zones=("driveway",),
        event_id="ev-esc",
    )
    await supervisor._on_review(rev_l1)
    await supervisor._on_review(rev_l1)  # duplicate L1 suppressed
    assert len(executed) == 1

    rev_l2 = ReviewEvent(
        review_id="rev-esc",
        camera="garage",
        event_type="update",
        threat_level=2,
        zones=("driveway",),
        event_id="ev-esc",
    )
    await supervisor._on_review(rev_l2)  # L1 -> L2 allowed
    assert len(executed) == 2

    await supervisor.voice_client.aclose()
    await supervisor.stt_client.aclose()
    await supervisor.ha_client.aclose()


async def test_execute_actions_revalidates_toggles_and_hydration_before_writes(
    cfg: PerimeterConfig,
) -> None:
    ha_calls: list[str] = []
    voice_calls: list[str] = []

    def ha_handler(request: httpx.Request) -> httpx.Response:
        ha_calls.append(f"{request.method} {request.url.path}")
        return httpx.Response(200, json=[])

    def voice_handler(request: httpx.Request) -> httpx.Response:
        voice_calls.append(f"{request.method} {request.url.path}")
        return httpx.Response(200, json={"ok": True, "active_session_id": "sess-99"})

    supervisor = PerimeterSupervisor(Settings(ha_url="", mqtt_host=""), cfg)
    supervisor.ha_client = HomeAssistantClient(
        "http://192.0.2.10:8123",
        "test-token",
        watched_entities=cfg.house.watched_entities(),
        transport=httpx.MockTransport(ha_handler),
    )
    supervisor.notifier = PerimeterNotifier(supervisor.ha_client, cfg.notifications)
    supervisor.voice_client = VoiceAgentClient(
        "http://127.0.0.1:8189",
        token="test-token",
        transport=httpx.MockTransport(voice_handler),
    )
    supervisor.context_sync = ContextSync(supervisor.voice_client, cfg)

    actions = (
        NotifyAction(
            tag="t1",
            title="Alert",
            message="Test",
            priority="high",
            channels=("mobile",),
            camera="garage",
        ),
        LightAction(entity_ids=("light.exterior_driveway",)),
        AnnounceAction(zone_id="front_yard", mode="verbatim", text="Hi"),
        AnnounceAction(
            zone_id="front_yard",
            mode="verbatim",
            text="Delivery",
            required_toggle="delivery_announce_enabled",
        ),
        SetContextAction(key="driveway_arrival", note="car entered"),
        StartVoiceSessionAction(
            zone_id="garage",
            event_id="ev-1",
            trigger_reason="driveway_person_dwell",
        ),
    )

    # 1. Hydrated=False even with store populated -> ZERO writes
    t = cfg.house.toggles
    for ent in (
        t.notifications_enabled,
        t.lighting_enabled,
        t.front_yard_announce_enabled,
        t.delivery_announce_enabled,
        t.garage_voice_enabled,
    ):
        supervisor.ha_client.store.update(ent, "on")
    supervisor.ha_client._hydrated = False
    await supervisor._execute_actions_split(actions, [None] * len(actions))
    assert ha_calls == []
    assert voice_calls == []
    assert supervisor.metrics.actions_suppressed == len(actions)

    # 2. Hydrated=True, toggles flipped OFF mid-flight -> ZERO writes
    supervisor.ha_client._hydrated = True
    for ent in (
        t.notifications_enabled,
        t.lighting_enabled,
        t.front_yard_announce_enabled,
        t.delivery_announce_enabled,
        t.garage_voice_enabled,
    ):
        supervisor.ha_client.store.update(ent, "off")
    await supervisor._execute_actions_split(actions, [None] * len(actions))
    assert ha_calls == []
    assert voice_calls == []
    assert supervisor.metrics.actions_suppressed == len(actions) * 2

    # 3. StopVoiceSessionAction safety teardown still executes even when toggles are OFF
    supervisor._active_session_id = "sess-99"
    supervisor._active_voice_zone = "garage"
    await supervisor._execute_actions_split(
        (StopVoiceSessionAction(session_id="sess-99", reason="garage_door_opened"),),
        [None],
    )
    assert voice_calls == ["DELETE /v1/sessions/sess-99"]
    assert supervisor._active_session_id is None

    await supervisor.voice_client.aclose()
    await supervisor.stt_client.aclose()
    await supervisor.ha_client.aclose()


async def test_ha_state_queue_overflow_retains_newest_and_coalesces(
    cfg: PerimeterConfig,
) -> None:
    received: list[tuple[str, str | None, str | None]] = []

    async def on_change(entity_id: str, old: str | None, new: str | None) -> None:
        received.append((entity_id, old, new))

    client = HomeAssistantClient(
        "http://192.0.2.10:8123",
        "dummy-token",
        watched_entities=[
            "sensor.a",
            "sensor.b",
            cfg.house.garage_door_entity,
            cfg.house.toggles.garage_voice_enabled,
        ],
        on_state_change=on_change,
        dispatch_queue_size=2,
    )

    # Enqueue 4 distinct entities while worker is not running -> queue holds 2 newest!
    for entity_id, state in (
        ("sensor.a", "1"),
        ("sensor.b", "2"),
        (cfg.house.garage_door_entity, "opening"),
        (cfg.house.garage_door_entity, "open"),  # coalesced into existing garage_door entry
        (cfg.house.toggles.garage_voice_enabled, "off"),
    ):
        await client.handle_ws_message(
            {
                "type": "event",
                "event": {
                    "event_type": "state_changed",
                    "data": {
                        "entity_id": entity_id,
                        "new_state": {"state": state},
                    },
                },
            }
        )

    assert client.dispatch_dropped == 2  # sensor.a and sensor.b evicted (oldest)
    stop_event = asyncio.Event()
    worker = asyncio.create_task(client._run_dispatch_worker(stop_event))
    await asyncio.sleep(0.05)
    stop_event.set()
    await asyncio.wait_for(worker, timeout=2.0)

    assert received == [
        (cfg.house.garage_door_entity, None, "open"),
        (cfg.house.toggles.garage_voice_enabled, None, "off"),
    ]
    await client.aclose()


async def test_readyz_requires_both_ha_connected_and_hydrated(cfg: PerimeterConfig) -> None:
    app = create_app(
        settings=Settings(ha_url="http://192.0.2.10:8123", mqtt_host="192.0.2.20"),
        config=cfg,
    )
    supervisor: PerimeterSupervisor = app.state.supervisor
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Connected=True, Hydrated=False -> 503
        supervisor.ha_client._connected = True
        supervisor.ha_client._hydrated = False
        supervisor.mqtt._connected = True
        resp = await client.get("/readyz")
        assert resp.status_code == 503
        assert resp.json()["ok"] is False
        assert resp.json()["ha_connected"] is True
        assert resp.json()["ha_hydrated"] is False

        # Connected=True, Hydrated=True, MQTT=True -> 200
        supervisor.ha_client._hydrated = True
        resp_ok = await client.get("/readyz")
        assert resp_ok.status_code == 200
        assert resp_ok.json()["ok"] is True

    await supervisor.voice_client.aclose()
    await supervisor.stt_client.aclose()
    await supervisor.ha_client.aclose()


async def test_context_sync_logs_redact_license_plate(
    cfg: PerimeterConfig,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": True, "detail": "ok"})

    voice = VoiceAgentClient(
        "http://127.0.0.1:8189",
        token="test-token",
        transport=httpx.MockTransport(handler),
    )
    sync = ContextSync(voice, cfg)
    raw_plate = "7XYZ999"
    with caplog.at_level(logging.INFO, logger="home_perimeter_agent.triage.context_sync"):
        await sync.push_driveway_arrival(f"car entered driveway plate={raw_plate}")

    logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert raw_plate not in logs
    assert "plate_present=True" in logs
    await voice.aclose()


def test_default_config_path_aligned_and_missing_raises(tmp_path: Path) -> None:
    assert Settings(_env_file=None).perimeter_config_path == Path("config/perimeter.yaml")  # type: ignore[call-arg]
    with pytest.raises(FileNotFoundError, match="PERIMETER_CONFIG_PATH"):
        load_perimeter_config(tmp_path / "missing.yaml")


def _always_on_backyard_cfg(cfg: PerimeterConfig) -> PerimeterConfig:
    cam = cfg.cameras["backyard"]
    updated_cam = cam.model_copy(
        update={
            "exterior_light_entity": cam.exterior_light_entity or "light.exterior_backyard",
            "audio": cam.audio.model_copy(update={"enabled": True, "always_on": True}),
        }
    )
    return cfg.model_copy(update={"cameras": {**cfg.cameras, "backyard": updated_cam}})


@pytest.mark.parametrize(
    ("alarm_state", "quiet_hours"),
    [
        ("disarmed", "off"),
        ("disarmed", None),
        ("disarmed", "unknown"),
        ("disarmed", "unavailable"),
    ],
)
def test_always_on_audio_anomaly_suppresses_notify_and_lights_outside_secure_or_quiet(
    cfg: PerimeterConfig, alarm_state: str, quiet_hours: str | None
) -> None:
    test_cfg = _always_on_backyard_cfg(cfg)
    snap = _daytime_clear_snapshot(alarm_state=alarm_state, quiet_hours=quiet_hours)
    event = AudioAnomalyEvent(
        camera="backyard",
        transcript="check the side gate",
        duration_ms=1400,
        vad_peak=0.9,
        timestamp_iso="2026-12-30T16:00:00+00:00",
    )
    decision = evaluate_audio_anomaly(event, snap, test_cfg)
    assert decision.suppressed is True
    assert decision.reason == "audio_notify_outside_secure_or_quiet"
    assert decision.actions == ()


def test_always_on_audio_anomaly_notifies_when_armed_even_outside_quiet_hours(
    cfg: PerimeterConfig,
) -> None:
    test_cfg = _always_on_backyard_cfg(cfg)
    snap = _daytime_clear_snapshot(alarm_state="armed_away", quiet_hours="off")
    event = AudioAnomalyEvent(
        camera="backyard",
        transcript="check the side gate",
        duration_ms=1400,
        vad_peak=0.9,
        timestamp_iso="2026-12-30T16:00:00+00:00",
    )
    decision = evaluate_audio_anomaly(event, snap, test_cfg)
    notifs = [a for a in decision.actions if isinstance(a, NotifyAction)]
    assert len(notifs) == 1
    assert notifs[0].title == "Backyard Audio Alert"
    assert notifs[0].message == 'Heard: "check the side gate"'
    assert not any(isinstance(a, LightAction) for a in decision.actions)


def test_always_on_audio_anomaly_triggers_notify_and_light_during_quiet_hours(
    cfg: PerimeterConfig,
) -> None:
    test_cfg = _always_on_backyard_cfg(cfg)
    snap = _daytime_clear_snapshot(alarm_state="disarmed", quiet_hours="on")
    event = AudioAnomalyEvent(
        camera="backyard",
        transcript="check the side gate",
        duration_ms=1400,
        vad_peak=0.9,
        timestamp_iso="2026-12-30T03:00:00+00:00",
    )
    decision = evaluate_audio_anomaly(event, snap, test_cfg)
    notifs = [a for a in decision.actions if isinstance(a, NotifyAction)]
    assert len(notifs) == 1
    assert notifs[0].title == "Backyard Audio Alert"
    assert notifs[0].message == 'Heard: "check the side gate"'
    assert any(isinstance(a, LightAction) for a in decision.actions)


async def test_supervisor_always_on_daytime_audio_publishes_mqtt_but_suppresses_notify(
    cfg: PerimeterConfig,
) -> None:
    test_cfg = _always_on_backyard_cfg(cfg)
    published: list[tuple[str, str]] = []
    notified: list[NotifyAction] = []
    supervisor = PerimeterSupervisor(Settings(_env_file=None, ha_url="", mqtt_host=""), test_cfg)  # type: ignore[call-arg]
    supervisor.audio_publisher._publish = lambda topic, payload, **_kw: published.append(
        (topic, payload)
    )

    async def fake_duplex() -> bool:
        return False

    async def fake_notify(action: NotifyAction) -> bool:
        notified.append(action)
        return True

    supervisor.voice_client.is_duplex_active = fake_duplex  # type: ignore[method-assign]
    supervisor.action_sink.notify = fake_notify  # type: ignore[method-assign]
    supervisor.ha_client._hydrated = True
    supervisor.ha_client.store.update(test_cfg.house.alarm_entity, "disarmed")
    supervisor.ha_client.store.update(test_cfg.house.quiet_hours_entity, "off")
    supervisor.ha_client.store.update(test_cfg.house.toggles.audio_sentinel_enabled, "on")
    supervisor.ha_client.store.update(test_cfg.house.toggles.notifications_enabled, "on")
    supervisor.ha_client.store.update(test_cfg.house.toggles.lighting_enabled, "on")

    event = AudioAnomalyEvent(
        camera="backyard",
        transcript="check that gate",
        duration_ms=2016,
        vad_peak=0.91,
        timestamp_iso="2026-12-30T16:00:00+00:00",
        speech_ms=640,
    )
    await supervisor._on_audio_anomaly(event)
    import json

    audio_msgs = [
        json.loads(payload) for topic, payload in published if topic == "perimeter/audio/backyard"
    ]
    assert len(audio_msgs) == 1
    assert audio_msgs[0]["speech_ms"] == 640
    assert audio_msgs[0]["transcript"] == "check that gate"
    assert notified == []
    assert supervisor.metrics.audio_anomalies == 1
    assert (
        supervisor.metrics.actions_suppressed_by_reason.get("audio_notify_outside_secure_or_quiet")
        == 1
    )
    await supervisor.stop()


def test_daytime_audio_anomaly_with_notify_off_suppresses_without_lighting(
    cfg: PerimeterConfig,
) -> None:
    test_cfg = _always_on_backyard_cfg(cfg)
    toggles = PolicyToggles(
        notifications_enabled="off",
        garage_voice_enabled="on",
        front_yard_announce_enabled="on",
        delivery_announce_enabled="on",
        lighting_enabled="on",
        audio_sentinel_enabled="on",
    )
    snap = _daytime_clear_snapshot(alarm_state="disarmed", quiet_hours="off", toggles=toggles)
    event = AudioAnomalyEvent(
        camera="backyard",
        transcript="check the side gate",
        duration_ms=1400,
        vad_peak=0.9,
        timestamp_iso="2026-12-30T16:00:00+00:00",
    )
    decision = evaluate_audio_anomaly(event, snap, test_cfg)
    assert decision.actions == ()
    assert decision.suppressed is True
    assert decision.reason == "audio_notify_outside_secure_or_quiet"

    quiet_off_toggles = PolicyToggles(
        notifications_enabled="off",
        garage_voice_enabled="on",
        front_yard_announce_enabled="on",
        delivery_announce_enabled="on",
        lighting_enabled="off",
        audio_sentinel_enabled="on",
    )
    quiet_snap = _daytime_clear_snapshot(
        alarm_state="disarmed", quiet_hours="on", toggles=quiet_off_toggles
    )
    quiet_decision = evaluate_audio_anomaly(event, quiet_snap, test_cfg)
    assert quiet_decision.actions == ()
    assert quiet_decision.suppressed is True
    assert quiet_decision.reason == "audio_downstream_toggles_off"


def test_empty_private_zones_fails_closed_unless_allow_whole_frame(
    cfg: PerimeterConfig,
) -> None:
    night_snap = _daytime_clear_snapshot(alarm_state="armed_night", quiet_hours="on")
    closed_cam = cfg.cameras["alley"].model_copy(
        update={"private_zones": [], "allow_whole_frame": False}
    )
    closed_cfg = cfg.model_copy(update={"cameras": {**cfg.cameras, "alley": closed_cam}})

    person = PersonEvent(
        event_id="ev-closed-p",
        camera="alley",
        event_type="new",
        label="person",
        zones=(),
        dwell_seconds=5.0,
    )
    p_dec = evaluate_person_event(person, night_snap, closed_cfg)
    assert p_dec.suppressed is True
    assert p_dec.reason == "outside_private_zones"
    assert p_dec.actions == ()

    review = ReviewEvent(
        review_id="rev-closed-l2",
        camera="alley",
        event_type="new",
        threat_level=2,
        zones=(),
        event_id="ev-closed-p",
    )
    r_dec = evaluate_review(review, night_snap, closed_cfg)
    assert r_dec.suppressed is True
    assert r_dec.reason == "outside_private_zones"
    assert r_dec.actions == ()

    # Opt-in allow_whole_frame=True matches empty private_zones
    open_cam = closed_cam.model_copy(update={"allow_whole_frame": True})
    open_cfg = cfg.model_copy(update={"cameras": {**cfg.cameras, "alley": open_cam}})
    assert not evaluate_person_event(person, night_snap, open_cfg).suppressed
    assert not evaluate_review(review, night_snap, open_cfg).suppressed


def test_triage_disabled_camera_suppresses_person_and_review(
    cfg: PerimeterConfig,
) -> None:
    night_snap = _daytime_clear_snapshot(alarm_state="armed_night", quiet_hours="on")
    disabled_cam = cfg.cameras["garage"].model_copy(
        update={
            "triage_enabled": False,
            "allow_whole_frame": True,
            "private_zones": ["driveway"],
        }
    )
    disabled_cfg = cfg.model_copy(update={"cameras": {**cfg.cameras, "garage": disabled_cam}})

    person = PersonEvent(
        event_id="ev-dis-p",
        camera="garage",
        event_type="new",
        label="person",
        zones=("driveway",),
        dwell_seconds=10.0,
    )
    p_dec = evaluate_person_event(person, night_snap, disabled_cfg)
    assert p_dec.suppressed is True
    assert p_dec.reason == "triage_disabled"
    assert p_dec.actions == ()

    review = ReviewEvent(
        review_id="rev-dis-l2",
        camera="garage",
        event_type="new",
        threat_level=2,
        zones=("driveway",),
        event_id="ev-dis-p",
    )
    r_dec = evaluate_review(review, night_snap, disabled_cfg)
    assert r_dec.suppressed is True
    assert r_dec.reason == "triage_disabled"
    assert r_dec.actions == ()


async def test_night_deterrence_respects_min_deterrence_dwell_seconds(
    cfg: PerimeterConfig,
) -> None:
    cam = cfg.cameras["front_yard"].model_copy(update={"min_deterrence_dwell_seconds": 2.0})
    dwell_cfg = cfg.model_copy(update={"cameras": {**cfg.cameras, "front_yard": cam}})
    night_snap = _daytime_clear_snapshot(alarm_state="armed_night", quiet_hours="on")

    short_ev = PersonEvent(
        event_id="ev-dwell",
        camera="front_yard",
        event_type="new",
        label="person",
        zones=("front_yard",),
        dwell_seconds=0.5,
    )
    dec_short = evaluate_person_event(short_ev, night_snap, dwell_cfg)
    assert not any(isinstance(a, AnnounceAction) for a in dec_short.actions)
    assert any(isinstance(a, NotifyAction) for a in dec_short.actions)
    assert any(isinstance(a, LightAction) for a in dec_short.actions)

    long_ev = PersonEvent(
        event_id="ev-dwell",
        camera="front_yard",
        event_type="update",
        label="person",
        zones=("front_yard",),
        dwell_seconds=2.5,
    )
    dec_long = evaluate_person_event(long_ev, night_snap, dwell_cfg)
    assert any(isinstance(a, AnnounceAction) for a in dec_long.actions)
    assert any(isinstance(a, NotifyAction) for a in dec_long.actions)
    assert any(isinstance(a, LightAction) for a in dec_long.actions)

    # Supervisor sequence: new (0.5s) -> notify + light once; update (2.5s) -> announce once
    sup = PerimeterSupervisor(Settings(_env_file=None, ha_url="", mqtt_host=""), dwell_cfg)  # type: ignore[call-arg]
    executed: list[str] = []

    async def fake_exec(
        actions: tuple[object, ...], keys: list[tuple[str, ...] | None]
    ) -> list[tuple[str, ...]]:
        executed.extend(type(a).__name__ for a in actions)
        return [k for k in keys if k is not None]

    sup._execute_actions_split = fake_exec  # type: ignore[method-assign]
    sup.ha_client.store.update(dwell_cfg.house.alarm_entity, "armed_night")
    sup.ha_client.store.update(dwell_cfg.house.quiet_hours_entity, "on")
    for ent in (
        dwell_cfg.house.toggles.notifications_enabled,
        dwell_cfg.house.toggles.lighting_enabled,
        dwell_cfg.house.toggles.front_yard_announce_enabled,
    ):
        sup.ha_client.store.update(ent, "on")

    await sup._on_person_event(short_ev)
    assert executed == ["LightAction", "NotifyAction"]
    await sup._on_person_event(long_ev)
    assert executed == ["LightAction", "NotifyAction", "AnnounceAction"]

    await sup.stop()


async def test_custom_announce_toggle_and_non_garage_duplex_door_stop(
    cfg: PerimeterConfig,
) -> None:
    carport_cam = cfg.cameras["garage"].model_copy(
        update={
            "voice_zone": "carport",
            "announce_toggle": "garage_voice_enabled",
            "duplex_allowed": True,
            "stop_on_garage_door_open": True,
        }
    )
    front_door_duplex = cfg.cameras["front_doorbell"].model_copy(
        update={
            "voice_zone": "front_door",
            "duplex_allowed": True,
        }
    )
    custom_cfg = cfg.model_copy(
        update={
            "cameras": {
                **cfg.cameras,
                "carport_cam": carport_cam,
                "front_doorbell": front_door_duplex,
            }
        }
    )
    assert custom_cfg.zone_toggle_key("carport") == "garage_voice_enabled"
    assert "carport" in custom_cfg.duplex_voice_zones()
    assert "front_door" not in custom_cfg.duplex_voice_zones()

    # With garage_voice_enabled OFF and front_yard_announce_enabled ON, carport must NOT announce
    toggles = PolicyToggles(
        notifications_enabled="off",
        garage_voice_enabled="off",
        front_yard_announce_enabled="on",
        delivery_announce_enabled="off",
        lighting_enabled="off",
        audio_sentinel_enabled="off",
    )
    night_snap = _daytime_clear_snapshot(
        alarm_state="armed_night", quiet_hours="on", toggles=toggles
    )
    ev = PersonEvent(
        event_id="ev-cp",
        camera="carport_cam",
        event_type="new",
        label="person",
        zones=("driveway",),
    )
    assert not any(
        isinstance(a, AnnounceAction)
        for a in evaluate_person_event(ev, night_snap, custom_cfg).actions
    )

    # Opening garage door stops active duplex session on carport (stop_on_garage_door_open=True)
    # but does NOT stop unrelated front_door duplex session.
    sup = PerimeterSupervisor(Settings(_env_file=None, ha_url="", mqtt_host=""), custom_cfg)  # type: ignore[call-arg]
    stopped: list[str] = []

    async def fake_exec(actions: tuple[object, ...]) -> None:
        for a in actions:
            if isinstance(a, StopVoiceSessionAction):
                stopped.append(a.session_id)

    sup._execute_session_actions_locked = fake_exec  # type: ignore[method-assign]
    sup._active_session_id = "sess-front-door-1"
    sup._active_voice_zone = "front_door"
    sup.ha_client.store.update(custom_cfg.house.garage_door_entity, "open")
    await sup._on_ha_state_change(custom_cfg.house.garage_door_entity, "closed", "open")
    assert stopped == []

    sup._active_session_id = "sess-carport-1"
    sup._active_voice_zone = "carport"
    await sup._on_ha_state_change(custom_cfg.house.garage_door_entity, "closed", "open")
    assert stopped == ["sess-carport-1"]

    await sup.stop()
