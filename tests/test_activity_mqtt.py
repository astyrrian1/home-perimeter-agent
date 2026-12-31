from __future__ import annotations

import asyncio
import json
from typing import Any

from home_perimeter_agent.activity_mqtt import PerimeterActivityMqttPublisher
from home_perimeter_agent.audio_sentinel.stt_client import TranscriptionResult
from home_perimeter_agent.main import PerimeterSupervisor
from home_perimeter_agent.settings import (
    ActivityMqttConfig,
    CameraAudioConfig,
    CameraConfig,
    LprVlmConfig,
    PerimeterConfig,
    Settings,
)
from home_perimeter_agent.triage.lpr_vlm import LprInspection, LprVlmResult
from home_perimeter_agent.triage.policy import (
    AudioAnomalyEvent,
    LightAction,
    NotifyAction,
    PersonEvent,
    ReviewEvent,
)


def _make_cfg(*, enabled: bool = True, cooldown: float = 30.0) -> PerimeterConfig:
    return PerimeterConfig(
        activity_mqtt=ActivityMqttConfig(
            enabled=enabled,
            topic_prefix="perimeter/events",
            stt_filtered_cooldown_seconds=cooldown,
        ),
        recognized_residents=["ResidentOne"],
        lpr_vlm=LprVlmConfig(enabled=True, base_url="http://127.0.0.1:13324"),
        cameras={
            "driveway": CameraConfig(
                display_name="Driveway",
                private_zones=["driveway"],
                voice_zone="garage",
                exterior_light_entity="light.driveway",
                lpr_vlm_stream="driveway",
                audio=CameraAudioConfig(enabled=True, rtsp_url="rtsp://198.51.100.1/dw"),
            ),
        },
    )


def test_activity_mqtt_disabled_performs_zero_publishes() -> None:
    calls: list[tuple[str, str, bool, int]] = []

    def pub(topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> None:
        calls.append((topic, payload, retain, qos))

    publisher = PerimeterActivityMqttPublisher(pub, ActivityMqttConfig(enabled=False))
    assert (
        publisher.publish_event(
            "action", "executed", camera="driveway", data={"action_type": "NotifyAction"}
        )
        is False
    )
    assert calls == []


def test_activity_mqtt_envelope_qos_latest_and_secret_scrubbing() -> None:
    calls: list[tuple[str, str, bool, int]] = []

    def pub(topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> None:
        calls.append((topic, payload, retain, qos))

    fake_tok = "tok_" + "0123456789abcdef012345"
    publisher = PerimeterActivityMqttPublisher(
        pub, ActivityMqttConfig(enabled=True, topic_prefix="perimeter/events/")
    )
    ok = publisher.publish_event(
        "action",
        "failed",
        camera="driveway",
        severity="error",
        data={
            "action_type": "NotifyAction",
            "api_token": "strip-me",
            "secret_key": "strip-me",
            "password": "strip-me",
            "authorization": "strip-me",
            "api_key": "strip-me",
            "apikey": "strip-me",
            "crop_jpeg": "strip-me",
            "audio_pcm": "strip-me",
            "audio_bytes": b"\x00\x01",
            "raw_audio": bytearray(b"abc"),
            "image_bytes": memoryview(b"xyz"),
            "cookie": "strip-me",
            "credential": "strip-me",
            "private_key": "strip-me",
            "token_count": 12,
            "auth_latency_ms": 42.5,
            "auth_timeout_seconds": 10.0,
            "error": (
                f"GET rtsp://admin:hunter2@198.51.100.2/live failed with "
                f"Bearer {fake_tok}"
            ),
            "nan_value": float("nan"),
            "inf_value": float("inf"),
            "nested": {
                "api_secret": "gone",
                "blob": b"drop",
                "keep": "yes",
                "items": ["ok", b"drop", {"password": "gone", "msg": "rtsp://u:p@198.51.100.3/a"}],
            },
        },
    )
    assert ok is True
    assert len(calls) == 2

    event_topic, event_payload, event_retain, event_qos = calls[0]
    latest_topic, latest_payload, latest_retain, latest_qos = calls[1]
    assert event_topic == "perimeter/events/action/failed"
    assert event_retain is False
    assert event_qos == 1
    assert latest_topic == "perimeter/events/latest"
    assert latest_retain is True
    assert latest_qos == 0
    assert latest_payload == event_payload

    env = json.loads(event_payload)
    assert env["schema_version"] == 1
    assert env["source"] == "home_perimeter_agent"
    assert env["category"] == "action"
    assert env["event_type"] == "failed"
    assert env["camera"] == "driveway"
    assert env["severity"] == "error"
    assert env["ts_utc"]

    data = env["data"]
    assert data["action_type"] == "NotifyAction"
    # Safe metric suffixes preserved
    assert data["token_count"] == 12
    assert data["auth_latency_ms"] == 42.5
    assert data["auth_timeout_seconds"] == 10.0
    # Sensitive keys & binary blobs removed
    for forbidden in (
        "api_token",
        "secret_key",
        "password",
        "authorization",
        "api_key",
        "apikey",
        "crop_jpeg",
        "audio_pcm",
        "audio_bytes",
        "raw_audio",
        "image_bytes",
        "cookie",
        "credential",
        "private_key",
    ):
        assert forbidden not in data
    assert "hunter2" not in data["error"]
    assert fake_tok not in data["error"]
    assert "[REDACTED]" in data["error"]
    assert data["nan_value"] is None
    assert data["inf_value"] is None
    assert data["nested"]["keep"] == "yes"
    assert "api_secret" not in data["nested"]
    assert "blob" not in data["nested"]
    assert data["nested"]["items"] == [
        "ok",
        {"msg": "rtsp://[REDACTED]@198.51.100.3/a"},
    ]


def test_activity_mqtt_qos_routing_and_stt_filtered_rate_limit() -> None:
    calls: list[tuple[str, str, bool, int]] = []
    now = 100.0

    def clock() -> float:
        return now

    def pub(topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> None:
        calls.append((topic, payload, retain, qos))

    publisher = PerimeterActivityMqttPublisher(
        pub,
        ActivityMqttConfig(enabled=True, stt_filtered_cooldown_seconds=30.0),
        clock=clock,
    )

    assert publisher.publish_event("lpr", "inspected", camera="cam1", data={"plate_present": False})
    assert calls[-2][3] == 0  # lpr/inspected qos=0
    assert publisher.publish_event("lpr", "rescued", camera="cam1", data={"plate": "ABC1234"})
    assert calls[-2][3] == 1  # lpr/rescued qos=1
    assert publisher.publish_event("triage", "review_evaluated", camera="cam1", data={"suppressed": False})
    assert calls[-2][3] == 1  # non-suppressed triage qos=1
    assert publisher.publish_event("triage", "review_evaluated", camera="cam1", data={"suppressed": True})
    assert calls[-2][3] == 0  # suppressed triage qos=0
    assert publisher.publish_event("audio", "transcript", camera="cam1", data={"transcript": "hello world"})
    assert calls[-2][3] == 1
    assert publisher.publish_event("context", "house_state", data={"alarm_state": "armed_night"})
    assert calls[-2][3] == 1

    calls.clear()
    # First stt_filtered for cam1 allowed (qos=0), second within 30s suppressed, cam2 allowed independently
    assert publisher.publish_event("audio", "stt_filtered", camera="cam1", data={"reason": "nospeech_or_empty"}) is True
    assert calls[0][3] == 0
    now = 110.0
    assert publisher.publish_event("audio", "stt_filtered", camera="cam1", data={"reason": "nospeech_or_empty"}) is False
    assert publisher.publish_event("audio", "stt_filtered", camera="cam2", data={"reason": "below_min_words"}) is True
    now = 131.0
    assert publisher.publish_event("audio", "stt_filtered", camera="cam1", data={"reason": "below_min_words"}) is True
    assert len(calls) == 6  # 3 accepted events * (event topic + latest)


async def test_supervisor_activity_mqtt_wiring_end_to_end() -> None:
    cfg = _make_cfg(enabled=True, cooldown=30.0)
    sup = PerimeterSupervisor(Settings(_env_file=None, ha_url="", mqtt_host=""), cfg)  # type: ignore[call-arg]
    events: list[tuple[str, dict[str, Any], bool, int]] = []

    def capture(topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> None:
        events.append((topic, json.loads(payload), retain, qos))

    sup.activity_publisher._publish = capture
    sup.audio_publisher._publish = lambda *_a, **_kw: None
    sup.lpr_publisher._publish = lambda *_a, **_kw: None

    # Hydrate and enable toggles
    sup.ha_client._hydrated = True
    sup.ha_client.store.update(cfg.house.alarm_entity, "armed_night")
    sup.ha_client.store.update(cfg.house.quiet_hours_entity, "on")
    sup.ha_client.store.update(cfg.house.occupied_entity, "on")
    sup.ha_client.store.update(cfg.house.guest_mode_entity, "off")
    sup.ha_client.store.update(cfg.house.garage_door_entity, "closed")
    for ent in (
        cfg.house.toggles.notifications_enabled,
        cfg.house.toggles.lighting_enabled,
        cfg.house.toggles.audio_sentinel_enabled,
    ):
        sup.ha_client.store.update(ent, "on")

    # Avoid real HTTP calls
    async def noop_sync(*_a: Any, **_kw: Any) -> None:
        return None

    async def noop_duplex(*_a: Any, **_kw: Any) -> bool:
        return False

    async def ok_notify(_a: Any) -> bool:
        return True

    async def fail_lights(_a: Any) -> None:
        raise RuntimeError("light boom")

    sup.context_sync.sync_house_state = noop_sync  # type: ignore[method-assign]
    sup.voice_client.is_duplex_active = noop_duplex  # type: ignore[method-assign]
    sup.action_sink.notify = ok_notify  # type: ignore[method-assign]
    sup.action_sink.trigger_lights = fail_lights  # type: ignore[method-assign]

    # 1. context/house_state on hydration and state change
    await sup._on_ha_hydrated()
    await sup._on_ha_state_change(cfg.house.garage_door_entity, "closed", "open")
    sup.ha_client.store.update(cfg.house.garage_door_entity, "closed")

    # 2. triage/object_evaluated + context/arrival on resident arrival
    await sup._on_person_event(
        PersonEvent(
            event_id="ev-res",
            camera="driveway",
            event_type="new",
            label="person",
            zones=("driveway",),
            recognized_face="ResidentOne",
        )
    )

    # 3. triage/object_evaluated + action/executed + action/failed
    await sup._on_person_event(
        PersonEvent(
            event_id="ev-p1",
            camera="driveway",
            event_type="new",
            label="person",
            zones=("driveway",),
        )
    )

    # 4. action/suppressed when unhydrated
    sup.ha_client._hydrated = False
    await sup._execute_single_action_unlocked(
        NotifyAction(
            tag="t-sup",
            title="Test",
            message="Msg",
            priority="high",
            channels=("mobile",),
            camera="driveway",
        )
    )
    sup.ha_client._hydrated = True

    # 5. triage/review_evaluated
    await sup._on_review(
        ReviewEvent(
            review_id="rev-1",
            camera="driveway",
            event_type="new",
            threat_level=2,
            zones=("driveway",),
            event_id="ev-p1",
        )
    )

    # 6. audio/transcript + audio/stt_filtered (empty_audio ignored)
    await sup._on_audio_anomaly(
        AudioAnomalyEvent(
            camera="driveway",
            transcript="who is at the door",
            duration_ms=1200,
            vad_peak=0.87,
            timestamp_iso="2026-12-31T01:00:00+00:00",
        )
    )
    stt_cb = sup._make_stt_result_handler("driveway")
    stt_cb(TranscriptionResult(False, "", "", (), 0.0, "empty_audio"))
    stt_cb(TranscriptionResult(False, "", "<|nospeech|>", (), 12.0, "nospeech_or_empty"))
    stt_cb(TranscriptionResult(False, "hi", "hi", ("hi",), 15.0, "below_min_words"))  # rate-limited

    # 7. lpr/inspected (plate_present=False AND True) + lpr/rescued
    async def fake_read_none(**kwargs: Any) -> None:
        kwargs["on_inspection"](
            LprInspection(
                camera="driveway",
                event_id="car-none",
                source="go2rtc",
                latency_ms=40.0,
                crop_size=(320, 180),
                plate_present=False,
                confidence=None,
            )
        )

    async def fake_read_plate(**kwargs: Any) -> LprVlmResult:
        kwargs["on_inspection"](
            LprInspection(
                camera="driveway",
                event_id="car-ok",
                source="go2rtc",
                latency_ms=55.0,
                crop_size=(320, 180),
                plate_present=True,
                confidence=0.92,
            )
        )
        return LprVlmResult(
            camera="driveway",
            event_id="car-ok",
            plate="ABC1234",
            confidence=0.92,
            latency_ms=55.0,
            crop_size=(320, 180),
            timestamp_iso="2026-12-31T01:01:00+00:00",
            source="go2rtc",
        )

    cam_cfg = cfg.cameras["driveway"]
    sup.lpr_vlm_client.read_plate = fake_read_none  # type: ignore[method-assign]
    await sup._run_lpr_vlm_second_pass(
        PersonEvent(event_id="car-none", camera="driveway", event_type="end", label="car"),
        cam_cfg,
    )
    sup.lpr_vlm_client.read_plate = fake_read_plate  # type: ignore[method-assign]
    await sup._run_lpr_vlm_second_pass(
        PersonEvent(event_id="car-ok", camera="driveway", event_type="end", label="car"),
        cam_cfg,
    )

    # Suppress unused import lint on LightAction
    assert LightAction is not None
    await asyncio.sleep(0)
    topics = [t for t, _, retain, _ in events if not retain]
    assert topics.count("perimeter/events/context/house_state") == 2
    assert "perimeter/events/context/arrival" in topics
    assert "perimeter/events/triage/object_evaluated" in topics
    assert "perimeter/events/triage/review_evaluated" in topics
    assert "perimeter/events/action/executed" in topics
    assert "perimeter/events/action/failed" in topics
    assert "perimeter/events/action/suppressed" in topics
    assert "perimeter/events/audio/transcript" in topics
    assert topics.count("perimeter/events/audio/stt_filtered") == 1
    assert topics.count("perimeter/events/lpr/inspected") == 2
    assert topics.count("perimeter/events/lpr/rescued") == 1

    inspected_payloads = [
        p["data"] for t, p, r, _ in events if not r and t == "perimeter/events/lpr/inspected"
    ]
    assert [d["plate_present"] for d in inspected_payloads] == [False, True]
    assert inspected_payloads[1]["confidence"] == 0.92
    assert all("crop_size" in d and "latency_ms" in d for d in inspected_payloads)

    latest_events = [t for t, _, retain, _ in events if retain]
    assert all(t == "perimeter/events/latest" for t in latest_events)
    # stt_filtered (severity=debug) must not overwrite retained latest.
    assert len(latest_events) == len(topics) - 1
    assert all(
        p["event_type"] != "stt_filtered" for _, p, retain, _ in events if retain
    )

    await sup.stop()


def test_activity_mqtt_query_secrets_username_creds_real_floats_debug_latest_and_failed_rate_limit() -> None:
    calls: list[tuple[str, str, bool, int]] = []
    fail_next = True
    now = 50.0

    def pub(topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> None:
        nonlocal fail_next
        if fail_next:
            fail_next = False
            raise RuntimeError("transient broker error")
        calls.append((topic, payload, retain, qos))

    publisher = PerimeterActivityMqttPublisher(
        pub,
        ActivityMqttConfig(enabled=True, stt_filtered_cooldown_seconds=30.0),
        clock=lambda: now,
    )

    # First stt_filtered fails to publish -> must NOT consume rate-limit slot.
    assert (
        publisher.publish_event(
            "audio",
            "stt_filtered",
            camera="cam1",
            severity="debug",
            data={"reason": "nospeech_or_empty"},
        )
        is False
    )
    assert calls == []

    # Immediate retry succeeds, and severity="debug" skips retained latest.
    assert (
        publisher.publish_event(
            "audio",
            "stt_filtered",
            camera="cam1",
            severity="debug",
            data={"reason": "nospeech_or_empty"},
        )
        is True
    )
    assert len(calls) == 1
    assert calls[0][0] == "perimeter/events/audio/stt_filtered"
    assert calls[0][2] is False

    # Now within cooldown -> suppressed.
    now = 60.0
    assert (
        publisher.publish_event(
            "audio",
            "stt_filtered",
            camera="cam1",
            severity="debug",
            data={"reason": "below_min_words"},
        )
        is False
    )

    # Query-string secrets, username-only URL creds, and non-Python Real/Integral numbers.
    import numpy as np

    secret_val = "s3cr3t" + "value99"
    key_val = "k999" + "apikey"
    user_only = "onlyusercred"
    assert (
        publisher.publish_event(
            "action",
            "failed",
            camera="cam1",
            severity="error",
            data={
                "error": (
                    f"GET https://{user_only}@example.com/snap.jpg"
                    f"?token={secret_val}&crop=1&api_key={key_val}&access_token={secret_val}"
                ),
                "np_float": np.float32(1.5),
                "np_nan": np.float64("nan"),
                "np_int": np.int64(7),
            },
        )
        is True
    )
    assert calls[-1][0] == "perimeter/events/latest"
    env = json.loads(calls[-2][1])
    err = env["data"]["error"]
    assert user_only not in err
    assert secret_val not in err
    assert key_val not in err
    assert "crop=1" in err
    assert "https://[REDACTED]@example.com/snap.jpg" in err
    assert env["data"]["np_float"] == 1.5
    assert env["data"]["np_nan"] is None
    assert env["data"]["np_int"] == 7
