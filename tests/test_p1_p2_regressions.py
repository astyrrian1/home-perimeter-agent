from __future__ import annotations

import asyncio
import io
import json
import math
import time
from typing import Any
from unittest.mock import MagicMock

import av
import httpx
import numpy as np
import pytest

from home_perimeter_agent.audio_sentinel.mqtt_publisher import AudioMqttPublisher
from home_perimeter_agent.audio_sentinel.stream_worker import CameraAudioStreamWorker
from home_perimeter_agent.audio_sentinel.stt_client import TranscriptionResult
from home_perimeter_agent.ha_client import HomeAssistantClient
from home_perimeter_agent.main import PerimeterSupervisor
from home_perimeter_agent.settings import (
    AudioSentinelConfig,
    CameraAudioConfig,
    CameraConfig,
    LprVlmConfig,
    NotificationsConfig,
    PerimeterConfig,
    Settings,
)
from home_perimeter_agent.triage.lpr_vlm import (
    LprMqttPublisher,
    LprVlmClient,
    _encode_mjpeg_crop,
    parse_vlm_plate_response,
)
from home_perimeter_agent.triage.mqtt_consumer import FrigateMqttConsumer
from home_perimeter_agent.triage.notifier import PerimeterNotifier
from home_perimeter_agent.triage.policy import (
    HouseSnapshot,
    NotifyAction,
    PersonEvent,
    ReviewEvent,
    evaluate_review,
)


def _make_plate_pattern_arr(width: int = 320, height: int = 240) -> np.ndarray:
    arr = np.full((height, width, 3), 235, dtype=np.uint8)
    for i in range(6):
        x0 = 30 + i * 44
        arr[70:170, x0 : x0 + 26] = (15, 25, 45)
        if i % 2 == 0:
            arr[105:135, x0 + 7 : x0 + 19] = (235, 235, 235)
    return arr


def _psnr(orig: np.ndarray, jpg: bytes) -> float:
    with av.open(io.BytesIO(jpg)) as c:
        dec = next(c.decode(video=0)).to_ndarray(format="rgb24")
    mse = float(np.mean((orig.astype(np.float64) - dec.astype(np.float64)) ** 2))
    return float("inf") if mse == 0.0 else 10.0 * math.log10((255.0**2) / mse)


def test_encode_mjpeg_crop_high_quality_vs_default() -> None:
    arr = _make_plate_pattern_arr()
    q2_jpg, size = _encode_mjpeg_crop(arr, max_width=640, max_height=480)
    assert size == (320, 240)
    assert q2_jpg.startswith(b"\xff\xd8\xff")
    assert q2_jpg.endswith(b"\xff\xd9")

    # Encode default quality for comparison
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mjpeg") as container:
        stream = container.add_stream("mjpeg", rate=1)
        stream.width = 320  # type: ignore[attr-defined]
        stream.height = 240  # type: ignore[attr-defined]
        stream.pix_fmt = "yuvj420p"  # type: ignore[attr-defined]
        vf = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="yuvj420p")
        for pkt in stream.encode(vf):  # type: ignore[attr-defined]
            container.mux(pkt)
        for pkt in stream.encode():  # type: ignore[attr-defined]
            container.mux(pkt)
    default_jpg = buf.getvalue()

    assert len(q2_jpg) > len(default_jpg)
    assert _psnr(arr, q2_jpg) > _psnr(arr, default_jpg)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('<think>inspecting bumper</think>{"plate": "ABC1234", "confidence": 0.91}', ("ABC1234", 0.91)),
        ('<think>truncated {"plate": "BAD1234", "confidence": 0.99}', None),
        ('```json\n{"plate": "XYZ987", "confidence": 0.85}\n```', ("XYZ987", 0.85)),
        ('The plate reads {"plate": "KLM8421", "confidence": 0.88} clearly.', ("KLM8421", 0.88)),
        ('{"plate": "ABC1234", "confidence": true}', None),
        ('{"plate": "ABC1234", "confidence": false}', None),
        ('{"plate": "ABC1234", "confidence": NaN}', None),
        ('{"plate": "ABC1234", "confidence": Infinity}', None),
        ('{"plate": "ABC1234", "confidence": -Infinity}', None),
    ],
)
def test_lpr_vlm_parse_think_fence_prose_and_nonfinite(
    raw: str, expected: tuple[str, float] | None
) -> None:
    assert (
        parse_vlm_plate_response(raw, plate_regex=r"^[A-Z0-9]{5,8}$", min_confidence=0.70)
        == expected
    )


async def test_lpr_vlm_license_plate_uses_zero_band_ratio_and_prelock_skips_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arr = _make_plate_pattern_arr()
    src_jpg, _ = _encode_mjpeg_crop(arr, max_width=640, max_height=480)
    captured_ratios: list[float] = []

    from home_perimeter_agent.triage import lpr_vlm as mod

    orig_crop = mod.crop_car_snapshot_for_lpr

    def spy_crop(data: bytes, **kwargs: Any) -> tuple[bytes, tuple[int, int]]:
        captured_ratios.append(float(kwargs["bumper_band_start_ratio"]))
        return orig_crop(data, **kwargs)

    monkeypatch.setattr(mod, "crop_car_snapshot_for_lpr", spy_crop)

    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        if "/snapshot.jpg" in request.url.path:
            return httpx.Response(200, content=src_jpg)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"plate": "ABC1234", "confidence": 0.9}'}}]},
        )

    cfg = LprVlmConfig(enabled=True, snapshot_source="ha_frigate_proxy", bumper_band_start_ratio=0.35)
    client = LprVlmClient(
        cfg,
        ha_base_url="http://192.0.2.10:8123",
        ha_token="tok",
        transport=httpx.MockTransport(handler),
    )
    res = await client.read_plate(
        camera="driveway",
        event_id="evt-lp",
        stream="driveway",
        label="license_plate",
        box=None,
    )
    assert res is not None
    assert res.plate == "ABC1234"
    assert captured_ratios == [0.0]

    # Pre-lock busy check skips snapshot HTTP fetch altogether
    http_calls = 0

    async def busy() -> bool:
        return True

    busy_client = LprVlmClient(
        cfg,
        ha_base_url="http://192.0.2.10:8123",
        ha_token="tok",
        doorbell_busy_check=busy,
        transport=httpx.MockTransport(handler),
    )
    assert (
        await busy_client.read_plate(
            camera="driveway",
            event_id="evt-busy",
            stream="driveway",
            label="car",
            box=None,
        )
        is None
    )
    assert http_calls == 0
    await client.aclose()
    await busy_client.aclose()


def test_discovery_distinct_device_ids_and_availability_topic() -> None:
    published: list[tuple[str, dict[str, Any]]] = []

    def pub(topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> None:
        assert retain is True
        assert qos == 1
        published.append((topic, json.loads(payload)))

    audio_pub = AudioMqttPublisher(pub, model_id="stt-test")
    lpr_pub = LprMqttPublisher(pub, model_id="vlm-test")
    audio_pub.publish_discovery("driveway", "Driveway")
    lpr_pub.publish_discovery("driveway", "Driveway")

    audio_doc = published[0][1]
    lpr_doc = published[1][1]
    assert "truncate(250" in audio_doc["value_template"]
    assert audio_doc["device"]["identifiers"] == ["home_perimeter_agent_audio_driveway"]
    assert lpr_doc["device"]["identifiers"] == ["home_perimeter_agent_lpr_driveway"]
    assert audio_doc["device"]["identifiers"] != lpr_doc["device"]["identifiers"]
    for doc in (audio_doc, lpr_doc):
        assert doc["availability_topic"] == "perimeter/status"
        assert doc["payload_available"] == "online"
        assert doc["payload_not_available"] == "offline"


def test_mqtt_consumer_lwt_online_and_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    call_order: list[str] = []
    publish_info = MagicMock()
    publish_info.wait_for_publish.side_effect = lambda timeout=None: call_order.append(
        f"wait_for_publish:{timeout}"
    )

    fake_client = MagicMock()
    fake_client.publish.return_value = publish_info
    fake_client.disconnect.side_effect = lambda: call_order.append("disconnect")
    monkeypatch.setattr(
        "home_perimeter_agent.triage.mqtt_consumer.mqtt.Client",
        lambda **_kw: fake_client,
    )
    consumer = FrigateMqttConsumer(host="192.0.2.20")
    loop = asyncio.new_event_loop()
    try:
        consumer.start(loop)
        fake_client.will_set.assert_called_once_with(
            "perimeter/status", payload="offline", qos=1, retain=True
        )
        consumer._handle_connect(fake_client, None, None, 0, None)
        fake_client.publish.assert_any_call("perimeter/status", "online", qos=1, retain=True)
        consumer.stop()
        fake_client.publish.assert_any_call("perimeter/status", "offline", qos=1, retain=True)
        publish_info.wait_for_publish.assert_called_once_with(timeout=1.0)
        assert call_order == ["wait_for_publish:1.0", "disconnect"]
    finally:
        loop.close()


async def test_notifier_post_success_dedupe_and_channel_isolation() -> None:
    calls: list[str] = []

    class FakeHa:
        def __init__(self, fail_mobile: int = 0, fail_signal: int = 0) -> None:
            self.fail_mobile = fail_mobile
            self.fail_signal = fail_signal

        async def send_notification(self, service: str, **_kw: Any) -> None:
            calls.append(service)
            if service == "notify.mobile" and self.fail_mobile > 0:
                self.fail_mobile -= 1
                raise RuntimeError("mobile down")
            if service == "notify.signal" and self.fail_signal > 0:
                self.fail_signal -= 1
                raise RuntimeError("signal down")

    cfg = NotificationsConfig(
        mobile_service="notify.mobile",
        signal_service="notify.signal",
        dedupe_window_seconds=120.0,
    )
    action = NotifyAction(
        tag="t-iso",
        title="Alert",
        message="Motion",
        priority="high",
        channels=("mobile", "signal"),
        camera="driveway",
    )

    # Both fail -> raises and does NOT mark dedupe; retry succeeds!
    ha = FakeHa(fail_mobile=1, fail_signal=1)
    notifier = PerimeterNotifier(ha, cfg)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="signal down"):
        await notifier.dispatch(action)
    assert await notifier.dispatch(action) is True
    assert calls == ["notify.mobile", "notify.signal", "notify.mobile", "notify.signal"]
    # Subsequent call within dedupe window is suppressed
    assert await notifier.dispatch(action) is False

    # Mobile fails, Signal still succeeds -> isolated, returns True, marks dedupe
    calls.clear()
    ha2 = FakeHa(fail_mobile=1, fail_signal=0)
    notifier2 = PerimeterNotifier(ha2, cfg)  # type: ignore[arg-type]
    assert await notifier2.dispatch(action) is True
    assert calls == ["notify.mobile", "notify.signal"]


async def test_stream_worker_corrupt_packet_nonblocking_stt_cooldown_and_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePacket:
        def __init__(self, corrupt: bool) -> None:
            self.stream = object()
            self._corrupt = corrupt

        def decode(self) -> list[Any]:
            if self._corrupt:
                raise av.error.InvalidDataError(1, "corrupt", "test")
            return []

    class FakeContainer:
        def __enter__(self) -> FakeContainer:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        streams = type("_S", (), {"audio": [object()]})()

        def demux(self, _stream: Any) -> list[FakePacket]:
            return [FakePacket(True), FakePacket(False)]

        def close(self) -> None:
            return None

    monkeypatch.setattr(av, "open", lambda *_a, **_kw: FakeContainer())
    monkeypatch.setattr(av, "AudioResampler", lambda **_kw: object())

    stt_calls = 0

    import threading

    vad_seq = [0.9, 0.9, 0.9, 0.0, 0.0, 0.0, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0]
    vad_idx = 0

    class FakeVad:
        def reset(self) -> None:
            return None

        def speech_probability(self, _frame: bytes) -> float:
            nonlocal vad_idx
            val = vad_seq[vad_idx % len(vad_seq)]
            vad_idx += 1
            return val

    class SlowRejectStt:
        async def transcribe_and_gate(self, _pcm: bytes) -> TranscriptionResult:
            nonlocal stt_calls
            stt_calls += 1
            await asyncio.sleep(0.05)
            return TranscriptionResult(False, "", "<|nospeech|>", (), 50.0, "nospeech_or_empty")

    worker = CameraAudioStreamWorker(
        camera="backyard",
        cam_cfg=CameraConfig(
            display_name="Backyard",
            audio=CameraAudioConfig(enabled=True, always_on=True, rtsp_url="rtsp://198.51.100.5/a"),
        ),
        audio_cfg=AudioSentinelConfig(min_speech_ms=32, end_silence_ms=32, pre_roll_ms=0),
        vad_gate=FakeVad(),
        stt_client=SlowRejectStt(),  # type: ignore[arg-type]
        is_audio_enabled=lambda: True,
        is_window_active=lambda: True,
        on_anomaly=lambda _e: asyncio.sleep(0),
        stt_reject_cooldown_seconds=5.0,
    )
    assert worker.active_window_open() is True
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[bytes | None] = asyncio.Queue()
    worker._read_rtsp_blocking("rtsp://198.51.100.5/a", threading.Event(), loop, q)
    assert worker.dropped_frames == 1

    # Trigger a segment with await_stt=False -> returns immediately while STT task runs in background
    pcm = b"\x01\x02" * (512 * 6)
    t0 = time.monotonic()
    await worker.process_pcm16_chunk(pcm, await_stt=False)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.04
    assert worker._stt_task is not None
    await worker.drain_stt()
    assert stt_calls == 1
    assert worker._stt_reject_cooldown_until > time.monotonic()

    # Next chunk during reject cooldown does NOT invoke STT again
    await worker.process_pcm16_chunk(pcm, await_stt=False)
    await worker.drain_stt()
    assert stt_calls == 1


async def test_ha_client_subscribe_before_get_states_and_on_hydrated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[dict[str, Any]] = []
    hydrated_called = False

    class FakeWs:
        def __init__(self) -> None:
            self._replies = [
                json.dumps({"type": "auth_required"}),
                json.dumps({"type": "auth_ok"}),
                json.dumps(
                    {
                        "id": 2,
                        "type": "result",
                        "success": True,
                        "result": [{"entity_id": "cover.garage_door", "state": "closed"}],
                    }
                ),
            ]

        async def __aenter__(self) -> FakeWs:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def send(self, raw: str) -> None:
            sent.append(json.loads(raw))

        async def recv(self) -> str:
            if self._replies:
                return self._replies.pop(0)
            await asyncio.sleep(0.05)
            raise asyncio.CancelledError

    monkeypatch.setattr(
        "home_perimeter_agent.ha_client.websockets.connect",
        lambda *_a, **_kw: FakeWs(),
    )

    async def on_hydrated() -> None:
        nonlocal hydrated_called
        hydrated_called = True

    client = HomeAssistantClient(
        "http://192.0.2.10:8123",
        "tok",
        watched_entities=["cover.garage_door"],
        on_hydrated=on_hydrated,
    )
    stop_event = asyncio.Event()
    with pytest.raises(asyncio.CancelledError):
        await client._run_single_ws_session(stop_event)

    msg_types = [m["type"] for m in sent]
    assert msg_types == ["auth", "subscribe_events", "get_states"]
    assert hydrated_called is True
    assert client.hydrated is True

    # Handshake timeout is enforced (greeting recv wrapped in wait_for(..., timeout=10.0))
    seen_timeouts: list[float | None] = []
    orig_wait_for = asyncio.wait_for

    async def fast_wait_for(coro: Any, *args: Any, **kwargs: Any) -> Any:
        seen_timeouts.append(kwargs.get("timeout", args[0] if args else None))
        return await orig_wait_for(coro, timeout=0.01)

    class HangingWs:
        async def __aenter__(self) -> HangingWs:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def send(self, _raw: str) -> None:
            return None

        async def recv(self) -> str:
            await asyncio.sleep(5.0)
            return "{}"

    monkeypatch.setattr("home_perimeter_agent.ha_client.websockets.connect", lambda *_a, **_kw: HangingWs())
    monkeypatch.setattr("home_perimeter_agent.ha_client.asyncio.wait_for", fast_wait_for)
    with pytest.raises(TimeoutError):
        await client._run_single_ws_session(asyncio.Event())
    assert seen_timeouts == [10.0]
    await client.aclose()


def test_policy_secondary_garage_door_front_gate_and_tags() -> None:
    cfg = PerimeterConfig(
        cameras={
            "driveway": CameraConfig(display_name="Driveway", private_zones=["driveway"]),
        }
    )
    snap = HouseSnapshot(
        alarm_state="armed_night",
        quiet_hours="on",
        garage_door="closed",
        secondary_garage_door="open",
        front_gate="closed",
    )
    assert snap.is_garage_door_open is True
    assert snap.is_garage_door_closed is False
    assert "secondary_garage_door=open" in snap.format_context_note()
    assert "front_gate=closed" in snap.format_context_note()

    # Shared L1 tag vs distinct L2 tag
    from home_perimeter_agent.triage.policy import PolicyToggles

    night_snap = HouseSnapshot(
        alarm_state="armed_night",
        quiet_hours="on",
        toggles=PolicyToggles(notifications_enabled="on"),
    )
    l1 = evaluate_review(
        ReviewEvent("rev-1", "driveway", "new", 1, zones=("driveway",), event_id="ev-42"),
        night_snap,
        cfg,
    )
    l2 = evaluate_review(
        ReviewEvent("rev-1", "driveway", "update", 2, zones=("driveway",), event_id="ev-42"),
        night_snap,
        cfg,
    )
    l1_notify = next(a for a in l1.actions if isinstance(a, NotifyAction))
    l2_notify = next(a for a in l2.actions if isinstance(a, NotifyAction))
    assert l1_notify.tag == "perimeter-person-ev-42"
    assert l2_notify.tag == "perimeter-critical-ev-42"


async def test_supervisor_post_exec_dedupe_lpr_retry_cap_and_split_lock() -> None:
    cfg = PerimeterConfig(
        lpr_vlm=LprVlmConfig(enabled=True, cooldown_seconds=60.0),
        cameras={
            "driveway": CameraConfig(
                display_name="Driveway",
                private_zones=["driveway"],
                lpr_vlm_stream="driveway",
            )
        },
    )
    sup = PerimeterSupervisor(Settings(_env_file=None, ha_url="", mqtt_host=""), cfg)  # type: ignore[call-arg]
    sup.ha_client._hydrated = True
    sup.ha_client.store.update(cfg.house.alarm_entity, "armed_night")
    sup.ha_client.store.update(cfg.house.quiet_hours_entity, "on")
    sup.ha_client.store.update(cfg.house.toggles.notifications_enabled, "on")

    # 1. Post-execution dedupe + split lock: notify runs WITHOUT holding _session_lock,
    #    failure does NOT mark dedupe, retry succeeds and marks dedupe.
    attempts = 0
    lock_held_during_notify: list[bool] = []

    async def flaky_notify(_action: NotifyAction) -> bool:
        nonlocal attempts
        lock_held_during_notify.append(sup._session_lock.locked())
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient failure")
        return True

    sup.action_sink.notify = flaky_notify  # type: ignore[method-assign]
    ev = PersonEvent("ev-retry", "driveway", "new", "person", ("driveway",))
    await sup._on_person_event(ev)
    assert attempts == 1
    assert lock_held_during_notify == [False]
    await sup._on_person_event(ev)  # retry allowed because attempt 1 failed
    assert attempts == 2
    assert lock_held_during_notify == [False, False]
    await sup._on_person_event(ev)  # now deduped
    assert attempts == 2

    # 2. LPR retry/cap: update -> end allowed even during cooldown; rescued stops end; cap at 8
    scheduled: list[str] = []

    async def fake_run(event: PersonEvent, _cam: CameraConfig) -> None:
        scheduled.append(f"{event.event_type}:{event.event_id}")
        await asyncio.sleep(0.05)

    sup._run_lpr_vlm_second_pass = fake_run  # type: ignore[method-assign]
    car_u = PersonEvent("c1", "driveway", "update", "car", ("driveway",))
    car_e = PersonEvent("c1", "driveway", "end", "car", ("driveway",))
    sup._maybe_schedule_lpr_vlm(car_u)
    sup._maybe_schedule_lpr_vlm(car_u)  # duplicate update ignored
    sup._maybe_schedule_lpr_vlm(car_e)  # end allowed despite update cooldown
    sup._action_dedupe.mark(("lpr_vlm_rescued", "c2"))
    sup._maybe_schedule_lpr_vlm(PersonEvent("c2", "driveway", "end", "car", ("driveway",)))
    await asyncio.sleep(0.08)
    assert scheduled == ["update:c1", "end:c1"]

    # Queue cap at 8
    for i in range(10):
        sup._maybe_schedule_lpr_vlm(
            PersonEvent(f"cap-{i}", "driveway", "end", "car", ("driveway",))
        )
    assert len(sup._lpr_tasks) == 8
    await sup.stop()


async def test_supervisor_concurrent_person_event_dedupe_race() -> None:
    cfg = PerimeterConfig(
        cameras={
            "driveway": CameraConfig(
                display_name="Driveway",
                private_zones=["driveway"],
            )
        },
    )
    sup = PerimeterSupervisor(Settings(_env_file=None, ha_url="", mqtt_host=""), cfg)  # type: ignore[call-arg]
    sup.ha_client._hydrated = True
    sup.ha_client.store.update(cfg.house.alarm_entity, "armed_night")
    sup.ha_client.store.update(cfg.house.quiet_hours_entity, "on")
    sup.ha_client.store.update(cfg.house.toggles.notifications_enabled, "on")

    entered = asyncio.Event()
    release = asyncio.Event()
    notify_calls = 0

    async def slow_notify(_action: NotifyAction) -> bool:
        nonlocal notify_calls
        notify_calls += 1
        entered.set()
        await release.wait()
        return True

    sup.action_sink.notify = slow_notify  # type: ignore[method-assign]
    ev = PersonEvent("ev-race", "driveway", "new", "person", ("driveway",))
    t1 = asyncio.create_task(sup._on_person_event(ev))
    await entered.wait()
    t2 = asyncio.create_task(sup._on_person_event(ev))
    await asyncio.sleep(0.01)
    release.set()
    await asyncio.gather(t1, t2)
    assert notify_calls == 1
    assert sup.metrics.actions_suppressed_by_reason.get("deduped_event", 0) == 1
    await sup.stop()


async def test_notifier_concurrent_dispatch_dedupe_race() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    send_calls = 0

    class SlowHa:
        async def send_notification(self, _service: str, **_kw: Any) -> None:
            nonlocal send_calls
            send_calls += 1
            entered.set()
            await release.wait()

    cfg = NotificationsConfig(mobile_service="notify.mobile", dedupe_window_seconds=120.0)
    notifier = PerimeterNotifier(SlowHa(), cfg)  # type: ignore[arg-type]
    action = NotifyAction(
        tag="t-race",
        title="Alert",
        message="Motion",
        priority="high",
        channels=("mobile",),
        camera="driveway",
    )
    t1 = asyncio.create_task(notifier.dispatch(action))
    await entered.wait()
    t2 = asyncio.create_task(notifier.dispatch(action))
    await asyncio.sleep(0.01)
    release.set()
    r1, r2 = await asyncio.gather(t1, t2)
    assert send_calls == 1
    assert (r1, r2) == (True, False)


async def test_on_review_partial_failure_does_not_mark_review_key_and_stop_session_no_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from home_perimeter_agent.triage.policy import (
        LightAction,
        PolicyDecision,
        StopVoiceSessionAction,
    )

    cfg = PerimeterConfig(
        cameras={
            "driveway": CameraConfig(
                display_name="Driveway",
                private_zones=["driveway"],
                exterior_light_entity="light.driveway",
            )
        },
    )
    sup = PerimeterSupervisor(Settings(_env_file=None, ha_url="", mqtt_host=""), cfg)  # type: ignore[call-arg]
    sup.ha_client._hydrated = True
    sup.ha_client.store.update(cfg.house.alarm_entity, "armed_night")
    sup.ha_client.store.update(cfg.house.quiet_hours_entity, "on")
    sup.ha_client.store.update(cfg.house.toggles.notifications_enabled, "on")
    sup.ha_client.store.update(cfg.house.toggles.lighting_enabled, "on")

    notify_calls = 0
    light_calls = 0
    stop_calls = 0

    async def ok_notify(_a: NotifyAction) -> bool:
        nonlocal notify_calls
        notify_calls += 1
        return True

    async def flaky_lights(_a: LightAction) -> None:
        nonlocal light_calls
        light_calls += 1
        if light_calls == 1:
            raise RuntimeError("light offline")

    async def ok_stop(_sid: str, *, reason: str = "") -> None:
        nonlocal stop_calls
        stop_calls += 1

    sup.action_sink.notify = ok_notify  # type: ignore[method-assign]
    sup.action_sink.trigger_lights = flaky_lights  # type: ignore[method-assign]
    sup.voice_client.stop_session = ok_stop  # type: ignore[method-assign]

    review = ReviewEvent(
        review_id="rev-partial",
        camera="driveway",
        event_type="new",
        threat_level=1,
        zones=("driveway",),
        event_id="ev-partial",
    )

    # First call: Notify succeeds, Light fails -> review_key NOT marked; Notify key IS marked.
    await sup._on_review(review)
    assert notify_calls == 1
    assert light_calls == 1
    assert not sup._action_dedupe.is_seen(("alert", "ev-partial", "review_l1"))
    assert sup._action_dedupe.is_seen(("alert", "ev-partial", "NotifyAction"))
    assert not sup._action_dedupe.is_seen(("alert", "ev-partial", "LightAction"))

    # Retry: Notify skipped (already succeeded), Light retried and succeeds -> review_key NOW marked.
    await sup._on_review(review)
    assert notify_calls == 1
    assert light_calls == 2
    assert sup._action_dedupe.is_seen(("alert", "ev-partial", "review_l1"))

    # Review containing StopVoiceSessionAction does not raise ValueError in zip(..., strict=True).
    monkeypatch.setattr(
        "home_perimeter_agent.main.evaluate_review",
        lambda *_a, **_kw: PolicyDecision(
            actions=(
                StopVoiceSessionAction(session_id="s-1", reason="test"),
                NotifyAction(
                    tag="t-stop",
                    title="T",
                    message="M",
                    priority="high",
                    channels=("mobile",),
                    camera="driveway",
                ),
            ),
            reason="stop_and_notify",
        ),
    )
    review_stop = ReviewEvent(
        review_id="rev-stop",
        camera="driveway",
        event_type="new",
        threat_level=1,
        zones=("driveway",),
        event_id="ev-stop",
    )
    await sup._on_review(review_stop)
    assert stop_calls == 1
    assert notify_calls == 2
    assert sup._action_dedupe.is_seen(("alert", "ev-stop", "review_l1"))
    await sup.stop()


async def test_ha_client_on_hydrated_is_non_blocking() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    state_changed_seen: list[str] = []

    async def slow_hydrated() -> None:
        started.set()
        await release.wait()

    async def on_change(eid: str, _old: str | None, _new: str | None) -> None:
        state_changed_seen.append(eid)

    client = HomeAssistantClient(
        "http://192.0.2.10:8123",
        "tok",
        watched_entities=["cover.garage_door", "binary_sensor.door"],
        on_hydrated=slow_hydrated,
        on_state_change=on_change,
    )
    await client.handle_ws_message(
        {
            "id": 7,
            "type": "result",
            "success": True,
            "result": [{"entity_id": "cover.garage_door", "state": "closed"}],
        },
        states_req_id=7,
    )
    await asyncio.wait_for(started.wait(), timeout=0.5)
    assert client.hydrated is True
    # Subsequent state_changed is handled immediately without waiting for slow _on_hydrated.
    await asyncio.wait_for(
        client.handle_ws_message(
            {
                "type": "event",
                "event": {
                    "event_type": "state_changed",
                    "data": {
                        "entity_id": "binary_sensor.door",
                        "new_state": {"state": "on"},
                    },
                },
            }
        ),
        timeout=0.5,
    )
    assert client.store.get("binary_sensor.door") == "on"
    release.set()
    await client.aclose()
    assert len(client._hydration_tasks) == 0


async def test_lpr_second_pass_rechecks_rescued_and_stream_worker_stt_error_callback() -> None:
    cfg = PerimeterConfig(
        lpr_vlm=LprVlmConfig(enabled=True, cooldown_seconds=60.0),
        cameras={
            "driveway": CameraConfig(
                display_name="Driveway",
                private_zones=["driveway"],
                lpr_vlm_stream="driveway",
            )
        },
    )
    sup = PerimeterSupervisor(Settings(_env_file=None, ha_url="", mqtt_host=""), cfg)  # type: ignore[call-arg]
    sup._action_dedupe.mark(("lpr_vlm_rescued", "car-already"))
    vlm_called = False

    async def fail_if_called(**_kw: Any) -> None:
        nonlocal vlm_called
        vlm_called = True

    sup.lpr_vlm_client.read_plate = fail_if_called  # type: ignore[method-assign]
    await sup._run_lpr_vlm_second_pass(
        PersonEvent("car-already", "driveway", "end", "car", ("driveway",)),
        cfg.cameras["driveway"],
    )
    assert vlm_called is False

    # Audio anomaly suppression records specific reasons.
    from home_perimeter_agent.triage.policy import AudioAnomalyEvent

    await sup._on_audio_anomaly(
        AudioAnomalyEvent(
            camera="driveway",
            transcript="hello there",
            duration_ms=500,
            vad_peak=0.8,
            timestamp_iso="2026-12-31T00:00:00+00:00",
        )
    )
    assert sup.metrics.actions_suppressed_by_reason.get("audio_disabled", 0) == 1
    await sup.stop()

    # Stream worker STT task done callback increments stream_errors on unexpected exception.
    class FakeVad:
        def reset(self) -> None:
            return None

        def speech_probability(self, _frame: bytes) -> float:
            return 0.9

    class ExplodingStt:
        async def transcribe_and_gate(self, _pcm: bytes) -> TranscriptionResult:
            raise RuntimeError("stt exploded")

    worker = CameraAudioStreamWorker(
        camera="backyard",
        cam_cfg=CameraConfig(
            display_name="Backyard",
            audio=CameraAudioConfig(enabled=True, always_on=True, rtsp_url="rtsp://198.51.100.5/a"),
        ),
        audio_cfg=AudioSentinelConfig(min_speech_ms=32, end_silence_ms=32, pre_roll_ms=0),
        vad_gate=FakeVad(),
        stt_client=ExplodingStt(),  # type: ignore[arg-type]
        is_audio_enabled=lambda: True,
        is_window_active=lambda: True,
        on_anomaly=lambda _e: asyncio.sleep(0),
    )
    # Trigger segment with await_stt=False
    vad_seq = [0.9, 0.9, 0.0, 0.0]
    idx = 0

    def seq_prob(_frame: bytes) -> float:
        nonlocal idx
        val = vad_seq[idx % len(vad_seq)]
        idx += 1
        return val

    worker._vad.speech_probability = seq_prob  # type: ignore[method-assign]
    pcm = b"\x01\x02" * (512 * 4)
    await worker.process_pcm16_chunk(pcm, await_stt=False)
    assert worker._stt_task is not None
    with pytest.raises(RuntimeError, match="stt exploded"):
        await worker.drain_stt()
    await asyncio.sleep(0)
    assert worker.stream_errors == 1
