from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from home_perimeter_agent.main import PerimeterSupervisor
from home_perimeter_agent.settings import (
    ActivityMqttConfig,
    CameraConfig,
    LprVlmConfig,
    PerimeterConfig,
    Settings,
    VehicleIdentifierConfig,
    VehicleLedgerConfig,
)
from home_perimeter_agent.triage.lpr_vlm import (
    VehicleIdentification,
    parse_vehicle_identification_response,
)
from home_perimeter_agent.triage.mqtt_consumer import parse_event_payload
from home_perimeter_agent.triage.policy import PersonEvent
from home_perimeter_agent.triage.vehicle_ledger_client import (
    VehicleLedgerClient,
    VehicleMemory,
    format_vehicle_arrival_note,
)


def _make_sup(
    *,
    vehicle_id_enabled: bool = True,
    ledger_enabled: bool = True,
    require_zones: list[str] | None = None,
    driveway_zones: list[str] | None = None,
    arrival_source: bool = False,
) -> tuple[PerimeterSupervisor, list[tuple[str, dict[str, Any]]]]:
    cfg = PerimeterConfig(
        activity_mqtt=ActivityMqttConfig(enabled=True, topic_prefix="perimeter/events"),
        lpr_vlm=LprVlmConfig(enabled=True, min_frigate_score=0.85, base_url="http://127.0.0.1:13324"),
        vehicle_identifier=VehicleIdentifierConfig(
            enabled=vehicle_id_enabled,
            cooldown_seconds=5.0,
            max_dwell_seconds=45.0,
        ),
        vehicle_ledger=VehicleLedgerConfig(
            enabled=ledger_enabled,
            base_url="http://127.0.0.1:8194",
            timeout_seconds=0.5,
        ),
        cameras={
            "street_cam": CameraConfig(
                display_name="Street",
                triage_enabled=False,
                lpr_vlm_stream="street_cam",
                vehicle_id_enabled=True,
                vehicle_id_require_zones=require_zones or [],
                vehicle_id_driveway_zones=driveway_zones or [],
                vehicle_id_scene_context="brick street traffic",
                arrival_context_source=arrival_source,
                detect_width=1920,
                detect_height=1080,
            )
        },
    )
    sup = PerimeterSupervisor(Settings(_env_file=None, ha_url="", mqtt_host=""), cfg)  # type: ignore[call-arg]
    published: list[tuple[str, dict[str, Any]]] = []

    def _cap(topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> None:
        del retain, qos
        published.append((topic, json.loads(payload)))

    sup.activity_publisher._publish = _cap
    sup.lpr_publisher._publish = _cap
    return sup, published


def test_parse_vehicle_identification_response_edge_cases() -> None:
    raw = """<think>checking plate</think>```json
    {"plate": "abc-1234", "plate_confidence": 0.91, "color": "dark blue", "make": "Ford",
     "model": "F-150", "body_style": "Pickup", "commercial_brand": "NULL",
     "distinguishing_marks": "toolbox", "prose": "Dark blue Ford F-150 passing south."}
    ```"""
    parsed = parse_vehicle_identification_response(raw, plate_regex=r"^[A-Z0-9]{5,8}$", min_confidence=0.70)
    assert parsed is not None
    assert parsed["plate"] == "ABC1234"
    assert parsed["plate_confidence"] == pytest.approx(0.91)
    assert parsed["commercial_brand"] == ""
    assert parsed["body_style"] == "pickup"
    assert parsed["make"] == "Ford"

    assert parse_vehicle_identification_response("not json at all", plate_regex=r"^[A-Z0-9]{5,8}$", min_confidence=0.7) is None

    low_conf = parse_vehicle_identification_response(
        json.dumps({"plate": "XYZ1234", "plate_confidence": 0.2, "color": "red", "make": "Honda"}),
        plate_regex=r"^[A-Z0-9]{5,8}$",
        min_confidence=0.7,
    )
    assert low_conf is not None
    assert low_conf["plate"] == ""
    assert low_conf["make"] == "Honda"


def test_parse_event_payload_stationary_flag() -> None:
    ev = parse_event_payload(
        json.dumps(
            {
                "type": "end",
                "after": {
                    "id": "ev-stat-1",
                    "camera": "street_cam",
                    "label": "car",
                    "stationary": True,
                    "start_time": 100.0,
                    "frame_time": 110.0,
                },
            }
        )
    )
    assert ev is not None
    assert ev.stationary is True


@pytest.mark.asyncio
async def test_vehicle_id_disabled_and_stationary_skipped() -> None:
    sup, published = _make_sup(vehicle_id_enabled=False)
    calls = 0

    async def _fail_vlm(**_kw: Any) -> Any:
        nonlocal calls
        calls += 1
        raise AssertionError("Should not call VLM when vehicle_identifier is disabled")

    sup.lpr_vlm_client.identify_vehicle = _fail_vlm  # type: ignore[method-assign]
    sup.lpr_vlm_client.read_plate = _fail_vlm  # type: ignore[method-assign]
    assert sup._maybe_schedule_vehicle_id(PersonEvent("ev-off", "street_cam", "end", "car")) is False
    assert calls == 0
    assert published == []
    await sup.stop()

    sup2, _ = _make_sup(vehicle_id_enabled=True)
    assert sup2._maybe_schedule_vehicle_id(
        PersonEvent("ev-st", "street_cam", "end", "car", stationary=True)
    ) is True
    assert sup2._maybe_schedule_vehicle_id(
        PersonEvent("ev-long", "street_cam", "end", "car", dwell_seconds=90.0)
    ) is True
    assert len(sup2._lpr_tasks) == 0
    await sup2.stop()


@pytest.mark.asyncio
async def test_vehicle_ledger_client_fail_open_on_timeout() -> None:
    def _timeout(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    client = VehicleLedgerClient(
        VehicleLedgerConfig(enabled=True, base_url="http://127.0.0.1:8194", timeout_seconds=0.2),
        transport=httpx.MockTransport(_timeout),
    )
    assert await client.lookup(plate="XYZ9876") is None
    await client.aclose()


@pytest.mark.asyncio
async def test_vehicle_identification_plate_fusion_memory_and_arrival() -> None:
    sup, published = _make_sup(
        vehicle_id_enabled=True,
        ledger_enabled=True,
        driveway_zones=["Driveway_Area"],
        arrival_source=True,
    )
    sup.ha_client._hydrated = True
    sup.ha_client.store.update(sup.cfg.house.toggles.garage_voice_enabled, "on")
    pushed_notes: list[str] = []

    async def _fake_push(note: str, *, ttl_seconds: float) -> None:
        del ttl_seconds
        pushed_notes.append(note)

    sup.context_sync.push_driveway_arrival = _fake_push  # type: ignore[method-assign]

    async def _fake_identify(**_kw: Any) -> VehicleIdentification:
        return VehicleIdentification(
            camera="street_cam",
            event_id="ev-1",
            plate="XYZ9876",
            plate_confidence=0.92,
            plate_source="vlm",
            color="dark blue",
            make="Ford",
            model="F-150",
            body_style="pickup",
            commercial_brand="",
            distinguishing_marks="toolbox",
            prose="Dark blue Ford F-150 heading south.",
            latency_ms=650.0,
            crop_size=(512, 340),
            timestamp_iso="2026-12-31T16:40:00+00:00",
        )

    async def _fake_lookup(**_kw: Any) -> VehicleMemory:
        return VehicleMemory(
            vehicle_id="plate:XYZ9876",
            plate="XYZ9876",
            known_label="neighbor",
            category="known",
            seen_count=7,
            driveway_entry_count=2,
            recent_passes_30m=3,
            recent_passes_24h=4,
        )

    sup.lpr_vlm_client.identify_vehicle = _fake_identify  # type: ignore[method-assign]
    sup.vehicle_ledger_client.lookup = _fake_lookup  # type: ignore[method-assign]

    ev = PersonEvent(
        "ev-1",
        "street_cam",
        "end",
        "car",
        zones=("Driveway_Area",),
        license_plate="XYZ9876",
        license_plate_score=0.96,
    )
    await sup._run_vehicle_identification(ev, sup.cfg.cameras["street_cam"], direction="left_to_right", entered_driveway=True)

    topics = [t for t, _ in published]
    assert "perimeter/events/vehicle/identified" in topics
    # Plate matched Frigate -> plate_source == "both", no redundant lpr/rescued spam.
    assert "perimeter/events/lpr/rescued" not in topics
    env = next(p for t, p in published if t == "perimeter/events/vehicle/identified")
    assert env["data"]["plate"] == "XYZ9876"
    assert env["data"]["plate_source"] == "both"
    assert env["data"]["memory"]["known_label"] == "neighbor"
    assert env["data"]["entered_driveway"] is True
    assert len(pushed_notes) == 1
    assert "seen=7" in pushed_notes[0]
    assert "passes_30m=3" in pushed_notes[0]

    note = format_vehicle_arrival_note(
        display_name="Driveway",
        label="car",
        plate="ABC1234",
        color="white",
        make="Ford",
        model="Transit",
        body_style="van",
        commercial_brand="UPS",
        memory=None,
    )
    assert "UPS" in note
    assert "plate=ABC1234" in note
    await sup.stop()


@pytest.mark.asyncio
async def test_frigate_plate_placeholder_and_normalization_and_pixel_direction() -> None:
    sup, published = _make_sup(vehicle_id_enabled=True, ledger_enabled=False)
    cam = sup.cfg.cameras["street_cam"]

    # Pixel-coordinate boxes normalize properly (sub-pixel jitter stays "unknown").
    assert sup._record_vehicle_center(
        PersonEvent("px1", "street_cam", "new", "car", box=(100.0, 200.0, 300.0, 400.0))
    , cam) == "unknown"
    assert sup._record_vehicle_center(
        PersonEvent("px1", "street_cam", "update", "car", box=(101.0, 200.0, 301.0, 400.0))
    , cam) == "unknown"
    assert sup._record_vehicle_center(
        PersonEvent("px1", "street_cam", "end", "car", box=(400.0, 200.0, 600.0, 400.0))
    , cam) == "left_to_right"

    # Placeholder "NULL" from Frigate must NOT suppress a valid VLM plate read.
    async def _fake_identify(**_kw: Any) -> VehicleIdentification:
        return VehicleIdentification(
            camera="street_cam",
            event_id="ev-null",
            plate="REAL123",
            plate_confidence=0.91,
            plate_source="vlm",
            color="black",
            make="Toyota",
            model="Camry",
            body_style="sedan",
            commercial_brand="",
            distinguishing_marks="",
            prose="Black Toyota Camry.",
            latency_ms=500.0,
            crop_size=(512, 384),
            timestamp_iso="2026-12-31T16:45:00+00:00",
        )

    sup.lpr_vlm_client.identify_vehicle = _fake_identify  # type: ignore[method-assign]
    await sup._run_vehicle_identification(
        PersonEvent("ev-null", "street_cam", "end", "car", license_plate="NULL", license_plate_score=0.99),
        cam,
        direction="left_to_right",
        entered_driveway=False,
    )
    env = next(p for t, p in published if t == "perimeter/events/vehicle/identified")
    assert env["data"]["plate"] == "REAL123"
    assert env["data"]["plate_source"] == "vlm"
    assert "perimeter/events/lpr/rescued" in [t for t, _ in published]

    # Dashed Frigate plate "REAL-123" matches normalized VLM "REAL123" -> plate_source == "both".
    published.clear()
    await sup._run_vehicle_identification(
        PersonEvent("ev-dash", "street_cam", "end", "car", license_plate="REAL-123", license_plate_score=0.95),
        cam,
        direction="left_to_right",
        entered_driveway=False,
    )
    env2 = next(p for t, p in published if t == "perimeter/events/vehicle/identified")
    assert env2["data"]["plate"] == "REAL123"
    assert env2["data"]["plate_source"] == "both"

    # Unplated early update does NOT lock vehicle_id_done permanently so end can upgrade.
    async def _fake_unplated(**_kw: Any) -> VehicleIdentification:
        return VehicleIdentification(
            camera="street_cam",
            event_id="ev-up-end",
            plate="",
            plate_confidence=0.0,
            plate_source="",
            color="silver",
            make="Honda",
            model="Civic",
            body_style="sedan",
            commercial_brand="",
            distinguishing_marks="",
            prose="Silver Honda Civic.",
            latency_ms=400.0,
            crop_size=(512, 384),
            timestamp_iso="2026-12-31T16:46:00+00:00",
        )

    sup.lpr_vlm_client.identify_vehicle = _fake_unplated  # type: ignore[method-assign]
    await sup._run_vehicle_identification(
        PersonEvent("ev-up-end", "street_cam", "update", "car"),
        cam,
        direction="unknown",
        entered_driveway=True,
    )
    assert not sup._action_dedupe.is_seen(("vehicle_id_done", "ev-up-end"))

    # Plate confidence > 1.0 rejected by parser.
    over = parse_vehicle_identification_response(
        json.dumps({"plate": "XYZ1234", "plate_confidence": 92, "make": "Ford"}),
        plate_regex=r"^[A-Z0-9]{5,8}$",
        min_confidence=0.70,
    )
    assert over is not None
    assert over["plate"] == ""
    assert over["make"] == "Ford"

    await sup.stop()


@pytest.mark.asyncio
async def test_identify_vehicle_preempted_when_doorbell_busy() -> None:
    from home_perimeter_agent.triage.lpr_vlm import LprVlmClient

    async def _busy() -> bool:
        return True

    client = LprVlmClient(
        LprVlmConfig(enabled=False, base_url="http://127.0.0.1:13324"),
        doorbell_busy_check=_busy,
    )
    assert (
        await client.identify_vehicle(
            camera="street_cam",
            event_id="ev-busy",
            stream="street_cam",
            box=None,
        )
        is None
    )
    await client.aclose()


def test_arrival_note_verb_distinguishes_driveway_vs_approach() -> None:
    note = format_vehicle_arrival_note(
        display_name="Side Driveway",
        label="car",
        plate="ABC1234",
        color="white",
        make="Toyota",
        model="Rav4",
        body_style="suv",
        commercial_brand="",
        memory=None,
        entered_driveway=False,
    )
    assert "approached" in note
    assert "entered driveway" not in note


@pytest.mark.asyncio
async def test_peak_area_preserved_across_fast_exiting_car_end_event() -> None:
    sup, _ = _make_sup(vehicle_id_enabled=True, ledger_enabled=False)
    scheduled: list[str] = []

    async def _fake_run(
        event: PersonEvent,
        cam: Any,
        *,
        direction: str,
        entered_driveway: bool,
        inflight_key: tuple[str, ...] | None = None,
        plate_box_entry: Any = None,
    ) -> None:
        del cam, direction, entered_driveway, plate_box_entry
        scheduled.append(event.event_id)
        if inflight_key is not None:
            sup._action_dedupe.release(inflight_key, mark_seen=False)

    sup._run_vehicle_identification = _fake_run  # type: ignore[method-assign]

    # Car with large peak box (0.10) on update and tiny exiting sliver (0.001) on end MUST schedule.
    sup._maybe_schedule_vehicle_id(
        PersonEvent("fast-1", "street_cam", "new", "car", box=(0.2, 0.2, 0.5, 0.5))
    )
    sup._maybe_schedule_vehicle_id(
        PersonEvent("fast-1", "street_cam", "update", "car", box=(0.3, 0.2, 0.62, 0.52))
    )
    sup._maybe_schedule_vehicle_id(
        PersonEvent("fast-1", "street_cam", "end", "car", box=(0.95, 0.5, 0.98, 0.53))
    )

    # Car that is tiny (0.0009) on every frame MUST be skipped.
    sup._maybe_schedule_vehicle_id(
        PersonEvent("tiny-1", "street_cam", "new", "car", box=(0.1, 0.1, 0.13, 0.13))
    )
    sup._maybe_schedule_vehicle_id(
        PersonEvent("tiny-1", "street_cam", "end", "car", box=(0.1, 0.1, 0.13, 0.13))
    )

    for task in list(sup._lpr_tasks):
        await task
    assert scheduled == ["fast-1"]
    assert "fast-1" not in sup._vehicle_max_area
    assert "tiny-1" not in sup._vehicle_max_area
    await sup.stop()


def test_oem_commercial_brand_stripped_while_delivery_preserved() -> None:
    for oem in ("Honda", "Acura", "Subaru", "Ford", "Genesis"):
        parsed = parse_vehicle_identification_response(
            json.dumps(
                {
                    "plate": "",
                    "plate_confidence": 0.0,
                    "color": "white",
                    "make": oem,
                    "model": "SUV",
                    "body_style": "suv",
                    "commercial_brand": oem,
                    "prose": f"White {oem}.",
                }
            ),
            plate_regex=r"^[A-Z0-9]{5,8}$",
            min_confidence=0.70,
        )
        assert parsed is not None
        assert parsed["commercial_brand"] == ""

    # Even a mismatched passenger OEM (e.g., Honda on a Genesis) is stripped.
    mismatched = parse_vehicle_identification_response(
        json.dumps({"make": "Genesis", "commercial_brand": "Honda", "body_style": "suv"}),
        plate_regex=r"^[A-Z0-9]{5,8}$",
        min_confidence=0.70,
    )
    assert mismatched is not None
    assert mismatched["commercial_brand"] == ""

    # Real fleet/delivery livery is preserved.
    fleet = parse_vehicle_identification_response(
        json.dumps({"make": "Ford", "model": "Transit", "commercial_brand": "UPS", "body_style": "van"}),
        plate_regex=r"^[A-Z0-9]{5,8}$",
        min_confidence=0.70,
    )
    assert fleet is not None
    assert fleet["commercial_brand"] == "UPS"


@pytest.mark.asyncio
async def test_allow_vlm_plate_false_enforced_and_on_complete_metrics() -> None:
    import io

    import av
    import numpy as np

    from home_perimeter_agent.triage.lpr_vlm import LprVlmClient

    buf = io.BytesIO()
    arr = np.full((64, 64, 3), 180, dtype=np.uint8)
    vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
    with av.open(buf, mode="w", format="mjpeg") as out:
        st = out.add_stream("mjpeg", rate=1)
        st.width = 64
        st.height = 64
        st.pix_fmt = "yuvj420p"
        for pkt in st.encode(vf):
            out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)
    jpg_bytes = buf.getvalue()

    def _handler(req: httpx.Request) -> httpx.Response:
        if "frame.jpeg" in str(req.url):
            return httpx.Response(200, content=jpg_bytes, headers={"Content-Type": "image/jpeg"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "plate": "GUESS9",
                                    "plate_confidence": 0.95,
                                    "color": "white",
                                    "make": "Honda",
                                    "model": "Accord",
                                    "body_style": "sedan",
                                    "commercial_brand": "Honda",
                                    "prose": "White Honda Accord.",
                                }
                            )
                        }
                    }
                ]
            },
        )

    client = LprVlmClient(
        LprVlmConfig(
            enabled=True,
            snapshot_source="go2rtc",
            go2rtc_base_url="http://127.0.0.1:1984",
            base_url="http://127.0.0.1:13324",
        ),
        transport=httpx.MockTransport(_handler),
    )
    recorded: list[tuple[float, bool]] = []
    ident = await client.identify_vehicle(
        camera="garage_side",
        event_id="ev-noplate",
        stream="garage_side",
        box=None,
        allow_vlm_plate=False,
        on_complete=lambda ms, hit: recorded.append((ms, hit)),
    )
    assert ident is not None
    assert ident.plate == ""
    assert ident.plate_confidence == 0.0
    assert ident.commercial_brand == ""
    assert len(recorded) == 1
    assert recorded[0][1] is False
    await client.aclose()


@pytest.mark.asyncio
async def test_arrival_context_source_without_driveway_entry_does_not_push() -> None:
    sup, published = _make_sup(
        vehicle_id_enabled=True,
        ledger_enabled=False,
        driveway_zones=["Driveway_Area"],
        arrival_source=True,
    )
    sup.ha_client._hydrated = True
    sup.ha_client.store.update(sup.cfg.house.toggles.garage_voice_enabled, "on")
    pushed_notes: list[str] = []

    async def _fake_push(note: str, *, ttl_seconds: float) -> None:
        del ttl_seconds
        pushed_notes.append(note)

    sup.context_sync.push_driveway_arrival = _fake_push  # type: ignore[method-assign]

    async def _fake_identify(**_kw: Any) -> VehicleIdentification:
        return VehicleIdentification(
            camera="street_cam",
            event_id="ev-passby",
            plate="",
            plate_confidence=0.0,
            plate_source="",
            color="silver",
            make="Toyota",
            model="Camry",
            body_style="sedan",
            commercial_brand="",
            distinguishing_marks="",
            prose="Silver Toyota Camry passing on street.",
            latency_ms=420.0,
            crop_size=(512, 340),
            timestamp_iso="2026-12-31T17:15:00+00:00",
        )

    sup.lpr_vlm_client.identify_vehicle = _fake_identify  # type: ignore[method-assign]
    ev = PersonEvent("ev-passby", "street_cam", "end", "car", zones=("road",))
    await sup._run_vehicle_identification(
        ev,
        sup.cfg.cameras["street_cam"],
        direction="right_to_left",
        entered_driveway=False,
    )

    assert "perimeter/events/vehicle/identified" in [t for t, _ in published]
    assert pushed_notes == []
    await sup.stop()
