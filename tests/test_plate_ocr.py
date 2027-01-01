from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any

import av
import numpy as np
import pytest

from home_perimeter_agent.main import PerimeterSupervisor
from home_perimeter_agent.settings import (
    ActivityMqttConfig,
    CameraConfig,
    LprVlmConfig,
    PerimeterConfig,
    PlateOcrConfig,
    Settings,
    VehicleIdentifierConfig,
    VehicleLedgerConfig,
)
from home_perimeter_agent.triage.lpr_vlm import VehicleIdentification
from home_perimeter_agent.triage.mqtt_consumer import parse_event_payload
from home_perimeter_agent.triage.plate_ocr import (
    PlateOcrClient,
    PlateOcrResult,
    crop_plate_from_snapshot,
    parse_ocr_prediction,
)
from home_perimeter_agent.triage.policy import PersonEvent


def _make_jpeg(width: int = 320, height: int = 240) -> bytes:
    buf = io.BytesIO()
    arr = np.full((height, width, 3), 128, dtype=np.uint8)
    vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
    with av.open(buf, mode="w", format="mjpeg") as out:
        st = out.add_stream("mjpeg", rate=1)
        st.width = width
        st.height = height
        st.pix_fmt = "yuvj420p"
        for pkt in st.encode(vf):
            out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)
    return buf.getvalue()


@dataclass
class _FakePred:
    plate: str
    char_probs: list[float]


class _FakeRecognizer:
    def __init__(self, pred: _FakePred) -> None:
        self._pred = pred
        self.calls: list[dict[str, Any]] = []

    def run(
        self,
        source: Any,
        *,
        return_confidence: bool = False,
        remove_pad_char: bool = True,
    ) -> list[_FakePred]:
        self.calls.append(
            {
                "shape": getattr(source, "shape", None),
                "return_confidence": return_confidence,
                "remove_pad_char": remove_pad_char,
            }
        )
        return [self._pred]


def _make_sup(
    *,
    ocr_enabled: bool = True,
    shadow_mode: bool = True,
    allow_vlm_plate: bool = False,
    allow_override: bool = True,
    allow_rescue: bool = True,
) -> tuple[PerimeterSupervisor, list[tuple[str, dict[str, Any]]]]:
    cfg = PerimeterConfig(
        activity_mqtt=ActivityMqttConfig(enabled=True, topic_prefix="perimeter/events"),
        lpr_vlm=LprVlmConfig(enabled=True, min_frigate_score=0.85, base_url="http://127.0.0.1:13324"),
        plate_ocr=PlateOcrConfig(
            enabled=ocr_enabled,
            shadow_mode=shadow_mode,
            min_plate_height_px=32,
            min_char_confidence=0.90,
            min_attr_score=0.50,
            allow_override_frigate=allow_override,
            allow_rescue_missing=allow_rescue,
        ),
        vehicle_identifier=VehicleIdentifierConfig(enabled=True),
        vehicle_ledger=VehicleLedgerConfig(enabled=False),
        cameras={
            "driveway_cam": CameraConfig(
                display_name="Driveway",
                triage_enabled=False,
                lpr_vlm_stream="driveway_cam",
                vehicle_id_enabled=True,
                vehicle_id_allow_vlm_plate=allow_vlm_plate,
                vehicle_id_driveway_zones=["Driveway_Parking"],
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


def test_parse_ocr_prediction_strips_pad_probs_simultaneously() -> None:
    # Trailing pad probabilities of 1.0 MUST NOT hide a low-confidence real character (0.60).
    plate, min_c, mean_c = parse_ocr_prediction(
        "ABC1234__",
        [0.99, 0.99, 0.60, 0.99, 0.99, 0.99, 0.99, 1.0, 1.0],
        pad_char="_",
    )
    assert plate == "ABC1234"
    assert min_c == pytest.approx(0.60)
    assert mean_c < 0.95

    # Rejects placeholder and invalid length.
    assert parse_ocr_prediction("NULL_____", [1.0] * 9) == ("", 0.0, 0.0)
    assert parse_ocr_prediction("AB12_____", [1.0] * 9) == ("", 0.0, 0.0)


def test_crop_plate_from_snapshot_normalized_and_pixel_coords() -> None:
    jpg = _make_jpeg(width=640, height=480)

    # Normalized [0..1] box: height = 0.10 * 480 = 48px raw (pre-pad).
    crop, rw, rh = crop_plate_from_snapshot(
        jpg,
        plate_box=(0.2, 0.4, 0.4, 0.5),
        padding_ratio=0.05,
    )
    assert rw == 128
    assert rh == 48
    assert crop.shape[0] > 48
    assert crop.shape[1] > 128

    # Raw pixel detect-frame coords scaled from 1920x1080 -> 640x480 (1/3 width, 4/9 height).
    crop2, rw2, rh2 = crop_plate_from_snapshot(
        jpg,
        plate_box=(300.0, 270.0, 600.0, 360.0),
        detect_width=1920,
        detect_height=1080,
        padding_ratio=0.05,
    )
    assert rw2 == 100
    assert rh2 == 40
    assert crop2.shape[2] == 3


def test_parse_event_payload_prefers_snapshot_attributes() -> None:
    raw = json.dumps(
        {
            "type": "end",
            "after": {
                "id": "ev-lp-1",
                "camera": "driveway_cam",
                "label": "car",
                "snapshot": {
                    "attributes": [
                        {"label": "license_plate", "box": [100, 200, 220, 248], "score": 0.82},
                        {"label": "license_plate", "box": [10, 20, 30, 40], "score": 0.50},
                    ]
                },
                "current_attributes": [
                    {"label": "license_plate", "box": [500, 600, 580, 630], "score": 0.99},
                ],
            },
        }
    )
    ev = parse_event_payload(raw)
    assert ev is not None
    assert ev.license_plate_box == (100.0, 200.0, 220.0, 248.0)
    assert ev.license_plate_box_score == pytest.approx(0.82)
    assert ev.license_plate_box_from_snapshot is True

    # Falls back to current_attributes and ignores malformed/zero-area boxes.
    raw_fb = json.dumps(
        {
            "type": "update",
            "after": {
                "id": "ev-lp-2",
                "camera": "driveway_cam",
                "label": "car",
                "snapshot": {
                    "frame_time": 1700000001.5,
                    "attributes": [{"label": "license_plate", "box": [5, 5, 5, 20], "score": 0.9}],
                },
                "current_attributes": [
                    {"label": "license_plate", "box": [300, 140, 180, 100], "score": 0.77},
                ],
            },
        }
    )
    ev2 = parse_event_payload(raw_fb)
    assert ev2 is not None
    assert ev2.license_plate_box == (180.0, 100.0, 300.0, 140.0)
    assert ev2.license_plate_box_score == pytest.approx(0.77)
    assert ev2.license_plate_box_from_snapshot is False
    assert ev2.snapshot_frame_time == pytest.approx(1700000001.5)


@pytest.mark.asyncio
async def test_plate_ocr_client_height_gate_and_remove_pad_false() -> None:
    jpg = _make_jpeg(width=640, height=480)
    rec = _FakeRecognizer(_FakePred("ABC1234__", [0.98] * 7 + [1.0, 1.0]))
    client = PlateOcrClient(
        PlateOcrConfig(enabled=True, min_plate_height_px=32, min_char_confidence=0.90),
        recognizer_factory=lambda _name: rec,
    )

    # Too small (0.04 * 480 = 19px < 32px): recognizer MUST NOT be invoked.
    small = await client.read_plate(
        camera="driveway_cam",
        event_id="ev-sm",
        plate_box=(0.2, 0.2, 0.3, 0.24),
        jpeg_bytes=jpg,
    )
    assert not small.accepted
    assert small.reject_reason == "too_small"
    assert rec.calls == []

    # Large enough (0.10 * 480 = 48px >= 32px): calls with remove_pad_char=False.
    ok = await client.read_plate(
        camera="driveway_cam",
        event_id="ev-ok",
        plate_box=(0.2, 0.2, 0.4, 0.3),
        jpeg_bytes=jpg,
    )
    assert ok.accepted
    assert ok.plate == "ABC1234"
    assert len(rec.calls) == 1
    assert rec.calls[0]["remove_pad_char"] is False
    await client.aclose()


@pytest.mark.asyncio
async def test_shadow_mode_does_not_mutate_plate_and_allow_vlm_plate_bug_fixed() -> None:
    sup, published = _make_sup(ocr_enabled=True, shadow_mode=True, allow_vlm_plate=False)
    seen_allow_vlm: list[bool] = []

    async def _fake_identify(**kw: Any) -> VehicleIdentification:
        seen_allow_vlm.append(bool(kw.get("allow_vlm_plate")))
        return VehicleIdentification(
            camera="driveway_cam",
            event_id="ev-sh",
            plate="",
            plate_confidence=0.0,
            plate_source="",
            color="black",
            make="Tesla",
            model="Model Y",
            body_style="suv",
            commercial_brand="",
            distinguishing_marks="",
            prose="Black Tesla Model Y.",
            latency_ms=400.0,
            crop_size=(512, 340),
            timestamp_iso="2026-12-31T18:00:00+00:00",
        )

    async def _fake_ocr(**_kw: Any) -> PlateOcrResult:
        return PlateOcrResult(
            plate="MAA1234",
            min_char_confidence=0.98,
            mean_char_confidence=0.99,
            raw_plate_width=120,
            raw_plate_height=48,
            latency_ms=17.5,
            accepted=True,
        )

    sup.lpr_vlm_client.identify_vehicle = _fake_identify  # type: ignore[method-assign]
    sup.plate_ocr_client.read_plate = _fake_ocr  # type: ignore[method-assign]

    ev = PersonEvent(
        "ev-sh",
        "driveway_cam",
        "end",
        "car",
        zones=("Driveway_Parking",),
        license_plate="HAA1234",
        license_plate_score=0.95,
        license_plate_box=(100.0, 200.0, 220.0, 248.0),
        license_plate_box_score=0.80,
    )
    await sup._run_vehicle_identification(
        ev,
        sup.cfg.cameras["driveway_cam"],
        direction="approaching",
        entered_driveway=True,
    )

    # Bug fix: allow_vlm_plate=False MUST stay False even when entered_driveway=True.
    assert seen_allow_vlm == [False]
    # Shadow mode leaves canonical vehicle/identified plate untouched.
    veh = next(p for t, p in published if t == "perimeter/events/vehicle/identified")
    assert veh["data"]["plate"] == "HAA1234"
    assert veh["data"]["plate_source"] == "frigate"
    sh = next(p for t, p in published if t == "perimeter/events/lpr/ocr_shadow")
    assert sh["data"]["action"] == "would_override"
    assert sh["data"]["applied"] is False
    assert sh["data"]["ocr_plate"] == "MAA1234"
    assert sup.metrics.plate_ocr_shadow_diffs == 1
    await sup.stop()


@pytest.mark.asyncio
async def test_active_mode_override_rescue_agree_and_disabled() -> None:
    sup, published = _make_sup(ocr_enabled=True, shadow_mode=False)

    async def _fake_identify(**_kw: Any) -> VehicleIdentification:
        return VehicleIdentification(
            camera="driveway_cam",
            event_id="ev-act",
            plate="",
            plate_confidence=0.0,
            plate_source="",
            color="silver",
            make="Ford",
            model="Bronco",
            body_style="suv",
            commercial_brand="",
            distinguishing_marks="",
            prose="Silver Ford Bronco.",
            latency_ms=350.0,
            crop_size=(512, 340),
            timestamp_iso="2026-12-31T18:01:00+00:00",
        )

    async def _fake_ocr(**_kw: Any) -> PlateOcrResult:
        return PlateOcrResult(
            plate="WBB5678",
            min_char_confidence=0.96,
            mean_char_confidence=0.98,
            raw_plate_width=110,
            raw_plate_height=44,
            latency_ms=16.0,
            accepted=True,
        )

    sup.lpr_vlm_client.identify_vehicle = _fake_identify  # type: ignore[method-assign]
    sup.plate_ocr_client.read_plate = _fake_ocr  # type: ignore[method-assign]
    cam = sup.cfg.cameras["driveway_cam"]

    # Override Frigate mismatch.
    await sup._run_vehicle_identification(
        PersonEvent(
            "ev-ov",
            "driveway_cam",
            "end",
            "car",
            license_plate="MBB5678",
            license_plate_score=0.92,
            license_plate_box=(100.0, 200.0, 210.0, 244.0),
            license_plate_box_score=0.80,
        ),
        cam,
        direction="unknown",
        entered_driveway=False,
    )
    veh = next(p for t, p in published if t == "perimeter/events/vehicle/identified")
    assert veh["data"]["plate"] == "WBB5678"
    assert veh["data"]["plate_source"] == "plate_ocr"
    sh = next(p for t, p in published if t == "perimeter/events/lpr/ocr_shadow")
    assert sh["data"]["action"] == "override"
    assert sh["data"]["applied"] is True

    # Rescue missing plate.
    published.clear()
    await sup._run_vehicle_identification(
        PersonEvent(
            "ev-rs",
            "driveway_cam",
            "end",
            "car",
            license_plate=None,
            license_plate_box=(100.0, 200.0, 210.0, 244.0),
            license_plate_box_score=0.80,
        ),
        cam,
        direction="unknown",
        entered_driveway=False,
    )
    veh2 = next(p for t, p in published if t == "perimeter/events/vehicle/identified")
    assert veh2["data"]["plate"] == "WBB5678"
    assert veh2["data"]["plate_source"] == "plate_ocr"
    sh2 = next(p for t, p in published if t == "perimeter/events/lpr/ocr_shadow")
    assert sh2["data"]["action"] == "rescue"
    assert sh2["data"]["applied"] is True

    # Agree.
    published.clear()
    await sup._run_vehicle_identification(
        PersonEvent(
            "ev-ag",
            "driveway_cam",
            "end",
            "car",
            license_plate="WBB5678",
            license_plate_score=0.95,
            license_plate_box=(100.0, 200.0, 210.0, 244.0),
            license_plate_box_score=0.80,
        ),
        cam,
        direction="unknown",
        entered_driveway=False,
    )
    veh3 = next(p for t, p in published if t == "perimeter/events/vehicle/identified")
    assert veh3["data"]["plate_source"] == "both"
    await sup.stop()

    # Disabled: zero OCR calls.
    sup_off, pub_off = _make_sup(ocr_enabled=False, shadow_mode=False)
    calls = 0

    async def _boom(**_kw: Any) -> PlateOcrResult:
        nonlocal calls
        calls += 1
        raise AssertionError("Should not invoke plate_ocr when disabled")

    sup_off.lpr_vlm_client.identify_vehicle = _fake_identify  # type: ignore[method-assign]
    sup_off.plate_ocr_client.read_plate = _boom  # type: ignore[method-assign]
    await sup_off._run_vehicle_identification(
        PersonEvent(
            "ev-off",
            "driveway_cam",
            "end",
            "car",
            license_plate_box=(100.0, 200.0, 210.0, 244.0),
            license_plate_box_score=0.80,
        ),
        sup_off.cfg.cameras["driveway_cam"],
        direction="unknown",
        entered_driveway=False,
    )
    assert calls == 0
    assert "perimeter/events/lpr/ocr_shadow" not in [t for t, _ in pub_off]
    await sup_off.stop()


@pytest.mark.asyncio
async def test_frigate_min_score_when_rejected_suppresses_noisy_frigate_plates() -> None:
    sup, published = _make_sup(ocr_enabled=True, shadow_mode=False)
    sup.cfg.plate_ocr.frigate_min_score_when_rejected = 0.96
    cam = sup.cfg.cameras["driveway_cam"]

    async def _fake_identify(**_kw: Any) -> VehicleIdentification:
        return VehicleIdentification(
            camera="driveway_cam",
            event_id="ev",
            plate="",
            plate_confidence=0.0,
            plate_source="",
            color="silver",
            make="Toyota",
            model="Camry",
            body_style="sedan",
            commercial_brand="",
            distinguishing_marks="",
            prose="Silver Toyota Camry passing.",
            latency_ms=400.0,
            crop_size=(512, 340),
            timestamp_iso="2026-12-31T16:40:00+00:00",
        )

    async def _ocr_low_conf(**_kw: Any) -> PlateOcrResult:
        return PlateOcrResult(
            plate="NCZ0230",
            min_char_confidence=0.81,
            mean_char_confidence=0.94,
            raw_plate_width=81,
            raw_plate_height=68,
            latency_ms=30.0,
            accepted=False,
            reject_reason="low_confidence",
        )

    sup.lpr_vlm_client.identify_vehicle = _fake_identify  # type: ignore[method-assign]
    sup.plate_ocr_client.read_plate = _ocr_low_conf  # type: ignore[method-assign]

    # Frigate score 0.93 < 0.96 -> suppress noisy Frigate read, keep visual vehicle ID.
    await sup._run_vehicle_identification(
        PersonEvent(
            "ev-noisy",
            "driveway_cam",
            "end",
            "car",
            license_plate="NCZ023D",
            license_plate_score=0.93,
            license_plate_box=(100.0, 200.0, 210.0, 268.0),
            license_plate_box_score=0.83,
        ),
        cam,
        direction="unknown",
        entered_driveway=False,
    )
    veh = next(p for t, p in published if t == "perimeter/events/vehicle/identified")
    assert veh["data"]["plate"] == ""
    assert veh["data"]["plate_source"] == ""
    assert veh["data"]["make"] == "Toyota"
    sh = next(p for t, p in published if t == "perimeter/events/lpr/ocr_shadow")
    assert sh["data"]["action"] == "suppressed_frigate_low_confidence"
    assert sh["data"]["applied"] is True

    # Frigate score 0.98 >= 0.96 -> keep Frigate plate.
    published.clear()
    await sup._run_vehicle_identification(
        PersonEvent(
            "ev-high",
            "driveway_cam",
            "end",
            "car",
            license_plate="LPK7925",
            license_plate_score=0.98,
            license_plate_box=(100.0, 200.0, 210.0, 268.0),
            license_plate_box_score=0.85,
        ),
        cam,
        direction="unknown",
        entered_driveway=False,
    )
    veh2 = next(p for t, p in published if t == "perimeter/events/vehicle/identified")
    assert veh2["data"]["plate"] == "LPK7925"
    assert veh2["data"]["plate_source"] == "frigate"

    # too_small rejection MUST NOT suppress Frigate (OCR never inspected a readable crop).
    async def _ocr_small(**_kw: Any) -> PlateOcrResult:
        return PlateOcrResult(
            plate="",
            min_char_confidence=0.0,
            mean_char_confidence=0.0,
            raw_plate_width=30,
            raw_plate_height=20,
            latency_ms=5.0,
            accepted=False,
            reject_reason="too_small",
        )

    sup.plate_ocr_client.read_plate = _ocr_small  # type: ignore[method-assign]
    published.clear()
    await sup._run_vehicle_identification(
        PersonEvent(
            "ev-small",
            "driveway_cam",
            "end",
            "car",
            license_plate="SYC9242",
            license_plate_score=0.93,
            license_plate_box=(100.0, 200.0, 130.0, 220.0),
            license_plate_box_score=0.85,
        ),
        cam,
        direction="unknown",
        entered_driveway=False,
    )
    veh3 = next(p for t, p in published if t == "perimeter/events/vehicle/identified")
    assert veh3["data"]["plate"] == "SYC9242"
    assert veh3["data"]["plate_source"] == "frigate"
    await sup.stop()


@pytest.mark.asyncio
async def test_record_vehicle_plate_box_tracks_latest_snapshot_box_not_stale_max_score() -> None:
    sup, _published = _make_sup(ocr_enabled=True, shadow_mode=False)

    # 1) Newer snapshot.attributes MUST overwrite an earlier higher-score snapshot box
    #    because Frigate's snapshot.jpg reflects the latest thumbnail_data frame.
    ev1 = parse_event_payload(
        json.dumps(
            {
                "type": "update",
                "after": {
                    "id": "ev-move-1",
                    "camera": "driveway_cam",
                    "label": "car",
                    "snapshot": {
                        "frame_time": 100.0,
                        "attributes": [
                            {"label": "license_plate", "box": [100, 200, 200, 260], "score": 0.88}
                        ],
                    },
                },
            }
        )
    )
    ev2 = parse_event_payload(
        json.dumps(
            {
                "type": "end",
                "after": {
                    "id": "ev-move-1",
                    "camera": "driveway_cam",
                    "label": "car",
                    "snapshot": {
                        "frame_time": 100.5,
                        "attributes": [
                            {"label": "license_plate", "box": [600, 500, 680, 555], "score": 0.80}
                        ],
                    },
                },
            }
        )
    )
    assert ev1 is not None
    assert ev2 is not None
    sup._record_vehicle_plate_box(ev1)
    final_entry = sup._record_vehicle_plate_box(ev2)
    assert final_entry is not None
    assert final_entry[0] == (600.0, 500.0, 680.0, 555.0)
    assert final_entry[1] == pytest.approx(0.80)

    # 2) A snapshot.attributes box MUST beat a higher-score current_attributes box from earlier,
    #    and a subsequent current_attributes box for the SAME snapshot frame must not overwrite it.
    ev_cur_hi = parse_event_payload(
        json.dumps(
            {
                "type": "update",
                "after": {
                    "id": "ev-move-2",
                    "camera": "driveway_cam",
                    "label": "car",
                    "snapshot": {"frame_time": 200.0, "attributes": []},
                    "current_attributes": [
                        {"label": "license_plate", "box": [10, 10, 90, 60], "score": 0.94}
                    ],
                },
            }
        )
    )
    ev_snap = parse_event_payload(
        json.dumps(
            {
                "type": "update",
                "after": {
                    "id": "ev-move-2",
                    "camera": "driveway_cam",
                    "label": "car",
                    "snapshot": {
                        "frame_time": 200.4,
                        "attributes": [
                            {"label": "license_plate", "box": [400, 300, 470, 355], "score": 0.78}
                        ],
                    },
                },
            }
        )
    )
    ev_same_snap_cur = parse_event_payload(
        json.dumps(
            {
                "type": "end",
                "after": {
                    "id": "ev-move-2",
                    "camera": "driveway_cam",
                    "label": "car",
                    "snapshot": {"frame_time": 200.4, "attributes": []},
                    "current_attributes": [
                        {"label": "license_plate", "box": [900, 700, 990, 760], "score": 0.96}
                    ],
                },
            }
        )
    )
    assert ev_cur_hi is not None
    assert ev_snap is not None
    assert ev_same_snap_cur is not None
    sup._record_vehicle_plate_box(ev_cur_hi)
    sup._record_vehicle_plate_box(ev_snap)
    entry2 = sup._record_vehicle_plate_box(ev_same_snap_cur)
    assert entry2 is not None
    assert entry2[0] == (400.0, 300.0, 470.0, 355.0)

    # 3) If Frigate replaces snapshot.jpg with a newer frame_time that has NO plate attribute,
    #    discard the stale earlier snapshot's box rather than cropping the wrong frame.
    ev_s1 = parse_event_payload(
        json.dumps(
            {
                "type": "update",
                "after": {
                    "id": "ev-move-3",
                    "camera": "driveway_cam",
                    "label": "car",
                    "snapshot": {
                        "frame_time": 300.0,
                        "attributes": [
                            {"label": "license_plate", "box": [120, 220, 200, 270], "score": 0.85}
                        ],
                    },
                },
            }
        )
    )
    ev_s2_empty = parse_event_payload(
        json.dumps(
            {
                "type": "end",
                "after": {
                    "id": "ev-move-3",
                    "camera": "driveway_cam",
                    "label": "car",
                    "snapshot": {"frame_time": 300.8, "attributes": []},
                },
            }
        )
    )
    assert ev_s1 is not None
    assert ev_s2_empty is not None
    sup._record_vehicle_plate_box(ev_s1)
    assert sup._record_vehicle_plate_box(ev_s2_empty) is None
    await sup.stop()
