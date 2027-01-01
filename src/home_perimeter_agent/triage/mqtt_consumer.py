from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
from collections.abc import Callable, Coroutine
from concurrent.futures import Future
from typing import Any, Literal

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from .policy import PersonEvent, ReviewEvent

LOGGER = logging.getLogger(__name__)

ReviewCallback = Callable[[ReviewEvent], Coroutine[Any, Any, None]]
PersonCallback = Callable[[PersonEvent], Coroutine[Any, Any, None]]
ConnectCallback = Callable[[], None]


def _log_future_exception(fut: Future[None]) -> None:
    exc = fut.exception()
    if exc is not None:
        LOGGER.error("MQTT callback coroutine failed: %s", exc, exc_info=exc)


def parse_review_payload(raw_payload: bytes | bytearray | str) -> ReviewEvent | None:
    """Parse a Frigate 0.18 `frigate/reviews` JSON message."""
    try:
        payload = json.loads(raw_payload)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None

    raw_type = str(payload.get("type") or "").strip().lower()
    if raw_type not in {"new", "update", "end"}:
        return None
    event_type: Literal["new", "update", "end"] = raw_type  # type: ignore[assignment]

    data = payload.get("after") or payload.get("before") or {}
    if not isinstance(data, dict):
        return None
    review_id = str(data.get("id") or "").strip()
    camera = str(data.get("camera") or "").strip()
    if not review_id or not camera:
        return None

    inner_raw = data.get("data")
    inner: dict[str, Any] = inner_raw if isinstance(inner_raw, dict) else {}
    metadata_raw = inner.get("metadata")
    metadata: dict[str, Any] = metadata_raw if isinstance(metadata_raw, dict) else {}

    threat_raw = metadata.get("potential_threat_level", 0)
    try:
        threat_level = int(threat_raw)
    except (TypeError, ValueError):
        threat_level = 0

    confidence_raw = metadata.get("confidence")
    confidence: float | None = None
    if confidence_raw is not None:
        try:
            parsed_conf = float(confidence_raw)
            confidence = parsed_conf if math.isfinite(parsed_conf) else None
        except (TypeError, ValueError):
            confidence = None

    zones = tuple(str(z) for z in (inner.get("zones") or ()) if z)
    objects = tuple(str(o) for o in (inner.get("objects") or ()) if o)
    detections = [str(d) for d in (inner.get("detections") or ()) if d]
    event_id = detections[0] if detections else ""

    return ReviewEvent(
        review_id=review_id,
        camera=camera,
        event_type=event_type,
        threat_level=threat_level,
        title=str(metadata.get("title") or "").strip(),
        short_summary=str(metadata.get("shortSummary") or "").strip(),
        scene=str(metadata.get("scene") or "").strip(),
        confidence=confidence,
        zones=zones,
        objects=objects,
        event_id=event_id,
        severity=str(data.get("severity") or "alert").strip().lower(),
    )


def _extract_license_plate_box(
    data: dict[str, Any],
) -> tuple[tuple[float, float, float, float] | None, float | None, bool]:
    """Extract highest-score license_plate box from snapshot.attributes or current_attributes."""
    sources: list[tuple[list[Any], bool]] = []
    snapshot = data.get("snapshot")
    if isinstance(snapshot, dict) and isinstance(snapshot.get("attributes"), list):
        sources.append((snapshot["attributes"], True))
    if isinstance(data.get("current_attributes"), list):
        sources.append((data["current_attributes"], False))

    for attrs, from_snapshot in sources:
        best_box: tuple[float, float, float, float] | None = None
        best_score = -1.0
        for item in attrs:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or item.get("name") or "").strip().lower()
            if label != "license_plate":
                continue
            raw_box = item.get("box")
            if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
                continue
            try:
                vals = tuple(float(v) for v in raw_box)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(c) for c in vals):
                continue
            x1, x2 = (vals[0], vals[2]) if vals[0] <= vals[2] else (vals[2], vals[0])
            y1, y2 = (vals[1], vals[3]) if vals[1] <= vals[3] else (vals[3], vals[1])
            if (x2 - x1) <= 0.0 or (y2 - y1) <= 0.0:
                continue
            raw_sc = item.get("score")
            score = 0.0
            if raw_sc is not None and not isinstance(raw_sc, bool):
                try:
                    parsed_sc = float(raw_sc)
                    if math.isfinite(parsed_sc):
                        score = parsed_sc
                except (TypeError, ValueError):
                    score = 0.0
            if best_box is None or score > best_score:
                best_box = (x1, y1, x2, y2)
                best_score = score
        if best_box is not None:
            return best_box, (best_score if best_score >= 0.0 else None), from_snapshot
    return None, None, False


def parse_event_payload(raw_payload: bytes | bytearray | str) -> PersonEvent | None:
    """Parse a Frigate `frigate/events` JSON message."""
    try:
        payload = json.loads(raw_payload)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None

    raw_type = str(payload.get("type") or "").strip().lower()
    if raw_type not in {"new", "update", "end"}:
        return None
    event_type: Literal["new", "update", "end"] = raw_type  # type: ignore[assignment]

    data = payload.get("after") or payload.get("before") or {}
    if not isinstance(data, dict):
        return None
    event_id = str(data.get("id") or "").strip()
    camera = str(data.get("camera") or "").strip()
    label = str(data.get("label") or "").strip()
    if not event_id or not camera or not label:
        return None

    zones = tuple(
        str(z) for z in (data.get("current_zones") or data.get("entered_zones") or ()) if z
    )

    start_time = data.get("start_time")
    frame_time = data.get("frame_time")
    dwell_seconds = 0.0
    try:
        if start_time is not None and frame_time is not None:
            raw_dwell = float(frame_time) - float(start_time)
            if math.isfinite(raw_dwell):
                dwell_seconds = max(0.0, raw_dwell)
    except (TypeError, ValueError):
        dwell_seconds = 0.0

    sub_label = data.get("sub_label")
    recognized_face: str | None = None
    if isinstance(sub_label, list) and sub_label:
        recognized_face = str(sub_label[0]).strip() or None
    elif isinstance(sub_label, str) and sub_label.strip():
        recognized_face = sub_label.strip()

    plate_raw = data.get("recognized_license_plate")
    license_plate: str | None = None
    license_plate_score: float | None = None
    if isinstance(plate_raw, list) and plate_raw:
        license_plate = str(plate_raw[0]).strip() or None
        if len(plate_raw) >= 2 and plate_raw[1] is not None:
            try:
                parsed_score = float(plate_raw[1])
                if math.isfinite(parsed_score):
                    license_plate_score = parsed_score
            except (TypeError, ValueError):
                license_plate_score = None
    elif isinstance(plate_raw, str) and plate_raw.strip():
        license_plate = plate_raw.strip()

    if license_plate_score is None:
        raw_score = data.get("recognized_license_plate_score")
        if raw_score is not None:
            try:
                parsed_score = float(raw_score)
                if math.isfinite(parsed_score):
                    license_plate_score = parsed_score
            except (TypeError, ValueError):
                license_plate_score = None

    box_raw = data.get("box")
    box: tuple[float, float, float, float] | None = None
    if isinstance(box_raw, (list, tuple)) and len(box_raw) == 4:
        try:
            coords = tuple(float(v) for v in box_raw)
            if all(math.isfinite(c) for c in coords):
                box = (coords[0], coords[1], coords[2], coords[3])
        except (TypeError, ValueError):
            box = None

    license_plate_box, license_plate_box_score, license_plate_box_from_snapshot = (
        _extract_license_plate_box(data)
    )
    snapshot_frame_time: float | None = None
    snapshot_obj = data.get("snapshot")
    if isinstance(snapshot_obj, dict):
        raw_sft = snapshot_obj.get("frame_time")
        if raw_sft is not None and not isinstance(raw_sft, bool):
            try:
                parsed_sft = float(raw_sft)
                if math.isfinite(parsed_sft):
                    snapshot_frame_time = parsed_sft
            except (TypeError, ValueError):
                snapshot_frame_time = None

    return PersonEvent(
        event_id=event_id,
        camera=camera,
        event_type=event_type,
        label=label,
        zones=zones,
        dwell_seconds=dwell_seconds,
        recognized_face=recognized_face,
        license_plate=license_plate,
        license_plate_score=license_plate_score,
        license_plate_box=license_plate_box,
        license_plate_box_score=license_plate_box_score,
        license_plate_box_from_snapshot=license_plate_box_from_snapshot,
        snapshot_frame_time=snapshot_frame_time,
        box=box,
        stationary=data.get("stationary") is True,
    )


class FrigateMqttConsumer:
    """Async bridge over paho-mqtt subscribing to frigate/reviews and frigate/events."""

    def __init__(
        self,
        *,
        host: str,
        port: int = 1883,
        username: str = "",
        password: str = "",
        client_id: str = "home-perimeter-agent",
        topic_prefix: str = "frigate",
        availability_topic: str = "perimeter/status",
        state_topics: tuple[str, ...] = (),
        on_review: ReviewCallback | None = None,
        on_event: PersonCallback | None = None,
        on_connect: ConnectCallback | None = None,
        on_retained_state: Callable[[str], None] | None = None,
    ) -> None:
        self._host = host
        self._port = port
        self._username = username
        self._password = password
        self._client_id = client_id
        self._topic_prefix = topic_prefix.strip().rstrip("/") or "frigate"
        self._availability_topic = availability_topic.strip()
        self._reviews_topic = f"{self._topic_prefix}/reviews"
        self._events_topic = f"{self._topic_prefix}/events"
        self._state_topics = tuple(t for t in state_topics if t)
        self._on_review = on_review
        self._on_event = on_event
        self._on_connect = on_connect
        self._on_retained_state = on_retained_state
        self._client: mqtt.Client | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        if not self._host:
            LOGGER.warning("MQTT consumer disabled (MQTT_HOST unset)")
            return
        self._loop = loop
        client = mqtt.Client(
            callback_api_version=CallbackAPIVersion.VERSION2,
            client_id=self._client_id,
        )
        if self._username:
            client.username_pw_set(self._username, self._password or None)
        if self._availability_topic:
            client.will_set(self._availability_topic, payload="offline", qos=1, retain=True)
        client.on_connect = self._handle_connect
        client.on_disconnect = self._handle_disconnect
        client.on_message = self._handle_message
        client.reconnect_delay_set(min_delay=1, max_delay=60)
        client.connect_async(self._host, self._port, keepalive=60)
        client.loop_start()
        self._client = client

    def stop(self) -> None:
        if self._client is not None:
            if self._connected and self._availability_topic:
                info = self._client.publish(
                    self._availability_topic, "offline", qos=1, retain=True
                )
                with contextlib.suppress(RuntimeError, ValueError):
                    info.wait_for_publish(timeout=1.0)
            self._client.disconnect()
            self._client.loop_stop()
            self._client = None
        self._connected = False

    def publish(self, topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> None:
        if self._client is None:
            return
        self._client.publish(topic, payload, qos=qos, retain=retain)

    def _handle_connect(
        self,
        client: mqtt.Client,
        _userdata: Any,
        _flags: Any,
        reason_code: Any,
        _properties: Any,
    ) -> None:
        self._connected = reason_code == 0
        if self._connected:
            if self._availability_topic:
                client.publish(self._availability_topic, "online", qos=1, retain=True)
            client.subscribe(self._reviews_topic)
            client.subscribe(self._events_topic)
            for state_topic in self._state_topics:
                client.subscribe(state_topic)
            LOGGER.info(
                "Connected to MQTT %s:%d and subscribed to %s topics",
                self._host,
                self._port,
                self._topic_prefix,
            )
            if self._on_connect is not None:
                try:
                    self._on_connect()
                except Exception:
                    LOGGER.exception("MQTT on_connect callback failed")
        else:
            LOGGER.warning("MQTT connect failed: reason=%s", reason_code)

    def _handle_disconnect(
        self,
        _client: mqtt.Client,
        _userdata: Any,
        _flags: Any,
        _reason_code: Any,
        _properties: Any,
    ) -> None:
        self._connected = False

    def _handle_message(self, _client: mqtt.Client, _userdata: Any, msg: mqtt.MQTTMessage) -> None:
        if self._loop is None:
            return
        topic = msg.topic
        if topic == self._reviews_topic and self._on_review is not None:
            review = parse_review_payload(msg.payload)
            if review is not None:
                fut = asyncio.run_coroutine_threadsafe(self._on_review(review), self._loop)
                fut.add_done_callback(_log_future_exception)
        elif topic == self._events_topic and self._on_event is not None:
            event = parse_event_payload(msg.payload)
            if event is not None:
                fut = asyncio.run_coroutine_threadsafe(self._on_event(event), self._loop)
                fut.add_done_callback(_log_future_exception)
        elif msg.retain and msg.payload and self._on_retained_state is not None:
            try:
                parsed = json.loads(msg.payload)
            except (ValueError, UnicodeDecodeError):
                parsed = None
            if isinstance(parsed, dict) and parsed.get("status") == "idle":
                return
            try:
                self._on_retained_state(topic)
            except Exception:
                LOGGER.debug("on_retained_state callback failed for %s", topic, exc_info=True)
