from __future__ import annotations

import json
import logging
import math
import numbers
import re
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol

from .settings import ActivityMqttConfig

LOGGER = logging.getLogger(__name__)

_SECRET_KEY_SUBSTRINGS = (
    "token",
    "secret",
    "password",
    "authorization",
    "api_key",
    "apikey",
    "jpeg",
    "audio_pcm",
    "audio_bytes",
    "raw_audio",
    "image_bytes",
    "cookie",
    "credential",
    "private_key",
)

_SAFE_METRIC_SUFFIXES = ("_ms", "_seconds", "_count")

_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+")
_URL_CREDS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)[^/\s@]+@")
_QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:access_token|api[_-]?key|token|secret|password|auth|sig|signature)=)[^&\s#]+"
)


class PublishFn(Protocol):
    def __call__(self, topic: str, payload: str, *, retain: bool = False, qos: int = 0) -> None: ...


def _is_sensitive_key(key: str) -> bool:
    low = key.strip().lower()
    if not low or low.endswith(_SAFE_METRIC_SUFFIXES):
        return False
    return any(sub in low for sub in _SECRET_KEY_SUBSTRINGS)


def _scrub_string(value: str) -> str:
    redacted = _BEARER_RE.sub("Bearer [REDACTED]", value)
    redacted = _URL_CREDS_RE.sub(r"\1[REDACTED]@", redacted)
    return _QUERY_SECRET_RE.sub(r"\1[REDACTED]", redacted)


def scrub_payload_data(value: Any) -> Any:
    """Recursively strip secrets, raw binary blobs, and credentialed strings."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return None
    if isinstance(value, str):
        return _scrub_string(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for raw_k, raw_v in value.items():
            key = str(raw_k)
            if _is_sensitive_key(key):
                continue
            if isinstance(raw_v, (bytes, bytearray, memoryview)):
                continue
            cleaned[key] = scrub_payload_data(raw_v)
        return cleaned
    if isinstance(value, Sequence):
        return [
            scrub_payload_data(item)
            for item in value
            if not isinstance(item, (bytes, bytearray, memoryview))
        ]
    return _scrub_string(str(value))


class PerimeterActivityMqttPublisher:
    """Publishes real-time scrubbed activity and findings envelopes over shared MQTT."""

    def __init__(
        self,
        publish_fn: PublishFn,
        cfg: ActivityMqttConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._publish = publish_fn
        self._cfg = cfg
        self._topic_prefix = cfg.topic_prefix.strip().rstrip("/") or "perimeter/events"
        self._clock = clock
        self._stt_filtered_last_ts: dict[str, float] = {}

    @property
    def enabled(self) -> bool:
        return bool(self._cfg.enabled)

    @property
    def topic_prefix(self) -> str:
        return self._topic_prefix

    @property
    def latest_topic(self) -> str:
        return f"{self._topic_prefix}/latest"

    def event_topic(self, category: str, event_type: str) -> str:
        return f"{self._topic_prefix}/{category}/{event_type}"

    def _qos_for(self, category: str, event_type: str, data: Mapping[str, Any]) -> int:
        if (category, event_type) in {("audio", "stt_filtered"), ("lpr", "inspected")}:
            return 0
        if category == "triage" and bool(data.get("suppressed")):
            return 0
        return 1

    def _is_rate_limited(
        self, category: str, event_type: str, camera: str | None, now: float
    ) -> bool:
        if (category, event_type) != ("audio", "stt_filtered"):
            return False
        cooldown = float(self._cfg.stt_filtered_cooldown_seconds)
        if cooldown <= 0.0:
            return False
        cam_key = camera or "__global__"
        last = self._stt_filtered_last_ts.get(cam_key)
        return last is not None and (now - last) < cooldown

    def _record_rate_limit(
        self, category: str, event_type: str, camera: str | None, now: float
    ) -> None:
        if (category, event_type) != ("audio", "stt_filtered"):
            return
        if float(self._cfg.stt_filtered_cooldown_seconds) <= 0.0:
            return
        self._stt_filtered_last_ts[camera or "__global__"] = now

    def publish_event(
        self,
        category: str,
        event_type: str,
        *,
        camera: str | None = None,
        severity: str = "info",
        data: Mapping[str, Any] | None = None,
    ) -> bool:
        """Emit a scrubbed JSON envelope to `<prefix>/<category>/<event_type>` and `<prefix>/latest`."""
        if not self._cfg.enabled:
            return False
        now = self._clock()
        if self._is_rate_limited(category, event_type, camera, now):
            return False
        scrubbed_data = scrub_payload_data(dict(data or {}))
        envelope = {
            "schema_version": 1,
            "source": "home_perimeter_agent",
            "category": category,
            "event_type": event_type,
            "ts_utc": datetime.now(UTC).isoformat(),
            "camera": camera,
            "severity": severity,
            "data": scrubbed_data,
        }
        payload = json.dumps(envelope, allow_nan=False)
        qos = self._qos_for(category, event_type, scrubbed_data)
        try:
            self._publish(
                self.event_topic(category, event_type),
                payload,
                retain=False,
                qos=qos,
            )
            if severity != "debug":
                self._publish(self.latest_topic, payload, retain=True, qos=0)
        except Exception:
            LOGGER.debug(
                "Failed publishing activity MQTT event %s/%s",
                category,
                event_type,
                exc_info=True,
            )
            return False
        self._record_rate_limit(category, event_type, camera, now)
        return True
