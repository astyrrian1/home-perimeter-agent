from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from ..triage.policy import AudioAnomalyEvent

LOGGER = logging.getLogger(__name__)


class AudioMqttPublisher:
    """Publishes verified audio anomalies and Home Assistant MQTT Discovery configs."""

    def __init__(
        self,
        publish_fn: Any,
        *,
        mqtt_prefix: str = "perimeter/audio",
        discovery_prefix: str = "homeassistant",
        model_id: str = "OpenAI-compatible STT",
        availability_topic: str = "perimeter/status",
    ) -> None:
        self._publish = publish_fn
        self._mqtt_prefix = mqtt_prefix.strip().rstrip("/")
        self._discovery_prefix = discovery_prefix.strip().rstrip("/")
        self._model_id = model_id.strip() or "OpenAI-compatible STT"
        self._availability_topic = availability_topic.strip()

    def state_topic(self, camera: str) -> str:
        return f"{self._mqtt_prefix}/{camera}"

    def discovery_topic(self, camera: str) -> str:
        return f"{self._discovery_prefix}/sensor/home_perimeter_agent/{camera}_audio/config"

    def publish_discovery(self, camera: str, display_name: str) -> None:
        if not self._discovery_prefix:
            return
        topic = self.discovery_topic(camera)
        payload: dict[str, Any] = {
            "name": f"{display_name} Audio Transcript",
            "unique_id": f"home_perimeter_agent_{camera}_audio_transcript",
            "state_topic": self.state_topic(camera),
            "value_template": "{{ value_json.transcript | truncate(250, true, '...') }}",
            "json_attributes_topic": self.state_topic(camera),
            "icon": "mdi:microphone-message",
            "device": {
                "identifiers": [f"home_perimeter_agent_audio_{camera}"],
                "name": f"Perimeter Audio ({display_name})",
                "manufacturer": "home-perimeter-agent",
                "model": f"Silero VAD v5 + {self._model_id}",
            },
        }
        if self._availability_topic:
            payload["availability_topic"] = self._availability_topic
            payload["payload_available"] = "online"
            payload["payload_not_available"] = "offline"
        self._publish(topic, json.dumps(payload), retain=True, qos=1)
        LOGGER.debug("Published HA MQTT Discovery for camera=%s", camera)

    def publish_anomaly(self, event: AudioAnomalyEvent) -> None:
        payload: dict[str, Any] = {
            "camera": event.camera,
            "transcript": event.transcript,
            "duration_ms": event.duration_ms,
            "vad_peak": round(event.vad_peak, 4),
            "timestamp": event.timestamp_iso,
        }
        if event.speech_ms is not None:
            payload["speech_ms"] = event.speech_ms
        if event.snapshot_url:
            payload["snapshot_url"] = event.snapshot_url
        self._publish(self.state_topic(event.camera), json.dumps(payload), retain=True, qos=1)

    def publish_idle(self, camera: str) -> None:
        payload = {
            "camera": camera,
            "transcript": "Listening",
            "status": "idle",
            "timestamp": datetime.now(UTC).isoformat(),
        }
        self._publish(self.state_topic(camera), json.dumps(payload), retain=True, qos=1)
