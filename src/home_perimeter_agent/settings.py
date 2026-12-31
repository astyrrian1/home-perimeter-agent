from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ToggleEntitiesConfig(BaseModel):
    """Home Assistant entity IDs for opt-in feature toggles."""

    notifications_enabled: str = "input_boolean.perimeter_notifications_enabled"
    garage_voice_enabled: str = "input_boolean.perimeter_garage_voice_enabled"
    front_yard_announce_enabled: str = "input_boolean.perimeter_front_yard_announce_enabled"
    delivery_announce_enabled: str = "input_boolean.perimeter_delivery_announce_enabled"
    lighting_enabled: str = "input_boolean.perimeter_lighting_enabled"
    audio_sentinel_enabled: str = "input_boolean.perimeter_audio_sentinel_enabled"


class HouseEntitiesConfig(BaseModel):
    """Home Assistant entity IDs consumed by the perimeter policy engine."""

    alarm_entity: str = "alarm_control_panel.home_alarm"
    occupied_entity: str = "binary_sensor.house_occupied"
    guest_mode_entity: str = "input_boolean.guest_mode"
    party_mode_entity: str = "input_boolean.party_mode"
    quiet_hours_entity: str = "schedule.quiet_hours"
    housekeeper_timer_entity: str = "timer.housekeeper"
    garage_door_entity: str = "cover.garage_door"
    secondary_garage_door_entity: str | None = None
    front_gate_entity: str | None = None
    warm_leds_switch_entity: str | None = None
    exterior_lights_area_id: str | None = "exterior"
    toggles: ToggleEntitiesConfig = Field(default_factory=ToggleEntitiesConfig)

    def watched_entities(self) -> list[str]:
        """Return deduplicated HA entity IDs mirrored over WebSocket."""
        raw: list[str | None] = [
            self.alarm_entity,
            self.occupied_entity,
            self.guest_mode_entity,
            self.party_mode_entity,
            self.quiet_hours_entity,
            self.housekeeper_timer_entity,
            self.garage_door_entity,
            self.secondary_garage_door_entity,
            self.front_gate_entity,
            self.warm_leds_switch_entity,
            self.toggles.notifications_enabled,
            self.toggles.garage_voice_enabled,
            self.toggles.front_yard_announce_enabled,
            self.toggles.delivery_announce_enabled,
            self.toggles.lighting_enabled,
            self.toggles.audio_sentinel_enabled,
        ]
        seen: set[str] = set()
        result: list[str] = []
        for entity_id in raw:
            if entity_id and entity_id not in seen:
                seen.add(entity_id)
                result.append(entity_id)
        return result


class StateConfig(BaseModel):
    """State mirror backend configuration (Home Assistant WS or standalone static/HTTP)."""

    backend: Literal["auto", "home_assistant", "static"] = "auto"
    defaults: dict[str, str] = Field(default_factory=dict)


class EventSourceConfig(BaseModel):
    """Object/review event ingestion backend configuration."""

    backend: Literal["auto", "frigate_mqtt", "webhook"] = "auto"
    mqtt_topic_prefix: str = "frigate"


class LightingConfig(BaseModel):
    """Exterior lighting action sink configuration."""

    backend: Literal["auto", "home_assistant", "webhook", "log"] = "auto"
    webhook_url: str = ""


class NotificationsConfig(BaseModel):
    backend: Literal["auto", "home_assistant", "webhook", "log"] = "auto"
    webhook_url: str = ""
    mobile_service: str = "notify.mobile_app_resident"
    signal_service: str | None = "notify.secondary_alert"
    signal_api_url: str = ""
    signal_attach_snapshots: bool = True
    signal_snapshot_timeout_seconds: float = Field(default=5.0, gt=0.0, le=30.0)
    signal_max_attachment_bytes: int = Field(default=5 * 1024 * 1024, ge=65536, le=20 * 1024 * 1024)
    frigate_proxy_base: str = "/api/frigate/notifications"
    dedupe_window_seconds: float = Field(default=120.0, ge=0.0)
    include_package_l0_cameras: list[str] = Field(default_factory=list)


class VoiceAgentConfig(BaseModel):
    backend: Literal["voice_agent", "webhook", "none"] = "voice_agent"
    base_url: str = "http://127.0.0.1:8189"
    webhook_url: str = ""
    timeout_seconds: float = Field(default=10.0, gt=0.0)
    zones_cache_seconds: float = Field(default=1.0, ge=0.0)
    context_arrival_ttl_seconds: float = Field(default=90.0, gt=0.0)


class SttConfig(BaseModel):
    base_url: str = "http://127.0.0.1:13320"
    model_id: str = "ibm-granite/granite-speech-5.0-470m-turboctc"
    timeout_seconds: float = Field(default=10.0, gt=0.0)
    min_words: int = Field(default=2, ge=1)
    min_chars: int = Field(default=6, ge=1)


class AudioSentinelConfig(BaseModel):
    vad_sample_rate: Literal[8000, 16000] = 16000
    hpf_cutoff_hz: float = Field(default=250.0, gt=0.0, lt=8000.0)
    vad_threshold: float = Field(default=0.58, ge=0.0, le=1.0)
    min_speech_ms: int = Field(default=400, ge=32)
    end_silence_ms: int = Field(default=600, ge=32)
    max_clip_ms: int = Field(default=8000, ge=500, le=30000)
    pre_roll_ms: int = Field(default=300, ge=0, le=2000)
    mqtt_prefix: str = "perimeter/audio"
    ha_discovery_prefix: str = "homeassistant"
    reconnect_initial_seconds: float = Field(default=1.0, gt=0.0)
    reconnect_max_seconds: float = Field(default=60.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_reconnect_bounds(self) -> AudioSentinelConfig:
        if self.reconnect_max_seconds < self.reconnect_initial_seconds:
            raise ValueError("reconnect_max_seconds must be >= reconnect_initial_seconds")
        return self


class LprVlmConfig(BaseModel):
    """Fail-closed configuration for optional high-res VLM license plate second-pass."""

    enabled: bool = False
    snapshot_source: Literal["direct_url", "ha_frigate_proxy", "go2rtc"] = "ha_frigate_proxy"
    snapshot_url_template: str = ""
    base_url: str = "http://127.0.0.1:13324"
    model_id: str = "Qwen/Qwen3.5-4B"
    timeout_seconds: float = Field(default=12.0, gt=0.0)
    max_retries: int = Field(default=1, ge=0, le=5)
    retry_backoff_seconds: float = Field(default=0.25, ge=0.0, le=5.0)
    go2rtc_base_url: str = ""
    min_frigate_score: float = Field(default=0.85, ge=0.0, le=1.0)
    min_vlm_confidence: float = Field(default=0.70, ge=0.0, le=1.0)
    crop_max_width: int = Field(default=768, ge=128, le=1280)
    crop_max_height: int = Field(default=384, ge=64, le=768)
    crop_padding_ratio: float = Field(default=0.15, ge=0.0, le=0.5)
    bumper_band_start_ratio: float = Field(default=0.35, ge=0.0, le=0.75)
    min_car_area_ratio: float = Field(default=0.015, ge=0.0, le=1.0)
    plate_regex: str = r"^[A-Z0-9]{5,8}$"
    cooldown_seconds: float = Field(default=15.0, ge=0.0)
    circuit_breaker_threshold: int = Field(default=2, ge=0, le=20)
    circuit_breaker_cooldown_seconds: float = Field(default=60.0, ge=0.0, le=600.0)
    mqtt_prefix: str = "perimeter/lpr"
    ha_discovery_prefix: str = "homeassistant"


class PlateOcrConfig(BaseModel):
    """Fail-closed configuration for dedicated CPU license-plate OCR Stage-2."""

    enabled: bool = False
    shadow_mode: bool = True
    model_name: str = "cct-s-v1-global-model"
    padding_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    min_plate_height_px: int = Field(default=32, ge=8, le=256)
    min_char_confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    min_attr_score: float = Field(default=0.50, ge=0.0, le=1.0)
    plate_regex: str = r"^[A-Z0-9]{5,8}$"
    allow_override_frigate: bool = True
    allow_rescue_missing: bool = True
    frigate_min_score_when_rejected: float | None = Field(default=None, ge=0.0, le=1.0)


class VehicleIdentifierConfig(BaseModel):
    """Fail-closed configuration for unified conclusive vehicle identifier extraction."""

    enabled: bool = False
    crop_max_width: int = Field(default=512, ge=128, le=1280)
    crop_max_height: int = Field(default=384, ge=64, le=768)
    max_tokens: int = Field(default=180, ge=64, le=512)
    cooldown_seconds: float = Field(default=5.0, ge=0.0)
    max_dwell_seconds: float = Field(default=45.0, gt=0.0)
    min_car_area_ratio: float = Field(default=0.015, ge=0.0, le=1.0)
    min_vlm_confidence: float = Field(default=0.70, ge=0.0, le=1.0)
    plate_regex: str = r"^[A-Z0-9]{5,8}$"


class VehicleLedgerConfig(BaseModel):
    """Fail-open HTTP client configuration for optional vehicle memory ledger."""

    enabled: bool = False
    base_url: str = "http://127.0.0.1:8194"
    timeout_seconds: float = Field(default=0.5, gt=0.0, le=5.0)


class CameraAudioConfig(BaseModel):
    enabled: bool = False
    always_on: bool = False
    stream_url: str | None = None
    rtsp_url: str | None = None
    snapshot_url: str | None = None

    @model_validator(mode="after")
    def _sync_stream_url_aliases(self) -> CameraAudioConfig:
        if self.stream_url and not self.rtsp_url:
            self.rtsp_url = self.stream_url
        elif self.rtsp_url and not self.stream_url:
            self.stream_url = self.rtsp_url
        return self

    @property
    def effective_stream_url(self) -> str:
        return (self.stream_url or self.rtsp_url or "").strip()


class CameraConfig(BaseModel):
    display_name: str
    triage_enabled: bool = True
    voice_zone: str | None = None
    announce_toggle: Literal["garage_voice_enabled", "front_yard_announce_enabled"] | None = None
    has_speaker: bool = False
    duplex_allowed: bool = False
    stop_on_garage_door_open: bool | None = None
    spillover_zone: str | None = None
    spillover_on_night_or_armed: bool = False
    min_dwell_seconds: float = Field(default=3.0, ge=0.0)
    min_deterrence_dwell_seconds: float = Field(default=0.0, ge=0.0)
    private_zones: list[str] = Field(default_factory=list)
    allow_whole_frame: bool = False
    arrival_context_source: bool = False
    exterior_light_entity: str | None = None
    ptz_preset_alert: str | None = None
    lpr_vlm_stream: str | None = None
    lpr_vlm_snapshot_url: str | None = None
    lpr_vlm_require_private_zones: bool = False
    vehicle_id_enabled: bool = False
    vehicle_id_allow_vlm_plate: bool = True
    vehicle_id_require_zones: list[str] = Field(default_factory=list)
    vehicle_id_driveway_zones: list[str] = Field(default_factory=list)
    vehicle_id_scene_context: str = ""
    detect_width: int = Field(default=0, ge=0)
    detect_height: int = Field(default=0, ge=0)
    audio: CameraAudioConfig = Field(default_factory=CameraAudioConfig)


class ActivityMqttConfig(BaseModel):
    """Real-time MQTT activity and findings publisher configuration."""

    enabled: bool = False
    topic_prefix: str = "perimeter/events"
    stt_filtered_cooldown_seconds: float = Field(default=30.0, ge=0.0)


class PerimeterConfig(BaseModel):
    """Typed schema loaded from perimeter.yaml."""

    state: StateConfig = Field(default_factory=StateConfig)
    event_source: EventSourceConfig = Field(default_factory=EventSourceConfig)
    house: HouseEntitiesConfig = Field(default_factory=HouseEntitiesConfig)
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)
    lighting: LightingConfig = Field(default_factory=LightingConfig)
    delivery_labels: list[str] = Field(default_factory=lambda: ["amazon", "ups", "fedex", "usps"])
    recognized_residents: list[str] = Field(default_factory=list)
    voice_agent: VoiceAgentConfig = Field(default_factory=VoiceAgentConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    audio_sentinel: AudioSentinelConfig = Field(default_factory=AudioSentinelConfig)
    lpr_vlm: LprVlmConfig = Field(default_factory=LprVlmConfig)
    plate_ocr: PlateOcrConfig = Field(default_factory=PlateOcrConfig)
    vehicle_identifier: VehicleIdentifierConfig = Field(default_factory=VehicleIdentifierConfig)
    vehicle_ledger: VehicleLedgerConfig = Field(default_factory=VehicleLedgerConfig)
    activity_mqtt: ActivityMqttConfig = Field(default_factory=ActivityMqttConfig)
    cameras: dict[str, CameraConfig] = Field(default_factory=dict)

    def is_recognized_resident(self, face_label: str | None) -> bool:
        """Return True iff face_label matches an explicitly allowlisted resident name."""
        if not face_label or not self.recognized_residents:
            return False
        candidate = face_label.strip().lower()
        if not candidate:
            return False
        return any(
            candidate == entry.strip().lower()
            for entry in self.recognized_residents
            if entry and entry.strip()
        )

    def zone_toggle_key(
        self, zone_id: str
    ) -> Literal[
        "garage_voice_enabled",
        "front_yard_announce_enabled",
    ]:
        """Map a voice zone ID to its controlling opt-in toggle."""
        for cam in self.cameras.values():
            if cam.voice_zone == zone_id and cam.announce_toggle is not None:
                return cam.announce_toggle
        if zone_id == "garage":
            return "garage_voice_enabled"
        return "front_yard_announce_enabled"

    def duplex_voice_zones(self) -> frozenset[str]:
        """Return voice zone IDs that should stop when the garage door opens."""
        zones = frozenset(
            cam.voice_zone
            for cam in self.cameras.values()
            if cam.duplex_allowed
            and cam.voice_zone
            and (
                cam.stop_on_garage_door_open is True
                or (cam.stop_on_garage_door_open is None and cam.voice_zone == "garage")
            )
        )
        return zones if zones else frozenset({"garage"})


class PerimeterTemplatesConfig(BaseModel):
    """Optional text/directive overrides loaded from <overlay_dir>/templates.toml."""

    delivery_greeting: str = (
        "Thank you for the {carrier} delivery. You can leave the package by the door."
    )
    night_deterrence_directive: str = (
        "Calmly and firmly warn the person near {display} that cameras are "
        "recording and the owners have been notified."
    )
    critical_deterrence_directive: str = (
        "Issue a firm deterrence warning at {display}: leave the property "
        "immediately, cameras are recording, and owners are alerted."
    )
    audio_alert_title_prefix: str = "Audio Alert"


class Settings(BaseSettings):
    """Environment-driven runtime settings (secrets never stored in YAML)."""

    model_config = SettingsConfigDict(
        env_prefix="",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    listen_host: str = "127.0.0.1"
    listen_port: int = Field(default=8191, ge=1, le=65535)
    log_level: str = "INFO"

    overlay_dir: Path | None = Field(default=None, validation_alias="PERIMETER_OVERLAY_DIR")
    perimeter_config_path: Path = Path("config/perimeter.yaml")
    silero_vad_model_path: Path | None = None

    ha_url: str = ""
    ha_token: SecretStr = SecretStr("")

    mqtt_host: str = ""
    mqtt_port: int = Field(default=1883, ge=1, le=65535)
    mqtt_username: str = ""
    mqtt_password: SecretStr = SecretStr("")
    mqtt_client_id: str = "home-perimeter-agent"

    event_api_token: SecretStr = SecretStr("")
    notification_webhook_token: SecretStr = SecretStr("")
    lighting_webhook_token: SecretStr = SecretStr("")
    voice_webhook_token: SecretStr = SecretStr("")
    snapshot_auth_token: SecretStr = SecretStr("")
    signal_api_url: str = ""
    signal_number: SecretStr = SecretStr("")
    signal_recipients: SecretStr = SecretStr("")

    @field_validator("overlay_dir", mode="before")
    @classmethod
    def _empty_overlay_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _apply_overlay_defaults(self) -> Settings:
        if self.overlay_dir is not None and "perimeter_config_path" not in self.model_fields_set:
            candidate = self.overlay_dir / "perimeter.yaml"
            if candidate.is_file():
                self.perimeter_config_path = candidate
        return self

    def resolved_templates_path(self) -> Path | None:
        """Return <overlay_dir>/templates.toml when present."""
        if self.overlay_dir is None:
            return None
        candidate = self.overlay_dir / "templates.toml"
        return candidate if candidate.is_file() else None


def load_perimeter_config(path: Path) -> PerimeterConfig:
    """Load and validate perimeter YAML configuration."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Perimeter config not found: {path}. "
            "Copy config/perimeter.example.yaml to config/perimeter.yaml or set PERIMETER_CONFIG_PATH."
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"Perimeter config root must be a mapping: {path}")
    return PerimeterConfig.model_validate(raw)


def load_templates_config(path: Path | None) -> PerimeterTemplatesConfig:
    """Load and validate optional templates.toml overrides, or return defaults."""
    if path is None:
        return PerimeterTemplatesConfig()
    if not path.is_file():
        raise FileNotFoundError(f"Templates config not found: {path}")
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return PerimeterTemplatesConfig.model_validate(raw)
