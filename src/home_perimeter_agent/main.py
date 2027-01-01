from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import math
import re
import sys
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from . import __version__
from .activity_mqtt import PerimeterActivityMqttPublisher
from .adapters import (
    ActionSink,
    CompositeActionSink,
    HomeAssistantActionSink,
    LogActionSink,
    NullVoiceBackend,
    StateBackend,
    StaticStateBackend,
    VoiceBackend,
    WebhookActionSink,
    WebhookVoiceBackend,
)
from .audio_sentinel.mqtt_publisher import AudioMqttPublisher
from .audio_sentinel.stream_worker import CameraAudioStreamWorker
from .audio_sentinel.stt_client import GraniteSttClient, TranscriptionResult
from .audio_sentinel.vad import try_create_silero_vad_gate
from .ha_client import HomeAssistantClient
from .settings import (
    CameraConfig,
    PerimeterConfig,
    PerimeterTemplatesConfig,
    Settings,
    load_perimeter_config,
    load_templates_config,
)
from .triage.context_sync import ContextSync
from .triage.lpr_vlm import (
    _NON_PLATE_TOKENS,
    LprInspection,
    LprMqttPublisher,
    LprVlmClient,
    LprVlmResult,
)
from .triage.mqtt_consumer import FrigateMqttConsumer
from .triage.notifier import PerimeterNotifier
from .triage.plate_ocr import PlateOcrClient
from .triage.policy import (
    AnnounceAction,
    AudioAnomalyEvent,
    HouseSnapshot,
    LightAction,
    NotifyAction,
    PersonEvent,
    PolicyAction,
    ReviewEvent,
    SetContextAction,
    StartVoiceSessionAction,
    StopVoiceSessionAction,
    evaluate_audio_anomaly,
    evaluate_garage_door_change,
    evaluate_person_event,
    evaluate_review,
)
from .triage.vehicle_ledger_client import VehicleLedgerClient, format_vehicle_arrival_note
from .voice_agent_client import VoiceAgentClient

LOGGER = logging.getLogger(__name__)

_DEFAULT_DEDUPE_TTL_SECONDS = 300.0
_MAX_DEDUPE_ENTRIES = 1024


class DetectionPushRequest(BaseModel):
    event_id: str = Field(min_length=1, max_length=256)
    camera: str = Field(min_length=1, max_length=128)
    event_type: Literal["new", "update", "end"] = "new"
    label: str = Field(default="person", min_length=1, max_length=64)
    zones: list[str] = Field(default_factory=list, max_length=64)
    dwell_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    recognized_face: str | None = Field(default=None, max_length=128)
    license_plate: str | None = Field(default=None, max_length=32)
    license_plate_score: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    box: tuple[float, float, float, float] | None = None

    @field_validator("box")
    @classmethod
    def _validate_finite_box(
        cls, value: tuple[float, float, float, float] | None
    ) -> tuple[float, float, float, float] | None:
        if value is not None and not all(math.isfinite(coord) for coord in value):
            raise ValueError("box coordinates must be finite numbers")
        return value


class ReviewPushRequest(BaseModel):
    review_id: str = Field(min_length=1, max_length=256)
    camera: str = Field(min_length=1, max_length=128)
    event_type: Literal["new", "update", "end"] = "new"
    threat_level: int = Field(default=0, ge=0, le=10)
    title: str = Field(default="", max_length=256)
    short_summary: str = Field(default="", max_length=1024)
    scene: str = Field(default="", max_length=2048)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    zones: list[str] = Field(default_factory=list, max_length=64)
    objects: list[str] = Field(default_factory=list, max_length=64)
    event_id: str = Field(default="", max_length=256)
    severity: str = Field(default="alert", max_length=64)


class StatePushRequest(BaseModel):
    states: dict[str, str | None] = Field(default_factory=dict)


class BoundedTtlDedupe:
    """Bounded TTL cache preventing repeated review/event action re-triggers."""

    def __init__(
        self,
        *,
        ttl_seconds: float = _DEFAULT_DEDUPE_TTL_SECONDS,
        max_entries: int = _MAX_DEDUPE_ENTRIES,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._seen: dict[tuple[str, ...], float] = {}
        self._in_flight: set[tuple[str, ...]] = set()

    def _prune(self, now: float) -> None:
        expired = [k for k, ts in self._seen.items() if (now - ts) >= self._ttl_seconds]
        for k in expired:
            self._seen.pop(k, None)

    def is_seen(self, key: tuple[str, ...]) -> bool:
        self._prune(time.monotonic())
        return key in self._seen

    def mark(self, key: tuple[str, ...]) -> None:
        now = time.monotonic()
        self._prune(now)
        if key not in self._seen and len(self._seen) >= self._max_entries:
            oldest = min(self._seen, key=lambda k: self._seen[k])
            self._seen.pop(oldest, None)
        self._seen[key] = now

    def try_reserve(self, key: tuple[str, ...]) -> bool:
        """Synchronously reserve a key as in-flight if neither seen nor already reserved."""
        self._prune(time.monotonic())
        if key in self._seen or key in self._in_flight:
            return False
        self._in_flight.add(key)
        return True

    def release(self, key: tuple[str, ...], *, mark_seen: bool) -> None:
        """Release an in-flight reservation, optionally marking the key as seen."""
        self._in_flight.discard(key)
        if mark_seen:
            self.mark(key)

    def seen_or_mark(self, key: tuple[str, ...]) -> bool:
        now = time.monotonic()
        self._prune(now)
        if key in self._seen or key in self._in_flight:
            return True
        if len(self._seen) >= self._max_entries:
            oldest = min(self._seen, key=lambda k: self._seen[k])
            self._seen.pop(oldest, None)
        self._seen[key] = now
        return False


@dataclass
class AgentMetrics:
    reviews_received: int = 0
    events_received: int = 0
    audio_anomalies: int = 0
    audio_stt_requests: int = 0
    audio_stt_deferred: int = 0
    audio_stt_errors: int = 0
    audio_stt_latency_ms_sum: float = 0.0
    audio_stt_latency_ms_last: float = 0.0
    voice_duplex_check_errors: int = 0
    lpr_vlm_requests: int = 0
    lpr_vlm_retries: int = 0
    lpr_vlm_rescued: int = 0
    lpr_vlm_latency_ms_sum: float = 0.0
    lpr_vlm_latency_ms_last: float = 0.0
    plate_ocr_requests: int = 0
    plate_ocr_accepted: int = 0
    plate_ocr_shadow_diffs: int = 0
    plate_ocr_skipped_small: int = 0
    plate_ocr_errors: int = 0
    plate_ocr_latency_ms_last: float = 0.0
    actions_executed: int = 0
    actions_suppressed: int = 0
    actions_suppressed_by_reason: dict[str, int] = field(default_factory=dict)
    errors: int = 0

    def record_suppressed(self, reason: str) -> None:
        self.actions_suppressed += 1
        key = (reason or "unknown").strip() or "unknown"
        self.actions_suppressed_by_reason[key] = self.actions_suppressed_by_reason.get(key, 0) + 1

    def record_lpr_retry(self) -> None:
        self.lpr_vlm_retries += 1

    def record_lpr_complete(self, latency_ms: float, _plate_present: bool) -> None:
        self.lpr_vlm_requests += 1
        self.lpr_vlm_latency_ms_sum += latency_ms
        self.lpr_vlm_latency_ms_last = latency_ms

    def record_duplex_check_error(self) -> None:
        self.voice_duplex_check_errors += 1

    def record_stt_result(self, result: TranscriptionResult) -> None:
        if result.reason == "empty_audio":
            return
        if result.reason == "deferred_doorbell_active":
            self.audio_stt_deferred += 1
            return
        if result.reason == "stt_error":
            self.audio_stt_errors += 1
        self.audio_stt_requests += 1
        self.audio_stt_latency_ms_sum += result.latency_ms
        self.audio_stt_latency_ms_last = result.latency_ms

    def render_prometheus(
        self,
        *,
        state_connected: bool,
        mqtt_connected: bool,
        audio_workers: Sequence[CameraAudioStreamWorker] = (),
    ) -> str:
        def _esc_label(value: str) -> str:
            return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')

        lines = [
            "# HELP perimeter_ha_connected State backend connection status (legacy alias).",
            "# TYPE perimeter_ha_connected gauge",
            f"perimeter_ha_connected {1 if state_connected else 0}",
            "# HELP perimeter_state_connected State backend connection status.",
            "# TYPE perimeter_state_connected gauge",
            f"perimeter_state_connected {1 if state_connected else 0}",
            "# HELP perimeter_mqtt_connected MQTT broker connection state.",
            "# TYPE perimeter_mqtt_connected gauge",
            f"perimeter_mqtt_connected {1 if mqtt_connected else 0}",
            "# HELP perimeter_reviews_received_total Total review messages received.",
            "# TYPE perimeter_reviews_received_total counter",
            f"perimeter_reviews_received_total {self.reviews_received}",
            "# HELP perimeter_events_received_total Total object detection events received.",
            "# TYPE perimeter_events_received_total counter",
            f"perimeter_events_received_total {self.events_received}",
            "# HELP perimeter_audio_anomalies_total Total verified audio anomaly alerts.",
            "# TYPE perimeter_audio_anomalies_total counter",
            f"perimeter_audio_anomalies_total {self.audio_anomalies}",
            "# HELP perimeter_audio_stt_requests_total Total STT transcription requests issued.",
            "# TYPE perimeter_audio_stt_requests_total counter",
            f"perimeter_audio_stt_requests_total {self.audio_stt_requests}",
            "# HELP perimeter_audio_stt_deferred_total Total STT segments deferred because doorbell duplex check was active or failed closed.",
            "# TYPE perimeter_audio_stt_deferred_total counter",
            f"perimeter_audio_stt_deferred_total {self.audio_stt_deferred}",
            "# HELP perimeter_audio_stt_errors_total Total STT transcription errors.",
            "# TYPE perimeter_audio_stt_errors_total counter",
            f"perimeter_audio_stt_errors_total {self.audio_stt_errors}",
            "# HELP perimeter_voice_duplex_check_errors_total Total voice backend duplex-check errors (failed closed).",
            "# TYPE perimeter_voice_duplex_check_errors_total counter",
            f"perimeter_voice_duplex_check_errors_total {self.voice_duplex_check_errors}",
            "# HELP perimeter_audio_stt_latency_ms_sum Cumulative STT latency in milliseconds.",
            "# TYPE perimeter_audio_stt_latency_ms_sum counter",
            f"perimeter_audio_stt_latency_ms_sum {self.audio_stt_latency_ms_sum:.1f}",
            "# HELP perimeter_audio_stt_latency_ms_last Most recent STT request latency in milliseconds.",
            "# TYPE perimeter_audio_stt_latency_ms_last gauge",
            f"perimeter_audio_stt_latency_ms_last {self.audio_stt_latency_ms_last:.1f}",
            "# HELP perimeter_lpr_vlm_requests_total Total VLM license plate requests completed.",
            "# TYPE perimeter_lpr_vlm_requests_total counter",
            f"perimeter_lpr_vlm_requests_total {self.lpr_vlm_requests}",
            "# HELP perimeter_lpr_vlm_retries_total Total transient VLM license plate retries issued.",
            "# TYPE perimeter_lpr_vlm_retries_total counter",
            f"perimeter_lpr_vlm_retries_total {self.lpr_vlm_retries}",
            "# HELP perimeter_lpr_vlm_rescued_total Total license plates rescued via VLM second-pass.",
            "# TYPE perimeter_lpr_vlm_rescued_total counter",
            f"perimeter_lpr_vlm_rescued_total {self.lpr_vlm_rescued}",
            "# HELP perimeter_lpr_vlm_latency_ms_sum Cumulative VLM LPR latency in milliseconds.",
            "# TYPE perimeter_lpr_vlm_latency_ms_sum counter",
            f"perimeter_lpr_vlm_latency_ms_sum {self.lpr_vlm_latency_ms_sum:.1f}",
            "# HELP perimeter_lpr_vlm_latency_ms_last Most recent VLM LPR latency in milliseconds.",
            "# TYPE perimeter_lpr_vlm_latency_ms_last gauge",
            f"perimeter_lpr_vlm_latency_ms_last {self.lpr_vlm_latency_ms_last:.1f}",
            "# HELP perimeter_plate_ocr_requests_total Total dedicated CPU plate OCR requests.",
            "# TYPE perimeter_plate_ocr_requests_total counter",
            f"perimeter_plate_ocr_requests_total {self.plate_ocr_requests}",
            "# HELP perimeter_plate_ocr_accepted_total Total plate OCR predictions passing confidence/height gates.",
            "# TYPE perimeter_plate_ocr_accepted_total counter",
            f"perimeter_plate_ocr_accepted_total {self.plate_ocr_accepted}",
            "# HELP perimeter_plate_ocr_shadow_diffs_total Total plate OCR overrides/rescues differing from primary plate.",
            "# TYPE perimeter_plate_ocr_shadow_diffs_total counter",
            f"perimeter_plate_ocr_shadow_diffs_total {self.plate_ocr_shadow_diffs}",
            "# HELP perimeter_plate_ocr_skipped_small_total Total plate OCR attempts skipped below min_plate_height_px.",
            "# TYPE perimeter_plate_ocr_skipped_small_total counter",
            f"perimeter_plate_ocr_skipped_small_total {self.plate_ocr_skipped_small}",
            "# HELP perimeter_plate_ocr_errors_total Total plate OCR runtime errors.",
            "# TYPE perimeter_plate_ocr_errors_total counter",
            f"perimeter_plate_ocr_errors_total {self.plate_ocr_errors}",
            "# HELP perimeter_plate_ocr_latency_ms_last Most recent plate OCR latency in milliseconds.",
            "# TYPE perimeter_plate_ocr_latency_ms_last gauge",
            f"perimeter_plate_ocr_latency_ms_last {self.plate_ocr_latency_ms_last:.1f}",
            "# HELP perimeter_actions_executed_total Total policy actions executed.",
            "# TYPE perimeter_actions_executed_total counter",
            f"perimeter_actions_executed_total {self.actions_executed}",
            "# HELP perimeter_actions_suppressed_total Total policy decisions suppressed.",
            "# TYPE perimeter_actions_suppressed_total counter",
            f"perimeter_actions_suppressed_total {self.actions_suppressed}",
            "# HELP perimeter_errors_total Total runtime errors.",
            "# TYPE perimeter_errors_total counter",
            f"perimeter_errors_total {self.errors}",
        ]
        if self.actions_suppressed_by_reason:
            lines.extend(
                [
                    "# HELP perimeter_actions_suppressed_by_reason_total Suppressed policy decisions broken down by reason.",
                    "# TYPE perimeter_actions_suppressed_by_reason_total counter",
                ]
            )
            for reason, count in sorted(self.actions_suppressed_by_reason.items()):
                lines.append(
                    f'perimeter_actions_suppressed_by_reason_total{{reason="{_esc_label(reason)}"}} {count}'
                )
        if audio_workers:
            lines.extend(
                [
                    "# HELP perimeter_audio_worker_connected Whether the camera RTSP audio reader is connected.",
                    "# TYPE perimeter_audio_worker_connected gauge",
                    "# HELP perimeter_audio_worker_frames_total Total decoded audio chunks enqueued per camera.",
                    "# TYPE perimeter_audio_worker_frames_total counter",
                    "# HELP perimeter_audio_worker_dropped_frames_total Total dropped audio chunks per camera.",
                    "# TYPE perimeter_audio_worker_dropped_frames_total counter",
                    "# HELP perimeter_audio_worker_stream_errors_total Total RTSP audio stream errors per camera.",
                    "# TYPE perimeter_audio_worker_stream_errors_total counter",
                    "# HELP perimeter_audio_worker_segments_total Total VAD speech segments emitted per camera.",
                    "# TYPE perimeter_audio_worker_segments_total counter",
                    "# HELP perimeter_audio_worker_anomalies_total Total accepted audio anomalies per camera.",
                    "# TYPE perimeter_audio_worker_anomalies_total counter",
                ]
            )
            for worker in audio_workers:
                lbl = _esc_label(worker.camera)
                lines.append(
                    f'perimeter_audio_worker_connected{{camera="{lbl}"}} {1 if worker.connected else 0}'
                )
                lines.append(
                    f'perimeter_audio_worker_frames_total{{camera="{lbl}"}} {worker.frames_received}'
                )
                lines.append(
                    f'perimeter_audio_worker_dropped_frames_total{{camera="{lbl}"}} {worker.dropped_frames}'
                )
                lines.append(
                    f'perimeter_audio_worker_stream_errors_total{{camera="{lbl}"}} {worker.stream_errors}'
                )
                lines.append(
                    f'perimeter_audio_worker_segments_total{{camera="{lbl}"}} {worker.segments_emitted}'
                )
                lines.append(
                    f'perimeter_audio_worker_anomalies_total{{camera="{lbl}"}} {worker.anomalies_emitted}'
                )
        return "\n".join(lines) + "\n"


def _resolve_backend_names(settings: Settings, cfg: PerimeterConfig) -> dict[str, str]:
    state_backend = cfg.state.backend
    if state_backend == "auto":
        state_backend = "home_assistant"

    event_backend = cfg.event_source.backend
    if event_backend == "auto":
        event_backend = "frigate_mqtt"

    notify_backend = cfg.notifications.backend
    if notify_backend == "auto":
        if cfg.notifications.webhook_url:
            notify_backend = "webhook"
        elif state_backend == "home_assistant":
            notify_backend = "home_assistant"
        else:
            notify_backend = "log"

    lighting_backend = cfg.lighting.backend
    if lighting_backend == "auto":
        if cfg.lighting.webhook_url:
            lighting_backend = "webhook"
        elif state_backend == "home_assistant":
            lighting_backend = "home_assistant"
        else:
            lighting_backend = "log"

    voice_backend = cfg.voice_agent.backend
    if voice_backend == "voice_agent" and not cfg.voice_agent.base_url.strip():
        voice_backend = "none"

    del settings
    return {
        "state_backend": state_backend,
        "event_source_backend": event_backend,
        "notifications_backend": notify_backend,
        "lighting_backend": lighting_backend,
        "voice_backend": voice_backend,
    }


def _build_voice_backend(
    settings: Settings,
    cfg: PerimeterConfig,
    kind: str,
    *,
    on_duplex_check_error: Callable[[], None] | None = None,
) -> VoiceBackend:
    if kind == "none":
        return NullVoiceBackend()
    if kind == "webhook":
        return WebhookVoiceBackend(
            cfg.voice_agent.webhook_url,
            token=settings.voice_webhook_token.get_secret_value(),
            timeout_seconds=cfg.voice_agent.timeout_seconds,
        )
    return VoiceAgentClient(
        cfg.voice_agent.base_url,
        token=settings.event_api_token.get_secret_value(),
        timeout_seconds=cfg.voice_agent.timeout_seconds,
        zones_cache_seconds=cfg.voice_agent.zones_cache_seconds,
        on_duplex_check_error=on_duplex_check_error,
    )


def _build_action_sink(
    settings: Settings,
    cfg: PerimeterConfig,
    ha_client: HomeAssistantClient,
    notifier: PerimeterNotifier,
    *,
    notify_kind: str,
    lighting_kind: str,
) -> ActionSink:
    ha_sink = HomeAssistantActionSink(ha_client, notifier)
    if notify_kind == "home_assistant" and lighting_kind == "home_assistant":
        return ha_sink
    if notify_kind == "webhook" and lighting_kind == "webhook":
        return WebhookActionSink(
            notify_webhook_url=cfg.notifications.webhook_url,
            notify_token=settings.notification_webhook_token.get_secret_value(),
            lighting_webhook_url=cfg.lighting.webhook_url,
            lighting_token=settings.lighting_webhook_token.get_secret_value(),
            dedupe_window_seconds=cfg.notifications.dedupe_window_seconds,
        )
    if notify_kind == "log" and lighting_kind == "log":
        return LogActionSink(dedupe_window_seconds=cfg.notifications.dedupe_window_seconds)

    def _pick(kind: str) -> ActionSink:
        if kind == "home_assistant":
            return ha_sink
        if kind == "webhook":
            return WebhookActionSink(
                notify_webhook_url=cfg.notifications.webhook_url,
                notify_token=settings.notification_webhook_token.get_secret_value(),
                lighting_webhook_url=cfg.lighting.webhook_url,
                lighting_token=settings.lighting_webhook_token.get_secret_value(),
                dedupe_window_seconds=cfg.notifications.dedupe_window_seconds,
            )
        return LogActionSink(dedupe_window_seconds=cfg.notifications.dedupe_window_seconds)

    return CompositeActionSink(notify_sink=_pick(notify_kind), lighting_sink=_pick(lighting_kind))


class PerimeterSupervisor:
    """Coordinates pluggable state, event ingestion, audio sentinel, VLM LPR, and action sinks."""

    def __init__(
        self,
        settings: Settings,
        cfg: PerimeterConfig,
        templates: PerimeterTemplatesConfig | None = None,
    ) -> None:
        self.settings = settings
        self.cfg = cfg
        self.templates = templates or PerimeterTemplatesConfig()
        self.backends = _resolve_backend_names(settings, cfg)
        self.metrics = AgentMetrics()
        self._stop_event = asyncio.Event()
        self._tasks: list[asyncio.Task[Any]] = []
        self._lpr_tasks: set[asyncio.Task[Any]] = set()
        self._lpr_last_run: dict[str, float] = {}
        self._vehicle_id_last_run: dict[str, float] = {}
        self._vehicle_start_centers: dict[str, tuple[float, float]] = {}
        self._vehicle_max_area: dict[str, float] = {}
        self._vehicle_plate_box: dict[
            str, tuple[tuple[float, float, float, float], float | None, bool, float | None]
        ] = {}
        self._seen_retained_topics: set[str] = set()
        self._idle_seed_task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session_lock = asyncio.Lock()
        self._action_dedupe = BoundedTtlDedupe()
        self._active_session_id: str | None = None
        self._active_voice_zone: str | None = None
        self._last_arrival_context: str = ""

        self.voice_client: VoiceBackend = _build_voice_backend(
            settings,
            cfg,
            self.backends["voice_backend"],
            on_duplex_check_error=self.metrics.record_duplex_check_error,
        )
        self.context_sync = ContextSync(self.voice_client, cfg)
        self.ha_client = HomeAssistantClient(
            settings.ha_url,
            settings.ha_token.get_secret_value(),
            watched_entities=cfg.house.watched_entities(),
            on_state_change=self._on_ha_state_change,
            on_hydrated=self._on_ha_hydrated,
        )
        self.static_state: StaticStateBackend | None = None
        if self.backends["state_backend"] == "static":
            self.static_state = StaticStateBackend(
                cfg.house,
                defaults=cfg.state.defaults,
                on_state_change=self._on_ha_state_change,
            )
            self.state_backend: StateBackend = self.static_state
        else:
            self.state_backend = self.ha_client

        self.notifier = PerimeterNotifier(
            self.ha_client,
            cfg.notifications,
            signal_api_url=(
                settings.signal_api_url.strip() or cfg.notifications.signal_api_url.strip()
            ),
            signal_number=settings.signal_number.get_secret_value().strip(),
            signal_recipients=[
                r.strip()
                for r in settings.signal_recipients.get_secret_value().split(",")
                if r.strip()
            ],
        )
        self.action_sink: ActionSink = _build_action_sink(
            settings,
            cfg,
            self.ha_client,
            self.notifier,
            notify_kind=self.backends["notifications_backend"],
            lighting_kind=self.backends["lighting_backend"],
        )
        audio_prefix = cfg.audio_sentinel.mqtt_prefix.strip().rstrip("/")
        lpr_prefix = cfg.lpr_vlm.mqtt_prefix.strip().rstrip("/")
        state_topics = tuple(dict.fromkeys(p + "/+" for p in (audio_prefix, lpr_prefix) if p))
        self.mqtt = FrigateMqttConsumer(
            host=settings.mqtt_host,
            port=settings.mqtt_port,
            username=settings.mqtt_username,
            password=settings.mqtt_password.get_secret_value(),
            client_id=settings.mqtt_client_id,
            topic_prefix=cfg.event_source.mqtt_topic_prefix,
            state_topics=state_topics,
            on_review=self._on_review,
            on_event=self._on_person_event,
            on_connect=self._on_mqtt_connect,
            on_retained_state=self._on_retained_state,
        )
        self.audio_publisher = AudioMqttPublisher(
            self.mqtt.publish,
            mqtt_prefix=cfg.audio_sentinel.mqtt_prefix,
            discovery_prefix=cfg.audio_sentinel.ha_discovery_prefix,
            model_id=cfg.stt.model_id,
        )
        self.stt_client = GraniteSttClient(
            cfg.stt.base_url,
            model_id=cfg.stt.model_id,
            timeout_seconds=cfg.stt.timeout_seconds,
            min_words=cfg.stt.min_words,
            min_chars=cfg.stt.min_chars,
            doorbell_busy_check=self.voice_client.is_duplex_active,
            doorbell_busy_fresh_check=lambda: self.voice_client.is_duplex_active(use_cache=False),
        )
        self.lpr_vlm_client = LprVlmClient(
            cfg.lpr_vlm,
            ha_base_url=settings.ha_url,
            ha_token=settings.ha_token.get_secret_value(),
            snapshot_auth_token=settings.snapshot_auth_token.get_secret_value(),
            frigate_proxy_base=cfg.notifications.frigate_proxy_base,
            doorbell_busy_check=self.voice_client.is_duplex_active,
            doorbell_busy_fresh_check=lambda: self.voice_client.is_duplex_active(use_cache=False),
        )
        self.plate_ocr_client = PlateOcrClient(
            cfg.plate_ocr,
            ha_base_url=settings.ha_url,
            ha_token=settings.ha_token.get_secret_value(),
            snapshot_auth_token=settings.snapshot_auth_token.get_secret_value(),
            frigate_proxy_base=cfg.notifications.frigate_proxy_base,
            snapshot_source=cfg.lpr_vlm.snapshot_source,
            snapshot_url_template=cfg.lpr_vlm.snapshot_url_template,
            timeout_seconds=cfg.lpr_vlm.timeout_seconds,
        )
        self.vehicle_ledger_client = VehicleLedgerClient(cfg.vehicle_ledger)
        self.lpr_publisher = LprMqttPublisher(
            self.mqtt.publish,
            mqtt_prefix=cfg.lpr_vlm.mqtt_prefix,
            discovery_prefix=cfg.lpr_vlm.ha_discovery_prefix,
            model_id=cfg.lpr_vlm.model_id,
        )
        self.activity_publisher = PerimeterActivityMqttPublisher(
            self.mqtt.publish,
            cfg.activity_mqtt,
        )
        self.audio_workers: list[CameraAudioStreamWorker] = []

    def snapshot(self) -> HouseSnapshot:
        return HouseSnapshot.from_store(self.state_backend.store, self.cfg)

    def is_audio_enabled(self) -> bool:
        """Fail-closed check: requires hydrated state backend AND audio sentinel toggle ON."""
        return self.state_backend.hydrated and self.snapshot().toggles.can_audio_sentinel()

    def _on_retained_state(self, topic: str) -> None:
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._seen_retained_topics.add, topic)
        else:
            self._seen_retained_topics.add(topic)

    def _on_mqtt_connect(self) -> None:
        """Publish MQTT Discovery (if configured) and seed missing retained idle states."""
        for cam_id, cam_cfg in self.cfg.cameras.items():
            if cam_cfg.audio.enabled:
                self.audio_publisher.publish_discovery(cam_id, cam_cfg.display_name)
            if self.cfg.lpr_vlm.enabled and (
                cam_cfg.lpr_vlm_stream or cam_cfg.lpr_vlm_snapshot_url
            ):
                self.lpr_publisher.publish_discovery(cam_id, cam_cfg.display_name)
        if self._loop is not None and not self._loop.is_closed():

            def _schedule_seed() -> None:
                if self._stop_event.is_set():
                    return
                self._seen_retained_topics.clear()
                if self._idle_seed_task is not None and not self._idle_seed_task.done():
                    self._idle_seed_task.cancel()
                self._idle_seed_task = asyncio.create_task(self._seed_missing_idle_states())

            self._loop.call_soon_threadsafe(_schedule_seed)

    async def _seed_missing_idle_states(self, *, delay_seconds: float = 1.5) -> None:
        """Seed retained idle states for enabled sensors lacking a retained broker payload."""
        if delay_seconds > 0.0:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop_event.wait(), timeout=delay_seconds)
            if self._stop_event.is_set():
                return
        active_audio_cams = {w.camera for w in self.audio_workers}
        audio_active = self.is_audio_enabled()
        for cam_id, cam_cfg in self.cfg.cameras.items():
            if cam_cfg.audio.enabled and cam_id in active_audio_cams and audio_active:
                topic = self.audio_publisher.state_topic(cam_id)
                if topic not in self._seen_retained_topics:
                    self._seen_retained_topics.add(topic)
                    self.audio_publisher.publish_idle(cam_id)
            if self.cfg.lpr_vlm.enabled and (
                cam_cfg.lpr_vlm_stream or cam_cfg.lpr_vlm_snapshot_url
            ):
                topic = self.lpr_publisher.state_topic(cam_id)
                if topic not in self._seen_retained_topics:
                    self._seen_retained_topics.add(topic)
                    self.lpr_publisher.publish_idle(cam_id)

    async def _reconcile_active_session(self) -> None:
        """Reconcile cached local session state against the configured voice backend."""
        try:
            zones = await self.voice_client.get_zones(use_cache=False)
        except Exception:
            LOGGER.debug("Unable to reconcile active session with voice backend", exc_info=True)
            return
        if not zones.active_session_id or (
            self._active_session_id is not None
            and zones.active_session_id != self._active_session_id
        ):
            self._active_session_id = None
            self._active_voice_zone = None

    def _make_stt_result_handler(self, camera: str) -> Callable[[TranscriptionResult], None]:
        def _handle(result: TranscriptionResult) -> None:
            self.metrics.record_stt_result(result)
            if not result.accepted and result.reason != "empty_audio":
                self.activity_publisher.publish_event(
                    "audio",
                    "stt_filtered",
                    camera=camera,
                    severity="debug",
                    data={
                        "reason": result.reason,
                        "word_count": len(result.words),
                        "latency_ms": result.latency_ms,
                    },
                )

        return _handle

    def _publish_house_state(
        self,
        snap: HouseSnapshot,
        *,
        trigger_entity: str | None = None,
    ) -> None:
        t = snap.toggles
        data: dict[str, Any] = {
            "alarm_state": snap.alarm_state,
            "house_occupied": snap.occupied,
            "quiet_hours": snap.quiet_hours,
            "guest_mode": snap.guest_mode,
            "garage_door": snap.garage_door,
            "secondary_garage_door": snap.secondary_garage_door,
            "front_gate": snap.front_gate,
            "active_toggles": {
                "notifications_enabled": t.can_notify(),
                "garage_voice_enabled": t.can_garage_voice(),
                "front_yard_announce_enabled": t.can_front_yard_announce(),
                "delivery_announce_enabled": t.can_delivery_announce(),
                "lighting_enabled": t.can_control_lights(),
                "audio_sentinel_enabled": t.can_audio_sentinel(),
            },
        }
        if trigger_entity:
            data["trigger_entity"] = trigger_entity
        self.activity_publisher.publish_event(
            "context",
            "house_state",
            camera=None,
            severity="info",
            data=data,
        )

    def _action_target(self, action: PolicyAction) -> tuple[str | None, str | None]:
        if isinstance(action, NotifyAction):
            return action.camera, None
        if isinstance(action, (StartVoiceSessionAction, AnnounceAction)):
            return None, action.zone_id
        if isinstance(action, StopVoiceSessionAction):
            return None, self._active_voice_zone
        if isinstance(action, LightAction):
            return None, action.area_id
        return None, None

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self._loop = loop
        self._stop_event.clear()
        if self.backends["event_source_backend"] != "webhook":
            self.mqtt.start(loop)
        self._tasks.append(asyncio.create_task(self.state_backend.run_loop(self._stop_event)))

        for cam_id, cam_cfg in self.cfg.cameras.items():
            if not cam_cfg.audio.enabled:
                continue
            vad_gate = try_create_silero_vad_gate(
                model_path=self.settings.silero_vad_model_path,
                vad_sample_rate=self.cfg.audio_sentinel.vad_sample_rate,
            )
            if vad_gate is None:
                LOGGER.warning("Skipping audio worker for %s (Silero VAD unavailable)", cam_id)
                continue
            worker = CameraAudioStreamWorker(
                camera=cam_id,
                cam_cfg=cam_cfg,
                audio_cfg=self.cfg.audio_sentinel,
                vad_gate=vad_gate,
                stt_client=self.stt_client,
                is_audio_enabled=self.is_audio_enabled,
                is_window_active=lambda: self.snapshot().is_secure_or_quiet,
                on_anomaly=self._on_audio_anomaly,
                on_stt_result=self._make_stt_result_handler(cam_id),
            )
            self.audio_workers.append(worker)
            self._tasks.append(asyncio.create_task(worker.run(self._stop_event)))

    async def stop(self) -> None:
        self._stop_event.set()
        if self._idle_seed_task is not None and not self._idle_seed_task.done():
            self._idle_seed_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._idle_seed_task
        self._idle_seed_task = None
        self.mqtt.stop()
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._tasks.clear()
        for task in list(self._lpr_tasks):
            task.cancel()
        for task in list(self._lpr_tasks):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._lpr_tasks.clear()
        await self.lpr_vlm_client.aclose()
        await self.plate_ocr_client.aclose()
        await self.vehicle_ledger_client.aclose()
        await self.stt_client.aclose()
        await self.voice_client.aclose()
        await self.action_sink.aclose()
        await self.ha_client.aclose()
        if self.state_backend is not self.ha_client:
            await self.state_backend.aclose()

    async def _on_ha_hydrated(self) -> None:
        snap = self.snapshot()
        self._publish_house_state(snap)
        try:
            await self.context_sync.sync_house_state(snap)
        except Exception:
            self.metrics.errors += 1
            LOGGER.debug("Failed initial house_state sync after HA hydration", exc_info=True)

    async def _on_ha_state_change(
        self,
        entity_id: str,
        _old_state: str | None,
        new_state: str | None,
    ) -> None:
        snap = self.snapshot()
        self._publish_house_state(snap, trigger_entity=entity_id)
        try:
            await self.context_sync.sync_house_state(snap)
        except Exception:
            self.metrics.errors += 1
            LOGGER.debug("Failed syncing house_state to voice backend", exc_info=True)

        garage_entities = {
            e
            for e in (
                self.cfg.house.garage_door_entity,
                self.cfg.house.secondary_garage_door_entity,
            )
            if e
        }
        if entity_id in garage_entities or (
            self._active_session_id is not None and snap.is_garage_door_open
        ):
            async with self._session_lock:
                door_state = (
                    "open"
                    if snap.is_garage_door_open
                    else (new_state if entity_id in garage_entities else snap.garage_door)
                )
                decision = evaluate_garage_door_change(
                    door_state,
                    active_session_id=self._active_session_id,
                    active_voice_zone=self._active_voice_zone,
                    garage_zones=self.cfg.duplex_voice_zones(),
                )
                await self._execute_session_actions_locked(decision.actions)

    async def _on_review(self, event: ReviewEvent) -> None:
        self.metrics.reviews_received += 1
        decision = evaluate_review(event, self.snapshot(), self.cfg, templates=self.templates)
        if decision.suppressed or not decision.actions:
            self.metrics.record_suppressed(decision.reason)
            self.activity_publisher.publish_event(
                "triage",
                "review_evaluated",
                camera=event.camera,
                severity="info",
                data={
                    "review_id": event.review_id,
                    "event_id": event.event_id,
                    "threat_level": event.threat_level,
                    "suppressed": True,
                    "reason": decision.reason,
                    "action_types": [],
                },
            )
            return
        if event.threat_level == 1 and event.event_id:
            review_key = ("alert", event.event_id, "review_l1")
        elif event.threat_level >= 2:
            review_key = ("critical", event.event_id or event.review_id, str(event.threat_level))
        else:
            review_key = ("review", event.review_id, str(event.threat_level))
        if not self._action_dedupe.try_reserve(review_key):
            self.metrics.record_suppressed("deduped_review")
            self.activity_publisher.publish_event(
                "triage",
                "review_evaluated",
                camera=event.camera,
                severity="info",
                data={
                    "review_id": event.review_id,
                    "event_id": event.event_id,
                    "threat_level": event.threat_level,
                    "suppressed": True,
                    "reason": "deduped_review",
                    "action_types": [],
                },
            )
            return
        reserved_action_keys: list[tuple[str, ...]] = []
        executed_keys: list[tuple[str, ...]] = []
        mark_review = False
        try:
            # Also filter individual actions against shared alert dedupe keys (e.g., person already alerted L1).
            filtered: list[PolicyAction] = []
            action_keys: list[tuple[str, ...] | None] = []
            for action in decision.actions:
                if isinstance(action, StopVoiceSessionAction):
                    filtered.append(action)
                    action_keys.append(None)
                    continue
                if event.threat_level == 1 and event.event_id:
                    akey = ("alert", event.event_id, type(action).__name__)
                elif event.threat_level >= 2:
                    akey = ("critical", event.event_id or event.review_id, type(action).__name__)
                else:
                    akey = ("review", event.review_id, type(action).__name__)
                if not self._action_dedupe.try_reserve(akey):
                    self.metrics.record_suppressed("deduped_action")
                    continue
                filtered.append(action)
                action_keys.append(akey)
                reserved_action_keys.append(akey)
            if not filtered:
                self.activity_publisher.publish_event(
                    "triage",
                    "review_evaluated",
                    camera=event.camera,
                    severity="info",
                    data={
                        "review_id": event.review_id,
                        "event_id": event.event_id,
                        "threat_level": event.threat_level,
                        "suppressed": True,
                        "reason": "deduped_action",
                        "action_types": [],
                    },
                )
                return
            sev = (
                "critical"
                if event.threat_level >= 2
                else ("warning" if event.threat_level >= 1 else "info")
            )
            self.activity_publisher.publish_event(
                "triage",
                "review_evaluated",
                camera=event.camera,
                severity=sev,
                data={
                    "review_id": event.review_id,
                    "event_id": event.event_id,
                    "threat_level": event.threat_level,
                    "suppressed": False,
                    "reason": decision.reason,
                    "action_types": [type(a).__name__ for a in filtered],
                },
            )
            executed_keys = await self._execute_actions_split(tuple(filtered), action_keys)
            attempted = [k for k in action_keys if k is not None]
            mark_review = bool(attempted and len(executed_keys) == len(attempted))
        finally:
            executed_set = set(executed_keys)
            for k in reserved_action_keys:
                self._action_dedupe.release(k, mark_seen=(k in executed_set))
            self._action_dedupe.release(review_key, mark_seen=mark_review)

    def _box_area_ratio(self, event: PersonEvent, cam: CameraConfig) -> float | None:
        if event.box is None:
            return None
        x1, y1, x2, y2 = event.box
        bw = abs(x2 - x1)
        bh = abs(y2 - y1)
        if all(0.0 <= c <= 1.0 for c in (x1, y1, x2, y2)):
            return bw * bh
        if cam.detect_width > 0 and cam.detect_height > 0:
            return (bw * bh) / float(cam.detect_width * cam.detect_height)
        return None

    def _maybe_schedule_lpr_vlm(self, event: PersonEvent) -> None:
        if not self.cfg.lpr_vlm.enabled:
            return
        if event.event_type not in {"update", "end"}:
            return
        label_lower = event.label.strip().lower()
        if label_lower not in {"car", "license_plate"}:
            return
        cam = self.cfg.cameras.get(event.camera)
        if cam is None:
            return
        has_source = bool(cam.lpr_vlm_stream or cam.lpr_vlm_snapshot_url)
        if not has_source:
            return
        if cam.lpr_vlm_require_private_zones and cam.private_zones:
            allowed = {z.lower() for z in cam.private_zones}
            if not any(z.lower() in allowed for z in event.zones):
                return
        if label_lower != "license_plate" and self.cfg.lpr_vlm.min_car_area_ratio > 0.0:
            area_ratio = self._box_area_ratio(event, cam)
            if area_ratio is not None and area_ratio < self.cfg.lpr_vlm.min_car_area_ratio:
                return
        if event.license_plate and (
            event.license_plate_score is None
            or event.license_plate_score >= self.cfg.lpr_vlm.min_frigate_score
        ):
            return
        if len(self._lpr_tasks) >= 8:
            self.metrics.record_suppressed("lpr_queue_full")
            return
        if self._action_dedupe.is_seen(("lpr_vlm_rescued", event.event_id)):
            return
        stage_key = (
            ("lpr_vlm_end", event.event_id)
            if event.event_type == "end"
            else ("lpr_vlm_update", event.event_id)
        )
        if self._action_dedupe.is_seen(stage_key):
            return
        now = time.monotonic()
        if event.event_type != "end":
            last_ts = self._lpr_last_run.get(event.camera, 0.0)
            if last_ts > 0.0 and (now - last_ts) < self.cfg.lpr_vlm.cooldown_seconds:
                return
        self._action_dedupe.mark(stage_key)
        self._lpr_last_run[event.camera] = now
        task = asyncio.create_task(self._run_lpr_vlm_second_pass(event, cam))
        self._lpr_tasks.add(task)
        task.add_done_callback(self._lpr_tasks.discard)

    def _on_lpr_inspection(self, inspection: LprInspection) -> None:
        self.activity_publisher.publish_event(
            "lpr",
            "inspected",
            camera=inspection.camera,
            severity="info",
            data={
                "event_id": inspection.event_id,
                "source": inspection.source,
                "plate_present": inspection.plate_present,
                "latency_ms": inspection.latency_ms,
                "crop_size": list(inspection.crop_size),
                "confidence": inspection.confidence,
            },
        )

    async def _run_lpr_vlm_second_pass(self, event: PersonEvent, cam: CameraConfig) -> None:
        if self._action_dedupe.is_seen(("lpr_vlm_rescued", event.event_id)):
            return
        if self.lpr_vlm_client.is_circuit_open():
            self.metrics.record_suppressed("vlm_circuit_open")
            return
        stream = cam.lpr_vlm_stream or ""
        try:
            result = await self.lpr_vlm_client.read_plate(
                camera=event.camera,
                event_id=event.event_id,
                stream=stream,
                label=event.label,
                snapshot_url=cam.lpr_vlm_snapshot_url,
                box=event.box,
                detect_width=cam.detect_width,
                detect_height=cam.detect_height,
                stop_event=self._stop_event,
                on_retry=self.metrics.record_lpr_retry,
                on_complete=self.metrics.record_lpr_complete,
                on_inspection=self._on_lpr_inspection,
            )
        except httpx.HTTPError as exc:
            self.metrics.errors += 1
            LOGGER.warning(
                "[lpr-vlm:%s] second-pass VLM request failed (%s)",
                event.camera,
                type(exc).__name__,
            )
            return
        except Exception:
            self.metrics.errors += 1
            LOGGER.warning("[lpr-vlm:%s] second-pass request failed", event.camera, exc_info=True)
            return
        if result is None:
            return
        self._action_dedupe.mark(("lpr_vlm_rescued", event.event_id))
        self.metrics.lpr_vlm_rescued += 1
        self._seen_retained_topics.add(self.lpr_publisher.state_topic(result.camera))
        self.lpr_publisher.publish_plate(result)
        self.activity_publisher.publish_event(
            "lpr",
            "rescued",
            camera=result.camera,
            severity="info",
            data={
                "event_id": result.event_id,
                "plate": result.plate,
                "confidence": result.confidence,
                "latency_ms": result.latency_ms,
                "crop_size": list(result.crop_size),
                "source": result.source,
            },
        )
        if (
            cam.arrival_context_source
            and self.state_backend.hydrated
            and self.snapshot().toggles.can_garage_voice()
        ):
            note = f"{event.label.strip().lower()} entered driveway ({cam.display_name}) plate={result.plate}"
            self._last_arrival_context = note
            try:
                await self.context_sync.push_driveway_arrival(
                    note,
                    ttl_seconds=self.cfg.voice_agent.context_arrival_ttl_seconds,
                )
            except Exception:
                self.metrics.errors += 1
                LOGGER.warning("Failed pushing VLM-rescued plate context", exc_info=True)

    def _record_vehicle_center(self, event: PersonEvent, cam: CameraConfig) -> str:
        if event.box is None:
            return "unknown"
        x1, y1, x2, y2 = event.box
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if not all(0.0 <= c <= 1.0 for c in (x1, y1, x2, y2)):
            if cam.detect_width <= 0 or cam.detect_height <= 0:
                return "unknown"
            cx /= float(cam.detect_width)
            cy /= float(cam.detect_height)
        start = self._vehicle_start_centers.get(event.event_id)
        if start is None:
            if len(self._vehicle_start_centers) >= 256:
                self._vehicle_start_centers.pop(next(iter(self._vehicle_start_centers)))
            self._vehicle_start_centers[event.event_id] = (cx, cy)
            return "unknown"
        if event.event_type == "end":
            self._vehicle_start_centers.pop(event.event_id, None)
        dx, dy = cx - start[0], cy - start[1]
        if abs(dx) < 0.02 and abs(dy) < 0.02:
            return "unknown"
        if abs(dx) >= abs(dy):
            return "left_to_right" if dx > 0 else "right_to_left"
        return "approaching" if dy > 0 else "departing"

    def _record_vehicle_peak_area(self, event: PersonEvent, cam: CameraConfig) -> float | None:
        cur = self._box_area_ratio(event, cam)
        prev = self._vehicle_max_area.get(event.event_id)
        if cur is not None:
            best = cur if prev is None else max(prev, cur)
            if event.event_type == "end":
                self._vehicle_max_area.pop(event.event_id, None)
            else:
                if (
                    len(self._vehicle_max_area) >= 256
                    and event.event_id not in self._vehicle_max_area
                ):
                    self._vehicle_max_area.pop(next(iter(self._vehicle_max_area)))
                self._vehicle_max_area[event.event_id] = best
            return best
        if event.event_type == "end":
            return self._vehicle_max_area.pop(event.event_id, None)
        return prev

    def _record_vehicle_plate_box(
        self, event: PersonEvent
    ) -> tuple[tuple[float, float, float, float], float | None, bool, float | None] | None:
        cur_box = event.license_plate_box
        cur_score = event.license_plate_box_score
        cur_from_snap = event.license_plate_box_from_snapshot
        cur_snap_ft = event.snapshot_frame_time
        prev = self._vehicle_plate_box.get(event.event_id)
        best = prev
        if cur_box is not None and cur_from_snap:
            # Frigate's latest snapshot.attributes matches snapshot.jpg pixel-for-pixel,
            # even when an earlier moving frame had a higher attribute score.
            best = (cur_box, cur_score, True, cur_snap_ft)
        elif (
            prev is not None
            and prev[2]
            and cur_snap_ft is not None
            and prev[3] is not None
            and cur_snap_ft != prev[3]
        ):
            # Snapshot moved to a newer frame with no snapshot plate attribute; discard stale box.
            best = (cur_box, cur_score, False, cur_snap_ft) if cur_box is not None else None
        elif cur_box is not None and (
            prev is None or (not prev[2] and (cur_score or 0.0) >= (prev[1] or 0.0))
        ):
            best = (cur_box, cur_score, False, cur_snap_ft)
        if event.event_type == "end":
            self._vehicle_plate_box.pop(event.event_id, None)
            return best
        if best is not None:
            if (
                len(self._vehicle_plate_box) >= 256
                and event.event_id not in self._vehicle_plate_box
            ):
                self._vehicle_plate_box.pop(next(iter(self._vehicle_plate_box)))
            self._vehicle_plate_box[event.event_id] = best
        else:
            self._vehicle_plate_box.pop(event.event_id, None)
        return best

    def _maybe_schedule_vehicle_id(self, event: PersonEvent) -> bool:
        """Schedule unified conclusive vehicle ID extraction; returns True if handled."""
        if not self.cfg.vehicle_identifier.enabled:
            return False
        label_lower = event.label.strip().lower()
        if label_lower not in {"car", "motorcycle", "truck", "bus"}:
            return False
        cam = self.cfg.cameras.get(event.camera)
        if cam is None or not cam.vehicle_id_enabled:
            return False
        direction = self._record_vehicle_center(event, cam)
        peak_area = self._record_vehicle_peak_area(event, cam)
        best_plate_entry = self._record_vehicle_plate_box(event)
        if event.event_type not in {"update", "end"}:
            return True
        if event.stationary or event.dwell_seconds > self.cfg.vehicle_identifier.max_dwell_seconds:
            if event.event_type == "end":
                LOGGER.debug(
                    "[vehicle-id:%s] skipped event=%s (stationary=%s, dwell=%.1fs)",
                    event.camera,
                    event.event_id,
                    event.stationary,
                    event.dwell_seconds,
                )
            return True
        if cam.vehicle_id_require_zones:
            allowed = {z.lower() for z in cam.vehicle_id_require_zones}
            if not any(z.lower() in allowed for z in event.zones):
                if event.event_type == "end":
                    LOGGER.debug(
                        "[vehicle-id:%s] skipped event=%s (zones=%s not in %s)",
                        event.camera,
                        event.event_id,
                        event.zones,
                        cam.vehicle_id_require_zones,
                    )
                return True
        if (
            self.cfg.vehicle_identifier.min_car_area_ratio > 0.0
            and peak_area is not None
            and peak_area < self.cfg.vehicle_identifier.min_car_area_ratio
        ):
            if event.event_type == "end":
                LOGGER.debug(
                    "[vehicle-id:%s] skipped event=%s (peak_area=%.4f < %.4f)",
                    event.camera,
                    event.event_id,
                    peak_area,
                    self.cfg.vehicle_identifier.min_car_area_ratio,
                )
            return True
        if len(self._lpr_tasks) >= 8:
            self.metrics.record_suppressed("lpr_queue_full")
            return True
        if self._action_dedupe.is_seen(("vehicle_id_done", event.event_id)):
            return True
        dw_zones = {z.lower() for z in cam.vehicle_id_driveway_zones}
        in_driveway = bool(dw_zones and any(z.lower() in dw_zones for z in event.zones))
        # Run on end, or early on update for driveway arrival cameras.
        if event.event_type == "update" and not (cam.arrival_context_source and in_driveway):
            return True
        stage_key = (
            ("vehicle_id_end", event.event_id)
            if event.event_type == "end"
            else ("vehicle_id_update", event.event_id)
        )
        if self._action_dedupe.is_seen(stage_key):
            return True
        inflight_key = ("vehicle_id_inflight", event.event_id)
        if not self._action_dedupe.try_reserve(inflight_key):
            return True
        now = time.monotonic()
        if event.event_type != "end":
            last_ts = self._vehicle_id_last_run.get(event.camera, 0.0)
            if last_ts > 0.0 and (now - last_ts) < self.cfg.vehicle_identifier.cooldown_seconds:
                self._action_dedupe.release(inflight_key, mark_seen=False)
                return True
            self._vehicle_id_last_run[event.camera] = now
        self._action_dedupe.mark(stage_key)
        task = asyncio.create_task(
            self._run_vehicle_identification(
                event,
                cam,
                direction=direction,
                entered_driveway=in_driveway,
                inflight_key=inflight_key,
                plate_box_entry=best_plate_entry,
            )
        )
        self._lpr_tasks.add(task)
        task.add_done_callback(self._lpr_tasks.discard)
        return True

    async def _run_vehicle_identification(
        self,
        event: PersonEvent,
        cam: CameraConfig,
        *,
        direction: str,
        entered_driveway: bool,
        inflight_key: tuple[str, ...] | None = None,
        plate_box_entry: (
            tuple[tuple[float, float, float, float], float | None]
            | tuple[tuple[float, float, float, float], float | None, bool, float | None]
            | None
        ) = None,
    ) -> None:
        try:
            if self._action_dedupe.is_seen(("vehicle_id_done", event.event_id)):
                return
            vcfg = self.cfg.vehicle_identifier
            raw_fp = re.sub(r"[^A-Z0-9]", "", (event.license_plate or "").upper())
            frigate_plate = (
                raw_fp
                if (
                    raw_fp
                    and raw_fp not in _NON_PLATE_TOKENS
                    and re.fullmatch(vcfg.plate_regex, raw_fp)
                )
                else ""
            )
            frigate_score = event.license_plate_score
            if self.lpr_vlm_client.is_circuit_open():
                self.metrics.record_suppressed("vlm_circuit_open")
                ident = None
            else:
                try:
                    ident = await self.lpr_vlm_client.identify_vehicle(
                        camera=event.camera,
                        event_id=event.event_id,
                        stream=cam.lpr_vlm_stream or event.camera,
                        box=event.box,
                        label=event.label,
                        snapshot_url=cam.lpr_vlm_snapshot_url,
                        detect_width=cam.detect_width,
                        detect_height=cam.detect_height,
                        scene_context=cam.vehicle_id_scene_context,
                        direction=direction,
                        crop_max_width=vcfg.crop_max_width,
                        crop_max_height=vcfg.crop_max_height,
                        max_tokens=vcfg.max_tokens,
                        plate_regex=vcfg.plate_regex,
                        min_vlm_confidence=vcfg.min_vlm_confidence,
                        allow_vlm_plate=cam.vehicle_id_allow_vlm_plate,
                        stop_event=self._stop_event,
                        on_retry=self.metrics.record_lpr_retry,
                        on_complete=self.metrics.record_lpr_complete,
                    )
                except httpx.HTTPError as exc:
                    self.metrics.errors += 1
                    LOGGER.warning(
                        "[vehicle-id:%s] VLM request failed (%s)",
                        event.camera,
                        type(exc).__name__,
                    )
                    ident = None
                except Exception:
                    self.metrics.errors += 1
                    LOGGER.warning("[vehicle-id:%s] request failed", event.camera, exc_info=True)
                    ident = None

            if self._action_dedupe.is_seen(("vehicle_id_done", event.event_id)):
                return

            vlm_plate = ident.plate if ident is not None else ""
            vlm_conf = ident.plate_confidence if ident is not None else 0.0
            final_plate = ""
            final_conf: float | None = None
            plate_source = ""
            frigate_ok = bool(
                frigate_plate
                and (frigate_score is None or frigate_score >= self.cfg.lpr_vlm.min_frigate_score)
            )
            if frigate_ok and vlm_plate and frigate_plate == vlm_plate:
                final_plate = frigate_plate
                final_conf = max(frigate_score or 0.0, vlm_conf)
                plate_source = "both"
            elif frigate_ok:
                final_plate = frigate_plate
                final_conf = frigate_score
                plate_source = "frigate"
            elif vlm_plate:
                final_plate = vlm_plate
                final_conf = vlm_conf
                plate_source = "vlm"

            ocr_cfg = self.cfg.plate_ocr
            resolved_plate_entry = plate_box_entry
            if resolved_plate_entry is None and event.license_plate_box is not None:
                resolved_plate_entry = (
                    event.license_plate_box,
                    event.license_plate_box_score,
                    event.license_plate_box_from_snapshot,
                    event.snapshot_frame_time,
                )
            if (
                ocr_cfg.enabled
                and resolved_plate_entry is not None
                and (
                    resolved_plate_entry[1] is None
                    or resolved_plate_entry[1] >= ocr_cfg.min_attr_score
                )
            ):
                p_box = resolved_plate_entry[0]
                p_from_snapshot = (
                    bool(resolved_plate_entry[2]) if len(resolved_plate_entry) >= 3 else False
                )
                self.metrics.plate_ocr_requests += 1
                try:
                    ocr_res = await self.plate_ocr_client.read_plate(
                        camera=event.camera,
                        event_id=event.event_id,
                        plate_box=p_box,
                        detect_width=cam.detect_width,
                        detect_height=cam.detect_height,
                        snapshot_url=cam.lpr_vlm_snapshot_url,
                    )
                except Exception:
                    self.metrics.plate_ocr_errors += 1
                    LOGGER.warning("[plate-ocr:%s] failed", event.camera, exc_info=True)
                    ocr_res = None

                if ocr_res is not None:
                    self.metrics.plate_ocr_latency_ms_last = ocr_res.latency_ms
                    if ocr_res.reject_reason == "too_small":
                        self.metrics.plate_ocr_skipped_small += 1
                    elif ocr_res.reject_reason == "unavailable":
                        self.metrics.plate_ocr_errors += 1
                    if ocr_res.accepted:
                        self.metrics.plate_ocr_accepted += 1

                    applied = False
                    if not ocr_res.accepted:
                        ocr_action = f"rejected_{ocr_res.reject_reason or 'unknown'}"
                        if (
                            not ocr_cfg.shadow_mode
                            and ocr_cfg.frigate_min_score_when_rejected is not None
                            and ocr_res.reject_reason in {"low_confidence", "invalid_plate"}
                            and plate_source == "frigate"
                            and (
                                final_conf is None
                                or final_conf < ocr_cfg.frigate_min_score_when_rejected
                            )
                        ):
                            final_plate = ""
                            final_conf = None
                            plate_source = ""
                            ocr_action = f"suppressed_frigate_{ocr_res.reject_reason}"
                            applied = True
                    elif frigate_plate and ocr_res.plate == frigate_plate:
                        ocr_action = "agree"
                        if not ocr_cfg.shadow_mode:
                            final_plate = ocr_res.plate
                            final_conf = max(frigate_score or 0.0, ocr_res.min_char_confidence)
                            plate_source = "both"
                            applied = True
                    elif frigate_plate:
                        if not ocr_cfg.shadow_mode and ocr_cfg.allow_override_frigate:
                            ocr_action = "override"
                            final_plate = ocr_res.plate
                            final_conf = ocr_res.min_char_confidence
                            plate_source = "plate_ocr"
                            applied = True
                        else:
                            ocr_action = "would_override"
                    else:
                        if not ocr_cfg.shadow_mode and ocr_cfg.allow_rescue_missing:
                            ocr_action = "rescue"
                            final_plate = ocr_res.plate
                            final_conf = ocr_res.min_char_confidence
                            plate_source = "plate_ocr"
                            applied = True
                        else:
                            ocr_action = "would_rescue"

                    if ocr_action in {"would_override", "would_rescue", "override", "rescue"}:
                        self.metrics.plate_ocr_shadow_diffs += 1

                    LOGGER.info(
                        "[plate-ocr:%s] event=%s action=%s ocr=%s min_conf=%.3f mean_conf=%.3f size=%dx%d box_from_snapshot=%s frigate=%s(%s)",
                        event.camera,
                        event.event_id,
                        ocr_action,
                        ocr_res.plate or "-",
                        ocr_res.min_char_confidence,
                        ocr_res.mean_char_confidence,
                        ocr_res.raw_plate_width,
                        ocr_res.raw_plate_height,
                        p_from_snapshot,
                        frigate_plate or "-",
                        f"{frigate_score:.3f}" if frigate_score is not None else "-",
                    )

                    self.activity_publisher.publish_event(
                        "lpr",
                        "ocr_shadow",
                        camera=event.camera,
                        severity="info",
                        data={
                            "event_id": event.event_id,
                            "frigate_plate": frigate_plate,
                            "frigate_score": frigate_score,
                            "ocr_plate": ocr_res.plate,
                            "ocr_min_conf": ocr_res.min_char_confidence,
                            "ocr_mean_conf": ocr_res.mean_char_confidence,
                            "raw_plate_w": ocr_res.raw_plate_width,
                            "raw_plate_h": ocr_res.raw_plate_height,
                            "box_from_snapshot": p_from_snapshot,
                            "latency_ms": round(ocr_res.latency_ms, 1),
                            "shadow_mode": ocr_cfg.shadow_mode,
                            "action": ocr_action,
                            "applied": applied,
                        },
                    )

            if ident is None and not final_plate:
                return
            # Only lock vehicle_id_done permanently on end OR once a confirmed plate is obtained.
            if event.event_type == "end" or final_plate:
                self._action_dedupe.mark(("vehicle_id_done", event.event_id))

            if plate_source == "vlm" and ident is not None:
                self.metrics.lpr_vlm_rescued += 1
                lpr_res = LprVlmResult(
                    camera=event.camera,
                    event_id=event.event_id,
                    plate=final_plate,
                    confidence=vlm_conf,
                    latency_ms=ident.latency_ms,
                    crop_size=ident.crop_size,
                    timestamp_iso=ident.timestamp_iso,
                    source=ident.source,
                )
                self._seen_retained_topics.add(self.lpr_publisher.state_topic(event.camera))
                self.lpr_publisher.publish_plate(lpr_res)
                self.activity_publisher.publish_event(
                    "lpr",
                    "rescued",
                    camera=event.camera,
                    severity="info",
                    data={
                        "event_id": event.event_id,
                        "plate": final_plate,
                        "confidence": vlm_conf,
                        "latency_ms": ident.latency_ms,
                        "crop_size": list(ident.crop_size),
                        "source": ident.source,
                    },
                )

            color = ident.color if ident is not None else ""
            make = ident.make if ident is not None else ""
            model = ident.model if ident is not None else ""
            body_style = ident.body_style if ident is not None else ""
            commercial_brand = ident.commercial_brand if ident is not None else ""
            distinguishing_marks = ident.distinguishing_marks if ident is not None else ""
            prose = ident.prose if ident is not None else ""
            ts_iso = ident.timestamp_iso if ident is not None else ""

            memory = await self.vehicle_ledger_client.lookup(
                plate=final_plate,
                color=color,
                make=make,
                model=model,
                body_style=body_style,
                commercial_brand=commercial_brand,
            )
            payload: dict[str, Any] = {
                "event_id": event.event_id,
                "zones": list(event.zones),
                "entered_driveway": entered_driveway,
                "direction": direction,
                "plate": final_plate,
                "plate_confidence": final_conf,
                "plate_source": plate_source,
                "color": color,
                "make": make,
                "model": model,
                "body_style": body_style,
                "commercial_brand": commercial_brand,
                "distinguishing_marks": distinguishing_marks,
                "prose": prose,
                "timestamp": ts_iso,
            }
            if memory is not None:
                payload["memory"] = memory.to_payload_dict()
            self.activity_publisher.publish_event(
                "vehicle",
                "identified",
                camera=event.camera,
                severity="info",
                data=payload,
            )

            if (
                entered_driveway
                and self.state_backend.hydrated
                and self.snapshot().toggles.can_garage_voice()
            ):
                note = format_vehicle_arrival_note(
                    display_name=cam.display_name,
                    label=event.label,
                    plate=final_plate,
                    color=color,
                    make=make,
                    model=model,
                    body_style=body_style,
                    commercial_brand=commercial_brand,
                    memory=memory,
                    entered_driveway=entered_driveway,
                )
                self._last_arrival_context = note
                try:
                    await self.context_sync.push_driveway_arrival(
                        note,
                        ttl_seconds=self.cfg.voice_agent.context_arrival_ttl_seconds,
                    )
                except Exception:
                    self.metrics.errors += 1
                    LOGGER.warning("Failed pushing vehicle arrival context", exc_info=True)
        finally:
            if inflight_key is not None:
                self._action_dedupe.release(inflight_key, mark_seen=False)

    async def _on_person_event(self, event: PersonEvent) -> None:
        self.metrics.events_received += 1
        if not self._maybe_schedule_vehicle_id(event):
            self._maybe_schedule_lpr_vlm(event)
        cam = self.cfg.cameras.get(event.camera)
        if cam is None:
            self.metrics.record_suppressed("unknown_camera")
            return
        if not cam.triage_enabled:
            self.metrics.record_suppressed("triage_disabled")
            return
        if event.event_type != "end" and self._active_session_id is not None:
            async with self._session_lock:
                await self._reconcile_active_session()
        async with self._session_lock:
            active_sid = self._active_session_id
            active_zone = self._active_voice_zone
        decision = evaluate_person_event(
            event,
            self.snapshot(),
            self.cfg,
            active_session_id=active_sid,
            active_voice_zone=active_zone,
            arrival_context=self._last_arrival_context,
            templates=self.templates,
        )
        if decision.suppressed or not decision.actions:
            self.metrics.record_suppressed(decision.reason)
            self.activity_publisher.publish_event(
                "triage",
                "object_evaluated",
                camera=event.camera,
                severity="info",
                data={
                    "event_id": event.event_id,
                    "zones": list(event.zones),
                    "suppressed": True,
                    "reason": decision.reason,
                    "action_types": [],
                },
            )
            if decision.reason == "recognized_resident":
                self.activity_publisher.publish_event(
                    "context",
                    "arrival",
                    camera=event.camera,
                    severity="info",
                    data={
                        "event_id": event.event_id,
                        "zones": list(event.zones),
                        "resident": event.recognized_face,
                        "reason": decision.reason,
                    },
                )
            return
        filtered: list[PolicyAction] = []
        action_keys: list[tuple[str, ...] | None] = []
        reserved_keys: list[tuple[str, ...]] = []
        executed_keys: list[tuple[str, ...]] = []
        try:
            for action in decision.actions:
                if isinstance(action, StopVoiceSessionAction):
                    filtered.append(action)
                    action_keys.append(None)
                    continue
                dedupe_key = (
                    ("alert", event.event_id, type(action).__name__)
                    if isinstance(action, (AnnounceAction, NotifyAction, LightAction))
                    else ("event", event.event_id, type(action).__name__)
                )
                if not self._action_dedupe.try_reserve(dedupe_key):
                    self.metrics.record_suppressed("deduped_event")
                    continue
                filtered.append(action)
                action_keys.append(dedupe_key)
                reserved_keys.append(dedupe_key)
            self.activity_publisher.publish_event(
                "triage",
                "object_evaluated",
                camera=event.camera,
                severity="info" if not filtered else "warning",
                data={
                    "event_id": event.event_id,
                    "zones": list(event.zones),
                    "suppressed": not bool(filtered),
                    "reason": decision.reason if filtered else "deduped_event",
                    "action_types": [type(a).__name__ for a in filtered],
                },
            )
            if filtered:
                executed_keys = await self._execute_actions_split(tuple(filtered), action_keys)
        finally:
            executed_set = set(executed_keys)
            for k in reserved_keys:
                self._action_dedupe.release(k, mark_seen=(k in executed_set))

    async def _on_audio_anomaly(self, event: AudioAnomalyEvent) -> None:
        if not self.is_audio_enabled():
            self.metrics.record_suppressed("audio_disabled")
            return
        snap = self.snapshot()
        cam = self.cfg.cameras.get(event.camera)
        if cam is None:
            self.metrics.record_suppressed("unknown_camera")
            return
        if not (snap.is_secure_or_quiet or cam.audio.always_on):
            self.metrics.record_suppressed("audio_outside_window")
            return
        if await self.voice_client.is_duplex_active():
            self.metrics.record_suppressed("doorbell_duplex_active")
            return
        # Revalidate opt-in toggle after awaiting voice backend before publishing or executing.
        if not self.is_audio_enabled():
            self.metrics.record_suppressed("audio_disabled")
            return
        snap = self.snapshot()

        self.metrics.audio_anomalies += 1
        self._seen_retained_topics.add(self.audio_publisher.state_topic(event.camera))
        self.audio_publisher.publish_anomaly(event)
        audio_data: dict[str, Any] = {
            "transcript": event.transcript,
            "duration_ms": event.duration_ms,
            "vad_peak": event.vad_peak,
            "snapshot_url": event.snapshot_url,
        }
        if event.speech_ms is not None:
            audio_data["speech_ms"] = event.speech_ms
        self.activity_publisher.publish_event(
            "audio",
            "transcript",
            camera=event.camera,
            severity="info",
            data=audio_data,
        )
        decision = evaluate_audio_anomaly(event, snap, self.cfg, templates=self.templates)
        if decision.suppressed:
            self.metrics.record_suppressed(decision.reason)
        await self._execute_actions(decision.actions)

    def _is_action_permitted(self, action: PolicyAction) -> bool:
        """Revalidate state hydration and controlling opt-in toggles right before each write."""
        if isinstance(action, StopVoiceSessionAction):
            return True
        if not self.state_backend.hydrated:
            return False
        snap = self.snapshot()
        if isinstance(action, SetContextAction):
            return snap.toggles.can_garage_voice()
        if isinstance(action, StartVoiceSessionAction):
            if not snap.toggles.can_announce_zone(action.zone_id, self.cfg):
                return False
            if action.trigger_reason == "driveway_person_dwell":
                return snap.can_start_daytime_duplex()
            return True
        if isinstance(action, AnnounceAction):
            if action.required_toggle is not None:
                return snap.toggles.is_toggle_enabled(action.required_toggle)
            return snap.toggles.can_announce_zone(action.zone_id, self.cfg)
        if isinstance(action, NotifyAction):
            if not snap.toggles.can_notify():
                return False
            if action.required_toggle is not None:
                return snap.toggles.is_toggle_enabled(action.required_toggle)
            return True
        if not snap.toggles.can_control_lights():
            return False
        if action.required_toggle is not None:
            return snap.toggles.is_toggle_enabled(action.required_toggle)
        return True

    async def _execute_actions(self, actions: tuple[PolicyAction, ...]) -> None:
        await self._execute_actions_split(actions, [None] * len(actions))

    async def _execute_session_actions_locked(self, actions: tuple[PolicyAction, ...]) -> None:
        for action in actions:
            await self._execute_single_action_locked(action)

    async def _execute_actions_split(
        self,
        actions: tuple[PolicyAction, ...],
        keys: Sequence[tuple[str, ...] | None],
    ) -> list[tuple[str, ...]]:
        """Execute session mutations under _session_lock and slow network I/O outside it."""
        executed_keys: list[tuple[str, ...]] = []
        for action, key in zip(actions, keys, strict=True):
            if isinstance(action, (StartVoiceSessionAction, StopVoiceSessionAction)):
                async with self._session_lock:
                    ok = await self._execute_single_action_locked(action)
            else:
                ok = await self._execute_single_action_unlocked(action)
            if ok and key is not None:
                executed_keys.append(key)
        return executed_keys

    async def _execute_single_action_locked(self, action: PolicyAction) -> bool:
        cam, zone = self._action_target(action)
        action_type = type(action).__name__
        if not self._is_action_permitted(action):
            self.metrics.record_suppressed("action_toggle_or_hydration")
            LOGGER.debug(
                "Suppressed perimeter action %s at execution time (hydrated=%s)",
                action_type,
                self.state_backend.hydrated,
            )
            self.activity_publisher.publish_event(
                "action",
                "suppressed",
                camera=cam,
                severity="info",
                data={
                    "action_type": action_type,
                    "camera": cam,
                    "zone": zone,
                    "reason": "action_toggle_or_hydration",
                },
            )
            return False
        try:
            if isinstance(action, StartVoiceSessionAction):
                resp = await self.voice_client.start_session(
                    zone_id=action.zone_id,
                    event_id=action.event_id,
                    trigger_reason=action.trigger_reason,
                    context=action.context,
                )
                if resp.ok and resp.active_session_id:
                    self._active_session_id = resp.active_session_id
                    self._active_voice_zone = action.zone_id
            elif isinstance(action, StopVoiceSessionAction):
                await self.voice_client.stop_session(action.session_id, reason=action.reason)
                if self._active_session_id == action.session_id:
                    self._active_session_id = None
                    self._active_voice_zone = None
            else:
                return await self._execute_single_action_unlocked(action)
            self.metrics.actions_executed += 1
            self.activity_publisher.publish_event(
                "action",
                "executed",
                camera=cam,
                severity="info",
                data={
                    "action_type": action_type,
                    "camera": cam,
                    "zone": zone,
                },
            )
            return True
        except Exception as exc:
            self.metrics.errors += 1
            LOGGER.exception("Failed executing perimeter action: %s", action_type)
            self.activity_publisher.publish_event(
                "action",
                "failed",
                camera=cam,
                severity="error",
                data={
                    "action_type": action_type,
                    "camera": cam,
                    "zone": zone,
                    "error": str(exc),
                },
            )
            return False

    async def _execute_single_action_unlocked(self, action: PolicyAction) -> bool:
        cam, zone = self._action_target(action)
        action_type = type(action).__name__
        if not self._is_action_permitted(action):
            self.metrics.record_suppressed("action_toggle_or_hydration")
            LOGGER.debug(
                "Suppressed perimeter action %s at execution time (hydrated=%s)",
                action_type,
                self.state_backend.hydrated,
            )
            self.activity_publisher.publish_event(
                "action",
                "suppressed",
                camera=cam,
                severity="info",
                data={
                    "action_type": action_type,
                    "camera": cam,
                    "zone": zone,
                    "reason": "action_toggle_or_hydration",
                },
            )
            return False
        try:
            if isinstance(action, SetContextAction):
                self._last_arrival_context = action.note
                await self.context_sync.push_driveway_arrival(
                    action.note,
                    ttl_seconds=action.ttl_seconds,
                )
            elif isinstance(action, AnnounceAction):
                await self.voice_client.announce(
                    zone_id=action.zone_id,
                    mode=action.mode,
                    text=action.text,
                    directive=action.directive,
                    tone=action.tone,
                    include_snapshot=action.include_snapshot,
                    context=action.context,
                    if_busy=action.if_busy,
                    event_id=action.event_id,
                )
            elif isinstance(action, NotifyAction):
                await self.action_sink.notify(action)
            elif isinstance(action, LightAction):
                await self.action_sink.trigger_lights(action)
            self.metrics.actions_executed += 1
            self.activity_publisher.publish_event(
                "action",
                "executed",
                camera=cam,
                severity="info",
                data={
                    "action_type": action_type,
                    "camera": cam,
                    "zone": zone,
                },
            )
            return True
        except Exception as exc:
            self.metrics.errors += 1
            LOGGER.exception("Failed executing perimeter action: %s", action_type)
            self.activity_publisher.publish_event(
                "action",
                "failed",
                camera=cam,
                severity="error",
                data={
                    "action_type": action_type,
                    "camera": cam,
                    "zone": zone,
                    "error": str(exc),
                },
            )
            return False


def _redact_secret(value: str) -> str:
    return "***REDACTED***" if value else ""


def _require_bearer_auth(expected_token: str, authorization: str | None) -> None:
    """Fail-closed Bearer authentication for HTTP push endpoints."""
    expected = expected_token.strip()
    if not expected:
        raise HTTPException(status_code=401, detail="EVENT_API_TOKEN is not configured")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    provided = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid bearer token")


def run_config_check(settings: Settings | None = None) -> int:
    """Validate Settings, PerimeterConfig, and optional templates.toml; print redacted JSON."""
    cfg_settings: Settings | None = settings
    try:
        if cfg_settings is None:
            cfg_settings = Settings()
        perimeter_cfg = load_perimeter_config(cfg_settings.perimeter_config_path)
        templates_path = cfg_settings.resolved_templates_path()
        templates_cfg = load_templates_config(templates_path)
        backends = _resolve_backend_names(cfg_settings, perimeter_cfg)
    except Exception as exc:
        err_msg = str(exc)
        if cfg_settings is not None:
            for secret in (
                cfg_settings.ha_token.get_secret_value(),
                cfg_settings.mqtt_password.get_secret_value(),
                cfg_settings.event_api_token.get_secret_value(),
                cfg_settings.notification_webhook_token.get_secret_value(),
                cfg_settings.lighting_webhook_token.get_secret_value(),
                cfg_settings.voice_webhook_token.get_secret_value(),
                cfg_settings.snapshot_auth_token.get_secret_value(),
                cfg_settings.signal_number.get_secret_value(),
                cfg_settings.signal_recipients.get_secret_value(),
            ):
                if secret:
                    err_msg = err_msg.replace(secret, "***REDACTED***")
        print(json.dumps({"ok": False, "error": err_msg}, indent=2), file=sys.stderr)
        return 1

    summary = {
        "ok": True,
        "listen_host": cfg_settings.listen_host,
        "listen_port": cfg_settings.listen_port,
        "log_level": cfg_settings.log_level,
        "overlay_dir": str(cfg_settings.overlay_dir) if cfg_settings.overlay_dir else None,
        "perimeter_config_path": str(cfg_settings.perimeter_config_path),
        "templates_path": str(templates_path) if templates_path else None,
        **backends,
        "ha_url": cfg_settings.ha_url,
        "ha_token": _redact_secret(cfg_settings.ha_token.get_secret_value()),
        "mqtt_host": cfg_settings.mqtt_host,
        "mqtt_port": cfg_settings.mqtt_port,
        "mqtt_username": cfg_settings.mqtt_username,
        "mqtt_password": _redact_secret(cfg_settings.mqtt_password.get_secret_value()),
        "event_api_token": _redact_secret(cfg_settings.event_api_token.get_secret_value()),
        "notification_webhook_token": _redact_secret(
            cfg_settings.notification_webhook_token.get_secret_value()
        ),
        "lighting_webhook_token": _redact_secret(
            cfg_settings.lighting_webhook_token.get_secret_value()
        ),
        "voice_webhook_token": _redact_secret(cfg_settings.voice_webhook_token.get_secret_value()),
        "snapshot_auth_token": _redact_secret(cfg_settings.snapshot_auth_token.get_secret_value()),
        "signal_api_url": (
            cfg_settings.signal_api_url.strip()
            or perimeter_cfg.notifications.signal_api_url.strip()
        ),
        "signal_number": _redact_secret(cfg_settings.signal_number.get_secret_value()),
        "signal_recipients": _redact_secret(cfg_settings.signal_recipients.get_secret_value()),
        "cameras": sorted(perimeter_cfg.cameras.keys()),
        "watched_entities_count": len(perimeter_cfg.house.watched_entities()),
        "templates_loaded": templates_path is not None,
        "audio_alert_title_prefix": templates_cfg.audio_alert_title_prefix,
    }
    print(json.dumps(summary, indent=2))
    return 0


def create_app(
    *,
    settings: Settings | None = None,
    config: PerimeterConfig | None = None,
    templates: PerimeterTemplatesConfig | None = None,
) -> FastAPI:
    cfg_settings = settings or Settings()
    perimeter_cfg = config or load_perimeter_config(cfg_settings.perimeter_config_path)
    perimeter_templates = (
        templates
        if templates is not None
        else load_templates_config(cfg_settings.resolved_templates_path())
    )
    supervisor = PerimeterSupervisor(cfg_settings, perimeter_cfg, templates=perimeter_templates)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await supervisor.start()
        try:
            yield
        finally:
            await supervisor.stop()

    app = FastAPI(
        title="home-perimeter-agent",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.supervisor = supervisor

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "ok": True,
            "service": "home-perimeter-agent",
            "version": __version__,
        }

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        if supervisor.backends["state_backend"] == "static":
            state_ok = supervisor.state_backend.connected and supervisor.state_backend.hydrated
        else:
            state_ok = (
                supervisor.state_backend.connected and supervisor.state_backend.hydrated
            ) or not cfg_settings.ha_url
        if supervisor.backends["event_source_backend"] == "webhook":
            mqtt_ok = True
        else:
            mqtt_ok = supervisor.mqtt.connected or not cfg_settings.mqtt_host
        ready = state_ok and mqtt_ok
        worker_status = {
            w.camera: {
                "connected": w.connected,
                "frames_received": w.frames_received,
                "dropped_frames": w.dropped_frames,
                "stream_errors": w.stream_errors,
                "segments_emitted": w.segments_emitted,
                "anomalies_emitted": w.anomalies_emitted,
            }
            for w in supervisor.audio_workers
        }
        payload = {
            "ok": ready,
            "state_backend": supervisor.backends["state_backend"],
            "event_source_backend": supervisor.backends["event_source_backend"],
            "ha_connected": supervisor.state_backend.connected,
            "ha_hydrated": supervisor.state_backend.hydrated,
            "mqtt_connected": supervisor.mqtt.connected,
            "audio_workers": len(supervisor.audio_workers),
            "audio_workers_connected": sum(1 for w in supervisor.audio_workers if w.connected),
            "audio_worker_status": worker_status,
        }
        return JSONResponse(status_code=200 if ready else 503, content=payload)

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics() -> PlainTextResponse:
        body = supervisor.metrics.render_prometheus(
            state_connected=supervisor.state_backend.connected,
            mqtt_connected=supervisor.mqtt.connected,
            audio_workers=supervisor.audio_workers,
        )
        return PlainTextResponse(body, media_type="text/plain; version=0.0.4")

    @app.post("/v1/events/detection")
    async def push_detection_event(
        req: DetectionPushRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_bearer_auth(cfg_settings.event_api_token.get_secret_value(), authorization)
        event = PersonEvent(
            event_id=req.event_id,
            camera=req.camera,
            event_type=req.event_type,
            label=req.label,
            zones=tuple(req.zones),
            dwell_seconds=req.dwell_seconds,
            recognized_face=req.recognized_face,
            license_plate=req.license_plate,
            license_plate_score=req.license_plate_score,
            box=req.box,
        )
        await supervisor._on_person_event(event)
        return {"ok": True, "event_id": req.event_id}

    @app.post("/v1/events/review")
    async def push_review_event(
        req: ReviewPushRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_bearer_auth(cfg_settings.event_api_token.get_secret_value(), authorization)
        review = ReviewEvent(
            review_id=req.review_id,
            camera=req.camera,
            event_type=req.event_type,
            threat_level=req.threat_level,
            title=req.title,
            short_summary=req.short_summary,
            scene=req.scene,
            confidence=req.confidence,
            zones=tuple(req.zones),
            objects=tuple(req.objects),
            event_id=req.event_id,
            severity=req.severity,
        )
        await supervisor._on_review(review)
        return {"ok": True, "review_id": req.review_id}

    @app.post("/v1/state")
    async def push_state_update(
        req: StatePushRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_bearer_auth(cfg_settings.event_api_token.get_secret_value(), authorization)
        if supervisor.static_state is None:
            raise HTTPException(
                status_code=409,
                detail="POST /v1/state requires state.backend='static'",
            )
        changed = await supervisor.static_state.set_states(req.states)
        return {
            "ok": True,
            "changed": changed,
            "context": supervisor.snapshot().format_context_note(),
        }

    return app


def cli(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "config-check":
        raise SystemExit(run_config_check())
    settings = Settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    uvicorn.run(
        create_app(settings=settings),
        host=settings.listen_host,
        port=settings.listen_port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    cli()
