from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse

from . import __version__
from .audio_sentinel.mqtt_publisher import AudioMqttPublisher
from .audio_sentinel.stream_worker import CameraAudioStreamWorker
from .audio_sentinel.stt_client import GraniteSttClient
from .audio_sentinel.vad import try_create_silero_vad_gate
from .ha_client import HomeAssistantClient
from .settings import PerimeterConfig, Settings, load_perimeter_config
from .triage.context_sync import ContextSync
from .triage.mqtt_consumer import FrigateMqttConsumer
from .triage.notifier import PerimeterNotifier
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
from .voice_agent_client import VoiceAgentClient

LOGGER = logging.getLogger(__name__)


@dataclass
class AgentMetrics:
    reviews_received: int = 0
    events_received: int = 0
    audio_anomalies: int = 0
    actions_executed: int = 0
    actions_suppressed: int = 0
    errors: int = 0
    extra: dict[str, int] = field(default_factory=dict)

    def render_prometheus(self, *, ha_connected: bool, mqtt_connected: bool) -> str:
        lines = [
            "# HELP perimeter_ha_connected Home Assistant WebSocket connection state.",
            "# TYPE perimeter_ha_connected gauge",
            f"perimeter_ha_connected {1 if ha_connected else 0}",
            "# HELP perimeter_mqtt_connected MQTT broker connection state.",
            "# TYPE perimeter_mqtt_connected gauge",
            f"perimeter_mqtt_connected {1 if mqtt_connected else 0}",
            "# HELP perimeter_reviews_received_total Total Frigate review messages received.",
            "# TYPE perimeter_reviews_received_total counter",
            f"perimeter_reviews_received_total {self.reviews_received}",
            "# HELP perimeter_events_received_total Total Frigate object events received.",
            "# TYPE perimeter_events_received_total counter",
            f"perimeter_events_received_total {self.events_received}",
            "# HELP perimeter_audio_anomalies_total Total verified audio anomaly alerts.",
            "# TYPE perimeter_audio_anomalies_total counter",
            f"perimeter_audio_anomalies_total {self.audio_anomalies}",
            "# HELP perimeter_actions_executed_total Total policy actions executed.",
            "# TYPE perimeter_actions_executed_total counter",
            f"perimeter_actions_executed_total {self.actions_executed}",
            "# HELP perimeter_errors_total Total runtime errors.",
            "# TYPE perimeter_errors_total counter",
            f"perimeter_errors_total {self.errors}",
        ]
        return "\n".join(lines) + "\n"


class PerimeterSupervisor:
    """Coordinates HA WS mirror, MQTT triage, audio sentinel workers, and actions."""

    def __init__(self, settings: Settings, cfg: PerimeterConfig) -> None:
        self.settings = settings
        self.cfg = cfg
        self.metrics = AgentMetrics()
        self._stop_event = asyncio.Event()
        self._tasks: list[asyncio.Task[Any]] = []
        self._active_session_id: str | None = None
        self._active_voice_zone: str | None = None
        self._last_arrival_context: str = ""

        self.voice_client = VoiceAgentClient(
            cfg.voice_agent.base_url,
            token=settings.event_api_token.get_secret_value(),
            timeout_seconds=cfg.voice_agent.timeout_seconds,
            zones_cache_seconds=cfg.voice_agent.zones_cache_seconds,
        )
        self.context_sync = ContextSync(self.voice_client, cfg)
        self.ha_client = HomeAssistantClient(
            settings.ha_url,
            settings.ha_token.get_secret_value(),
            watched_entities=cfg.house.watched_entities(),
            on_state_change=self._on_ha_state_change,
        )
        self.notifier = PerimeterNotifier(self.ha_client, cfg.notifications)
        self.mqtt = FrigateMqttConsumer(
            host=settings.mqtt_host,
            port=settings.mqtt_port,
            username=settings.mqtt_username,
            password=settings.mqtt_password.get_secret_value(),
            client_id=settings.mqtt_client_id,
            on_review=self._on_review,
            on_event=self._on_person_event,
        )
        self.audio_publisher = AudioMqttPublisher(
            self.mqtt.publish,
            mqtt_prefix=cfg.audio_sentinel.mqtt_prefix,
            discovery_prefix=cfg.audio_sentinel.ha_discovery_prefix,
        )
        self.stt_client = GraniteSttClient(
            cfg.stt.base_url,
            model_id=cfg.stt.model_id,
            timeout_seconds=cfg.stt.timeout_seconds,
            min_words=cfg.stt.min_words,
            doorbell_busy_check=self.voice_client.is_duplex_active,
        )
        self.audio_workers: list[CameraAudioStreamWorker] = []

    def snapshot(self) -> HouseSnapshot:
        return HouseSnapshot.from_store(self.ha_client.store, self.cfg)

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self._stop_event.clear()
        self.mqtt.start(loop)
        self._tasks.append(asyncio.create_task(self.ha_client.run_ws_loop(self._stop_event)))

        for cam_id, cam_cfg in self.cfg.cameras.items():
            if not cam_cfg.audio.enabled:
                continue
            vad_gate = try_create_silero_vad_gate(model_path=self.settings.silero_vad_model_path)
            if vad_gate is None:
                LOGGER.warning("Skipping audio worker for %s (Silero VAD unavailable)", cam_id)
                continue
            self.audio_publisher.publish_discovery(cam_id, cam_cfg.display_name)
            worker = CameraAudioStreamWorker(
                camera=cam_id,
                cam_cfg=cam_cfg,
                audio_cfg=self.cfg.audio_sentinel,
                vad_gate=vad_gate,
                stt_client=self.stt_client,
                is_window_active=lambda: (
                    self.snapshot().toggles.can_audio_sentinel()
                    and self.snapshot().is_secure_or_quiet
                ),
                on_anomaly=self._on_audio_anomaly,
            )
            self.audio_workers.append(worker)
            self._tasks.append(asyncio.create_task(worker.run(self._stop_event)))

    async def stop(self) -> None:
        self._stop_event.set()
        self.mqtt.stop()
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._tasks.clear()
        await self.stt_client.aclose()
        await self.voice_client.aclose()
        await self.ha_client.aclose()

    async def _on_ha_state_change(
        self,
        entity_id: str,
        _old_state: str | None,
        new_state: str | None,
    ) -> None:
        snap = self.snapshot()
        try:
            await self.context_sync.sync_house_state(snap)
        except Exception:
            self.metrics.errors += 1
            LOGGER.debug("Failed syncing house_state to home-voice-agent", exc_info=True)

        if entity_id == self.cfg.house.garage_door_entity:
            decision = evaluate_garage_door_change(
                new_state,
                active_session_id=self._active_session_id,
                active_voice_zone=self._active_voice_zone,
            )
            await self._execute_actions(decision.actions)

    async def _on_review(self, event: ReviewEvent) -> None:
        self.metrics.reviews_received += 1
        decision = evaluate_review(event, self.snapshot(), self.cfg)
        if decision.suppressed:
            self.metrics.actions_suppressed += 1
        await self._execute_actions(decision.actions)

    async def _on_person_event(self, event: PersonEvent) -> None:
        self.metrics.events_received += 1
        decision = evaluate_person_event(
            event,
            self.snapshot(),
            self.cfg,
            active_session_id=self._active_session_id,
            active_voice_zone=self._active_voice_zone,
            arrival_context=self._last_arrival_context,
        )
        if decision.suppressed:
            self.metrics.actions_suppressed += 1
        await self._execute_actions(decision.actions)

    async def _on_audio_anomaly(self, event: AudioAnomalyEvent) -> None:
        self.metrics.audio_anomalies += 1
        self.audio_publisher.publish_anomaly(event)
        decision = evaluate_audio_anomaly(event, self.snapshot(), self.cfg)
        if decision.suppressed:
            self.metrics.actions_suppressed += 1
        await self._execute_actions(decision.actions)

    async def _execute_actions(self, actions: tuple[PolicyAction, ...]) -> None:
        for action in actions:
            try:
                if isinstance(action, SetContextAction):
                    self._last_arrival_context = action.note
                    await self.context_sync.push_driveway_arrival(
                        action.note,
                        ttl_seconds=action.ttl_seconds,
                    )
                elif isinstance(action, StartVoiceSessionAction):
                    resp = await self.voice_client.start_session(
                        zone_id=action.zone_id,
                        event_id=action.event_id,
                        source=action.source,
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
                    await self.notifier.dispatch(action)
                elif isinstance(action, LightAction):
                    if action.entity_ids or action.area_id:
                        await self.ha_client.turn_on_lights(
                            entity_ids=list(action.entity_ids) if action.entity_ids else None,
                            area_id=action.area_id,
                            brightness_pct=action.brightness_pct,
                        )
                    if action.warm_leds_switch:
                        await self.ha_client.turn_on_switch(action.warm_leds_switch)
                self.metrics.actions_executed += 1
            except Exception:
                self.metrics.errors += 1
                LOGGER.exception("Failed executing perimeter action: %s", action)


def create_app(
    *,
    settings: Settings | None = None,
    config: PerimeterConfig | None = None,
) -> FastAPI:
    cfg_settings = settings or Settings()
    perimeter_cfg = config or load_perimeter_config(cfg_settings.perimeter_config_path)
    supervisor = PerimeterSupervisor(cfg_settings, perimeter_cfg)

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
        ha_ok = supervisor.ha_client.connected or not cfg_settings.ha_url
        mqtt_ok = supervisor.mqtt.connected or not cfg_settings.mqtt_host
        ready = ha_ok and mqtt_ok
        payload = {
            "ok": ready,
            "ha_connected": supervisor.ha_client.connected,
            "ha_hydrated": supervisor.ha_client.hydrated,
            "mqtt_connected": supervisor.mqtt.connected,
            "audio_workers": len(supervisor.audio_workers),
        }
        return JSONResponse(status_code=200 if ready else 503, content=payload)

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics() -> PlainTextResponse:
        body = supervisor.metrics.render_prometheus(
            ha_connected=supervisor.ha_client.connected,
            mqtt_connected=supervisor.mqtt.connected,
        )
        return PlainTextResponse(body, media_type="text/plain; version=0.0.4")

    return app


def cli() -> None:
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
