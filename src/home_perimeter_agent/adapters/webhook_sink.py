from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from ..ha_client import HomeAssistantClient
from ..triage.notifier import PerimeterNotifier
from ..triage.policy import LightAction, NotifyAction

LOGGER = logging.getLogger(__name__)


class _NotificationDeduper:
    """TTL deduper matching PerimeterNotifier semantics."""

    def __init__(self, dedupe_window_seconds: float) -> None:
        self._dedupe_window = dedupe_window_seconds
        self._last_sent: dict[str, tuple[float, str]] = {}

    def is_duplicate(self, action: NotifyAction) -> bool:
        now = time.monotonic()
        max_age = max(self._dedupe_window, 15.0)
        expired = [tag for tag, (ts, _) in self._last_sent.items() if (now - ts) >= max_age]
        for tag in expired:
            self._last_sent.pop(tag, None)
        prev = self._last_sent.get(action.tag)
        if action.priority == "critical":
            return prev is not None and (now - prev[0]) < 15.0 and prev[1] == action.message
        return prev is not None and (now - prev[0]) < self._dedupe_window

    def mark_sent(self, action: NotifyAction) -> None:
        self._last_sent[action.tag] = (time.monotonic(), action.message)


class HomeAssistantActionSink:
    """ActionSink delegating notifications and lighting calls to Home Assistant."""

    def __init__(self, ha_client: HomeAssistantClient, notifier: PerimeterNotifier) -> None:
        self._ha = ha_client
        self._notifier = notifier

    async def notify(self, action: NotifyAction) -> bool:
        return await self._notifier.dispatch(action)

    async def trigger_lights(self, action: LightAction) -> None:
        if action.entity_ids or action.area_id:
            await self._ha.turn_on_lights(
                entity_ids=list(action.entity_ids) if action.entity_ids else None,
                area_id=action.area_id,
                brightness_pct=action.brightness_pct,
            )
        if action.warm_leds_switch:
            await self._ha.turn_on_switch(action.warm_leds_switch)

    async def aclose(self) -> None:
        await self._notifier.aclose()


class LogActionSink:
    """Dependency-free ActionSink that emits structured log records only."""

    def __init__(self, *, dedupe_window_seconds: float = 120.0) -> None:
        self._deduper = _NotificationDeduper(dedupe_window_seconds)

    async def notify(self, action: NotifyAction) -> bool:
        if self._deduper.is_duplicate(action):
            return False
        LOGGER.info(
            "[notify:log] priority=%s camera=%s tag=%s title=%s",
            action.priority,
            action.camera,
            action.tag,
            action.title,
        )
        self._deduper.mark_sent(action)
        return True

    async def trigger_lights(self, action: LightAction) -> None:
        LOGGER.info(
            "[lights:log] entities=%s area=%s switch=%s brightness=%s",
            list(action.entity_ids),
            action.area_id,
            action.warm_leds_switch,
            action.brightness_pct,
        )

    async def aclose(self) -> None:
        return None


class WebhookActionSink:
    """Generic HTTP JSON webhook ActionSink for notifications and/or lighting."""

    def __init__(
        self,
        *,
        notify_webhook_url: str = "",
        notify_token: str = "",
        lighting_webhook_url: str = "",
        lighting_token: str = "",
        dedupe_window_seconds: float = 120.0,
        timeout_seconds: float = 10.0,
        fallback_sink: Any | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._notify_url = notify_webhook_url.strip()
        self._notify_token = notify_token.strip()
        self._lighting_url = lighting_webhook_url.strip()
        self._lighting_token = lighting_token.strip()
        self._deduper = _NotificationDeduper(dedupe_window_seconds)
        self._fallback = fallback_sink
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            transport=transport,
        )

    def _auth_headers(self, token: str) -> dict[str, str]:
        if not token:
            return {"Content-Type": "application/json"}
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }

    async def notify(self, action: NotifyAction) -> bool:
        if not self._notify_url:
            if self._fallback is not None:
                return bool(await self._fallback.notify(action))
            return False
        if self._deduper.is_duplicate(action):
            LOGGER.debug("Deduped webhook notification tag=%s", action.tag)
            return False
        payload: dict[str, Any] = {
            "tag": action.tag,
            "title": action.title,
            "message": action.message,
            "priority": action.priority,
            "channels": list(action.channels),
            "camera": action.camera,
            "event_id": action.event_id,
            "snapshot_url": action.snapshot_url,
            "clip_url": action.clip_url,
        }
        resp = await self._client.post(
            self._notify_url,
            json=payload,
            headers=self._auth_headers(self._notify_token),
        )
        resp.raise_for_status()
        self._deduper.mark_sent(action)
        return True

    async def trigger_lights(self, action: LightAction) -> None:
        if not self._lighting_url:
            if self._fallback is not None:
                await self._fallback.trigger_lights(action)
            return
        payload: dict[str, Any] = {
            "entity_ids": list(action.entity_ids),
            "area_id": action.area_id,
            "warm_leds_switch": action.warm_leds_switch,
            "brightness_pct": action.brightness_pct,
        }
        resp = await self._client.post(
            self._lighting_url,
            json=payload,
            headers=self._auth_headers(self._lighting_token),
        )
        resp.raise_for_status()

    async def aclose(self) -> None:
        try:
            await self._client.aclose()
        finally:
            if self._fallback is not None:
                await self._fallback.aclose()


class CompositeActionSink:
    """Combines independent notification and lighting ActionSink instances."""

    def __init__(self, *, notify_sink: Any, lighting_sink: Any) -> None:
        self._notify_sink = notify_sink
        self._lighting_sink = lighting_sink

    async def notify(self, action: NotifyAction) -> bool:
        return bool(await self._notify_sink.notify(action))

    async def trigger_lights(self, action: LightAction) -> None:
        await self._lighting_sink.trigger_lights(action)

    async def aclose(self) -> None:
        try:
            await self._notify_sink.aclose()
        finally:
            if self._lighting_sink is not self._notify_sink:
                await self._lighting_sink.aclose()
