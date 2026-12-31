from __future__ import annotations

import logging
import time
from typing import Any

from ..ha_client import HomeAssistantClient
from ..settings import NotificationsConfig
from .policy import NotifyAction

LOGGER = logging.getLogger(__name__)


class PerimeterNotifier:
    """Deduplicated HA mobile push and Signal dispatcher."""

    def __init__(self, ha_client: HomeAssistantClient, cfg: NotificationsConfig) -> None:
        self._ha = ha_client
        self._cfg = cfg
        self._last_sent: dict[str, tuple[float, str]] = {}
        self._in_flight_tags: set[str] = set()

    def _prune_expired(self, now: float) -> None:
        max_age = max(self._cfg.dedupe_window_seconds, 15.0)
        expired = [tag for tag, (ts, _) in self._last_sent.items() if (now - ts) >= max_age]
        for tag in expired:
            self._last_sent.pop(tag, None)

    def _is_duplicate(self, action: NotifyAction, now: float) -> bool:
        self._prune_expired(now)
        prev = self._last_sent.get(action.tag)
        if prev is None:
            return False
        if action.priority == "critical":
            return (now - prev[0]) < 15.0 and prev[1] == action.message
        return (now - prev[0]) < self._cfg.dedupe_window_seconds

    def _mark_sent(self, action: NotifyAction, now: float) -> None:
        self._last_sent[action.tag] = (now, action.message)

    def build_mobile_data(self, action: NotifyAction) -> dict[str, Any]:
        data: dict[str, Any] = {
            "tag": action.tag,
            "channel": "perimeter_alerts",
            "group": "perimeter",
        }
        if action.priority == "critical":
            data["ttl"] = 0
            data["priority"] = "high"
            data["importance"] = "max"
            data["push"] = {"interruption-level": "critical"}
        elif action.priority == "high":
            data["ttl"] = 0
            data["priority"] = "high"
            data["importance"] = "high"
            data["push"] = {"interruption-level": "time-sensitive"}
        else:
            data["importance"] = "default"

        if action.snapshot_url:
            data["image"] = action.snapshot_url
        if action.clip_url:
            data["actions"] = [
                {
                    "action": "URI",
                    "title": "View Clip",
                    "uri": action.clip_url,
                }
            ]
        return data

    def build_signal_message(self, action: NotifyAction) -> str:
        lines = [f"{action.title}\n{action.message}"]
        if action.snapshot_url:
            lines.append(f"Snapshot: {action.snapshot_url}")
        if action.clip_url:
            lines.append(f"Clip: {action.clip_url}")
        return "\n".join(lines)

    async def dispatch(self, action: NotifyAction) -> bool:
        now = time.monotonic()
        if self._is_duplicate(action, now) or action.tag in self._in_flight_tags:
            LOGGER.debug("Deduped notification tag=%s", action.tag)
            return False

        self._in_flight_tags.add(action.tag)
        attempted = 0
        succeeded = 0
        last_exc: Exception | None = None
        try:
            if "mobile" in action.channels and self._cfg.mobile_service:
                attempted += 1
                try:
                    await self._ha.send_notification(
                        self._cfg.mobile_service,
                        title=action.title,
                        message=action.message,
                        data=self.build_mobile_data(action),
                    )
                    succeeded += 1
                except Exception as exc:
                    last_exc = exc
                    LOGGER.warning(
                        "Mobile notification failed for tag=%s (%s); continuing to remaining channels",
                        action.tag,
                        exc,
                    )

            if "signal" in action.channels and self._cfg.signal_service:
                attempted += 1
                try:
                    await self._ha.send_notification(
                        self._cfg.signal_service,
                        title=action.title,
                        message=self.build_signal_message(action),
                    )
                    succeeded += 1
                except Exception as exc:
                    last_exc = exc
                    LOGGER.warning(
                        "Signal notification failed for tag=%s (%s)",
                        action.tag,
                        exc,
                    )

            if attempted == 0:
                return False
            if succeeded == 0 and last_exc is not None:
                raise last_exc
            self._mark_sent(action, now)
            return True
        finally:
            self._in_flight_tags.discard(action.tag)
