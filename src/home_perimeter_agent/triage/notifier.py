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

    def _prune_expired(self, now: float) -> None:
        max_age = max(self._cfg.dedupe_window_seconds, 15.0)
        expired = [tag for tag, (ts, _) in self._last_sent.items() if (now - ts) >= max_age]
        for tag in expired:
            self._last_sent.pop(tag, None)

    def _is_duplicate(self, action: NotifyAction) -> bool:
        now = time.monotonic()
        self._prune_expired(now)
        # Critical alerts always bypass suppression if message changed; same tag+priority deduped.
        if action.priority == "critical":
            prev = self._last_sent.get(action.tag)
            if prev is not None and (now - prev[0]) < 15.0 and prev[1] == action.message:
                return True
            self._last_sent[action.tag] = (now, action.message)
            return False

        prev = self._last_sent.get(action.tag)
        if prev is not None and (now - prev[0]) < self._cfg.dedupe_window_seconds:
            return True
        self._last_sent[action.tag] = (now, action.message)
        return False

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
        if self._is_duplicate(action):
            LOGGER.debug("Deduped notification tag=%s", action.tag)
            return False

        if "mobile" in action.channels and self._cfg.mobile_service:
            await self._ha.send_notification(
                self._cfg.mobile_service,
                title=action.title,
                message=action.message,
                data=self.build_mobile_data(action),
            )

        if "signal" in action.channels and self._cfg.signal_service:
            await self._ha.send_notification(
                self._cfg.signal_service,
                title=action.title,
                message=self.build_signal_message(action),
            )
        return True
