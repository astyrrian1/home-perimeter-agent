from __future__ import annotations

import base64
import logging
import time
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

import httpx

from ..ha_client import HomeAssistantClient
from ..settings import NotificationsConfig
from .policy import NotifyAction

LOGGER = logging.getLogger(__name__)


def _is_absolute_http_url(url: str | None) -> bool:
    if not url:
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _detect_image_mime(data: bytes, content_type: str = "") -> tuple[str, str] | None:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", "jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", "png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", "webp"
    ct = content_type.split(";", 1)[0].strip().lower()
    if ct == "image/jpeg":
        return "image/jpeg", "jpg"
    if ct == "image/png":
        return "image/png", "png"
    if ct == "image/webp":
        return "image/webp", "webp"
    return None


class PerimeterNotifier:
    """Deduplicated HA mobile push and Signal dispatcher."""

    def __init__(
        self,
        ha_client: HomeAssistantClient,
        cfg: NotificationsConfig,
        *,
        signal_api_url: str = "",
        signal_number: str = "",
        signal_recipients: Sequence[str] = (),
        signal_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._ha = ha_client
        self._cfg = cfg
        self._signal_api_url = (signal_api_url or cfg.signal_api_url).strip().rstrip("/")
        self._signal_number = signal_number.strip()
        self._signal_recipients = tuple(r.strip() for r in signal_recipients if r and r.strip())
        self._signal_transport = signal_transport
        self._signal_client: httpx.AsyncClient | None = None
        self._last_sent: dict[str, tuple[float, str]] = {}
        self._in_flight_tags: set[str] = set()

    def _has_direct_signal(self) -> bool:
        return bool(self._signal_api_url and self._signal_number and self._signal_recipients)

    def _get_signal_client(self) -> httpx.AsyncClient:
        if self._signal_client is None:
            self._signal_client = httpx.AsyncClient(
                timeout=httpx.Timeout(15.0),
                limits=httpx.Limits(
                    max_connections=4,
                    max_keepalive_connections=2,
                    keepalive_expiry=4.5,
                ),
                transport=self._signal_transport,
            )
        return self._signal_client

    async def aclose(self) -> None:
        if self._signal_client is not None:
            await self._signal_client.aclose()
            self._signal_client = None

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

    def build_signal_message(self, action: NotifyAction, *, snapshot_attached: bool = False) -> str:
        lines = [f"{action.title}\n{action.message}"]
        if not snapshot_attached and _is_absolute_http_url(action.snapshot_url):
            lines.append(f"Snapshot: {action.snapshot_url}")
        if _is_absolute_http_url(action.clip_url):
            lines.append(f"Clip: {action.clip_url}")
        return "\n".join(lines)

    async def _fetch_signal_attachment(self, snapshot_url: str | None) -> str | None:
        if not snapshot_url or not self._cfg.signal_attach_snapshots:
            return None
        max_bytes = self._cfg.signal_max_attachment_bytes
        timeout_s = self._cfg.signal_snapshot_timeout_seconds
        try:
            if snapshot_url.startswith("/"):
                data, content_type = await self._ha.fetch_bytes(
                    snapshot_url,
                    timeout_seconds=timeout_s,
                    max_bytes=max_bytes,
                )
            elif _is_absolute_http_url(snapshot_url):
                client = self._get_signal_client()
                timeout = httpx.Timeout(timeout_s)
                try:
                    resp = await client.get(snapshot_url, timeout=timeout)
                except httpx.RemoteProtocolError:
                    resp = await client.get(snapshot_url, timeout=timeout)
                resp.raise_for_status()
                content_len_hdr = resp.headers.get("content-length")
                if (
                    content_len_hdr
                    and content_len_hdr.strip().isdigit()
                    and int(content_len_hdr) > max_bytes
                ):
                    raise ValueError(f"Snapshot exceeds max_bytes ({max_bytes})")
                data = resp.content
                if len(data) > max_bytes:
                    raise ValueError(f"Snapshot exceeds max_bytes ({max_bytes})")
                content_type = resp.headers.get("content-type", "")
            else:
                return None
            mime_info = _detect_image_mime(data, content_type)
            if mime_info is None:
                LOGGER.warning("Skipping non-image Signal snapshot attachment")
                return None
            mime, ext = mime_info
            encoded = base64.b64encode(data).decode("ascii")
            return f"data:{mime};filename=snapshot.{ext};base64,{encoded}"
        except Exception as exc:
            LOGGER.warning("Failed fetching Signal snapshot attachment (%s)", type(exc).__name__)
            return None

    async def _send_signal_direct(self, action: NotifyAction) -> None:
        attachment = await self._fetch_signal_attachment(action.snapshot_url)
        message = self.build_signal_message(action, snapshot_attached=(attachment is not None))
        payload: dict[str, Any] = {
            "message": message,
            "number": self._signal_number,
            "recipients": list(self._signal_recipients),
        }
        if attachment is not None:
            payload["base64_attachments"] = [attachment]
        url = f"{self._signal_api_url}/v2/send"
        client = self._get_signal_client()
        try:
            resp = await client.post(url, json=payload, timeout=httpx.Timeout(15.0))
        except httpx.RemoteProtocolError:
            resp = await client.post(url, json=payload, timeout=httpx.Timeout(15.0))
        resp.raise_for_status()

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

            if "signal" in action.channels and (
                self._has_direct_signal() or self._cfg.signal_service
            ):
                attempted += 1
                if self._has_direct_signal():
                    try:
                        await self._send_signal_direct(action)
                        succeeded += 1
                    except Exception as exc:
                        last_exc = exc
                        if self._cfg.signal_service:
                            LOGGER.warning(
                                "Direct Signal API failed for tag=%s (%s); falling back to %s",
                                action.tag,
                                type(exc).__name__,
                                self._cfg.signal_service,
                            )
                            try:
                                await self._ha.send_notification(
                                    self._cfg.signal_service,
                                    title=action.title,
                                    message=self.build_signal_message(
                                        action, snapshot_attached=False
                                    ),
                                )
                                succeeded += 1
                            except Exception as fallback_exc:
                                last_exc = fallback_exc
                                LOGGER.warning(
                                    "Signal notification fallback failed for tag=%s (%s)",
                                    action.tag,
                                    fallback_exc,
                                )
                        else:
                            LOGGER.warning(
                                "Direct Signal API failed for tag=%s (%s)",
                                action.tag,
                                type(exc).__name__,
                            )
                elif self._cfg.signal_service:
                    try:
                        await self._ha.send_notification(
                            self._cfg.signal_service,
                            title=action.title,
                            message=self.build_signal_message(action, snapshot_attached=False),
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
