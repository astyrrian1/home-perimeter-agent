from __future__ import annotations

import logging
from typing import Any

import httpx

from ..voice_agent_client import (
    AnnounceActionResponse,
    AnnounceMode,
    AnnounceTone,
    EventActionResponse,
    IfBusyMode,
    ZoneListResponse,
)

LOGGER = logging.getLogger(__name__)


class NullVoiceBackend:
    """No-op VoiceBackend for standalone operation without a speech/voice server."""

    async def put_context(
        self,
        key: str,
        note: str,
        *,
        ttl_seconds: float | None = None,
    ) -> EventActionResponse:
        del key, note, ttl_seconds
        return EventActionResponse(ok=True, detail="voice_backend_disabled")

    async def start_session(
        self,
        *,
        zone_id: str | None = None,
        event_id: str | None = None,
        trigger_reason: str = "external_trigger",
        context: str = "",
    ) -> EventActionResponse:
        del zone_id, event_id, trigger_reason, context
        return EventActionResponse(ok=True, detail="voice_backend_disabled")

    async def stop_session(
        self,
        session_id: str,
        *,
        reason: str = "external_stop",
    ) -> EventActionResponse:
        del session_id, reason
        return EventActionResponse(ok=True, detail="voice_backend_disabled")

    async def announce(
        self,
        *,
        zone_id: str | None = None,
        mode: AnnounceMode = "verbatim",
        text: str = "",
        directive: str = "",
        tone: AnnounceTone = "neutral",
        include_snapshot: bool = False,
        context: str = "",
        if_busy: IfBusyMode = "skip",
        event_id: str | None = None,
    ) -> AnnounceActionResponse:
        del mode, text, directive, tone, include_snapshot, context, if_busy, event_id
        return AnnounceActionResponse(
            ok=True,
            zone_id=zone_id or "",
            detail="voice_backend_disabled",
        )

    async def get_zones(self, *, use_cache: bool = True) -> ZoneListResponse:
        del use_cache
        return ZoneListResponse()

    async def is_duplex_active(self, *, use_cache: bool = True) -> bool:
        del use_cache
        return False

    async def aclose(self) -> None:
        return None


class WebhookVoiceBackend:
    """Generic HTTP JSON webhook VoiceBackend for custom TTS/intercom integrations."""

    def __init__(
        self,
        webhook_url: str,
        *,
        token: str = "",
        timeout_seconds: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._url = webhook_url.strip()
        self._token = token.strip()
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            transport=transport,
        )

    def _headers(self) -> dict[str, str]:
        if not self._token:
            return {"Content-Type": "application/json"}
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._token}",
        }

    async def _post(self, payload: dict[str, Any]) -> bool:
        if not self._url:
            LOGGER.warning("WebhookVoiceBackend skipped call (webhook_url unset)")
            return False
        resp = await self._client.post(self._url, json=payload, headers=self._headers())
        resp.raise_for_status()
        return True

    async def put_context(
        self,
        key: str,
        note: str,
        *,
        ttl_seconds: float | None = None,
    ) -> EventActionResponse:
        sent = await self._post(
            {
                "action": "context",
                "key": key,
                "note": note[:300],
                "ttl_seconds": ttl_seconds,
            }
        )
        return EventActionResponse(
            ok=sent,
            detail="webhook_sent" if sent else "webhook_url_unset",
        )

    async def start_session(
        self,
        *,
        zone_id: str | None = None,
        event_id: str | None = None,
        trigger_reason: str = "external_trigger",
        context: str = "",
    ) -> EventActionResponse:
        sent = await self._post(
            {
                "action": "start_session",
                "zone_id": zone_id,
                "event_id": event_id,
                "trigger_reason": trigger_reason,
                "context": context[:300],
            }
        )
        return EventActionResponse(
            ok=sent,
            detail="webhook_sent" if sent else "webhook_url_unset",
        )

    async def stop_session(
        self,
        session_id: str,
        *,
        reason: str = "external_stop",
    ) -> EventActionResponse:
        sent = await self._post(
            {
                "action": "stop_session",
                "session_id": session_id,
                "reason": reason,
            }
        )
        return EventActionResponse(
            ok=sent,
            detail="webhook_sent" if sent else "webhook_url_unset",
        )

    async def announce(
        self,
        *,
        zone_id: str | None = None,
        mode: AnnounceMode = "verbatim",
        text: str = "",
        directive: str = "",
        tone: AnnounceTone = "neutral",
        include_snapshot: bool = False,
        context: str = "",
        if_busy: IfBusyMode = "skip",
        event_id: str | None = None,
    ) -> AnnounceActionResponse:
        sent = await self._post(
            {
                "action": "announce",
                "zone_id": zone_id,
                "mode": mode,
                "text": text[:1200],
                "directive": directive[:300],
                "tone": tone,
                "include_snapshot": include_snapshot,
                "context": context[:300],
                "if_busy": if_busy,
                "event_id": event_id,
            }
        )
        return AnnounceActionResponse(
            ok=sent,
            zone_id=zone_id or "",
            detail="webhook_sent" if sent else "webhook_url_unset",
        )

    async def get_zones(self, *, use_cache: bool = True) -> ZoneListResponse:
        del use_cache
        return ZoneListResponse()

    async def is_duplex_active(self, *, use_cache: bool = True) -> bool:
        del use_cache
        return False

    async def aclose(self) -> None:
        await self._client.aclose()
