from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any, Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field

LOGGER = logging.getLogger(__name__)

AnnounceMode = Literal["verbatim", "styled"]
AnnounceTone = Literal["friendly", "firm", "neutral"]
IfBusyMode = Literal["skip", "wait"]


class ContextUpdateRequest(BaseModel):
    note: str = Field(default="", max_length=300)
    ttl_seconds: float | None = Field(default=None, gt=0.0, le=86400.0)


class StartSessionRequest(BaseModel):
    zone_id: str | None = None
    event_id: str | None = None
    trigger_reason: str = "external_trigger"
    context: str = Field(default="", max_length=300)


class AnnounceEventRequest(BaseModel):
    zone_id: str | None = None
    mode: AnnounceMode = "verbatim"
    text: str = Field(default="", max_length=1200)
    directive: str = Field(default="", max_length=300)
    tone: AnnounceTone = "neutral"
    include_snapshot: bool = False
    context: str = Field(default="", max_length=300)
    if_busy: IfBusyMode = "skip"
    event_id: str | None = None


class EventActionResponse(BaseModel):
    ok: bool
    active_session_id: str | None = None
    detail: str = ""


class AnnounceActionResponse(BaseModel):
    ok: bool
    announce_id: str | None = None
    zone_id: str = ""
    spoken_text: str = ""
    latency_ms: int = 0
    detail: str = ""


class ZoneStatus(BaseModel):
    zone_id: str
    display_name: str = ""
    priority: int = 0
    capabilities: list[str] = Field(default_factory=list)
    active: bool = False


class ZoneListResponse(BaseModel):
    default_zone_id: str = ""
    active_zone_id: str | None = None
    active_session_id: str | None = None
    zones: list[ZoneStatus] = Field(default_factory=list)


class VoiceAgentClient:
    """Thin async OpenAPI client for home-voice-agent (:8189, Bearer auth)."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str = "",
        timeout_seconds: float = 10.0,
        zones_cache_seconds: float = 1.0,
        on_duplex_check_error: Callable[[], None] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._token = token.strip()
        self._timeout = httpx.Timeout(timeout_seconds)
        self._zones_cache_seconds = zones_cache_seconds
        self._on_duplex_check_error = on_duplex_check_error
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._zones_cache: tuple[float, ZoneListResponse] | None = None

    def _headers(self) -> dict[str, str]:
        if not self._token:
            return {}
        return {"Authorization": f"Bearer {self._token}"}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers=self._headers(),
                timeout=self._timeout,
                limits=httpx.Limits(
                    max_connections=8,
                    max_keepalive_connections=4,
                    keepalive_expiry=4.5,
                ),
                transport=self._transport,
            )
        return self._client

    async def _request_with_stale_socket_retry(
        self,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> httpx.Response:
        client = self._get_client()
        try:
            return await client.request(method, url, **kwargs)
        except httpx.RemoteProtocolError as exc:
            LOGGER.debug("Retrying %s %s after stale keepalive error: %s", method, url, exc)
            return await client.request(method, url, **kwargs)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def put_context(
        self,
        key: str,
        note: str,
        *,
        ttl_seconds: float | None = None,
    ) -> EventActionResponse:
        safe_key = quote(key, safe="")
        body = ContextUpdateRequest(note=note[:300], ttl_seconds=ttl_seconds)
        payload = body.model_dump(exclude_none=True)
        resp = await self._request_with_stale_socket_retry(
            "PUT", f"/v1/context/{safe_key}", json=payload
        )
        resp.raise_for_status()
        return EventActionResponse.model_validate(resp.json())

    async def delete_context(self, key: str) -> EventActionResponse:
        safe_key = quote(key, safe="")
        resp = await self._request_with_stale_socket_retry("DELETE", f"/v1/context/{safe_key}")
        resp.raise_for_status()
        return EventActionResponse.model_validate(resp.json())

    async def start_session(
        self,
        *,
        zone_id: str | None = None,
        event_id: str | None = None,
        trigger_reason: str = "external_trigger",
        context: str = "",
    ) -> EventActionResponse:
        body = StartSessionRequest(
            zone_id=zone_id,
            event_id=event_id,
            trigger_reason=trigger_reason,
            context=context[:300],
        )
        resp = await self._get_client().post(
            "/v1/sessions",
            json=body.model_dump(exclude_none=True),
        )
        resp.raise_for_status()
        self._zones_cache = None
        return EventActionResponse.model_validate(resp.json())

    async def stop_session(
        self,
        session_id: str,
        *,
        reason: str = "external_stop",
    ) -> EventActionResponse:
        safe_id = quote(session_id, safe="")
        resp = await self._get_client().delete(
            f"/v1/sessions/{safe_id}",
            params={"reason": reason},
        )
        resp.raise_for_status()
        self._zones_cache = None
        return EventActionResponse.model_validate(resp.json())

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
        body = AnnounceEventRequest(
            zone_id=zone_id,
            mode=mode,
            text=text[:1200],
            directive=directive[:300],
            tone=tone,
            include_snapshot=include_snapshot,
            context=context[:300],
            if_busy=if_busy,
            event_id=event_id,
        )
        t0 = time.perf_counter()
        resp = await self._get_client().post(
            "/v1/events/announce",
            json=body.model_dump(exclude_none=True),
        )
        resp.raise_for_status()
        elapsed_ms = int((time.perf_counter() - t0) * 1000.0)
        parsed = AnnounceActionResponse.model_validate(resp.json())
        if parsed.latency_ms == 0:
            parsed = parsed.model_copy(update={"latency_ms": elapsed_ms})
        return parsed

    async def get_zones(self, *, use_cache: bool = True) -> ZoneListResponse:
        now = time.monotonic()
        if (
            use_cache
            and self._zones_cache is not None
            and (now - self._zones_cache[0]) < self._zones_cache_seconds
        ):
            return self._zones_cache[1]
        resp = await self._request_with_stale_socket_retry("GET", "/v1/zones")
        resp.raise_for_status()
        parsed = ZoneListResponse.model_validate(resp.json())
        self._zones_cache = (now, parsed)
        return parsed

    async def is_duplex_active(self, *, use_cache: bool = True) -> bool:
        """Return True if any zone currently holds a duplex voice session (fails closed)."""
        try:
            zones = await self.get_zones(use_cache=use_cache)
            return bool(zones.active_session_id)
        except Exception as exc:
            if self._on_duplex_check_error is not None:
                self._on_duplex_check_error()
            LOGGER.warning(
                "Unable to query /v1/zones for duplex status (%s); failing closed",
                exc,
            )
            return True

    async def healthcheck(self) -> bool:
        try:
            resp = await self._request_with_stale_socket_retry("GET", "/healthz")
            return resp.status_code == 200
        except Exception:
            return False

    def debug_summary(self) -> dict[str, Any]:
        return {
            "base_url": self._base_url,
            "auth_configured": bool(self._token),
        }
