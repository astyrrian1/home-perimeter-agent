from __future__ import annotations

import asyncio
from typing import Protocol

from ..ha_client import EntityStateStore
from ..triage.policy import LightAction, NotifyAction
from ..voice_agent_client import (
    AnnounceActionResponse,
    AnnounceMode,
    AnnounceTone,
    EventActionResponse,
    IfBusyMode,
    ZoneListResponse,
)


class StateBackend(Protocol):
    """Protocol for house-state mirrors (Home Assistant WS, static/HTTP push, etc.)."""

    @property
    def connected(self) -> bool: ...

    @property
    def hydrated(self) -> bool: ...

    @property
    def store(self) -> EntityStateStore: ...

    async def run_loop(self, stop_event: asyncio.Event) -> None: ...

    async def aclose(self) -> None: ...


class ActionSink(Protocol):
    """Protocol for dispatching notifications and lighting actions."""

    async def notify(self, action: NotifyAction) -> bool: ...

    async def trigger_lights(self, action: LightAction) -> None: ...

    async def aclose(self) -> None: ...


class VoiceBackend(Protocol):
    """Protocol for optional speech/announcement backends."""

    async def put_context(
        self,
        key: str,
        note: str,
        *,
        ttl_seconds: float | None = None,
    ) -> EventActionResponse: ...

    async def start_session(
        self,
        *,
        zone_id: str | None = None,
        event_id: str | None = None,
        trigger_reason: str = "external_trigger",
        context: str = "",
    ) -> EventActionResponse: ...

    async def stop_session(
        self,
        session_id: str,
        *,
        reason: str = "external_stop",
    ) -> EventActionResponse: ...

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
    ) -> AnnounceActionResponse: ...

    async def get_zones(self, *, use_cache: bool = True) -> ZoneListResponse: ...

    async def is_duplex_active(self, *, use_cache: bool = True) -> bool: ...

    async def aclose(self) -> None: ...
