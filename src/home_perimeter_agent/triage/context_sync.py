from __future__ import annotations

import logging

from ..settings import PerimeterConfig
from ..voice_agent_client import VoiceAgentClient
from .policy import HouseSnapshot

LOGGER = logging.getLogger(__name__)


class ContextSync:
    """Synchronizes house_state and driveway_arrival notes to home-voice-agent."""

    def __init__(self, voice_client: VoiceAgentClient, cfg: PerimeterConfig) -> None:
        self._voice = voice_client
        self._cfg = cfg
        self._last_house_note: str | None = None

    async def sync_house_state(self, snapshot: HouseSnapshot, *, force: bool = False) -> bool:
        note = snapshot.format_context_note()
        if not force and note == self._last_house_note:
            return False
        await self._voice.put_context("house_state", note)
        self._last_house_note = note
        LOGGER.debug("Synced house_state context: %s", note)
        return True

    async def push_driveway_arrival(self, note: str, *, ttl_seconds: float | None = None) -> None:
        ttl = ttl_seconds or self._cfg.voice_agent.context_arrival_ttl_seconds
        await self._voice.put_context("driveway_arrival", note, ttl_seconds=ttl)
        plate_present = "plate=" in note
        LOGGER.info(
            "Pushed driveway_arrival context (ttl=%.0fs, char_len=%d, plate_present=%s)",
            ttl,
            len(note),
            plate_present,
        )
