from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from ..ha_client import EntityStateStore
from ..settings import HouseEntitiesConfig

LOGGER = logging.getLogger(__name__)

StateChangeCallback = Callable[[str, str | None, str | None], Awaitable[None]]


def _build_logical_key_map(house: HouseEntitiesConfig) -> dict[str, str]:
    mapping: dict[str, str] = {
        "alarm_state": house.alarm_entity,
        "occupied": house.occupied_entity,
        "guest_mode": house.guest_mode_entity,
        "party_mode": house.party_mode_entity,
        "quiet_hours": house.quiet_hours_entity,
        "housekeeper_timer": house.housekeeper_timer_entity,
        "garage_door": house.garage_door_entity,
        "notifications_enabled": house.toggles.notifications_enabled,
        "garage_voice_enabled": house.toggles.garage_voice_enabled,
        "front_yard_announce_enabled": house.toggles.front_yard_announce_enabled,
        "delivery_announce_enabled": house.toggles.delivery_announce_enabled,
        "lighting_enabled": house.toggles.lighting_enabled,
        "audio_sentinel_enabled": house.toggles.audio_sentinel_enabled,
    }
    if house.secondary_garage_door_entity:
        mapping["secondary_garage_door"] = house.secondary_garage_door_entity
    if house.front_gate_entity:
        mapping["front_gate"] = house.front_gate_entity
    if house.warm_leds_switch_entity:
        mapping["warm_leds_switch"] = house.warm_leds_switch_entity
    return mapping


class StaticStateBackend:
    """In-memory fail-closed state backend for standalone / non-HA deployments.

    All opt-in toggles default to ``"off"`` unless explicitly provided in
    ``defaults`` or updated via :meth:`set_states` (e.g. ``POST /v1/state``).
    """

    def __init__(
        self,
        house: HouseEntitiesConfig,
        *,
        defaults: dict[str, str] | None = None,
        on_state_change: StateChangeCallback | None = None,
    ) -> None:
        self._house = house
        self._logical_map = _build_logical_key_map(house)
        self._on_state_change = on_state_change
        self._store = EntityStateStore(watched=frozenset(house.watched_entities()))
        # Default every opt-in toggle to OFF so standalone mode fails closed.
        for toggle_entity in (
            house.toggles.notifications_enabled,
            house.toggles.garage_voice_enabled,
            house.toggles.front_yard_announce_enabled,
            house.toggles.delivery_announce_enabled,
            house.toggles.lighting_enabled,
            house.toggles.audio_sentinel_enabled,
        ):
            self._store.update(toggle_entity, "off")
        if defaults:
            for key, value in defaults.items():
                entity_id = self._resolve_entity_id(key)
                self._store.update(entity_id, value)

    def _resolve_entity_id(self, key: str) -> str:
        return self._logical_map.get(key, key)

    @property
    def connected(self) -> bool:
        return True

    @property
    def hydrated(self) -> bool:
        return True

    @property
    def store(self) -> EntityStateStore:
        return self._store

    async def set_states(self, updates: dict[str, str | None]) -> list[str]:
        """Apply logical-key or raw entity-ID state updates and fire callbacks."""
        changed_entities: list[str] = []
        callbacks: list[tuple[str, str | None, str | None]] = []
        for key, new_state in updates.items():
            entity_id = self._resolve_entity_id(key)
            if self._store.watched and entity_id not in self._store.watched:
                LOGGER.warning("StaticStateBackend ignored unknown state key=%s", key)
                continue
            changed, old_state = self._store.update(entity_id, new_state)
            if changed:
                changed_entities.append(entity_id)
                callbacks.append((entity_id, old_state, new_state))
        if self._on_state_change is not None:
            for entity_id, old_state, new_state in callbacks:
                try:
                    await self._on_state_change(entity_id, old_state, new_state)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    LOGGER.exception("StaticStateBackend callback failed for entity=%s", entity_id)
        return changed_entities

    async def run_loop(self, stop_event: asyncio.Event) -> None:
        await stop_event.wait()

    async def aclose(self) -> None:
        return None
