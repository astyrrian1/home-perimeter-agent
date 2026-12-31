from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx

from ..settings import VehicleLedgerConfig

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class VehicleMemory:
    """Prior identity and sighting statistics returned by the vehicle ledger."""

    vehicle_id: str
    plate: str
    known_label: str
    category: str
    seen_count: int
    driveway_entry_count: int
    recent_passes_30m: int
    recent_passes_24h: int
    notes: str = ""

    def to_payload_dict(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "plate": self.plate,
            "known_label": self.known_label,
            "category": self.category,
            "seen_count": self.seen_count,
            "driveway_entry_count": self.driveway_entry_count,
            "recent_passes_30m": self.recent_passes_30m,
            "recent_passes_24h": self.recent_passes_24h,
        }


class VehicleLedgerClient:
    """Fail-open HTTP client querying the optional vehicle identifier ledger."""

    def __init__(
        self,
        cfg: VehicleLedgerConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._cfg = cfg
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.timeout_seconds),
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            transport=transport,
        )

    @property
    def enabled(self) -> bool:
        return bool(self._cfg.enabled and self._cfg.base_url.strip())

    async def aclose(self) -> None:
        await self._client.aclose()

    async def lookup(
        self,
        *,
        plate: str = "",
        color: str = "",
        make: str = "",
        model: str = "",
        body_style: str = "",
        commercial_brand: str = "",
    ) -> VehicleMemory | None:
        if not self.enabled:
            return None
        if not (plate or commercial_brand or (color and make and model)):
            return None
        params = {
            k: v
            for k, v in {
                "plate": plate.strip(),
                "color": color.strip(),
                "make": make.strip(),
                "model": model.strip(),
                "body_style": body_style.strip(),
                "commercial_brand": commercial_brand.strip(),
            }.items()
            if v
        }
        url = f"{self._cfg.base_url.rstrip('/')}/v1/vehicles/lookup"
        try:
            resp = await self._client.get(url, params=params)
            if resp.status_code != 200:
                LOGGER.debug("Vehicle ledger lookup returned status=%d", resp.status_code)
                return None
            body = resp.json()
        except Exception:
            LOGGER.debug("Vehicle ledger lookup failed (fail-open)", exc_info=True)
            return None
        if not isinstance(body, dict) or not body.get("found"):
            return None
        raw = body.get("vehicle")
        if not isinstance(raw, dict):
            return None
        try:
            return VehicleMemory(
                vehicle_id=str(raw.get("vehicle_id") or ""),
                plate=str(raw.get("plate") or ""),
                known_label=str(raw.get("known_label") or ""),
                category=str(raw.get("category") or ""),
                seen_count=int(raw.get("seen_count") or 0),
                driveway_entry_count=int(raw.get("driveway_entry_count") or 0),
                recent_passes_30m=int(raw.get("recent_passes_30m") or 0),
                recent_passes_24h=int(raw.get("recent_passes_24h") or 0),
                notes=str(raw.get("notes") or ""),
            )
        except (TypeError, ValueError):
            return None


def format_vehicle_arrival_note(
    *,
    display_name: str,
    label: str,
    plate: str,
    color: str,
    make: str,
    model: str,
    body_style: str,
    commercial_brand: str,
    memory: VehicleMemory | None,
    entered_driveway: bool = True,
) -> str:
    """Format a concise arrival context note enriched with ledger memory."""
    desc_parts = [p for p in (color, commercial_brand, make, model, body_style) if p]
    desc = " ".join(desc_parts) if desc_parts else label.strip().lower()
    verb = "entered driveway" if entered_driveway else "approached"
    note = f"{desc} {verb} ({display_name})"
    if plate:
        note += f" plate={plate}"
    if memory is not None:
        tag = memory.known_label or "unknown"
        note += f" [memory: {tag}, seen={memory.seen_count}"
        if memory.recent_passes_30m >= 2:
            note += f", passes_30m={memory.recent_passes_30m}"
        note += "]"
    return note
