from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import httpx
import websockets

LOGGER = logging.getLogger(__name__)

INVALID_STATES = frozenset({"", "unknown", "unavailable", "none"})
ARMED_SECURE_STATES = frozenset({"armed_away", "armed_night", "armed_vacation"})

StateChangeCallback = Callable[[str, str | None, str | None], Awaitable[None]]
HydratedCallback = Callable[[], Awaitable[None]]


def normalize_state(raw: str | None) -> str | None:
    """Normalize an HA entity state; return None if missing/unknown/unavailable."""
    if raw is None:
        return None
    cleaned = str(raw).strip().lower()
    if cleaned in INVALID_STATES:
        return None
    return cleaned


def is_strictly_on(raw: str | None) -> bool:
    return normalize_state(raw) == "on"


def is_strictly_off(raw: str | None) -> bool:
    return normalize_state(raw) == "off"


def is_strictly_closed(raw: str | None) -> bool:
    return normalize_state(raw) == "closed"


def is_strictly_open(raw: str | None) -> bool:
    return normalize_state(raw) == "open"


def is_strictly_disarmed(raw: str | None) -> bool:
    return normalize_state(raw) == "disarmed"


def is_strictly_armed_secure(raw: str | None) -> bool:
    state = normalize_state(raw)
    return state is not None and state in ARMED_SECURE_STATES


def _ws_url_from_http(base_url: str) -> str:
    clean = base_url.rstrip("/")
    if clean.startswith("https://"):
        return "wss://" + clean.removeprefix("https://") + "/api/websocket"
    if clean.startswith("http://"):
        return "ws://" + clean.removeprefix("http://") + "/api/websocket"
    return f"ws://{clean}/api/websocket"


@dataclass
class EntityStateStore:
    """In-memory mirror of watched Home Assistant entity states."""

    watched: frozenset[str] = field(default_factory=frozenset)
    states: dict[str, str] = field(default_factory=dict)

    def update(self, entity_id: str, new_state: str | None) -> tuple[bool, str | None]:
        if self.watched and entity_id not in self.watched:
            return False, None
        old_state = self.states.get(entity_id)
        if new_state is None:
            self.states.pop(entity_id, None)
            return old_state is not None, old_state
        self.states[entity_id] = str(new_state)
        return old_state != str(new_state), old_state

    def clear(self) -> None:
        self.states.clear()

    def get(self, entity_id: str | None) -> str | None:
        if not entity_id:
            return None
        return normalize_state(self.states.get(entity_id))

    def raw(self, entity_id: str | None) -> str | None:
        if not entity_id:
            return None
        return self.states.get(entity_id)


class HomeAssistantClient:
    """Persistent HA WebSocket state mirror + REST action client."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        watched_entities: Iterable[str] = (),
        on_state_change: StateChangeCallback | None = None,
        on_hydrated: HydratedCallback | None = None,
        timeout_seconds: float = 10.0,
        reconnect_initial_seconds: float = 1.0,
        reconnect_max_seconds: float = 60.0,
        dispatch_queue_size: int = 128,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._ws_url = _ws_url_from_http(base_url) if base_url else ""
        self._token = token.strip()
        self._store = EntityStateStore(watched=frozenset(watched_entities))
        self._on_state_change = on_state_change
        self._on_hydrated = on_hydrated
        self._hydration_tasks: set[asyncio.Task[None]] = set()
        self._timeout = httpx.Timeout(timeout_seconds)
        self._reconnect_initial = reconnect_initial_seconds
        self._reconnect_max = reconnect_max_seconds
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._connected = False
        self._hydrated = False
        self._msg_id = 1
        self._dispatch_queue_size = max(1, dispatch_queue_size)
        self._pending_updates: OrderedDict[str, tuple[str | None, str | None]] = OrderedDict()
        self._dispatch_ready = asyncio.Event()
        self._dispatch_dropped = 0

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def hydrated(self) -> bool:
        return self._hydrated

    @property
    def dispatch_dropped(self) -> int:
        return self._dispatch_dropped

    @property
    def store(self) -> EntityStateStore:
        return self._store

    def get_state(self, entity_id: str | None) -> str | None:
        return self._store.get(entity_id)

    def _mark_disconnected(self) -> None:
        """Clear connection flags and cached states so policies fail closed while offline."""
        self._connected = False
        self._hydrated = False
        self._store.clear()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }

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

    async def _cancel_hydration_tasks(self) -> None:
        tasks = list(self._hydration_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._hydration_tasks.clear()

    def _on_hydration_task_done(self, task: asyncio.Task[None]) -> None:
        self._hydration_tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                LOGGER.error("HA on_hydrated callback failed", exc_info=exc)

    async def _run_on_hydrated(self) -> None:
        assert self._on_hydrated is not None
        try:
            await self._on_hydrated()
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("HA on_hydrated callback failed")

    async def aclose(self) -> None:
        await self._cancel_hydration_tasks()
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _next_id(self) -> int:
        mid = self._msg_id
        self._msg_id += 1
        return mid

    async def _run_dispatch_worker(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            if not self._pending_updates:
                self._dispatch_ready.clear()
                try:
                    await asyncio.wait_for(self._dispatch_ready.wait(), timeout=1.0)
                except TimeoutError:
                    continue
            if not self._pending_updates:
                continue
            entity_id, (old_state, new_state) = self._pending_updates.popitem(last=False)
            if not self._pending_updates:
                self._dispatch_ready.clear()
            if self._on_state_change is None:
                continue
            try:
                await self._on_state_change(entity_id, old_state, new_state)
            except asyncio.CancelledError:
                raise
            except Exception:
                LOGGER.exception("HA state-change callback failed for %s", entity_id)

    async def run_loop(self, stop_event: asyncio.Event) -> None:
        """StateBackend protocol alias for :meth:`run_ws_loop`."""
        await self.run_ws_loop(stop_event)

    async def run_ws_loop(self, stop_event: asyncio.Event) -> None:
        """Maintain persistent HA WebSocket connection with exponential backoff."""
        if not self._ws_url or not self._token:
            LOGGER.warning("HA WebSocket mirror disabled (HA_URL or HA_TOKEN unset)")
            return

        dispatch_task = asyncio.create_task(self._run_dispatch_worker(stop_event))
        backoff = self._reconnect_initial
        try:
            while not stop_event.is_set():
                try:
                    await self._run_single_ws_session(stop_event)
                    backoff = self._reconnect_initial
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._mark_disconnected()
                    LOGGER.warning(
                        "HA WebSocket disconnected (%s); reconnecting in %.1fs", exc, backoff
                    )
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                    backoff = min(backoff * 2.0, self._reconnect_max)
        finally:
            self._mark_disconnected()
            await self._cancel_hydration_tasks()
            dispatch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await dispatch_task

    async def _run_single_ws_session(self, stop_event: asyncio.Event) -> None:
        async with websockets.connect(
            self._ws_url, ping_interval=30, ping_timeout=10, max_size=16 * 1024 * 1024
        ) as ws:
            hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=10.0))
            if hello.get("type") != "auth_required":
                raise RuntimeError(f"Unexpected HA WS greeting: {hello.get('type')}")
            await ws.send(json.dumps({"type": "auth", "access_token": self._token}))
            auth_reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=10.0))
            if auth_reply.get("type") != "auth_ok":
                raise RuntimeError(f"HA WS auth failed: {auth_reply}")

            self._store.clear()
            self._connected = True
            self._hydrated = False

            # Subscribe BEFORE get_states so events during hydration are never missed.
            sub_id = self._next_id()
            await ws.send(
                json.dumps(
                    {
                        "id": sub_id,
                        "type": "subscribe_events",
                        "event_type": "state_changed",
                    }
                )
            )
            states_id = self._next_id()
            await ws.send(json.dumps({"id": states_id, "type": "get_states"}))

            while not stop_event.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                except TimeoutError:
                    continue
                msg = json.loads(raw)
                await self.handle_ws_message(msg, states_req_id=states_id)

    def _enqueue_state_change(
        self,
        entity_id: str,
        old_state: str | None,
        new_state: str | None,
    ) -> None:
        if self._on_state_change is None:
            return
        if entity_id in self._pending_updates:
            first_old, _prev_new = self._pending_updates[entity_id]
            self._pending_updates[entity_id] = (first_old, new_state)
            self._pending_updates.move_to_end(entity_id)
        else:
            if len(self._pending_updates) >= self._dispatch_queue_size:
                evicted_entity, _ = self._pending_updates.popitem(last=False)
                self._dispatch_dropped += 1
                LOGGER.warning(
                    "HA state-change dispatch queue full; evicted oldest update for %s to retain %s",
                    evicted_entity,
                    entity_id,
                )
            self._pending_updates[entity_id] = (old_state, new_state)
        self._dispatch_ready.set()

    async def handle_ws_message(
        self,
        msg: dict[str, Any],
        *,
        states_req_id: int | None = None,
    ) -> None:
        mtype = msg.get("type")
        if mtype == "result" and states_req_id is not None and msg.get("id") == states_req_id:
            if not msg.get("success") or not isinstance(msg.get("result"), list):
                raise RuntimeError(f"HA get_states failed: {msg.get('error')}")
            for item in msg["result"]:
                if isinstance(item, dict) and "entity_id" in item:
                    self._store.update(str(item["entity_id"]), item.get("state"))
            self._hydrated = True
            LOGGER.info(
                "HA state mirror hydrated (%d watched entities)",
                len(self._store.states),
            )
            if self._on_hydrated is not None:
                task = asyncio.create_task(self._run_on_hydrated())
                self._hydration_tasks.add(task)
                task.add_done_callback(self._on_hydration_task_done)
            return

        if mtype == "event":
            event = msg.get("event") or {}
            if event.get("event_type") != "state_changed":
                return
            data = event.get("data") or {}
            entity_id = str(data.get("entity_id") or "")
            if not entity_id:
                return
            new_state_obj = data.get("new_state")
            new_state = (
                str(new_state_obj.get("state"))
                if isinstance(new_state_obj, dict) and new_state_obj.get("state") is not None
                else None
            )
            changed, old_state = self._store.update(entity_id, new_state)
            if changed:
                self._enqueue_state_change(entity_id, old_state, new_state)

    async def call_service(
        self,
        domain: str,
        service: str,
        data: dict[str, Any],
    ) -> None:
        if not self._base_url or not self._token:
            LOGGER.warning("Skipping HA service %s.%s (HA_URL/HA_TOKEN unset)", domain, service)
            return
        client = self._get_client()
        try:
            resp = await client.post(
                f"/api/services/{domain}/{service}",
                json=data,
            )
        except httpx.RemoteProtocolError as exc:
            LOGGER.debug(
                "Retrying HA service %s.%s after stale keepalive error: %s",
                domain,
                service,
                exc,
            )
            resp = await client.post(
                f"/api/services/{domain}/{service}",
                json=data,
            )
        resp.raise_for_status()

    async def fetch_bytes(
        self,
        path: str,
        *,
        timeout_seconds: float = 5.0,
        max_bytes: int = 5 * 1024 * 1024,
    ) -> tuple[bytes, str]:
        """Fetch raw bytes from an authenticated relative Home Assistant API path."""
        if not self._base_url or not self._token:
            raise RuntimeError("HA_URL/HA_TOKEN unset")
        if not path.startswith("/"):
            raise ValueError("HA fetch_bytes path must start with '/'")
        client = self._get_client()
        timeout = httpx.Timeout(timeout_seconds)
        try:
            resp = await client.get(path, timeout=timeout)
        except httpx.RemoteProtocolError as exc:
            LOGGER.debug("Retrying HA GET %s after stale keepalive error: %s", path, exc)
            resp = await client.get(path, timeout=timeout)
        resp.raise_for_status()
        content_len_hdr = resp.headers.get("content-length")
        if (
            content_len_hdr
            and content_len_hdr.strip().isdigit()
            and int(content_len_hdr) > max_bytes
        ):
            raise ValueError(f"HA response exceeds max_bytes ({max_bytes})")
        data = resp.content
        if len(data) > max_bytes:
            raise ValueError(f"HA response exceeds max_bytes ({max_bytes})")
        return data, resp.headers.get("content-type", "")

    async def send_notification(
        self,
        service_name: str,
        *,
        title: str,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        """Send notification via HA notify.* service (supports mobile_app and signal)."""
        if "." in service_name:
            domain, service = service_name.split(".", 1)
        else:
            domain, service = "notify", service_name
        payload: dict[str, Any] = {"title": title, "message": message}
        if data:
            payload["data"] = data
        await self.call_service(domain, service, payload)

    async def turn_on_lights(
        self,
        *,
        entity_ids: list[str] | None = None,
        area_id: str | None = None,
        brightness_pct: int | None = None,
    ) -> None:
        data: dict[str, Any] = {}
        if entity_ids:
            data["entity_id"] = entity_ids
        if area_id:
            data["area_id"] = area_id
        if brightness_pct is not None:
            data["brightness_pct"] = brightness_pct
        if not data:
            return
        await self.call_service("light", "turn_on", data)

    async def turn_on_switch(self, entity_id: str) -> None:
        await self.call_service("switch", "turn_on", {"entity_id": entity_id})

    async def goto_ptz_preset(self, entity_id: str, preset: str) -> None:
        await self.call_service(
            "select", "select_option", {"entity_id": entity_id, "option": preset}
        )
