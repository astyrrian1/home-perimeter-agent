from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote, urlparse

import av
import httpx
from av.container import InputContainer
from av.video.stream import VideoStream

from ..settings import LprVlmConfig

LOGGER = logging.getLogger(__name__)

DoorbellBusyFn = Callable[[], Awaitable[bool]]
RetryCallback = Callable[[], None]
CompleteCallback = Callable[[float, bool], None]
InspectionCallback = Callable[["LprInspection"], None]


@dataclass(frozen=True)
class LprInspection:
    camera: str
    event_id: str
    source: str
    latency_ms: float
    crop_size: tuple[int, int]
    plate_present: bool
    confidence: float | None = None


_RETRYABLE_VLM_ERRORS = (
    httpx.ReadTimeout,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
    httpx.ConnectError,
    httpx.ReadError,
    httpx.RemoteProtocolError,
)


@dataclass(frozen=True)
class LprVlmResult:
    camera: str
    event_id: str
    plate: str
    confidence: float
    latency_ms: float
    crop_size: tuple[int, int]
    timestamp_iso: str
    source: str = "vlm_4k"


@dataclass(frozen=True)
class VehicleIdentification:
    camera: str
    event_id: str
    plate: str
    plate_confidence: float
    plate_source: str
    color: str
    make: str
    model: str
    body_style: str
    commercial_brand: str
    distinguishing_marks: str
    prose: str
    latency_ms: float
    crop_size: tuple[int, int]
    timestamp_iso: str
    source: str = "vlm_vehicle_id"


def _even_at_least(value: int, minimum: int = 16) -> int:
    rounded = max(minimum, int(value))
    return rounded if rounded % 2 == 0 else rounded - 1


def _encode_mjpeg_crop(
    crop: Any, *, max_width: int, max_height: int
) -> tuple[bytes, tuple[int, int]]:
    crop_h, crop_w, _ = crop.shape
    scale = min(1.0, max_width / float(crop_w), max_height / float(crop_h))
    out_w = min(max_width, _even_at_least(round(crop_w * scale)))
    out_h = min(max_height, _even_at_least(round(crop_h * scale)))

    vf = av.VideoFrame.from_ndarray(crop, format="rgb24").reformat(width=out_w, height=out_h)
    out_buf = io.BytesIO()
    with av.open(out_buf, mode="w", format="mjpeg") as out:
        stream = out.add_stream("mjpeg", rate=1)
        assert isinstance(stream, VideoStream)
        stream.width = out_w
        stream.height = out_h
        stream.pix_fmt = "yuvj420p"
        stream.codec_context.qmin = 2
        stream.codec_context.qmax = 2
        for pkt in stream.encode(vf):
            out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)
    return out_buf.getvalue(), (out_w, out_h)


def crop_car_snapshot_for_lpr(
    jpeg_bytes: bytes,
    *,
    bumper_band_start_ratio: float = 0.35,
    max_width: int = 768,
    max_height: int = 384,
) -> tuple[bytes, tuple[int, int]]:
    """Crop the lower bumper/plate band of an already-cropped Frigate car snapshot."""
    with av.open(io.BytesIO(jpeg_bytes)) as container:
        assert isinstance(container, InputContainer)
        frame = next(container.decode(video=0))
        arr = frame.to_ndarray(format="rgb24")

    src_h, src_w, _ = arr.shape
    start_y = max(0, min(src_h - 16, round(src_h * bumper_band_start_ratio)))
    crop = arr[start_y:src_h, 0:src_w, :]
    if crop.shape[0] < 16 or crop.shape[1] < 16:
        crop = arr
    return _encode_mjpeg_crop(crop, max_width=max_width, max_height=max_height)


def crop_frame_for_lpr(
    jpeg_bytes: bytes,
    *,
    box: tuple[float, float, float, float] | None,
    detect_width: int = 0,
    detect_height: int = 0,
    max_width: int = 512,
    max_height: int = 256,
    padding_ratio: float = 0.15,
) -> tuple[bytes, tuple[int, int]]:
    """Decode JPEG, crop vehicle region, and downscale strictly within max bounds."""
    with av.open(io.BytesIO(jpeg_bytes)) as container:
        assert isinstance(container, InputContainer)
        frame = next(container.decode(video=0))
        arr = frame.to_ndarray(format="rgb24")

    src_h, src_w, _ = arr.shape
    if box is not None:
        x1, y1, x2, y2 = box
        if all(0.0 <= c <= 1.0 for c in (x1, y1, x2, y2)):
            px1, py1, px2, py2 = x1 * src_w, y1 * src_h, x2 * src_w, y2 * src_h
        elif detect_width > 0 and detect_height > 0:
            sx = src_w / float(detect_width)
            sy = src_h / float(detect_height)
            px1, py1, px2, py2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
        else:
            px1, py1, px2, py2 = x1, y1, x2, y2
        if px2 < px1:
            px1, px2 = px2, px1
        if py2 < py1:
            py1, py2 = py2, py1
        bw = max(16.0, px2 - px1)
        bh = max(16.0, py2 - py1)
        pad_x = bw * padding_ratio
        pad_y = bh * padding_ratio
        cx1 = max(0, int(px1 - pad_x))
        cy1 = max(0, int(py1 - pad_y))
        cx2 = min(src_w, int(px2 + pad_x))
        cy2 = min(src_h, int(py2 + pad_y))
    else:
        # Center-lower vehicle band fallback when no bounding box is provided.
        cx1 = max(0, int(src_w * 0.2))
        cx2 = min(src_w, int(src_w * 0.8))
        cy1 = max(0, int(src_h * 0.35))
        cy2 = min(src_h, int(src_h * 0.9))

    if (cx2 - cx1) < 16 or (cy2 - cy1) < 16:
        cx1, cy1, cx2, cy2 = 0, 0, src_w, src_h

    crop = arr[cy1:cy2, cx1:cx2, :]
    return _encode_mjpeg_crop(crop, max_width=max_width, max_height=max_height)


_NON_PLATE_TOKENS = frozenset(
    {"NULL", "NONE", "UNKNOWN", "NA", "UNREADABLE", "EMPTY", "FALSE", "TRUE", "IDLE"}
)

_OEM_MAKE_TOKENS = frozenset(
    {
        "acura",
        "audi",
        "bmw",
        "buick",
        "cadillac",
        "chevrolet",
        "chevy",
        "chrysler",
        "dodge",
        "ford",
        "genesis",
        "gmc",
        "honda",
        "hyundai",
        "infiniti",
        "jaguar",
        "jeep",
        "kia",
        "land rover",
        "lexus",
        "lincoln",
        "mazda",
        "mercedes",
        "mercedes-benz",
        "mini",
        "mitsubishi",
        "nissan",
        "porsche",
        "ram",
        "rivian",
        "subaru",
        "tesla",
        "toyota",
        "volkswagen",
        "vw",
        "volvo",
    }
)


def _extract_json_object(content: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", " ", content or "", flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", " ", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = cleaned.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match is None:
            return None
        try:
            parsed = json.loads(match.group(0))
        except (json.JSONDecodeError, TypeError):
            return None
    return parsed if isinstance(parsed, dict) else None


def _clean_text_field(raw: Any, *, max_len: int = 80) -> str:
    if not isinstance(raw, str):
        return ""
    cleaned = " ".join(raw.strip().split())
    if cleaned.upper() in _NON_PLATE_TOKENS:
        return ""
    return cleaned[:max_len]


def _parse_plate_fields(
    parsed: dict[str, Any],
    *,
    plate_regex: str,
    min_confidence: float,
) -> tuple[str, float] | None:
    raw_plate = parsed.get("plate")
    if not isinstance(raw_plate, str):
        return None
    normalized = re.sub(r"[^A-Z0-9]", "", raw_plate.upper())
    if (
        not normalized
        or normalized in _NON_PLATE_TOKENS
        or not re.fullmatch(plate_regex, normalized)
    ):
        return None

    raw_conf = parsed.get("plate_confidence", parsed.get("confidence", 0.0))
    if isinstance(raw_conf, bool):
        return None
    try:
        confidence = float(raw_conf)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(confidence) or confidence < min_confidence or confidence > 1.0:
        return None
    return normalized, confidence


def parse_vlm_plate_response(
    content: str,
    *,
    plate_regex: str,
    min_confidence: float,
) -> tuple[str, float] | None:
    """Parse strict JSON plate response and enforce regex + confidence thresholds."""
    parsed = _extract_json_object(content)
    if parsed is None:
        return None
    return _parse_plate_fields(parsed, plate_regex=plate_regex, min_confidence=min_confidence)


def parse_vehicle_identification_response(
    content: str,
    *,
    plate_regex: str,
    min_confidence: float,
) -> dict[str, Any] | None:
    """Parse structured vehicle attributes + concise prose from VLM JSON output."""
    parsed = _extract_json_object(content)
    if parsed is None:
        return None
    plate_info = _parse_plate_fields(parsed, plate_regex=plate_regex, min_confidence=min_confidence)
    plate, plate_conf = plate_info if plate_info is not None else ("", 0.0)
    make = _clean_text_field(parsed.get("make"), max_len=40)
    commercial_brand = _clean_text_field(parsed.get("commercial_brand"), max_len=40)
    if commercial_brand:
        cb_low = commercial_brand.lower()
        if cb_low == make.lower() or cb_low in _OEM_MAKE_TOKENS:
            commercial_brand = ""
    return {
        "plate": plate,
        "plate_confidence": plate_conf,
        "color": _clean_text_field(parsed.get("color"), max_len=40),
        "make": make,
        "model": _clean_text_field(parsed.get("model"), max_len=40),
        "body_style": _clean_text_field(parsed.get("body_style"), max_len=40).lower(),
        "commercial_brand": commercial_brand,
        "distinguishing_marks": _clean_text_field(parsed.get("distinguishing_marks"), max_len=120),
        "prose": _clean_text_field(parsed.get("prose"), max_len=240),
    }


class LprVlmClient:
    """Single-concurrency client fetching go2rtc frames and running cropped VLM OCR."""

    def __init__(
        self,
        cfg: LprVlmConfig,
        *,
        ha_base_url: str = "",
        ha_token: str = "",
        snapshot_auth_token: str = "",
        frigate_proxy_base: str = "/api/frigate/notifications",
        doorbell_busy_check: DoorbellBusyFn | None = None,
        doorbell_busy_fresh_check: DoorbellBusyFn | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._cfg = cfg
        self._ha_base_url = ha_base_url.rstrip("/")
        self._ha_token = ha_token.strip()
        self._snapshot_auth_token = snapshot_auth_token.strip()
        self._frigate_proxy_base = frigate_proxy_base.rstrip("/")
        self._doorbell_busy = doorbell_busy_check
        self._doorbell_busy_fresh = (
            doorbell_busy_fresh_check
            if doorbell_busy_fresh_check is not None
            else doorbell_busy_check
        )
        self._semaphore = asyncio.Semaphore(1)
        self._consecutive_vlm_failures = 0
        self._circuit_open_until = 0.0
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.timeout_seconds),
            limits=httpx.Limits(
                max_connections=4,
                max_keepalive_connections=2,
                keepalive_expiry=4.5,
            ),
            transport=transport,
        )

    async def _check_doorbell_busy(self, camera: str, *, fresh: bool, phase: str) -> bool:
        checker = self._doorbell_busy_fresh if fresh else self._doorbell_busy
        if checker is None:
            return False
        try:
            if await checker():
                LOGGER.debug("[lpr-vlm:%s] skipped (%s: doorbell duplex active)", camera, phase)
                return True
        except Exception:
            LOGGER.debug(
                "[lpr-vlm:%s] doorbell check failed (%s); skipping",
                camera,
                phase,
                exc_info=True,
            )
            return True
        return False

    async def aclose(self) -> None:
        await self._client.aclose()

    def _resolve_direct_snapshot_url(
        self,
        *,
        camera: str,
        event_id: str,
        stream: str,
        snapshot_url: str | None,
    ) -> str:
        raw = ""
        if snapshot_url and snapshot_url.strip():
            raw = snapshot_url.strip()
        else:
            tmpl = self._cfg.snapshot_url_template.strip()
            if not tmpl:
                return ""
            try:
                raw = tmpl.format(
                    camera=quote(camera, safe=""),
                    event_id=quote(event_id, safe=""),
                    stream=quote(stream, safe=""),
                )
            except (KeyError, ValueError):
                LOGGER.warning("[lpr-vlm:%s] invalid snapshot_url_template", camera)
                return ""
        parsed = urlparse(raw)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            LOGGER.warning("[lpr-vlm:%s] rejected non-http(s) direct snapshot URL", camera)
            return ""
        return raw

    async def _fetch_cropped_image(
        self,
        *,
        camera: str,
        event_id: str,
        stream: str,
        snapshot_url: str | None,
        box: tuple[float, float, float, float] | None,
        detect_width: int,
        detect_height: int,
        label: str = "car",
        override_max_width: int | None = None,
        override_max_height: int | None = None,
        override_band_ratio: float | None = None,
    ) -> tuple[bytes, tuple[int, int], str] | None:
        max_w = override_max_width if override_max_width is not None else self._cfg.crop_max_width
        max_h = (
            override_max_height if override_max_height is not None else self._cfg.crop_max_height
        )
        if self._cfg.snapshot_source == "direct_url":
            direct_url = self._resolve_direct_snapshot_url(
                camera=camera,
                event_id=event_id,
                stream=stream,
                snapshot_url=snapshot_url,
            )
            if not direct_url:
                return None
            headers = (
                {"Authorization": f"Bearer {self._snapshot_auth_token}"}
                if self._snapshot_auth_token
                else {}
            )
            try:
                resp = await self._client.get(direct_url, headers=headers)
                resp.raise_for_status()
                if not resp.content:
                    LOGGER.debug("[lpr-vlm:%s] direct snapshot returned empty body", camera)
                    return None
                cropped_jpg, crop_size = await asyncio.to_thread(
                    crop_frame_for_lpr,
                    resp.content,
                    box=box,
                    detect_width=detect_width,
                    detect_height=detect_height,
                    max_width=max_w,
                    max_height=max_h,
                    padding_ratio=self._cfg.crop_padding_ratio,
                )
                return cropped_jpg, crop_size, "vlm_direct_url"
            except Exception:
                LOGGER.debug(
                    "[lpr-vlm:%s] direct snapshot fetch failed",
                    camera,
                    exc_info=True,
                )
                return None

        if (
            self._cfg.snapshot_source == "ha_frigate_proxy"
            and self._ha_base_url
            and self._ha_token
            and event_id
        ):
            snap_url = f"{self._ha_base_url}{self._frigate_proxy_base}/{event_id}/snapshot.jpg"
            try:
                resp = await self._client.get(
                    snap_url,
                    params={"crop": 1, "quality": 95},
                    headers={"Authorization": f"Bearer {self._ha_token}"},
                )
                if resp.status_code == 200 and resp.content:
                    band_ratio = (
                        override_band_ratio
                        if override_band_ratio is not None
                        else (
                            0.0
                            if label.strip().lower() == "license_plate"
                            else self._cfg.bumper_band_start_ratio
                        )
                    )
                    cropped_jpg, crop_size = await asyncio.to_thread(
                        crop_car_snapshot_for_lpr,
                        resp.content,
                        bumper_band_start_ratio=band_ratio,
                        max_width=max_w,
                        max_height=max_h,
                    )
                    return cropped_jpg, crop_size, "vlm_ha_snapshot"
                LOGGER.debug(
                    "[lpr-vlm:%s] HA Frigate snapshot returned status=%d; falling back if configured",
                    camera,
                    resp.status_code,
                )
            except Exception:
                LOGGER.debug(
                    "[lpr-vlm:%s] HA Frigate snapshot fetch failed; falling back if configured",
                    camera,
                    exc_info=True,
                )

        if self._cfg.go2rtc_base_url and stream:
            frame_url = f"{self._cfg.go2rtc_base_url.rstrip('/')}/api/frame.jpeg"
            frame_resp = await self._client.get(frame_url, params={"src": stream})
            frame_resp.raise_for_status()
            cropped_jpg, crop_size = await asyncio.to_thread(
                crop_frame_for_lpr,
                frame_resp.content,
                box=box,
                detect_width=detect_width,
                detect_height=detect_height,
                max_width=max_w,
                max_height=max_h,
                padding_ratio=self._cfg.crop_padding_ratio,
            )
            return cropped_jpg, crop_size, "vlm_4k"
        return None

    def is_circuit_open(self) -> bool:
        """Return True while VLM calls are paused after consecutive upstream failures."""
        return (
            self._cfg.circuit_breaker_threshold > 0
            and self._cfg.circuit_breaker_cooldown_seconds > 0.0
            and time.monotonic() < self._circuit_open_until
        )

    def _record_vlm_success(self) -> None:
        self._consecutive_vlm_failures = 0
        self._circuit_open_until = 0.0

    def _record_vlm_failure(self, camera: str, exc: Exception) -> None:
        threshold = self._cfg.circuit_breaker_threshold
        cooldown = self._cfg.circuit_breaker_cooldown_seconds
        if threshold <= 0 or cooldown <= 0.0:
            return
        self._consecutive_vlm_failures += 1
        if self._consecutive_vlm_failures >= threshold:
            self._circuit_open_until = time.monotonic() + cooldown
            LOGGER.warning(
                "[lpr-vlm:%s] VLM circuit breaker opened for %.0fs after %d consecutive failures (%s)",
                camera,
                cooldown,
                self._consecutive_vlm_failures,
                type(exc).__name__,
            )

    async def read_plate(
        self,
        *,
        camera: str,
        event_id: str,
        stream: str,
        box: tuple[float, float, float, float] | None,
        label: str = "car",
        snapshot_url: str | None = None,
        detect_width: int = 0,
        detect_height: int = 0,
        stop_event: asyncio.Event | None = None,
        on_retry: RetryCallback | None = None,
        on_complete: CompleteCallback | None = None,
        on_inspection: InspectionCallback | None = None,
    ) -> LprVlmResult | None:
        if not self._cfg.enabled:
            return None
        if self.is_circuit_open():
            return None
        has_direct = bool(
            self._cfg.snapshot_source == "direct_url"
            and self._resolve_direct_snapshot_url(
                camera=camera, event_id=event_id, stream=stream, snapshot_url=snapshot_url
            )
        )
        has_ha_proxy = bool(
            self._cfg.snapshot_source == "ha_frigate_proxy"
            and self._ha_base_url
            and self._ha_token
            and event_id
        )
        has_go2rtc = bool(self._cfg.go2rtc_base_url and stream)
        if not (has_direct or has_ha_proxy or has_go2rtc):
            return None
        if await self._check_doorbell_busy(camera, fresh=False, phase="pre-lock"):
            return None
        t0 = time.perf_counter()
        fetched = await self._fetch_cropped_image(
            camera=camera,
            event_id=event_id,
            stream=stream,
            snapshot_url=snapshot_url,
            box=box,
            detect_width=detect_width,
            detect_height=detect_height,
            label=label,
        )
        if fetched is None:
            return None
        cropped_jpg, crop_size, source = fetched

        async with self._semaphore:
            if self.is_circuit_open():
                return None
            if stop_event is not None and stop_event.is_set():
                LOGGER.debug("[lpr-vlm:%s] aborted (service stopping)", camera)
                return None
            if await self._check_doorbell_busy(camera, fresh=True, phase="post-lock"):
                return None
            b64 = base64.b64encode(cropped_jpg).decode("ascii")
            payload = {
                "model": self._cfg.model_id,
                "temperature": 0.0,
                "max_tokens": 64,
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            },
                            {
                                "type": "text",
                                "text": (
                                    "Read the license plate on the main centered foreground vehicle "
                                    "(ignore any partial or background parked vehicles near the image edges). "
                                    'Reply ONLY with a single JSON object: {"plate": "ABC1234", "confidence": 0.9} '
                                    'or {"plate": "", "confidence": 0.0} if unreadable.'
                                ),
                            },
                        ],
                    }
                ],
            }
            vlm_url = f"{self._cfg.base_url.rstrip('/')}/v1/chat/completions"
            max_attempts = max(0, self._cfg.max_retries) + 1
            vlm_resp: httpx.Response | None = None
            for attempt in range(max_attempts):
                if stop_event is not None and stop_event.is_set():
                    LOGGER.debug("[lpr-vlm:%s] aborted (service stopping)", camera)
                    return None
                if attempt > 0 and on_retry is not None:
                    on_retry()
                try:
                    vlm_resp = await self._client.post(vlm_url, json=payload)
                    vlm_resp.raise_for_status()
                    self._record_vlm_success()
                    break
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code >= 500:
                        self._record_vlm_failure(camera, exc)
                    raise
                except _RETRYABLE_VLM_ERRORS as exc:
                    if attempt + 1 >= max_attempts:
                        self._record_vlm_failure(camera, exc)
                        raise
                    if stop_event is not None and stop_event.is_set():
                        LOGGER.debug("[lpr-vlm:%s] retry aborted (service stopping)", camera)
                        return None
                    backoff = self._cfg.retry_backoff_seconds
                    if backoff > 0.0:
                        if stop_event is not None:
                            try:
                                await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                            except TimeoutError:
                                pass
                            else:
                                LOGGER.debug(
                                    "[lpr-vlm:%s] retry aborted (service stopping)", camera
                                )
                                return None
                        else:
                            await asyncio.sleep(backoff)
                    if await self._check_doorbell_busy(camera, fresh=True, phase="pre-retry"):
                        return None
                    LOGGER.info(
                        "[lpr-vlm:%s] retrying after transient %s (attempt %d/%d)",
                        camera,
                        type(exc).__name__,
                        attempt + 2,
                        max_attempts,
                    )
            assert vlm_resp is not None
            body = vlm_resp.json()
            latency_ms = (time.perf_counter() - t0) * 1000.0

        content = ""
        choices = body.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg, dict):
                content = str(msg.get("content") or "")

        parsed = parse_vlm_plate_response(
            content,
            plate_regex=self._cfg.plate_regex,
            min_confidence=self._cfg.min_vlm_confidence,
        )
        if parsed is None:
            if on_complete is not None:
                on_complete(latency_ms, False)
            if on_inspection is not None:
                on_inspection(
                    LprInspection(
                        camera=camera,
                        event_id=event_id,
                        source=source,
                        latency_ms=latency_ms,
                        crop_size=crop_size,
                        plate_present=False,
                        confidence=None,
                    )
                )
            LOGGER.info(
                "[lpr-vlm:%s] completed (source=%s, latency_ms=%.1f, crop=%dx%d, plate_present=False)",
                camera,
                source,
                latency_ms,
                crop_size[0],
                crop_size[1],
            )
            return None

        plate, confidence = parsed
        if on_complete is not None:
            on_complete(latency_ms, True)
        if on_inspection is not None:
            on_inspection(
                LprInspection(
                    camera=camera,
                    event_id=event_id,
                    source=source,
                    latency_ms=latency_ms,
                    crop_size=crop_size,
                    plate_present=True,
                    confidence=confidence,
                )
            )
        LOGGER.info(
            "[lpr-vlm:%s] completed (source=%s, latency_ms=%.1f, crop=%dx%d, plate_present=True, confidence=%.2f)",
            camera,
            source,
            latency_ms,
            crop_size[0],
            crop_size[1],
            confidence,
        )
        return LprVlmResult(
            camera=camera,
            event_id=event_id,
            plate=plate,
            confidence=confidence,
            latency_ms=latency_ms,
            crop_size=crop_size,
            timestamp_iso=datetime.now(UTC).isoformat(),
            source=source,
        )

    async def identify_vehicle(
        self,
        *,
        camera: str,
        event_id: str,
        stream: str,
        box: tuple[float, float, float, float] | None,
        label: str = "car",
        snapshot_url: str | None = None,
        detect_width: int = 0,
        detect_height: int = 0,
        scene_context: str = "",
        direction: str = "",
        crop_max_width: int = 512,
        crop_max_height: int = 384,
        max_tokens: int = 180,
        plate_regex: str | None = None,
        min_vlm_confidence: float | None = None,
        allow_vlm_plate: bool = True,
        stop_event: asyncio.Event | None = None,
        on_retry: RetryCallback | None = None,
        on_complete: CompleteCallback | None = None,
    ) -> VehicleIdentification | None:
        """Single-concurrency VLM call extracting conclusive vehicle identifiers + 1-line prose.

        Reuses the configured LPR VLM endpoint, semaphore, and doorbell-duplex preemption
        independently of `lpr_vlm.enabled` when `vehicle_identifier.enabled` is true.
        """
        if not self._cfg.base_url.strip():
            return None
        if self.is_circuit_open():
            return None
        if await self._check_doorbell_busy(camera, fresh=False, phase="vehicle-pre-lock"):
            return None
        t0 = time.perf_counter()
        fetched = await self._fetch_cropped_image(
            camera=camera,
            event_id=event_id,
            stream=stream,
            snapshot_url=snapshot_url,
            box=box,
            detect_width=detect_width,
            detect_height=detect_height,
            label=label,
            override_max_width=crop_max_width,
            override_max_height=crop_max_height,
            override_band_ratio=0.0,
        )
        if fetched is None:
            return None
        cropped_jpg, crop_size, source = fetched

        context_clause = (
            f" Scene context: {scene_context.strip()}." if scene_context.strip() else ""
        )
        dir_clause = (
            f" Observed motion direction: {direction}."
            if direction and direction != "unknown"
            else ""
        )
        plate_rule = (
            "ONLY set plate and plate_confidence if EVERY single character on the plate is razor-sharp and unmistakable; "
            'if any character is blurry, small, or uncertain, output "" and 0.0.'
            if allow_vlm_plate
            else 'Set plate to "" and plate_confidence to 0.0.'
        )
        prompt_text = (
            "Inspect the main centered foreground vehicle (ignore partial/background parked vehicles near edges)."
            f"{context_clause}{dir_clause} "
            "Reply ONLY with a single JSON object with keys: "
            "plate, plate_confidence, color, make, model, body_style, commercial_brand, distinguishing_marks, prose. "
            "commercial_brand is ONLY for business/delivery fleet livery (e.g., Amazon, UPS, FedEx, USPS, utility, contractor) — "
            'NEVER put the automaker/make in commercial_brand (leave "" for ordinary passenger vehicles). '
            f"{plate_rule} "
            'Use "" for unknown strings and 0.0 for unknown plate_confidence (do not guess). '
            "prose must be 1 concise factual sentence describing the moving or arriving vehicle."
        )

        async with self._semaphore:
            if self.is_circuit_open():
                return None
            if stop_event is not None and stop_event.is_set():
                return None
            if await self._check_doorbell_busy(camera, fresh=True, phase="vehicle-post-lock"):
                return None
            b64 = base64.b64encode(cropped_jpg).decode("ascii")
            payload = {
                "model": self._cfg.model_id,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            },
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ],
            }
            vlm_url = f"{self._cfg.base_url.rstrip('/')}/v1/chat/completions"
            max_attempts = max(0, self._cfg.max_retries) + 1
            vlm_resp: httpx.Response | None = None
            for attempt in range(max_attempts):
                if stop_event is not None and stop_event.is_set():
                    return None
                if attempt > 0 and on_retry is not None:
                    on_retry()
                try:
                    vlm_resp = await self._client.post(vlm_url, json=payload)
                    vlm_resp.raise_for_status()
                    self._record_vlm_success()
                    break
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code >= 500:
                        self._record_vlm_failure(camera, exc)
                    raise
                except _RETRYABLE_VLM_ERRORS as exc:
                    if attempt + 1 >= max_attempts:
                        self._record_vlm_failure(camera, exc)
                        raise
                    backoff = self._cfg.retry_backoff_seconds
                    if backoff > 0.0:
                        if stop_event is not None:
                            try:
                                await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                            except TimeoutError:
                                pass
                            else:
                                return None
                        else:
                            await asyncio.sleep(backoff)
                    if await self._check_doorbell_busy(
                        camera, fresh=True, phase="vehicle-pre-retry"
                    ):
                        return None
            assert vlm_resp is not None
            body = vlm_resp.json()
            latency_ms = (time.perf_counter() - t0) * 1000.0

        content = ""
        choices = body.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            if isinstance(msg, dict):
                content = str(msg.get("content") or "")

        parsed = parse_vehicle_identification_response(
            content,
            plate_regex=plate_regex or self._cfg.plate_regex,
            min_confidence=self._cfg.min_vlm_confidence
            if min_vlm_confidence is None
            else min_vlm_confidence,
        )
        if parsed is None:
            if on_complete is not None:
                on_complete(latency_ms, False)
            LOGGER.info(
                "[vehicle-id:%s] unparseable response (source=%s, latency_ms=%.1f, crop=%dx%d)",
                camera,
                source,
                latency_ms,
                crop_size[0],
                crop_size[1],
            )
            return None

        if not allow_vlm_plate:
            parsed["plate"] = ""
            parsed["plate_confidence"] = 0.0

        if on_complete is not None:
            on_complete(latency_ms, bool(parsed["plate"]))

        LOGGER.info(
            "[vehicle-id:%s] completed (source=%s, latency_ms=%.1f, crop=%dx%d, plate_present=%s, make=%s)",
            camera,
            source,
            latency_ms,
            crop_size[0],
            crop_size[1],
            bool(parsed["plate"]),
            parsed["make"] or "unknown",
        )
        return VehicleIdentification(
            camera=camera,
            event_id=event_id,
            plate=parsed["plate"],
            plate_confidence=parsed["plate_confidence"],
            plate_source="vlm" if parsed["plate"] else "",
            color=parsed["color"],
            make=parsed["make"],
            model=parsed["model"],
            body_style=parsed["body_style"],
            commercial_brand=parsed["commercial_brand"],
            distinguishing_marks=parsed["distinguishing_marks"],
            prose=parsed["prose"],
            latency_ms=latency_ms,
            crop_size=crop_size,
            timestamp_iso=datetime.now(UTC).isoformat(),
            source=source,
        )


class LprMqttPublisher:
    """Publishes HA MQTT Discovery and verified VLM license plate reads."""

    def __init__(
        self,
        publish_fn: Any,
        *,
        mqtt_prefix: str = "perimeter/lpr",
        discovery_prefix: str = "homeassistant",
        model_id: str = "OpenAI-compatible VLM",
        availability_topic: str = "perimeter/status",
    ) -> None:
        self._publish = publish_fn
        self._mqtt_prefix = mqtt_prefix.strip().rstrip("/")
        self._discovery_prefix = discovery_prefix.strip().rstrip("/")
        self._model_id = model_id.strip() or "OpenAI-compatible VLM"
        self._availability_topic = availability_topic.strip()

    def state_topic(self, camera: str) -> str:
        return f"{self._mqtt_prefix}/{camera}"

    def discovery_topic(self, camera: str) -> str:
        return f"{self._discovery_prefix}/sensor/home_perimeter_agent/{camera}_lpr/config"

    def publish_discovery(self, camera: str, display_name: str) -> None:
        if not self._discovery_prefix:
            return
        payload: dict[str, Any] = {
            "name": f"{display_name} VLM License Plate",
            "unique_id": f"home_perimeter_agent_{camera}_vlm_lpr",
            "state_topic": self.state_topic(camera),
            "value_template": "{{ value_json.plate }}",
            "json_attributes_topic": self.state_topic(camera),
            "icon": "mdi:car-info",
            "device": {
                "identifiers": [f"home_perimeter_agent_lpr_{camera}"],
                "name": f"Perimeter LPR ({display_name})",
                "manufacturer": "home-perimeter-agent",
                "model": f"Cropped Snapshot + {self._model_id}",
            },
        }
        if self._availability_topic:
            payload["availability_topic"] = self._availability_topic
            payload["payload_available"] = "online"
            payload["payload_not_available"] = "offline"
        self._publish(self.discovery_topic(camera), json.dumps(payload), retain=True, qos=1)
        LOGGER.debug("Published LPR MQTT Discovery for camera=%s", camera)

    def publish_plate(self, result: LprVlmResult) -> None:
        payload = {
            "camera": result.camera,
            "event_id": result.event_id,
            "plate": result.plate,
            "confidence": round(result.confidence, 4),
            "latency_ms": round(result.latency_ms, 1),
            "crop_size": f"{result.crop_size[0]}x{result.crop_size[1]}",
            "timestamp": result.timestamp_iso,
            "source": result.source,
        }
        self._publish(self.state_topic(result.camera), json.dumps(payload), retain=True, qos=1)

    def publish_idle(self, camera: str) -> None:
        payload = {
            "camera": camera,
            "plate": "Idle",
            "status": "idle",
            "timestamp": datetime.now(UTC).isoformat(),
        }
        self._publish(self.state_topic(camera), json.dumps(payload), retain=True, qos=1)
