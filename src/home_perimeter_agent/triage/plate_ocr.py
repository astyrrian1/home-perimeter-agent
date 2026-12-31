from __future__ import annotations

import asyncio
import io
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import av
import httpx
import numpy as np
from av.container import InputContainer

from ..settings import PlateOcrConfig
from .lpr_vlm import _NON_PLATE_TOKENS

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PlateOcrResult:
    plate: str
    min_char_confidence: float
    mean_char_confidence: float
    raw_plate_width: int
    raw_plate_height: int
    latency_ms: float
    accepted: bool
    reject_reason: str = ""  # "" | too_small | low_confidence | invalid_plate | no_snapshot | unavailable


def crop_plate_from_snapshot(
    jpeg_bytes: bytes,
    *,
    plate_box: tuple[float, float, float, float],
    detect_width: int = 0,
    detect_height: int = 0,
    padding_ratio: float = 0.05,
) -> tuple[np.ndarray[Any, np.dtype[np.uint8]], int, int]:
    """Decode JPEG, scale plate box to source pixels, compute pre-pad size, and crop."""
    with av.open(io.BytesIO(jpeg_bytes)) as container:
        assert isinstance(container, InputContainer)
        frame = next(container.decode(video=0))
        arr = frame.to_ndarray(format="rgb24")

    src_h, src_w, _ = arr.shape
    x1, y1, x2, y2 = plate_box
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

    raw_w = max(0, round(px2 - px1))
    raw_h = max(0, round(py2 - py1))
    pad_x = max(0.0, px2 - px1) * max(0.0, padding_ratio)
    pad_y = max(0.0, py2 - py1) * max(0.0, padding_ratio)

    cx1 = max(0, math.floor(px1 - pad_x))
    cy1 = max(0, math.floor(py1 - pad_y))
    cx2 = min(src_w, math.ceil(px2 + pad_x))
    cy2 = min(src_h, math.ceil(py2 + pad_y))
    if cx2 <= cx1 or cy2 <= cy1:
        return np.empty((0, 0, 3), dtype=np.uint8), raw_w, raw_h

    crop = np.ascontiguousarray(arr[cy1:cy2, cx1:cx2, :], dtype=np.uint8)
    return crop, raw_w, raw_h


def parse_ocr_prediction(
    raw_plate: str,
    char_probs: Sequence[float] | np.ndarray[Any, Any],
    *,
    pad_char: str = "_",
    plate_regex: str = r"^[A-Z0-9]{5,8}$",
) -> tuple[str, float, float]:
    """Strip pad_char from BOTH plate and char_probs before computing min/mean confidence."""
    probs_list = [float(p) for p in np.asarray(char_probs).reshape(-1).tolist()]
    chars: list[str] = []
    aligned_probs: list[float] = []
    for idx, ch in enumerate(raw_plate):
        if ch == pad_char:
            continue
        up = ch.upper()
        if not ("A" <= up <= "Z" or "0" <= up <= "9"):
            continue
        if idx >= len(probs_list):
            return "", 0.0, 0.0
        prob = probs_list[idx]
        if not math.isfinite(prob):
            return "", 0.0, 0.0
        chars.append(up)
        aligned_probs.append(prob)

    plate = "".join(chars)
    if (
        not plate
        or not aligned_probs
        or plate in _NON_PLATE_TOKENS
        or not re.fullmatch(plate_regex, plate)
    ):
        return "", 0.0, 0.0
    min_conf = min(aligned_probs)
    mean_conf = sum(aligned_probs) / float(len(aligned_probs))
    return plate, min_conf, mean_conf


def _resolve_cached_model_files(model_name: str) -> tuple[Path, Path] | None:
    """Locate pre-downloaded ONNX model + YAML config without network access."""
    roots: list[Path] = []
    env_dir = os.environ.get("PLATE_OCR_CACHE_DIR", "").strip()
    if env_dir:
        roots.append(Path(env_dir) / model_name)
    roots.append(Path("/app/models/fast-plate-ocr") / model_name)
    for root in roots:
        if not root.is_dir():
            continue
        onnx_files = sorted(root.glob("*.onnx"))
        yaml_files = sorted(root.glob("*.yaml"))
        if onnx_files and yaml_files:
            return onnx_files[0], yaml_files[0]
    return None


def _default_recognizer_factory(model_name: str) -> Any:
    import onnxruntime as ort
    from fast_plate_ocr import LicensePlateRecognizer

    # Prevent ORT default thread-pool oversubscription/spin-wait inside many-core containers.
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 2
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    cached = _resolve_cached_model_files(model_name)
    if cached is not None:
        onnx_path, cfg_path = cached
        return LicensePlateRecognizer(
            onnx_model_path=onnx_path,
            plate_config_path=cfg_path,
            providers=["CPUExecutionProvider"],
            sess_options=sess_options,
        )
    return LicensePlateRecognizer(
        model_name,
        providers=["CPUExecutionProvider"],
        sess_options=sess_options,
    )


class PlateOcrClient:
    """Async wrapper for dedicated CPU license-plate OCR on uncropped full-res snapshots."""

    def __init__(
        self,
        cfg: PlateOcrConfig,
        *,
        ha_base_url: str = "",
        ha_token: str = "",
        snapshot_auth_token: str = "",
        frigate_proxy_base: str = "/api/frigate/notifications",
        snapshot_source: str = "ha_frigate_proxy",
        snapshot_url_template: str = "",
        timeout_seconds: float = 10.0,
        recognizer_factory: Callable[[str], Any] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._cfg = cfg
        self._ha_base_url = ha_base_url.rstrip("/")
        self._ha_token = ha_token
        self._snapshot_auth_token = snapshot_auth_token
        self._frigate_proxy_base = frigate_proxy_base.rstrip("/")
        self._snapshot_source = snapshot_source
        self._snapshot_url_template = snapshot_url_template.strip()
        self._timeout_seconds = timeout_seconds
        self._recognizer_factory = recognizer_factory or _default_recognizer_factory
        self._http = httpx.AsyncClient(timeout=timeout_seconds, transport=transport)
        self._recognizer: Any = None
        self._load_failed = False
        self._load_lock = threading.Lock()

    async def aclose(self) -> None:
        await self._http.aclose()

    def _build_snapshot_url(
        self,
        *,
        camera: str,
        event_id: str,
        snapshot_url: str | None = None,
    ) -> tuple[str | None, dict[str, str]]:
        headers: dict[str, str] = {}
        if snapshot_url:
            if self._snapshot_auth_token:
                headers["Authorization"] = f"Bearer {self._snapshot_auth_token}"
            return snapshot_url, headers
        if self._snapshot_source == "direct_url" and self._snapshot_url_template:
            url = self._snapshot_url_template.format(
                camera=quote(camera, safe=""),
                event_id=quote(event_id, safe=""),
            )
            if self._snapshot_auth_token:
                headers["Authorization"] = f"Bearer {self._snapshot_auth_token}"
            return url, headers
        if self._ha_base_url and self._ha_token:
            url = (
                f"{self._ha_base_url}{self._frigate_proxy_base}/"
                f"{quote(event_id, safe='')}/snapshot.jpg?crop=0&quality=95"
            )
            headers["Authorization"] = f"Bearer {self._ha_token}"
            return url, headers
        return None, {}

    async def _fetch_snapshot(
        self,
        *,
        camera: str,
        event_id: str,
        snapshot_url: str | None = None,
    ) -> bytes | None:
        url, headers = self._build_snapshot_url(
            camera=camera,
            event_id=event_id,
            snapshot_url=snapshot_url,
        )
        if not url:
            return None
        try:
            resp = await self._http.get(url, headers=headers)
        except httpx.HTTPError:
            LOGGER.debug("[plate-ocr:%s] snapshot fetch failed for event=%s", camera, event_id, exc_info=True)
            return None
        if resp.status_code != 200 or not resp.content:
            return None
        return resp.content

    def _ensure_recognizer(self) -> Any | None:
        with self._load_lock:
            if self._recognizer is not None:
                return self._recognizer
            if self._load_failed:
                return None
            try:
                self._recognizer = self._recognizer_factory(self._cfg.model_name)
                LOGGER.info("Loaded plate OCR model %s", self._cfg.model_name)
                return self._recognizer
            except Exception:
                self._load_failed = True
                LOGGER.warning(
                    "Plate OCR model %s unavailable; failing closed",
                    self._cfg.model_name,
                    exc_info=True,
                )
                return None

    def _run_inference_sync(
        self,
        jpeg_bytes: bytes,
        *,
        plate_box: tuple[float, float, float, float],
        detect_width: int,
        detect_height: int,
    ) -> PlateOcrResult:
        t0 = time.monotonic()
        crop_rgb, raw_w, raw_h = crop_plate_from_snapshot(
            jpeg_bytes,
            plate_box=plate_box,
            detect_width=detect_width,
            detect_height=detect_height,
            padding_ratio=self._cfg.padding_ratio,
        )
        if raw_h < self._cfg.min_plate_height_px or crop_rgb.size == 0:
            return PlateOcrResult(
                plate="",
                min_char_confidence=0.0,
                mean_char_confidence=0.0,
                raw_plate_width=raw_w,
                raw_plate_height=raw_h,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                accepted=False,
                reject_reason="too_small",
            )

        recognizer = self._ensure_recognizer()
        if recognizer is None:
            return PlateOcrResult(
                plate="",
                min_char_confidence=0.0,
                mean_char_confidence=0.0,
                raw_plate_width=raw_w,
                raw_plate_height=raw_h,
                latency_ms=(time.monotonic() - t0) * 1000.0,
                accepted=False,
                reject_reason="unavailable",
            )

        preds = recognizer.run(crop_rgb, return_confidence=True, remove_pad_char=False)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if not preds:
            return PlateOcrResult(
                plate="",
                min_char_confidence=0.0,
                mean_char_confidence=0.0,
                raw_plate_width=raw_w,
                raw_plate_height=raw_h,
                latency_ms=elapsed_ms,
                accepted=False,
                reject_reason="invalid_plate",
            )

        pred = preds[0]
        raw_plate = str(getattr(pred, "plate", "") or "")
        char_probs = getattr(pred, "char_probs", None)
        if char_probs is None:
            return PlateOcrResult(
                plate="",
                min_char_confidence=0.0,
                mean_char_confidence=0.0,
                raw_plate_width=raw_w,
                raw_plate_height=raw_h,
                latency_ms=elapsed_ms,
                accepted=False,
                reject_reason="invalid_plate",
            )

        pad_char = "_"
        rec_cfg = getattr(recognizer, "config", None)
        if rec_cfg is not None:
            cfg_pad = getattr(rec_cfg, "pad_char", None)
            if isinstance(cfg_pad, str) and len(cfg_pad) == 1:
                pad_char = cfg_pad

        plate, min_conf, mean_conf = parse_ocr_prediction(
            raw_plate,
            char_probs,
            pad_char=pad_char,
            plate_regex=self._cfg.plate_regex,
        )
        if not plate:
            return PlateOcrResult(
                plate="",
                min_char_confidence=0.0,
                mean_char_confidence=0.0,
                raw_plate_width=raw_w,
                raw_plate_height=raw_h,
                latency_ms=elapsed_ms,
                accepted=False,
                reject_reason="invalid_plate",
            )

        if min_conf < self._cfg.min_char_confidence:
            return PlateOcrResult(
                plate=plate,
                min_char_confidence=round(min_conf, 4),
                mean_char_confidence=round(mean_conf, 4),
                raw_plate_width=raw_w,
                raw_plate_height=raw_h,
                latency_ms=elapsed_ms,
                accepted=False,
                reject_reason="low_confidence",
            )

        return PlateOcrResult(
            plate=plate,
            min_char_confidence=round(min_conf, 4),
            mean_char_confidence=round(mean_conf, 4),
            raw_plate_width=raw_w,
            raw_plate_height=raw_h,
            latency_ms=elapsed_ms,
            accepted=True,
            reject_reason="",
        )

    async def read_plate(
        self,
        *,
        camera: str,
        event_id: str,
        plate_box: tuple[float, float, float, float],
        detect_width: int = 0,
        detect_height: int = 0,
        snapshot_url: str | None = None,
        jpeg_bytes: bytes | None = None,
    ) -> PlateOcrResult:
        """Fetch uncropped full-res snapshot (if not supplied) and run CPU plate OCR."""
        if not self._cfg.enabled:
            return PlateOcrResult(
                plate="",
                min_char_confidence=0.0,
                mean_char_confidence=0.0,
                raw_plate_width=0,
                raw_plate_height=0,
                latency_ms=0.0,
                accepted=False,
                reject_reason="unavailable",
            )
        raw_jpeg = jpeg_bytes
        if raw_jpeg is None:
            raw_jpeg = await self._fetch_snapshot(
                camera=camera,
                event_id=event_id,
                snapshot_url=snapshot_url,
            )
        if not raw_jpeg:
            return PlateOcrResult(
                plate="",
                min_char_confidence=0.0,
                mean_char_confidence=0.0,
                raw_plate_width=0,
                raw_plate_height=0,
                latency_ms=0.0,
                accepted=False,
                reject_reason="no_snapshot",
            )
        return await asyncio.to_thread(
            self._run_inference_sync,
            raw_jpeg,
            plate_box=plate_box,
            detect_width=detect_width,
            detect_height=detect_height,
        )
