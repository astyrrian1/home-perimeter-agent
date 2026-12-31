from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx

LOGGER = logging.getLogger(__name__)

MAX_STT_BYTES_16K = 16000 * 2 * 30

_THOUGHT_BLOCK_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^<>|]{1,48}\|>|<(?:/?)(?:nospeech|s|unk|pad|bos|eos)>")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")
_FILLER_WORDS = frozenset(
    {
        "uh",
        "um",
        "hm",
        "hmm",
        "er",
        "ah",
        "eh",
        "oh",
        "mm",
        "mhm",
        "huh",
        "shh",
        "uhh",
        "umm",
    }
)


def clean_stt_transcript(raw_text: str) -> str:
    """Strip Granite `<|nospeech|>` and special/control tokens and normalize whitespace."""
    if not raw_text:
        return ""
    cleaned = _THOUGHT_BLOCK_RE.sub(" ", raw_text)
    cleaned = _SPECIAL_TOKEN_RE.sub(" ", cleaned)
    return " ".join(cleaned.split()).strip()


def extract_real_lexical_words(text: str) -> list[str]:
    """Extract real lexical words excluding filler vocalizations."""
    cleaned = clean_stt_transcript(text)
    if not cleaned:
        return []
    words = [w for w in _WORD_RE.findall(cleaned) if w.lower() not in _FILLER_WORDS]
    # Reject noise consisting solely of isolated single-letter artifacts like "a i".
    if not any(len(w) >= 2 for w in words):
        return []
    return words


def passes_word_gate(text: str, *, min_words: int = 2) -> tuple[bool, str, list[str]]:
    """Return (accepted, cleaned_transcript, real_words)."""
    cleaned = clean_stt_transcript(text)
    words = extract_real_lexical_words(cleaned)
    return len(words) >= min_words, cleaned, words


def encode_pcm_multipart(model_id: str, pcm16_16k: bytes) -> tuple[bytes, str]:
    bounded = pcm16_16k[:MAX_STT_BYTES_16K]
    boundary = f"----HomePerimeterSTT{uuid.uuid4().hex}"
    body = b"".join(
        [
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="model"\r\n\r\n'
                f"{model_id}\r\n"
            ).encode(),
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="clip.pcm"\r\n'
                "Content-Type: audio/pcm;rate=16000;channels=1\r\n\r\n"
            ).encode(),
            bounded,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    return body, f"multipart/form-data; boundary={boundary}"


@dataclass(frozen=True)
class TranscriptionResult:
    accepted: bool
    transcript: str
    raw_text: str
    words: tuple[str, ...]
    latency_ms: float
    reason: str


class GraniteSttClient:
    """Async client for Halo Granite Speech STT (/v1/audio/transcriptions, serialized)."""

    def __init__(
        self,
        base_url: str,
        *,
        model_id: str = "ibm-granite/granite-speech-5.0-470m-turboctc",
        timeout_seconds: float = 10.0,
        min_words: int = 2,
        doorbell_busy_check: Callable[[], Awaitable[bool]] | None = None,
        doorbell_busy_fresh_check: Callable[[], Awaitable[bool]] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model_id = model_id
        self._timeout = httpx.Timeout(timeout_seconds)
        self._min_words = min_words
        self._doorbell_busy_check = doorbell_busy_check
        self._doorbell_busy_fresh_check = doorbell_busy_fresh_check
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        # Granite runs with resident_requests=1; serialize all audio clips.
        self._semaphore = asyncio.Semaphore(1)

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
                limits=httpx.Limits(
                    max_connections=2,
                    max_keepalive_connections=2,
                    keepalive_expiry=4.5,
                ),
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _is_doorbell_busy(self, *, fresh: bool = False) -> bool:
        check = (
            self._doorbell_busy_fresh_check
            if (fresh and self._doorbell_busy_fresh_check is not None)
            else self._doorbell_busy_check
        )
        if check is None:
            return False
        try:
            return bool(await check())
        except Exception as exc:
            LOGGER.warning(
                "Doorbell duplex safety check failed (%s); failing closed and deferring STT",
                exc,
            )
            return True

    async def transcribe_and_gate(self, pcm16_16k: bytes) -> TranscriptionResult:
        if not pcm16_16k:
            return TranscriptionResult(
                accepted=False,
                transcript="",
                raw_text="",
                words=(),
                latency_ms=0.0,
                reason="empty_audio",
            )

        if await self._is_doorbell_busy(fresh=False):
            return TranscriptionResult(
                accepted=False,
                transcript="",
                raw_text="",
                words=(),
                latency_ms=0.0,
                reason="deferred_doorbell_active",
            )

        body, content_type = encode_pcm_multipart(self._model_id, pcm16_16k)
        async with self._semaphore:
            # Re-check fresh (uncached) after acquiring semaphore in case a doorbell turn started.
            if await self._is_doorbell_busy(fresh=True):
                return TranscriptionResult(
                    accepted=False,
                    transcript="",
                    raw_text="",
                    words=(),
                    latency_ms=0.0,
                    reason="deferred_doorbell_active",
                )
            t0 = time.perf_counter()
            try:
                client = self._get_client()
                try:
                    resp = await client.post(
                        "/v1/audio/transcriptions",
                        content=body,
                        headers={"Content-Type": content_type},
                    )
                except httpx.RemoteProtocolError as exc:
                    if await self._is_doorbell_busy(fresh=True):
                        return TranscriptionResult(
                            accepted=False,
                            transcript="",
                            raw_text="",
                            words=(),
                            latency_ms=0.0,
                            reason="deferred_doorbell_active",
                        )
                    LOGGER.debug("Retrying Granite STT after stale keepalive error: %s", exc)
                    resp = await client.post(
                        "/v1/audio/transcriptions",
                        content=body,
                        headers={"Content-Type": content_type},
                    )
                resp.raise_for_status()
                payload = resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                LOGGER.warning("Granite STT request failed: %s", exc)
                return TranscriptionResult(
                    accepted=False,
                    transcript="",
                    raw_text="",
                    words=(),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    reason="stt_error",
                )
            latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_text = str(payload.get("text") or "")
        accepted, cleaned, words = passes_word_gate(raw_text, min_words=self._min_words)
        reason = (
            "accepted" if accepted else ("nospeech_or_empty" if not cleaned else "below_min_words")
        )
        return TranscriptionResult(
            accepted=accepted,
            transcript=cleaned if accepted else "",
            raw_text=raw_text,
            words=tuple(words),
            latency_ms=latency_ms,
            reason=reason,
        )

    async def healthcheck(self) -> bool:
        try:
            resp = await self._get_client().get("/v1/models")
            return resp.status_code == 200
        except Exception:
            return False
