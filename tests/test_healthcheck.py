from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from typing import Any

import pytest

from home_perimeter_agent.healthcheck import check_health, main


class _FakeResponse:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self._buf = io.BytesIO(body)

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def test_healthcheck_returns_zero_on_http_200_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_open(url: str, timeout: float = 5.0) -> _FakeResponse:
        assert url == "http://127.0.0.1:8191/healthz"
        assert timeout == 5.0
        return _FakeResponse(200, json.dumps({"ok": True}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_open)
    assert check_health() == 0
    assert main(["http://127.0.0.1:8191/healthz"]) == 0


def test_healthcheck_returns_one_on_non_200_or_not_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: _FakeResponse(503, json.dumps({"ok": True}).encode("utf-8")),
    )
    assert check_health() == 1

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: _FakeResponse(200, json.dumps({"ok": False}).encode("utf-8")),
    )
    assert check_health() == 1


def test_healthcheck_returns_one_on_transport_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    assert check_health() == 1
