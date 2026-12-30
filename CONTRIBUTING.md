# Contributing to home-perimeter-agent

Thank you for your interest in contributing to `home-perimeter-agent`.

## Development Setup

```bash
uv sync --extra dev
```

## Required Quality Checks

Run all checks locally before opening a pull request:

```bash
uv run ruff format --check
uv run ruff check
uv run mypy
uv run pytest
```

## Engineering & Safety Expectations

- **Fail closed by default:** Missing, `off`, `unknown`, `unavailable`, or unhydrated Home Assistant states and unreachable duplex-safety endpoints must suppress side effects.
- **No secrets or personal data in commits:** Never commit real tokens, `.env` / `perimeter.env` files, `config/perimeter.yaml`, private LAN IPs, license plates, or personal identifiers. Use RFC 5737 documentation addresses (`192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`) in examples and tests.
- **Log hygiene:** Never log raw speech transcripts, license plates, or bearer tokens at `INFO` or `WARNING` levels.
- **Regression tests:** Add focused unit tests for every bug fix or policy edge case.
