from __future__ import annotations

import json
import sys
import urllib.request

DEFAULT_HEALTHZ_URL = "http://127.0.0.1:8191/healthz"


def check_health(url: str = DEFAULT_HEALTHZ_URL, timeout: float = 5.0) -> int:
    """Return 0 when the service responds HTTP 200 with ok=true, else 1."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status != 200:
                return 1
            raw = resp.read().decode("utf-8")
            payload = json.loads(raw)
            return 0 if isinstance(payload, dict) and payload.get("ok") is True else 1
    except Exception:
        return 1


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    url = args[0] if args else DEFAULT_HEALTHZ_URL
    return check_health(url)


if __name__ == "__main__":
    raise SystemExit(main())
