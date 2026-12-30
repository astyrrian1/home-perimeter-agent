#!/usr/bin/env python3
"""Check tracked (or staged) files for private config, network addresses, and secrets."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import PurePosixPath

FORBIDDEN_EXACT_NAMES = frozenset({".env", "perimeter.yaml", "templates.toml"})
ALLOWED_ENV_NAMES = frozenset({".env.example"})

BUILTIN_CONTENT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "rfc1918_10",
        re.compile(
            r"\b10\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r"\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r"\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
    ),
    (
        "rfc1918_172",
        re.compile(
            r"\b172\.(?:1[6-9]|2\d|3[01])"
            r"\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r"\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
    ),
    (
        "rfc1918_192_168",
        re.compile(
            r"\b192\.168\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
            r"\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
    ),
    (
        "dot_local_hostname",
        re.compile(r"\b[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.local\b"),
    ),
    (
        "github_pat",
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    ),
    (
        "api_sk_token",
        re.compile(r"sk-[A-Za-z0-9]{20,}"),
    ),
    (
        "bearer_token",
        re.compile(r"Bearer [A-Za-z0-9._-]{20,}"),
    ),
)


def _git_output(args: Sequence[str]) -> bytes:
    proc = subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
    )
    return proc.stdout


def _list_files(*, staged: bool) -> list[str]:
    if staged:
        raw = _git_output(["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"])
    else:
        raw = _git_output(["ls-files", "-z"])
    return [
        entry.decode("utf-8", errors="surrogateescape") for entry in raw.split(b"\x00") if entry
    ]


def _read_file_bytes(rel_path: str, *, staged: bool) -> bytes | None:
    if staged:
        return _git_output(["show", f":{rel_path}"])
    try:
        with open(rel_path, "rb") as handle:
            return handle.read()
    except FileNotFoundError:
        return None


def _is_forbidden_filename(rel_path: str) -> str | None:
    name = PurePosixPath(rel_path).name.lower()
    if name in FORBIDDEN_EXACT_NAMES:
        return f"forbidden_file:{name}"
    if name.endswith(".env") and name not in ALLOWED_ENV_NAMES:
        return "forbidden_env_file"
    return None


def _load_denylist_rules(path: str | None) -> list[tuple[str, re.Pattern[str]]]:
    if not path:
        return []
    rules: list[tuple[str, re.Pattern[str]]] = []
    with open(path, encoding="utf-8") as handle:
        for idx, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                compiled = re.compile(line)
            except re.error as exc:
                raise ValueError(f"Invalid regex in denylist {path}:{idx}: {exc}") from exc
            rules.append((f"denylist_line_{idx}", compiled))
    return rules


def check_hygiene(*, staged: bool = False, denylist_file: str | None = None) -> list[str]:
    rules = list(BUILTIN_CONTENT_RULES)
    rules.extend(_load_denylist_rules(denylist_file))

    findings: list[str] = []
    for rel_path in _list_files(staged=staged):
        name_reason = _is_forbidden_filename(rel_path)
        if name_reason is not None:
            findings.append(f"{rel_path}: {name_reason}")

        raw_bytes = _read_file_bytes(rel_path, staged=staged)
        if raw_bytes is None or b"\x00" in raw_bytes:
            continue
        text = raw_bytes.decode("utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in rules:
                if pattern.search(line) is not None:
                    findings.append(f"{rel_path}:{line_no}: {rule_name}")
    return findings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail if tracked or staged files contain private config or secrets."
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Inspect staged index blobs instead of all tracked files.",
    )
    parser.add_argument(
        "--denylist-file",
        default=None,
        help="Optional file containing line-separated regexes (blank lines and # comments ignored).",
    )
    args = parser.parse_args(argv)

    try:
        findings = check_hygiene(staged=args.staged, denylist_file=args.denylist_file)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Hygiene check error: {exc}", file=sys.stderr)
        return 2

    if findings:
        print("Public hygiene check failed:", file=sys.stderr)
        for item in findings:
            print(f"  - {item}", file=sys.stderr)
        return 1

    scope = "staged" if args.staged else "tracked"
    print(f"Public hygiene check passed ({scope} files clean).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
