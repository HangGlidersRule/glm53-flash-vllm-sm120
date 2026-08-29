#!/usr/bin/env python3
"""Fail when image configuration contains credential-like values."""

from __future__ import annotations

import json
import re
import sys
from typing import Any


SENSITIVE_NAME = re.compile(
    r"(?:^|[_\-.])(password|passwd|secret|token|credential|private[_-]?key)"
    r"(?:$|[_\-.])",
    re.IGNORECASE,
)
SENSITIVE_VALUE = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"(?i)\bhttps?://[^/\s:@]+:[^/\s@]+@"),
)


def configured_values(image: dict[str, Any]):
    config = image.get("Config") or {}
    for item in config.get("Env") or ():
        name, separator, value = item.partition("=")
        if separator:
            yield f"Env.{name}", name, value
    for name, value in (config.get("Labels") or {}).items():
        yield f"Labels.{name}", name, str(value)


def main() -> int:
    images = json.load(sys.stdin)
    failures: list[str] = []
    for image in images:
        for location, name, value in configured_values(image):
            if value and SENSITIVE_NAME.search(name):
                failures.append(f"{location} contains a non-empty sensitive value")
            if any(pattern.search(value) for pattern in SENSITIVE_VALUE):
                failures.append(f"{location} resembles a credential")
    if failures:
        raise SystemExit("FAIL image secret scan: " + "; ".join(failures))
    print("PASS image configuration contains no secret values")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
