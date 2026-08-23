"""Small, deterministic secret redaction for local logs and persisted errors."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable

_SECRET_ENV_NAMES = (
    "TUSHARE_TOKEN",
    "MINIMAX_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "QWEN_API_KEY",
)
_PATTERNS = (
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+"),
    re.compile(r"(?i)((?:api[_ -]?key|token|secret)\s*[:=]\s*)[^\s,;]+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
)


def redact_secrets(value: object, *, additional_secrets: Iterable[str] = ()) -> str:
    """Return a display-safe error string without changing its reason category."""
    text = str(value)
    known = [os.environ.get(name, "") for name in _SECRET_ENV_NAMES]
    known.extend(additional_secrets)
    for secret in sorted({item for item in known if len(item) >= 8}, key=len, reverse=True):
        text = text.replace(secret, "<redacted>")
    for pattern in _PATTERNS:
        if pattern.groups:
            text = pattern.sub(r"\1<redacted>", text)
        else:
            text = pattern.sub("<redacted>", text)
    return text
