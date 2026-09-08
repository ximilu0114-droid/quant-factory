"""Explicit DEV-only observations of factor revisions with no portfolio adjustment.

An unchanged official reference price does not certify absence of all economic
events. These records preserve a source diagnosis, never grant research authority,
and never produce cash, shares, receivables or inferred dividend instructions.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass, fields
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd


class FactorRevisionError(ValueError):
    """The declared source revision does not match its exact execution evidence."""


def _date(value, name):
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise FactorRevisionError(f"factor revision {name}: explicit session required") from exc
    if pd.isna(parsed) or parsed.tzinfo is not None or parsed != parsed.normalize():
        raise FactorRevisionError(f"factor revision {name}: timezone-free session required")
    return parsed


def _decimal(value, name):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise FactorRevisionError(f"factor revision {name}: exact source number required")
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise FactorRevisionError(f"factor revision {name}: invalid decimal") from exc
    if not result.is_finite() or result <= 0:
        raise FactorRevisionError(f"factor revision {name}: finite positive source number required")
    return result


def _hash(payload):
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class FactorRevisionInstruction:
    code: str
    previous_session: pd.Timestamp
    session: pd.Timestamp
    previous_factor: Decimal
    current_factor: Decimal
    previous_close: Decimal
    official_pre_close: Decimal
    snapshot_id: str
    manifest_hash: str
    diagnostic_hash: str
    source_hash: str

    def __post_init__(self):
        for name in ("code", "snapshot_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise FactorRevisionError(f"factor revision {name}: explicit identity required")
        for name in ("manifest_hash", "diagnostic_hash", "source_hash"):
            value = getattr(self, name)
            if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
                raise FactorRevisionError(f"factor revision {name}: SHA-256 required")
        for name in ("previous_session", "session"):
            object.__setattr__(self, name, _date(getattr(self, name), name))
        if self.previous_session >= self.session:
            raise FactorRevisionError("factor revision previous_session must precede session")
        for name in ("previous_factor", "current_factor", "previous_close", "official_pre_close"):
            object.__setattr__(self, name, _decimal(getattr(self, name), name))
        if self.previous_factor == self.current_factor:
            raise FactorRevisionError("factor revision requires an actual raw factor change")
        if self.previous_close != self.official_pre_close:
            raise FactorRevisionError(
                "DEV factor revision requires exactly unchanged raw official pre_close"
            )

    def canonical_dict(self):
        result = {item.name: getattr(self, item.name) for item in fields(self)}
        for name, value in tuple(result.items()):
            if isinstance(value, pd.Timestamp):
                result[name] = value.date().isoformat()
            elif isinstance(value, Decimal):
                rendered = format(value, "f")
                result[name] = rendered.rstrip("0").rstrip(".") if "." in rendered else rendered
        return {
            "schema_version": "quantfactory.dev-factor-revision.v1",
            "trust": "DEMO_UNVERIFIED",
            "portfolio_effect": "NONE",
            **result,
        }

    def to_dict(self):
        return self.canonical_dict()

    @property
    def instruction_hash(self):
        return _hash(self.canonical_dict())


def hash_factor_revision_schedule(instructions):
    if type(instructions) is not tuple or any(
        type(item) is not FactorRevisionInstruction for item in instructions
    ):
        raise FactorRevisionError("DEV factor revisions require an exact instruction tuple")
    keys = [(item.code, item.session) for item in instructions]
    if len(set(keys)) != len(keys):
        raise FactorRevisionError("duplicate factor revision security/session")
    return _hash(
        [
            item.canonical_dict()
            for item in sorted(instructions, key=lambda item: (item.session, item.code))
        ]
    )


def _matches_quote(actual, expected):
    if isinstance(actual, (bool, np.bool_)):
        return False
    try:
        value = float(actual)
        if not math.isfinite(value) or value <= 0:
            return False
        if Decimal(str(value)) == expected:
            return True
        # Qlib's feature store uses IEEE-754 little-endian float32. Accept
        # exactly its decoded value, never a band of values near that value.
        encoded = struct.unpack("<f", struct.pack("<f", float(expected)))[0]
        return math.isfinite(encoded) and value == encoded
    except (ValueError, TypeError, OverflowError, struct.error):
        return False


def verify_factor_revision_quotes(instruction, *, previous_session, previous_quote, current_quote):
    """Check raw source identity against actual raw/float32 execution observations."""
    if (
        type(instruction) is not FactorRevisionInstruction
        or previous_session != instruction.previous_session
    ):
        raise FactorRevisionError(
            "factor revision does not name the actual previous market session"
        )
    required_flags = (
        (previous_quote, "factor_observed", True),
        (current_quote, "factor_observed", True),
        (current_quote, "pre_close_observed", True),
        (current_quote, "pre_close_derived", False),
    )
    if any(
        not isinstance(quote.get(name), (bool, np.bool_)) or bool(quote[name]) != expected
        for quote, name, expected in required_flags
    ):
        raise FactorRevisionError(
            "factor revision requires observed factors and non-derived official pre_close"
        )
    values = (
        (previous_quote.get("$factor"), instruction.previous_factor),
        (current_quote.get("$factor"), instruction.current_factor),
        (previous_quote.get("$close"), instruction.previous_close),
        (current_quote.get("$pre_close"), instruction.official_pre_close),
    )
    if not all(_matches_quote(actual, expected) for actual, expected in values):
        raise FactorRevisionError(
            "factor revision differs from exact raw or float32 execution quote"
        )
