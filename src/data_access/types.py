"""Shared, immutable vocabulary for guarded market-data access."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from zoneinfo import ZoneInfo

UNSEALED_DEMO_PROTOCOL = "UNSEALED-DEMO"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
A_SHARE_MARKET_TIMEZONE = ZoneInfo("Asia/Shanghai")


class DataPlane(str, Enum):
    """Physical trust boundary containing a dataset."""

    DEV = "dev"
    LOCKED = "locked"


class AccessPurpose(str, Enum):
    """Research use for which data is requested."""

    INGEST = "ingest"
    DEMO = "demo"
    RESEARCH = "research"
    OPTIMIZE = "optimize"
    WINDOW_OOS = "window_oos"
    LOCKED_ADMIN = "locked_admin"
    LOCKED_EVAL = "locked_eval"


@dataclass(frozen=True, slots=True)
class RunDataContext:
    """Identity and provenance that every data authorization must bind."""

    run_id: str
    actor: str
    protocol_hash: str
    snapshot_id: str
    plane: DataPlane | str
    purpose: AccessPurpose | str
    family_id: str | None = None
    candidate_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "plane", _coerce_enum(DataPlane, self.plane, "plane"))
        object.__setattr__(
            self,
            "purpose",
            _coerce_enum(AccessPurpose, self.purpose, "purpose"),
        )
        for field in ("run_id", "actor", "snapshot_id"):
            _require_text(getattr(self, field), field)
        for field in ("family_id", "candidate_id"):
            value = getattr(self, field)
            if value is not None:
                _require_text(value, field)

        if self.protocol_hash == UNSEALED_DEMO_PROTOCOL:
            if self.plane is not DataPlane.DEV or self.purpose is not AccessPurpose.DEMO:
                raise ValueError(f"{UNSEALED_DEMO_PROTOCOL} 仅允许用于 DEV/DEMO 上下文")
        elif not _SHA256_RE.fullmatch(self.protocol_hash):
            raise ValueError("protocol_hash 必须是完整 SHA-256 或 UNSEALED-DEMO")

    def to_dict(self) -> dict[str, object]:
        """Return the canonical representation used by permits and audit hashes."""
        return {
            "run_id": self.run_id,
            "actor": self.actor,
            "protocol_hash": self.protocol_hash,
            "snapshot_id": self.snapshot_id,
            "plane": self.plane.value,
            "purpose": self.purpose.value,
            "family_id": self.family_id,
            "candidate_id": self.candidate_id,
        }


@dataclass(frozen=True, slots=True)
class DateWindow:
    """Inclusive event-date window; incomplete or inverted ranges are invalid."""

    start: date | str
    end: date | str

    def __post_init__(self) -> None:
        start = parse_date(self.start, "start")
        end = parse_date(self.end, "end")
        if start > end:
            raise ValueError("日期窗口要求 start 不得晚于 end")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    def to_dict(self) -> dict[str, str]:
        """Return ISO dates for stable serialization."""
        return {"start": self.start.isoformat(), "end": self.end.isoformat()}

    def contains(self, other: DateWindow) -> bool:
        """Return whether ``other`` is wholly inside this inclusive window."""
        if not isinstance(other, DateWindow):
            raise TypeError("other 必须是 DateWindow")
        return self.start <= other.start and other.end <= self.end


def parse_date(value: date | str, field: str) -> date:
    """Parse an exact ISO calendar date without guessing formats."""
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{field} 必须是 YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} 必须是 YYYY-MM-DD") from exc


def is_sha256(value: str) -> bool:
    """Return whether ``value`` is a full lowercase SHA-256 digest."""
    return bool(_SHA256_RE.fullmatch(value))


def market_date(value: datetime, field: str = "timestamp") -> date:
    """Return the A-share market calendar date of an aware timestamp."""
    if not isinstance(value, datetime):
        raise TypeError(f"{field} 必须是带时区 datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} 必须带时区")
    return value.astimezone(A_SHARE_MARKET_TIMEZONE).date()


def _coerce_enum(enum_type, value: object, field: str):
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"未知 {field}: {value!r}") from exc


def _require_text(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 不得为空")
    if any(ord(character) < 32 for character in value):
        raise ValueError(f"{field} 不得包含控制字符")
