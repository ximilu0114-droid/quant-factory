"""Explicit DEV references for cash-only ex-dates without a traded closing price.

The schedule binds separately sourced full-day suspensions and official reference
terms. It changes valuation only, never quotes, trading permission, or entitlements.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, fields
from decimal import Decimal

import pandas as pd

from src.backtest.corporate_action_events import ExplicitCorporateActionInstruction


class SuspendedActionReferenceError(ValueError):
    """A DEV suspension reference is incomplete or contradicts its execution inputs."""


def _hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def hash_suspended_reference_action(action: ExplicitCorporateActionInstruction) -> str:
    """Bind all existing action identity, dates, source hash, and economic terms."""
    if type(action) is not ExplicitCorporateActionInstruction:
        raise SuspendedActionReferenceError("exact explicit corporate action required")
    return _hash(action.canonical_dict())


def _date(value: object) -> pd.Timestamp:
    if not isinstance(value, (str, pd.Timestamp)):
        # datetime.date from sealed provider rows is also accepted, but integers
        # must never be interpreted as nanoseconds since the epoch.
        from datetime import date

        if not isinstance(value, date):
            raise SuspendedActionReferenceError("explicit daily reference date required")
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise SuspendedActionReferenceError("invalid daily reference date") from exc
    if pd.isna(result) or result.tz is not None or result != result.normalize():
        raise SuspendedActionReferenceError("timezone-free finite daily date required")
    return result


def _amount(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, Decimal, int, float)):
        raise SuspendedActionReferenceError("explicit finite reference decimal required")
    try:
        result = Decimal(str(value))
    except (ArithmeticError, ValueError) as exc:
        raise SuspendedActionReferenceError("invalid reference decimal") from exc
    if not result.is_finite() or result < 0:
        raise SuspendedActionReferenceError("finite nonnegative reference decimal required")
    return result


@dataclass(frozen=True, slots=True)
class DevSuspendedActionReference:
    """Source-bound cash-only mark deduction; gross rights and reference stay distinct."""

    action_id: str
    action_hash: str
    code: str
    ex_date: pd.Timestamp
    last_trade_session: pd.Timestamp
    previous_close: Decimal
    gross_cash_per_share: Decimal
    reference_cash_per_share: Decimal
    reference_stock_ratio_per_share: Decimal
    suspension_sessions: tuple[pd.Timestamp, ...]
    snapshot_id: str
    manifest_hash: str
    diagnostic_hash: str
    source_hash: str

    def __post_init__(self) -> None:
        for name in ("action_id", "code", "snapshot_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise SuspendedActionReferenceError(
                    "explicit action/code/snapshot identity required"
                )
        for name in ("action_hash", "manifest_hash", "diagnostic_hash", "source_hash"):
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise SuspendedActionReferenceError("exact lowercase source SHA256 required")
        for name in ("ex_date", "last_trade_session"):
            object.__setattr__(self, name, _date(getattr(self, name)))
        for name in (
            "previous_close",
            "gross_cash_per_share",
            "reference_cash_per_share",
            "reference_stock_ratio_per_share",
        ):
            object.__setattr__(self, name, _amount(getattr(self, name)))
        if (
            self.last_trade_session >= self.ex_date
            or not 0 < self.reference_cash_per_share <= self.gross_cash_per_share
            or self.reference_cash_per_share >= self.previous_close
            or self.reference_stock_ratio_per_share != 0
        ):
            raise SuspendedActionReferenceError("unsupported cash-only suspended reference terms")
        if type(self.suspension_sessions) is not tuple or not self.suspension_sessions:
            raise SuspendedActionReferenceError(
                "explicit full-day suspension session tuple required"
            )
        sessions = tuple(_date(day) for day in self.suspension_sessions)
        if (
            tuple(sorted(set(sessions))) != sessions
            or sessions[0] <= self.last_trade_session
            or sessions[-1] != self.ex_date
        ):
            raise SuspendedActionReferenceError("suspension sessions must end on the exact ex-date")
        object.__setattr__(self, "suspension_sessions", sessions)

    def matches_action(self, action: ExplicitCorporateActionInstruction) -> bool:
        return (
            type(action) is ExplicitCorporateActionInstruction
            and action.action_id == self.action_id
            and action.code == self.code
            and action.ex_date == self.ex_date
            and action.stock_ratio_per_share == 0
            and 0 < Decimal(str(action.net_cash_per_share)) <= self.gross_cash_per_share
            and hash_suspended_reference_action(action) == self.action_hash
        )

    def to_dict(self) -> dict:
        result = {item.name: getattr(self, item.name) for item in fields(self)}
        for name, value in tuple(result.items()):
            if isinstance(value, pd.Timestamp):
                result[name] = value.date().isoformat()
            elif isinstance(value, Decimal):
                result[name] = str(value)
        result["suspension_sessions"] = [day.date().isoformat() for day in self.suspension_sessions]
        return {
            "schema_version": "quantfactory.dev-suspended-action-reference.v1",
            "trust": "DEMO_UNVERIFIED",
            "research_ready": False,
            "effect": "STALE_MARK_ONLY_NO_QUOTE_OR_CASH_OR_STOCK_MUTATION",
            **result,
        }

    @property
    def instruction_hash(self) -> str:
        return _hash(self.to_dict())


def hash_suspended_action_reference_schedule(
    instructions: tuple[DevSuspendedActionReference, ...],
) -> str:
    if type(instructions) is not tuple or any(
        type(item) is not DevSuspendedActionReference for item in instructions
    ):
        raise SuspendedActionReferenceError("exact DEV suspended reference tuple required")
    ids = [item.action_id for item in instructions]
    keys = [(item.code, item.ex_date) for item in instructions]
    if len(set(ids)) != len(ids) or len(set(keys)) != len(keys):
        raise SuspendedActionReferenceError("duplicate suspended action reference")
    return _hash([item.to_dict() for item in sorted(instructions, key=lambda item: item.action_id)])
