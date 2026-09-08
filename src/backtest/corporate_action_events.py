"""Explicit, assumption-free corporate-action execution instructions.

These objects are execution inputs, not a parser for provider dividend rows.  An
upstream, manifest-bound reconciliation step must resolve dates and net economic
terms.  The runner deliberately refuses to infer tax, payment dates, stock
delivery dates, or fractional-share treatment.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date

import pandas as pd


class CorporateActionInstructionError(ValueError):
    """An explicit instruction is incomplete, ambiguous, or inconsistent."""


@dataclass(frozen=True, slots=True)
class FreshAccountCorporateActionInitialization:
    """Explicitly create a new cash-only account without historical entitlements.

    This is an account boundary, never a substitute for missing source facts.
    Its identity binds the unchanged complete corporate-action schedule.
    """

    account_start: pd.Timestamp
    initial_cash: float
    corporate_action_schedule_hash: str

    def __post_init__(self) -> None:
        if not isinstance(self.account_start, (str, date, pd.Timestamp)):
            raise CorporateActionInstructionError("account_start 必须为明确日期")
        try:
            start = pd.Timestamp(self.account_start)
        except (ValueError, TypeError) as exc:
            raise CorporateActionInstructionError("account_start 不是有效日期") from exc
        if pd.isna(start) or start.tzinfo is not None or start != start.normalize():
            raise CorporateActionInstructionError("account_start 必须为非 NaT、无时区的日频日期")
        cash = _nonnegative(self.initial_cash, "initial_cash")
        if cash <= 0:
            raise CorporateActionInstructionError("initial_cash 必须为有限正数")
        digest = self.corporate_action_schedule_hash
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise CorporateActionInstructionError("corporate_action_schedule_hash 必须为 SHA-256")
        object.__setattr__(self, "account_start", start)
        object.__setattr__(self, "initial_cash", cash)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.fresh-account-corporate-actions.v1",
            "account_start": self.account_start.date().isoformat(),
            "initial_cash": self.initial_cash,
            "corporate_action_schedule_hash": self.corporate_action_schedule_hash,
            "opening_holdings": "EMPTY",
            "opening_receivables": "ZERO",
            "prestart_record_entitlements": "ZERO_FOR_NEW_ACCOUNT_ONLY",
            "record_on_or_after_start": "OBSERVED_RECORD_CLOSE_HOLDINGS",
        }

    @property
    def contract_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(
                self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()

    @property
    def ledger_derivation(self) -> str:
        return "quantfactory.fresh-account-zero-entitlement.v1:" + self.contract_hash


def _date(value: object, field: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise CorporateActionInstructionError(f"{field} 不是有效日期") from exc
    if result.tz is not None or result != result.normalize():
        raise CorporateActionInstructionError(f"{field} 必须是无时区的日频日期")
    return result


def _nonnegative(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CorporateActionInstructionError(f"{field} 必须是有限非负数")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise CorporateActionInstructionError(f"{field} 必须是有限非负数")
    return result


@dataclass(frozen=True, slots=True)
class ExplicitCorporateActionInstruction:
    """A fully resolved portfolio-accounting instruction.

    ``net_cash_per_share`` must already reflect the intended account treatment.
    The runner does not calculate dividend tax.  Stock delivery is accepted only
    when the entitled quantity is already integral; fractional entitlements fail
    closed instead of applying an invented rounding rule.
    """

    action_id: str
    code: str
    record_date: pd.Timestamp
    ex_date: pd.Timestamp
    source_hash: str
    net_cash_per_share: float = 0.0
    cash_available_session: pd.Timestamp | None = None
    stock_ratio_per_share: float = 0.0
    stock_sellable_session: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.action_id, str) or not self.action_id.strip():
            raise CorporateActionInstructionError("action_id 必须是非空字符串")
        if not isinstance(self.code, str) or not self.code.strip():
            raise CorporateActionInstructionError("code 必须是非空字符串")
        if (
            not isinstance(self.source_hash, str)
            or len(self.source_hash) != 64
            or any(ch not in "0123456789abcdef" for ch in self.source_hash)
        ):
            raise CorporateActionInstructionError("source_hash 必须是小写 SHA-256")

        record_date = _date(self.record_date, "record_date")
        ex_date = _date(self.ex_date, "ex_date")
        if record_date >= ex_date:
            raise CorporateActionInstructionError("record_date 必须早于 ex_date")
        object.__setattr__(self, "record_date", record_date)
        object.__setattr__(self, "ex_date", ex_date)

        cash = _nonnegative(self.net_cash_per_share, "net_cash_per_share")
        stock = _nonnegative(self.stock_ratio_per_share, "stock_ratio_per_share")
        if cash == 0 and stock == 0:
            raise CorporateActionInstructionError("现金与送转权益不能同时为 0")
        object.__setattr__(self, "net_cash_per_share", cash)
        object.__setattr__(self, "stock_ratio_per_share", stock)

        payment = self.cash_available_session
        if (cash > 0) != (payment is not None):
            raise CorporateActionInstructionError("现金权益必须显式配对 cash_available_session")
        if payment is not None:
            payment = _date(payment, "cash_available_session")
            if payment < ex_date:
                raise CorporateActionInstructionError("cash_available_session 不能早于 ex_date")
            object.__setattr__(self, "cash_available_session", payment)

        sellable = self.stock_sellable_session
        if (stock > 0) != (sellable is not None):
            raise CorporateActionInstructionError("送转权益必须显式配对 stock_sellable_session")
        if sellable is not None:
            sellable = _date(sellable, "stock_sellable_session")
            if sellable < ex_date:
                raise CorporateActionInstructionError("stock_sellable_session 不能早于 ex_date")
            object.__setattr__(self, "stock_sellable_session", sellable)

    def canonical_dict(self) -> dict[str, object]:
        return {
            "action_id": self.action_id,
            "code": self.code,
            "record_date": self.record_date.strftime("%Y-%m-%d"),
            "ex_date": self.ex_date.strftime("%Y-%m-%d"),
            "source_hash": self.source_hash,
            "net_cash_per_share": self.net_cash_per_share,
            "cash_available_session": (
                self.cash_available_session.strftime("%Y-%m-%d")
                if self.cash_available_session is not None
                else None
            ),
            "stock_ratio_per_share": self.stock_ratio_per_share,
            "stock_sellable_session": (
                self.stock_sellable_session.strftime("%Y-%m-%d")
                if self.stock_sellable_session is not None
                else None
            ),
        }


def hash_explicit_corporate_action_schedule(
    instructions: tuple[ExplicitCorporateActionInstruction, ...],
) -> str:
    """Hash a stable, order-independent execution schedule."""
    payload = [
        item.canonical_dict() for item in sorted(instructions, key=lambda item: item.action_id)
    ]
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "CorporateActionInstructionError",
    "ExplicitCorporateActionInstruction",
    "FreshAccountCorporateActionInitialization",
    "hash_explicit_corporate_action_schedule",
]
