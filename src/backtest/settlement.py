"""Account-level settlement state for ordinary A-share equities.

The daily runner already submits close-generated orders at the next session's
open.  That timing alone usually prevents same-day round trips, but it is not an
accounting invariant.  This model records sellable and frozen shares explicitly
so future execution modes and corporate-action deliveries cannot accidentally
bypass the A-share T+1 boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

A_SHARE_EQUITY_T1_MODEL_ID = "a_share_equity_t_plus_one.v1"


class SettlementStateError(RuntimeError):
    """Settlement state is invalid or inconsistent with portfolio holdings."""


def _session(value: object) -> pd.Timestamp:
    try:
        result = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise SettlementStateError("结算日期无效") from exc
    if result.tz is not None or result != result.normalize():
        raise SettlementStateError("结算日期必须是无时区的日频日期")
    return result


def _code(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise SettlementStateError("证券代码必须是非空字符串")
    return value


def _shares(value: object, field: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SettlementStateError(f"{field} 必须是有限股数")
    result = float(value)
    if not math.isfinite(result) or result < 0 or (not allow_zero and result <= 0):
        qualifier = "非负" if allow_zero else "正"
        raise SettlementStateError(f"{field} 必须是有限{qualifier}股数")
    return result


def _share_equal(left: float, right: float) -> bool:
    tolerance = 8.0 * math.ulp(max(abs(left), abs(right), 1.0))
    return abs(left - right) <= tolerance


@dataclass(frozen=True, slots=True)
class SettlementPosition:
    """One security's total, sellable, and T+1-frozen share state."""

    code: str
    total_shares: float
    sellable_shares: float
    frozen_shares: float

    def __post_init__(self) -> None:
        _code(self.code)
        total = _shares(self.total_shares, "total_shares", allow_zero=True)
        sellable = _shares(self.sellable_shares, "sellable_shares", allow_zero=True)
        frozen = _shares(self.frozen_shares, "frozen_shares", allow_zero=True)
        if not _share_equal(total, sellable + frozen):
            raise SettlementStateError("total_shares != sellable_shares + frozen_shares")

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "total_shares": self.total_shares,
            "sellable_shares": self.sellable_shares,
            "frozen_shares": self.frozen_shares,
        }


@dataclass(frozen=True, slots=True)
class SettlementSnapshot:
    """End-of-session state after checking the portfolio/settlement invariant."""

    session: pd.Timestamp
    positions: tuple[SettlementPosition, ...]

    @property
    def total_shares(self) -> float:
        return math.fsum(item.total_shares for item in self.positions)

    @property
    def sellable_shares(self) -> float:
        return math.fsum(item.sellable_shares for item in self.positions)

    @property
    def frozen_shares(self) -> float:
        return math.fsum(item.frozen_shares for item in self.positions)


class AShareEquityT1SettlementModel:
    """Release today's equity acquisitions at the next observed trading session."""

    model_id = A_SHARE_EQUITY_T1_MODEL_ID

    def __init__(self) -> None:
        self._current_session: pd.Timestamp | None = None
        self._sellable: dict[str, float] = {}
        self._frozen: dict[str, float] = {}

    @property
    def current_session(self) -> pd.Timestamp | None:
        return self._current_session

    def begin_session(self, session: object) -> None:
        """Advance to one strictly later trading session and release prior buys."""
        normalized = _session(session)
        if self._current_session is not None and normalized <= self._current_session:
            raise SettlementStateError("结算日期必须严格递增")
        for code, quantity in self._frozen.items():
            self._sellable[code] = self._sellable.get(code, 0.0) + quantity
        self._frozen.clear()
        self._current_session = normalized

    def _require_session(self, session: object) -> pd.Timestamp:
        normalized = _session(session)
        if self._current_session is None or normalized != self._current_session:
            raise SettlementStateError("买卖必须发生在已开始的当前结算日")
        return normalized

    def record_buy(self, code: object, quantity: object, *, session: object) -> None:
        """Freeze a same-session equity acquisition until the next session."""
        self._require_session(session)
        normalized_code = _code(code)
        normalized_quantity = _shares(quantity, "buy quantity")
        self._frozen[normalized_code] = self._frozen.get(normalized_code, 0.0) + normalized_quantity

    def record_sellable_delivery(self, code: object, quantity: object, *, session: object) -> None:
        """Record shares whose explicitly supplied sellable date is this session."""
        self._require_session(session)
        normalized_code = _code(code)
        normalized_quantity = _shares(quantity, "delivery quantity")
        self._sellable[normalized_code] = (
            self._sellable.get(normalized_code, 0.0) + normalized_quantity
        )

    def sellable_shares(self, code: object) -> float:
        return self._sellable.get(_code(code), 0.0)

    def record_sell(self, code: object, quantity: object, *, session: object) -> None:
        """Consume sellable shares and reject any attempted T+1 overdraw."""
        self._require_session(session)
        normalized_code = _code(code)
        normalized_quantity = _shares(quantity, "sell quantity")
        available = self._sellable.get(normalized_code, 0.0)
        if normalized_quantity > available and not _share_equal(normalized_quantity, available):
            raise SettlementStateError("卖出数量超过 T+1 可卖股数")
        remaining = max(available - normalized_quantity, 0.0)
        if remaining <= 8.0 * math.ulp(max(available, normalized_quantity, 1.0)):
            self._sellable.pop(normalized_code, None)
        else:
            self._sellable[normalized_code] = remaining

    def snapshot(self, holdings: dict[str, float]) -> SettlementSnapshot:
        """Prove ``holdings == sellable + frozen`` security by security."""
        if self._current_session is None:
            raise SettlementStateError("结算日尚未开始")
        normalized_holdings: dict[str, float] = {}
        for raw_code, raw_quantity in holdings.items():
            code = _code(raw_code)
            quantity = _shares(raw_quantity, f"holdings[{code}]", allow_zero=True)
            if quantity > 0:
                normalized_holdings[code] = quantity
        state_codes = {
            code for code, quantity in {**self._sellable, **self._frozen}.items() if quantity > 0
        }
        if set(normalized_holdings) != state_codes:
            raise SettlementStateError("持仓证券集合与结算状态不一致")
        positions: list[SettlementPosition] = []
        for code in sorted(normalized_holdings):
            position = SettlementPosition(
                code=code,
                total_shares=normalized_holdings[code],
                sellable_shares=self._sellable.get(code, 0.0),
                frozen_shares=self._frozen.get(code, 0.0),
            )
            positions.append(position)
        return SettlementSnapshot(
            session=self._current_session,
            positions=tuple(positions),
        )


__all__ = [
    "A_SHARE_EQUITY_T1_MODEL_ID",
    "AShareEquityT1SettlementModel",
    "SettlementPosition",
    "SettlementSnapshot",
    "SettlementStateError",
]
