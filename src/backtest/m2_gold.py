"""Executable synthetic gold scenarios for the M2 A-share simulation kernel."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.a_share_rules import MarketDataState
from src.backtest.corporate_action_events import ExplicitCorporateActionInstruction
from src.backtest.costs import CostConfig
from src.backtest.m2_gate import (
    M2EngineeringReport,
    M2ScenarioEvidence,
    evaluate_m2_engineering_gate,
)
from src.backtest.runner import DailyBacktestRunner, Strategy


class M2GoldScenarioError(RuntimeError):
    """A concrete gold scenario did not produce its required outcome."""


class _Exchange:
    def __init__(self, frame: pd.DataFrame):
        self.quote_df = frame
        days = frame.index.get_level_values("datetime")
        self.start_time = days.min()
        self.end_time = days.max()


class _Targets(Strategy):
    def __init__(self, targets: dict[str, dict[str, float] | None]):
        self.targets = dict(targets)

    def generate_target(self, trade_date, current_holdings, history, cash):
        return self.targets.get(pd.Timestamp(trade_date).strftime("%Y-%m-%d"))


def _hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _kernel_source_hash() -> str:
    directory = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in (
        "a_share_rules.py",
        "corporate_action_events.py",
        "costs.py",
        "m2_gold.py",
        "runner.py",
        "settlement.py",
    ):
        path = directory / name
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _cost(**overrides) -> CostConfig:
    values: dict[str, object] = {
        "commission_rate": 0.0,
        "commission_min": 0.0,
        "stamp_tax_rate": 0.0,
        "transfer_fee_rate": 0.0,
        "slippage_rate": 0.0,
        "impact_rate": 0.0,
        "trade_unit": 1,
        "volume_participation": 1.0,
        "volume_reference": "previous_day",
        "volume_unit_multiplier": 1.0,
        "stamp_tax_mode": "fixed",
        "transfer_fee_mode": "fixed",
    }
    values.update(overrides)
    return CostConfig(**values)


def _quotes(
    dates: tuple[str, ...],
    *,
    opens: tuple[float, ...],
    closes: tuple[float, ...],
    volumes: tuple[float, ...] | None = None,
    factors: tuple[float, ...] | None = None,
    pre_closes: tuple[float, ...] | None = None,
    limit_buy: tuple[bool, ...] | None = None,
    limit_sell: tuple[bool, ...] | None = None,
    suspended: tuple[bool, ...] | None = None,
    market_states: tuple[MarketDataState, ...] | None = None,
) -> pd.DataFrame:
    count = len(dates)
    if not all(len(values) == count for values in (opens, closes)):
        raise M2GoldScenarioError("synthetic quote vector length mismatch")
    volume_values = volumes or (1_000.0,) * count
    factor_values = factors or (1.0,) * count
    buy_flags = limit_buy or (False,) * count
    sell_flags = limit_sell or (False,) * count
    suspended_flags = suspended or (False,) * count
    close_array = np.asarray(closes, dtype=float)
    previous = (
        np.asarray(pre_closes, dtype=float)
        if pre_closes is not None
        else pd.Series(close_array).shift(1).to_numpy()
    )
    open_array = np.asarray(opens, dtype=float)
    factor_array = np.asarray(factor_values, dtype=float)
    frame = pd.DataFrame(
        {
            "$open": open_array,
            "$high": np.fmax(open_array, close_array),
            "$low": np.fmin(open_array, close_array),
            "$close": close_array,
            "$pre_close": previous,
            "$volume": volume_values,
            "$factor": factor_array,
            "$adj_open": open_array * factor_array,
            "$adj_high": np.fmax(open_array, close_array) * factor_array,
            "$adj_low": np.fmin(open_array, close_array) * factor_array,
            "$adj_close": close_array * factor_array,
            "$adj_pre_close": previous * factor_array,
            "suspended": suspended_flags,
            "open_suspended": suspended_flags,
            "limit_buy": buy_flags,
            "limit_sell": sell_flags,
        },
        index=pd.MultiIndex.from_arrays(
            [pd.to_datetime(dates), ("AAA",) * count],
            names=("datetime", "instrument"),
        ),
    )
    if market_states is not None:
        frame["market_state_code"] = tuple(int(value) for value in market_states)
    return frame


def _run(
    frame: pd.DataFrame,
    targets: dict[str, dict[str, float] | None],
    *,
    cash: float = 1_000.0,
    cost: CostConfig | None = None,
    mode: str = "none",
    actions: tuple[ExplicitCorporateActionInstruction, ...] = (),
):
    return DailyBacktestRunner(
        exchange=_Exchange(frame),
        strategy=_Targets(targets),
        init_cash=cash,
        cost_cfg=cost or _cost(),
        use_adjusted_signal_prices=False,
        corporate_action_mode=mode,
        explicit_corporate_actions=actions,
    ).run()


def _passed(scenario_id: str, observed: object) -> M2ScenarioEvidence:
    return M2ScenarioEvidence(
        scenario_id=scenario_id,
        status="PASSED",
        evidence_hash=_hash({"scenario_id": scenario_id, "observed": observed}),
    )


def _blocked(scenario_id: str, exc: Exception) -> M2ScenarioEvidence:
    return M2ScenarioEvidence(
        scenario_id=scenario_id,
        status="BLOCKED_AS_EXPECTED",
        evidence_hash=_hash(
            {
                "scenario_id": scenario_id,
                "exception_type": type(exc).__name__,
                "message": str(exc),
            }
        ),
    )


def _require(condition: object, message: str) -> None:
    if not bool(condition):
        raise M2GoldScenarioError(message)


def _base_execution_evidence() -> tuple[M2ScenarioEvidence, ...]:
    frame = _quotes(
        ("2024-01-02", "2024-01-03", "2024-01-04"),
        opens=(10.0, 11.0, 12.0),
        closes=(10.0, 11.5, 12.5),
    )
    targets = {"2024-01-02": {"AAA": 0.5}}
    first = _run(frame, targets)
    second = _run(frame, targets)
    trade = first.trades[0]
    _require(trade.date == pd.Timestamp("2024-01-03") and trade.price == 11.0, "next-open")
    _require(first.daily.iloc[1]["frozen_shares"] > 0, "T+1 buy freeze")
    _require(first.daily.iloc[2]["frozen_shares"] == 0, "T+1 release")
    _require(first.daily["accounting_invariant_passed"].all(), "account identity")
    _require(first.ledger_hash == second.ledger_hash, "ledger determinism")
    return (
        _passed(
            "next_open_causality",
            {"date": str(trade.date.date()), "price": trade.price, "submitted": "2024-01-02"},
        ),
        _passed(
            "t_plus_one",
            {
                "buy_day_frozen": float(first.daily.iloc[1]["frozen_shares"]),
                "next_day_sellable": float(first.daily.iloc[2]["sellable_shares"]),
            },
        ),
        _passed(
            "accounting_identity",
            {
                "all_passed": True,
                "max_abs_residual": float(first.daily["accounting_residual"].abs().max()),
                "ledger_hash": first.ledger_hash,
            },
        ),
        _passed("deterministic_ledger", {"ledger_hash": first.ledger_hash}),
    )


def _market_execution_evidence() -> tuple[M2ScenarioEvidence, ...]:
    dates = ("2024-01-02", "2024-01-03", "2024-01-04")
    limit_up = _run(
        _quotes(
            dates,
            opens=(10.0, 10.0, 10.0),
            closes=(10.0, 10.0, 10.0),
            limit_buy=(False, True, False),
        ),
        {"2024-01-02": {"AAA": 1.0}},
    )
    suspended = _run(
        _quotes(
            dates,
            opens=(10.0, 10.0, 10.0),
            closes=(10.0, 10.0, 10.0),
            suspended=(False, True, False),
        ),
        {"2024-01-02": {"AAA": 1.0}},
    )
    limit_down = _run(
        _quotes(
            dates,
            opens=(10.0, 10.0, 9.0),
            closes=(10.0, 10.0, 9.0),
            limit_sell=(False, False, True),
        ),
        {"2024-01-02": {"AAA": 1.0}, "2024-01-03": {}},
    )
    partial = _run(
        _quotes(
            dates,
            opens=(10.0, 10.0, 10.0),
            closes=(10.0, 10.0, 10.0),
            volumes=(1_000.0, 20.0, 1_000.0),
        ),
        {"2024-01-02": {"AAA": 1.0}, "2024-01-03": {}},
        cost=_cost(volume_participation=0.5),
    )
    observations: list[tuple[str, object, str]] = [
        ("limit_up_buy", limit_up, "open_limit_up"),
        ("suspension", suspended, "suspended"),
        ("limit_down_sell", limit_down, "open_limit_down"),
        ("partial_fill", partial, "volume_capped"),
    ]
    result: list[M2ScenarioEvidence] = []
    for scenario_id, run, reason in observations:
        order = next(item for item in run.orders if item.reason == reason)
        _require(order.status in {"rejected", "partial"}, scenario_id)
        if scenario_id == "partial_fill":
            _require(order.dealt_shares == 10 and order.desired_shares == 100, "partial shares")
        result.append(
            _passed(
                scenario_id,
                {
                    "status": order.status,
                    "reason": order.reason,
                    "desired": order.desired_shares,
                    "dealt": order.dealt_shares,
                    "ledger_hash": run.ledger_hash,
                },
            )
        )
    return tuple(result)


def _minimum_commission_evidence() -> M2ScenarioEvidence:
    result = _run(
        _quotes(
            ("2024-01-02", "2024-01-03", "2024-01-04"),
            opens=(10.0, 10.0, 10.0),
            closes=(10.0, 10.0, 10.0),
        ),
        {"2024-01-02": {"AAA": 0.5}, "2024-01-03": {}},
        cost=_cost(commission_rate=0.0001, commission_min=5.0),
    )
    commissions = tuple(item.commission for item in result.trades)
    _require(commissions == (5.0, 5.0), "minimum commission")
    return _passed(
        "minimum_commission",
        {"commissions": commissions, "ledger_hash": result.ledger_hash},
    )


def _explicit_action(action_type: str) -> ExplicitCorporateActionInstruction:
    common: dict[str, object] = {
        "action_id": "gold-" + action_type,
        "code": "AAA",
        "record_date": pd.Timestamp("2024-01-03"),
        "ex_date": pd.Timestamp("2024-01-04"),
        "source_hash": _hash("gold-source-" + action_type),
    }
    if action_type == "cash":
        common.update(
            net_cash_per_share=1.0,
            cash_available_session=pd.Timestamp("2024-01-05"),
        )
    else:
        common.update(
            stock_ratio_per_share=0.1,
            stock_sellable_session=pd.Timestamp("2024-01-05"),
        )
    return ExplicitCorporateActionInstruction(**common)


def _corporate_action_evidence() -> tuple[M2ScenarioEvidence, ...]:
    dates = ("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05")
    targets = {"2024-01-02": {"AAA": 1.0}}
    cash = _run(
        _quotes(
            dates,
            opens=(10.0, 10.0, 9.0, 9.0),
            closes=(10.0, 10.0, 9.0, 9.0),
            factors=(1.0, 1.0, 1.1, 1.1),
            pre_closes=(np.nan, 10.0, 9.0, 9.0),
        ),
        targets,
        mode="explicit",
        actions=(_explicit_action("cash"),),
    )
    stock = _run(
        _quotes(
            dates,
            opens=(10.0, 10.0, 10.0 / 1.1, 10.0 / 1.1),
            closes=(10.0, 10.0, 10.0 / 1.1, 10.0 / 1.1),
            factors=(1.0, 1.0, 1.1, 1.1),
            pre_closes=(np.nan, 10.0, 10.0 / 1.1, 10.0 / 1.1),
        ),
        targets,
        mode="explicit",
        actions=(_explicit_action("stock"),),
    )
    _require(cash.daily.iloc[2]["corporate_action_receivable"] == 100.0, "cash receivable")
    _require(cash.daily.iloc[3]["cash"] == 100.0, "cash available")
    _require(stock.daily.iloc[2]["corporate_action_stock_receivable_shares"] == 10.0, "stock AR")
    _require(stock.daily.iloc[3]["sellable_shares"] == 110.0, "stock sellable")
    return (
        _passed(
            "corporate_action_cash",
            {
                "events": [item.event_type for item in cash.corporate_actions],
                "schedule_hash": cash.corporate_action_schedule_hash,
                "ledger_hash": cash.ledger_hash,
            },
        ),
        _passed(
            "corporate_action_stock",
            {
                "events": [item.event_type for item in stock.corporate_actions],
                "schedule_hash": stock.corporate_action_schedule_hash,
                "ledger_hash": stock.ledger_hash,
            },
        ),
    )


def _fail_closed_evidence() -> tuple[M2ScenarioEvidence, ...]:
    action_frame = _quotes(
        ("2024-01-02", "2024-01-03", "2024-01-04"),
        opens=(10.0, 10.0, 9.0),
        closes=(10.0, 10.0, 9.0),
        factors=(1.0, 1.0, 1.1),
        pre_closes=(np.nan, 10.0, 9.0),
    )
    try:
        _run(
            action_frame,
            {"2024-01-02": {"AAA": 1.0}},
            mode="explicit",
        )
    except RuntimeError as exc:
        unknown_action = _blocked("unknown_corporate_action_fail_closed", exc)
    else:
        raise M2GoldScenarioError("unknown corporate action did not block")

    terminal_frame = _quotes(
        ("2024-01-02", "2024-01-03", "2024-01-04"),
        opens=(10.0, 10.0, np.nan),
        closes=(10.0, 10.0, np.nan),
        market_states=(
            MarketDataState.ACTIVE,
            MarketDataState.ACTIVE,
            MarketDataState.DELISTED,
        ),
    )
    try:
        _run(terminal_frame, {"2024-01-02": {"AAA": 1.0}})
    except RuntimeError as exc:
        terminal = _blocked("terminal_or_unknown_state_fail_closed", exc)
    else:
        raise M2GoldScenarioError("terminal market state did not block")
    return unknown_action, terminal


def run_m2_gold_scenarios() -> M2EngineeringReport:
    """Execute every mandatory M2 scenario and return its engineering report."""
    evidence = (
        *_base_execution_evidence(),
        *_market_execution_evidence(),
        _minimum_commission_evidence(),
        *_corporate_action_evidence(),
        *_fail_closed_evidence(),
    )
    return evaluate_m2_engineering_gate(
        evidence,
        runner_source_hash=_kernel_source_hash(),
    )


__all__ = ["M2GoldScenarioError", "run_m2_gold_scenarios"]
