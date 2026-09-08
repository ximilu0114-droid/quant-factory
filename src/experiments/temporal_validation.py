"""Close-finalized NAV observations, independent of a position's eventual exit.

These are engineering evidence helpers, not a research execution authorization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from src.backtest.costs import CostConfig
from src.backtest.runner import (
    BacktestResult,
    build_backtest_ledger_payload,
    hash_backtest_ledger_payload,
)
from src.evaluation.metrics import compute_metrics
from src.experiments.nested_walk_forward import WalkForwardDesignError


@dataclass(frozen=True, slots=True)
class DailyNAVObservation:
    metrics: dict[str, float]
    returns: pd.Series
    evidence: dict[str, object]


def observe_daily_nav(
    result: BacktestResult,
    *,
    replay_sessions: tuple[pd.Timestamp, ...],
    score_sessions: tuple[pd.Timestamp, ...],
    init_cash: float,
) -> DailyNAVObservation:
    """Score exactly a suffix of a cutoff-bounded replay, including open positions."""
    if not replay_sessions or not score_sessions:
        raise WalkForwardDesignError("daily NAV replay/score sessions 不得为空")
    if (
        len(set(replay_sessions)) != len(replay_sessions)
        or tuple(sorted(replay_sessions)) != replay_sessions
        or len(score_sessions) > len(replay_sessions)
        or replay_sessions[-len(score_sessions) :] != score_sessions
    ):
        raise WalkForwardDesignError("daily NAV score 必须是完整连续 replay 的尾部 mask")
    if (
        not isinstance(result, BacktestResult)
        or result.daily.empty
        or tuple(pd.DatetimeIndex(result.daily.index)) != replay_sessions
        or result.end_date != replay_sessions[-1]
        or result.start_date != replay_sessions[0]
        or result.init_cash != init_cash
        or hash_backtest_ledger_payload(result.ledger_payload) != result.ledger_hash
    ):
        raise WalkForwardDesignError("daily NAV 回放账本/日期/初始资金不匹配")
    reconstructed = build_backtest_ledger_payload(
        daily=result.daily,
        init_cash=init_cash,
        start_date=result.start_date,
        end_date=result.end_date,
        cost_config=CostConfig(**result.ledger_payload["cost_config"]),
        corporate_action_mode=result.ledger_payload["corporate_action_mode"],
        use_adjusted_signal_prices=result.ledger_payload["use_adjusted_signal_prices"],
        holdings=[{**row, "date": pd.Timestamp(row["date"])} for row in result.holdings],
        trades=result.trades,
        orders=result.orders,
        corporate_actions=result.corporate_actions,
        corporate_action_schedule_hash=result.corporate_action_schedule_hash,
    )
    if reconstructed != result.ledger_payload:
        raise WalkForwardDesignError("daily NAV observations 与回放账本内容不一致")
    nav = pd.to_numeric(result.daily["nav"], errors="coerce").astype(float)
    if not nav.map(math.isfinite).all() or (nav <= 0).any():
        raise WalkForwardDesignError("daily NAV 包含非正数或非有限值")
    prior = nav.shift(1)
    prior.iloc[0] = init_cash
    scored_nav = nav.loc[list(score_sessions)]
    base = float(prior.loc[score_sessions[0]])
    # Do not pass trades: an open trade's eventual P&L, win status, or exit
    # timestamp has no role in a historical daily-NAV selection objective.
    report = compute_metrics(pd.Series([base, *scored_nav.tolist()], dtype=float))
    returns = (nav / prior - 1.0).loc[list(score_sessions)]
    returns.name = "oos_return"
    metrics = {
        name: float(getattr(report, name))
        for name in ("total_return", "annual_return", "max_drawdown", "sharpe", "calmar")
    }
    metrics["n_days"] = float(len(score_sessions))
    evidence = {
        "replay_start": replay_sessions[0].date().isoformat(),
        "replay_cutoff": replay_sessions[-1].date().isoformat(),
        "score_start": score_sessions[0].date().isoformat(),
        "score_end": score_sessions[-1].date().isoformat(),
        "score_sessions": [day.date().isoformat() for day in score_sessions],
        "initial_cash": init_cash,
        "score_initial_nav": base,
        "ledger_hash": result.ledger_hash,
        "score_basis": "CLOSE_FINALIZED_NAV",
        "trade_outcomes_used": False,
        "terminal_liquidation": False,
        "terminal_account": result.ledger_payload["holdings"][-1],
        "buy_fills": result.n_buy,
        "sell_fills": result.n_sell,
    }
    return DailyNAVObservation(metrics=metrics, returns=returns, evidence=evidence)
