"""Small operator readouts derived from complete ledgers, with no promotion authority."""

from __future__ import annotations

import math
from collections.abc import Mapping

import pandas as pd

from src.backtest.runner import hash_backtest_ledger_payload
from src.evaluation.reconstruction import _verify_accounting


def summarize_strategy_ledger(
    ledger: dict,
    *,
    expected_ledger_hash: str,
    strategy_name: str,
    blockers: tuple[str, ...],
) -> dict:
    """Report fees-included NAV outcomes; a ledger hash is not source certification.

    Every scored session, including a flat first day, enters daily win frequency.
    Initial capital also enters the drawdown peak, so first-day losses remain visible.
    """
    if hash_backtest_ledger_payload(ledger) != expected_ledger_hash:
        raise ValueError("strategy summary ledger hash mismatch")
    if not isinstance(strategy_name, str) or not strategy_name.strip():
        raise ValueError("strategy_name must be explicit")
    if not isinstance(blockers, tuple) or any(not isinstance(item, str) for item in blockers):
        raise ValueError("blockers must be an explicit tuple of strings")
    initial = ledger.get("init_cash")
    if type(initial) not in (int, float) or not math.isfinite(initial) or initial <= 0:
        raise ValueError("positive finite initial capital required")
    rows = ledger.get("daily")
    if not isinstance(rows, list) or not rows:
        raise ValueError("complete nonempty daily ledger required")
    daily = pd.DataFrame(rows).set_index("date")
    daily.index = pd.DatetimeIndex(daily.index)
    if daily.index.hasnans or not daily.index.is_unique or not daily.index.is_monotonic_increasing:
        raise ValueError("daily sessions must be unique and increasing")
    if daily.index[0] < pd.Timestamp(ledger["start_date"]) or daily.index[-1] > pd.Timestamp(
        ledger["end_date"]
    ):
        raise ValueError("daily sessions fall outside the declared run")
    for field in (
        "nav",
        "cash",
        "position_value",
        "corporate_action_receivable",
        "other_assets",
        "liabilities",
        "accounting_expected_nav",
        "accounting_residual",
        "accounting_tolerance",
    ):
        if field not in daily or any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in daily[field].tolist()
        ):
            raise ValueError(f"daily {field} must contain finite numbers")
    if not daily["nav"].gt(0).all():
        raise ValueError("positive daily NAV required")
    if any(type(value) is not bool or not value for value in daily["accounting_invariant_passed"]):
        raise ValueError("daily accounting flag must be true")
    _verify_accounting(daily)
    nav = daily["nav"].astype(float)
    previous = nav.shift(1)
    previous.iloc[0] = initial
    changes = nav / previous - 1.0
    peak = nav.cummax().clip(lower=initial)
    trades = ledger.get("trades")
    if not isinstance(trades, list) or any(not isinstance(fill, Mapping) for fill in trades):
        raise ValueError("actual fills must be present")
    return {
        "schema_version": "quantfactory.strategy-brief.v1",
        "strategy_name": strategy_name,
        "start": daily.index[0].date().isoformat(),
        "end": daily.index[-1].date().isoformat(),
        "net_total_return": float(nav.iloc[-1] / initial - 1.0),
        "daily_win_rate": float(changes.gt(0).sum() / len(changes)),
        "daily_win_rate_basis": "POSITIVE_NAV_CHANGE_DAYS_OVER_ALL_SCORED_SESSIONS",
        "positive_days": int(changes.gt(0).sum()),
        "scored_sessions": len(changes),
        "max_drawdown": float((nav / peak - 1.0).min()),
        "filled_orders": len(trades),
        "ledger_hash": expected_ledger_hash,
        "validation_status": "NOT_RESEARCH_VALIDATED",
        "research_ready": False,
        "promotion_allowed": False,
        "blockers": list(blockers),
    }


def render_strategy_brief(summary: Mapping) -> str:
    """Render three outcome numbers and the actual qualification boundary."""
    if summary.get("schema_version") != "quantfactory.strategy-brief.v1":
        raise ValueError("unsupported strategy summary")
    # This display cannot turn an untrusted boolean into a research pass.
    name = str(summary["strategy_name"]).replace("\n", " ").replace("\r", " ")
    lines = [
        f"{name}\n",
        f"{summary['start']} 至 {summary['end']}，费用后历史模拟结果。\n",
        "| 净收益率 | 日胜率 | 最大回撤 |",
        "| --- | --- | --- |",
        (
            f"| {summary['net_total_return']:.2%} | {summary['daily_win_rate']:.2%} | "
            f"{summary['max_drawdown']:.2%} |\n"
        ),
        (
            f"日胜率为 {summary['positive_days']}/{summary['scored_sessions']} 个交易日净值上涨；"
            f"实际成交 {summary['filled_orders']} 笔。日胜率不等于交易胜率。\n"
        ),
        "**验证结论：尚未通过正式研究验证，不能作为已获选策略交付。**\n",
    ]
    lines.extend(f"- {str(reason).replace(chr(10), ' ')}" for reason in summary["blockers"])
    lines.append(f"\n账本标识：`{summary['ledger_hash']}`\n")
    return "\n".join(lines)
