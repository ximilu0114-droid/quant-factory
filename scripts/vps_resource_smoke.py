"""Run a deterministic 100-stock daily-simulator resource smoke test."""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.costs import CostConfig
from src.backtest.runner import DailyBacktestRunner, Strategy


class _MemoryExchange:
    def __init__(self, quote_df: pd.DataFrame) -> None:
        self.quote_df = quote_df
        dates = quote_df.index.get_level_values("datetime")
        self.start_time = dates.min()
        self.end_time = dates.max()


class _RotatingStrategy(Strategy):
    def __init__(self, codes: tuple[str, ...], rebalance_sessions: int) -> None:
        self.codes = codes
        self.rebalance_sessions = rebalance_sessions
        self.calls = 0

    def generate_target(self, trade_date, current_holdings, history, cash):
        position = self.calls
        self.calls += 1
        if position % self.rebalance_sessions:
            return None
        selection_size = min(20, len(self.codes))
        offset = (position // self.rebalance_sessions * selection_size) % len(self.codes)
        selected = tuple(
            self.codes[(offset + index) % len(self.codes)] for index in range(selection_size)
        )
        weight = 0.95 / selection_size
        return {code: weight for code in selected}


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("必须是正整数")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("必须是有限正数")
    return parsed


def _quotes(stock_count: int, session_count: int) -> tuple[pd.DataFrame, tuple[str, ...]]:
    codes = tuple(f"600{index:03d}.SH" for index in range(stock_count))
    dates = pd.bdate_range("2024-01-02", periods=session_count)
    day = np.repeat(np.arange(session_count, dtype=np.float64), stock_count)
    security = np.tile(np.arange(stock_count, dtype=np.float64), session_count)
    close = 10.0 + security * 0.01 + day * 0.001 + np.sin((day + security) / 17.0) * 0.02
    open_price = close * (1.0 + np.sin(day / 13.0) * 0.0005)
    previous = np.empty_like(close)
    previous[:stock_count] = close[:stock_count]
    previous[stock_count:] = close[:-stock_count]
    index = pd.MultiIndex.from_arrays(
        [np.repeat(dates.to_numpy(), stock_count), np.tile(codes, session_count)],
        names=["datetime", "instrument"],
    )
    high = np.maximum(open_price, close) * 1.002
    low = np.minimum(open_price, close) * 0.998
    volume = 500_000.0 + (security % 10) * 20_000.0
    frame = pd.DataFrame(
        {
            "$open": open_price,
            "$high": high,
            "$low": low,
            "$close": close,
            "$pre_close": previous,
            "$volume": volume,
            "$factor": np.ones_like(close),
            "$adj_open": open_price,
            "$adj_high": high,
            "$adj_low": low,
            "$adj_close": close,
            "$adj_pre_close": previous,
            "suspended": False,
            "limit_buy": False,
            "limit_sell": False,
        },
        index=index,
    )
    return frame, codes


def _rss_mib() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return raw / divisor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stocks", type=_positive_int, required=True)
    parser.add_argument("--sessions", type=_positive_int, required=True)
    parser.add_argument("--max-rss-mib", type=_positive_float, required=True)
    parser.add_argument("--max-seconds", type=_positive_float, required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    quotes, codes = _quotes(args.stocks, args.sessions)
    runner = DailyBacktestRunner(
        exchange=_MemoryExchange(quotes),
        strategy=_RotatingStrategy(codes, rebalance_sessions=20),
        init_cash=1_000_000.0,
        cost_cfg=CostConfig(
            commission_rate=0.00015,
            commission_min=5.0,
            stamp_tax_rate=0.0005,
            transfer_fee_rate=0.00001,
            slippage_rate=0.001,
            impact_rate=0.0,
            trade_unit=100,
            volume_participation=0.10,
            volume_reference="previous_day",
            volume_unit_multiplier=1.0,
            stamp_tax_mode="historical",
            transfer_fee_mode="historical",
        ),
        corporate_action_mode="none",
    )
    result = runner.run()
    elapsed = time.perf_counter() - started
    rss_mib = _rss_mib()
    summary = {
        "schema_version": "quantfactory.vps-resource-smoke.v1",
        "cpu_count": os.cpu_count(),
        "stock_count": args.stocks,
        "session_count": args.sessions,
        "quote_rows": len(quotes),
        "elapsed_seconds": round(elapsed, 3),
        "max_rss_mib": round(rss_mib, 1),
        "backtest_days": result.n_days,
        "trade_count": result.n_trades,
        "order_count": len(result.orders),
        "settlement_invariant_passed": bool(result.daily["settlement_invariant_passed"].all()),
        "ledger_hash": result.ledger_hash,
    }
    print(json.dumps(summary, sort_keys=True))
    if result.n_days != args.sessions or not summary["settlement_invariant_passed"]:
        print("回测完整性验收失败", file=sys.stderr)
        return 2
    if rss_mib > args.max_rss_mib:
        print(f"内存 {rss_mib:.1f} MiB 超过上限 {args.max_rss_mib:.1f} MiB", file=sys.stderr)
        return 3
    if elapsed > args.max_seconds:
        print(f"耗时 {elapsed:.1f}s 超过上限 {args.max_seconds:.1f}s", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
