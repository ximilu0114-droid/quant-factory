"""Compare two synthetic stock scenarios with independently executed Backtrader orders.

Backtrader is an optional audit dependency; install it into a private target and
pass --backtrader-path. This script never acquires market data or changes the
production environment. All constants below describe synthetic fixtures only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.backtest.costs import CostConfig
from src.backtest.m2_gold import _Exchange, _quotes, _Targets
from src.backtest.runner import DailyBacktestRunner

DATES = (
    "2024-01-02",
    "2024-01-03",
    "2024-01-04",
    "2024-01-05",
    "2024-01-08",
    "2024-01-09",
    "2024-01-10",
    "2024-01-11",
)
# M2's explicit commission-minimum fixture, plus the existing 2024 fixed
# sell-tax/transfer rates. These are test inputs, not new product defaults.
COST = CostConfig(
    commission_rate=0.0001,
    commission_min=5.0,
    commission_side="both",
    stamp_tax_rate=0.0005,
    stamp_tax_side="sell",
    stamp_tax_mode="fixed",
    transfer_fee_rate=0.00001,
    transfer_fee_side="both",
    transfer_fee_mode="fixed",
    slippage_rate=0.0,
    impact_rate=0.0,
    impact_exponent=1.0,
    trade_unit=1,
    enforce_board_lot_rules=False,
    volume_participation=1.0,
    volume_reference="previous_day",
    volume_unit_multiplier=1.0,
    volume_lookback_sessions=20,
    price_tick=0.01,
)
INITIAL_CASH = 1_000.0


def _frame() -> pd.DataFrame:
    first = _quotes(
        DATES,
        opens=(10.0, 11.0, 12.0, 11.5, 11.0, 12.0, 12.5, 12.0),
        closes=(10.0, 11.5, 12.5, 11.0, 11.5, 12.5, 12.0, 12.5),
    )
    second = _quotes(
        DATES,
        opens=(20.0, 20.5, 21.0, 20.0, 21.0, 21.5, 20.5, 21.0),
        closes=(20.0, 21.0, 20.5, 20.5, 21.5, 21.0, 21.0, 21.5),
    )
    second.index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(DATES), ["BBB"] * len(DATES)], names=("datetime", "instrument")
    )
    return pd.concat([first, second]).sort_index()


def _reference_fees(size: int, price: float) -> dict[str, float]:
    """Independent formula: never call QuantFactory's compute_*_cost helpers."""
    value = abs(size) * price
    commission = max(value * 0.0001, 5.0)
    stamp = value * 0.0005 if size < 0 else 0.0
    transfer = value * 0.00001
    return {"commission": commission, "stamp_tax": stamp, "transfer_fee": transfer}


def _backtrader_result(bt, frame, targets):
    class ExplicitFees(bt.CommInfoBase):
        params = (
            ("stocklike", True),
            ("commtype", bt.CommInfoBase.COMM_PERC),
            ("percabs", True),
            ("leverage", 1.0),
        )

        def _getcommission(self, size, price, pseudoexec):
            return sum(_reference_fees(size, price).values()) if size else 0.0

    class ScheduledWeights(bt.Strategy):
        def __init__(self):
            self.daily = []
            self.fills = []
            self.unexpected_orders = []

        def notify_order(self, order):
            if order.status == order.Completed:
                size = int(order.executed.size)
                self.fills.append(
                    {
                        "date": bt.num2date(order.executed.dt).date().isoformat(),
                        "code": order.data._name,
                        "side": "buy" if size > 0 else "sell",
                        "shares": abs(size),
                        "price": float(order.executed.price),
                        "amount": abs(size) * float(order.executed.price),
                        "total_cost": float(order.executed.comm),
                        **_reference_fees(size, float(order.executed.price)),
                    }
                )
            elif order.status in (order.Rejected, order.Margin, order.Canceled, order.Partial):
                self.unexpected_orders.append(order.getstatusname())

        def next(self):
            date = self.datas[0].datetime.date(0).isoformat()
            self.daily.append(
                {
                    "date": date,
                    "cash": float(self.broker.getcash()),
                    "nav": float(self.broker.getvalue()),
                    "holdings": {
                        data._name: int(self.getposition(data).size) for data in self.datas
                    },
                }
            )
            if date not in targets or date == DATES[-1]:
                return
            # Only this completed bar's closes and account value are observed.
            # No positive feed index, next_open or cheat-on-open is used.
            target = targets[date]
            nav = self.broker.getvalue()
            changes = []
            for data in self.datas:
                desired = math.floor(nav * target.get(data._name, 0.0) / data.close[0])
                changes.append((data, desired - int(self.getposition(data).size)))
            # Reinvestment follows the same explicit sell-before-buy order.
            for data, delta in changes:
                if delta < 0:
                    self.sell(data=data, size=-delta, exectype=bt.Order.Market)
            for data, delta in changes:
                if delta > 0:
                    self.buy(data=data, size=delta, exectype=bt.Order.Market)

    cerebro = bt.Cerebro(stdstats=False, cheat_on_open=False)
    cerebro.broker.setcash(INITIAL_CASH)
    cerebro.broker.set_coc(False)
    cerebro.broker.set_coo(False)
    cerebro.broker.addcommissioninfo(ExplicitFees())
    for code in ("AAA", "BBB"):
        bars = frame.xs(code, level="instrument")
        bars = bars[["$open", "$high", "$low", "$close", "$volume"]].copy()
        bars.columns = ["open", "high", "low", "close", "volume"]
        cerebro.adddata(bt.feeds.PandasData(dataname=bars), name=code)
    cerebro.addstrategy(ScheduledWeights)
    strategy = cerebro.run()[0]
    if strategy.unexpected_orders:
        raise RuntimeError(f"Backtrader unexpected order states: {strategy.unexpected_orders}")
    return {"daily": strategy.daily, "fills": strategy.fills}


def _quantfactory_result(frame, targets):
    runner = DailyBacktestRunner(
        exchange=_Exchange(frame),
        strategy=_Targets(targets),
        init_cash=INITIAL_CASH,
        cost_cfg=COST,
        use_adjusted_signal_prices=False,
        corporate_action_mode="none",
    )
    result = runner.run()
    if any(order.status != "filled" for order in result.orders):
        raise RuntimeError("Synthetic common-domain scenario unexpectedly triggered partial/reject")
    positions_by_day = {row["date"]: row for row in result.holdings}
    daily = []
    for day, row in result.daily.iterrows():
        date = day.date().isoformat()
        positions = positions_by_day[date]
        daily.append(
            {
                "date": date,
                "cash": float(row["cash"]),
                "nav": float(row["nav"]),
                "holdings": {
                    code: int(positions.get(f"shares_{code}", 0)) for code in ("AAA", "BBB")
                },
            }
        )
    fields = ("code", "side", "shares", "price", "amount", "total_cost")
    fills = [
        {
            "date": trade.date.date().isoformat(),
            **{field: getattr(trade, field) for field in fields},
            **{field: getattr(trade, field) for field in _reference_fees(1, 1)},
        }
        for trade in result.trades
    ]
    return {"daily": daily, "fills": fills, "ledger_hash": result.ledger_hash}


def _compare(left, right):
    differences = []
    numerical = []

    def walk(first, second, path):
        if isinstance(first, dict) and isinstance(second, dict):
            if set(first) != set(second):
                differences.append({"path": path, "reason": "keys_differ"})
                return
            for key in first:
                walk(first[key], second[key], f"{path}.{key}")
        elif isinstance(first, list) and isinstance(second, list):
            if len(first) != len(second):
                differences.append({"path": path, "reason": "length_differ"})
                return
            for index, (item, other) in enumerate(zip(first, second, strict=True)):
                walk(item, other, f"{path}[{index}]")
        elif isinstance(first, float) and isinstance(second, float):
            # Reuse the existing Runner accounting invariant's 16-ULP convention.
            # Always disclose raw deltas; this is not a fitted currency tolerance.
            delta = abs(first - second)
            tolerance = 16.0 * math.ulp(max(abs(first), abs(second), 1.0))
            numerical.append({"path": path, "absolute_delta": delta, "tolerance": tolerance})
            if not math.isfinite(delta) or delta > tolerance:
                differences.append({"path": path, "left": first, "right": second})
        elif first != second:
            differences.append({"path": path, "left": first, "right": second})

    for section in ("daily", "fills"):
        walk(left[section], right[section], section)
    return {
        "status": "MATCH" if not differences else "MISMATCH",
        "exact_float_match": all(item["absolute_delta"] == 0.0 for item in numerical),
        "maximum_absolute_delta": max(item["absolute_delta"] for item in numerical),
        "numerical_comparisons": numerical,
        "differences": differences,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backtrader-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.backtrader_path.resolve()))
    bt = importlib.import_module("backtrader")
    frame = _frame()
    scenarios = {
        "buy_hold": {DATES[0]: {"AAA": 0.5}},
        "periodic_rotation": {
            DATES[0]: {"AAA": 0.4},
            DATES[2]: {"BBB": 0.4},
            DATES[4]: {"AAA": 0.4},
            DATES[6]: {},
        },
    }
    results = []
    for name, targets in scenarios.items():
        qf = _quantfactory_result(frame, targets)
        other = _backtrader_result(bt, frame, targets)
        expected_fills = 1 if name == "buy_hold" else 6
        if any(len(result["fills"]) != expected_fills for result in (qf, other)):
            raise RuntimeError("Synthetic strategy must actually execute its declared schedule")
        results.append(
            {
                "scenario": name,
                "targets": targets,
                "quantfactory": qf,
                "backtrader": other,
                "comparison": _compare(qf, other),
            }
        )
    report = {
        "schema_version": "quantfactory.backtrader-synthetic-parity.v1",
        "status": (
            "MATCH"
            if all(item["comparison"]["status"] == "MATCH" for item in results)
            else "MISMATCH"
        ),
        "research_ready": False,
        "evidence_class": "SYNTHETIC_TEST_ONLY",
        "backtrader_version": bt.__version__,
        "fixture": {
            "initial_cash": INITIAL_CASH,
            "cost": asdict(COST),
            "prices": frame.reset_index()
            .assign(datetime=lambda data: data["datetime"].dt.strftime("%Y-%m-%d"))
            .where(pd.notna(frame.reset_index()), None)
            .to_dict("records"),
        },
        "contract": {
            "signal": "completed-session close; fixed target weights and integer share orders",
            "execution": "next session open; sell before buy; no cheat-on-open/close",
            "valuation": "same session close; cash plus marked stock holdings",
            "rounding": "16 ULP, same existing Runner accounting convention; raw deltas retained",
            "fee_adapter": "independent min commission + sell tax + bilateral transfer formulas",
        },
        "limitations": [
            "Synthetic static AAA/BBB universe; no provider/PIT/completeness certification",
            "No suspension, price limits, missing quotes, company actions, delisting or slippage",
            "One-share synthetic lots; does not certify A-share board-lot rules",
            "Ample cash/volume; no claim of equivalent partial fills or insufficient-cash handling",
            "Sales occur on later sessions; Backtrader does not independently certify T+1 rejects",
            "Two explicit strategy schedules only; no promotion or real-strategy profitability proof",
        ],
        "primary_sources": [
            "https://www.backtrader.com/docu/order-creation-execution/order-creation-execution/",
            "https://www.backtrader.com/docu/commission-schemes/commission-schemes/",
        ],
        "source_hashes": {
            "audit_script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "quantfactory_runner": hashlib.sha256(
                (_PROJECT_ROOT / "src/backtest/runner.py").read_bytes()
            ).hexdigest(),
            "quantfactory_costs": hashlib.sha256(
                (_PROJECT_ROOT / "src/backtest/costs.py").read_bytes()
            ).hexdigest(),
            "quantfactory_m2_fixture": hashlib.sha256(
                (_PROJECT_ROOT / "src/backtest/m2_gold.py").read_bytes()
            ).hexdigest(),
            "backtrader_broker": hashlib.sha256(
                (Path(bt.__file__).parent / "brokers/bbroker.py").read_bytes()
            ).hexdigest(),
            "backtrader_commission": hashlib.sha256(
                (Path(bt.__file__).parent / "comminfo.py").read_bytes()
            ).hexdigest(),
        },
        "scenarios": results,
    }
    # NaN first-session pre-close is intentionally absent in the synthetic input.
    for row in report["fixture"]["prices"]:
        for key, value in row.items():
            if isinstance(value, float) and math.isnan(value):
                row[key] = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {"status": report["status"], "scenarios": len(results), "research_ready": False},
            sort_keys=True,
        )
    )
    return 0 if report["status"] == "MATCH" else 2


if __name__ == "__main__":
    raise SystemExit(main())
