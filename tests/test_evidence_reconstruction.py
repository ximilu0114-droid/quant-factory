from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtest.corporate_action_events import ExplicitCorporateActionInstruction
from src.backtest.costs import CostConfig
from src.backtest.runner import (
    DailyBacktestRunner,
    OrderRecord,
    Strategy,
    TradeRecord,
    build_backtest_ledger_payload,
    compute_backtest_ledger_hash,
)
from src.backtest.settlement import A_SHARE_EQUITY_T1_MODEL_ID
from src.evaluation.evidence import seal_evidence_bundle
from src.evaluation.metrics import compute_metrics
from src.evaluation.reconstruction import (
    EvidenceReconstructionError,
    reconstruct_backtest_evidence,
)


def _daily_frame() -> pd.DataFrame:
    dates = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])
    rows = [
        (10_000.0, 0.0, 0.0),
        (8_994.99, 1_000.0, 0.0),
        (8_994.99, 1_100.0, 0.0),
    ]
    records: list[dict[str, object]] = []
    for cash, position, receivable in rows:
        nav = math.fsum((cash, position, receivable))
        expected = math.fsum((cash, position, receivable, 0.0, -0.0))
        residual = nav - expected
        tolerance = 16.0 * math.ulp(max(abs(nav), abs(expected), 1.0))
        records.append(
            {
                "cash": cash,
                "nav": nav,
                "position_value": position,
                "other_assets": 0.0,
                "liabilities": 0.0,
                "accounting_expected_nav": expected,
                "accounting_residual": residual,
                "accounting_tolerance": tolerance,
                "accounting_invariant_passed": True,
                "n_holdings": int(position > 0),
                "n_stale_mark_holdings": 0,
                "n_unknown_market_state_holdings": 0,
                "corporate_action_cash": 0.0,
                "corporate_action_receivable_change": 0.0,
                "corporate_action_receivable": receivable,
                "total_position_shares": 100.0 if position > 0 else 0.0,
                "sellable_shares": 100.0 if position > 0 else 0.0,
                "frozen_shares": 0.0,
                "settlement_invariant_passed": True,
            }
        )
    frame = pd.DataFrame(records, index=dates)
    frame.index.name = "date"
    return frame


def _write_bundle(
    root: Path,
    *,
    metric_delta: float = 0.0,
    corrupt_accounting: bool = False,
) -> Path:
    root.mkdir()
    daily = _daily_frame()
    if corrupt_accounting:
        daily.loc[daily.index[1], "accounting_expected_nav"] += 1.0
    cost = CostConfig()
    trade = TradeRecord(
        date=daily.index[1],
        code="000001.SZ",
        side="buy",
        shares=100,
        price=10.0,
        amount=1_000.0,
        commission=5.0,
        stamp_tax=0.0,
        transfer_fee=0.01,
        total_cost=5.01,
        reason="",
        impact_cost=0.0,
    )
    order = OrderRecord(
        date=daily.index[1],
        code="000001.SZ",
        side="buy",
        desired_shares=100,
        dealt_shares=100,
        price=10.0,
        status="filled",
        reason="",
        submitted_date=daily.index[0],
    )
    holdings = [
        {
            "date": daily.index[0],
            "cash": 10_000.0,
            "corporate_action_receivable": 0.0,
            "nav": 10_000.0,
        },
        {
            "date": daily.index[1],
            "cash": 8_994.99,
            "corporate_action_receivable": 0.0,
            "nav": 9_994.99,
            "shares_000001.SZ": 100,
            "value_000001.SZ": 1_000.0,
            "sellable_000001.SZ": 100.0,
            "frozen_000001.SZ": 0.0,
        },
        {
            "date": daily.index[2],
            "cash": 8_994.99,
            "corporate_action_receivable": 0.0,
            "nav": 10_094.99,
            "shares_000001.SZ": 100,
            "value_000001.SZ": 1_100.0,
            "sellable_000001.SZ": 100.0,
            "frozen_000001.SZ": 0.0,
        },
    ]
    ledger_hash = compute_backtest_ledger_hash(
        daily=daily,
        init_cash=10_000.0,
        start_date=daily.index[0],
        end_date=daily.index[-1],
        cost_config=cost,
        corporate_action_mode="none",
        use_adjusted_signal_prices=True,
        holdings=holdings,
        trades=[trade],
        orders=[order],
        corporate_actions=[],
    )
    ledger_payload = build_backtest_ledger_payload(
        daily=daily,
        init_cash=10_000.0,
        start_date=daily.index[0],
        end_date=daily.index[-1],
        cost_config=cost,
        corporate_action_mode="none",
        use_adjusted_signal_prices=True,
        holdings=holdings,
        trades=[trade],
        orders=[order],
        corporate_actions=[],
    )
    metrics = compute_metrics(daily["nav"], trades=[trade])
    evidence_metrics = {
        "init_cash": 10_000.0,
        "final_value": float(daily["nav"].iloc[-1]),
        "total_return": metrics.total_return + metric_delta,
        "annual_return": metrics.annual_return,
        "max_drawdown": metrics.max_drawdown,
        "sharpe": metrics.sharpe,
    }
    summary = {
        **evidence_metrics,
        "n_trades": 1,
        "n_buy": 1,
        "n_sell": 0,
        "total_commission": 5.0,
        "total_stamp_tax": 0.0,
        "total_transfer_fee": 0.01,
        "total_impact_cost": 0.0,
        "total_corporate_action_cash": 0.0,
        "total_corporate_action_receivable": 0.0,
        "ledger_hash": ledger_hash,
        "accounting_invariant_passed": True,
        "max_abs_accounting_residual": 0.0,
        "settlement_model": A_SHARE_EQUITY_T1_MODEL_ID,
        "settlement_invariant_passed": True,
        "n_days": 3,
        "start_date": str(daily.index[0]),
        "end_date": str(daily.index[-1]),
        "signal_price": "adjusted",
        "corporate_action_mode": "none",
        "run_config": {"cost_config": asdict(cost)},
    }
    daily.to_parquet(root / "daily.parquet")
    pd.DataFrame([asdict(trade)]).to_csv(root / "trades.csv", index=False)
    pd.DataFrame([asdict(order)]).to_csv(root / "orders.csv", index=False)
    pd.DataFrame(holdings).to_csv(root / "holdings.csv", index=False)
    (root / "ledger.json").write_text(
        json.dumps(
            ledger_payload,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    seal_evidence_bundle(
        root,
        run_id="reconstruction-test",
        credibility="DEMO",
        run_config={"cost_config": asdict(cost)},
        data_snapshot={"snapshot_id": "sealed", "manifest_hash": "a" * 64},
        strategy={"name": "fixture", "source_hash": "b" * 64},
        environment={"python": "3.11"},
        metrics=evidence_metrics,
    )
    return root


class _OneShotTarget(Strategy):
    def generate_target(self, trade_date, current_holdings, history, cash):
        if pd.Timestamp(trade_date) == pd.Timestamp("2024-01-02"):
            return {"AAA": 1.0}
        return None


class _EvidenceExchange:
    def __init__(self, quote_df: pd.DataFrame) -> None:
        self.quote_df = quote_df
        dates = quote_df.index.get_level_values("datetime")
        self.start_time = dates.min()
        self.end_time = dates.max()


def _explicit_quotes() -> pd.DataFrame:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    index = pd.MultiIndex.from_arrays(
        [dates, ["AAA"] * len(dates)],
        names=["datetime", "instrument"],
    )
    opens = np.asarray([10.0, 10.0, 9.0, 9.0])
    closes = opens.copy()
    factors = np.asarray([1.0, 1.0, 1.1, 1.1])
    previous = np.asarray([np.nan, 10.0, 9.0, 9.0])
    return pd.DataFrame(
        {
            "$open": opens,
            "$high": opens,
            "$low": opens,
            "$close": closes,
            "$pre_close": previous,
            "$volume": [1_000.0] * len(dates),
            "$factor": factors,
            "$adj_open": opens * factors,
            "$adj_high": opens * factors,
            "$adj_low": opens * factors,
            "$adj_close": closes * factors,
            "$adj_pre_close": previous * factors,
            "suspended": [False] * len(dates),
            "limit_buy": [False] * len(dates),
            "limit_sell": [False] * len(dates),
        },
        index=index,
    )


def _write_explicit_runner_bundle(root: Path) -> tuple[Path, str]:
    root.mkdir()
    cost = CostConfig(
        commission_rate=0.0,
        commission_min=0.0,
        stamp_tax_rate=0.0,
        transfer_fee_rate=0.0,
        slippage_rate=0.0,
        trade_unit=1,
        volume_participation=1.0,
        volume_unit_multiplier=1.0,
        stamp_tax_mode="fixed",
        transfer_fee_mode="fixed",
    )
    action = ExplicitCorporateActionInstruction(
        action_id="explicit-cash-2024",
        code="AAA",
        record_date=pd.Timestamp("2024-01-03"),
        ex_date=pd.Timestamp("2024-01-04"),
        source_hash="c" * 64,
        net_cash_per_share=1.0,
        cash_available_session=pd.Timestamp("2024-01-05"),
    )
    result = DailyBacktestRunner(
        exchange=_EvidenceExchange(_explicit_quotes()),
        strategy=_OneShotTarget(),
        init_cash=1_000.0,
        cost_cfg=cost,
        corporate_action_mode="explicit",
        explicit_corporate_actions=(action,),
    ).run()

    def evidence_number(value: float) -> float | None:
        return float(value) if math.isfinite(float(value)) else None

    metrics = {
        "init_cash": result.init_cash,
        "final_value": result.final_value,
        "total_return": evidence_number(result.total_return),
        "annual_return": evidence_number(result.annual_return),
        "max_drawdown": evidence_number(result.max_drawdown),
        "sharpe": evidence_number(result.sharpe),
    }
    summary = {
        **metrics,
        "n_trades": result.n_trades,
        "n_buy": result.n_buy,
        "n_sell": result.n_sell,
        "total_commission": result.total_commission,
        "total_stamp_tax": result.total_stamp_tax,
        "total_transfer_fee": result.total_transfer_fee,
        "total_impact_cost": result.total_impact_cost,
        "total_corporate_action_cash": result.total_corporate_action_cash,
        "total_corporate_action_receivable": result.total_corporate_action_receivable,
        "ledger_hash": result.ledger_hash,
        "corporate_action_schedule_hash": result.corporate_action_schedule_hash,
        "accounting_invariant_passed": True,
        "max_abs_accounting_residual": float(result.daily["accounting_residual"].abs().max()),
        "settlement_model": A_SHARE_EQUITY_T1_MODEL_ID,
        "settlement_invariant_passed": True,
        "n_days": result.n_days,
        "start_date": str(result.start_date),
        "end_date": str(result.end_date),
        "signal_price": "adjusted",
        "corporate_action_mode": "explicit",
        "run_config": {"cost_config": asdict(cost)},
    }
    result.daily.to_parquet(root / "daily.parquet")
    pd.DataFrame([asdict(item) for item in result.trades]).to_csv(root / "trades.csv", index=False)
    pd.DataFrame([asdict(item) for item in result.orders]).to_csv(root / "orders.csv", index=False)
    pd.DataFrame([asdict(item) for item in result.corporate_actions]).to_csv(
        root / "corporate_actions.csv", index=False
    )
    pd.DataFrame(result.holdings).to_csv(root / "holdings.csv", index=False)
    (root / "ledger.json").write_text(
        json.dumps(result.ledger_payload, ensure_ascii=False, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    seal_evidence_bundle(
        root,
        run_id="explicit-reconstruction-test",
        credibility="DEMO",
        run_config={"cost_config": asdict(cost)},
        data_snapshot={"snapshot_id": "sealed", "manifest_hash": "a" * 64},
        strategy={"name": "one-shot", "source_hash": "b" * 64},
        environment={"python": "3.11"},
        metrics=metrics,
    )
    return root, result.ledger_hash


def test_reconstructs_accounting_metrics_fees_counts_and_ledger(tmp_path: Path) -> None:
    root = _write_bundle(tmp_path / "bundle")

    result = reconstruct_backtest_evidence(root)

    assert result.session_count == 3
    assert result.trade_count == 1
    assert result.order_count == 1
    assert result.accounting_max_abs_residual == 0.0
    assert result.metrics["total_return"] == pytest.approx(0.009499)
    assert len(result.ledger_hash) == 64
    assert len(result.reconstruction_hash) == 64
    assert reconstruct_backtest_evidence(root) == result


def test_reconstructs_runner_schema_v3_explicit_action_evidence(tmp_path: Path) -> None:
    root, runner_ledger_hash = _write_explicit_runner_bundle(tmp_path / "explicit-bundle")

    reconstructed = reconstruct_backtest_evidence(root)

    assert reconstructed.session_count == 4
    assert reconstructed.trade_count == 1
    assert reconstructed.ledger_hash == runner_ledger_hash
    assert reconstructed.accounting_max_abs_residual == 0.0


def test_self_consistent_manifest_cannot_hide_false_summary_metric(tmp_path: Path) -> None:
    root = _write_bundle(tmp_path / "bundle", metric_delta=0.10)

    with pytest.raises(EvidenceReconstructionError, match="total_return.*重建不一致"):
        reconstruct_backtest_evidence(root)


def test_self_consistent_ledger_hash_cannot_hide_false_accounting_row(tmp_path: Path) -> None:
    root = _write_bundle(tmp_path / "bundle", corrupt_accounting=True)

    with pytest.raises(EvidenceReconstructionError, match="accounting_expected_nav"):
        reconstruct_backtest_evidence(root)
