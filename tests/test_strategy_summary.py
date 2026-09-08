from __future__ import annotations

import copy
import math

import pytest

from src.backtest.runner import hash_backtest_ledger_payload
from src.evaluation.reconstruction import EvidenceReconstructionError
from src.evaluation.strategy_summary import render_strategy_brief, summarize_strategy_ledger


def _ledger(values):
    rows = []
    for i, nav in enumerate(values, 1):
        rows.append(
            {
                "date": f"2024-01-{i:02d}",
                "nav": nav,
                "cash": nav,
                "position_value": 0.0,
                "corporate_action_receivable": 0.0,
                "other_assets": 0.0,
                "liabilities": 0.0,
                "accounting_expected_nav": nav,
                "accounting_residual": 0.0,
                "accounting_tolerance": 16 * math.ulp(max(abs(nav), 1.0)),
                "accounting_invariant_passed": True,
            }
        )
    return {
        "init_cash": 100.0,
        "start_date": "2024-01-01",
        "end_date": "2024-01-04",
        "daily": rows,
        "trades": [],
    }


def _summary(ledger):
    return summarize_strategy_ledger(
        ledger,
        expected_ledger_hash=hash_backtest_ledger_payload(ledger),
        strategy_name="合成策略",
        blockers=("SYNTHETIC_TEST_ONLY",),
    )


def test_first_day_loss_and_flat_sessions_cannot_disappear():
    summary = _summary(_ledger([90.0, 90.0, 99.0, 89.1]))
    assert summary["net_total_return"] == pytest.approx(-0.109)
    assert summary["max_drawdown"] == pytest.approx(-0.109)
    assert summary["daily_win_rate"] == 0.25
    assert summary["scored_sessions"] == 4
    assert summary["promotion_allowed"] is False
    assert "日胜率不等于交易胜率" in render_strategy_brief(summary)


def test_no_trades_is_not_a_perfect_win_rate():
    summary = _summary(_ledger([100.0, 100.0]))
    assert summary["daily_win_rate"] == 0.0
    assert summary["filled_orders"] == 0


def test_rehashed_fake_accounting_cannot_pass():
    ledger = _ledger([100.0, 110.0])
    ledger["daily"][1]["cash"] = 100.0
    with pytest.raises(EvidenceReconstructionError):
        _summary(ledger)


@pytest.mark.parametrize(
    "field,value", [("nav", float("nan")), ("nav", 0.0), ("accounting_invariant_passed", "true")]
)
def test_invalid_accounting_inputs_rejected(field, value):
    ledger = _ledger([100.0])
    ledger["daily"][0][field] = value
    with pytest.raises((ValueError, TypeError)):
        _summary(ledger)


def test_tampered_identity_and_reordered_sessions_rejected():
    ledger = _ledger([100.0, 101.0])
    changed = copy.deepcopy(ledger)
    changed["daily"].reverse()
    with pytest.raises(ValueError, match="hash mismatch"):
        summarize_strategy_ledger(
            changed,
            expected_ledger_hash=hash_backtest_ledger_payload(ledger),
            strategy_name="test",
            blockers=(),
        )
    with pytest.raises(ValueError, match="unique and increasing"):
        _summary(changed)
