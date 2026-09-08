"""Numeric diagnostics, analyst data boundaries, and parameter-only enforcement."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.optimization import studio_analysis as analysis


def test_monthly_returns_compound_and_explicit_costs_reconcile():
    daily = pd.DataFrame(
        {
            "nav": [100.0, 110.0, 99.0, 108.9],
            "cash": [10.0, 11.0, 9.9, 10.89],
            "n_holdings": [2, 2, 2, 2],
        },
        index=pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"]),
    )
    report = analysis.training_diagnostics(
        daily,
        {"total_commission": 1.0, "total_stamp_tax": 2.0, "total_transfer_fee": 0.5, "n_trades": 4},
    )
    assert report["monthly_returns"]["2024-01"] == pytest.approx(0.1)
    assert report["monthly_returns"]["2024-02"] == pytest.approx(-0.01)
    assert report["drawdown_window"]["drawdown"] == pytest.approx(-0.1)
    assert report["explicit_fees"] == 3.5
    assert report["cash_fraction_mean"] == pytest.approx(0.1)


def test_analysis_selects_only_training_fields_and_requires_real_report(monkeypatch):
    received = []
    response = {
        "diagnosis": "费用较高",
        "counterargument": "相关不证明因果",
        "proposed_change": "减少调仓",
    }

    class Client:
        def chat(self, prompt, **kwargs):
            received.append(prompt)
            return SimpleNamespace(content=json.dumps(response))

    monkeypatch.setattr(analysis, "create_client", lambda backend: Client())
    result = analysis.analyze_training(
        SimpleNamespace(code="strategy"),
        {
            "metrics": {"total_return": 0.1},
            "diagnostics": {"explicit_fees": 42},
            "validation": "FORBIDDEN_RETAINED_RESULT",
            "private_path": "FORBIDDEN_PATH",
        },
        backend="test",
        mode="auto",
    )
    assert result == response
    assert "42" in received[0] and "FORBIDDEN" not in received[0]


def test_parameter_mode_accepts_numbers_and_rejects_logic():
    def artifact(code):
        return SimpleNamespace(form="func", code=code, contract=SimpleNamespace(to_dict=dict))

    old = artifact("def f(x):\n    return x.rolling(20).mean()")
    analysis.require_parameter_only(old, artifact("def f(x):\n    return x.rolling(30).mean()"))
    with pytest.raises(ValueError, match="逻辑"):
        analysis.require_parameter_only(old, artifact("def f(x):\n    return x.rolling(20).std()"))
