"""Strict contracts for the owner-confirmed local DEMO run surface."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

from src.backtest.costs import CostConfig
from src.web.contracts import (
    DemoArtifactOptimizeRequest,
    DemoBacktestRequest,
    DemoGenerateRequest,
    DemoM7ArtifactRequest,
)
from src.web.services import backtest


def _context() -> dict:
    return {
        "run_mode": "demo",
        "data_snapshot": "dev-bluechip-v1",
        "start": "2025-01-02",
        "end": "2025-03-31",
        "cash": 1_000_000,
        "pool_name": "blue_chip",
        "index_universe": None,
        "signal_price": "adjusted",
        "corporate_actions": "strict",
        "unknown_st_policy": "block",
        "max_stale_mark_sessions": 20,
        "costs": {
            "commission_rate": 0.00015,
            "commission_min": 5,
            "stamp_tax_mode": "historical",
            "stamp_tax_rate": 0.001,
            "transfer_fee_mode": "historical",
            "transfer_fee_rate": 0.00001,
            "slippage_rate": 0.001,
            "impact_rate": 0,
            "volume_participation": 0.1,
            "volume_reference": "previous_day",
        },
    }


def test_backtest_contract_accepts_one_explicit_reproducible_scenario() -> None:
    request = DemoBacktestRequest.model_validate(
        {
            **_context(),
            "strategy": "double_ma",
            "params": {
                "short_window": 5,
                "long_window": 20,
                "top_n": 5,
                "weight_per_stock": None,
            },
        }
    )

    assert request.run_mode == "demo"
    assert request.pool_name == "blue_chip"
    assert request.costs.stamp_tax_mode == "historical"
    assert request.params.weight_per_stock is None


def test_generate_contract_supports_minimax_and_requires_strategy_text() -> None:
    request = DemoGenerateRequest.model_validate(
        {
            **_context(),
            "display_name": "五日调仓动量",
            "user_request": "每 5 个交易日调仓的动量策略",
            "form": "func",
            "backend": "minimax",
            "top_n": 5,
            "auto_backtest": True,
        }
    )

    assert request.backend == "minimax"
    assert request.display_name == "五日调仓动量"


def test_artifact_optimization_contract_requires_explicit_bounded_selection() -> None:
    request = DemoArtifactOptimizeRequest.model_validate(
        {
            **_context(),
            "artifacts": [
                {"artifact_hash": "a" * 64, "parameter_sets": None},
                {"artifact_hash": "b" * 64, "parameter_sets": None},
            ],
            "train_end": "2025-02-14",
            "validation_start": "2025-02-17",
            "benchmark_index": "000300.SH",
            "objective_metric": "sharpe",
            "objective_direction": "maximize",
            "constraints": [{"metric": "max_drawdown", "operator": ">=", "threshold": -0.2}],
            "relations": [],
            "seed": 7,
            "budget": {
                "max_candidates": 2,
                "max_failures": 2,
                "max_wallclock_seconds": 300,
                "max_family_size": 2,
                "early_stop_patience": None,
            },
        }
    )

    assert request.train_end.isoformat() == "2025-02-14"
    assert request.validation_start.isoformat() == "2025-02-17"
    assert request.budget.max_candidates == 2


def _m7_settings() -> dict:
    return {
        "m6_run_id": "20260829T100000000000_abcdef123456",
        "capacity_aums": [1_000_000, 5_000_000],
        "participation_rates": [0.05, 0.10],
        "minimum_fill_ratio": 0.8,
        "maximum_capacity_return_degradation": 0.05,
        "cost_stress_multiplier": 2.0,
        "maximum_perturbation_return_degradation": 0.03,
        "maximum_allowed_improvement": 0.01,
        "n_resamples": 500,
        "expected_block_length": 10.0,
        "confidence_level": 0.95,
        "trading_days_per_year": 242,
        "seed": 7,
        "pbo_blocks": 8,
        "pbo_selection_metric": "sharpe",
        "pbo_max_combinations": 100,
        "maximum_family_reality_check_p_value": 0.05,
        "maximum_pbo_probability": 0.2,
        "minimum_deflated_sharpe_probability": 0.95,
        "max_total_replays": 20,
    }


def test_m7_contract_requires_every_conclusion_and_resource_setting() -> None:
    request = DemoM7ArtifactRequest.model_validate(_m7_settings())

    assert request.capacity_aums == [1_000_000, 5_000_000]
    assert request.pbo_selection_metric == "sharpe"
    assert request.maximum_pbo_probability == 0.2


@pytest.mark.parametrize(
    "updates",
    [
        {"m6_run_id": "../escape"},
        {"capacity_aums": [5_000_000, 1_000_000]},
        {"participation_rates": [0.1, 0.1]},
        {"cost_stress_multiplier": 1.0},
        {"confidence_level": 1.0},
        {"pbo_blocks": 5},
        {"maximum_pbo_probability": 1.1},
        {"max_total_replays": 0},
    ],
)
def test_m7_contract_rejects_ambiguous_or_unsafe_policy(updates: dict) -> None:
    with pytest.raises(ValidationError):
        DemoM7ArtifactRequest.model_validate({**_m7_settings(), **updates})


@pytest.mark.parametrize(
    "updates",
    [
        {"train_end": "2025-03-01", "validation_start": "2025-02-28"},
        {"benchmark_index": "../000300.SH"},
        {"objective_metric": "invented_metric"},
        {"artifacts": [{"artifact_hash": "a" * 64}, {"artifact_hash": "a" * 64}]},
    ],
)
def test_artifact_optimization_contract_rejects_unsafe_selection(updates: dict) -> None:
    payload = {
        **_context(),
        "artifacts": [{"artifact_hash": "a" * 64}, {"artifact_hash": "b" * 64}],
        "train_end": "2025-02-14",
        "validation_start": "2025-02-17",
        "benchmark_index": "000300.SH",
        "objective_metric": "sharpe",
        "objective_direction": "maximize",
        "constraints": [],
        "relations": [],
        "seed": 7,
        "budget": {
            "max_candidates": 2,
            "max_failures": 2,
            "max_wallclock_seconds": 300,
            "max_family_size": 2,
            "early_stop_patience": None,
        },
        **updates,
    }
    with pytest.raises(ValidationError):
        DemoArtifactOptimizeRequest.model_validate(payload)


@pytest.mark.parametrize("display_name", [None, "", "非法\n名称", "x" * 81])
def test_generate_contract_requires_safe_display_name(display_name: str | None) -> None:
    payload = {
        **_context(),
        "display_name": display_name,
        "user_request": "每 5 个交易日调仓的动量策略",
        "form": "func",
        "backend": "mock",
        "top_n": 5,
        "auto_backtest": True,
    }

    with pytest.raises(ValidationError):
        DemoGenerateRequest.model_validate(payload)


@pytest.mark.parametrize(
    "updates",
    [
        {"run_mode": "research"},
        {"data_snapshot": "../escape"},
        {"start": "2025-04-01", "end": "2025-03-31"},
        {"cash": 0},
        {"pool_name": None, "index_universe": None},
        {"pool_name": "blue_chip", "index_universe": "000300.SH"},
    ],
)
def test_backtest_contract_rejects_ambiguous_or_unsafe_context(updates: dict) -> None:
    payload = {
        **_context(),
        "strategy": "double_ma",
        "params": {"short_window": 5, "long_window": 20, "top_n": 5},
        **updates,
    }

    with pytest.raises(ValidationError):
        DemoBacktestRequest.model_validate(payload)


@pytest.mark.parametrize(
    "params",
    [
        {"short_window": 20, "long_window": 20, "top_n": 5},
        {
            "short_window": 5,
            "long_window": 20,
            "top_n": 5,
            "weight_per_stock": 0.21,
        },
    ],
)
def test_backtest_contract_rejects_invalid_strategy_parameters(params: dict) -> None:
    with pytest.raises(ValidationError):
        DemoBacktestRequest.model_validate(
            {**_context(), "strategy": "double_ma", "params": params}
        )


def test_demo_contract_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        DemoBacktestRequest.model_validate(
            {
                **_context(),
                "strategy": "double_ma",
                "params": {"short_window": 5, "long_window": 20, "top_n": 5},
                "pool_csv": "/tmp/untrusted.csv",
            }
        )


def test_demo_run_persists_html_and_snapshot_provenance(tmp_path, monkeypatch) -> None:
    reports = tmp_path / "reports"
    monkeypatch.setattr(backtest, "REPORTS_DIR", reports)
    monkeypatch.setattr(backtest, "BACKTEST_REPORTS_DIR", reports / "backtest")
    context = SimpleNamespace(
        to_dict=lambda: {
            "run_id": "demo-run",
            "actor": "pytest",
            "snapshot_id": "dev-bluechip-v1",
        }
    )
    session = SimpleNamespace(
        context=context,
        to_manifest_dict=lambda: {
            "snapshot_id": "dev-bluechip-v1",
            "manifest_hash": "a" * 64,
            "authorized_window": {"start": "2024-01-03", "end": "2025-01-03"},
        },
    )
    daily = pd.DataFrame(
        {"nav": [1_000_000.0, 1_010_000.0]},
        index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
    )
    metrics = {
        "start_date": "2025-01-02",
        "end_date": "2025-01-03",
        "n_days": 2,
        "total_return": 0.01,
        "annual_return": 0.0,
        "max_drawdown": 0.0,
        "sharpe": 0.0,
        "calmar": 0.0,
        "n_trades": 0,
        "n_buy": 0,
        "n_sell": 0,
        "end_value": 1_010_000.0,
    }

    output = backtest._save_run(
        strategy="double_ma",
        params={"short_window": 5, "long_window": 20, "top_n": 5},
        pool=["600000.SH"],
        start="2025-01-02",
        end="2025-01-03",
        init_cash=1_000_000.0,
        metrics=metrics,
        trades=[],
        orders=[],
        corporate_actions=[],
        holdings=[],
        daily_df=daily,
        cost_cfg=CostConfig(),
        signal_price="adjusted",
        corporate_actions_mode="strict",
        unknown_st_policy="block",
        max_stale_mark_sessions=20,
        data_session=session,  # type: ignore[arg-type]
        strategy_display_name="我的第一条策略",
    )

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    html = (output / "report.html").read_text(encoding="utf-8")
    assert (output / "daily.parquet").is_file()
    assert summary["credibility"] == "DEMO"
    assert summary["research_ready"] is False
    assert summary["data_snapshot"]["manifest_hash"] == "a" * 64
    assert summary["display_name"] == "我的第一条策略"
    assert summary["strategy"] == "double_ma"
    assert manifest["display_name"] == "我的第一条策略"
    assert manifest["schema_version"] == "quantfactory.web-demo-run.v1"
    assert "DEMO / UNVERIFIED" in html
    assert "我的第一条策略" in html
