from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from src.backtest.costs import CostConfig
from src.evaluation.execution_recipe import (
    EXECUTION_RECIPE_NAME,
    REPLAY_BENCHMARK_DIRECTORY,
    REPLAY_BENCHMARK_OWNER_APPROVAL_NAME,
    REPLAY_INPUTS_DIRECTORY,
    REPLAY_PROTOCOL_NAME,
    REPLAY_STRATEGY_ARTIFACT_NAME,
    REPLAY_UNIVERSE_NAME,
    ExecutionRecipeError,
    execution_recipe_from_dict,
    seal_backtest_execution_recipe,
)
from src.research_protocol.hash import compute_content_hash
from src.research_protocol.io import from_yaml
from src.strategy_factory.artifact import build_strategy_artifact


def _artifact():
    response = json.dumps(
        {
            "schema_version": 1,
            "form": "expr",
            "code": "Mean($close, 5) / $close - 1",
            "contract": {
                "required_fields": ["$close"],
                "max_signal_lookback_sessions": 5,
                "signal_time": "close",
                "execution_time": "next_open",
                "rebalance_every_sessions": 5,
                "max_holding_sessions": 20,
                "selection_count": 2,
                "parameter_constraints": {},
            },
        }
    )
    return build_strategy_artifact(
        response,
        expected_form="expr",
        backend="mock",
        model="fixture",
        prompt="execution recipe",
        selection_limit=2,
    )


def _cost() -> CostConfig:
    return CostConfig(
        commission_rate=0.00015,
        commission_min=5.0,
        stamp_tax_rate=0.001,
        stamp_tax_mode="historical",
        transfer_fee_rate=0.00001,
        slippage_rate=0.001,
        impact_rate=0.0,
        trade_unit=100,
        volume_participation=0.1,
        volume_reference="previous_day",
        transfer_fee_mode="historical",
    )


def _seal(tmp_path: Path):
    protocol_path = Path("data/protocols/default.yaml").resolve()
    protocol_hash = compute_content_hash(from_yaml(protocol_path))
    root = tmp_path / "evidence"
    root.mkdir()
    codes = ["000001.SZ", "600000.SH"]
    schedule_hash = hashlib.sha256("\n".join(codes).encode("utf-8")).hexdigest()
    recipe = seal_backtest_execution_recipe(
        root,
        artifact=_artifact(),
        parameters={},
        protocol_path=protocol_path,
        protocol_provenance_hash=protocol_hash,
        data_snapshot={
            "snapshot_id": "sealed-snapshot",
            "manifest_hash": "a" * 64,
            "authorized_window": {"start": "2023-01-02", "end": "2024-12-31"},
        },
        start="2024-01-02",
        end="2024-12-31",
        warmup_days=365,
        universe_mode="fixed_user_csv",
        universe_codes=codes,
        index_universe=None,
        universe_schedule_hash=schedule_hash,
        benchmark_index=None,
        benchmark_attestation_hash=None,
        benchmark_max_absolute_error=None,
        benchmark_evidence_dir=None,
        init_cash=1_000_000,
        cost_config=asdict(_cost()),
        signal_price="adjusted",
        corporate_action_mode="factor_receivable",
        unknown_st_policy="block",
        max_stale_mark_sessions=20,
    )
    return root, recipe


def test_recipe_seals_exact_replay_inputs_and_round_trips(tmp_path: Path) -> None:
    root, recipe = _seal(tmp_path)

    payload = json.loads((root / EXECUTION_RECIPE_NAME).read_text(encoding="utf-8"))
    parsed = execution_recipe_from_dict(payload)

    assert parsed.recipe_hash == recipe.recipe_hash
    assert parsed.strategy_artifact_hash == _artifact().artifact_hash
    assert parsed.universe_codes == ("000001.SZ", "600000.SH")
    assert parsed.data_snapshot["manifest_hash"] == "a" * 64
    assert (root / REPLAY_STRATEGY_ARTIFACT_NAME).is_file()
    inputs = root / REPLAY_INPUTS_DIRECTORY
    assert (inputs / REPLAY_PROTOCOL_NAME).is_file()
    assert (inputs / REPLAY_UNIVERSE_NAME).read_text(encoding="utf-8") == (
        "ts_code\n000001.SZ\n600000.SH\n"
    )


def test_recipe_rejects_mutation_and_protocol_identity_mismatch(tmp_path: Path) -> None:
    root, _recipe = _seal(tmp_path)
    payload = json.loads((root / EXECUTION_RECIPE_NAME).read_text(encoding="utf-8"))
    payload["init_cash"] = 2_000_000.0
    with pytest.raises(ExecutionRecipeError, match="recipe_hash"):
        execution_recipe_from_dict(payload)

    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ExecutionRecipeError, match="provenance hash"):
        seal_backtest_execution_recipe(
            other,
            artifact=_artifact(),
            parameters={},
            protocol_path=Path("data/protocols/default.yaml"),
            protocol_provenance_hash="f" * 64,
            data_snapshot={
                "snapshot_id": "sealed-snapshot",
                "manifest_hash": "a" * 64,
                "authorized_window": {"start": "2023-01-02", "end": "2024-12-31"},
            },
            start="2024-01-02",
            end="2024-12-31",
            warmup_days=365,
            universe_mode="fixed_user_csv",
            universe_codes=["000001.SZ"],
            index_universe=None,
            universe_schedule_hash="b" * 64,
            benchmark_index=None,
            benchmark_attestation_hash=None,
            benchmark_max_absolute_error=None,
            benchmark_evidence_dir=None,
            init_cash=1_000_000.0,
            cost_config=asdict(_cost()),
            signal_price="adjusted",
            corporate_action_mode="factor_receivable",
            unknown_st_policy="block",
            max_stale_mark_sessions=20,
        )


def test_recipe_inventory_binds_owner_benchmark_approval(tmp_path: Path) -> None:
    protocol_path = Path("data/protocols/default.yaml").resolve()
    protocol_hash = compute_content_hash(from_yaml(protocol_path))
    root = tmp_path / "evidence"
    root.mkdir()
    benchmark_evidence = tmp_path / "benchmark-evidence"
    benchmark_evidence.mkdir()
    (benchmark_evidence / "evidence.json").write_text("{}\n", encoding="utf-8")
    approval_hash = "d" * 64
    approval_path = tmp_path / "owner-approval.json"
    approval_path.write_text(
        json.dumps({"approval_hash": approval_hash}),
        encoding="utf-8",
    )

    recipe = seal_backtest_execution_recipe(
        root,
        artifact=_artifact(),
        parameters={},
        protocol_path=protocol_path,
        protocol_provenance_hash=protocol_hash,
        data_snapshot={
            "snapshot_id": "sealed-snapshot",
            "manifest_hash": "a" * 64,
            "authorized_window": {"start": "2023-01-02", "end": "2024-12-31"},
        },
        start="2024-01-02",
        end="2024-12-31",
        warmup_days=365,
        universe_mode="fixed_user_csv",
        universe_codes=["000001.SZ"],
        index_universe=None,
        universe_schedule_hash="b" * 64,
        benchmark_index="000300.SH",
        benchmark_attestation_hash="c" * 64,
        benchmark_max_absolute_error=0.0051,
        benchmark_evidence_dir=benchmark_evidence,
        init_cash=1_000_000.0,
        cost_config=asdict(_cost()),
        signal_price="adjusted",
        corporate_action_mode="factor_receivable",
        unknown_st_policy="block",
        max_stale_mark_sessions=20,
        benchmark_owner_approval_path=approval_path,
        benchmark_owner_approval_hash=approval_hash,
    )

    copied = (
        root
        / REPLAY_INPUTS_DIRECTORY
        / REPLAY_BENCHMARK_DIRECTORY
        / REPLAY_BENCHMARK_OWNER_APPROVAL_NAME
    )
    assert json.loads(copied.read_text(encoding="utf-8"))["approval_hash"] == approval_hash
    assert recipe.benchmark_evidence_inventory_hash is not None

    mismatch = tmp_path / "mismatch"
    mismatch.mkdir()
    with pytest.raises(ExecutionRecipeError, match="批准 hash 不一致"):
        seal_backtest_execution_recipe(
            mismatch,
            artifact=_artifact(),
            parameters={},
            protocol_path=protocol_path,
            protocol_provenance_hash=protocol_hash,
            data_snapshot={
                "snapshot_id": "sealed-snapshot",
                "manifest_hash": "a" * 64,
                "authorized_window": {"start": "2023-01-02", "end": "2024-12-31"},
            },
            start="2024-01-02",
            end="2024-12-31",
            warmup_days=365,
            universe_mode="fixed_user_csv",
            universe_codes=["000001.SZ"],
            index_universe=None,
            universe_schedule_hash="b" * 64,
            benchmark_index="000300.SH",
            benchmark_attestation_hash="c" * 64,
            benchmark_max_absolute_error=0.0051,
            benchmark_evidence_dir=benchmark_evidence,
            init_cash=1_000_000.0,
            cost_config=asdict(_cost()),
            signal_price="adjusted",
            corporate_action_mode="factor_receivable",
            unknown_st_policy="block",
            max_stale_mark_sessions=20,
            benchmark_owner_approval_path=approval_path,
            benchmark_owner_approval_hash="e" * 64,
        )
