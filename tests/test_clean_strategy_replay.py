from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.backtest.costs import CostConfig
from src.evaluation.execution_recipe import BacktestExecutionRecipe
from src.productization import strategy_replay as replay_module
from src.productization.strategy_replay import (
    CleanStrategyReplayError,
    _execute_with_retries,
    _run_clean_strategy_replay,
    verify_clean_strategy_replay_artifacts,
)
from src.strategy_factory.artifact import build_strategy_artifact


def test_frozen_qlib_runtime_dependency_contract() -> None:
    project_root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = set(project["project"]["dependencies"])
    assert "pandas>=2.0,<3.0" in dependencies
    assert "mlflow>=3.14,<4" in dependencies

    lock = tomllib.loads((project_root / "uv.lock").read_text(encoding="utf-8"))
    resolved = {package["name"]: package["version"] for package in lock["package"]}
    assert resolved["pandas"].split(".", 1)[0] == "2"
    mlflow_version = tuple(int(part) for part in resolved["mlflow"].split(".")[:2])
    assert (3, 14) <= mlflow_version < (4, 0)


def test_packaged_default_universe_matches_tracked_source() -> None:
    project_root = Path(__file__).resolve().parents[1]
    tracked_source = project_root / "src" / "data_layer" / "resources" / "default.csv"
    packaged = files("src.data_layer").joinpath("resources/default.csv")
    assert packaged.is_file()
    assert packaged.read_text(encoding="utf-8") == tracked_source.read_text(encoding="utf-8")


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
        backend="minimax",
        model="MiniMax-M3",
        prompt="full clean replay test",
        selection_limit=10,
    )


def _recipe(artifact_hash: str) -> BacktestExecutionRecipe:
    return BacktestExecutionRecipe.create(
        strategy_artifact_hash=artifact_hash,
        strategy_parameters={},
        protocol_provenance_hash="1" * 64,
        data_snapshot={
            "snapshot_id": "dev-test-snapshot",
            "manifest_hash": "2" * 64,
            "authorized_window": {"start": "2024-01-01", "end": "2024-01-31"},
        },
        start="2024-01-02",
        end="2024-01-31",
        warmup_days=1,
        universe_mode="fixed_user_csv",
        universe_codes=["000001.SZ", "600000.SH"],
        index_universe=None,
        universe_schedule_hash="3" * 64,
        benchmark_index=None,
        benchmark_attestation_hash=None,
        benchmark_max_absolute_error=None,
        benchmark_evidence_inventory_hash=None,
        init_cash=1_000_000.0,
        cost_config=asdict(CostConfig()),
        signal_price="adjusted",
        corporate_action_mode="factor_receivable",
        unknown_st_policy="block",
        max_stale_mark_sessions=20,
    )


def _benchmark_recipe(artifact_hash: str) -> BacktestExecutionRecipe:
    base = _recipe(artifact_hash)
    values = {
        key: value
        for key, value in base.body_dict().items()
        if key not in {"schema_version", "engine", "strategy_source"}
    }
    values.update(
        benchmark_index="000300.SH",
        benchmark_attestation_hash="6" * 64,
        benchmark_max_absolute_error=0.0051,
        benchmark_evidence_inventory_hash="7" * 64,
    )
    return BacktestExecutionRecipe.create(**values)


def test_clean_replay_binds_owner_benchmark_approval_to_command_and_diagnostics(
    tmp_path: Path,
) -> None:
    recipe = _benchmark_recipe(_artifact().artifact_hash)
    approval = tmp_path / "owner_approval.json"
    command = replay_module._backtest_command(
        tmp_path / "python",
        recipe,
        input_paths={
            "artifact": tmp_path / "artifact.json",
            "protocol": tmp_path / "protocol.yaml",
            "universe": tmp_path / "universe.csv",
            "benchmark": tmp_path / "benchmark",
            "benchmark_owner_approval": approval,
        },
        snapshot_store=tmp_path / "snapshots",
        audit_ledger=tmp_path / "audit.sqlite3",
    )

    approval_flag = command.index("--benchmark-owner-approval")
    assert command[approval_flag + 1] == approval
    diagnostics = {
        "mode": "sealed_index_daily_benchmark",
        "snapshot_id": "dev-test-snapshot",
        "manifest_hash": "2" * 64,
        "authorized_window": {"start": "2024-01-01", "end": "2024-01-31"},
        "index_code": "000300.SH",
        "semantics_attestation": {
            "attestation_hash": "6" * 64,
            "allowed_absolute_error": 0.0051,
        },
        "semantics_owner_approval": {"approval_hash": "8" * 64},
    }
    replay_module._verify_benchmark_diagnostics(
        diagnostics,
        recipe,
        owner_approval_hash="8" * 64,
    )
    with pytest.raises(CleanStrategyReplayError, match="owner approval"):
        replay_module._verify_benchmark_diagnostics(
            diagnostics,
            recipe,
            owner_approval_hash="9" * 64,
        )


def test_clean_replay_preserves_packaged_universe_mode(tmp_path: Path) -> None:
    base = _recipe(_artifact().artifact_hash)
    values = {
        key: value
        for key, value in base.body_dict().items()
        if key not in {"schema_version", "engine", "strategy_source"}
    }
    values["universe_mode"] = "packaged_fixed_current_selection"
    recipe = BacktestExecutionRecipe.create(**values)

    command = replay_module._backtest_command(
        tmp_path / "python",
        recipe,
        input_paths={
            "artifact": tmp_path / "artifact.json",
            "protocol": tmp_path / "protocol.yaml",
            "universe": tmp_path / "universe.csv",
        },
        snapshot_store=tmp_path / "snapshots",
        audit_ledger=tmp_path / "audit.sqlite3",
    )

    assert "--pool" not in command


def _reconstruction(*, evidence_hash: str, replay_hash: str, total_return: float = 0.01):
    return {
        "schema_version": "quantfactory.backtest-reconstruction.v1",
        "status": "RECONSTRUCTED",
        "evidence_manifest_hash": evidence_hash,
        "evidence_replay_hash": replay_hash,
        "ledger_hash": "4" * 64,
        "session_count": 20,
        "trade_count": 2,
        "order_count": 2,
        "accounting_max_abs_residual": 0.0,
        "metrics": {
            "total_return": total_return,
            "annual_return": 0.12,
            "max_drawdown": -0.02,
            "sharpe": 1.0,
        },
        "reconstruction_hash": "5" * 64,
    }


def _fixture_inputs(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "pyproject.toml").write_text(
        "[project]\nname='quant-factory'\nversion='0.1.0'\n",
        encoding="utf-8",
    )
    (source / "README.md").write_text("fixture\n", encoding="utf-8")
    (source / "MANIFEST.in").write_text("include README.md\n", encoding="utf-8")
    (source / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    for package in ("src", "cli"):
        package_root = source / package
        package_root.mkdir()
        (package_root / "__init__.py").write_text("", encoding="utf-8")
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    store = tmp_path / "snapshot-store"
    store.mkdir()
    audit = tmp_path / "data-access.sqlite3"
    audit.write_bytes(b"audit")
    artifact = _artifact()
    return source, evidence, store, audit, artifact, _recipe(artifact.artifact_hash)


def _install_fake_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    *,
    evidence: Path,
    artifact,
    recipe: BacktestExecutionRecipe,
    replay_total_return: float = 0.01,
) -> list[list[str]]:
    original_hash = "6" * 64
    replayed_hash = "7" * 64
    original_replay_hash = "8" * 64
    replayed_replay_hash = "9" * 64
    original = _reconstruction(
        evidence_hash=original_hash,
        replay_hash=original_replay_hash,
    )
    replayed = _reconstruction(
        evidence_hash=replayed_hash,
        replay_hash=replayed_replay_hash,
        total_return=replay_total_return,
    )
    original_bundle = SimpleNamespace(
        root=evidence,
        manifest_hash=original_hash,
        replay_hash=original_replay_hash,
        manifest={},
        artifacts=(),
    )
    replayed_bundle = SimpleNamespace(
        root=evidence / "replayed",
        manifest_hash=replayed_hash,
        replay_hash=replayed_replay_hash,
        manifest={},
        artifacts=(),
    )

    monkeypatch.setattr(
        replay_module,
        "verify_evidence_bundle",
        lambda path: original_bundle if Path(path) == evidence else replayed_bundle,
    )
    monkeypatch.setattr(
        replay_module,
        "reconstruct_backtest_evidence",
        lambda _path: SimpleNamespace(to_dict=lambda: original),
    )
    monkeypatch.setattr(
        replay_module,
        "_load_recipe_inputs",
        lambda _bundle: (
            recipe,
            {
                "artifact": json.dumps(
                    {"strategy_artifact": artifact.to_dict(), "parameters": {}},
                    sort_keys=True,
                ).encode(),
                "protocol": b"name: test\n",
            },
        ),
    )
    monkeypatch.setattr(replay_module, "_verify_recipe_binding", lambda *args: None)

    def materialize(_bundle, _recipe, root, _payloads):
        artifact_path = root / "strategy_artifact.json"
        protocol_path = root / "protocol.yaml"
        universe_path = root / "universe.csv"
        artifact_path.write_text("{}", encoding="utf-8")
        protocol_path.write_text("name: test\n", encoding="utf-8")
        universe_path.write_text("ts_code\n000001.SZ\n600000.SH\n", encoding="utf-8")
        return {
            "artifact": artifact_path,
            "protocol": protocol_path,
            "universe": universe_path,
        }

    monkeypatch.setattr(replay_module, "_materialize_recipe_inputs", materialize)
    commands: list[list[str]] = []

    def fake_execute(command, *, cwd, environment, stage, timeout_seconds):
        del cwd, timeout_seconds
        normalized = [str(item) for item in command]
        commands.append(normalized)
        if stage == "build":
            dist = Path(normalized[normalized.index("--out-dir") + 1])
            dist.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dist / "quant_factory-0.1.0-py3-none-any.whl", "w") as archive:
                archive.writestr("quant_factory/__init__.py", "__version__='0.1.0'\n")
            payload = dist / "payload.py"
            payload.write_text("VALUE = 1\n", encoding="utf-8")
            with tarfile.open(dist / "quant_factory-0.1.0.tar.gz", "w:gz") as archive:
                archive.add(payload, arcname="quant_factory-0.1.0/payload.py")
            payload.unlink()
        elif stage == "strategy-execution":
            replay_root = Path(environment["QUANT_FACTORY_HOME"]) / "reports/backtest/replay"
            replay_root.mkdir(parents=True)
            (replay_root / "evidence_manifest.json").write_text("{}", encoding="utf-8")
        stdout = ""
        if stage == "environment-probe":
            stdout = json.dumps(
                {
                    "implementation": "CPython",
                    "python_version": "3.11.15",
                    "platform_tag": "macosx-15.0-arm64",
                    "quant_factory_version": "0.1.0",
                }
            )
        elif stage == "original-evidence-reconstruction":
            stdout = json.dumps(original)
        elif stage == "replayed-evidence-reconstruction":
            stdout = json.dumps(replayed)
        return subprocess.CompletedProcess(normalized, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(replay_module, "_execute", fake_execute)
    return commands


def test_full_strategy_replay_publishes_deterministic_tamper_evident_proof(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, evidence, store, audit, artifact, recipe = _fixture_inputs(tmp_path)
    commands = _install_fake_pipeline(
        monkeypatch,
        evidence=evidence,
        artifact=artifact,
        recipe=recipe,
    )
    output = tmp_path / "published" / "strategy-replay"
    result = _run_clean_strategy_replay(
        source_root=source,
        evidence_bundle=evidence,
        snapshot_store=store,
        data_audit_ledger=audit,
        output_dir=output,
        python_spec="3.11",
        uv_executable="uv",
    )

    assert result.report.status == "PASSED"
    assert result.report.deterministic_result_match is True
    assert result.report.execution_recipe_hash == recipe.recipe_hash
    execution = next(command for command in commands if "cli.backtest" in command)
    venv_command = next(
        command for command in commands if len(command) > 1 and command[1] == "venv"
    )
    assert venv_command[venv_command.index("--python") + 1] == sys.executable
    assert "--strategy-artifact" in execution
    assert "--data-snapshot" in execution
    assert "dev-test-snapshot" in execution
    assert "--snapshot-store" in execution
    assert str(store.resolve()) in execution
    assert "--data-audit-ledger" in execution
    assert str(audit.resolve()) in execution
    assert "--pool" in execution
    assert "--save" in execution
    assert verify_clean_strategy_replay_artifacts(output).report.report_hash == (
        result.report.report_hash
    )
    assert os.stat(output, follow_symlinks=False).st_mode & 0o777 == 0o500

    execution_log = output / "execution.log"
    os.chmod(execution_log, 0o600)
    execution_log.write_bytes(execution_log.read_bytes() + b"tamper")
    with pytest.raises(CleanStrategyReplayError, match="hash 不一致"):
        verify_clean_strategy_replay_artifacts(output)


def test_result_change_is_published_as_blocked_not_passed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, evidence, store, audit, artifact, recipe = _fixture_inputs(tmp_path)
    _install_fake_pipeline(
        monkeypatch,
        evidence=evidence,
        artifact=artifact,
        recipe=recipe,
        replay_total_return=0.02,
    )
    result = _run_clean_strategy_replay(
        source_root=source,
        evidence_bundle=evidence,
        snapshot_store=store,
        data_audit_ledger=audit,
        output_dir=tmp_path / "blocked-proof",
        python_spec="3.11",
        uv_executable="uv",
    )
    assert result.report.status == "BLOCKED"
    assert result.report.deterministic_result_match is False


def test_invalid_python_or_external_data_is_rejected_before_process(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, evidence, store, audit, _artifact_value, _recipe_value = _fixture_inputs(tmp_path)
    monkeypatch.setattr(
        replay_module,
        "_execute",
        lambda *args, **kwargs: pytest.fail("process must not start"),
    )
    with pytest.raises(CleanStrategyReplayError, match="python_spec"):
        _run_clean_strategy_replay(
            source_root=source,
            evidence_bundle=evidence,
            snapshot_store=store,
            data_audit_ledger=audit,
            output_dir=tmp_path / "no-output",
            python_spec="latest",
            uv_executable="uv",
        )
    audit.unlink()
    with pytest.raises(CleanStrategyReplayError, match="snapshot store 或 audit ledger"):
        _run_clean_strategy_replay(
            source_root=source,
            evidence_bundle=evidence,
            snapshot_store=store,
            data_audit_ledger=audit,
            output_dir=tmp_path / "no-output",
            python_spec="3.11",
            uv_executable="uv",
        )
    assert not (tmp_path / "no-output").exists()


def test_dependency_sync_retries_in_the_same_workspace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = 0

    def flaky(command, **kwargs):
        nonlocal calls
        del kwargs
        calls += 1
        if calls < 3:
            raise replay_module.CleanReplayError("transient package download timeout")
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(replay_module, "_execute", flaky)
    result = _execute_with_retries(
        ["uv", "sync"],
        cwd=tmp_path,
        environment={},
        stage="dependency-sync",
        timeout_seconds=30,
        attempts=3,
    )
    assert result.returncode == 0
    assert calls == 3
