from __future__ import annotations

import json
import os
import subprocess
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.productization import clean_replay as clean_replay_module
from src.productization.clean_replay import (
    CleanReplayError,
    _run_clean_evidence_replay,
    verify_clean_replay_artifacts,
)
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
                "selection_count": 5,
                "parameter_constraints": {},
            },
        }
    )
    return build_strategy_artifact(
        response,
        expected_form="expr",
        backend="minimax",
        model="MiniMax-M3",
        prompt="clean replay test",
        selection_limit=10,
    )


def _fixture_files(tmp_path: Path):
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
    artifact = _artifact()
    artifact_path = tmp_path / "strategy_artifact.json"
    artifact_path.write_text(
        json.dumps(artifact.to_dict(), ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    reconstruction = {
        "schema_version": "quantfactory.backtest-reconstruction.v1",
        "evidence_manifest_hash": "a" * 64,
        "evidence_replay_hash": "b" * 64,
        "ledger_hash": "c" * 64,
        "session_count": 3,
        "trade_count": 1,
        "order_count": 1,
        "accounting_max_abs_residual": 0.0,
        "metrics": {"total_return": 0.01},
        "reconstruction_hash": "d" * 64,
    }
    return source, evidence, artifact, artifact_path, reconstruction


def test_clean_replay_publishes_path_free_verified_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, evidence, artifact, artifact_path, reconstruction = _fixture_files(tmp_path)
    bundle = SimpleNamespace(
        root=evidence,
        manifest_hash="a" * 64,
        replay_hash="b" * 64,
        manifest={"strategy": {"artifact_hash": artifact.artifact_hash}},
    )
    monkeypatch.setattr(clean_replay_module, "verify_evidence_bundle", lambda _path: bundle)
    monkeypatch.setattr(
        clean_replay_module,
        "reconstruct_backtest_evidence",
        lambda _path: SimpleNamespace(to_dict=lambda: reconstruction),
    )

    build_cwds: list[Path] = []

    def fake_execute(command, *, cwd, environment, stage, timeout_seconds):
        del environment, timeout_seconds
        if stage == "build":
            build_cwds.append(cwd)
            dist = Path(command[command.index("--out-dir") + 1])
            dist.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dist / "quant_factory-0.1.0-py3-none-any.whl", "w") as archive:
                archive.writestr("quant_factory/__init__.py", "__version__='0.1.0'\n")
            payload = dist / "payload.py"
            payload.write_text("VALUE = 1\n", encoding="utf-8")
            with tarfile.open(dist / "quant_factory-0.1.0.tar.gz", "w:gz") as archive:
                archive.add(payload, arcname="quant_factory-0.1.0/payload.py")
            payload.unlink()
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
        elif stage == "evidence-reconstruction":
            stdout = json.dumps(reconstruction)
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(clean_replay_module, "_execute", fake_execute)
    output = tmp_path / "published" / "clean-replay"
    result = _run_clean_evidence_replay(
        source_root=source,
        evidence_bundle=evidence,
        strategy_artifact=artifact_path,
        output_dir=output,
        python_spec="3.11",
        uv_executable="uv",
    )

    assert result.report.status == "PASSED"
    assert result.report.to_dict()["replay_scope"] == "EVIDENCE_RECONSTRUCTION_ONLY"
    assert result.report.to_dict()["strategy_reexecution"] == "NOT_PERFORMED"
    assert result.report.strategy_artifact_hash == artifact.artifact_hash
    assert result.report.reconstruction_hash == reconstruction["reconstruction_hash"]
    assert build_cwds and build_cwds[0] != source
    assert not (source / "build").exists()
    assert not (source / "quant_factory.egg-info").exists()
    assert verify_clean_replay_artifacts(output).report.report_hash == result.report.report_hash
    assert os.stat(output, follow_symlinks=False).st_mode & 0o777 == 0o500
    persisted = (output / "replay.log").read_text(encoding="utf-8")
    assert str(source) not in persisted
    assert str(evidence) not in persisted
    assert '"strategy_reexecution":"NOT_PERFORMED"' in persisted
    with pytest.raises(CleanReplayError, match="已存在"):
        _run_clean_evidence_replay(
            source_root=source,
            evidence_bundle=evidence,
            strategy_artifact=artifact_path,
            output_dir=output,
            python_spec="3.11",
            uv_executable="uv",
        )


def test_artifact_mismatch_is_rejected_before_output_or_process(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source, evidence, _artifact_value, artifact_path, reconstruction = _fixture_files(tmp_path)
    bundle = SimpleNamespace(
        root=evidence,
        manifest_hash="a" * 64,
        replay_hash="b" * 64,
        manifest={"strategy": {"artifact_hash": "f" * 64}},
    )
    monkeypatch.setattr(clean_replay_module, "verify_evidence_bundle", lambda _path: bundle)
    monkeypatch.setattr(
        clean_replay_module,
        "reconstruct_backtest_evidence",
        lambda _path: SimpleNamespace(to_dict=lambda: reconstruction),
    )
    monkeypatch.setattr(
        clean_replay_module,
        "_execute",
        lambda *args, **kwargs: pytest.fail("process must not start"),
    )
    output = tmp_path / "must-not-exist"
    with pytest.raises(CleanReplayError, match="未精确绑定"):
        _run_clean_evidence_replay(
            source_root=source,
            evidence_bundle=evidence,
            strategy_artifact=artifact_path,
            output_dir=output,
            python_spec="3.11",
            uv_executable="uv",
        )
    assert not output.exists()


def test_process_failure_redacts_environment_secret(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    secret = "sk-test-secret-value-123456789"
    monkeypatch.setenv("MINIMAX_API_KEY", secret)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0],
            2,
            stdout="",
            stderr=f"token={secret}",
        ),
    )
    with pytest.raises(CleanReplayError) as exc_info:
        clean_replay_module._execute(
            ["uv", "build"],
            cwd=tmp_path,
            environment={},
            stage="build",
            timeout_seconds=1,
        )
    assert secret not in str(exc_info.value)
    assert "<redacted>" in str(exc_info.value)
