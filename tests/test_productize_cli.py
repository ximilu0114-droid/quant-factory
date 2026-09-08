from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cli import productize
from src.productization import CleanReplayError, CleanStrategyReplayError, ExportPackageError


def test_verify_candidate_prints_truthful_non_approved_boundary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    package = SimpleNamespace(
        status="EXPORT_CANDIDATE",
        export_approved=False,
        candidate_id="a" * 64,
        package_id="b" * 64,
        manifest_hash="c" * 64,
        manifest={"lifecycle_evidence": {"ENGINEERING_VALID": {}}},
        strategy_artifact_hash="d" * 64,
        execution_contract_hash="e" * 64,
        known_limitations_hash="f" * 64,
        clean_replay_report_hash="0" * 64,
        evidence_bundles=(object(),),
        files=(object(), object()),
    )
    monkeypatch.setattr(productize, "verify_export_candidate_package", lambda _path: package)

    productize.cmd_verify(argparse.Namespace(path=str(tmp_path / "package")))

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "EXPORT_CANDIDATE"
    assert payload["export_approved"] is False
    assert payload["campaign_binding_hash"] is None
    assert payload["order_submission"] == "NONE"
    assert "不等于 EXPORT_APPROVED" in payload["approval_note"]


def test_verify_candidate_error_is_fail_closed_and_concise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def blocked(_path):
        raise ExportPackageError("manifest hash mismatch")

    monkeypatch.setattr(productize, "verify_export_candidate_package", blocked)
    with pytest.raises(SystemExit, match=r"^\[BLOCKED\].*manifest hash mismatch$"):
        productize.cmd_verify(argparse.Namespace(path="missing"))


def test_verify_clean_replay_preserves_reconstruction_only_boundary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = SimpleNamespace(
        status="PASSED",
        report_hash="a" * 64,
        evidence_manifest_hash="b" * 64,
        reconstruction_hash="c" * 64,
        to_dict=lambda: {
            "replay_scope": "EVIDENCE_RECONSTRUCTION_ONLY",
            "strategy_reexecution": "NOT_PERFORMED",
        },
    )
    monkeypatch.setattr(
        productize,
        "verify_clean_replay_artifacts",
        lambda _path: SimpleNamespace(report=report),
    )
    productize.cmd_verify_clean_replay(argparse.Namespace(path="clean"))
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "PASSED"
    assert payload["strategy_reexecution"] == "NOT_PERFORMED"
    assert "完整策略重执行" in payload["promotion_note"]


def test_verify_clean_replay_error_is_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(_path):
        raise CleanReplayError("lock hash mismatch")

    monkeypatch.setattr(productize, "verify_clean_replay_artifacts", blocked)
    with pytest.raises(SystemExit, match=r"^\[BLOCKED\].*lock hash mismatch$"):
        productize.cmd_verify_clean_replay(argparse.Namespace(path="missing"))


def test_verify_clean_strategy_replay_reports_full_execution_boundary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = SimpleNamespace(
        status="PASSED",
        report_hash="a" * 64,
        original_evidence_manifest_hash="b" * 64,
        replayed_evidence_manifest_hash="c" * 64,
        execution_recipe_hash="d" * 64,
        strategy_artifact_hash="e" * 64,
        data_snapshot_manifest_hash="f" * 64,
        deterministic_result_match=True,
    )
    monkeypatch.setattr(
        productize,
        "verify_clean_strategy_replay_artifacts",
        lambda _path: SimpleNamespace(report=report),
    )
    productize.cmd_verify_clean_strategy_replay(argparse.Namespace(path="clean-strategy"))
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "PASSED"
    assert payload["replay_scope"] == "FULL_STRATEGY_REEXECUTION"
    assert payload["strategy_reexecution"] == "PERFORMED"
    assert payload["deterministic_result_match"] is True
    assert "封存批次" in payload["promotion_note"]


def test_verify_clean_strategy_replay_error_is_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def blocked(_path):
        raise CleanStrategyReplayError("result fingerprint mismatch")

    monkeypatch.setattr(productize, "verify_clean_strategy_replay_artifacts", blocked)
    with pytest.raises(SystemExit, match=r"^\[BLOCKED\].*result fingerprint mismatch$"):
        productize.cmd_verify_clean_strategy_replay(argparse.Namespace(path="missing"))
