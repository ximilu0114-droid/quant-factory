from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.data_access import DateWindow
from src.data_layer.data_quality import M1SnapshotQualityReport
from src.evaluation.evidence import (
    EVIDENCE_MANIFEST_NAME,
    EvidenceIntegrityError,
    normalize_metric_mapping,
    seal_evidence_bundle,
    verify_evidence_bundle,
)


def _seal(root: Path, *, run_id: str = "run-1"):
    root.mkdir()
    (root / "summary.json").write_text('{"ok":true}\n', encoding="utf-8")
    (root / "daily.parquet").write_bytes(b"deterministic-placeholder")
    return seal_evidence_bundle(
        root,
        run_id=run_id,
        credibility="DEMO/UNVERIFIED",
        run_config={"start": "2025-01-02", "end": "2025-01-03"},
        data_snapshot={"snapshot_id": "snapshot-1", "manifest_hash": "a" * 64},
        strategy={"name": "double_ma", "source_hash": "b" * 64},
        environment={"python": "3.11.9", "packages": {"pandas": "2.2.3"}},
        metrics={"total_return": 0.01, "sharpe": math.nan},
        blockers=("benchmark_semantics_unverified",),
    )


def test_seal_and_verify_exact_artifact_inventory(tmp_path: Path) -> None:
    sealed = _seal(tmp_path / "bundle")

    assert sealed.manifest["schema_version"] == "quantfactory.evidence.v1"
    assert sealed.manifest["metrics"]["sharpe"] == {
        "status": "UNDEFINED",
        "value": None,
    }
    assert [item.relative_path for item in sealed.artifacts] == [
        "daily.parquet",
        "summary.json",
    ]
    assert len(sealed.replay_hash) == 64
    assert len(sealed.manifest_hash) == 64
    assert verify_evidence_bundle(sealed.root) == sealed


def test_replay_hash_excludes_run_id_and_creation_time(tmp_path: Path) -> None:
    first = _seal(tmp_path / "first", run_id="run-a")
    second = _seal(tmp_path / "second", run_id="run-b")

    assert first.replay_hash == second.replay_hash
    assert first.manifest_hash != second.manifest_hash


@pytest.mark.parametrize("mutation", ["modify", "extra", "delete"])
def test_verify_rejects_any_artifact_inventory_change(tmp_path: Path, mutation: str) -> None:
    sealed = _seal(tmp_path / "bundle")
    summary = sealed.root / "summary.json"
    if mutation == "modify":
        summary.write_text('{"ok":false}\n', encoding="utf-8")
    elif mutation == "extra":
        (sealed.root / "unlisted.txt").write_text("extra", encoding="utf-8")
    else:
        summary.unlink()

    with pytest.raises(EvidenceIntegrityError, match="产物清单|内容已变化"):
        verify_evidence_bundle(sealed.root)


def test_manifest_is_create_only(tmp_path: Path) -> None:
    sealed = _seal(tmp_path / "bundle")

    with pytest.raises(EvidenceIntegrityError, match="manifest 已存在"):
        seal_evidence_bundle(
            sealed.root,
            run_id="again",
            credibility="DEMO",
            run_config={},
            data_snapshot={},
            strategy={},
            environment={},
            metrics={},
        )


def test_nonfinite_config_is_rejected_before_manifest_creation(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    root.mkdir()
    (root / "result.txt").write_text("result", encoding="utf-8")

    with pytest.raises(EvidenceIntegrityError, match="NaN/Infinity"):
        seal_evidence_bundle(
            root,
            run_id="bad",
            credibility="DEMO",
            run_config={"cash": math.inf},
            data_snapshot={},
            strategy={},
            environment={},
            metrics={},
        )

    assert not (root / EVIDENCE_MANIFEST_NAME).exists()


def test_verify_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    sealed = _seal(tmp_path / "bundle")
    manifest_path = sealed.root / EVIDENCE_MANIFEST_NAME
    manifest_path.chmod(0o644)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = json.dumps(manifest, ensure_ascii=False)
    payload = payload.replace('"run_id": "run-1"', '"run_id": "run-1", "run_id": "other"')
    manifest_path.write_text(payload, encoding="utf-8")

    with pytest.raises(EvidenceIntegrityError, match="重复键"):
        verify_evidence_bundle(sealed.root)


def test_metric_normalization_does_not_turn_undefined_into_zero() -> None:
    assert normalize_metric_mapping({"a": None, "b": float("nan"), "c": 0.0}) == {
        "a": {"status": "UNDEFINED", "value": None},
        "b": {"status": "UNDEFINED", "value": None},
        "c": {"status": "DEFINED", "value": 0.0},
    }


def test_bundle_rejects_symlink_artifact(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    root.mkdir()
    target = tmp_path / "outside.txt"
    target.write_text("outside", encoding="utf-8")
    (root / "artifact.txt").symlink_to(target)

    with pytest.raises(EvidenceIntegrityError, match="安全打开|普通文件"):
        seal_evidence_bundle(
            root,
            run_id="symlink",
            credibility="DEMO",
            run_config={},
            data_snapshot={},
            strategy={},
            environment={},
            metrics={},
        )


def test_evidence_binds_m1_quality_report_to_run_and_snapshot(tmp_path: Path) -> None:
    root = tmp_path / "quality-bundle"
    root.mkdir()
    (root / "summary.json").write_text('{"ok":true}\n', encoding="utf-8")
    report = M1SnapshotQualityReport(
        snapshot_id="snapshot-1",
        manifest_hash="a" * 64,
        authorized_window=DateWindow("2025-01-02", "2025-01-03"),
        request_plan_hash="b" * 64,
        request_count=2,
        calendar_hash="c" * 64,
        session_count=2,
        requested_securities=("000001.SZ",),
        state_counts={"ACTIVE_OBSERVED": 2},
        securities=({"code": "000001.SZ", "blocked_event_dates": []},),
        raw_sources={},
        anomalies=(),
        research_blockers=("suspension_source_unavailable",),
    )
    (root / "data_quality_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    data_snapshot = {
        "snapshot_id": "snapshot-1",
        "manifest_hash": "a" * 64,
        "authorized_window": {"start": "2025-01-02", "end": "2025-01-03"},
    }
    sealed = seal_evidence_bundle(
        root,
        run_id="quality-run",
        credibility="DEMO",
        run_config={
            "data_quality": {
                "report_hash": report.report_hash,
                "research_ready": False,
                "research_blockers": ["suspension_source_unavailable"],
            }
        },
        data_snapshot=data_snapshot,
        strategy={"name": "test"},
        environment={},
        metrics={},
        blockers=("suspension_source_unavailable",),
    )

    assert verify_evidence_bundle(sealed.root).manifest_hash == sealed.manifest_hash


def test_seal_rejects_m1_quality_identity_mismatch_before_manifest(tmp_path: Path) -> None:
    root = tmp_path / "quality-mismatch"
    root.mkdir()
    report = M1SnapshotQualityReport(
        snapshot_id="snapshot-1",
        manifest_hash="a" * 64,
        authorized_window=DateWindow("2025-01-02", "2025-01-03"),
        request_plan_hash="b" * 64,
        request_count=2,
        calendar_hash="c" * 64,
        session_count=2,
        requested_securities=("000001.SZ",),
        state_counts={"ACTIVE_OBSERVED": 2},
        securities=({"code": "000001.SZ", "blocked_event_dates": []},),
        raw_sources={},
        anomalies=(),
        research_blockers=("suspension_source_unavailable",),
    )
    (root / "data_quality_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )

    with pytest.raises(EvidenceIntegrityError, match="data_snapshot 身份不一致"):
        seal_evidence_bundle(
            root,
            run_id="quality-mismatch",
            credibility="DEMO",
            run_config={
                "data_quality": {
                    "report_hash": report.report_hash,
                    "research_ready": False,
                    "research_blockers": ["suspension_source_unavailable"],
                }
            },
            data_snapshot={
                "snapshot_id": "another-snapshot",
                "manifest_hash": "a" * 64,
                "authorized_window": {"start": "2025-01-02", "end": "2025-01-03"},
            },
            strategy={},
            environment={},
            metrics={},
            blockers=("suspension_source_unavailable",),
        )

    assert not (root / EVIDENCE_MANIFEST_NAME).exists()
