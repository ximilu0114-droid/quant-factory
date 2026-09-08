"""Local-only Web reads must remain confined to the reports tree."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd

from src.evaluation.evidence import seal_evidence_bundle
from src.web.services import dashboard, reports
from src.web.services._paths import UnsafeWebPath, resolve_descendant


def test_resolve_descendant_rejects_absolute_parent_and_symlink(tmp_path: Path) -> None:
    root = tmp_path / "reports"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)

    assert resolve_descendant(root, "backtest/run") == root / "backtest" / "run"
    for unsafe in (outside, "../outside", "link/secret.json", "."):
        try:
            resolve_descendant(root, unsafe)
        except UnsafeWebPath:
            pass
        else:
            raise AssertionError(f"unsafe path was accepted: {unsafe}")


def test_report_readers_do_not_read_outside_root(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "reports"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "summary.json").write_text(
        json.dumps({"secret": True}),
        encoding="utf-8",
    )
    (outside / "report.html").write_text("secret", encoding="utf-8")
    pd.DataFrame({"nav": [1.0, 2.0]}).to_parquet(outside / "daily.parquet")
    run_dir = root / "backtest" / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "daily.parquet").symlink_to(outside / "daily.parquet")

    monkeypatch.setattr(reports, "REPORTS_DIR", root)
    monkeypatch.setattr(dashboard, "REPORTS_DIR", root)

    assert reports._read_summary(str(outside)) is None
    assert asyncio.run(reports.find_html(str(outside))) is None
    assert asyncio.run(dashboard.nav_history(str(outside))) == {"nav": [], "dates": []}
    assert asyncio.run(dashboard.nav_history("backtest/run")) == {"nav": [], "dates": []}


def test_report_symlink_is_not_a_read_or_delete_capability(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "reports"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "summary.json").write_text('{"secret": true}', encoding="utf-8")
    (root / "linked").symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(reports, "REPORTS_DIR", root)

    assert reports._read_summary("linked") is None
    result = asyncio.run(reports.delete("linked"))
    assert result["ok"] is False
    assert outside.exists()


def test_report_delete_moves_to_recoverable_trash(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "reports"
    run = root / "backtest" / "strategy" / "period" / "run-1"
    run.mkdir(parents=True)
    (run / "summary.json").write_text('{"sharpe": 1.0}', encoding="utf-8")
    trash = tmp_path / "trash"
    monkeypatch.setattr(reports, "REPORTS_DIR", root)
    monkeypatch.setattr(reports, "WEB_REPORT_TRASH_DIR", trash)

    result = asyncio.run(reports.delete("backtest/strategy/period/run-1"))

    assert result["ok"] is True
    assert result["recoverable"] is True
    assert not run.exists()
    recovered = trash / result["trash_id"]
    assert (recovered / "summary.json").is_file()
    tombstone = json.loads((trash / f"{result['trash_id']}.json").read_text(encoding="utf-8"))
    assert tombstone["original_run_id"] == "backtest/strategy/period/run-1"


def test_report_inventory_distinguishes_canonical_and_legacy_layouts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "reports"
    backtest = root / "backtest"
    canonical = backtest / "double_ma" / "2025" / "run-1"
    legacy = backtest / "double_ma" / "2024"
    canonical.mkdir(parents=True)
    legacy.mkdir(parents=True, exist_ok=True)
    (canonical / "summary.json").write_text(
        json.dumps({"run_config": {"strategy": "double_ma"}, "sharpe": 1.0}),
        encoding="utf-8",
    )
    (legacy / "summary.json").write_text(
        json.dumps({"strategy": "legacy_ma", "sharpe": 0.5}),
        encoding="utf-8",
    )
    monkeypatch.setattr(reports, "REPORTS_DIR", root)
    monkeypatch.setattr(reports, "BACKTEST_REPORTS_DIR", backtest)

    payload = asyncio.run(reports.list_all())

    assert payload["n"] == 2
    assert payload["inventory"] == {
        "total_readable_reports": 2,
        "canonical_runs": 1,
        "legacy_reports": 1,
        "m6_runs": 0,
        "m7_runs": 0,
        "other_reports": 0,
    }
    assert {run["layout"] for run in payload["runs"]} == {"canonical", "legacy"}
    assert {run["strategy"] for run in payload["runs"]} == {"double_ma", "legacy_ma"}


def test_report_inventory_includes_m6_html_and_validation_metrics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "reports"
    backtest = root / "backtest"
    backtest.mkdir(parents=True)
    m6 = root / "optimize" / "m6_orchestrated" / "run-1"
    m6.mkdir(parents=True)
    candidate_id = "a" * 64
    (m6 / "optimization_result.json").write_text(
        json.dumps(
            {
                "recommended_candidate_id": candidate_id,
                "outcomes": [
                    {
                        "candidate_id": candidate_id,
                        "validation_metrics": {
                            "total_return": 0.12,
                            "sharpe": 1.3,
                            "max_drawdown": -0.08,
                        },
                    }
                ],
                "run_contract": {
                    "train_window": {"start": "2024-01-02", "end": "2024-06-30"},
                    "validation_window": {"start": "2024-07-01", "end": "2024-12-31"},
                },
            }
        ),
        encoding="utf-8",
    )
    (m6 / "report.html").write_text("<html>M6</html>", encoding="utf-8")
    for name in ("candidate_manifest.json", "candidate_traces.json", "run_manifest.json"):
        (m6 / name).write_text("{}", encoding="utf-8")
    seal_evidence_bundle(
        m6,
        run_id="m6-test-run",
        credibility="EXPERIMENTAL",
        run_config={"test": True},
        data_snapshot={"snapshot_id": "snapshot-test"},
        strategy={"candidate_ids": [candidate_id]},
        environment={"test": True},
        metrics={"sharpe": 1.3},
    )
    monkeypatch.setattr(reports, "REPORTS_DIR", root)
    monkeypatch.setattr(reports, "BACKTEST_REPORTS_DIR", backtest)

    payload = asyncio.run(reports.list_all())

    assert payload["n"] == 1
    assert payload["inventory"]["m6_runs"] == 1
    assert payload["inventory"]["m7_runs"] == 0
    assert payload["runs"][0]["kind"] == "m6"
    assert payload["runs"][0]["total_return"] == 0.12
    # A set of sealed files without authenticated family executions cannot enter M7.
    assert payload["runs"][0]["m7_evidence_complete"] is False
    assert asyncio.run(reports.find_html("optimize/m6_orchestrated/run-1")) == str(
        m6 / "report.html"
    )
    summary = asyncio.run(reports.get_summary("optimize/m6_orchestrated/run-1"))
    assert summary is not None
    assert summary["report_kind"] == "m6"
    assert summary["total_return"] == 0.12
    assert summary["sharpe"] == 1.3

    (m6 / "candidate_traces.json").write_text('{"tampered": true}', encoding="utf-8")
    tampered = asyncio.run(reports.list_all())
    assert tampered["runs"][0]["m7_evidence_complete"] is False


def test_report_inventory_includes_m7_evidence(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "reports"
    backtest = root / "backtest"
    run = backtest / "anti_overfit" / "m7_snapshot_replay" / "run-1"
    run.mkdir(parents=True)
    payload = {
        "credibility": "EXPERIMENTAL",
        "run_config": {"start": "2024-07-01", "end": "2024-12-31"},
        "m7_gate": {
            "status": "BLOCKED",
            "observed": {"deflated_sharpe_probability": 0.4},
        },
    }
    (run / "m7_result.json").write_text(json.dumps(payload), encoding="utf-8")
    seal_evidence_bundle(
        run,
        run_id="m7-test-run",
        credibility="EXPERIMENTAL",
        run_config=payload["run_config"],
        data_snapshot={"snapshot_id": "snapshot-test"},
        strategy={"candidate_ids": ["candidate-1"]},
        environment={"test": True},
        metrics={"deflated_sharpe_probability": 0.4},
    )
    monkeypatch.setattr(reports, "REPORTS_DIR", root)
    monkeypatch.setattr(reports, "BACKTEST_REPORTS_DIR", backtest)

    inventory = asyncio.run(reports.list_all())

    assert inventory["n"] == 1
    assert inventory["inventory"]["m7_runs"] == 1
    assert inventory["runs"][0]["kind"] == "m7"
    assert inventory["runs"][0]["display_name"] == "M7 · BLOCKED"
    summary = asyncio.run(reports.get_summary(inventory["runs"][0]["run_id"]))
    assert summary is not None
    assert summary["report_kind"] == "m7"
    assert summary["m7_gate"] == payload["m7_gate"]

    (run / "m7_result.json").write_text("{}", encoding="utf-8")
    assert asyncio.run(reports.list_all())["inventory"]["m7_runs"] == 0
    assert asyncio.run(reports.get_summary(inventory["runs"][0]["run_id"])) is None
