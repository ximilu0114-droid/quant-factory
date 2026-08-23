"""Local-only Web reads must remain confined to the reports tree."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_access import DataAccessDenied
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
    with pytest.raises(DataAccessDenied, match="reports.delete"):
        asyncio.run(reports.delete("linked"))
    assert outside.exists()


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
        "other_reports": 0,
    }
    assert {run["layout"] for run in payload["runs"]} == {"canonical", "legacy"}
    assert {run["strategy"] for run in payload["runs"]} == {"double_ma", "legacy_ma"}
