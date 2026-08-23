from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.evaluation.evidence import seal_evidence_bundle
from src.evaluation.parity import ParityComparisonError, compare_daily_account_parity


def _bundle(root: Path, values: list[tuple[str, float, float]]) -> Path:
    root.mkdir()
    daily = pd.DataFrame(
        {
            "nav": [item[1] for item in values],
            "cash": [item[2] for item in values],
            "position_value": [item[1] - item[2] for item in values],
        },
        index=pd.to_datetime([item[0] for item in values]),
    )
    daily.to_parquet(root / "daily.parquet")
    (root / "summary.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    seal_evidence_bundle(
        root,
        run_id="parity-run",
        credibility="DEMO",
        run_config={},
        data_snapshot={},
        strategy={},
        environment={},
        metrics={},
    )
    return root


def _reference(path: Path, values: list[tuple[str, float, float]]) -> Path:
    pd.DataFrame(values, columns=["date", "nav", "cash"]).to_csv(path, index=False)
    return path


def test_exact_daily_account_parity_is_replayable(tmp_path: Path) -> None:
    values = [("2025-01-02", 1_000_000.0, 500_000.0), ("2025-01-03", 1_010_000.0, 1_000.0)]
    bundle = _bundle(tmp_path / "bundle", values)
    reference = _reference(tmp_path / "reference.csv", values)

    first = compare_daily_account_parity(
        bundle,
        reference,
        absolute_tolerance=0.0,
        relative_tolerance=0.0,
    )
    second = compare_daily_account_parity(
        bundle,
        reference,
        absolute_tolerance=0.0,
        relative_tolerance=0.0,
    )

    assert first["status"] == "MATCH"
    assert first["comparison_hash"] == second["comparison_hash"]
    assert first["total_mismatch_count"] == 0


def test_parity_reports_first_real_difference_without_tuning_it_away(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "bundle", [("2025-01-02", 1_000_000.0, 500_000.0)])
    reference = _reference(
        tmp_path / "reference.csv",
        [("2025-01-02", 1_000_001.0, 500_000.0)],
    )

    result = compare_daily_account_parity(
        bundle,
        reference,
        absolute_tolerance=0.0,
        relative_tolerance=0.0,
    )

    assert result["status"] == "MISMATCH"
    assert result["total_mismatch_count"] == 1
    assert result["first_mismatches"][0]["field"] == "nav"
    assert result["first_divergence"] == {
        "date": "2025-01-02",
        "local_minus_reference_cash": 0.0,
        "local_minus_reference_nav": -1.0,
        "classification": "UNRESOLVED_ACCOUNT_DIFFERENCE",
    }


def test_optional_position_value_classifies_first_account_divergence(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "bundle", [("2025-01-02", 1_000.0, 400.0)])
    reference = tmp_path / "reference.csv"
    pd.DataFrame(
        [("2025-01-02", 1_010.0, 400.0, 610.0)],
        columns=["date", "nav", "cash", "position_value"],
    ).to_csv(reference, index=False)

    result = compare_daily_account_parity(
        bundle,
        reference,
        absolute_tolerance=0.0,
        relative_tolerance=0.0,
    )

    assert result["fields"]["position_value"]["mismatch_count"] == 1
    assert result["first_divergence"]["classification"] == ("HOLDING_OR_MARK_PATH_DIVERGENCE")
    assert result["first_divergence"]["unexplained_nav_residual"] == 0.0


def test_full_account_path_compares_receivables_other_assets_and_liabilities(
    tmp_path: Path,
) -> None:
    root = tmp_path / "bundle"
    root.mkdir()
    daily = pd.DataFrame(
        {
            "nav": [1_000.0],
            "cash": [100.0],
            "position_value": [800.0],
            "corporate_action_receivable": [50.0],
            "other_assets": [60.0],
            "liabilities": [10.0],
        },
        index=pd.to_datetime(["2025-01-02"]),
    )
    daily.to_parquet(root / "daily.parquet")
    (root / "summary.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    seal_evidence_bundle(
        root,
        run_id="full-account-parity",
        credibility="DEMO",
        run_config={},
        data_snapshot={},
        strategy={},
        environment={},
        metrics={},
    )
    reference = tmp_path / "reference.csv"
    pd.DataFrame(
        [("2025-01-02", 1_000.0, 100.0, 800.0, 50.0, 60.0, 10.0)],
        columns=[
            "date",
            "nav",
            "cash",
            "position_value",
            "receivables",
            "other_assets",
            "liabilities",
        ],
    ).to_csv(reference, index=False)

    result = compare_daily_account_parity(
        root,
        reference,
        absolute_tolerance=0.0,
        relative_tolerance=0.0,
    )

    assert result["status"] == "MATCH"
    assert set(result["fields"]) == {
        "nav",
        "cash",
        "position_value",
        "receivables",
        "other_assets",
        "liabilities",
    }


def test_calendar_mismatch_is_not_silently_aligned(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "bundle", [("2025-01-02", 1_000_000.0, 500_000.0)])
    reference = _reference(
        tmp_path / "reference.csv",
        [("2025-01-03", 1_000_000.0, 500_000.0)],
    )

    with pytest.raises(ParityComparisonError, match="交易日历不一致"):
        compare_daily_account_parity(
            bundle,
            reference,
            absolute_tolerance=0.0,
            relative_tolerance=0.0,
        )


def test_reference_schema_and_tolerance_must_be_explicit_and_valid(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "bundle", [("2025-01-02", 1_000_000.0, 500_000.0)])
    bad_reference = tmp_path / "bad.csv"
    bad_reference.write_text("date,value\n2025-01-02,1\n", encoding="utf-8")

    with pytest.raises(ParityComparisonError, match="字段必须精确"):
        compare_daily_account_parity(
            bundle,
            bad_reference,
            absolute_tolerance=0.0,
            relative_tolerance=0.0,
        )
    with pytest.raises(ParityComparisonError, match="显式有限非负数"):
        compare_daily_account_parity(
            bundle,
            bad_reference,
            absolute_tolerance=-1.0,
            relative_tolerance=0.0,
        )
