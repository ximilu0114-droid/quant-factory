"""M6 HTML must expose curves, comparisons, and research boundaries."""

from __future__ import annotations

from src.evaluation.m6_report import render_m6_html_report


def test_m6_html_report_contains_both_dev_slices_and_no_locked_claim() -> None:
    candidate_a = "a" * 64
    candidate_b = "b" * 64
    result = {
        "family_id": "c" * 64,
        "result_hash": "d" * 64,
        "status": "candidate_recommended",
        "recommended_candidate_id": candidate_a,
        "stopped_reason": "candidate_budget_exhausted",
        "outcomes": [
            {
                "candidate_id": candidate_a,
                "status": "success",
                "objective_value": 1.2,
                "train_metrics": {"total_return": 0.10},
                "validation_metrics": {
                    "total_return": 0.08,
                    "sharpe": 1.2,
                    "max_drawdown": -0.05,
                },
                "failed_constraints": [],
                "reason_code": None,
            },
            {
                "candidate_id": candidate_b,
                "status": "rejected",
                "objective_value": 0.4,
                "train_metrics": {"total_return": 0.20},
                "validation_metrics": {
                    "total_return": -0.02,
                    "sharpe": 0.4,
                    "max_drawdown": -0.15,
                },
                "failed_constraints": ["sharpe>=1.0"],
                "reason_code": "hard_constraint_failed",
            },
        ],
    }
    catalog = {
        candidate_a: {"display_name": "alpha & momentum", "parameters": {}},
        candidate_b: {"display_name": "candidate B", "parameters": {"lookback": 20}},
    }
    stages = {
        "train": {
            "dates": ["2024-01-02", "2024-01-03"],
            "portfolio_nav": [1.0, 1.1],
            "benchmark_nav": [1.0, 1.01],
        },
        "validation": {
            "dates": ["2024-07-01", "2024-07-02"],
            "portfolio_nav": [1.0, 1.08],
            "benchmark_nav": [1.0, 1.02],
        },
    }
    traces = {candidate_a: stages, candidate_b: stages}

    report = render_m6_html_report(
        result=result,
        candidate_catalog=catalog,
        traces=traces,
        run_manifest={"objective": {"metric": "sharpe", "direction": "maximize"}},
        blockers=("locked_oos_promotion_forbidden",),
    )

    assert "验证集收益曲线" in report
    assert "训练集收益曲线" in report
    assert "alpha &amp; momentum" in report
    assert "sharpe&gt;=1.0" in report
    assert report.count("<path") >= 6
    assert "不包含、也没有访问 Locked OOS" in report
    assert "晋级结论" in report
