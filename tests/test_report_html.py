from __future__ import annotations

import pandas as pd
import pytest
from plotly.offline import get_plotlyjs_version

from src.evaluation.metrics import compute_metrics
from src.evaluation.reports import render_html_report, save_report
from src.evaluation.reports.charts.plotly_charts import (
    aggregate_industry_pie_categories,
    industry_pie,
)


def test_html_report_imports_and_renders_without_local_market_data(tmp_path) -> None:
    nav = pd.Series(
        [250_000.0, 252_500.0, 251_000.0],
        index=pd.bdate_range("2025-01-02", periods=3),
    )
    metrics = compute_metrics(nav, risk_free_rate=0.0)

    rendered = render_html_report(
        nav=nav,
        trades=[],
        holdings=[],
        metrics=metrics,
        strategy_name="<script>alert(1)</script>",
        start_date=nav.index[0],
        end_date=nav.index[-1],
        assumptions={"模式": "<b>unsafe</b>"},
    )
    output = save_report(rendered, tmp_path / "nested" / "report.html")

    assert output.exists()
    assert output.read_text(encoding="utf-8") == rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<script>alert(1)</script>" not in rendered
    assert "初始净值：250,000" in rendered
    assert "plotly" in rendered.lower()
    assert f"plotly-{get_plotlyjs_version()}.min.js" in rendered
    assert "&lt;b&gt;unsafe&lt;/b&gt;" in rendered


def test_industry_pie_groups_tail_without_losing_exposure() -> None:
    exposure = pd.Series(
        {f"行业{i}": float(12 - i) for i in range(12)},
        dtype=float,
    )

    grouped = aggregate_industry_pie_categories(exposure)
    rendered = industry_pie(exposure)

    assert grouped.index.tolist() == [
        "行业0",
        "行业1",
        "行业2",
        "行业3",
        "行业4",
        "行业5",
        "行业6",
        "行业7",
        "行业8",
        "其他",
    ]
    assert grouped.loc["其他"] == exposure.iloc[9:].sum()
    assert grouped.sum() == exposure.sum()
    assert "其他" in rendered or "\\u5176\\u4ed6" in rendered


def test_html_report_does_not_truncate_categories_before_pie_aggregation() -> None:
    nav = pd.Series(
        [100.0, 101.0],
        index=pd.bdate_range("2025-01-02", periods=2),
    )
    exposure = pd.DataFrame(
        [{f"行业{i}": float(12 - i) for i in range(12)}],
        index=[nav.index[0]],
    )
    rendered = render_html_report(
        nav=nav,
        trades=[],
        holdings=[],
        metrics=compute_metrics(nav, risk_free_rate=0.0),
        point_in_time_industry_exposure=exposure,
        industry_provenance={
            "classification_timing": "point_in_time",
            "manifest_hash": "a" * 64,
            "source": "test-pit-classification",
        },
    )

    assert "其他" in rendered or "\\u5176\\u4ed6" in rendered


def test_html_report_refuses_to_infer_historical_industry_from_current_map() -> None:
    nav = pd.Series([100.0, 101.0], index=pd.bdate_range("2025-01-02", periods=2))

    rendered = render_html_report(
        nav=nav,
        trades=[],
        holdings=[],
        metrics=compute_metrics(nav, risk_free_rate=0.0),
    )

    assert "INDETERMINATE" in rendered
    assert "不生成行业图" in rendered


def test_html_report_rejects_unbound_industry_exposure() -> None:
    nav = pd.Series([100.0, 101.0], index=pd.bdate_range("2025-01-02", periods=2))
    exposure = pd.DataFrame({"银行": [0.5]}, index=[nav.index[0]])

    with pytest.raises(ValueError, match="manifest_hash"):
        render_html_report(
            nav=nav,
            trades=[],
            holdings=[],
            metrics=compute_metrics(nav, risk_free_rate=0.0),
            point_in_time_industry_exposure=exposure,
            industry_provenance={"classification_timing": "point_in_time"},
        )
