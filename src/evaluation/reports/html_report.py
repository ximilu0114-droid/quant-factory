"""HTML 量化研究报告生成。"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs_version

from src.evaluation.metrics import (
    MetricsReport,
    compute_drawdown_series,
    compute_monthly_returns,
)
from src.evaluation.reports.charts.plotly_charts import (
    daily_returns_hist,
    drawdown_curve,
    equity_curve,
    industry_exposure_stacked,
    industry_pie,
    monthly_heatmap,
)


def _fmt_pct(v: float, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "—"
    return f"{v*100:.{digits}f}%"


def _fmt_float(v: float, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "—"
    return f"{v:.{digits}f}"


def _metric_card(label: str, value: str, color: str = "#1f77b4", sub: str = "") -> str:
    """单个指标卡 HTML。"""
    return f"""
    <div class="metric-card" style="border-left: 4px solid {color};">
        <div class="metric-label">{label}</div>
        <div class="metric-value" style="color: {color};">{value}</div>
        {f'<div class="metric-sub">{sub}</div>' if sub else ''}
    </div>
    """


def _metric_color(metric_name: str, value: float) -> str:
    """根据指标和值决定颜色。"""
    if np.isnan(value):
        return "#7f7f7f"
    if metric_name in (
        "total_return",
        "annual_return",
        "sharpe",
        "calmar",
        "information_ratio",
        "win_rate",
        "profit_loss_ratio",
        "alpha",
    ):
        return "#2ca02c" if value > 0 else "#d62728"
    if metric_name in ("max_drawdown",):
        return "#d62728" if value < 0 else "#7f7f7f"
    return "#1f77b4"


def render_html_report(
    nav: pd.Series,
    trades: list,
    holdings: list[dict],
    metrics: MetricsReport,
    strategy_name: str = "Strategy",
    start_date=None,
    end_date=None,
    benchmark: pd.Series | None = None,
    top_n_holdings: int = 5,
    orders: list | None = None,
    corporate_actions: list | None = None,
    assumptions: dict | None = None,
    point_in_time_industry_exposure: pd.DataFrame | None = None,
    industry_provenance: Mapping[str, object] | None = None,
) -> str:
    """渲染本地量化研究 HTML 报告。"""
    safe_strategy_name = escape(str(strategy_name))
    plotly_js_version = escape(get_plotlyjs_version())
    orders = orders or []
    corporate_actions = corporate_actions or []
    assumptions = assumptions or {}

    # 1. 衍生数据
    daily_ret = nav.pct_change(fill_method=None).dropna()
    drawdown = compute_drawdown_series(nav)
    monthly_ret = compute_monthly_returns(nav)
    if (point_in_time_industry_exposure is None) != (industry_provenance is None):
        raise ValueError("逐日行业暴露与 industry_provenance 必须同时提供")
    if point_in_time_industry_exposure is None:
        industry_expo = pd.DataFrame()
        industry_disclosure = (
            "INDETERMINATE：未提供带不可变来源证明的逐日可得行业分类；"
            "为防止用当前行业倒灌历史，本报告不生成行业图。"
        )
    else:
        if not isinstance(point_in_time_industry_exposure, pd.DataFrame):
            raise TypeError("point_in_time_industry_exposure 必须是 DataFrame")
        provenance = dict(industry_provenance or {})
        if provenance.get("classification_timing") != "point_in_time":
            raise ValueError("行业分类必须声明 classification_timing=point_in_time")
        manifest_hash = provenance.get("manifest_hash")
        if (
            not isinstance(manifest_hash, str)
            or re.fullmatch(r"[0-9a-f]{64}", manifest_hash) is None
        ):
            raise ValueError("行业分类必须绑定完整 manifest_hash")
        industry_expo = point_in_time_industry_exposure.copy()
        industry_disclosure = (
            "PIT 行业暴露；来源身份 "
            f"{manifest_hash[:12]}，分类源 {provenance.get('source', '未声明')}。"
        )
    industry_avg = (
        industry_expo.mean().sort_values(ascending=False)
        if not industry_expo.empty
        else pd.Series(dtype=float)
    )

    # 2. 图表
    fig_equity = equity_curve(nav, benchmark)
    fig_dd = drawdown_curve(drawdown)
    fig_heatmap = monthly_heatmap(monthly_ret)
    fig_industry_stack = industry_exposure_stacked(industry_expo) if not industry_expo.empty else ""
    fig_industry_pie = industry_pie(industry_avg) if not industry_avg.empty else ""
    fig_ret_hist = daily_returns_hist(daily_ret)

    # 3. 指标卡
    cards = "".join(
        [
            _metric_card(
                "总收益",
                _fmt_pct(metrics.total_return),
                _metric_color("total_return", metrics.total_return),
            ),
            _metric_card(
                "年化收益",
                _fmt_pct(metrics.annual_return),
                _metric_color("annual_return", metrics.annual_return),
            ),
            _metric_card(
                "最大回撤",
                _fmt_pct(metrics.max_drawdown),
                _metric_color("max_drawdown", metrics.max_drawdown),
            ),
            _metric_card(
                "夏普比率", _fmt_float(metrics.sharpe), _metric_color("sharpe", metrics.sharpe)
            ),
            _metric_card(
                "卡玛比率", _fmt_float(metrics.calmar), _metric_color("calmar", metrics.calmar)
            ),
            _metric_card(
                "信息比率",
                _fmt_float(metrics.information_ratio),
                _metric_color("information_ratio", metrics.information_ratio),
            ),
            _metric_card("年化波动", _fmt_pct(metrics.volatility), "#1f77b4"),
            _metric_card(
                "日胜率", _fmt_pct(metrics.win_rate, 1), _metric_color("win_rate", metrics.win_rate)
            ),
            _metric_card(
                "盈亏比",
                _fmt_float(metrics.profit_loss_ratio),
                _metric_color("profit_loss_ratio", metrics.profit_loss_ratio),
            ),
            _metric_card("年化换手", _fmt_float(metrics.turnover), "#1f77b4"),
            _metric_card("最大连亏天数", f"{metrics.max_consecutive_loss} 天", "#d62728"),
            _metric_card("贝塔", _fmt_float(metrics.beta), "#1f77b4"),
            _metric_card("阿尔法", _fmt_pct(metrics.alpha), _metric_color("alpha", metrics.alpha)),
        ]
    )

    # 4. 交易明细表
    trades_rows = ""
    for t in trades[-50:]:  # 最后 50 笔
        side_color = "#d62728" if t.side == "buy" else "#2ca02c"
        trade_date = pd.Timestamp(t.date).strftime("%Y-%m-%d")
        code = escape(str(t.code))
        trades_rows += f"""
        <tr>
            <td>{trade_date}</td>
            <td style="color: {side_color}; font-weight: bold;">{'买' if t.side == 'buy' else '卖'}</td>
            <td>{code}</td>
            <td style="text-align: right;">{t.shares:,}</td>
            <td style="text-align: right;">{t.price:.2f}</td>
            <td style="text-align: right;">{t.amount:,.0f}</td>
            <td style="text-align: right;">{t.total_cost:,.2f}</td>
        </tr>
        """

    # 5. 期末持仓
    last_snap = holdings[-1] if holdings else {}
    end_holdings_rows = ""
    end_holdings = []
    for k, v in last_snap.items():
        if k.startswith("shares_") and v and v > 0:
            code = k.replace("shares_", "")
            value_k = f"value_{code}"
            value = last_snap.get(value_k, 0)
            end_holdings.append((code, v, value))
    end_holdings.sort(key=lambda item: item[2], reverse=True)
    for code, shares, value in end_holdings[: max(top_n_holdings, 0)]:
        end_holdings_rows += f"""
            <tr>
                <td>{escape(str(code))}</td>
                <td style="text-align: right;">{shares:,.0f}</td>
                <td style="text-align: right;">{value:,.0f}</td>
            </tr>
            """

    # 6. 成交质量、公司行动与假设披露
    order_status = pd.Series(
        [getattr(order, "status", "unknown") for order in orders],
        dtype="object",
    ).value_counts()
    filled_orders = int(order_status.get("filled", 0))
    partial_orders = int(order_status.get("partial", 0))
    rejected_orders = int(order_status.get("rejected", 0))
    action_receivable = float(
        sum(float(getattr(action, "receivable_adjustment", 0.0)) for action in corporate_actions)
    )
    action_note = (
        "复权因子只能给出不可交易的应收权益近似，不能区分现金分红、送转、" "配股、派息日和红利税。"
        if corporate_actions
        else "本区间未记录因子推导的公司行动应收权益。"
    )
    assumptions_rows = "".join(
        "<tr>" f"<td>{escape(str(key))}</td>" f"<td>{escape(str(value))}</td>" "</tr>"
        for key, value in assumptions.items()
    )

    # 7. 完整 HTML
    s_d = pd.Timestamp(start_date).strftime("%Y-%m-%d") if start_date else "—"
    e_d = pd.Timestamp(end_date).strftime("%Y-%m-%d") if end_date else "—"
    initial_nav = float(nav.iloc[0]) if not nav.empty else float("nan")
    initial_nav_text = f"{initial_nav:,.0f}" if np.isfinite(initial_nav) else "—"

    html = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>回测报告 - {safe_strategy_name}</title>
    <script src="https://cdn.plot.ly/plotly-{plotly_js_version}.min.js"></script>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
               margin: 0; padding: 0; background: #f5f6fa; color: #2f3640; }}
        .header {{ background: linear-gradient(135deg, #1f77b4 0%, #4a90e2 100%);
                   color: white; padding: 24px 32px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .header h1 {{ margin: 0 0 8px 0; font-size: 24px; font-weight: 600; }}
        .header .meta {{ font-size: 14px; opacity: 0.9; }}
        .container {{ max-width: 1400px; margin: 0 auto; padding: 24px 32px; }}
        .section {{ background: white; border-radius: 8px; padding: 20px 24px;
                    margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
        .section h2 {{ margin: 0 0 16px 0; font-size: 18px; color: #2f3640;
                       border-bottom: 2px solid #1f77b4; padding-bottom: 8px; }}
        .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
                        gap: 12px; }}
        .metric-card {{ padding: 12px 16px; background: #fafbfc; border-radius: 6px;
                        transition: transform 0.2s; }}
        .metric-card:hover {{ transform: translateY(-2px); box-shadow: 0 4px 8px rgba(0,0,0,0.08); }}
        .metric-label {{ font-size: 12px; color: #7f7f7f; margin-bottom: 4px; }}
        .metric-value {{ font-size: 20px; font-weight: 700; }}
        .metric-sub {{ font-size: 11px; color: #95a5a6; margin-top: 4px; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
        th {{ background: #f5f6fa; text-align: left; padding: 8px 12px;
              border-bottom: 1px solid #dcdde1; font-weight: 600; color: #2f3640; }}
        td {{ padding: 8px 12px; border-bottom: 1px solid #ecf0f1; }}
        tr:hover {{ background: #fafbfc; }}
        .chart-row {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
        .chart-row-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
        @media (max-width: 900px) {{ .chart-row-2 {{ grid-template-columns: 1fr; }} }}
        .summary-bar {{ display: flex; gap: 24px; padding: 12px 16px; background: #ecf0f1;
                        border-radius: 6px; font-size: 14px; }}
        .summary-bar .item {{ color: #7f7f7f; }}
        .summary-bar .item b {{ color: #2f3640; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>📊 {safe_strategy_name} 回测报告</h1>
        <div class="meta">区间：{s_d} ~ {e_d}  ·  初始净值：{initial_nav_text}  ·  报告生成：{datetime.now(UTC).astimezone().strftime('%Y-%m-%d %H:%M:%S')}</div>
    </div>

    <div class="container">
        <!-- 关键指标卡 -->
        <div class="section">
            <h2>📈 关键指标</h2>
            <div class="metric-grid">
                {cards}
            </div>
        </div>

        <div class="section">
            <h2>🔎 回测口径与成交质量</h2>
            <div class="summary-bar">
                <div class="item">订单成交 <b>{filled_orders}</b></div>
                <div class="item">部分成交 <b>{partial_orders}</b></div>
                <div class="item">拒单 <b>{rejected_orders}</b></div>
                <div class="item">公司行动应收权益 <b>{action_receivable:,.2f}</b></div>
            </div>
            <p style="font-size: 12px; color: #7f7f7f;">{escape(action_note)}</p>
            <table>
                <thead><tr><th>假设</th><th>取值</th></tr></thead>
                <tbody>{assumptions_rows or '<tr><td colspan="2">未提供额外假设</td></tr>'}</tbody>
            </table>
        </div>

        <!-- 收益曲线 -->
        <div class="section">
            <h2>💰 收益曲线</h2>
            {fig_equity}
        </div>

        <!-- 回撤 -->
        <div class="section">
            <h2>📉 回撤分析</h2>
            {fig_dd}
        </div>

        <!-- 月度热力图 + 日收益分布 -->
        <div class="section">
            <h2>🗓️ 收益分布</h2>
            <div class="chart-row-2">
                <div>{fig_heatmap}</div>
                <div>{fig_ret_hist}</div>
            </div>
        </div>

        <!-- 行业与现金暴露 -->
        <div class="section">
            <h2>🏭 行业与现金暴露</h2>
            <p style="font-size: 12px; color: #7f7f7f;">{escape(industry_disclosure)}</p>
            {f'<div class="chart-row-2"><div>{fig_industry_pie}</div><div>{fig_industry_stack}</div></div>' if fig_industry_pie and fig_industry_stack else ''}
        </div>

        <!-- 期末持仓 + 交易明细 -->
        <div class="section">
            <h2>💼 期末持仓</h2>
            <table>
                <thead><tr><th>代码</th><th style="text-align: right;">股数</th><th style="text-align: right;">市值</th></tr></thead>
                <tbody>{end_holdings_rows or '<tr><td colspan="3" style="text-align: center;">无持仓</td></tr>'}</tbody>
            </table>
        </div>

        <div class="section">
            <h2>📜 最近 50 笔交易</h2>
            <table>
                <thead><tr>
                    <th>日期</th><th>方向</th><th>代码</th>
                    <th style="text-align: right;">股数</th>
                    <th style="text-align: right;">价格</th>
                    <th style="text-align: right;">金额</th>
                    <th style="text-align: right;">费用</th>
                </tr></thead>
                <tbody>{trades_rows or '<tr><td colspan="7" style="text-align: center;">无交易</td></tr>'}</tbody>
            </table>
        </div>

        <div class="section" style="text-align: center; color: #95a5a6; font-size: 12px;">
            QuantFactory · 本报告基于历史数据回测，不构成投资建议
        </div>
    </div>
</body>
</html>
"""
    return html


def save_report(
    html_content: str,
    output_path: str | Path,
) -> Path:
    """保存 HTML 报告。"""
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(html_content, encoding="utf-8")
    return p
