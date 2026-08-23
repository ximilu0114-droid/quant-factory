"""Plotly 图表封装（本地量化研究报告风格）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# 本地量化研究报告色板
COLORS = {
    "primary": "#1f77b4",  # 蓝
    "danger": "#d62728",  # 红
    "success": "#2ca02c",  # 绿
    "warning": "#ff7f0e",  # 橙
    "purple": "#9467bd",
    "gray": "#7f7f7f",
}


def equity_curve(nav: pd.Series, benchmark: pd.Series | None = None) -> str:
    """收益曲线（净值曲线）。"""
    if nav.empty:
        return "<div>无数据</div>"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=nav.index,
            y=nav.values,
            mode="lines",
            name="策略",
            line={"color": COLORS["primary"], "width": 2},
            hovertemplate="%{x|%Y-%m-%d}<br>净值: %{y:.4f}<extra></extra>",
        )
    )
    if benchmark is not None:
        benchmark = (
            pd.to_numeric(benchmark, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        )
    if benchmark is not None and not benchmark.empty and benchmark.iloc[0] != 0:
        # 标准化基准到策略起点
        bench_norm = benchmark / benchmark.iloc[0] * nav.iloc[0]
        fig.add_trace(
            go.Scatter(
                x=bench_norm.index,
                y=bench_norm.values,
                mode="lines",
                name="基准",
                line={"color": COLORS["gray"], "width": 1.5, "dash": "dash"},
            )
        )
    fig.update_layout(
        title="收益曲线",
        height=400,
        xaxis_title="日期",
        yaxis_title="净值",
        hovermode="x unified",
        template="plotly_white",
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def drawdown_curve(drawdown: pd.Series) -> str:
    """回撤曲线。"""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown.values * 100,
            mode="lines",
            name="回撤",
            fill="tozeroy",
            line={"color": COLORS["danger"], "width": 1.5},
            hovertemplate="%{x|%Y-%m-%d}<br>回撤: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="回撤曲线",
        height=300,
        xaxis_title="日期",
        yaxis_title="回撤 (%)",
        hovermode="x unified",
        template="plotly_white",
        yaxis={"tickformat": ".1f"},
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def monthly_heatmap(monthly_ret: pd.DataFrame) -> str:
    """月度收益热力图（行=年，列=月）。"""
    if monthly_ret.empty:
        return "<div>无数据</div>"

    # Series.map 在 pandas 2.0 即可用，避免依赖 2.1 才加入的 DataFrame.map。
    text_anno = monthly_ret.apply(
        lambda column: column.map(lambda value: "" if pd.isna(value) else f"{value * 100:.1f}")
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=monthly_ret.values,
            x=[f"{m}月" for m in monthly_ret.columns],
            y=[str(y) for y in monthly_ret.index],
            text=text_anno,
            texttemplate="%{text}",
            textfont={"size": 11},
            colorscale=[[0, "#d62728"], [0.5, "#ffffff"], [1, "#2ca02c"]],
            zmid=0,
            colorbar={"title": "月收益", "tickformat": ".0%"},
            hovertemplate="%{y}年 %{x}<br>收益: %{z:.2%}<extra></extra>",
        )
    )
    fig.update_layout(
        title="月度收益热力图",
        height=200 + len(monthly_ret) * 50,
        template="plotly_white",
        yaxis={"autorange": "reversed"},
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def industry_exposure_stacked(industry_pct: pd.DataFrame) -> str:
    """行业与现金暴露堆叠面积图。"""
    if industry_pct.empty:
        return "<div>无数据</div>"
    fig = go.Figure()
    palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
        "#aec7e8",
        "#ffbb78",
        "#98df8a",
        "#ff9896",
        "#c5b0d5",
    ]
    for i, col in enumerate(industry_pct.columns):
        fig.add_trace(
            go.Scatter(
                x=industry_pct.index,
                y=industry_pct[col] * 100,
                mode="lines",
                name=col,
                stackgroup="one",
                line={"color": palette[i % len(palette)], "width": 0.5},
                hovertemplate="%{x|%Y-%m-%d}<br>" + col + ": %{y:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(
        title="行业与现金暴露",
        height=350,
        xaxis_title="日期",
        yaxis_title="占比 (%)",
        hovermode="x unified",
        template="plotly_white",
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def aggregate_industry_pie_categories(
    industry_pct_avg: pd.Series,
) -> pd.Series:
    """将超过 10 个的行业压缩为前 9 个加“其他”，同时保持总暴露不变。"""
    values = pd.to_numeric(industry_pct_avg, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    values = values[values > 0]
    if values.empty:
        return values

    # 合并重复标签，避免同名扇区被 Plotly 分开显示。
    values = (
        values.groupby(level=0, sort=False)
        .sum()
        .sort_values(
            ascending=False,
            kind="stable",
        )
    )
    if len(values) <= 10:
        return values

    # 已有的“其他”也归入尾部，不占用前 9 个具名行业名额。
    existing_other = float(values.get("其他", 0.0))
    named = values.drop(labels="其他", errors="ignore")
    top = named.iloc[:9].copy()
    tail_total = float(named.iloc[9:].sum()) + existing_other
    top.loc["其他"] = tail_total
    return top


def industry_pie(industry_pct_avg: pd.Series) -> str:
    """平均行业与现金分布饼图。"""
    pie_data = aggregate_industry_pie_categories(industry_pct_avg)
    if pie_data.empty:
        return "<div>无数据</div>"
    palette = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
        "#17becf",
    ]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=pie_data.index,
                values=pie_data.values * 100,
                marker={"colors": palette[: len(pie_data)]},
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(
        title="平均行业与现金分布",
        height=400,
        template="plotly_white",
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def daily_returns_hist(daily_ret: pd.Series) -> str:
    """日收益分布直方图。"""
    if daily_ret.empty:
        return "<div>无数据</div>"
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=daily_ret.values * 100,
            nbinsx=50,
            marker_color=COLORS["primary"],
            opacity=0.7,
        )
    )
    fig.update_layout(
        title="日收益分布",
        height=300,
        xaxis_title="日收益 (%)",
        yaxis_title="频次",
        template="plotly_white",
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def kline_chart(df: pd.DataFrame, code: str, name: str = "") -> str:
    """K 线图（前复权）。"""
    if df.empty:
        return "<div>无数据</div>"
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=df.index,
                open=df["$open"],
                high=df["$high"],
                low=df["$low"],
                close=df["$close"],
                name=code,
            )
        ]
    )
    title = f"K线 {code}" + (f" {name}" if name else "")
    fig.update_layout(
        title=title,
        height=400,
        xaxis_rangeslider_visible=False,
        template="plotly_white",
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)
