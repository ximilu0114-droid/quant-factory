"""风格归因（简化的 Brinson）。

由于我们没拉指数成分股作为基准，这里做"持仓行业暴露"分析：
- 每日组合中各行业的市值占比
- 行业平均收益 vs 组合总收益（粗略归因）

也提供 Brinson 三因子分解（在提供基准时使用）。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _load_industry_map() -> dict[str, str]:
    """加载 {ts_code: industry} 映射。"""
    from src.utils.paths import RAW_DIR
    p = RAW_DIR / "stock_basic" / "all.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p)
    return dict(zip(df["ts_code"], df["industry"]))


def compute_industry_exposure(
    holdings: list[dict],
    nav: pd.Series,
) -> pd.DataFrame:
    """每日行业暴露（市值占比）的时间序列。

    Args:
        holdings: 每日持仓快照 list[dict]（每条含 date, cash, nav, shares_<code>, value_<code>）
        nav: 净值序列

    Returns:
        DataFrame，行=日期，列=行业，值=市值占比
    """
    ind_map = _load_industry_map()

    rows = []
    for snap in holdings:
        date = snap.get("date")
        if isinstance(date, str):
            date = pd.Timestamp(date)
        if not isinstance(date, pd.Timestamp):
            continue
        row = {"date": date}
        for k, v in snap.items():
            if k.startswith("value_") and v and v > 0:
                code = k.replace("value_", "")
                ind = ind_map.get(code, "未知")
                row[ind] = row.get(ind, 0) + v
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index("date").sort_index()
    # 占比
    total = df.sum(axis=1)
    pct = df.div(total, axis=0).fillna(0)
    return pct


def compute_industry_contribution(
    holdings: list[dict],
    nav: pd.Series,
) -> pd.DataFrame:
    """行业对总收益的贡献（按行业平均收益贡献）。

    简化版：每只股票的平均日收益 × 持仓权重 → 加总到行业
    """
    ind_map = _load_industry_map()

    rows = []
    for snap in holdings:
        date = snap.get("date")
        if isinstance(date, str):
            date = pd.Timestamp(date)
        if not isinstance(date, pd.Timestamp):
            continue
        row = {"date": date}
        for k, v in snap.items():
            if k.startswith("value_") and v and v > 0:
                code = k.replace("value_", "")
                ind = ind_map.get(code, "未知")
                row[ind] = row.get(ind, 0) + v
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index("date").sort_index()
    return df  # 绝对值，可用于画行业贡献堆叠图


def brinson_decomposition(
    port_weights: pd.DataFrame,  # 行业权重，行=日期，列=行业
    bench_weights: pd.DataFrame,  # 基准行业权重
    port_returns: pd.DataFrame,  # 行业收益（组合内），行=日期，列=行业
    bench_returns: pd.DataFrame,  # 行业收益（基准内）
) -> pd.DataFrame:
    """Brinson 三因子分解（行业配置 + 个股选择 + 交互）。

    Args:
        port_weights: 组合行业权重
        bench_weights: 基准行业权重
        port_returns: 组合内各行业收益
        bench_returns: 基准内各行业收益

    Returns:
        DataFrame，行=日期，列=['allocation', 'selection', 'interaction', 'total']
    """
    # 对齐列
    cols = sorted(set(port_weights.columns) & set(bench_weights.columns))
    pw = port_weights[cols].fillna(0)
    bw = bench_weights[cols].fillna(0)
    pr = port_returns[cols].fillna(0)
    br = bench_returns[cols].fillna(0)

    # 对齐日期
    common_idx = pw.index.intersection(bw.index).intersection(pr.index).intersection(br.index)
    pw, bw, pr, br = pw.loc[common_idx], bw.loc[common_idx], pr.loc[common_idx], br.loc[common_idx]

    allocation = ((pw - bw) * br).sum(axis=1)
    selection = (bw * (pr - br)).sum(axis=1)
    interaction = ((pw - bw) * (pr - br)).sum(axis=1)
    total = allocation + selection + interaction

    return pd.DataFrame({
        "allocation": allocation,
        "selection": selection,
        "interaction": interaction,
        "total": total,
    })
