"""行业暴露与收益归因。

这里提供两类含义不同的数据：

- 行业暴露：行业市值（以及可选的现金）占组合净值的比例。
- 行业贡献：用前一快照持仓和相邻快照隐含价格计算的逐日收益贡献。

只有行业权重和行业收益齐全时，才使用 Brinson-Fachler 三因子分解。
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd

UNKNOWN_INDUSTRY = "未知"
CASH_LABEL = "现金"
RECEIVABLE_LABEL = "公司行动应收"
RESIDUAL_LABEL = "现金/交易/费用残差"


class AttributionReconciliationError(ValueError):
    """Attribution inputs cannot be reconciled to active return."""


@dataclass(frozen=True, slots=True)
class AttributionReconciliation:
    """Daily Brinson effects with an explicit active-return identity check."""

    effects: pd.DataFrame
    active_return: pd.Series
    residual: pd.Series
    max_abs_residual: float
    absolute_tolerance: float
    reconciliation_hash: str

    @property
    def passed(self) -> bool:
        return self.max_abs_residual <= self.absolute_tolerance

    def diagnostics(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.attribution-reconciliation.v1",
            "status": "PASS" if self.passed else "FAIL",
            "session_count": len(self.effects),
            "first_session": (
                self.effects.index[0].strftime("%Y-%m-%d") if len(self.effects) else None
            ),
            "last_session": (
                self.effects.index[-1].strftime("%Y-%m-%d") if len(self.effects) else None
            ),
            "max_abs_residual": self.max_abs_residual,
            "absolute_tolerance": self.absolute_tolerance,
            "reconciliation_hash": self.reconciliation_hash,
        }


def _as_date(value) -> pd.Timestamp | None:
    """把快照日期规范化到交易日。"""
    try:
        date = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(date):
        return None
    if date.tzinfo is not None:
        date = date.tz_localize(None)
    return date.normalize()


def _as_finite_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _normalise_nav(nav: pd.Series) -> pd.Series:
    """把净值索引规范化到日期，并保留同日最后一个有效值。"""
    if not isinstance(nav, pd.Series):
        raise TypeError("nav 必须是 pandas.Series")
    values: dict[pd.Timestamp, float] = {}
    for raw_date, raw_value in nav.items():
        date = _as_date(raw_date)
        value = _as_finite_float(raw_value)
        if date is not None and value is not None and value > 0:
            values[date] = value
    return pd.Series(values, dtype=float).sort_index()


def _normalise_snapshots(holdings: list[dict]) -> list[tuple[pd.Timestamp, dict]]:
    """规范化快照，并在同日重复时保留最后一条。"""
    by_date: dict[pd.Timestamp, dict] = {}
    for snap in holdings:
        if not isinstance(snap, dict):
            continue
        date = _as_date(snap.get("date"))
        if date is not None:
            by_date[date] = snap
    return sorted(by_date.items())


def _industry_for(code: str, industry_map: Mapping[str, str]) -> str:
    industry = industry_map.get(code, UNKNOWN_INDUSTRY)
    if industry is None or not str(industry).strip() or pd.isna(industry):
        return UNKNOWN_INDUSTRY
    return str(industry)


def _snapshot_nav(
    date: pd.Timestamp,
    snap: dict,
    nav_by_date: pd.Series,
) -> float | None:
    """优先使用传入的权威净值，缺失时回退到快照净值。"""
    if date in nav_by_date.index:
        return float(nav_by_date.loc[date])
    value = _as_finite_float(snap.get("nav"))
    return value if value is not None and value > 0 else None


def compute_industry_exposure(
    holdings: list[dict],
    nav: pd.Series,
    *,
    include_cash: bool = True,
    industry_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """计算每日行业净值暴露。

    每个行业使用 ``行业持仓市值 / 当日组合净值``，而不是除以股票持仓市值。
    因此在 ``include_cash=False`` 时，行合计会等于股票仓位而非被强制归一为
    100%；默认加入现金列后，可以直接看完整资产配置。

    Args:
        holdings: 每日持仓快照。每条可包含 ``date``、``cash``、``nav`` 和
            ``value_<code>`` 字段。
        nav: 权威组合净值序列；快照日期缺失时才回退到快照中的 ``nav``。
        include_cash: 是否包含现金暴露。
        industry_map: 可选的证券行业映射，主要用于显式指定分类或测试。
    """
    snapshots = _normalise_snapshots(holdings)
    if not snapshots:
        return pd.DataFrame()

    if industry_map is None:
        raise ValueError("industry_map 必须显式提供；禁止用当前静态行业倒灌历史")
    resolved_map = dict(industry_map)
    nav_by_date = _normalise_nav(nav)
    rows: list[dict] = []

    for date, snap in snapshots:
        denominator = _snapshot_nav(date, snap, nav_by_date)
        if denominator is None:
            continue

        row: dict[str, float | pd.Timestamp] = {"date": date}
        invested_value = 0.0
        for key, raw_value in snap.items():
            if not isinstance(key, str) or not key.startswith("value_"):
                continue
            value = _as_finite_float(raw_value)
            if value is None or value <= 0:
                continue
            code = key[len("value_") :]
            industry = _industry_for(code, resolved_map)
            row[industry] = float(row.get(industry, 0.0)) + value / denominator
            invested_value += value

        if include_cash:
            receivable = _as_finite_float(snap.get("corporate_action_receivable"))
            receivable = receivable if receivable is not None else 0.0
            cash = _as_finite_float(snap.get("cash"))
            if cash is None:
                cash = denominator - invested_value - receivable
            row[CASH_LABEL] = cash / denominator
            if "corporate_action_receivable" in snap or receivable != 0:
                row[RECEIVABLE_LABEL] = receivable / denominator
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows).set_index("date").sort_index().fillna(0.0)
    non_industry = {CASH_LABEL, RECEIVABLE_LABEL}
    ordered = sorted(column for column in result.columns if column not in non_industry)
    if CASH_LABEL in result.columns:
        ordered.append(CASH_LABEL)
    if RECEIVABLE_LABEL in result.columns:
        ordered.append(RECEIVABLE_LABEL)
    return result.reindex(columns=ordered)


def compute_industry_contribution(
    holdings: list[dict],
    nav: pd.Series,
    *,
    industry_map: Mapping[str, str] | None = None,
    include_residual: bool = True,
) -> pd.DataFrame:
    """估算行业对每日组合收益率的贡献。

    对相邻快照都能得到价格的证券，行业贡献按下式计算：

    ``前一日股数 × (当日价格 - 前一日价格) / 前一日组合净值``

    这避免把调仓导致的持仓市值变化误当成投资收益。仅凭持仓快照无法精确拆出
    当日新买入仓位的日内损益、卖出价、费用和公司行为；默认把组合实际收益率
    与可解释行业贡献之间的差放到 ``现金/交易/费用残差``，使每行可与组合收益
    对账。首个快照没有可比较区间，因此不返回首日。
    """
    snapshots = _normalise_snapshots(holdings)
    if len(snapshots) < 2:
        return pd.DataFrame()

    if industry_map is None:
        raise ValueError("industry_map 必须显式提供；禁止用当前静态行业倒灌历史")
    resolved_map = dict(industry_map)
    nav_by_date = _normalise_nav(nav)
    codes: set[str] = set()
    for _, snap in snapshots:
        codes.update(
            key[len("shares_") :]
            for key in snap
            if isinstance(key, str) and key.startswith("shares_")
        )
        codes.update(
            key[len("value_") :]
            for key in snap
            if isinstance(key, str) and key.startswith("value_")
        )

    def shares_and_price(snap: dict, code: str) -> tuple[float | None, float | None]:
        shares = _as_finite_float(snap.get(f"shares_{code}"))
        value = _as_finite_float(snap.get(f"value_{code}"))
        if shares is None or shares <= 0 or value is None or value < 0:
            return shares, None
        return shares, value / shares

    rows: list[dict] = []
    for (previous_date, previous), (date, current) in pairwise(snapshots):
        previous_nav = _snapshot_nav(previous_date, previous, nav_by_date)
        current_nav = _snapshot_nav(date, current, nav_by_date)
        if previous_nav is None or current_nav is None:
            continue

        row: dict[str, float | pd.Timestamp] = {"date": date}
        explained = 0.0
        for code in codes:
            previous_shares, previous_price = shares_and_price(previous, code)
            _, current_price = shares_and_price(current, code)
            if (
                previous_shares is None
                or previous_shares <= 0
                or previous_price is None
                or current_price is None
            ):
                continue
            contribution = previous_shares * (current_price - previous_price) / previous_nav
            industry = _industry_for(code, resolved_map)
            row[industry] = float(row.get(industry, 0.0)) + contribution
            explained += contribution

        if include_residual:
            portfolio_return = current_nav / previous_nav - 1
            row[RESIDUAL_LABEL] = portfolio_return - explained
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    result = pd.DataFrame(rows).set_index("date").sort_index().fillna(0.0)

    if RESIDUAL_LABEL in result.columns and len(result) > 0:
        residual_abs = result[RESIDUAL_LABEL].abs()
        threshold = 0.50
        abnormal = residual_abs[residual_abs > threshold]
        if not abnormal.empty:
            preview = ", ".join(
                f"{date.strftime('%Y-%m-%d')}={value:.2%}"
                for date, value in abnormal.head(5).items()
            )
            warnings.warn(
                f"归因残差绝对值超过 {threshold:.0%} 的交易日: {preview}"
                "（可能因持仓快照缺价格、全仓换手等原因导致行业贡献无法解释）；"
                "请检查 holdings 快照中 shares_/value_ 字段的完整性",
                RuntimeWarning,
                stacklevel=2,
            )

    ordered = sorted(column for column in result.columns if column != RESIDUAL_LABEL)
    if RESIDUAL_LABEL in result.columns:
        ordered.append(RESIDUAL_LABEL)
    return result.reindex(columns=ordered)


def brinson_decomposition(
    port_weights: pd.DataFrame,
    bench_weights: pd.DataFrame,
    port_returns: pd.DataFrame,
    bench_returns: pd.DataFrame,
) -> pd.DataFrame:
    """执行逐日 Brinson-Fachler 三因子分解。

    行业集合取四个输入的并集，避免组合或基准独有行业被静默丢弃。配置效应使用
    行业基准收益相对当日基准总收益的差，选择和交互效应使用行业内收益差。
    """
    output_columns = ["allocation", "selection", "interaction", "total"]
    columns = list(
        dict.fromkeys(
            [
                *port_weights.columns,
                *bench_weights.columns,
                *port_returns.columns,
                *bench_returns.columns,
            ]
        )
    )
    common_index = (
        port_weights.index.intersection(bench_weights.index)
        .intersection(port_returns.index)
        .intersection(bench_returns.index)
        .sort_values()
    )
    if not columns or common_index.empty:
        return pd.DataFrame(index=common_index, columns=output_columns, dtype=float)

    def aligned(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.reindex(index=common_index, columns=columns).fillna(0.0).astype(float)

    pw = aligned(port_weights)
    bw = aligned(bench_weights)
    pr = aligned(port_returns)
    br = aligned(bench_returns)

    benchmark_total_return = (bw * br).sum(axis=1)
    allocation = ((pw - bw) * br.sub(benchmark_total_return, axis=0)).sum(axis=1)
    selection = (bw * (pr - br)).sum(axis=1)
    interaction = ((pw - bw) * (pr - br)).sum(axis=1)

    result = pd.DataFrame(
        {
            "allocation": allocation,
            "selection": selection,
            "interaction": interaction,
        }
    )
    result["total"] = result.sum(axis=1)
    return result


def reconcile_brinson_active_returns(
    port_weights: pd.DataFrame,
    bench_weights: pd.DataFrame,
    port_returns: pd.DataFrame,
    bench_returns: pd.DataFrame,
    *,
    absolute_tolerance: float,
) -> AttributionReconciliation:
    """Require daily Brinson effects to sum to independently computed active return."""
    if isinstance(absolute_tolerance, bool) or not isinstance(absolute_tolerance, (int, float)):
        raise AttributionReconciliationError("absolute_tolerance 必须显式提供")
    tolerance = float(absolute_tolerance)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise AttributionReconciliationError("absolute_tolerance 必须是有限非负数")
    frames = {
        "port_weights": port_weights,
        "bench_weights": bench_weights,
        "port_returns": port_returns,
        "bench_returns": bench_returns,
    }
    for name, frame in frames.items():
        if not isinstance(frame, pd.DataFrame):
            raise AttributionReconciliationError(f"{name} 必须是 DataFrame")
        if frame.empty:
            raise AttributionReconciliationError(f"{name} 不得为空")
        if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
            raise AttributionReconciliationError(f"{name} 日期必须唯一且递增")
        if frame.columns.has_duplicates:
            raise AttributionReconciliationError(f"{name} 行业列不得重复")
        values = frame.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise AttributionReconciliationError(f"{name} 含非有限值")
    expected_index = port_weights.index
    for name, frame in tuple(frames.items())[1:]:
        if not frame.index.equals(expected_index):
            raise AttributionReconciliationError(
                f"{name} 必须与 port_weights 使用完全相同的交易日历"
            )
    columns = sorted(set().union(*(frame.columns for frame in frames.values())))
    if not columns:
        raise AttributionReconciliationError("归因行业集不得为空")
    pw = port_weights.reindex(columns=columns, fill_value=0.0).astype(float)
    bw = bench_weights.reindex(columns=columns, fill_value=0.0).astype(float)
    pr = port_returns.reindex(columns=columns)
    br = bench_returns.reindex(columns=columns)
    if (pw < 0).any().any() or (bw < 0).any().any():
        raise AttributionReconciliationError("行业权重不得为负")
    for label, weights in (("port_weights", pw), ("bench_weights", bw)):
        sums = weights.sum(axis=1)
        bad = (sums - 1.0).abs() > tolerance
        if bad.any():
            first = sums.index[int(np.flatnonzero(bad.to_numpy())[0])]
            raise AttributionReconciliationError(
                f"{label} 行权重和不为 1: {pd.Timestamp(first).date()}={sums.loc[first]}"
            )
    for label, weights, returns in (
        ("port_returns", pw, pr),
        ("bench_returns", bw, br),
    ):
        missing_required = returns.isna() & (weights > tolerance)
        if missing_required.any().any():
            raise AttributionReconciliationError(f"{label} 缺少有正权重的行业收益")
    pr = pr.fillna(0.0).astype(float)
    br = br.fillna(0.0).astype(float)
    effects = brinson_decomposition(pw, bw, pr, br)
    portfolio_total = (pw * pr).sum(axis=1)
    benchmark_total = (bw * br).sum(axis=1)
    active = portfolio_total - benchmark_total
    residual = effects["total"] - active
    max_abs = float(residual.abs().max())
    payload = {
        "dates": [pd.Timestamp(item).isoformat() for item in expected_index],
        "columns": columns,
        "port_weights": pw.to_numpy(dtype=float).tolist(),
        "bench_weights": bw.to_numpy(dtype=float).tolist(),
        "port_returns": pr.to_numpy(dtype=float).tolist(),
        "bench_returns": br.to_numpy(dtype=float).tolist(),
        "effects": effects.to_numpy(dtype=float).tolist(),
        "active_return": active.to_numpy(dtype=float).tolist(),
        "residual": residual.to_numpy(dtype=float).tolist(),
        "absolute_tolerance": tolerance,
    }
    reconciliation_hash = hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    result = AttributionReconciliation(
        effects=effects,
        active_return=active,
        residual=residual,
        max_abs_residual=max_abs,
        absolute_tolerance=tolerance,
        reconciliation_hash=reconciliation_hash,
    )
    if not result.passed:
        raise AttributionReconciliationError(
            "归因分项未在显式容差内汇总到主动收益: "
            f"max_abs_residual={max_abs}, tolerance={tolerance}"
        )
    return result
