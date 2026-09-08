"""P5.7 一站式编排器。

把 6 道防线（P5.1-P5.6）按需跑一遍，输出综合过拟合风险评分。

执行顺序：
1. P5.1 三段切分 → 取 test 段夏普
2. P5.2 walk-forward → robustness_score
3. P5.3 CPCV → mean_sharpe, ci_low
4. P5.4 Holm（单策略用 sharpe_significance p 当 raw p；多策略时才用家族检验）
5. P5.5 容量 → recommended_aum
6. P5.6 参数平原 → plateau_ratio（可选，需要 ParamSpec）
7. 综合评分

使用：
    from src.anti_overfit.orchestrator import run_full_anti_overfit
    report = await run_full_anti_overfit(
        strategy_factory=...,
        strategy_name="double_ma",
        base_params={"fast": 5, "slow": 20},
        pool=["000001.SZ", ...],
        start="2023-01-02", end="2025-12-31",
    )
"""

from __future__ import annotations

import asyncio
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from src.anti_overfit.capacity import (
    CapacityEstimate,
    PoolLiquidity,
    estimate_capacity,
)
from src.anti_overfit.composite import compute_overfit_risk
from src.anti_overfit.cpcv import CPCVDisabledError
from src.anti_overfit.credibility import EXPERIMENTAL, is_promotable
from src.anti_overfit.robustness import ParamSpec, parameter_plateau
from src.anti_overfit.splitter import (
    split_three_way,
    walk_forward_windows,
)
from src.anti_overfit.stats_test import (
    sharpe_significance,
)
from src.anti_overfit.walk_forward import (
    WalkForwardResult,
    _run_backtest_sync,
    evaluate_walk_forward,
)
from src.backtest.costs import CostConfig
from src.data_access import DevDataSession
from src.data_layer.index_universe import PointInTimeIndexUniverse


@dataclass
class OrchestratorReport:
    """一站式反过拟合报告。"""

    strategy_name: str
    base_params: dict[str, Any]
    pool: list[str]
    start: str
    end: str

    # 各防线结果（None = 未跑）
    p51_test_sharpe: float | None = None
    p52_robustness: float | None = None
    p52_n_windows: int = 0
    p53_cpcv_mean: float | None = None
    p53_cpcv_ci_low: float | None = None
    p53_cpcv_p_value: float | None = None
    p54_holm_p_adjusted: float | None = None
    p55_recommended_aum: float | None = None
    p55_risk_level: str = ""
    p56_plateau_ratio: float | None = None
    p56_rating: str = ""

    # 综合
    risk_score: float | None = None
    risk_level: str = ""
    risk_notes: list[str] = field(default_factory=list)

    # 新增（PLAN §10 P1）：可信度标签 + 晋级开关
    credibility: str = EXPERIMENTAL
    promotion_allowed: bool = False

    # 时间
    started_at: str = ""
    finished_at: str = ""

    def to_dict(self) -> dict:
        return {
            "strategy_name": self.strategy_name,
            "base_params": self.base_params,
            "pool": list(self.pool),
            "start": self.start,
            "end": self.end,
            "p51_test_sharpe": self.p51_test_sharpe,
            "p52_robustness": self.p52_robustness,
            "p52_n_windows": self.p52_n_windows,
            "p53_cpcv_mean": self.p53_cpcv_mean,
            "p53_cpcv_ci_low": self.p53_cpcv_ci_low,
            "p53_cpcv_p_value": self.p53_cpcv_p_value,
            "p54_holm_p_adjusted": self.p54_holm_p_adjusted,
            "p55_recommended_aum": self.p55_recommended_aum,
            "p55_risk_level": self.p55_risk_level,
            "p56_plateau_ratio": self.p56_plateau_ratio,
            "p56_rating": self.p56_rating,
            "risk_score": self.risk_score,
            "risk_level": self.risk_level,
            "risk_notes": list(self.risk_notes),
            "credibility": self.credibility,
            "promotion_allowed": self.promotion_allowed,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    def can_promote(self) -> bool:
        """是否允许晋级。PLAN §10 P1：当前必返回 False。"""
        return is_promotable(self)


async def _run_p51_test_segment(
    strategy_factory: Callable[..., Any],
    base_params: dict[str, Any],
    pool: list[str],
    start: str,
    end: str,
    cost_cfg: CostConfig,
    data_session: DevDataSession | None,
    point_in_time_universe: PointInTimeIndexUniverse | None,
    n_days_proxy: int = 500,
) -> float:
    """P5.1: 跑三段切分，返回 test 段夏普。

    用 ``split_three_way`` 切（默认 50/20/30），然后只跑 test 段。
    """
    # 构造一个简单 nav 序列（占位）用于 split_three_way
    idx = pd.bdate_range(start=start, end=end)
    placeholder = pd.Series(np.ones(len(idx)), index=idx)
    split = split_three_way(placeholder, train_ratio=0.5, valid_ratio=0.2)
    test_range = split.test
    # 跑 test 段
    strat = strategy_factory(**base_params)
    metrics = await asyncio.to_thread(
        _run_backtest_sync,
        strat,
        list(pool),
        test_range.start.strftime("%Y-%m-%d"),
        test_range.end.strftime("%Y-%m-%d"),
        cost_cfg,
        data_session=data_session,
        point_in_time_universe=point_in_time_universe,
    )
    return float(metrics.get("sharpe", float("nan")))


async def _run_p52_walk_forward(
    strategy_factory: Callable[..., Any],
    strategy_name: str,
    base_params: dict[str, Any],
    pool: list[str],
    start: str,
    end: str,
    cost_cfg: CostConfig,
    data_session: DevDataSession | None,
    point_in_time_universe: PointInTimeIndexUniverse | None,
    n_windows: int = 3,
) -> WalkForwardResult:
    """P5.2: walk-forward 评估。"""
    idx = pd.bdate_range(start=start, end=end)
    placeholder = pd.Series(np.ones(len(idx)), index=idx)
    windows = walk_forward_windows(placeholder, n_windows=n_windows, train_ratio=0.6)
    return await evaluate_walk_forward(
        strategy_factory=strategy_factory,
        strategy_name=strategy_name,
        params=base_params,
        pool=list(pool),
        windows=windows,
        cost_cfg=cost_cfg,
        data_session=data_session,
        point_in_time_universe=point_in_time_universe,
    )


async def _run_p53_cpcv(
    strategy_factory: Callable[..., Any],
    strategy_name: str,
    base_params: dict[str, Any],
    pool: list[str],
    start: str,
    end: str,
    cost_cfg: CostConfig,
    data_session: DevDataSession | None,
    point_in_time_universe: PointInTimeIndexUniverse | None,
    n_blocks: int = 5,
    k_test: int = 2,
) -> tuple[float, float, float]:
    """P5.3 remains unavailable while discontinuous masks cannot be represented."""
    del (
        strategy_factory,
        strategy_name,
        base_params,
        pool,
        start,
        end,
        cost_cfg,
        data_session,
        point_in_time_universe,
        n_blocks,
        k_test,
    )
    raise CPCVDisabledError("P5.3 CPCV 已禁用：旧实现无法安全表示不连续交易日 mask")


def _run_p54_holm_single(
    strategy_name: str,
    sharpe: float,
    n_obs: int,
) -> float:
    """P5.4 单策略用 sharpe_significance 的 p_value。

    （多策略时才用家族 Holm 校正）
    """
    _, p = sharpe_significance(sharpe, n_obs)
    return float(p)


def _run_p55_capacity(
    strategy_name: str,
    pool_liquidity: Sequence[PoolLiquidity],
    daily_turnover: float,
    annual_volatility: float,
    sharpe: float,
) -> CapacityEstimate:
    """P5.5 容量估计。"""
    return estimate_capacity(
        strategy_name=strategy_name,
        pool_liquidity=pool_liquidity,
        daily_turnover=daily_turnover,
        annual_volatility=annual_volatility,
        sharpe=sharpe,
    )


async def _run_p56_plateau(
    strategy_factory: Callable[..., Any],
    strategy_name: str,
    base_params: dict[str, Any],
    specs: Sequence[ParamSpec],
    pool: list[str],
    start: str,
    end: str,
    cost_cfg: CostConfig,
    data_session: DevDataSession | None,
    point_in_time_universe: PointInTimeIndexUniverse | None,
    n_samples: int = 30,
) -> float:
    """P5.6 参数平原。"""
    result = await parameter_plateau(
        strategy_factory=strategy_factory,
        strategy_name=strategy_name,
        base_params=dict(base_params),
        specs=list(specs),
        pool=list(pool),
        start=start,
        end=end,
        cost_cfg=cost_cfg,
        data_session=data_session,
        point_in_time_universe=point_in_time_universe,
        n_samples=n_samples,
    )
    return result.plateau_ratio


async def run_full_anti_overfit(
    *,
    strategy_factory: Callable[..., Any],
    strategy_name: str,
    base_params: dict[str, Any],
    pool: list[str],
    start: str,
    end: str,
    pool_liquidity: Sequence[PoolLiquidity] | None = None,
    daily_turnover: float = 0.1,
    annual_volatility: float = 0.2,
    base_sharpe_hint: float | None = None,
    specs: Sequence[ParamSpec] | None = None,
    cost_cfg: CostConfig | None = None,
    data_session: DevDataSession | None = None,
    point_in_time_universe: PointInTimeIndexUniverse | None = None,
    skip_p53: bool = False,
    skip_p55: bool = False,
    skip_p56: bool = False,
    n_windows: int = 3,
    n_cpcv_blocks: int = 5,
    n_cpcv_k: int = 2,
    n_plateau_samples: int = 30,
    on_progress: Callable[[str, dict], None] | None = None,
) -> OrchestratorReport:
    """一站式反过拟合评估。

    Args:
        strategy_factory: 接收 kwargs=params 返回 strategy 实例
        strategy_name: 策略名
        base_params: 基础参数
        pool: 股票池
        start, end: 区间
        pool_liquidity: P5.5 容量估计用的股票池流动性信息（None = 跳过 P5.5）
        daily_turnover: P5.5 用的日换手率
        annual_volatility: P5.5 用的年化波动率
        base_sharpe_hint: P5.4 / P5.5 用的 sharpe 提示（None = 从 P5.2 推算）
        specs: P5.6 参数扰动规格（None = 跳过 P5.6）
        cost_cfg: 成本配置
        data_session: 由调用方授权并覆盖整个 P5 物理读取窗口的 DEV 会话
        skip_p53, skip_p55, skip_p56: 显式跳过某些防线（用于 quick 模式）
        n_windows: P5.2 walk-forward 窗口数
        n_cpcv_blocks, n_cpcv_k: P5.3 CPCV 参数
        n_plateau_samples: P5.6 样本数
        on_progress: 进度回调 (phase, info)
    """
    if isinstance(data_session, DevDataSession):
        data_session.assert_strategy_execution_allowed()
    cost_cfg = cost_cfg or CostConfig()
    started_at = datetime.now(UTC).isoformat()
    report = OrchestratorReport(
        strategy_name=strategy_name,
        base_params=dict(base_params),
        pool=list(pool),
        start=start,
        end=end,
        started_at=started_at,
    )

    def _emit(phase: str, **info) -> None:
        if on_progress:
            try:
                on_progress(phase, info)
            except Exception:  # noqa: BLE001, S110 - progress callback is isolated
                pass

    # P5.1
    _emit("p51", status="running")
    try:
        sharpe_test = await _run_p51_test_segment(
            strategy_factory,
            base_params,
            pool,
            start,
            end,
            cost_cfg,
            data_session,
            point_in_time_universe,
        )
        report.p51_test_sharpe = sharpe_test
        _emit("p51", status="done", sharpe=sharpe_test)
    except Exception as exc:  # noqa: BLE001
        _emit("p51", status="error", error=str(exc))

    # P5.2
    _emit("p52", status="running")
    try:
        wf = await _run_p52_walk_forward(
            strategy_factory,
            strategy_name,
            base_params,
            pool,
            start,
            end,
            cost_cfg,
            data_session,
            point_in_time_universe,
            n_windows=n_windows,
        )
        report.p52_robustness = wf.robustness_score
        report.p52_n_windows = len(wf.windows)
        _emit("p52", status="done", score=wf.robustness_score, n=len(wf.windows))
    except Exception as exc:  # noqa: BLE001
        _emit("p52", status="error", error=str(exc))

    # P5.3 CPCV
    if not skip_p53:
        reason = "CPCV_DISABLED_DISCONTINUOUS_MASK_UNSAFE"
        report.risk_notes.append(reason)
        _emit("p53", status="blocked", reason=reason)

    # 推算 base_sharpe_hint
    if base_sharpe_hint is None:
        # 用 P5.2 walk-forward 的 test 平均，或者 P5.1 test
        candidates = []
        if report.p51_test_sharpe is not None and math.isfinite(report.p51_test_sharpe):
            candidates.append(report.p51_test_sharpe)
        if report.p53_cpcv_mean is not None and math.isfinite(report.p53_cpcv_mean):
            candidates.append(report.p53_cpcv_mean)
        if candidates:
            base_sharpe_hint = statistics.mean(candidates)
        else:
            base_sharpe_hint = 0.0

    # P5.4 单策略
    n_obs = max(int((pd.Timestamp(end) - pd.Timestamp(start)).days), 1)
    report.p54_holm_p_adjusted = _run_p54_holm_single(
        strategy_name,
        base_sharpe_hint,
        n_obs,
    )
    _emit("p54", status="done", p_adjusted=report.p54_holm_p_adjusted)

    # P5.5
    if not skip_p55 and pool_liquidity is not None:
        _emit("p55", status="running")
        try:
            cap = _run_p55_capacity(
                strategy_name,
                pool_liquidity,
                daily_turnover,
                annual_volatility,
                base_sharpe_hint,
            )
            report.p55_recommended_aum = cap.recommended_aum
            report.p55_risk_level = cap.risk_level
            _emit("p55", status="done", aum=cap.recommended_aum, level=cap.risk_level)
        except Exception as exc:  # noqa: BLE001
            _emit("p55", status="error", error=str(exc))

    # P5.6
    if not skip_p56 and specs is not None:
        _emit("p56", status="running")
        try:
            ratio = await _run_p56_plateau(
                strategy_factory,
                strategy_name,
                base_params,
                specs,
                pool,
                start,
                end,
                cost_cfg,
                data_session,
                point_in_time_universe,
                n_samples=n_plateau_samples,
            )
            report.p56_plateau_ratio = ratio
            if ratio >= 0.7:
                report.p56_rating = "good"
            elif ratio >= 0.3:
                report.p56_rating = "fair"
            else:
                report.p56_rating = "poor"
            _emit("p56", status="done", ratio=ratio, rating=report.p56_rating)
        except Exception as exc:  # noqa: BLE001
            _emit("p56", status="error", error=str(exc))

    # 综合评分
    risk = compute_overfit_risk(
        strategy_name,
        p51_test_sharpe=report.p51_test_sharpe if report.p51_test_sharpe is not None else 0.0,
        p52_robustness=report.p52_robustness if report.p52_robustness is not None else 0.0,
        p53_cpcv_mean=report.p53_cpcv_mean if report.p53_cpcv_mean is not None else 0.0,
        p53_cpcv_ci_low=report.p53_cpcv_ci_low if report.p53_cpcv_ci_low is not None else 0.0,
        p54_holm_p_adjusted=(
            report.p54_holm_p_adjusted if report.p54_holm_p_adjusted is not None else 1.0
        ),
        p55_recommended_aum=(
            report.p55_recommended_aum if report.p55_recommended_aum is not None else 0.0
        ),
        p56_plateau_ratio=report.p56_plateau_ratio if report.p56_plateau_ratio is not None else 0.0,
    )
    structural_notes = list(report.risk_notes)
    if point_in_time_universe is not None:
        structural_notes.extend(getattr(point_in_time_universe, "research_blockers", ()))
    report.risk_score = risk.score
    report.risk_level = risk.risk_level
    report.risk_notes = structural_notes + risk.notes
    # 防御性兜底：万一上游改坏了 credibility，强制回到 EXPERIMENTAL。
    # PLAN §10 P1：无 owner-sealed campaign 的逐项证据时，P5 结果禁止晋级。
    report.credibility = EXPERIMENTAL
    report.promotion_allowed = is_promotable(report)
    report.finished_at = datetime.now(UTC).isoformat()
    _emit("done", score=risk.score, level=risk.risk_level)
    return report
