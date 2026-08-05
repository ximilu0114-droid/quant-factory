"""P5.4 Holm-Bonferroni 多重假设检验。

场景：当 AI 一次生成 10 个策略时，需要判断"哪些策略的 OOS 表现显著超过 0"。
如果对每个策略单独做 t 检验，家族错误率（family-wise error rate）膨胀。
Holm-Bonferroni 是 FWER 控制方法，按 p-value 排序后逐步调整。

算法（Holm 1979）：
1. 计算每个假设的 p-value（单边 t 检验: H0: sharpe <= 0）
2. 把 p-value 升序排序，记 p_(1) <= p_(2) <= ... <= p_(m)
3. 调整后 p_(i) = max(p_(i), min(p_(j) * (m - j) for j <= i))
   （同时取不超过 1）
4. 任一调整后 p_(i) < alpha → 第 i 个假设拒绝 H0

注意：
- 本模块**不假设输入来自 walk-forward / CPCV**——它接收任意 list of sharpes + n_obs
  （每个策略的样本数），做统计推断。
- 对于 sharpe 估计的标准误差，本模块用经典 SE = 1/sqrt(n) 近似
  （Lo, 2002; Bailey & López de Prado, 2014）。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np


def sharpe_standard_error(sharpe: float, n_obs: int) -> float:
    """Lo (2002) 公式: SE(sr) = sqrt((1 + sr^2/2 - sr*skew) / (n-1))。

    简化为 ``1 / sqrt(n - 1)``（正态分布假设、skew=0）。
    """
    if n_obs < 2:
        return float("nan")
    return 1.0 / math.sqrt(n_obs - 1)


def one_sided_t_pvalue(t: float) -> float:
    """H1: t > 0 的单边 p-value，用正态近似（n 大时 OK）。

    Returns:
        p-value ∈ (0, 1)
    """
    from math import erf, sqrt
    if math.isnan(t):
        return float("nan")
    return 0.5 * (1 - erf(t / sqrt(2)))


def sharpe_significance(sharpe: float, n_obs: int) -> tuple[float, float]:
    """对单个策略做 H0: sharpe <= 0 的检验。

    Returns:
        (t_stat, p_value_one_sided)
    """
    se = sharpe_standard_error(sharpe, n_obs)
    if not math.isfinite(se) or se == 0:
        return float("nan"), float("nan")
    t = sharpe / se
    return t, one_sided_t_pvalue(t)


@dataclass
class StrategyTest:
    """单策略的显著性检验结果。"""
    strategy_name: str
    sharpe: float
    n_obs: int
    se: float
    t_stat: float
    p_value_raw: float  # 校正前
    p_value_adjusted: float  # Holm 校正后
    rank: int  # 1-based 排序名次
    rejected: bool  # 校正后 p < alpha → 拒绝 H0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HolmResult:
    """完整 Holm-Bonferroni 家族检验结果。"""
    alpha: float
    m: int  # 家族内假设数
    n_rejected: int
    tests: list[StrategyTest]

    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "m": self.m,
            "n_rejected": self.n_rejected,
            "tests": [t.to_dict() for t in self.tests],
        }


def holm_bonferroni(
    strategy_sharpes: list[tuple[str, float, int]],
    alpha: float = 0.05,
) -> HolmResult:
    """对一组策略做 Holm-Bonferroni 多重假设检验。

    Args:
        strategy_sharpes: [(name, sharpe, n_obs), ...]  每个策略的 OOS 收益序列长度
        alpha: 显著性水平

    Returns:
        HolmResult 包含每个策略的校正后 p_value 和是否拒绝 H0
    """
    if not strategy_sharpes:
        raise ValueError("strategy_sharpes 不能为空")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha 必须在 (0, 1), 实际 {alpha}")

    # 1. 计算每个假设的 raw p-value
    raw_tests: list[tuple[str, float, int, float, float, float]] = []
    for name, sharpe, n_obs in strategy_sharpes:
        se = sharpe_standard_error(sharpe, n_obs)
        t_stat, p_val = sharpe_significance(sharpe, n_obs)
        raw_tests.append((name, sharpe, n_obs, se, t_stat, p_val))

    # 2. 按 raw p-value 升序排序（NaN → 1.0 排最后）
    indexed = list(enumerate(raw_tests))
    indexed.sort(key=lambda x: x[1][5] if math.isfinite(x[1][5]) else 1.0)

    m = len(indexed)
    results: list[StrategyTest] = [None] * m  # type: ignore
    cumulative_max = 0.0
    for rank, (orig_idx, test) in enumerate(indexed, start=1):
        name, sharpe, n_obs, se, t_stat, p_val = test
        if not math.isfinite(p_val):
            # p_value 为 NaN（样本不足等）→ 调整后 p=1, 不拒绝
            adj_p = 1.0
        else:
            # Holm 调整: adj = max(prev_max, p * (m - rank + 1))
            # （m - rank + 1 = (m - j) where j = rank-1，0-based）
            candidate = p_val * (m - rank + 1)
            cumulative_max = max(cumulative_max, candidate)
            adj_p = min(1.0, cumulative_max)
        rejected = adj_p < alpha
        results[orig_idx] = StrategyTest(
            strategy_name=name,
            sharpe=sharpe,
            n_obs=n_obs,
            se=se,
            t_stat=t_stat,
            p_value_raw=p_val,
            p_value_adjusted=adj_p,
            rank=rank,
            rejected=rejected,
        )
    n_rejected = sum(1 for t in results if t.rejected)
    return HolmResult(alpha=alpha, m=m, n_rejected=n_rejected, tests=results)
