"""P5.5 策略容量估计。

策略容量（Capacity）= 在不显著影响收益的前提下，策略能管理的最大资金规模。
当资金超过容量上限时，调仓会推高冲击成本、降低 sharpe、放大滑点。

核心约束（3 个）：

1. **参与率容量**（Participation Capacity）
   ``cap_participation = avg_daily_volume * max_participation_pct``
   - 单只股票，单日最大可成交量 = 日均成交额 × 参与率上限
   - 典型 5% 参与率（保守）
   - 整个 pool 的容量 = sum(每只股票的参与率容量) × n_stocks

2. **换手率容量**（Turnover Capacity）
   ``cap_turnover = cap_participation / daily_turnover``
   - 假设日换手率 X 的策略，每次调仓需要的资金 = AUM * X
   - 调仓不超过参与率容量 → AUM * X <= cap_participation → AUM <= cap_participation / X

3. **波动率容量**（Volatility Capacity，经验法则）
   ``cap_vol = 0.1 * sharpe^2 / volatility^2`` （简化）
   - 或参考 Almgren-Chriss：最优执行成本随 AUM 二次方增长
   - 当 AUM / cap_participation 超过 0.1 时，开始显著影响 sharpe

最终容量 = min(cap_participation, cap_turnover, cap_vol)

注意：
- 本模块**只用策略的 metrics（换手率、波动率）和 pool 的流动性**估算容量上限。
- 不模拟"放大 AUM 跑回测"——那需要重跑回测（P5.5 完整版要做）。
- 简化版：返回 3 个容量分项和总容量。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence


@dataclass
class PoolLiquidity:
    """股票池的流动性信息（按代码）。"""
    code: str
    avg_daily_amount: float  # 平均日成交额（元）
    avg_daily_volume: float = 0.0  # 平均日成交量（股）；可选

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CapacityEstimate:
    """策略容量估计结果。"""
    strategy_name: str
    n_stocks: int
    total_participation_capacity: float  # pool 的总参与率容量（元）
    turnover_capacity: float  # 换手率约束下的容量（元）
    volatility_capacity: float  # 波动率约束下的容量（元）
    recommended_aum: float  # 综合建议 AUM（取最小）
    daily_turnover: float
    annual_volatility: float
    sharpe: float
    max_participation_pct: float
    notes: list[str]
    risk_level: str  # "low" / "medium" / "high" — 基于 recommended_aum 的大小

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_participation_capacity(
    pool_liquidity: Sequence[PoolLiquidity],
    max_participation_pct: float = 0.05,
) -> float:
    """Pool 的总参与率容量。

    Args:
        pool_liquidity: 股票池的流动性信息列表
        max_participation_pct: 单只股票单日最大参与率（默认 5%）

    Returns:
        总参与率容量（元）= sum(avg_daily_amount * max_participation_pct)
    """
    if not pool_liquidity:
        raise ValueError("pool_liquidity 不能为空")
    if not 0 < max_participation_pct < 1:
        raise ValueError(f"max_participation_pct 必须在 (0, 1), 实际 {max_participation_pct}")
    return sum(p.avg_daily_amount * max_participation_pct for p in pool_liquidity)


def estimate_turnover_capacity(
    participation_capacity: float,
    daily_turnover: float,
) -> float:
    """换手率约束下的容量 = 参与率容量 / 日换手率。

    Args:
        participation_capacity: 参与率容量
        daily_turnover: 策略日换手率（0~1）

    Returns:
        AUM 上限（元）
    """
    if daily_turnover < 0:
        raise ValueError(f"daily_turnover 必须 >= 0, 实际 {daily_turnover}")
    if daily_turnover == 0:
        return float("inf")  # 不换仓的策略无调仓容量约束
    return participation_capacity / daily_turnover


def estimate_volatility_capacity(
    sharpe: float,
    volatility: float,
    safety_factor: float = 0.1,
) -> float:
    """波动率约束下的经验容量（Almgren-Chriss 简化）。

    公式: ``AUM_cap = safety_factor * sharpe^2 / volatility^2`` × 单位流动性
    （单位流动性 = 1.0，对应"相对容量"）

    Args:
        sharpe: 策略夏普
        volatility: 年化波动率
        safety_factor: 安全系数（默认 0.1 = 10% 的"理想 sharpe 损失"）

    Returns:
        相对容量（无量纲，乘以参与率容量得到绝对值）
    """
    if volatility <= 0:
        raise ValueError(f"volatility 必须 > 0, 实际 {volatility}")
    if sharpe <= 0:
        # 无收益策略 → 容量为 0
        return 0.0
    return safety_factor * (sharpe ** 2) / (volatility ** 2)


def estimate_capacity(
    strategy_name: str,
    pool_liquidity: Sequence[PoolLiquidity],
    *,
    daily_turnover: float,
    annual_volatility: float,
    sharpe: float,
    max_participation_pct: float = 0.05,
) -> CapacityEstimate:
    """综合估算策略容量。

    Args:
        strategy_name: 策略名
        pool_liquidity: 股票池流动性信息
        daily_turnover: 策略日换手率
        annual_volatility: 策略年化波动率
        sharpe: 策略夏普
        max_participation_pct: 单只股票单日最大参与率
    """
    notes: list[str] = []
    p_cap = estimate_participation_capacity(pool_liquidity, max_participation_pct)
    t_cap = estimate_turnover_capacity(p_cap, daily_turnover)
    # 波动率容量：相对值，乘以参与率容量得到绝对值
    rel_vol_cap = estimate_volatility_capacity(sharpe, annual_volatility)
    v_cap = rel_vol_cap * p_cap  # 绝对值

    # 综合：取三者中最小
    candidates = [p_cap, t_cap, v_cap]
    finite_caps = [c for c in candidates if math.isfinite(c) and c > 0]
    if not finite_caps:
        recommended = 0.0
        notes.append("所有容量分项为 0 或无穷大，建议重新检查输入")
    else:
        recommended = min(finite_caps)
    # 风险等级
    if recommended < 10_000_000:  # < 1 千万
        risk = "low"
    elif recommended < 100_000_000:  # < 1 亿
        risk = "medium"
    else:
        risk = "high"
    # 提示
    if daily_turnover > 0.5:
        notes.append(
            f"日换手率 {daily_turnover:.1%} 非常高，"
            f"换手率约束使容量显著缩小（仅 {t_cap / 1e6:.1f}M）"
        )
    if sharpe < 1.0:
        notes.append(
            f"夏普 {sharpe:.2f} 偏低，波动率约束限制容量"
        )
    return CapacityEstimate(
        strategy_name=strategy_name,
        n_stocks=len(pool_liquidity),
        total_participation_capacity=p_cap,
        turnover_capacity=t_cap,
        volatility_capacity=v_cap,
        recommended_aum=recommended,
        daily_turnover=daily_turnover,
        annual_volatility=annual_volatility,
        sharpe=sharpe,
        max_participation_pct=max_participation_pct,
        notes=notes,
        risk_level=risk,
    )
