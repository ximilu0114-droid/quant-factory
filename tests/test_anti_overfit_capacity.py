"""P5.5 容量估计的单元测试。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.anti_overfit.capacity import (
    PoolLiquidity,
    estimate_capacity,
    estimate_participation_capacity,
    estimate_turnover_capacity,
    estimate_volatility_capacity,
)

# ============= estimate_participation_capacity =============


def test_participation_capacity_basic():
    """3 只股票各 1 亿日均成交额, 5% 参与率 → 总容量 1500 万。"""
    pool = [
        PoolLiquidity("000001.SZ", 1e8),
        PoolLiquidity("000002.SZ", 1e8),
        PoolLiquidity("000003.SZ", 1e8),
    ]
    cap = estimate_participation_capacity(pool, max_participation_pct=0.05)
    assert math.isclose(cap, 1.5e7, rel_tol=1e-6)


def test_participation_capacity_rejects_empty():
    with pytest.raises(ValueError, match="pool_liquidity 不能为空"):
        estimate_participation_capacity([])


def test_participation_capacity_rejects_invalid_pct():
    pool = [PoolLiquidity("000001.SZ", 1e8)]
    with pytest.raises(ValueError, match="max_participation_pct 必须在"):
        estimate_participation_capacity(pool, max_participation_pct=0)
    with pytest.raises(ValueError, match="max_participation_pct 必须在"):
        estimate_participation_capacity(pool, max_participation_pct=1.5)


# ============= estimate_turnover_capacity =============


def test_turnover_capacity_basic():
    """参与率容量 1000 万, 日换手 10% → 容量 1 亿。"""
    cap = estimate_turnover_capacity(1e7, daily_turnover=0.1)
    assert math.isclose(cap, 1e8, rel_tol=1e-6)


def test_turnover_capacity_zero_turnover_is_infinity():
    """日换手 0 → 容量无穷大（无调仓约束）。"""
    cap = estimate_turnover_capacity(1e7, daily_turnover=0.0)
    assert math.isinf(cap)


def test_turnover_capacity_rejects_negative():
    with pytest.raises(ValueError, match="daily_turnover 必须"):
        estimate_turnover_capacity(1e7, daily_turnover=-0.1)


# ============= estimate_volatility_capacity =============


def test_vol_capacity_basic():
    """sharpe=2, vol=0.2 → 相对容量 = 0.1 * 4 / 0.04 = 10.0。"""
    rel = estimate_volatility_capacity(sharpe=2.0, volatility=0.2)
    assert math.isclose(rel, 10.0, rel_tol=1e-6)


def test_vol_capacity_zero_sharpe():
    rel = estimate_volatility_capacity(sharpe=0.0, volatility=0.2)
    assert rel == 0.0


def test_vol_capacity_rejects_zero_vol():
    with pytest.raises(ValueError, match="volatility 必须"):
        estimate_volatility_capacity(sharpe=1.0, volatility=0.0)


# ============= estimate_capacity 综合 =============


def test_estimate_capacity_basic():
    """10 只各 5000 万, 换手 5%, sharpe=1.5, vol=0.15 → 综合容量。"""
    pool = [PoolLiquidity(f"00000{i}.SZ", 5e7) for i in range(10)]
    est = estimate_capacity(
        strategy_name="double_ma",
        pool_liquidity=pool,
        daily_turnover=0.05,
        annual_volatility=0.15,
        sharpe=1.5,
    )
    # p_cap = 10 * 5e7 * 0.05 = 2.5e7
    assert math.isclose(est.total_participation_capacity, 2.5e7, rel_tol=1e-6)
    # t_cap = 2.5e7 / 0.05 = 5e8
    assert math.isclose(est.turnover_capacity, 5e8, rel_tol=1e-6)
    # v_cap = 0.1 * 2.25 / 0.0225 * 2.5e7 = 10 * 2.5e7 = 2.5e8
    assert math.isclose(est.volatility_capacity, 2.5e8, rel_tol=1e-3)
    # recommended = min(p_cap, t_cap, v_cap) = 2.5e7
    assert math.isclose(est.recommended_aum, 2.5e7, rel_tol=1e-6)
    assert est.risk_level == "medium"  # 2500 万
    assert est.n_stocks == 10


def test_estimate_capacity_high_turnover_constrains():
    """高换手率策略的换手率容量应该小于低换手率。"""
    pool = [PoolLiquidity(f"00000{i}.SZ", 5e7) for i in range(10)]
    est_low = estimate_capacity(
        "low_turnover",
        pool,
        daily_turnover=0.05,
        annual_volatility=0.2,
        sharpe=1.5,
    )
    est_high = estimate_capacity(
        "high_turnover",
        pool,
        daily_turnover=0.6,
        annual_volatility=0.2,
        sharpe=1.5,
    )
    # 高换手率的换手率容量更小（t_cap = p_cap / turnover，turnover 越大 t_cap 越小）
    assert est_high.turnover_capacity < est_low.turnover_capacity
    # 换手率越高，p_cap 仍是不变的 hard 约束（t_cap > p_cap 表示换手率不是约束）
    # 但当 turnover >= 1 时，t_cap < p_cap
    est_daily = estimate_capacity(
        "daily_flip",
        pool,
        daily_turnover=1.5,
        annual_volatility=0.2,
        sharpe=1.5,
    )
    assert est_daily.turnover_capacity < est_daily.total_participation_capacity
    # notes 应提示
    assert any("换手率" in n for n in est_daily.notes)


def test_estimate_capacity_low_sharpe_warns():
    pool = [PoolLiquidity(f"00000{i}.SZ", 5e7) for i in range(10)]
    est = estimate_capacity(
        strategy_name="weak",
        pool_liquidity=pool,
        daily_turnover=0.05,
        annual_volatility=0.2,
        sharpe=0.5,  # 弱策略
    )
    assert any("夏普" in n for n in est.notes)


def test_estimate_capacity_risk_levels():
    """不同规模 → 不同风险等级。"""
    pool_big = [PoolLiquidity("600519.SH", 5e10)]  # 茅台 500 亿日均
    pool_small = [PoolLiquidity("002415.SZ", 1e6)]  # 海康 100 万日均
    e1 = estimate_capacity("a", pool_big, daily_turnover=0.05, annual_volatility=0.15, sharpe=1.5)
    e2 = estimate_capacity("b", pool_small, daily_turnover=0.05, annual_volatility=0.15, sharpe=1.5)
    assert e1.risk_level in ("medium", "high")
    assert e2.risk_level == "low"


def test_estimate_capacity_serialization():
    pool = [PoolLiquidity("000001.SZ", 1e8)]
    est = estimate_capacity(
        "x",
        pool,
        daily_turnover=0.05,
        annual_volatility=0.15,
        sharpe=1.5,
    )
    import json

    d = est.to_dict()
    s = json.dumps(d, default=str)
    assert "recommended_aum" in s
    assert "risk_level" in s
