"""P5.4 Holm-Bonferroni 多重检验的单元测试。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.anti_overfit.stats_test import (
    holm_bonferroni,
    one_sided_t_pvalue,
    sharpe_significance,
    sharpe_standard_error,
)

# ============= sharpe_standard_error =============


def test_se_basic():
    se = sharpe_standard_error(1.5, 250)
    # 1 / sqrt(249) ≈ 0.0634
    assert math.isclose(se, 1 / math.sqrt(249), rel_tol=1e-6)


def test_se_handles_small_n():
    assert math.isnan(sharpe_standard_error(1.0, 1))
    assert math.isnan(sharpe_standard_error(1.0, 0))
    # n=2: SE = 1/sqrt(1) = 1.0
    assert sharpe_standard_error(1.0, 2) == 1.0


# ============= one_sided_t_pvalue =============


def test_pvalue_large_positive():
    """t 越大 p 越小。"""
    p1 = one_sided_t_pvalue(2.0)
    p2 = one_sided_t_pvalue(5.0)
    assert 0 < p1 < 0.05
    assert 0 < p2 < p1


def test_pvalue_zero():
    assert math.isclose(one_sided_t_pvalue(0.0), 0.5, abs_tol=1e-6)


def test_pvalue_nan():
    assert math.isnan(one_sided_t_pvalue(float("nan")))


# ============= sharpe_significance =============


def test_significance_strong():
    """sharpe=2.0, n=250 → t ≈ 2.0*sqrt(249) ≈ 31.5, p ≈ 0."""
    t, p = sharpe_significance(2.0, 250)
    assert t > 30
    assert p < 1e-10


def test_significance_weak():
    """sharpe=0.1, n=100 → t ≈ 0.1*sqrt(99) ≈ 1.0, p ≈ 0.16。"""
    t, p = sharpe_significance(0.1, 100)
    assert 0.8 < t < 1.2
    assert 0.1 < p < 0.2


def test_significance_negative_sharpe():
    """sharpe < 0 → t < 0, p > 0.5。"""
    t, p = sharpe_significance(-1.0, 100)
    assert t < 0
    assert p > 0.5


# ============= holm_bonferroni =============


def test_holm_rejects_empty():
    with pytest.raises(ValueError, match="不能为空"):
        holm_bonferroni([])


def test_holm_rejects_invalid_alpha():
    with pytest.raises(ValueError, match="alpha 必须在"):
        holm_bonferroni([("a", 1.0, 100)], alpha=0)
    with pytest.raises(ValueError, match="alpha 必须在"):
        holm_bonferroni([("a", 1.0, 100)], alpha=1.5)


def test_holm_single_strong():
    """1 个策略, sharpe=2.0, n=250 → 显著。"""
    r = holm_bonferroni([("s1", 2.0, 250)])
    assert r.m == 1
    assert r.n_rejected == 1
    assert r.tests[0].rejected
    assert r.tests[0].rank == 1
    # 单个: p_raw == p_adjusted
    assert math.isclose(r.tests[0].p_value_raw, r.tests[0].p_value_adjusted, abs_tol=1e-9)


def test_holm_all_significant():
    """5 个策略 sharpe 都很高 → 都应拒绝。"""
    r = holm_bonferroni(
        [
            ("s1", 2.0, 250),
            ("s2", 1.5, 250),
            ("s3", 1.8, 250),
            ("s4", 1.6, 250),
            ("s5", 2.2, 250),
        ]
    )
    assert r.m == 5
    assert r.n_rejected == 5
    # 所有 sharpe 都 > 1, raw p 都 ≈ 0, sort 保持原序 → s1 rank=1
    s1 = next(t for t in r.tests if t.strategy_name == "s1")
    assert s1.rank == 1
    # 调整后 p 应该 >= raw p
    for t in r.tests:
        assert t.p_value_adjusted >= t.p_value_raw


def test_holm_family_correction():
    """单个显著但家族不显著的情况。"""
    # 10 个策略, 1 个真显著 (sharpe=2.0), 9 个无效 (sharpe=0.05)
    r = holm_bonferroni([(f"s{i}", 0.05, 250) for i in range(9)] + [("winner", 2.0, 250)])
    # winner 的 p_raw ≈ 0; 9 个无用的 p_raw 很大
    # Holm 排序: winner rank=1, others rank=2..10
    # winner: adj_p = max(0, 0) = 0 → 拒绝
    # rank 2: adj_p = max(0, p2 * 9) — 如果 p2 > 0.0056 → adj_p > 0.05 → 不拒绝
    # 大多数应被 Holm 拒绝
    assert r.m == 10
    winner = next(t for t in r.tests if t.strategy_name == "winner")
    assert winner.rank == 1
    assert winner.rejected
    # 9 个无用的应该大多数不拒绝（除非真显著）
    non_winner_rejected = sum(1 for t in r.tests if t.strategy_name != "winner" and t.rejected)
    assert non_winner_rejected <= 3  # 最多 3 个 noise 误判


def test_holm_rank_is_correct():
    """rank 按 p_raw 升序排。"""
    r = holm_bonferroni(
        [
            ("low", 0.5, 100),  # p 中等
            ("high", 2.0, 100),  # p 最小
            ("zero", 0.0, 100),  # p = 0.5
        ]
    )
    ranks = {t.strategy_name: t.rank for t in r.tests}
    assert ranks["high"] == 1
    assert ranks["low"] in (2, 3)
    assert ranks["zero"] in (2, 3)


def test_holm_pvalue_monotonic_after_adjustment():
    """校正后 p_value 应单调不降（按 raw 排序方向）。"""
    r = holm_bonferroni(
        [
            (f"s{i}", sharpe, 200)
            for i, sharpe in enumerate([0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0])
        ]
    )
    by_rank = sorted(r.tests, key=lambda t: t.rank)
    prev = 0.0
    for t in by_rank:
        assert t.p_value_adjusted >= prev - 1e-9
        prev = t.p_value_adjusted


def test_holm_handles_nan_sharpe():
    """sharpe 为 NaN 时, 该策略 p_adjusted=1, 不拒绝。"""
    r = holm_bonferroni(
        [
            ("good", 2.0, 250),
            ("nan", float("nan"), 100),
            ("zero", 0.0, 100),
        ]
    )
    nan_test = next(t for t in r.tests if t.strategy_name == "nan")
    assert nan_test.p_value_adjusted == 1.0
    assert not nan_test.rejected
    # good 应该被拒绝
    good_test = next(t for t in r.tests if t.strategy_name == "good")
    assert good_test.rejected


def test_holm_serialization():
    r = holm_bonferroni([("a", 1.0, 100), ("b", 2.0, 100)])
    import json

    d = r.to_dict()
    s = json.dumps(d, default=str)
    assert "alpha" in s
    assert "n_rejected" in s
    assert "p_value_adjusted" in s
