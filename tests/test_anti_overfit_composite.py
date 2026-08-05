"""P5.7 综合过拟合风险评分的单元测试。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.anti_overfit.composite import (  # noqa: E402
    DefenseScores,
    OverfitRiskReport,
    WEIGHTS,
    _subscore_p51,
    _subscore_p52,
    _subscore_p53,
    _subscore_p54,
    _subscore_p55,
    _subscore_p56,
    compute_overfit_risk,
)


# ============= 子分数函数 =============

def test_p51_subscore():
    assert _subscore_p51(1.5) == 1.0
    assert _subscore_p51(0.5) == 1.0
    assert _subscore_p51(0.0) == 0.5
    assert _subscore_p51(-0.3) == 0.5
    assert _subscore_p51(-1.0) == 0.0


def test_p52_subscore():
    assert _subscore_p52(0.0) == 0.0
    assert _subscore_p52(0.5) == 0.5
    assert _subscore_p52(1.0) == 1.0
    assert _subscore_p52(1.5) == 1.0  # clamp
    assert _subscore_p52(-0.1) == 0.0


def test_p53_subscore():
    assert _subscore_p53(1.0, 0.5) == 1.0  # 都正
    assert _subscore_p53(0.5, -0.2) == 0.3  # mean>0, ci_low<0
    assert _subscore_p53(-0.5, -1.0) == 0.0  # 都负
    assert _subscore_p53(0.0, 0.0) == 0.0  # 边界


def test_p54_subscore():
    assert _subscore_p54(0.001) == 1.0
    assert _subscore_p54(0.02) == 0.7
    assert _subscore_p54(0.07) == 0.4
    assert _subscore_p54(0.2) == 0.0


def test_p55_subscore():
    assert _subscore_p55(200e6) == 1.0
    assert _subscore_p55(50e6) == 0.7
    assert _subscore_p55(5e6) == 0.4
    assert _subscore_p55(0.5e6) == 0.1
    assert _subscore_p55(0) == 0.0


def test_p56_subscore():
    assert _subscore_p56(0.9) == 0.9
    assert _subscore_p56(1.5) == 1.0
    assert _subscore_p56(-0.1) == 0.0


# ============= 综合评分 =============

def test_compute_perfect_strategy():
    """所有子项满分的策略。"""
    r = compute_overfit_risk(
        "perfect",
        p51_test_sharpe=1.5,
        p52_robustness=1.0,
        p53_cpcv_mean=1.2,
        p53_cpcv_ci_low=0.8,
        p54_holm_p_adjusted=0.005,
        p55_recommended_aum=200e6,
        p56_plateau_ratio=1.0,
    )
    assert r.score == 1.0
    assert r.risk_level == "low"
    assert r.subscores["p5.1"] == 1.0
    # PLAN §10 P1：低分也禁止晋级；notes 文案必须明确表达这点
    assert any("EXPERIMENTAL" in n and "禁止晋级" in n for n in r.notes)


def test_compute_bad_strategy():
    """所有子项零分。"""
    r = compute_overfit_risk(
        "bad",
        p51_test_sharpe=-1.0,
        p52_robustness=0.0,
        p53_cpcv_mean=-0.5,
        p53_cpcv_ci_low=-1.0,
        p54_holm_p_adjusted=0.5,
        p55_recommended_aum=0.0,
        p56_plateau_ratio=0.0,
    )
    assert r.score == 0.0
    assert r.risk_level == "high"
    # 应该多条 notes
    assert len(r.notes) >= 5


def test_compute_medium_strategy():
    """中间值。"""
    r = compute_overfit_risk(
        "medium",
        p51_test_sharpe=0.5,
        p52_robustness=0.5,
        p53_cpcv_mean=0.3,
        p53_cpcv_ci_low=-0.1,
        p54_holm_p_adjusted=0.03,
        p55_recommended_aum=15e6,
        p56_plateau_ratio=0.4,
    )
    # 加权平均:
    # 0.10*1 + 0.25*0.5 + 0.25*0.3 + 0.15*0.7 + 0.10*0.7 + 0.15*0.4
    # = 0.1 + 0.125 + 0.075 + 0.105 + 0.07 + 0.06 = 0.535
    assert 0.4 <= r.score <= 0.7
    assert r.risk_level in ("medium", "low")


def test_compute_weights_sum():
    assert math.isclose(sum(WEIGHTS.values()), 1.0, abs_tol=1e-9)


def test_compute_serialization():
    r = compute_overfit_risk(
        "x", p51_test_sharpe=1.0, p52_robustness=0.7,
        p53_cpcv_mean=0.8, p53_cpcv_ci_low=0.3,
        p54_holm_p_adjusted=0.04, p55_recommended_aum=50e6,
        p56_plateau_ratio=0.6,
    )
    import json
    d = r.to_dict()
    s = json.dumps(d, default=str)
    assert "score" in s
    assert "risk_level" in s
    assert "subscores" in s
    assert "raw" in s
    assert "notes" in s
