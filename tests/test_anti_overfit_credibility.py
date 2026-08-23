"""P5 反过拟合模块"可信度 / 晋级开关"的单元测试。

对应 PLAN §10 P1：当前 P5 输出必须标为 EXPERIMENTAL 并禁止晋级。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.anti_overfit.composite import (
    compute_overfit_risk,
)
from src.anti_overfit.credibility import (
    _PROMOTABLE_TAGS,
    BLOCKED,
    DEMO,
    ENGINEERING_VALID,
    EXPERIMENTAL,
    EXPORT_APPROVED,
    FORWARD_OBSERVED,
    INDETERMINATE,
    LOCKED_OOS_PASS,
    RESEARCH_CANDIDATE,
    any_promotable,
    assert_not_promoted,
    is_promotable,
)
from src.anti_overfit.orchestrator import OrchestratorReport

# ============= 标签常量 =============


def test_all_tags_constants_present():
    # 9 个核心标签全部存在
    for tag in (
        DEMO,
        ENGINEERING_VALID,
        RESEARCH_CANDIDATE,
        LOCKED_OOS_PASS,
        FORWARD_OBSERVED,
        EXPORT_APPROVED,
        BLOCKED,
        INDETERMINATE,
        EXPERIMENTAL,
    ):
        assert isinstance(tag, str) and tag
    # EXPERIMENTAL 必须等于字面量 "EXPERIMENTAL"
    assert EXPERIMENTAL == "EXPERIMENTAL"


def test_promotable_white_list_is_empty_for_now():
    """PLAN §10 P1：无 owner-sealed campaign 证据时白名单必须为空。"""
    assert _PROMOTABLE_TAGS == frozenset()
    # 任何标签都不应能晋级
    for tag in (
        DEMO,
        ENGINEERING_VALID,
        RESEARCH_CANDIDATE,
        LOCKED_OOS_PASS,
        FORWARD_OBSERVED,
        EXPORT_APPROVED,
        BLOCKED,
        INDETERMINATE,
        EXPERIMENTAL,
    ):
        assert tag not in _PROMOTABLE_TAGS


# ============= is_promotable / any_promotable =============


class _Stub:
    """带 credibility 字段的最小协议对象。"""

    def __init__(self, tag: str) -> None:
        self.credibility = tag


@pytest.mark.parametrize(
    "tag",
    [
        DEMO,
        ENGINEERING_VALID,
        RESEARCH_CANDIDATE,
        LOCKED_OOS_PASS,
        FORWARD_OBSERVED,
        EXPORT_APPROVED,
        BLOCKED,
        INDETERMINATE,
        EXPERIMENTAL,
    ],
)
def test_is_promotable_always_false_for_any_tag(tag):
    """白名单为空时，任何标签都不应能晋级。"""
    assert is_promotable(_Stub(tag)) is False
    assert is_promotable({"credibility": tag}) is False


def test_is_promotable_handles_none_and_garbage():
    assert is_promotable(None) is False
    assert is_promotable({}) is False
    assert is_promotable(_Stub(None)) is False  # type: ignore[arg-type]
    assert is_promotable(_Stub(123)) is False  # type: ignore[arg-type]


def test_any_promotable_with_mixed():
    reports = [_Stub(EXPERIMENTAL), _Stub(RESEARCH_CANDIDATE), _Stub(BLOCKED)]
    assert any_promotable(reports) is False


def test_any_promotable_empty():
    assert any_promotable([]) is False


# ============= assert_not_promoted 守卫 =============


def test_assert_not_promoted_raises_for_experimental():
    with pytest.raises(PermissionError) as exc:
        assert_not_promoted(_Stub(EXPERIMENTAL), context="unit-test")
    assert "EXPERIMENTAL" in str(exc.value)
    assert "PLAN §10 P1" in str(exc.value)


def test_assert_not_promoted_raises_for_dict():
    with pytest.raises(PermissionError):
        assert_not_promoted({"credibility": EXPERIMENTAL})


def test_assert_not_promoted_passes_if_white_list_non_empty(monkeypatch):
    """白名单被非空替换时，守卫应放行；这是白名单机制正确性的反向测试。"""
    from src.anti_overfit import credibility as mod

    monkeypatch.setattr(mod, "_PROMOTABLE_TAGS", frozenset({RESEARCH_CANDIDATE}))
    # 此时 RESEARCH_CANDIDATE 可晋级
    assert is_promotable(_Stub(RESEARCH_CANDIDATE)) is True
    # assert_not_promoted 不抛
    assert_not_promoted(_Stub(RESEARCH_CANDIDATE))
    # 但 EXPERIMENTAL 仍被拦
    with pytest.raises(PermissionError):
        assert_not_promoted(_Stub(EXPERIMENTAL))


# ============= OverfitRiskReport 集成 =============


def test_compute_overfit_risk_default_experimental():
    r = compute_overfit_risk("test")
    assert r.credibility == EXPERIMENTAL
    assert r.promotion_allowed is False
    assert r.can_promote() is False


def test_compute_overfit_risk_explicit_override_is_clamped():
    """显式传 EXPERIMENTAL 之外的值：当前实现里 dataclass 默认是
    EXPERIMENTAL，但显式传一个非白名单值也应保持 promotion_allowed=False。"""
    r = compute_overfit_risk("test")
    # 即便有人手贱改字段，can_promote 仍由白名单统一把关
    r.credibility = "FORCED_CANDIDATE"  # type: ignore[attr-defined]
    assert r.can_promote() is False
    r.credibility = EXPERIMENTAL


def test_overfit_risk_report_to_dict_has_credibility():
    r = compute_overfit_risk("test")
    d = r.to_dict()
    assert d["credibility"] == EXPERIMENTAL
    assert d["promotion_allowed"] is False
    # 还要能被 JSON 序列化
    json.dumps(d, default=str)


# ============= OrchestratorReport 集成 =============


def test_orchestrator_report_defaults_to_experimental():
    r = OrchestratorReport(
        strategy_name="x",
        base_params={},
        pool=[],
        start="",
        end="",
    )
    assert r.credibility == EXPERIMENTAL
    assert r.promotion_allowed is False
    assert r.can_promote() is False


def test_orchestrator_report_to_dict_has_credibility():
    r = OrchestratorReport(
        strategy_name="x",
        base_params={},
        pool=[],
        start="",
        end="",
    )
    d = r.to_dict()
    assert d["credibility"] == EXPERIMENTAL
    assert d["promotion_allowed"] is False
    # 兼容旧键
    assert d["risk_level"] == ""  # 默认空
    json.dumps(d, default=str)


def test_orchestrator_finalize_reasserts_experimental():
    """模拟 run_full_anti_overfit 末尾的兜底：即使有人改了字段，
    最终赋值的逻辑会强制回到 EXPERIMENTAL + is_promotable 校验。"""
    from src.anti_overfit.credibility import is_promotable

    r = OrchestratorReport(
        strategy_name="x",
        base_params={},
        pool=[],
        start="",
        end="",
    )
    # 模拟"被外部污染"
    r.credibility = "GARBAGE"
    r.promotion_allowed = True  # 恶意
    # 模拟末尾兜底
    from src.anti_overfit.credibility import EXPERIMENTAL

    r.credibility = EXPERIMENTAL
    r.promotion_allowed = is_promotable(r)
    assert r.credibility == EXPERIMENTAL
    assert r.promotion_allowed is False
