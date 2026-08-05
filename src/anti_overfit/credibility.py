"""P5 反过拟合模块的"可信度"标签与晋级开关。

背景：见 ``docs/PLAN.md`` §2（可信度定义）和 §10 P1（当前 P5 输出必须
标为实验性、禁止晋级）。在 M0–M4 完整门禁到位之前，任何依赖 P5 报告
做"是否可实盘"判断的下游代码都必须得到 ``False``，避免被一个
"low risk" 的复合分诱导出错误的晋级结论。

设计原则：
- 标签是字符串常量，便于直接写到 JSON / 报告里。
- 任何"报告对象"只要在 ``_PROMOTABLE_TAGS`` 白名单里，才允许晋级。
- 当前白名单为空 ⇒ 默认所有 P5 报告 ``is_promotable(...)`` 返回 ``False``。
- 未来 M4/M7 完整门禁落地后，再把 ``RESEARCH_CANDIDATE`` 等加进白名单。
"""
from __future__ import annotations

from typing import Any, Iterable, Protocol

# ---- 标签常量（与 PLAN §2 §"可信度定义" 一致） ----
DEMO = "DEMO"
ENGINEERING_VALID = "ENGINEERING_VALID"
RESEARCH_CANDIDATE = "RESEARCH_CANDIDATE"
LOCKED_OOS_PASS = "LOCKED_OOS_PASS"
FORWARD_OBSERVED = "FORWARD_OBSERVED"
EXPORT_APPROVED = "EXPORT_APPROVED"
BLOCKED = "BLOCKED"
INDETERMINATE = "INDETERMINATE"

# 当前 P5 反过拟合模块默认打这个标签
EXPERIMENTAL = "EXPERIMENTAL"

ALL_TAGS: tuple[str, ...] = (
    DEMO,
    ENGINEERING_VALID,
    RESEARCH_CANDIDATE,
    LOCKED_OOS_PASS,
    FORWARD_OBSERVED,
    EXPORT_APPROVED,
    BLOCKED,
    INDETERMINATE,
    EXPERIMENTAL,
)

# 允许"晋级到下一步"的标签白名单。
# M0–M4 完整门禁（M4 实验注册表 + M7 唯一锁定 OOS）落地前，保持空集。
# 即：当前任何 P5 报告都不允许晋级。
_PROMOTABLE_TAGS: frozenset[str] = frozenset()


class _Credible(Protocol):
    """最小契约：报告对象只需暴露一个 credibility 字符串字段。"""
    credibility: str


def is_promotable(report: Any) -> bool:
    """报告是否允许晋级到下一步研究流程。

    Args:
        report: 任何带 ``credibility`` 属性的对象，或 dict。

    Returns:
        只有当 ``credibility`` 在 ``_PROMOTABLE_TAGS`` 白名单里才返回
        ``True``。当前白名单为空 ⇒ 永远返回 ``False``。
    """
    if report is None:
        return False
    if isinstance(report, dict):
        tag = report.get("credibility", "")
    else:
        tag = getattr(report, "credibility", "")
    if not isinstance(tag, str):
        return False
    return tag in _PROMOTABLE_TAGS


def any_promotable(reports: Iterable[Any]) -> bool:
    """批量判断：只要有一个报告可晋级就返回 True。"""
    for r in reports:
        if is_promotable(r):
            return True
    return False


def assert_not_promoted(report: Any, *, context: str = "") -> None:
    """Fail-closed 守卫：报告若被用于晋级则抛 ``PermissionError``。

    用于在下游"做决策"的关键路径上显式阻断错误使用，避免静默通过。
    M0–M4 落地前调用会必抛错，符合 §10 P1 的"禁止 promotion"。
    """
    if is_promotable(report):
        # 防御性兜底：未来白名单非空时不至于被绕过
        return
    tag = _tag_of(report)
    raise PermissionError(
        f"[{context or 'anti_overfit'}] 报告 credibility={tag!r} 不在晋级白名单中，"
        f"禁止 promotion（PLAN §10 P1）。完成 M0–M4 门禁后重审白名单。"
    )


def _tag_of(report: Any) -> str:
    if isinstance(report, dict):
        return str(report.get("credibility", ""))
    return str(getattr(report, "credibility", ""))
