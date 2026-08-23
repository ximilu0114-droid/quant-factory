"""M0 ResearchProtocol 的"TBD-USER 哨兵"与未决决策扫描。

PLAN §1.3 列了 9 项需用户确认的研究参数。当前阶段这些字段统一用
单例字符串 ``"TBD-USER"`` 表示未决状态，``find_undecided()`` 递归
扫描任意 dataclass 找出所有含 TBD 的字段路径，``is_decided()`` 是
``find_undecided(...) == []`` 的语法糖。

为什么用字符串而不是 enum？
- 序列化友好：YAML 里直接写 ``TBD-USER: TBD-USER`` 即可。
- 嵌套 dataclass 字段默认值容易写：``field(default_factory=lambda: TBD_USER)``。
- 与 PLAN.md 文本保持一致，便于审计。
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any

TBD_USER: str = "TBD-USER"


# 为了让 TBD 哨兵在 dataclass 默认值里能写得自然一些，再提供几个
# 容器类型的"全部 TBD"默认值工厂。
def tbd_float() -> float:
    return TBD_USER  # type: ignore[return-value]


def tbd_int() -> int:
    return TBD_USER  # type: ignore[return-value]


def tbd_str() -> str:
    return TBD_USER


def is_tbd(value: Any) -> bool:
    """判断一个值是否是 ``TBD-USER`` 哨兵。"""
    return value == TBD_USER


def find_undecided(obj: Any, _path: str = "") -> list[str]:
    """递归扫描对象，返回所有含 TBD-USER 的字段路径。

    支持：
    - dataclass（含嵌套 dataclass）
    - list / tuple（递归元素）
    - dict（递归 value）
    - 普通标量（== TBD-USER 则记录当前路径）

    Returns:
        例如 ``["benchmark.code", "liquidity_floor.min_avg_daily_amount", ...]``
    """
    hits: list[str] = []
    if obj is None:
        return hits
    if is_tbd(obj):
        hits.append(_path or "<root>")
        return hits
    if is_dataclass(obj) and not isinstance(obj, type):
        for f in fields(obj):
            child = getattr(obj, f.name)
            hits.extend(find_undecided(child, _path=_join(_path, f.name)))
        return hits
    if isinstance(obj, dict):
        for k, v in obj.items():
            hits.extend(find_undecided(v, _path=_join(_path, str(k))))
        return hits
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            hits.extend(find_undecided(v, _path=_join(_path, f"[{i}]")))
        return hits
    return hits


def is_decided(obj: Any) -> bool:
    """所有必填决策项是否已确认。"""
    return len(find_undecided(obj)) == 0


def _join(parent: str, name: str) -> str:
    if not parent:
        return name
    return f"{parent}.{name}"
