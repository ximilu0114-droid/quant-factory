"""策略库服务。"""

from __future__ import annotations

import inspect

from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy

# 静态 baseline 列表（以后加更多就放这里）
_BASELINES = [DoubleMAStrategy]


def _baseline_info(cls) -> dict:
    sig = inspect.signature(cls)
    params = []
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        default = p.default if p.default is not inspect.Parameter.empty else None
        params.append(
            {
                "name": name,
                "default": default,
                "annotation": (
                    str(p.annotation) if p.annotation is not inspect.Parameter.empty else "Any"
                ),
            }
        )
    doc = inspect.getdoc(cls) or ""
    short = doc.split("\n")[0] if doc else cls.__name__
    return {
        "name": cls.__name__,
        "kind": "baseline",
        "description": short,
        "module": cls.__module__,
        "params": params,
        "source_file": inspect.getsourcefile(cls) or "",
    }


async def list_all() -> dict:
    """列出所有可用策略：baseline + AI 生成的（后者存在 reports/.../strategy_code.py 中）。"""
    out = [_baseline_info(cls) for cls in _BASELINES]

    # AI 生成的策略代码，存于 reports/generate/ 或 reports/optimize/code_iter_*/<run>/final_code.py
    # 这里只列 baseline；AI 生成的代码查看入口在 reports 中心
    return {"strategies": out, "n": len(out)}


async def get(name: str) -> dict | None:
    for cls in _BASELINES:
        if cls.__name__ == name:
            return _baseline_info(cls)
    return None
