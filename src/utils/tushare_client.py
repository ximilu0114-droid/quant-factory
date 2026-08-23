"""Tushare project-root helper and M0 fail-closed credential boundary.

Raw API clients and token access remain disabled until M1 can issue scoped,
audited snapshot-ingest permits.
"""

from __future__ import annotations

import os
from pathlib import Path

# 源码运行时使用仓库根；wheel 安装态默认使用当前工作目录。也可用
# QUANT_FACTORY_HOME 显式指定稳定、可写的数据与配置根目录。
_SOURCE_ROOT = Path(__file__).resolve().parents[2]
_CONFIGURED_ROOT = os.getenv("QUANT_FACTORY_HOME")
if _CONFIGURED_ROOT:
    _PROJECT_ROOT = Path(_CONFIGURED_ROOT).expanduser().resolve()
elif (_SOURCE_ROOT / "pyproject.toml").exists():
    _PROJECT_ROOT = _SOURCE_ROOT
else:
    _PROJECT_ROOT = Path.cwd().resolve()


def get_pro():
    """Refuse raw Tushare clients until M1 issues scoped ingest permits."""
    raise RuntimeError(
        "[BLOCKED] 裸 Tushare client 永久禁用；"
        "市场数据必须经 staged ingest 封存为不可变 snapshot"
    )


def get_token() -> str:
    """Never expose the provider token to application or debug callers."""
    raise RuntimeError("[BLOCKED] 禁止读取或输出 TUSHARE_TOKEN")


def get_project_root() -> Path:
    return _PROJECT_ROOT
