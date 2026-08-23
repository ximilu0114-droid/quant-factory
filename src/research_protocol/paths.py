"""M0 ResearchProtocol 运行时路径常量。

约定：
- 所有 yaml 协议存放在 ``<project>/data/protocols/`` 下，文件名即协议名。
- 名字中允许 [a-z0-9_-]，禁止路径穿越。
- ``default_protocol_path()`` 返回 ``<PROTOCOLS_DIR>/default.yaml``。
- ``ensure_dirs()`` 确保目录存在（已集成到 ``src.utils.paths.ensure_dirs``）。
"""

from __future__ import annotations

import re
from pathlib import Path

from src.utils.paths import DATA_DIR
from src.utils.paths import ensure_dirs as _root_ensure_dirs

PROTOCOLS_DIR: Path = DATA_DIR / "protocols"
LOGS_DIR: Path = DATA_DIR / "protocol_logs"

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def default_protocol_path() -> Path:
    """返回默认协议 yaml 路径。"""
    return PROTOCOLS_DIR / "default.yaml"


def protocol_path(name: str) -> Path:
    """根据协议名返回 yaml 路径。校验名字避免路径穿越。"""
    if not _NAME_RE.match(name):
        raise ValueError(f"非法协议名: {name!r}（只允许 [a-z0-9_-]，最长 64 字符）")
    return PROTOCOLS_DIR / f"{name}.yaml"


def ensure_dirs() -> None:
    """确保协议目录存在。委托 ``src.utils.paths.ensure_dirs`` 再补建子目录。"""
    _root_ensure_dirs()
    PROTOCOLS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
