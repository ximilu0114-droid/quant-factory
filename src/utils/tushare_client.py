"""Tushare Pro 客户端封装。

从 .env 读取 token，提供单例 pro_api。
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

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
_ENV_PATH = _PROJECT_ROOT / ".env"

# 在导入时自动加载 .env（幂等）
if _ENV_PATH.exists():
    load_dotenv(_ENV_PATH, override=False)


@lru_cache(maxsize=1)
def get_pro():
    """获取 Tushare Pro API 单例。

    第一次调用时从 .env 读 token 并初始化。
    """
    import tushare as ts

    token = os.getenv("TUSHARE_TOKEN")
    if not token:
        raise RuntimeError(
            f"未找到 TUSHARE_TOKEN，请检查 {_ENV_PATH} 中是否配置。\n"
            f"参考 .env.example 配置。",
        )

    ts.set_token(token)
    return ts.pro_api()


def get_token() -> str:
    """获取 token（仅用于日志/调试，不应外传）。"""
    token = os.getenv("TUSHARE_TOKEN", "")
    if not token:
        raise RuntimeError(f"未找到 TUSHARE_TOKEN，请检查 {_ENV_PATH}")
    return token


def get_project_root() -> Path:
    return _PROJECT_ROOT
