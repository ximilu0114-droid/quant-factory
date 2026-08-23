"""Read-only environment status for the M0 Web surface."""

from __future__ import annotations

import os

from src.data_access import DataAccessDenied


def _env_status() -> dict:
    """检查关键环境变量是否配置。"""
    keys = [
        "TUSHARE_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "QWEN_API_KEY",
    ]
    return {k: bool(os.getenv(k)) for k in keys}


async def get() -> dict:
    """Report only credential presence; never read or return stored values."""
    return {
        "settings": {},
        "env": _env_status(),
        "persistence": "BLOCKED",
    }


async def set(payload: dict) -> dict:
    """Refuse direct writes as well as HTTP writes during M0."""
    del payload
    raise DataAccessDenied("M0 Web 设置写入已关闭；密钥只能在 Web 进程外配置")
