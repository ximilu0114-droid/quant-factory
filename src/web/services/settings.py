"""Read-only credential-presence status for the local Web surface."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

from src.data_access import DataAccessDenied

_ENV_PATH = Path(__file__).resolve().parents[3] / ".env"


def _env_status() -> dict:
    """检查关键环境变量是否配置。"""
    keys = [
        "TUSHARE_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "QWEN_API_KEY",
        "MINIMAX_API_KEY",
    ]
    file_values = dotenv_values(_ENV_PATH) if _ENV_PATH.is_file() else {}
    return {key: bool(os.getenv(key) or file_values.get(key)) for key in keys}


async def get() -> dict:
    """Report only credential presence; never read or return stored values."""
    return {
        "settings": {},
        "env": _env_status(),
        "persistence": "BLOCKED",
    }


async def set(payload: dict) -> dict:
    """Refuse direct and HTTP credential writes."""
    del payload
    raise DataAccessDenied("Web 设置写入已关闭；密钥只能在 Web 进程外配置")
