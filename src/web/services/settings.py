"""Read-only credential-presence status for the local Web surface."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

from src.data_access import DataAccessDenied
from src.strategy_factory.llm_client import is_minimax_compat_endpoint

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

    def value(key: str) -> str | None:
        configured = os.getenv(key) or file_values.get(key)
        return str(configured) if configured else None

    status = {key: bool(value(key)) for key in keys}
    legacy_minimax = bool(
        value("OPENAI_API_KEY")
        and is_minimax_compat_endpoint(
            value("OPENAI_BASE_URL"),
            value("OPENAI_MODEL"),
        )
    )
    if legacy_minimax:
        status["OPENAI_API_KEY"] = False
        status["MINIMAX_API_KEY"] = True
    return status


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
