"""Write-only local credentials plus a tiny non-secret preference store."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path

from dotenv import dotenv_values

from src.data_access import DataAccessDenied
from src.strategy_factory.llm_client import is_minimax_compat_endpoint
from src.utils.paths import WEB_RUNTIME_SETTINGS_PATH

_ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
_SETTINGS_PATH = WEB_RUNTIME_SETTINGS_PATH
_ALLOWED_KEYS = frozenset({"preferred_llm_backend", "job_poll_interval_seconds"})
_SECRET_KEYS = frozenset(
    {
        "TUSHARE_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "QWEN_API_KEY",
        "MINIMAX_API_KEY",
    }
)
_BACKENDS = frozenset({"mock", "openai", "anthropic", "deepseek", "qwen", "minimax"})
_MAX_BYTES = 16 * 1024
_MAX_ENV_BYTES = 128 * 1024


def _env_status() -> dict[str, bool]:
    """Check presence without returning credential values."""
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

    result = {key: bool(value(key)) for key in keys}
    legacy_minimax = bool(
        value("OPENAI_API_KEY")
        and is_minimax_compat_endpoint(value("OPENAI_BASE_URL"), value("OPENAI_MODEL"))
    )
    if legacy_minimax:
        result["OPENAI_API_KEY"] = False
        result["MINIMAX_API_KEY"] = True
    return result


def _read_settings() -> dict[str, object]:
    path = _SETTINGS_PATH
    if not path.exists():
        return {}
    try:
        item = path.lstat()
    except OSError as exc:
        raise DataAccessDenied("[BLOCKED] 运行时设置无法安全读取") from exc
    if (
        stat.S_ISLNK(item.st_mode)
        or not stat.S_ISREG(item.st_mode)
        or item.st_nlink != 1
        or item.st_size > _MAX_BYTES
    ):
        raise DataAccessDenied("[BLOCKED] 运行时设置必须是有界、单链接普通文件")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataAccessDenied("[BLOCKED] 运行时设置 JSON 已损坏") from exc
    if not isinstance(payload, dict) or not payload.keys() <= _ALLOWED_KEYS:
        raise DataAccessDenied("[BLOCKED] 运行时设置包含未授权字段")
    return _validate(dict(payload))


def _validate(payload: dict[str, object]) -> dict[str, object]:
    if not payload.keys() <= _ALLOWED_KEYS:
        raise DataAccessDenied("[BLOCKED] Web 只允许保存非密钥界面偏好")
    result: dict[str, object] = {}
    backend = payload.get("preferred_llm_backend")
    if backend is not None:
        if not isinstance(backend, str) or backend not in _BACKENDS:
            raise DataAccessDenied("[BLOCKED] preferred_llm_backend 非法")
        result["preferred_llm_backend"] = backend
    interval = payload.get("job_poll_interval_seconds")
    if interval is not None:
        if isinstance(interval, bool) or not isinstance(interval, int) or not 1 <= interval <= 30:
            raise DataAccessDenied("[BLOCKED] job_poll_interval_seconds 必须位于 1..30")
        result["job_poll_interval_seconds"] = interval
    return result


def _write_settings(payload: dict[str, object]) -> None:
    target = _SETTINGS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.is_symlink():
        raise DataAccessDenied("[BLOCKED] 设置目录不得是符号链接")
    blob = (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    if len(blob) > _MAX_BYTES:
        raise DataAccessDenied("[BLOCKED] 运行时设置超过大小上限")
    descriptor, temporary_name = tempfile.mkstemp(prefix=".runtime-settings-", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        if target.exists() or target.is_symlink():
            item = target.lstat()
            if stat.S_ISLNK(item.st_mode) or not stat.S_ISREG(item.st_mode) or item.st_nlink != 1:
                raise DataAccessDenied("[BLOCKED] 运行时设置目标不安全")
        os.replace(temporary, target)
        os.chmod(target, 0o600)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_env_lines() -> list[str]:
    if not _ENV_PATH.exists():
        return []
    try:
        item = _ENV_PATH.lstat()
    except OSError as exc:
        raise DataAccessDenied("[BLOCKED] .env 无法安全读取") from exc
    if (
        stat.S_ISLNK(item.st_mode)
        or not stat.S_ISREG(item.st_mode)
        or item.st_nlink != 1
        or item.st_size > _MAX_ENV_BYTES
    ):
        raise DataAccessDenied("[BLOCKED] .env 必须是有界、单链接普通文件")
    try:
        return _ENV_PATH.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise DataAccessDenied("[BLOCKED] .env 不是可读取 UTF-8 文件") from exc


def _dotenv_assignment_key(line: str) -> str | None:
    stripped = line.lstrip()
    if stripped.startswith("export "):
        stripped = stripped[7:].lstrip()
    if "=" not in stripped:
        return None
    key = stripped.split("=", 1)[0].strip()
    if not key or not (key[0].isalpha() or key[0] == "_"):
        return None
    if any(not (character.isalnum() or character == "_") for character in key):
        return None
    return key


def _dotenv_quote(value: str) -> str:
    # Single quotes prevent python-dotenv from expanding ``${NAME}`` inside a key.
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _write_secret_updates(updates: dict[str, str | None]) -> None:
    if not updates:
        return
    if not updates.keys() <= _SECRET_KEYS:
        raise DataAccessDenied("[BLOCKED] Web 只允许写入已登记的 provider key")
    normalized: dict[str, str | None] = {}
    for key, value in updates.items():
        if value is None:
            normalized[key] = None
            continue
        if not isinstance(value, str) or not value or len(value) > 8192:
            raise DataAccessDenied(f"[BLOCKED] {key} 长度非法")
        if any(ord(character) < 32 for character in value):
            raise DataAccessDenied(f"[BLOCKED] {key} 不得含控制字符")
        normalized[key] = value

    retained = [
        line for line in _read_env_lines() if _dotenv_assignment_key(line) not in normalized
    ]
    for key in sorted(normalized):
        value = normalized[key]
        if value is not None:
            retained.append(f"{key}={_dotenv_quote(value)}")
    blob = ("\n".join(retained).rstrip() + "\n").encode("utf-8") if retained else b""
    if len(blob) > _MAX_ENV_BYTES:
        raise DataAccessDenied("[BLOCKED] .env 超过大小上限")
    _ENV_PATH.parent.mkdir(parents=True, exist_ok=True)
    if _ENV_PATH.parent.is_symlink():
        raise DataAccessDenied("[BLOCKED] .env 父目录不得是符号链接")
    descriptor, temporary_name = tempfile.mkstemp(prefix=".env-update-", dir=_ENV_PATH.parent)
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        if _ENV_PATH.exists() or _ENV_PATH.is_symlink():
            item = _ENV_PATH.lstat()
            if stat.S_ISLNK(item.st_mode) or not stat.S_ISREG(item.st_mode) or item.st_nlink != 1:
                raise DataAccessDenied("[BLOCKED] .env 目标不安全")
        os.replace(temporary, _ENV_PATH)
        os.chmod(_ENV_PATH, 0o600)
    finally:
        if temporary.exists():
            temporary.unlink()

    for key, value in normalized.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


async def get() -> dict[str, object]:
    """Return safe preferences and credential presence only, never values."""
    return {
        "settings": _read_settings(),
        "env": _env_status(),
        "persistence": "LOCAL_WRITE_ONLY_SECRETS",
        "editable_keys": sorted(_ALLOWED_KEYS),
        "editable_secret_keys": sorted(_SECRET_KEYS),
        "secrets_editable": True,
        "secret_values_returned": False,
    }


async def set(
    payload: dict[str, object], *, fields_set: set[str] | None = None
) -> dict[str, object]:
    """Patch preferences and write-only credentials without ever returning them."""
    supplied = fields_set if fields_set is not None else frozenset(payload)
    unknown = supplied - {*_ALLOWED_KEYS, "secret_updates"}
    if unknown:
        raise DataAccessDenied("[BLOCKED] 设置请求包含未授权字段")
    settings = _read_settings()
    for key in _ALLOWED_KEYS:
        if key not in supplied:
            continue
        value = payload.get(key)
        if value is None:
            settings.pop(key, None)
        else:
            settings[key] = value
    _write_settings(_validate(settings))
    updates = payload.get("secret_updates", {})
    if not isinstance(updates, dict):
        raise DataAccessDenied("[BLOCKED] secret_updates 必须是 mapping")
    _write_secret_updates(updates)
    return await get()


__all__ = ["get", "set"]
