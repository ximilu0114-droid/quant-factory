"""Process-local configuration for the single-user Web runtime."""

from __future__ import annotations

import stat
from pathlib import Path

from src.data_access import AuditLedger, default_audit_path

_data_audit_ledger: Path | None = None
_authenticated_ledger: AuditLedger | None = None
_authenticated_ledger_path: Path | None = None


def configure_data_audit_ledger(value: str | Path | None) -> Path:
    """Select one existing append-only ledger before the Web app starts."""
    global _authenticated_ledger, _authenticated_ledger_path, _data_audit_ledger
    _authenticated_ledger = None
    _authenticated_ledger_path = None
    if value is None:
        _data_audit_ledger = None
        return data_audit_ledger_path()
    try:
        candidate = Path(value).expanduser().absolute()
        item = candidate.lstat()
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError("data audit ledger 不存在或路径非法") from exc
    if stat.S_ISLNK(item.st_mode) or not stat.S_ISREG(item.st_mode):
        raise ValueError("data audit ledger 必须是现有普通文件且不得为符号链接")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError("data audit ledger 无法解析") from exc
    if resolved != candidate:
        raise ValueError("data audit ledger 路径不得经过符号链接")
    _data_audit_ledger = resolved
    return resolved


def data_audit_ledger_path() -> Path:
    """Return the explicit Web ledger, or the unchanged repository default."""
    return _data_audit_ledger or default_audit_path().expanduser().absolute()


def data_audit_snapshot_ids() -> frozenset[str]:
    """Return snapshot IDs authenticated by the ledger bound to this process."""
    global _authenticated_ledger, _authenticated_ledger_path
    selected = data_audit_ledger_path()
    if _authenticated_ledger is None or _authenticated_ledger_path != selected:
        _authenticated_ledger = AuditLedger(selected)
        _authenticated_ledger_path = selected
    return _authenticated_ledger.published_snapshot_ids()


def data_audit_ledger_name() -> str:
    """Expose only the selected ledger basename to the local UI."""
    return data_audit_ledger_path().name
