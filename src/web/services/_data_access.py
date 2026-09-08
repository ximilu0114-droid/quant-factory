"""Fail-closed data-session checks shared by Web service entry points."""

from __future__ import annotations

from src.data_access import DataAccessDenied, DevDataSession


def require_dev_data_session(
    data_session: DevDataSession | None,
    *,
    operation: str,
) -> DevDataSession:
    """Return an explicitly injected DEV session or refuse before service I/O."""
    if not isinstance(data_session, DevDataSession):
        raise DataAccessDenied(f"Web {operation} 缺少显式 DEV data session")
    # Revalidate both signed, inode-bound root permits before callers may even
    # resolve a pool or invoke an expensive compute path.
    try:
        data_session.assert_strategy_execution_allowed()
        data_session.raw_root()
        data_session.qlib_root()
    except DataAccessDenied:
        raise
    except Exception as exc:
        raise DataAccessDenied(f"Web {operation} DEV data session 无效") from exc
    return data_session


def block_m0_data_write(*, operation: str) -> None:
    """Refuse RAW/Qlib mutation until the gateway has write permits."""
    raise DataAccessDenied(f"M0 Web {operation} 未实现可审计的 DEV 写入授权")
