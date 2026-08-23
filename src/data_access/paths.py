"""Side-effect-free path helpers for the data-access subsystem."""

from __future__ import annotations

from pathlib import Path

from src.utils.paths import LOGS_DIR


def default_audit_path(base_dir: str | Path = LOGS_DIR) -> Path:
    """Return the default audit database path without creating it."""
    return Path(base_dir) / "data_access.sqlite3"
