"""Shared filesystem trust checks for persistent data-access state."""

from __future__ import annotations

import os
import stat
from pathlib import Path


class UnsafeFilesystemBoundary(ValueError):
    """A path can be renamed or replaced by another OS identity."""


def assert_trusted_directory_ancestors(path: Path, *, label: str) -> None:
    """Require every canonical ancestor to be root/current-user controlled.

    Root-owned sticky shared directories such as ``/private/tmp`` are safe for
    owner-created children.  Non-sticky group/world-writable ancestors and any
    ancestor owned by an unrelated UID are rejected.
    """
    current = Path(path).resolve(strict=True)
    allowed_owners = {0, os.geteuid()}
    while True:
        item_stat = current.stat(follow_symlinks=False)
        if not stat.S_ISDIR(item_stat.st_mode):
            raise UnsafeFilesystemBoundary(f"{label} 祖先路径不是目录")
        if item_stat.st_uid not in allowed_owners:
            raise UnsafeFilesystemBoundary(f"{label} 存在非 root/当前用户持有的祖先目录")
        writable_by_others = bool(item_stat.st_mode & 0o022)
        sticky = bool(item_stat.st_mode & stat.S_ISVTX)
        if writable_by_others and not sticky:
            raise UnsafeFilesystemBoundary(f"{label} 存在可被其他 OS 身份替换的可写祖先目录")
        if current == current.parent:
            return
        current = current.parent


def assert_trusted_creation_boundary(path: Path, *, label: str) -> Path:
    """Validate the nearest existing ancestor before creating ``path``.

    User-owned symlink components are rejected.  Root-owned compatibility
    symlinks (for example macOS ``/var``) are resolved before applying the
    ancestor ownership and write-permission checks.
    """
    requested = Path(path).expanduser().absolute()
    current = Path(requested.anchor)
    for component in requested.parts[1:]:
        current /= component
        if not os.path.lexists(current):
            break
        item_stat = current.lstat()
        if stat.S_ISLNK(item_stat.st_mode) and item_stat.st_uid != 0:
            raise UnsafeFilesystemBoundary(f"{label} 存在用户可控 symlink")

    existing = requested
    while not os.path.lexists(existing):
        existing = existing.parent
    try:
        resolved = existing.resolve(strict=True)
    except OSError as exc:
        raise UnsafeFilesystemBoundary(f"{label} 的现存祖先无法解析") from exc
    if not resolved.is_dir():
        raise UnsafeFilesystemBoundary(f"{label} 的最近现存祖先不是目录")
    assert_trusted_directory_ancestors(resolved, label=label)
    return requested
