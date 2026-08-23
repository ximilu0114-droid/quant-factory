"""Path confinement helpers for the local Web read-only surface."""

from __future__ import annotations

from pathlib import Path


class UnsafeWebPath(ValueError):
    """Raised when a user-controlled path can leave its declared root."""


def resolve_descendant(root: Path, relative: str | Path) -> Path:
    """Resolve a relative path below ``root`` without following symlinks.

    Web being loopback-only is not a filesystem authorization boundary: local
    processes can call it too.  User-controlled report identifiers therefore
    remain relative, cannot contain parent traversal, and cannot pass through a
    symlink at any existing component.
    """
    raw_text = str(relative)
    candidate_relative = Path(relative)
    if not raw_text.strip() or raw_text in {".", ".."}:
        raise UnsafeWebPath("path must name a descendant")
    if candidate_relative.is_absolute() or ".." in candidate_relative.parts:
        raise UnsafeWebPath("absolute paths and parent traversal are forbidden")

    root_resolved = root.resolve(strict=False)
    if root.is_symlink():
        raise UnsafeWebPath("root cannot be a symlink")

    current = root
    for part in candidate_relative.parts:
        current = current / part
        if current.is_symlink():
            raise UnsafeWebPath("symlink traversal is forbidden")

    resolved = (root / candidate_relative).resolve(strict=False)
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise UnsafeWebPath("path leaves its declared root") from exc
    return resolved
