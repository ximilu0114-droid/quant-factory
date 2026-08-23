"""Canonical immutable on-disk version store for ResearchProtocol records."""

from __future__ import annotations

import fcntl
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

from .hash import ProtocolVersionError, _assign_child_version, assign_version, bump_version
from .io import (
    ProtocolIntegrityError,
    _write_verified_record,
    from_yaml,
    protocol_from_dict,
)
from .paths import PROTOCOLS_DIR, protocol_path
from .types import ResearchProtocol
from .validation import assert_research_ready

_SEMVER_TEXT = r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
_SEMVER_RE = re.compile(rf"^{_SEMVER_TEXT}$")
_CANONICAL_FILENAME_RE = re.compile(
    rf"^(?P<version>{_SEMVER_TEXT})_(?P<content_hash>[0-9a-f]{{64}})\.yaml$"
)
_PROTECTED_PATCH_FIELDS = frozenset(
    {"name", "version", "content_hash", "parent_content_hash", "created_at", "author"}
)
_LOCKED_CAMPAIGN_FIELDS = frozenset({"locked_oos_window"})


@dataclass(frozen=True)
class _StoredArtifact:
    path: Path
    protocol: ResearchProtocol
    version_key: tuple[int, int, int]


def versioned_protocol_path(
    protocol: ResearchProtocol,
    *,
    root: Path = PROTOCOLS_DIR,
) -> Path:
    """Return the canonical immutable path for a sealed protocol."""
    if not protocol.content_hash:
        raise ProtocolIntegrityError("未封存协议没有版本存储路径")
    if not _SEMVER_RE.fullmatch(protocol.version) or protocol.version == "0.0.0":
        raise ProtocolIntegrityError(f"已封存协议版本非法: {protocol.version!r}")
    if not re.fullmatch(r"[0-9a-f]{64}", protocol.content_hash):
        raise ProtocolIntegrityError("已封存协议必须使用完整 SHA-256")
    # Reuse the central name/path validation without depending on its root.
    protocol_path(protocol.name)
    return Path(root) / protocol.name / f"{protocol.version}_{protocol.content_hash}.yaml"


def seal_draft(
    draft_path: str | Path,
    *,
    author: str,
    root: Path = PROTOCOLS_DIR,
) -> Path:
    """Validate, seal, and store a complete unsealed draft as version 0.0.1."""
    draft = from_yaml(draft_path)
    if draft.content_hash:
        raise ProtocolIntegrityError("输入已封存；修改请使用 revise")
    try:
        sealed = assign_version(draft, author=author)
    except ProtocolVersionError as exc:
        raise ProtocolIntegrityError(str(exc)) from exc
    assert_research_ready(sealed)

    with _store_lock(root, sealed.name):
        if _load_canonical_chain(sealed.name, root=root, allow_empty=True):
            raise ProtocolIntegrityError(
                f"协议 {sealed.name} 已有 canonical 版本链，拒绝重新封存首版"
            )
        target = versioned_protocol_path(sealed, root=root)
        return _write_verified_record(sealed, target)


def revise_protocol(
    base_path: str | Path,
    patch: dict[str, Any],
    *,
    author: str,
    bump: str = "patch",
    root: Path = PROTOCOLS_DIR,
) -> Path:
    """Patch the canonical latest artifact and append exactly one child version."""
    if not isinstance(patch, dict):
        raise ProtocolIntegrityError("修订补丁必须是 mapping")
    name, supplied_path = _locate_store_artifact(base_path, root=root)

    with _store_lock(root, name):
        chain = _load_canonical_chain(name, root=root)
        latest = chain[-1]
        if supplied_path != latest.path.resolve(strict=True):
            raise ProtocolIntegrityError(
                "修订基线不是当前最新 canonical artifact，拒绝从旧版本分叉"
            )
        base = latest.protocol
        assert_research_ready(base)

        locked_campaign_fields = sorted(_LOCKED_CAMPAIGN_FIELDS.intersection(patch))
        if locked_campaign_fields:
            raise ProtocolIntegrityError(
                "已封存研究批次的 locked_oos_window 不得修订；"
                "如需选择新的 OOS 区间，请创建新的协议草案/研究批次"
            )

        protected = sorted(_PROTECTED_PATCH_FIELDS.intersection(patch))
        if protected:
            raise ProtocolIntegrityError(f"修订补丁不得修改元数据字段: {protected}")

        merged = _deep_merge(base.to_dict(), patch)
        candidate = protocol_from_dict(merged)
        # Candidate metadata must describe the authenticated base exactly. The
        # child constructor derives all new metadata from ``base`` itself.
        candidate = replace(
            candidate,
            version=base.version,
            content_hash=base.content_hash,
            parent_content_hash=base.parent_content_hash,
            created_at=base.created_at,
            author=base.author,
        )
        try:
            revised = _assign_child_version(base, candidate, author=author, bump=bump)
        except (ProtocolVersionError, ValueError) as exc:
            raise ProtocolIntegrityError(str(exc)) from exc
        assert_research_ready(revised)
        _assert_child_of(revised, base)
        _assert_version_available(revised, root=root)
        return _write_verified_record(
            revised,
            versioned_protocol_path(revised, root=root),
        )


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in patch.items():
        if key not in result:
            raise ProtocolIntegrityError(f"补丁包含未知字段: {key}")
        if isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _version_key(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.fullmatch(version)
    if match is None:
        raise ProtocolIntegrityError(f"非法 semver: {version!r}")
    return tuple(int(part) for part in match.groups())


def _load_canonical_chain(
    name: str,
    *,
    root: Path,
    allow_empty: bool = False,
) -> list[_StoredArtifact]:
    """Load and authenticate every artifact in one linear canonical chain."""
    protocol_path(name)
    directory = Path(root) / name
    if directory.is_symlink():
        raise ProtocolIntegrityError(f"canonical 协议目录不得是符号链接: {directory}")
    paths = sorted(directory.glob("*.yaml")) if directory.exists() else []
    if not paths:
        if allow_empty:
            return []
        raise ProtocolIntegrityError(f"协议 {name} 没有 canonical 版本")

    artifacts: list[_StoredArtifact] = []
    seen_versions: set[str] = set()
    for path in paths:
        if path.is_symlink():
            raise ProtocolIntegrityError(f"canonical 协议文件不得是符号链接: {path}")
        filename = _CANONICAL_FILENAME_RE.fullmatch(path.name)
        if filename is None:
            raise ProtocolIntegrityError(f"canonical 协议文件名非法: {path.name}")
        file_version = filename.group("version")
        file_hash = filename.group("content_hash")
        if file_version in seen_versions:
            raise ProtocolIntegrityError(
                f"协议 {name} 的版本 {file_version} 存在多个 hash，拒绝分叉"
            )

        protocol = from_yaml(path)
        if protocol.name != name:
            raise ProtocolIntegrityError(
                f"canonical 路径名 {name!r} 与协议 name {protocol.name!r} 不一致"
            )
        if protocol.version != file_version:
            raise ProtocolIntegrityError(
                f"文件名版本 {file_version} 与内容版本 {protocol.version} 不一致"
            )
        if protocol.content_hash != file_hash:
            raise ProtocolIntegrityError(
                f"文件名 hash {file_hash} 与内容 hash {protocol.content_hash} 不一致"
            )
        expected_path = versioned_protocol_path(protocol, root=root)
        if path.resolve(strict=True) != expected_path.resolve(strict=True):
            raise ProtocolIntegrityError(f"协议文件不在 canonical 路径: {path}")

        seen_versions.add(file_version)
        artifacts.append(
            _StoredArtifact(
                path=path,
                protocol=protocol,
                version_key=_version_key(file_version),
            )
        )

    artifacts.sort(key=lambda artifact: artifact.version_key)
    first = artifacts[0]
    if first.protocol.version != "0.0.1" or first.protocol.parent_content_hash:
        raise ProtocolIntegrityError("canonical 版本链必须从无 parent 的 0.0.1 开始")
    for parent, child in pairwise(artifacts):
        _assert_child_of(child.protocol, parent.protocol)
    return artifacts


def _assert_child_of(child: ResearchProtocol, parent: ResearchProtocol) -> None:
    if child.parent_content_hash != parent.content_hash:
        raise ProtocolIntegrityError(
            f"版本 {child.version} 的 parent_content_hash 不指向直接前版 {parent.version}"
        )
    valid_successors = {
        bump_version(parent.version, "patch"),
        bump_version(parent.version, "minor"),
        bump_version(parent.version, "major"),
    }
    if child.version not in valid_successors:
        raise ProtocolIntegrityError(
            f"版本 {child.version} 不是直接前版 {parent.version} 的合法 semver bump"
        )


def _locate_store_artifact(base_path: str | Path, *, root: Path) -> tuple[str, Path]:
    """Resolve a supplied base only if it is a canonical store artifact path."""
    supplied = Path(base_path).expanduser()
    if supplied.is_symlink():
        raise ProtocolIntegrityError("修订基线不得通过符号链接引用")
    try:
        supplied_resolved = supplied.resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        raise ProtocolIntegrityError(f"修订基线不存在: {supplied}") from exc
    if not supplied_resolved.is_file():
        raise ProtocolIntegrityError(f"修订基线不是文件: {supplied}")

    root_resolved = Path(root).expanduser().resolve()
    try:
        relative = supplied_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ProtocolIntegrityError("修订基线必须位于 canonical store 内") from exc
    if len(relative.parts) != 2:
        raise ProtocolIntegrityError("修订基线路径必须为 <store>/<name>/<version>_<hash>.yaml")
    name, filename = relative.parts
    protocol_path(name)
    if _CANONICAL_FILENAME_RE.fullmatch(filename) is None:
        raise ProtocolIntegrityError(f"canonical 协议文件名非法: {filename}")
    directory = Path(root) / name
    if directory.is_symlink():
        raise ProtocolIntegrityError(f"canonical 协议目录不得是符号链接: {directory}")
    return name, supplied_resolved


def _assert_version_available(protocol: ResearchProtocol, *, root: Path) -> None:
    directory = Path(root) / protocol.name
    collisions = list(directory.glob(f"{protocol.version}_*.yaml"))
    if collisions:
        raise ProtocolIntegrityError(
            f"协议 {protocol.name} 的版本 {protocol.version} 已存在，拒绝分叉或覆盖"
        )


@contextmanager
def _store_lock(root: Path, name: str) -> Iterator[None]:
    """Serialize seal/revise operations for one protocol name."""
    protocol_path(name)
    directory = Path(root) / name
    if directory.exists() and directory.is_symlink():
        raise ProtocolIntegrityError(f"canonical 协议目录不得是符号链接: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / ".store.lock"
    if lock_path.is_symlink():
        raise ProtocolIntegrityError(f"store lock 不得是符号链接: {lock_path}")
    with lock_path.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
