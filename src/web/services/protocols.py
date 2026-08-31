"""Owner-operated draft, validation, sealing and immutable protocol revision."""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from src.research_protocol import (
    PROTOCOLS_DIR,
    ProtocolIntegrityError,
    from_yaml,
    protocol_from_dict,
    protocol_path,
    validate_protocol,
)
from src.research_protocol.io import HEADER_TEMPLATE, _yaml_dump
from src.research_protocol.store import revise_protocol, seal_draft

_CANONICAL_RE = re.compile(r"^(?P<version>\d+\.\d+\.\d+)_(?P<hash>[0-9a-f]{64})\.yaml$")
_MAX_DRAFT_BYTES = 512 * 1024


class ProtocolServiceError(ValueError):
    """A Web protocol operation was ambiguous, stale, or unsafe."""


def _issues(protocol, *, require_decided: bool = False) -> list[dict[str, str]]:
    return [
        {"path": item.path, "message": item.message}
        for item in validate_protocol(protocol, require_decided=require_decided)
    ]


def _safe_file_bytes(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ProtocolServiceError("协议草案无法安全读取") from exc
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_size > _MAX_DRAFT_BYTES
        ):
            raise ProtocolServiceError("协议草案必须是有界、单链接普通文件")
        payload = os.read(descriptor, _MAX_DRAFT_BYTES + 1)
        after = os.fstat(descriptor)
        identity = lambda item: (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns)
        if len(payload) > _MAX_DRAFT_BYTES or identity(before) != identity(after):
            raise ProtocolServiceError("协议草案读取期间发生变化")
        return payload
    finally:
        os.close(descriptor)


def _revision(path: Path) -> str:
    return hashlib.sha256(_safe_file_bytes(path)).hexdigest()


@contextmanager
def _draft_lock() -> Iterator[None]:
    PROTOCOLS_DIR.mkdir(parents=True, exist_ok=True)
    if PROTOCOLS_DIR.is_symlink():
        raise ProtocolServiceError("协议目录不得是符号链接")
    lock_path = PROTOCOLS_DIR / ".web-drafts.lock"
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(lock_path, flags, 0o600)
    try:
        item = os.fstat(descriptor)
        if not stat.S_ISREG(item.st_mode) or item.st_nlink != 1:
            raise ProtocolServiceError("协议草案锁不安全")
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _serialize(protocol) -> bytes:
    payload = protocol.to_dict()
    header = HEADER_TEMPLATE.format(**payload)
    encoded = (header + _yaml_dump(payload)).encode("utf-8")
    if len(encoded) > _MAX_DRAFT_BYTES:
        raise ProtocolServiceError("协议草案超过大小上限")
    return encoded


def _replace_draft(protocol, *, expected_revision: str | None) -> tuple[Path, str]:
    target = protocol_path(protocol.name)
    blob = _serialize(protocol)
    with _draft_lock():
        exists = target.exists() or target.is_symlink()
        if exists:
            current = _revision(target)
            if expected_revision is None or current != expected_revision:
                raise ProtocolServiceError("协议草案已变化；请刷新后再保存")
        elif expected_revision is not None:
            raise ProtocolServiceError("新草案不得携带 expected_revision")
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{protocol.name}-", dir=target.parent
        )
        temporary = Path(temporary_name)
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(blob)
                stream.flush()
                os.fsync(stream.fileno())
            if exists and _revision(target) != expected_revision:
                raise ProtocolServiceError("协议草案在保存期间发生变化")
            os.replace(temporary, target)
            os.chmod(target, 0o600)
        finally:
            if temporary.exists():
                temporary.unlink()
    return target, hashlib.sha256(blob).hexdigest()


def _draft_item(path: Path) -> dict[str, Any]:
    protocol = from_yaml(path)
    return {
        "name": protocol.name,
        "version": protocol.version,
        "sealed": False,
        "draft_revision": _revision(path),
        "protocol": protocol.to_dict(),
        "structural_issues": _issues(protocol),
        "seal_issues": _issues(protocol, require_decided=True),
    }


def _versions(name: str) -> list[dict[str, Any]]:
    protocol_path(name)
    directory = PROTOCOLS_DIR / name
    if not directory.exists():
        return []
    if directory.is_symlink() or not directory.is_dir():
        raise ProtocolServiceError("canonical 协议目录不安全")
    result: list[dict[str, Any]] = []
    for path in directory.glob("*.yaml"):
        match = _CANONICAL_RE.fullmatch(path.name)
        if match is None or path.is_symlink():
            raise ProtocolServiceError("canonical 协议文件名或路径不安全")
        protocol = from_yaml(path)
        if protocol.name != name or protocol.content_hash != match.group("hash"):
            raise ProtocolServiceError("canonical 协议身份不一致")
        result.append(
            {
                "name": name,
                "version": protocol.version,
                "content_hash": protocol.content_hash,
                "parent_content_hash": protocol.parent_content_hash,
                "author": protocol.author,
                "created_at": protocol.created_at,
                "protocol": protocol.to_dict(),
            }
        )
    result.sort(key=lambda item: tuple(int(part) for part in item["version"].split(".")))
    return result


async def list_all() -> dict[str, Any]:
    drafts: list[dict[str, Any]] = []
    if PROTOCOLS_DIR.exists():
        if PROTOCOLS_DIR.is_symlink():
            raise ProtocolServiceError("协议目录不得是符号链接")
        for path in sorted(PROTOCOLS_DIR.glob("*.yaml")):
            if path.is_symlink():
                raise ProtocolServiceError("协议草案不得是符号链接")
            item = _draft_item(path)
            drafts.append({key: value for key, value in item.items() if key != "protocol"})
    names = {item["name"] for item in drafts}
    (
        names.update(
            path.name
            for path in PROTOCOLS_DIR.iterdir()
            if path.is_dir()
            and not path.is_symlink()
            and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", path.name)
        )
        if PROTOCOLS_DIR.exists()
        else None
    )
    versions = {name: _versions(name) for name in sorted(names)}
    return {
        "drafts": drafts,
        "versions": {
            name: [
                {key: value for key, value in item.items() if key != "protocol"} for item in items
            ]
            for name, items in versions.items()
        },
    }


async def get_draft(name: str) -> dict[str, Any]:
    path = protocol_path(name)
    if not path.is_file() or path.is_symlink():
        raise ProtocolServiceError(f"协议草案不存在: {name}")
    item = _draft_item(path)
    item["versions"] = _versions(name)
    return item


async def validate_payload(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        protocol = protocol_from_dict(dict(payload))
    except (TypeError, ValueError) as exc:
        raise ProtocolServiceError(f"协议字段无法构造: {exc}") from None
    if protocol.name != name:
        raise ProtocolServiceError("请求名称与协议 name 不一致")
    return {
        "name": name,
        "protocol": protocol.to_dict(),
        "structural_issues": _issues(protocol),
        "seal_issues": _issues(protocol, require_decided=True),
        "structurally_valid": not _issues(protocol),
        "seal_ready": not _issues(protocol, require_decided=True),
    }


async def save_draft(
    name: str,
    payload: dict[str, Any],
    *,
    expected_revision: str | None,
) -> dict[str, Any]:
    validated = await validate_payload(name, payload)
    if validated["structural_issues"]:
        raise ProtocolServiceError("协议结构校验失败，未保存")
    protocol = protocol_from_dict(dict(payload))
    if (
        protocol.version != "0.0.0"
        or protocol.content_hash
        or protocol.parent_content_hash
        or protocol.created_at
        or protocol.author
    ):
        raise ProtocolServiceError("草案元数据必须保持未封存状态")
    _path, revision = _replace_draft(protocol, expected_revision=expected_revision)
    return {**validated, "saved": True, "draft_revision": revision}


async def seal(name: str, *, author: str, expected_revision: str) -> dict[str, Any]:
    draft = protocol_path(name)
    if not draft.is_file() or draft.is_symlink():
        raise ProtocolServiceError("待封存草案不存在")
    if _revision(draft) != expected_revision:
        raise ProtocolServiceError("协议草案已变化；请刷新后再封存")
    try:
        target = seal_draft(draft, author=author, root=PROTOCOLS_DIR)
    except (ProtocolIntegrityError, ValueError) as exc:
        raise ProtocolServiceError(str(exc)) from None
    protocol = from_yaml(target)
    return {
        "sealed": True,
        "name": protocol.name,
        "version": protocol.version,
        "content_hash": protocol.content_hash,
        "author": protocol.author,
        "created_at": protocol.created_at,
    }


async def revise(
    name: str,
    *,
    base_content_hash: str,
    patch: dict[str, Any],
    author: str,
    bump: str,
) -> dict[str, Any]:
    versions = _versions(name)
    selected = next(
        (item for item in versions if item["content_hash"] == base_content_hash),
        None,
    )
    if selected is None:
        raise ProtocolServiceError("修订基线不存在")
    base = PROTOCOLS_DIR / name / f"{selected['version']}_{base_content_hash}.yaml"
    try:
        target = revise_protocol(base, patch, author=author, bump=bump, root=PROTOCOLS_DIR)
    except (ProtocolIntegrityError, ValueError) as exc:
        raise ProtocolServiceError(str(exc)) from None
    protocol = from_yaml(target)
    return {
        "sealed": True,
        "revised": True,
        "name": protocol.name,
        "version": protocol.version,
        "content_hash": protocol.content_hash,
        "parent_content_hash": protocol.parent_content_hash,
        "author": protocol.author,
        "created_at": protocol.created_at,
    }


__all__ = [
    "ProtocolServiceError",
    "get_draft",
    "list_all",
    "revise",
    "save_draft",
    "seal",
    "validate_payload",
]
