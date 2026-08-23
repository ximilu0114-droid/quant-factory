"""ResearchProtocol record hashing and immutable semantic versioning."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from datetime import UTC, datetime

from .types import ResearchProtocol

_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


class ProtocolVersionError(ValueError):
    """Raised when a protocol cannot be sealed as an immutable new version."""


def compute_content_hash(protocol: ResearchProtocol) -> str:
    """Return the full SHA-256 of the complete record except the hash itself.

    Version, author acknowledgment, creation time, and parent hash are deliberately
    protected. ``author`` is provenance metadata, not a cryptographic signature.
    """
    payload = protocol.to_dict()
    payload.pop("content_hash", None)
    blob = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def assign_version(
    protocol: ResearchProtocol,
    *,
    author: str = "",
    bump: str = "patch",
) -> ResearchProtocol:
    """Seal an initial draft, or validate an already sealed record.

    This generic helper deliberately cannot create child revisions. A sealed
    record whose fields or signer changed is ambiguous: its carried hash is not
    proof that it came from the canonical store. Revisions must therefore go
    through :func:`src.research_protocol.store.revise_protocol`, which loads and
    verifies the complete canonical chain before calling the private child
    constructor below.
    """
    if bump not in {"patch", "minor", "major"}:
        raise ValueError(f"bump 必须是 patch/minor/major，实际 {bump!r}")

    if protocol.content_hash:
        if not _SEMVER_RE.fullmatch(protocol.version) or protocol.version == "0.0.0":
            raise ProtocolVersionError(f"已封存协议版本非法: {protocol.version!r}")
        if protocol.content_hash != compute_content_hash(protocol):
            raise ProtocolVersionError(
                "已封存协议内容或元数据已变更；修订必须基于 store 内 canonical latest"
            )
        if author and author.strip() != protocol.author:
            raise ProtocolVersionError("不得通过 assign_version 改写已封存协议的 author")
        return protocol

    signer = (author or protocol.author).strip()
    if not signer:
        raise ProtocolVersionError("封存协议必须提供非空 author")
    if protocol.version != "0.0.0":
        raise ProtocolVersionError("未封存草案的 version 必须是 0.0.0")
    if protocol.parent_content_hash:
        raise ProtocolVersionError("首版草案不得声明 parent_content_hash")

    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    unsigned = replace(
        protocol,
        version="0.0.1",
        content_hash="",
        parent_content_hash="",
        created_at=created_at,
        author=signer,
    )
    return replace(unsigned, content_hash=compute_content_hash(unsigned))


_REVISION_META_FIELDS = (
    "name",
    "version",
    "content_hash",
    "parent_content_hash",
    "created_at",
    "author",
)


def _assign_child_version(
    base: ResearchProtocol,
    candidate: ResearchProtocol,
    *,
    author: str,
    bump: str = "patch",
) -> ResearchProtocol:
    """Construct a child of a canonical base already authenticated by the store."""
    if bump not in {"patch", "minor", "major"}:
        raise ValueError(f"bump 必须是 patch/minor/major，实际 {bump!r}")
    if not base.content_hash or base.content_hash != compute_content_hash(base):
        raise ProtocolVersionError("修订基线未封存或内容哈希无效")
    if not _SEMVER_RE.fullmatch(base.version) or base.version == "0.0.0":
        raise ProtocolVersionError(f"修订基线版本非法: {base.version!r}")
    signer = author.strip()
    if not signer:
        raise ProtocolVersionError("修订协议必须提供非空 author")

    changed_meta = [
        field
        for field in _REVISION_META_FIELDS
        if getattr(candidate, field) != getattr(base, field)
    ]
    if changed_meta:
        raise ProtocolVersionError(f"修订候选的基线元数据不一致: {changed_meta}")
    if compute_content_hash(candidate) == base.content_hash:
        raise ProtocolVersionError("修订没有改变协议内容")

    unsigned = replace(
        candidate,
        version=bump_version(base.version, bump),
        content_hash="",
        parent_content_hash=base.content_hash,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        author=signer,
    )
    return replace(unsigned, content_hash=compute_content_hash(unsigned))


def bump_version(version: str, bump: str = "patch") -> str:
    """Return ``version`` incremented according to ``bump``."""
    match = _SEMVER_RE.fullmatch(version)
    if match is None:
        raise ValueError(f"非法 semver: {version!r}")
    if bump not in {"patch", "minor", "major"}:
        raise ValueError(f"bump 必须是 patch/minor/major，实际 {bump!r}")
    major, minor, patch = (int(part) for part in match.groups())
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"
