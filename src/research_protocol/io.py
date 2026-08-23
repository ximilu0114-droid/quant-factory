"""Fail-closed YAML I/O for immutable ResearchProtocol records."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from .hash import assign_version, compute_content_hash
from .types import ResearchProtocol

PathLike = str | Path
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


class ProtocolIntegrityError(ValueError):
    """Raised when a protocol file is ambiguous, malformed, or tampered."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader variant that rejects YAML duplicate keys."""


def _construct_mapping(loader: _UniqueKeyLoader, node, deep: bool = False):
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ProtocolIntegrityError(f"协议 YAML 包含重复键: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)


HEADER_TEMPLATE = """# QuantFactory ResearchProtocol (PLAN §7 M0)
# name: {name}
# version: {version}
# content_hash: {content_hash}
# parent_content_hash: {parent_content_hash}
# created_at: {created_at}
# author: {author}
#
# Immutable record: do not edit a sealed file in place. Create a child version
# through ``python -m cli.protocol revise`` so version and hashes remain auditable.
"""


def _yaml_dump(payload: dict[str, Any]) -> str:
    return yaml.safe_dump(
        payload,
        sort_keys=True,
        allow_unicode=True,
        default_flow_style=False,
        width=120,
    )


def write_draft(protocol: ResearchProtocol, path: PathLike) -> Path:
    """Write an explicit unsealed ``0.0.0`` draft without overwriting a file."""
    _assert_record_integrity(protocol)
    if protocol.content_hash:
        raise ProtocolIntegrityError("草案必须为未封存记录")
    return _write_record(protocol, path)


def to_yaml(
    protocol: ResearchProtocol,
    path: PathLike,
    *,
    author: str = "",
    bump: str = "patch",
) -> Path:
    """Seal and write an initial immutable protocol version.

    Generic YAML output is intentionally root-only. Persisting a child record
    requires canonical-parent authentication and is exclusively handled by the
    version store.
    """
    sealed = assign_version(protocol, author=author, bump=bump)
    if sealed.version != "0.0.1" or sealed.parent_content_hash:
        raise ProtocolIntegrityError("通用 to_yaml 不得写入协议修订；请使用 store.revise_protocol")
    return _write_verified_record(sealed, path)


def _write_verified_record(protocol: ResearchProtocol, path: PathLike) -> Path:
    """Write a verified sealed record for the canonical store."""
    _assert_record_integrity(protocol)
    if not protocol.content_hash:
        raise ProtocolIntegrityError("版本存储只能写入已封存协议")
    # Import lazily to avoid the validation -> hash import cycle.
    from .validation import assert_research_ready

    assert_research_ready(protocol)
    return _write_record(protocol, path)


def _write_record(protocol: ResearchProtocol, path: PathLike) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    header = HEADER_TEMPLATE.format(**protocol.to_dict())
    blob = header + _yaml_dump(protocol.to_dict())
    try:
        with target.open("x", encoding="utf-8") as stream:
            stream.write(blob)
    except FileExistsError as exc:
        raise ProtocolIntegrityError(f"拒绝覆盖已有协议文件: {target}") from exc
    return target


def from_yaml(path: PathLike) -> ResearchProtocol:
    """Load a draft or verify every byte represented by a sealed record."""
    target = Path(path)
    raw = read_yaml_mapping(target)
    try:
        protocol = protocol_from_dict(raw)
    except (TypeError, ValueError) as exc:
        raise ProtocolIntegrityError(f"协议字段无法构造: {target}: {exc}") from exc

    _assert_record_integrity(protocol, target=target)
    return protocol


def _assert_record_integrity(
    protocol: ResearchProtocol,
    *,
    target: Path | None = None,
) -> None:
    """Validate the self-contained invariants of one draft or sealed record."""
    location = f" {target}" if target is not None else ""
    if not _SEMVER_RE.fullmatch(protocol.version):
        raise ProtocolIntegrityError(f"协议{location} 的 version 非法: {protocol.version!r}")

    declared_hash = protocol.content_hash
    if not declared_hash:
        if protocol.version != "0.0.0":
            raise ProtocolIntegrityError("未封存协议的 version 必须是 0.0.0")
        if protocol.parent_content_hash:
            raise ProtocolIntegrityError("未封存协议不得声明 parent_content_hash")
        return

    if not _HASH_RE.fullmatch(declared_hash):
        raise ProtocolIntegrityError(f"协议{location} 的 content_hash 必须是完整 SHA-256")
    if protocol.version == "0.0.0":
        raise ProtocolIntegrityError("已封存协议不得使用 version=0.0.0")
    if protocol.version == "0.0.1":
        if protocol.parent_content_hash:
            raise ProtocolIntegrityError("首版协议的 parent_content_hash 必须为空")
    elif not _HASH_RE.fullmatch(protocol.parent_content_hash):
        raise ProtocolIntegrityError(f"协议{location} 的 parent_content_hash 必须是完整 SHA-256")
    if protocol.parent_content_hash == declared_hash:
        raise ProtocolIntegrityError("协议不得将自身 content_hash 声明为 parent_content_hash")

    computed_hash = compute_content_hash(protocol)
    if declared_hash != computed_hash:
        raise ProtocolIntegrityError(
            f"[PLAN M0] 协议{location} 的 content_hash 与内容不一致 "
            f"(declared={declared_hash} computed={computed_hash})"
        )


def read_yaml_mapping(path: PathLike) -> dict[str, Any]:
    """Read one YAML mapping with safe types and duplicate-key rejection."""
    target = Path(path)
    try:
        raw = yaml.load(target.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ProtocolIntegrityError(f"协议 YAML 无法解析: {target}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProtocolIntegrityError(f"协议 yaml 根必须是 dict: {target}")
    return raw


def protocol_from_dict(data: dict[str, Any]) -> ResearchProtocol:
    """Construct a typed protocol from a mapping; unknown fields are rejected."""
    from .types import (
        Benchmark,
        CapitalPolicy,
        CostProfile,
        ExecutionTiming,
        HumanApproval,
        LiquidityFloor,
        OOSWindow,
        PromotionGate,
        TrialBudget,
        TurnoverCap,
    )

    nested_map = {
        "benchmark": Benchmark,
        "capital_policy": CapitalPolicy,
        "cost": CostProfile,
        "execution": ExecutionTiming,
        "human_approval": HumanApproval,
        "liquidity_floor": LiquidityFloor,
        "locked_oos_window": OOSWindow,
        "promotion_gate": PromotionGate,
        "trial_budget": TrialBudget,
        "turnover_cap": TurnoverCap,
    }
    kwargs = dict(data)
    for key, cls in nested_map.items():
        if key in kwargs and isinstance(kwargs[key], dict):
            kwargs[key] = cls(**kwargs[key])
    return ResearchProtocol(**kwargs)
