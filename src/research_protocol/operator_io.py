"""Strict public-document I/O for local research certification operators."""

from __future__ import annotations

import base64
import json
import math
import os
import stat
from collections.abc import Mapping
from pathlib import Path

from src.data_access.fs_safety import assert_trusted_creation_boundary
from src.productization.lifecycle import ApprovalRole, LifecycleTrustPolicy

MAX_OPERATOR_JSON_BYTES = 8 * 1024 * 1024


class ResearchOperatorInputError(ValueError):
    """An operator document is ambiguous, unsafe to read, or incomplete."""


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ResearchOperatorInputError("JSON 含重复字段")
        result[key] = value
    return result


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ResearchOperatorInputError("JSON 禁止非有限数")
    return result


def _reject_constant(value: str) -> object:
    raise ResearchOperatorInputError("JSON 禁止非有限数")


def read_operator_json(path: str | Path, *, label: str) -> dict[str, object]:
    """Read a bounded regular file once, verify its identity, and reject ambiguous JSON."""
    candidate = Path(path).expanduser().absolute()
    assert_trusted_creation_boundary(candidate.parent, label=label)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(candidate, flags)
    except OSError as exc:
        raise ResearchOperatorInputError(f"{label} 无法安全读取") from exc
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_size > MAX_OPERATOR_JSON_BYTES
            or before.st_uid not in {0, os.geteuid()}
            or before.st_mode & 0o022
        ):
            raise ResearchOperatorInputError(f"{label} 必须是受信任的有界单链接普通文件")
        chunks: list[bytes] = []
        size = 0
        while size <= MAX_OPERATOR_JSON_BYTES:
            chunk = os.read(descriptor, min(1024 * 1024, MAX_OPERATOR_JSON_BYTES + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        after = os.fstat(descriptor)
        identity = lambda item: (
            item.st_dev,
            item.st_ino,
            item.st_size,
            item.st_mtime_ns,
            item.st_ctime_ns,
        )
        if (
            size > MAX_OPERATOR_JSON_BYTES
            or size != after.st_size
            or identity(before) != identity(after)
        ):
            raise ResearchOperatorInputError(f"{label} 读取时发生变化或超出大小上限")
    finally:
        os.close(descriptor)
    try:
        payload = json.loads(
            b"".join(chunks).decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ResearchOperatorInputError(f"{label} 不是严格 UTF-8 JSON object") from exc
    if not isinstance(payload, dict):
        raise ResearchOperatorInputError(f"{label} 顶层必须是 JSON object")
    return payload


def write_operator_json(path: str | Path, payload: Mapping[str, object]) -> Path:
    """Create one reviewable public document without overwriting an existing file."""
    candidate = Path(path).expanduser().absolute()
    assert_trusted_creation_boundary(candidate.parent, label="research output")
    encoded = (
        json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    if len(encoded) > MAX_OPERATOR_JSON_BYTES:
        raise ResearchOperatorInputError("research output 超出有界 JSON 大小")
    descriptor = os.open(
        candidate,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    return candidate


def lifecycle_public_policy_from_dict(payload: Mapping[str, object]) -> LifecycleTrustPolicy:
    """Parse the existing public lifecycle schema without depending on Web services."""
    if (
        set(payload) != {"schema_version", "keys"}
        or payload.get("schema_version") != "quantfactory.lifecycle-trust-policy-public.v1"
    ):
        raise ResearchOperatorInputError("lifecycle public trust policy 字段集或 schema 非法")
    entries = payload.get("keys")
    if not isinstance(entries, list) or not 5 <= len(entries) <= 32:
        raise ResearchOperatorInputError("lifecycle public trust policy 必须包含 5..32 个公钥")
    keys: dict[str, tuple[ApprovalRole, bytes]] = {}
    roles: set[ApprovalRole] = set()
    for entry in entries:
        if not isinstance(entry, Mapping) or set(entry) != {"key_id", "role", "public_key"}:
            raise ResearchOperatorInputError("lifecycle public trust key 字段集非法")
        key_id = entry["key_id"]
        if not isinstance(key_id, str) or key_id in keys:
            raise ResearchOperatorInputError("lifecycle public trust key_id 非法或重复")
        try:
            role = ApprovalRole(entry["role"])
            raw_key = entry["public_key"]
            if not isinstance(raw_key, str):
                raise TypeError("public key type")
            public_key = base64.b64decode(raw_key, validate=True)
        except (TypeError, ValueError) as exc:
            raise ResearchOperatorInputError("lifecycle role 或 base64 公钥非法") from exc
        keys[key_id] = (role, public_key)
        roles.add(role)
    if roles != set(ApprovalRole):
        raise ResearchOperatorInputError("lifecycle public trust policy 必须覆盖五种审批角色")
    return LifecycleTrustPolicy(keys)
