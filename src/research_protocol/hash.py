"""M0 ResearchProtocol 的内容哈希与版本管理。

设计：
- ``compute_content_hash(protocol)``：序列化协议（去掉 ``content_hash``、
  ``version``、``created_at``、``author`` 字段，因为这些是元信息而不是
  内容本身）→ SHA-256 → 取前 16 个 hex 字符。
- ``assign_version(protocol, *, bump="patch")``：返回新 ``ResearchProtocol``
  实例，更新 ``content_hash``、``version``、``created_at``。``version``
  默认 semver ``"0.0.1"`` 起，``bump="minor|major"`` 提升。
- 同字段同 hash：往返一致。改一字段 hash 必变。
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, replace
from datetime import datetime
from typing import Any

from .types import ResearchProtocol


# 元信息字段：不参与 hash 计算（避免 created_at 微小变动就让 hash 翻篇）
_META_FIELDS: frozenset[str] = frozenset({
    "content_hash", "version", "created_at", "author",
})


def compute_content_hash(protocol: ResearchProtocol) -> str:
    """计算协议内容哈希（16 字符 hex）。

    算法：把 protocol 转为 dict，去掉元信息字段，JSON 序列化（sorted keys
    + ensure_ascii=False + 默认值），SHA-256，取前 16 hex。
    """
    d = protocol.to_dict()
    for k in _META_FIELDS:
        d.pop(k, None)
    import json
    blob = json.dumps(d, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def assign_version(
    protocol: ResearchProtocol,
    *,
    author: str = "",
    bump: str = "patch",
) -> ResearchProtocol:
    """返回新 ResearchProtocol 实例，version / hash / created_at 全部更新。

    Args:
        protocol: 源协议
        author: 签字人 / 创建者（写入元信息）
        bump: "patch" | "minor" | "major"，仅在没有显式 version 时生效；
            若已存在 version 则保持不变（让用户显式升级）。

    Returns:
        新的不可变 ResearchProtocol 实例。
    """
    new_hash = compute_content_hash(protocol)
    if not protocol.version or protocol.version == "0.0.0":
        new_version = "0.0.1"
    else:
        new_version = protocol.version  # 内容已由 hash 表达，version 保持
    return replace(
        protocol,
        version=new_version,
        content_hash=new_hash,
        created_at=datetime.now().isoformat(timespec="seconds"),
        author=author or protocol.author,
    )
