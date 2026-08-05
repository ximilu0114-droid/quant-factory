"""M0 ResearchProtocol 包。

公共 API：
- ``ResearchProtocol``（types）：不可变版本化协议
- ``TBD_USER`` / ``is_decided()`` / ``find_undecided()``（decisions）
- ``compute_content_hash()`` / ``assign_version()``（hash）
- ``from_yaml()`` / ``to_yaml()``（io）
- ``PROTOCOLS_DIR`` / ``default_protocol_path()``（paths）
"""
from __future__ import annotations

from .decisions import TBD_USER, find_undecided, is_decided, is_tbd
from .hash import assign_version, compute_content_hash
from .io import from_yaml, to_yaml
from .paths import PROTOCOLS_DIR, default_protocol_path, ensure_dirs, protocol_path
from .types import (
    BacktestKernel,
    Benchmark,
    CostProfile,
    ExecutionTiming,
    HumanApproval,
    LiquidityFloor,
    OOSWindow,
    PromotionGate,
    ResearchProtocol,
    TBD_USER_FIELDS,
    TrialBudget,
    TurnoverCap,
    WebDeploymentScope,
)

__all__ = [
    "BacktestKernel",
    "Benchmark",
    "CostProfile",
    "ExecutionTiming",
    "HumanApproval",
    "LiquidityFloor",
    "OOSWindow",
    "PROTOCOLS_DIR",
    "PromotionGate",
    "ResearchProtocol",
    "TBD_USER",
    "TBD_USER_FIELDS",
    "TrialBudget",
    "TurnoverCap",
    "WebDeploymentScope",
    "assign_version",
    "compute_content_hash",
    "default_protocol_path",
    "ensure_dirs",
    "find_undecided",
    "from_yaml",
    "is_decided",
    "is_tbd",
    "protocol_path",
    "to_yaml",
]
