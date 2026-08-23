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
from .hash import ProtocolVersionError, assign_version, bump_version, compute_content_hash
from .io import (
    ProtocolIntegrityError,
    from_yaml,
    protocol_from_dict,
    read_yaml_mapping,
    to_yaml,
    write_draft,
)
from .paths import PROTOCOLS_DIR, default_protocol_path, ensure_dirs, protocol_path
from .runtime import (
    RunAuthorization,
    RunBlockedError,
    RunMode,
    RunPurpose,
    authorize_run,
    execute_authorized,
)
from .types import (
    TBD_USER_FIELDS,
    BacktestKernel,
    Benchmark,
    CapitalPolicy,
    CostProfile,
    ExecutionTiming,
    HumanApproval,
    LiquidityFloor,
    OOSWindow,
    PromotionGate,
    ResearchProtocol,
    TrialBudget,
    TurnoverCap,
    WebDeploymentScope,
)
from .validation import (
    ProtocolValidationError,
    ValidationIssue,
    assert_research_ready,
    assert_valid_protocol,
    validate_protocol,
)

__all__ = [
    "PROTOCOLS_DIR",
    "TBD_USER",
    "TBD_USER_FIELDS",
    "BacktestKernel",
    "Benchmark",
    "CapitalPolicy",
    "CostProfile",
    "ExecutionTiming",
    "HumanApproval",
    "LiquidityFloor",
    "OOSWindow",
    "PromotionGate",
    "ProtocolIntegrityError",
    "ProtocolValidationError",
    "ProtocolVersionError",
    "ResearchProtocol",
    "RunAuthorization",
    "RunBlockedError",
    "RunMode",
    "RunPurpose",
    "TrialBudget",
    "TurnoverCap",
    "ValidationIssue",
    "WebDeploymentScope",
    "assert_research_ready",
    "assert_valid_protocol",
    "assign_version",
    "authorize_run",
    "bump_version",
    "compute_content_hash",
    "default_protocol_path",
    "ensure_dirs",
    "execute_authorized",
    "find_undecided",
    "from_yaml",
    "is_decided",
    "is_tbd",
    "protocol_from_dict",
    "protocol_path",
    "read_yaml_mapping",
    "to_yaml",
    "validate_protocol",
    "write_draft",
]
