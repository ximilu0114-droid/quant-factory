"""Strict M9 delivery contracts with no broker or order-routing capability."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from src.strategy_factory.artifact import StrategyArtifact

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CODE_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,127}$")
_BUNDLE_LABEL_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")


class ProductizationContractError(ValueError):
    """An export/replay contract is incomplete, ambiguous, or inconsistent."""


def canonical_json(value: object) -> str:
    return json.dumps(
        normalize_json(value, "contract"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def content_hash(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def normalize_json(value: object, field: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProductizationContractError(f"{field} 禁止 NaN/Infinity")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ProductizationContractError(f"{field} key 必须是非空字符串")
            normalized[key] = normalize_json(item, f"{field}.{key}")
        return normalized
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [normalize_json(item, f"{field}[]") for item in value]
    raise ProductizationContractError(f"{field} 含不可 JSON 序列化类型")


def sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ProductizationContractError(f"{field} 必须是小写 SHA-256")
    return value


def text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProductizationContractError(f"{field} 不得为空")
    normalized = value.strip()
    if any(ord(character) < 32 for character in normalized):
        raise ProductizationContractError(f"{field} 不得含控制字符")
    return normalized


@dataclass(frozen=True, slots=True)
class ExternalExecutionContract:
    """Explicit hand-off semantics; the external system owns all execution risk."""

    strategy_artifact_hash: str
    signal_time: str
    execution_time: str
    rebalance_every_sessions: int
    max_holding_sessions: int | None
    target_position_semantics: str
    universe_contract_hash: str
    calendar_contract_hash: str
    market_state_contract_hash: str
    corporate_action_contract_hash: str
    cost_contract_hash: str
    benchmark_contract_hash: str
    lot_size_policy: str
    cash_residual_policy: str
    price_rounding_policy: str
    order_validity_policy: str
    exception_policy: Mapping[str, str]

    def __post_init__(self) -> None:
        for field in (
            "strategy_artifact_hash",
            "universe_contract_hash",
            "calendar_contract_hash",
            "market_state_contract_hash",
            "corporate_action_contract_hash",
            "cost_contract_hash",
            "benchmark_contract_hash",
        ):
            object.__setattr__(self, field, sha256(getattr(self, field), field))
        for field in (
            "signal_time",
            "execution_time",
            "target_position_semantics",
            "lot_size_policy",
            "cash_residual_policy",
            "price_rounding_policy",
            "order_validity_policy",
        ):
            object.__setattr__(self, field, text(getattr(self, field), field))
        if (
            isinstance(self.rebalance_every_sessions, bool)
            or not isinstance(self.rebalance_every_sessions, int)
            or self.rebalance_every_sessions < 1
        ):
            raise ProductizationContractError("rebalance_every_sessions 必须是正整数")
        if self.max_holding_sessions is not None and (
            isinstance(self.max_holding_sessions, bool)
            or not isinstance(self.max_holding_sessions, int)
            or self.max_holding_sessions < 1
        ):
            raise ProductizationContractError("max_holding_sessions 必须为 null 或正整数")
        if not isinstance(self.exception_policy, Mapping) or not self.exception_policy:
            raise ProductizationContractError("exception_policy 必须显式且非空")
        normalized_policy: dict[str, str] = {}
        for raw_code, raw_action in sorted(self.exception_policy.items()):
            code = text(raw_code, "exception_policy.code")
            if _CODE_RE.fullmatch(code) is None:
                raise ProductizationContractError("exception_policy code 非规范")
            normalized_policy[code] = text(raw_action, f"exception_policy.{code}")
        object.__setattr__(self, "exception_policy", MappingProxyType(normalized_policy))

    @classmethod
    def for_strategy(
        cls,
        artifact: StrategyArtifact,
        *,
        target_position_semantics: str,
        universe_contract_hash: str,
        calendar_contract_hash: str,
        market_state_contract_hash: str,
        corporate_action_contract_hash: str,
        cost_contract_hash: str,
        benchmark_contract_hash: str,
        lot_size_policy: str,
        cash_residual_policy: str,
        price_rounding_policy: str,
        order_validity_policy: str,
        exception_policy: Mapping[str, str],
    ) -> ExternalExecutionContract:
        """Bind platform-owned fields to the strategy instead of inventing them."""
        if not isinstance(artifact, StrategyArtifact):
            raise ProductizationContractError("artifact 必须是 StrategyArtifact")
        return cls(
            strategy_artifact_hash=artifact.artifact_hash,
            signal_time=artifact.contract.signal_time,
            execution_time=artifact.contract.execution_time,
            rebalance_every_sessions=artifact.contract.rebalance_every_sessions,
            max_holding_sessions=artifact.contract.max_holding_sessions,
            target_position_semantics=target_position_semantics,
            universe_contract_hash=universe_contract_hash,
            calendar_contract_hash=calendar_contract_hash,
            market_state_contract_hash=market_state_contract_hash,
            corporate_action_contract_hash=corporate_action_contract_hash,
            cost_contract_hash=cost_contract_hash,
            benchmark_contract_hash=benchmark_contract_hash,
            lot_size_policy=lot_size_policy,
            cash_residual_policy=cash_residual_policy,
            price_rounding_policy=price_rounding_policy,
            order_validity_policy=order_validity_policy,
            exception_policy=exception_policy,
        )

    @property
    def contract_hash(self) -> str:
        return content_hash(self.body_dict())

    def body_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.external-execution-contract.v1",
            "platform": "A_SHARE_DAILY",
            "strategy_artifact_hash": self.strategy_artifact_hash,
            "signal_time": self.signal_time,
            "execution_time": self.execution_time,
            "rebalance_every_sessions": self.rebalance_every_sessions,
            "max_holding_sessions": self.max_holding_sessions,
            "target_position_semantics": self.target_position_semantics,
            "universe_contract_hash": self.universe_contract_hash,
            "calendar_contract_hash": self.calendar_contract_hash,
            "market_state_contract_hash": self.market_state_contract_hash,
            "corporate_action_contract_hash": self.corporate_action_contract_hash,
            "cost_contract_hash": self.cost_contract_hash,
            "benchmark_contract_hash": self.benchmark_contract_hash,
            "lot_size_policy": self.lot_size_policy,
            "cash_residual_policy": self.cash_residual_policy,
            "price_rounding_policy": self.price_rounding_policy,
            "order_validity_policy": self.order_validity_policy,
            "exception_policy": dict(self.exception_policy),
            "quantfactory_capabilities": {
                "broker_connection": "NONE",
                "credential_custody": "NONE",
                "order_submission": "NONE",
            },
            "external_system_responsibilities": [
                "broker_connection_and_credentials",
                "historical_backtest_fidelity_revalidation",
                "intraday_risk_controls",
                "order_routing_and_reconciliation",
                "paper_and_live_execution_revalidation",
                "production_launch_approval",
            ],
            "contract_change_requires_revalidation": True,
            "shorting": "PROHIBITED_BY_CURRENT_SIMULATOR_CONTRACT",
            "leverage": "PROHIBITED_BY_CURRENT_SIMULATOR_CONTRACT",
        }

    def to_dict(self) -> dict[str, object]:
        return {**self.body_dict(), "contract_hash": self.contract_hash}


def external_execution_contract_from_dict(
    payload: Mapping[str, object],
) -> ExternalExecutionContract:
    expected = {
        "schema_version",
        "platform",
        "strategy_artifact_hash",
        "signal_time",
        "execution_time",
        "rebalance_every_sessions",
        "max_holding_sessions",
        "target_position_semantics",
        "universe_contract_hash",
        "calendar_contract_hash",
        "market_state_contract_hash",
        "corporate_action_contract_hash",
        "cost_contract_hash",
        "benchmark_contract_hash",
        "lot_size_policy",
        "cash_residual_policy",
        "price_rounding_policy",
        "order_validity_policy",
        "exception_policy",
        "quantfactory_capabilities",
        "external_system_responsibilities",
        "contract_change_requires_revalidation",
        "shorting",
        "leverage",
        "contract_hash",
    }
    if not isinstance(payload, Mapping) or set(payload) != expected:
        raise ProductizationContractError("external execution contract 字段集非法")
    contract = ExternalExecutionContract(
        strategy_artifact_hash=payload["strategy_artifact_hash"],
        signal_time=payload["signal_time"],
        execution_time=payload["execution_time"],
        rebalance_every_sessions=payload["rebalance_every_sessions"],
        max_holding_sessions=payload["max_holding_sessions"],
        target_position_semantics=payload["target_position_semantics"],
        universe_contract_hash=payload["universe_contract_hash"],
        calendar_contract_hash=payload["calendar_contract_hash"],
        market_state_contract_hash=payload["market_state_contract_hash"],
        corporate_action_contract_hash=payload["corporate_action_contract_hash"],
        cost_contract_hash=payload["cost_contract_hash"],
        benchmark_contract_hash=payload["benchmark_contract_hash"],
        lot_size_policy=payload["lot_size_policy"],
        cash_residual_policy=payload["cash_residual_policy"],
        price_rounding_policy=payload["price_rounding_policy"],
        order_validity_policy=payload["order_validity_policy"],
        exception_policy=payload["exception_policy"],
    )
    if payload != contract.to_dict():
        raise ProductizationContractError("external execution contract 固定边界或 hash 不一致")
    return contract


@dataclass(frozen=True, slots=True)
class KnownLimitation:
    code: str
    description: str
    consequence: str

    def __post_init__(self) -> None:
        normalized = text(self.code, "limitation.code")
        if _CODE_RE.fullmatch(normalized) is None:
            raise ProductizationContractError("limitation.code 非规范")
        object.__setattr__(self, "code", normalized)
        object.__setattr__(self, "description", text(self.description, "limitation.description"))
        object.__setattr__(self, "consequence", text(self.consequence, "limitation.consequence"))

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "description": self.description,
            "consequence": self.consequence,
        }


@dataclass(frozen=True, slots=True)
class KnownLimitations:
    items: tuple[KnownLimitation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.items, tuple) or not self.items:
            raise ProductizationContractError("known limitations 必须显式且非空")
        if any(not isinstance(item, KnownLimitation) for item in self.items):
            raise ProductizationContractError("known limitations 类型无效")
        normalized = tuple(sorted(self.items, key=lambda item: item.code))
        if len({item.code for item in normalized}) != len(normalized):
            raise ProductizationContractError("known limitations code 重复")
        object.__setattr__(self, "items", normalized)

    @property
    def limitations_hash(self) -> str:
        return content_hash(self.body_dict())

    def body_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.known-limitations.v1",
            "items": [item.to_dict() for item in self.items],
        }

    def to_dict(self) -> dict[str, object]:
        return {**self.body_dict(), "limitations_hash": self.limitations_hash}


def known_limitations_from_dict(payload: Mapping[str, object]) -> KnownLimitations:
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema_version",
        "items",
        "limitations_hash",
    }:
        raise ProductizationContractError("known limitations 字段集非法")
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise ProductizationContractError("known limitations items 必须是 list")
    items: list[KnownLimitation] = []
    for raw_item in raw_items:
        if not isinstance(raw_item, Mapping) or set(raw_item) != {
            "code",
            "description",
            "consequence",
        }:
            raise ProductizationContractError("known limitation 条目非法")
        items.append(
            KnownLimitation(
                code=raw_item["code"],
                description=raw_item["description"],
                consequence=raw_item["consequence"],
            )
        )
    result = KnownLimitations(tuple(items))
    if payload != result.to_dict():
        raise ProductizationContractError("known limitations hash 不一致")
    return result


@dataclass(frozen=True, slots=True)
class CleanReplayReport:
    """Content-addressed proof record emitted by a separate clean replay runner."""

    wheel_hash: str
    dependency_lock_hash: str
    source_archive_hash: str
    python_implementation: str
    python_version: str
    platform_tag: str
    evidence_manifest_hash: str
    evidence_replay_hash: str
    reconstruction_hash: str
    strategy_artifact_hash: str
    install_command_hash: str
    replay_command_hash: str
    install_log_hash: str
    replay_log_hash: str
    install_exit_code: int
    replay_exit_code: int
    deterministic_result_match: bool
    report_hash: str

    def __post_init__(self) -> None:
        for field in (
            "wheel_hash",
            "dependency_lock_hash",
            "source_archive_hash",
            "evidence_manifest_hash",
            "evidence_replay_hash",
            "reconstruction_hash",
            "strategy_artifact_hash",
            "install_command_hash",
            "replay_command_hash",
            "install_log_hash",
            "replay_log_hash",
            "report_hash",
        ):
            object.__setattr__(self, field, sha256(getattr(self, field), field))
        for field in ("python_implementation", "python_version", "platform_tag"):
            object.__setattr__(self, field, text(getattr(self, field), field))
        for field in ("install_exit_code", "replay_exit_code"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ProductizationContractError(f"{field} 必须是整数")
        if not isinstance(self.deterministic_result_match, bool):
            raise ProductizationContractError("deterministic_result_match 必须是 bool")
        if self.report_hash != content_hash(self.body_dict()):
            raise ProductizationContractError("clean replay report_hash 与内容不一致")

    @classmethod
    def create(cls, **values: object) -> CleanReplayReport:
        body = _clean_replay_body(values)
        return cls(**values, report_hash=content_hash(body))  # type: ignore[arg-type]

    @property
    def status(self) -> str:
        if (
            self.install_exit_code == 0
            and self.replay_exit_code == 0
            and self.deterministic_result_match
        ):
            return "PASSED"
        return "BLOCKED"

    def body_dict(self) -> dict[str, object]:
        return _clean_replay_body(
            {
                "wheel_hash": self.wheel_hash,
                "dependency_lock_hash": self.dependency_lock_hash,
                "source_archive_hash": self.source_archive_hash,
                "python_implementation": self.python_implementation,
                "python_version": self.python_version,
                "platform_tag": self.platform_tag,
                "evidence_manifest_hash": self.evidence_manifest_hash,
                "evidence_replay_hash": self.evidence_replay_hash,
                "reconstruction_hash": self.reconstruction_hash,
                "strategy_artifact_hash": self.strategy_artifact_hash,
                "install_command_hash": self.install_command_hash,
                "replay_command_hash": self.replay_command_hash,
                "install_log_hash": self.install_log_hash,
                "replay_log_hash": self.replay_log_hash,
                "install_exit_code": self.install_exit_code,
                "replay_exit_code": self.replay_exit_code,
                "deterministic_result_match": self.deterministic_result_match,
            }
        )

    def to_dict(self) -> dict[str, object]:
        return {**self.body_dict(), "report_hash": self.report_hash}


def clean_replay_report_from_dict(payload: Mapping[str, object]) -> CleanReplayReport:
    expected = {
        "schema_version",
        "isolation",
        "replay_scope",
        "strategy_reexecution",
        "wheel_hash",
        "dependency_lock_hash",
        "source_archive_hash",
        "python_implementation",
        "python_version",
        "platform_tag",
        "evidence_manifest_hash",
        "evidence_replay_hash",
        "reconstruction_hash",
        "strategy_artifact_hash",
        "install_command_hash",
        "replay_command_hash",
        "install_log_hash",
        "replay_log_hash",
        "install_exit_code",
        "replay_exit_code",
        "deterministic_result_match",
        "status",
        "report_hash",
    }
    if not isinstance(payload, Mapping) or set(payload) != expected:
        raise ProductizationContractError("clean replay report 字段集非法")
    report = CleanReplayReport(
        wheel_hash=payload["wheel_hash"],
        dependency_lock_hash=payload["dependency_lock_hash"],
        source_archive_hash=payload["source_archive_hash"],
        python_implementation=payload["python_implementation"],
        python_version=payload["python_version"],
        platform_tag=payload["platform_tag"],
        evidence_manifest_hash=payload["evidence_manifest_hash"],
        evidence_replay_hash=payload["evidence_replay_hash"],
        reconstruction_hash=payload["reconstruction_hash"],
        strategy_artifact_hash=payload["strategy_artifact_hash"],
        install_command_hash=payload["install_command_hash"],
        replay_command_hash=payload["replay_command_hash"],
        install_log_hash=payload["install_log_hash"],
        replay_log_hash=payload["replay_log_hash"],
        install_exit_code=payload["install_exit_code"],
        replay_exit_code=payload["replay_exit_code"],
        deterministic_result_match=payload["deterministic_result_match"],
        report_hash=payload["report_hash"],
    )
    if payload != report.to_dict():
        raise ProductizationContractError("clean replay report 固定语义不一致")
    return report


def _clean_replay_body(values: Mapping[str, object]) -> dict[str, object]:
    required = {
        "wheel_hash",
        "dependency_lock_hash",
        "source_archive_hash",
        "python_implementation",
        "python_version",
        "platform_tag",
        "evidence_manifest_hash",
        "evidence_replay_hash",
        "reconstruction_hash",
        "strategy_artifact_hash",
        "install_command_hash",
        "replay_command_hash",
        "install_log_hash",
        "replay_log_hash",
        "install_exit_code",
        "replay_exit_code",
        "deterministic_result_match",
    }
    if set(values) != required:
        raise ProductizationContractError("clean replay create 参数必须精确完整")
    passed = (
        values["install_exit_code"] == 0
        and not isinstance(values["install_exit_code"], bool)
        and values["replay_exit_code"] == 0
        and not isinstance(values["replay_exit_code"], bool)
        and values["deterministic_result_match"] is True
    )
    return {
        "schema_version": "quantfactory.clean-replay-report.v1",
        "isolation": "NEW_VIRTUALENV_NO_SYSTEM_SITE_PACKAGES",
        "replay_scope": "EVIDENCE_RECONSTRUCTION_ONLY",
        "strategy_reexecution": "NOT_PERFORMED",
        **{field: values[field] for field in required - {"deterministic_result_match"}},
        "deterministic_result_match": values["deterministic_result_match"],
        "status": "PASSED" if passed else "BLOCKED",
    }


@dataclass(frozen=True, slots=True)
class CleanStrategyReplayReport:
    """Proof that the installed wheel re-executed the strategy on the sealed snapshot."""

    wheel_hash: str
    dependency_lock_hash: str
    source_archive_hash: str
    python_implementation: str
    python_version: str
    platform_tag: str
    original_evidence_manifest_hash: str
    original_evidence_replay_hash: str
    replayed_evidence_manifest_hash: str
    replayed_evidence_replay_hash: str
    execution_recipe_hash: str
    strategy_artifact_hash: str
    data_snapshot_manifest_hash: str
    original_ledger_hash: str
    replayed_ledger_hash: str
    original_result_fingerprint_hash: str
    replayed_result_fingerprint_hash: str
    install_log_hash: str
    execution_log_hash: str
    install_exit_code: int
    execution_exit_code: int
    deterministic_result_match: bool
    report_hash: str

    def __post_init__(self) -> None:
        for field in (
            "wheel_hash",
            "dependency_lock_hash",
            "source_archive_hash",
            "original_evidence_manifest_hash",
            "original_evidence_replay_hash",
            "replayed_evidence_manifest_hash",
            "replayed_evidence_replay_hash",
            "execution_recipe_hash",
            "strategy_artifact_hash",
            "data_snapshot_manifest_hash",
            "original_ledger_hash",
            "replayed_ledger_hash",
            "original_result_fingerprint_hash",
            "replayed_result_fingerprint_hash",
            "install_log_hash",
            "execution_log_hash",
            "report_hash",
        ):
            object.__setattr__(self, field, sha256(getattr(self, field), field))
        for field in ("python_implementation", "python_version", "platform_tag"):
            object.__setattr__(self, field, text(getattr(self, field), field))
        for field in ("install_exit_code", "execution_exit_code"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ProductizationContractError(f"{field} 必须是整数")
        if not isinstance(self.deterministic_result_match, bool):
            raise ProductizationContractError("deterministic_result_match 必须是 bool")
        if self.report_hash != content_hash(self.body_dict()):
            raise ProductizationContractError("clean strategy replay report_hash 与内容不一致")

    @classmethod
    def create(cls, **values: object) -> CleanStrategyReplayReport:
        body = _clean_strategy_replay_body(values)
        return cls(**values, report_hash=content_hash(body))  # type: ignore[arg-type]

    @property
    def status(self) -> str:
        if (
            self.install_exit_code == 0
            and self.execution_exit_code == 0
            and self.deterministic_result_match
        ):
            return "PASSED"
        return "BLOCKED"

    def body_dict(self) -> dict[str, object]:
        return _clean_strategy_replay_body(
            {field: getattr(self, field) for field in _CLEAN_STRATEGY_REPLAY_FIELDS}
        )

    def to_dict(self) -> dict[str, object]:
        return {**self.body_dict(), "report_hash": self.report_hash}


_CLEAN_STRATEGY_REPLAY_FIELDS = frozenset(
    {
        "wheel_hash",
        "dependency_lock_hash",
        "source_archive_hash",
        "python_implementation",
        "python_version",
        "platform_tag",
        "original_evidence_manifest_hash",
        "original_evidence_replay_hash",
        "replayed_evidence_manifest_hash",
        "replayed_evidence_replay_hash",
        "execution_recipe_hash",
        "strategy_artifact_hash",
        "data_snapshot_manifest_hash",
        "original_ledger_hash",
        "replayed_ledger_hash",
        "original_result_fingerprint_hash",
        "replayed_result_fingerprint_hash",
        "install_log_hash",
        "execution_log_hash",
        "install_exit_code",
        "execution_exit_code",
        "deterministic_result_match",
    }
)


def _clean_strategy_replay_body(values: Mapping[str, object]) -> dict[str, object]:
    if set(values) != _CLEAN_STRATEGY_REPLAY_FIELDS:
        raise ProductizationContractError("clean strategy replay create 参数必须精确完整")
    passed = (
        values["install_exit_code"] == 0
        and not isinstance(values["install_exit_code"], bool)
        and values["execution_exit_code"] == 0
        and not isinstance(values["execution_exit_code"], bool)
        and values["deterministic_result_match"] is True
        and values["original_ledger_hash"] == values["replayed_ledger_hash"]
        and values["original_result_fingerprint_hash"] == values["replayed_result_fingerprint_hash"]
    )
    return {
        "schema_version": "quantfactory.clean-strategy-replay-report.v1",
        "isolation": "NEW_VIRTUALENV_NO_SYSTEM_SITE_PACKAGES",
        "replay_scope": "FULL_STRATEGY_REEXECUTION",
        "strategy_reexecution": "PERFORMED",
        "market_data_source": "EXTERNAL_IMMUTABLE_SNAPSHOT_REVERIFIED",
        **{
            field: values[field]
            for field in _CLEAN_STRATEGY_REPLAY_FIELDS - {"deterministic_result_match"}
        },
        "deterministic_result_match": values["deterministic_result_match"],
        "status": "PASSED" if passed else "BLOCKED",
    }


def clean_strategy_replay_report_from_dict(
    payload: Mapping[str, object],
) -> CleanStrategyReplayReport:
    fixed = {
        "schema_version",
        "isolation",
        "replay_scope",
        "strategy_reexecution",
        "market_data_source",
        "status",
        "report_hash",
    }
    if not isinstance(payload, Mapping) or set(payload) != fixed | _CLEAN_STRATEGY_REPLAY_FIELDS:
        raise ProductizationContractError("clean strategy replay report 字段集非法")
    report = CleanStrategyReplayReport(
        **{field: payload[field] for field in _CLEAN_STRATEGY_REPLAY_FIELDS},
        report_hash=payload["report_hash"],
    )
    if payload != report.to_dict():
        raise ProductizationContractError("clean strategy replay report 固定语义不一致")
    return report


@dataclass(frozen=True, slots=True)
class EvidenceLocator:
    """Point to one exact JSON value in a verified nested evidence bundle."""

    bundle_label: str
    relative_path: str | None
    json_path: tuple[str, ...]

    def __post_init__(self) -> None:
        label = text(self.bundle_label, "bundle_label")
        if _BUNDLE_LABEL_RE.fullmatch(label) is None:
            raise ProductizationContractError("bundle_label 非规范")
        object.__setattr__(self, "bundle_label", label)
        if self.relative_path is not None:
            relative = text(self.relative_path, "relative_path")
            from pathlib import PurePosixPath

            parsed = PurePosixPath(relative)
            if parsed.is_absolute() or ".." in parsed.parts or str(parsed) != relative:
                raise ProductizationContractError("evidence relative_path 非规范")
            object.__setattr__(self, "relative_path", relative)
        if (
            not isinstance(self.json_path, tuple)
            or not self.json_path
            or any(not isinstance(item, str) or not item for item in self.json_path)
        ):
            raise ProductizationContractError("json_path 必须是非空字段 tuple")

    def to_dict(self) -> dict[str, object]:
        return {
            "bundle_label": self.bundle_label,
            "relative_path": self.relative_path,
            "json_path": list(self.json_path),
        }


__all__ = [
    "CleanReplayReport",
    "CleanStrategyReplayReport",
    "EvidenceLocator",
    "ExternalExecutionContract",
    "KnownLimitation",
    "KnownLimitations",
    "ProductizationContractError",
    "clean_replay_report_from_dict",
    "clean_strategy_replay_report_from_dict",
    "content_hash",
    "external_execution_contract_from_dict",
    "known_limitations_from_dict",
]
