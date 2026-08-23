"""Identity-bound M2 engineering acceptance report.

The report certifies that the local gold-scenario matrix was executed by the
current runner.  Owner-side comparisons with external platforms are optional
audits outside the project gate; this report does not claim research/live
fidelity.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


class M2GateError(ValueError):
    """Gold-scenario evidence is incomplete, malformed, or ambiguously bound."""


REQUIRED_M2_SCENARIOS = (
    "accounting_identity",
    "corporate_action_cash",
    "corporate_action_stock",
    "deterministic_ledger",
    "limit_down_sell",
    "limit_up_buy",
    "minimum_commission",
    "next_open_causality",
    "partial_fill",
    "suspension",
    "t_plus_one",
    "terminal_or_unknown_state_fail_closed",
    "unknown_corporate_action_fail_closed",
)


def _hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _sha256(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise M2GateError(f"{field} 必须是小写 SHA-256")
    return value


@dataclass(frozen=True, slots=True)
class M2ScenarioEvidence:
    """One independently asserted execution scenario."""

    scenario_id: str
    status: str
    evidence_hash: str

    def __post_init__(self) -> None:
        if self.scenario_id not in REQUIRED_M2_SCENARIOS:
            raise M2GateError(f"未知 M2 场景: {self.scenario_id}")
        if self.status not in {"PASSED", "BLOCKED_AS_EXPECTED"}:
            raise M2GateError(f"{self.scenario_id}.status 无效")
        _sha256(self.evidence_hash, f"{self.scenario_id}.evidence_hash")


@dataclass(frozen=True, slots=True)
class M2EngineeringReport:
    runner_source_hash: str
    scenario_evidence: tuple[M2ScenarioEvidence, ...]
    status: str
    report_hash: str

    @property
    def research_ready(self) -> bool:
        return False

    @property
    def blockers(self) -> tuple[str, ...]:
        return ("campaign_snapshot_market_state_and_corporate_actions_not_certified",)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.m2-engineering-gate.v1",
            "status": self.status,
            "runner_source_hash": self.runner_source_hash,
            "scenario_evidence": {
                item.scenario_id: {
                    "status": item.status,
                    "evidence_hash": item.evidence_hash,
                }
                for item in self.scenario_evidence
            },
            "research_ready": self.research_ready,
            "blockers": list(self.blockers),
            "report_hash": self.report_hash,
        }


def evaluate_m2_engineering_gate(
    scenario_evidence: tuple[M2ScenarioEvidence, ...],
    *,
    runner_source_hash: str,
) -> M2EngineeringReport:
    """Require the complete non-compensating M2 local gold matrix."""
    source_hash = _sha256(runner_source_hash, "runner_source_hash")
    if not isinstance(scenario_evidence, tuple):
        raise TypeError("scenario_evidence 必须是 tuple")
    scenario_ids = [item.scenario_id for item in scenario_evidence]
    if len(scenario_ids) != len(set(scenario_ids)):
        raise M2GateError("M2 场景证据禁止重复")
    if set(scenario_ids) != set(REQUIRED_M2_SCENARIOS):
        missing = sorted(set(REQUIRED_M2_SCENARIOS) - set(scenario_ids))
        extra = sorted(set(scenario_ids) - set(REQUIRED_M2_SCENARIOS))
        raise M2GateError(f"M2 场景矩阵不完整: missing={missing}, extra={extra}")
    ordered = tuple(sorted(scenario_evidence, key=lambda item: item.scenario_id))
    evidence_hashes = [item.evidence_hash for item in ordered]
    if len(evidence_hashes) != len(set(evidence_hashes)):
        raise M2GateError("每个 M2 场景必须绑定独立证据载荷")
    body = {
        "schema_version": "quantfactory.m2-engineering-gate.v1",
        "status": "ENGINEERING_VALID",
        "runner_source_hash": source_hash,
        "scenario_evidence": [
            {
                "scenario_id": item.scenario_id,
                "status": item.status,
                "evidence_hash": item.evidence_hash,
            }
            for item in ordered
        ],
    }
    return M2EngineeringReport(
        runner_source_hash=source_hash,
        scenario_evidence=ordered,
        status="ENGINEERING_VALID",
        report_hash=_hash(body),
    )


__all__ = [
    "REQUIRED_M2_SCENARIOS",
    "M2EngineeringReport",
    "M2GateError",
    "M2ScenarioEvidence",
    "evaluate_m2_engineering_gate",
]
