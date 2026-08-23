"""Authenticated proof that an experiment family has not attempted LOCKED access."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from src.data_access import AccessPurpose, AuditLedger, DataPlane

from .registry import ExperimentRegistry, ExperimentStatus


class IsolationProofError(RuntimeError):
    """The family lineage cannot prove a zero-LOCKED pre-freeze history."""


@dataclass(frozen=True, slots=True)
class PreFreezeIsolationProof:
    """Logical isolation proof over authenticated audit and experiment chains."""

    family_id: str
    protocol_hash: str
    snapshot_id: str
    run_ids: tuple[str, ...]
    experiment_event_count: int
    experiment_head_hash: str
    family_checkpoint_sequence: int
    family_checkpoint_hash: str
    family_attempt_event_count: int
    family_candidate_count: int
    data_audit_event_count: int
    data_audit_head_hash: str
    relevant_data_event_hashes: tuple[str, ...]
    locked_attempt_count: int
    locked_allow_count: int
    proof_hash: str

    @property
    def logical_isolation_passed(self) -> bool:
        return self.locked_attempt_count == 0 and self.locked_allow_count == 0

    @property
    def research_ready(self) -> bool:
        # A same-process logical proof is not an independently isolated evaluator.
        return False

    @property
    def research_blockers(self) -> tuple[str, ...]:
        return (
            "external_evaluator_physical_isolation_not_proven",
            "campaign_locked_evaluator_not_provisioned",
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.prefreeze-isolation-proof.v1",
            "family_id": self.family_id,
            "protocol_hash": self.protocol_hash,
            "snapshot_id": self.snapshot_id,
            "run_ids": list(self.run_ids),
            "experiment_event_count": self.experiment_event_count,
            "experiment_head_hash": self.experiment_head_hash,
            "family_checkpoint_sequence": self.family_checkpoint_sequence,
            "family_checkpoint_hash": self.family_checkpoint_hash,
            "family_attempt_event_count": self.family_attempt_event_count,
            "family_candidate_count": self.family_candidate_count,
            "data_audit_event_count": self.data_audit_event_count,
            "data_audit_head_hash": self.data_audit_head_hash,
            "relevant_data_event_hashes": list(self.relevant_data_event_hashes),
            "locked_attempt_count": self.locked_attempt_count,
            "locked_allow_count": self.locked_allow_count,
            "logical_isolation_passed": self.logical_isolation_passed,
            "research_ready": self.research_ready,
            "research_blockers": list(self.research_blockers),
            "proof_hash": self.proof_hash,
        }


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _context_text(context: dict[str, object], name: str) -> str:
    value = context.get(name)
    if not isinstance(value, str) or not value:
        raise IsolationProofError(f"experiment context.{name} 缺失")
    return value


def build_prefreeze_isolation_proof(
    *,
    experiment_registry: ExperimentRegistry,
    data_audit: AuditLedger,
    family_id: str,
    protocol_hash: str,
    snapshot_id: str,
) -> PreFreezeIsolationProof:
    """Bind one family's complete attempt lineage to zero LOCKED audit attempts."""
    if not isinstance(experiment_registry, ExperimentRegistry):
        raise TypeError("experiment_registry 必须是 ExperimentRegistry")
    if not isinstance(data_audit, AuditLedger):
        raise TypeError("data_audit 必须是 AuditLedger")
    for value, name in ((family_id, "family_id"), (protocol_hash, "protocol_hash")):
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise IsolationProofError(f"{name} 必须是 SHA-256")
    if not isinstance(snapshot_id, str) or not snapshot_id:
        raise IsolationProofError("snapshot_id 必须是非空字符串")

    experiment_registry.verify()
    data_audit.verify()
    all_experiment_events = experiment_registry.events()
    family_events = tuple(event for event in all_experiment_events if event.family_id == family_id)
    if not family_events or family_events[0].event_type != "family":
        raise IsolationProofError("family 不存在或缺少注册事件")
    attempt_events = tuple(event for event in family_events if event.event_type == "attempt")
    if not attempt_events:
        raise IsolationProofError("family 尚无任何已记账尝试")
    if any(event.status is ExperimentStatus.FROZEN for event in attempt_events):
        raise IsolationProofError("只能在候选冻结前生成 isolation proof")

    run_ids: set[str] = set()
    for event in family_events:
        context = event.context
        event_protocol = _context_text(context, "protocol_hash")
        event_snapshot = _context_text(context, "snapshot_id")
        plane = _context_text(context, "plane")
        purpose = _context_text(context, "purpose")
        if event_protocol != protocol_hash or event_snapshot != snapshot_id:
            raise IsolationProofError("family 事件的 protocol/snapshot 身份不一致")
        if plane != DataPlane.DEV.value:
            raise IsolationProofError("family 事件不是 DEV data plane")
        if purpose in {AccessPurpose.LOCKED_ADMIN.value, AccessPurpose.LOCKED_EVAL.value}:
            raise IsolationProofError("family 事件携带 locked purpose")
        run_ids.add(_context_text(context, "run_id"))

    all_audit_events = data_audit.events()
    relevant = tuple(event for event in all_audit_events if event.context.run_id in run_ids)
    if not relevant:
        raise IsolationProofError("family run_id 在 data audit 中没有任何事件")
    for event in relevant:
        if event.context.protocol_hash != protocol_hash:
            raise IsolationProofError("data audit protocol_hash 与 family 不一致")
        if event.context.snapshot_id != snapshot_id:
            raise IsolationProofError("data audit snapshot_id 与 family 不一致")
    locked_events = tuple(
        event
        for event in relevant
        if event.context.plane is DataPlane.LOCKED
        or event.context.purpose in {AccessPurpose.LOCKED_ADMIN, AccessPurpose.LOCKED_EVAL}
    )
    locked_allows = tuple(event for event in locked_events if event.decision.value == "allow")
    if locked_events:
        raise IsolationProofError("冻结前存在 locked OOS 访问尝试（包括被拒绝的尝试）")

    experiment_count, experiment_head = experiment_registry.head_identity()
    checkpoint = family_events[-1]
    candidate_count = experiment_registry.candidate_count(family_id)
    audit_head = all_audit_events[-1].event_hash if all_audit_events else "0" * 64
    body = {
        "schema_version": "quantfactory.prefreeze-isolation-proof.v1",
        "family_id": family_id,
        "protocol_hash": protocol_hash,
        "snapshot_id": snapshot_id,
        "run_ids": sorted(run_ids),
        "experiment_event_count": experiment_count,
        "experiment_head_hash": experiment_head,
        "family_checkpoint_sequence": checkpoint.sequence,
        "family_checkpoint_hash": checkpoint.event_hash,
        "family_attempt_event_count": len(attempt_events),
        "family_candidate_count": candidate_count,
        "data_audit_event_count": len(all_audit_events),
        "data_audit_head_hash": audit_head,
        "relevant_data_event_hashes": [event.event_hash for event in relevant],
        "locked_attempt_count": len(locked_events),
        "locked_allow_count": len(locked_allows),
    }
    return PreFreezeIsolationProof(
        family_id=family_id,
        protocol_hash=protocol_hash,
        snapshot_id=snapshot_id,
        run_ids=tuple(sorted(run_ids)),
        experiment_event_count=experiment_count,
        experiment_head_hash=experiment_head,
        family_checkpoint_sequence=checkpoint.sequence,
        family_checkpoint_hash=checkpoint.event_hash,
        family_attempt_event_count=len(attempt_events),
        family_candidate_count=candidate_count,
        data_audit_event_count=len(all_audit_events),
        data_audit_head_hash=audit_head,
        relevant_data_event_hashes=tuple(event.event_hash for event in relevant),
        locked_attempt_count=len(locked_events),
        locked_allow_count=len(locked_allows),
        proof_hash=_canonical_hash(body),
    )


__all__ = [
    "IsolationProofError",
    "PreFreezeIsolationProof",
    "build_prefreeze_isolation_proof",
]
