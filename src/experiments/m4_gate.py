"""Aggregate the complete M4 development evidence without unlocking OOS data."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from .isolation import PreFreezeIsolationProof
from .nested_walk_forward import NestedWalkForwardResult
from .registry import ExperimentRegistry, ExperimentStatus


class M4GateError(ValueError):
    """M4 evidence is incomplete or does not share one immutable family identity."""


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
        raise M4GateError(f"{field} 必须是小写 SHA-256")
    return value


def _returns_hash(values: pd.Series) -> str:
    payload = [
        [pd.Timestamp(timestamp).strftime("%Y-%m-%d"), format(float(value), ".17g")]
        for timestamp, value in values.items()
    ]
    return _hash(payload)


@dataclass(frozen=True, slots=True)
class M4EngineeringReport:
    family_id: str
    protocol_hash: str
    snapshot_id: str
    experiment_event_count: int
    family_attempt_event_count: int
    family_candidate_count: int
    schedule_hash: str
    nested_result_hash: str
    stitched_oos_returns_hash: str
    isolation_proof_hash: str
    status: str
    report_hash: str

    @property
    def research_ready(self) -> bool:
        return False

    @property
    def blockers(self) -> tuple[str, ...]:
        return (
            "external_evaluator_physical_isolation_not_proven",
            "campaign_locked_evaluator_not_provisioned",
            "formal_owner_sealed_campaign_not_completed",
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.m4-engineering-gate.v1",
            "status": self.status,
            "family_id": self.family_id,
            "protocol_hash": self.protocol_hash,
            "snapshot_id": self.snapshot_id,
            "experiment_event_count": self.experiment_event_count,
            "family_attempt_event_count": self.family_attempt_event_count,
            "family_candidate_count": self.family_candidate_count,
            "schedule_hash": self.schedule_hash,
            "nested_result_hash": self.nested_result_hash,
            "stitched_oos_returns_hash": self.stitched_oos_returns_hash,
            "isolation_proof_hash": self.isolation_proof_hash,
            "research_ready": self.research_ready,
            "blockers": list(self.blockers),
            "report_hash": self.report_hash,
        }


def evaluate_m4_engineering_gate(
    *,
    experiment_registry: ExperimentRegistry,
    family_id: str,
    nested_walk_forward: NestedWalkForwardResult,
    isolation_proof: PreFreezeIsolationProof,
) -> M4EngineeringReport:
    """Bind registry, exact nested OOS, and zero-LOCKED proof non-compensatingly."""
    if not isinstance(experiment_registry, ExperimentRegistry):
        raise TypeError("experiment_registry 必须是 ExperimentRegistry")
    if not isinstance(nested_walk_forward, NestedWalkForwardResult):
        raise TypeError("nested_walk_forward 必须是 NestedWalkForwardResult")
    if not isinstance(isolation_proof, PreFreezeIsolationProof):
        raise TypeError("isolation_proof 必须是 PreFreezeIsolationProof")
    normalized_family = _sha256(family_id, "family_id")
    if isolation_proof.family_id != normalized_family:
        raise M4GateError("isolation proof 与实验 family 不一致")
    if not isolation_proof.logical_isolation_passed:
        raise M4GateError("候选冻结前零 LOCKED 逻辑证明未通过")
    if isolation_proof.locked_attempt_count or isolation_proof.locked_allow_count:
        raise M4GateError("候选冻结前存在 LOCKED 访问")
    experiment_registry.verify()
    family_matches = [
        item for item in experiment_registry.families() if item.family_id == normalized_family
    ]
    if len(family_matches) != 1:
        raise M4GateError("实验 family 不存在或不唯一")
    family_definition = family_matches[0].definition
    declared_schedule = family_definition.get("schedule")
    if declared_schedule is not None:
        if declared_schedule != nested_walk_forward.schedule.to_dict():
            raise M4GateError("实验 family 未绑定当前 nested schedule")
    elif family_definition.get("schedule_hash") != nested_walk_forward.schedule.schedule_hash:
        raise M4GateError("实验 family 未绑定当前 nested schedule")
    attempts = experiment_registry.attempts(normalized_family)
    if not attempts:
        raise M4GateError("实验 family 没有已记账尝试")
    if len(attempts) != isolation_proof.family_attempt_event_count:
        raise M4GateError("isolation proof 与当前 family 尝试数不一致")
    if experiment_registry.candidate_count(normalized_family) != (
        isolation_proof.family_candidate_count
    ):
        raise M4GateError("isolation proof 与当前 family 候选数不一致")
    event_count, event_head = experiment_registry.head_identity()
    if (
        event_count != isolation_proof.experiment_event_count
        or event_head != isolation_proof.experiment_head_hash
    ):
        raise M4GateError("isolation proof 之后 experiment registry 已变化")

    fold_by_index = {fold.index: fold for fold in nested_walk_forward.schedule.folds}
    result_by_index = {fold.fold_index: fold for fold in nested_walk_forward.folds}
    if set(fold_by_index) != set(result_by_index):
        raise M4GateError("nested result 缺少或重复 walk-forward fold")
    all_result_candidate_ids: set[str] = set()
    for fold_index, fold in fold_by_index.items():
        result = result_by_index[fold_index]
        candidate_ids = set(result.validation_scores)
        all_result_candidate_ids.update(candidate_ids)
        if not candidate_ids or set(result.train_scores) != candidate_ids:
            raise M4GateError(f"fold {fold_index} 候选评分记账不完整")
        evaluation_events = [
            event for event in attempts if event.stage == f"wf.{fold_index}.evaluation"
        ]
        evaluation_claims = [
            event for event in attempts if event.stage == f"wf.{fold_index}.evaluation.started"
        ]
        selection_events = [
            event for event in attempts if event.stage == f"wf.{fold_index}.selection"
        ]
        oos_events = [event for event in attempts if event.stage == f"wf.{fold_index}.oos"]
        oos_claims = [event for event in attempts if event.stage == f"wf.{fold_index}.oos.started"]
        if len(evaluation_claims) != len(candidate_ids) or len(oos_claims) != 1:
            raise M4GateError(f"fold {fold_index} 缺少执行前原子记账")
        if len(evaluation_events) != len(candidate_ids) or len(selection_events) != len(
            candidate_ids
        ):
            raise M4GateError(f"fold {fold_index} 候选尝试账本不完整")
        if {event.payload.get("candidate_id") for event in evaluation_events} != candidate_ids or {
            event.payload.get("candidate_id") for event in selection_events
        } != candidate_ids:
            raise M4GateError(f"fold {fold_index} 候选身份与结果不一致")
        for event in evaluation_events:
            candidate_id = str(event.payload["candidate_id"])
            claims = [
                claim
                for claim in evaluation_claims
                if claim.payload.get("candidate_id") == candidate_id
            ]
            if (
                len(claims) != 1
                or claims[0].status is not ExperimentStatus.STARTED
                or claims[0].context != event.context
                or claims[0].attempt_number != event.attempt_number
                or claims[0].sequence >= event.sequence
            ):
                raise M4GateError(f"fold {fold_index} 候选执行前记账与结果不一致")
            if (
                event.payload.get("train_score") != result.train_scores[candidate_id]
                or event.payload.get("validation_score") != result.validation_scores[candidate_id]
            ):
                raise M4GateError(f"fold {fold_index} 候选分数与账本不一致")
        accepted = [
            event for event in selection_events if event.status is ExperimentStatus.ACCEPTED
        ]
        if (
            len(accepted) != 1
            or accepted[0].payload.get("candidate_id") != result.selected_candidate_id
        ):
            raise M4GateError(f"fold {fold_index} 必须唯一选中候选")
        directions = {event.payload.get("selection_direction") for event in selection_events}
        if directions not in ({"maximize"}, {"minimize"}):
            raise M4GateError(f"fold {fold_index} 候选选择方向不唯一")
        eligible = {
            candidate_id: score
            for candidate_id, score in result.validation_scores.items()
            if score is not None
        }
        if not eligible:
            raise M4GateError(f"fold {fold_index} 没有可选候选")
        ordered = sorted(eligible.items())
        expected_selected = (
            max(ordered, key=lambda item: item[1])[0]
            if directions == {"maximize"}
            else min(ordered, key=lambda item: item[1])[0]
        )
        if result.selected_candidate_id != expected_selected:
            raise M4GateError(f"fold {fold_index} 选中候选不符合记账目标")
        if len(oos_events) != 1 or oos_events[0].status is not ExperimentStatus.SUCCESS:
            raise M4GateError(f"fold {fold_index} 必须只运行一次选中候选 OOS")
        oos_event = oos_events[0]
        oos_claim = oos_claims[0]
        if (
            oos_claim.status is not ExperimentStatus.STARTED
            or oos_claim.payload.get("candidate_id") != result.selected_candidate_id
            or oos_claim.context != oos_event.context
            or oos_claim.attempt_number != oos_event.attempt_number
            or max(event.sequence for event in evaluation_events)
            >= min(event.sequence for event in selection_events)
            or max(event.sequence for event in selection_events) >= oos_claim.sequence
            or oos_claim.sequence >= oos_event.sequence
        ):
            raise M4GateError(f"fold {fold_index} OOS 必须在选择完成后先记账再执行")
        if (
            oos_event.payload.get("candidate_id") != result.selected_candidate_id
            or oos_event.payload.get("n_sessions") != len(fold.oos)
            or oos_event.payload.get("returns_hash") != _returns_hash(result.oos_returns)
        ):
            raise M4GateError(f"fold {fold_index} OOS 账本与返回序列不一致")
    declared_candidates = family_definition.get("candidates")
    declared_candidate_ids = family_definition.get("candidate_ids")
    if declared_candidates is not None:
        if not isinstance(declared_candidates, Mapping):
            raise M4GateError("实验 family candidates 必须是候选映射")
        candidate_identity = list(declared_candidates)
    else:
        candidate_identity = declared_candidate_ids
    if (
        not isinstance(candidate_identity, list)
        or not all(isinstance(item, str) and item for item in candidate_identity)
        or set(candidate_identity) != all_result_candidate_ids
        or len(candidate_identity) != len(all_result_candidate_ids)
    ):
        raise M4GateError("实验 family 候选清单与 nested result 不一致")
    expected_attempt_count = len(fold_by_index) * (3 * len(all_result_candidate_ids) + 2)
    if len(attempts) != expected_attempt_count:
        raise M4GateError("实验 family 包含未解释或缺失的尝试阶段")

    schedule = nested_walk_forward.schedule
    expected_oos = tuple(session for fold in schedule.folds for session in fold.oos)
    stitched = nested_walk_forward.stitched_oos_returns
    if tuple(pd.DatetimeIndex(stitched.index)) != expected_oos:
        raise M4GateError("拼接 OOS 收益与精确 schedule mask 不一致")
    if stitched.index.has_duplicates or not stitched.index.is_monotonic_increasing:
        raise M4GateError("拼接 OOS 收益日期必须唯一且递增")
    scored_partitions: list[set[pd.Timestamp]] = []
    for fold in schedule.folds:
        train, validation, oos = set(fold.train), set(fold.validation), set(fold.oos)
        if train & validation or train & oos or validation & oos:
            raise M4GateError("train/validation/OOS 评分 mask 不互斥")
        scored_partitions.append(oos)
    for index, current in enumerate(scored_partitions):
        if any(current & later for later in scored_partitions[index + 1 :]):
            raise M4GateError("不同折 OOS 评分 mask 重叠")

    returns_hash = _returns_hash(stitched)
    nested_body = {
        "schedule_hash": schedule.schedule_hash,
        "folds": [
            {
                "fold_index": result.fold_index,
                "train_scores": dict(result.train_scores),
                "validation_scores": dict(result.validation_scores),
                "selected_candidate_id": result.selected_candidate_id,
                "oos_returns_hash": _returns_hash(result.oos_returns),
            }
            for result in nested_walk_forward.folds
        ],
        "stitched_oos_returns_hash": returns_hash,
    }
    if _hash(nested_body) != nested_walk_forward.result_hash:
        raise M4GateError("nested result hash 重算不一致")
    body = {
        "schema_version": "quantfactory.m4-engineering-gate.v1",
        "status": "ENGINEERING_VALID",
        "family_id": normalized_family,
        "protocol_hash": isolation_proof.protocol_hash,
        "snapshot_id": isolation_proof.snapshot_id,
        "experiment_event_count": event_count,
        "family_attempt_event_count": len(attempts),
        "family_candidate_count": isolation_proof.family_candidate_count,
        "schedule_hash": schedule.schedule_hash,
        "nested_result_hash": nested_walk_forward.result_hash,
        "stitched_oos_returns_hash": returns_hash,
        "isolation_proof_hash": isolation_proof.proof_hash,
    }
    return M4EngineeringReport(
        family_id=normalized_family,
        protocol_hash=isolation_proof.protocol_hash,
        snapshot_id=isolation_proof.snapshot_id,
        experiment_event_count=event_count,
        family_attempt_event_count=len(attempts),
        family_candidate_count=isolation_proof.family_candidate_count,
        schedule_hash=schedule.schedule_hash,
        nested_result_hash=nested_walk_forward.result_hash,
        stitched_oos_returns_hash=returns_hash,
        isolation_proof_hash=isolation_proof.proof_hash,
        status="ENGINEERING_VALID",
        report_hash=_hash(body),
    )


__all__ = ["M4EngineeringReport", "M4GateError", "evaluate_m4_engineering_gate"]
