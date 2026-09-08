"""Local operator workflows for freeze, signed promotion, Locked receipts and export approval."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path

from src.experiments import ExperimentRegistry, ExperimentStatus
from src.locked_evaluator import (
    LockedEvaluationTrustPolicy,
    locked_evaluation_receipt_from_dict,
    locked_evaluation_request_from_dict,
    signed_locked_evaluation_request_from_dict,
    verify_locked_evaluation_receipt,
    verify_signed_locked_evaluation_request,
)
from src.optimization import freeze_optimization_candidate, optimization_result_from_dict
from src.productization import (
    ApprovalRole,
    CandidateLifecycleRegistry,
    CandidateStage,
    LifecycleError,
    LifecycleTransitionRequest,
    LifecycleTrustPolicy,
    allowed_next_stages,
    locked_oos_pass_request,
    required_approval_role,
    required_evidence_keys,
    signed_lifecycle_transition_from_dict,
    verify_export_approval,
    verify_export_candidate_package,
)
from src.utils.paths import (
    CANDIDATE_LIFECYCLE_PATH,
    EXPERIMENT_REGISTRY_PATH,
    EXPORT_CANDIDATES_DIR,
    FROZEN_CANDIDATES_DIR,
    LIFECYCLE_TRUST_POLICY_PATH,
    LOCKED_RECEIPTS_DIR,
    REPORTS_DIR,
    ensure_dirs,
)
from src.utils.redaction import redact_secrets
from src.web.services.m7 import M7HandoffError, load_m6_handoff

_M6_ROOT = REPORTS_DIR / "optimize" / "m6_orchestrated"
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_MAX_POLICY_BYTES = 128 * 1024


class GovernanceError(ValueError):
    """A governance action is incomplete, stale, unsigned or untrusted."""


def _decode_public_key(value: object, label: str) -> bytes:
    if not isinstance(value, str):
        raise GovernanceError(f"{label} 必须是 base64 Ed25519 公钥")
    try:
        decoded = base64.b64decode(value, validate=True)
    except (TypeError, ValueError) as exc:
        raise GovernanceError(f"{label} 必须是 base64 Ed25519 公钥") from exc
    if len(decoded) != 32:
        raise GovernanceError(f"{label} 必须解码为 32 bytes")
    return decoded


def _policy_from_payload(payload: Mapping[str, object]) -> LifecycleTrustPolicy:
    if set(payload) != {"schema_version", "keys"}:
        raise GovernanceError("lifecycle trust policy 字段集非法")
    if payload.get("schema_version") != "quantfactory.lifecycle-trust-policy-public.v1":
        raise GovernanceError("lifecycle trust policy schema_version 非法")
    entries = payload.get("keys")
    if not isinstance(entries, list) or not 5 <= len(entries) <= 32:
        raise GovernanceError("lifecycle trust policy 必须包含 5..32 个公钥")
    keys: dict[str, tuple[ApprovalRole, bytes]] = {}
    roles: set[ApprovalRole] = set()
    for raw in entries:
        if not isinstance(raw, Mapping) or set(raw) != {"key_id", "role", "public_key"}:
            raise GovernanceError("lifecycle trust key 字段集非法")
        key_id = raw.get("key_id")
        if not isinstance(key_id, str) or key_id in keys:
            raise GovernanceError("lifecycle trust key_id 非法或重复")
        try:
            role = ApprovalRole(raw.get("role"))
        except (TypeError, ValueError) as exc:
            raise GovernanceError("lifecycle trust role 非法") from exc
        keys[key_id] = (role, _decode_public_key(raw.get("public_key"), f"key {key_id}"))
        roles.add(role)
    if roles != set(ApprovalRole):
        raise GovernanceError("lifecycle trust policy 必须覆盖五种审批角色")
    try:
        return LifecycleTrustPolicy(keys)
    except LifecycleError as exc:
        raise GovernanceError(str(exc)) from None


def _read_json_regular(path: Path, *, maximum: int, label: str) -> dict[str, object]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise GovernanceError(f"{label} 无法安全读取") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > maximum:
            raise GovernanceError(f"{label} 必须是有界、单链接普通文件")
        payload = os.read(descriptor, maximum + 1)
        after = os.fstat(descriptor)
        if len(payload) > maximum or (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        ) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise GovernanceError(f"{label} 读取期间发生变化")
    finally:
        os.close(descriptor)
    try:
        parsed = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GovernanceError(f"{label} 不是 JSON object") from exc
    if not isinstance(parsed, dict):
        raise GovernanceError(f"{label} 必须是 JSON object")
    return parsed


def _load_policy() -> tuple[LifecycleTrustPolicy, dict[str, object]]:
    if not LIFECYCLE_TRUST_POLICY_PATH.is_file() or LIFECYCLE_TRUST_POLICY_PATH.is_symlink():
        raise GovernanceError("尚未初始化 lifecycle public-key trust policy")
    payload = _read_json_regular(
        LIFECYCLE_TRUST_POLICY_PATH,
        maximum=_MAX_POLICY_BYTES,
        label="lifecycle trust policy",
    )
    return _policy_from_payload(payload), payload


def _policy_public_status(payload: Mapping[str, object], policy: LifecycleTrustPolicy) -> dict:
    entries = payload["keys"]
    assert isinstance(entries, list)
    return {
        "configured": True,
        "policy_hash": policy.policy_hash,
        "keys": [
            {
                "key_id": item["key_id"],
                "role": item["role"],
                "public_key_sha256": hashlib.sha256(
                    _decode_public_key(item["public_key"], "public key")
                ).hexdigest(),
            }
            for item in entries
            if isinstance(item, Mapping)
        ],
        "private_keys_stored": False,
    }


def _write_immutable_json(path: Path, payload: Mapping[str, object]) -> None:
    blob = (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.parent.is_symlink() or path.is_symlink():
        raise GovernanceError("不可变治理产物路径不安全")
    try:
        with path.open("xb") as stream:
            os.chmod(path, 0o600)
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        existing = _read_json_regular(
            path, maximum=max(len(blob), 8 * 1024 * 1024), label=path.name
        )
        if existing != dict(payload):
            raise GovernanceError("不可变治理产物身份冲突") from None


async def initialize_trust_policy(keys: list[Mapping[str, object]]) -> dict:
    ensure_dirs()
    payload: dict[str, object] = {
        "schema_version": "quantfactory.lifecycle-trust-policy-public.v1",
        "keys": [dict(item) for item in keys],
    }
    policy = _policy_from_payload(payload)
    if LIFECYCLE_TRUST_POLICY_PATH.exists() or LIFECYCLE_TRUST_POLICY_PATH.is_symlink():
        raise GovernanceError("lifecycle trust policy 已初始化；为防换钥改写，Web 拒绝覆盖")
    _write_immutable_json(LIFECYCLE_TRUST_POLICY_PATH, payload)
    return _policy_public_status(payload, policy)


def _registry(*, create: bool) -> CandidateLifecycleRegistry | None:
    policy, _payload = _load_policy()
    if not create and not CANDIDATE_LIFECYCLE_PATH.exists():
        return None
    try:
        return CandidateLifecycleRegistry(CANDIDATE_LIFECYCLE_PATH, trust_policy=policy)
    except (LifecycleError, OSError, ValueError) as exc:
        raise GovernanceError(str(exc)) from None


def _state(candidate_id: str) -> dict[str, object]:
    if _SHA_RE.fullmatch(candidate_id) is None:
        raise GovernanceError("candidate_id 必须是 SHA-256")
    try:
        registry = _registry(create=False)
    except GovernanceError:
        registry = None
    if registry is None:
        stage = CandidateStage.IDEA
        result = {
            "candidate_id": candidate_id,
            "stage": stage.value,
            "transition_count": 0,
            "evidence_hashes": {},
            "latest_event_hash": None,
            "export_approved": False,
            "export_revoked": False,
            "revocation_event_hash": None,
        }
    else:
        result = registry.state(candidate_id).to_dict()
        stage = CandidateStage(result["stage"])
    next_items = []
    for next_stage in sorted(allowed_next_stages(stage), key=lambda item: item.value):
        next_items.append(
            {
                "stage": next_stage.value,
                "required_role": required_approval_role(next_stage).value,
                "required_evidence_keys": sorted(required_evidence_keys(next_stage)),
            }
        )
    return {**result, "next": next_items}


def _frozen_events() -> list[dict[str, object]]:
    if not EXPERIMENT_REGISTRY_PATH.is_file() or EXPERIMENT_REGISTRY_PATH.is_symlink():
        return []
    try:
        registry = ExperimentRegistry(EXPERIMENT_REGISTRY_PATH, read_only=True)
        events = registry.events()
    except Exception as exc:  # noqa: BLE001 - projection must fail closed
        raise GovernanceError(f"experiment registry 校验失败: {type(exc).__name__}") from None
    return [
        {
            **event.payload,
            "recorded_at": event.created_at,
            "experiment_event_hash": event.event_hash,
            "run_id": event.context.get("run_id"),
        }
        for event in events
        if event.stage == "human.freeze" and event.status is ExperimentStatus.FROZEN
    ]


def _m6_candidates() -> tuple[list[dict[str, object]], list[str]]:
    items: list[dict[str, object]] = []
    invalid: list[str] = []
    if not _M6_ROOT.exists() or _M6_ROOT.is_symlink():
        return items, invalid
    for directory in sorted(_M6_ROOT.iterdir(), key=lambda item: item.name, reverse=True):
        if not directory.is_dir() or directory.is_symlink():
            continue
        try:
            handoff = load_m6_handoff(directory.name)
            result = optimization_result_from_dict(handoff.result)
        except Exception as exc:  # noqa: BLE001 - list invalid evidence without exposing paths
            invalid.append(f"{directory.name}: {redact_secrets(exc)}")
            continue
        items.append(
            {
                "m6_run_id": handoff.run_id,
                "family_id": result.family_id,
                "result_hash": result.result_hash,
                "recommended_candidate_id": result.recommended_candidate_id,
                "strategy_artifact_hash": (
                    handoff.catalog[result.recommended_candidate_id].get("artifact_hash")
                    if result.recommended_candidate_id is not None
                    else None
                ),
                "ranked_candidate_ids": list(result.ranked_candidate_ids),
                "ranked_candidates": [
                    {
                        "candidate_id": candidate_id,
                        "rank": rank,
                        "artifact_hash": handoff.catalog[candidate_id].get("artifact_hash"),
                        "parameters": handoff.catalog[candidate_id].get("parameters", {}),
                        "recommended": candidate_id == result.recommended_candidate_id,
                    }
                    for rank, candidate_id in enumerate(result.ranked_candidate_ids, start=1)
                ],
                "evidence_manifest_hash": handoff.evidence_manifest_hash,
                "snapshot_id": handoff.scenario["data_snapshot"],
                "validation_window": handoff.result["run_contract"]["validation_window"],  # type: ignore[index]
            }
        )
    return items, invalid


def _exports() -> tuple[list[dict[str, object]], list[str]]:
    items: list[dict[str, object]] = []
    invalid: list[str] = []
    registry: CandidateLifecycleRegistry | None = None
    try:
        registry = _registry(create=False)
    except GovernanceError:
        pass
    if not EXPORT_CANDIDATES_DIR.exists() or EXPORT_CANDIDATES_DIR.is_symlink():
        return items, invalid
    for directory in sorted(EXPORT_CANDIDATES_DIR.iterdir(), key=lambda item: item.name):
        if not directory.is_dir() or directory.is_symlink():
            continue
        try:
            package = verify_export_candidate_package(directory)
            approval = None
            if registry is not None:
                try:
                    approval = verify_export_approval(
                        package, lifecycle_registry=registry
                    ).to_dict()
                except Exception:  # noqa: BLE001 - candidate can truthfully remain unapproved
                    approval = None
            items.append(
                {
                    "package_id": package.package_id,
                    "candidate_id": package.candidate_id,
                    "manifest_hash": package.manifest_hash,
                    "strategy_artifact_hash": package.strategy_artifact_hash,
                    "clean_replay_report_hash": package.clean_replay_report_hash,
                    "execution_contract_hash": package.execution_contract_hash,
                    "known_limitations_hash": package.known_limitations_hash,
                    "file_count": len(package.files),
                    "status": "EXPORT_APPROVED" if approval else "EXPORT_CANDIDATE",
                    "approval": approval,
                }
            )
        except Exception as exc:  # noqa: BLE001
            invalid.append(f"{directory.name}: {type(exc).__name__}")
    return items, invalid


async def summary() -> dict[str, object]:
    m6, invalid_m6 = _m6_candidates()
    frozen = _frozen_events()
    exports, invalid_exports = _exports()
    lifecycle_candidates: set[str] = set()
    try:
        registry = _registry(create=False)
        if registry is not None:
            lifecycle_candidates.update(event.candidate_id for event in registry.events())
    except GovernanceError:
        pass
    candidates = sorted(
        {
            *(
                str(candidate_id)
                for item in m6
                for candidate_id in item["ranked_candidate_ids"]  # type: ignore[union-attr]
            ),
            *(str(item["candidate_id"]) for item in frozen),
            *(str(item["candidate_id"]) for item in exports),
            *lifecycle_candidates,
        }
    )
    try:
        policy, payload = _load_policy()
        policy_status = _policy_public_status(payload, policy)
    except GovernanceError as exc:
        policy_status = {
            "configured": False,
            "policy_hash": "",
            "keys": [],
            "private_keys_stored": False,
            "blocker": str(exc),
        }
    return {
        "m6_candidates": m6,
        "invalid_m6": invalid_m6,
        "frozen_candidates": frozen,
        "trust_policy": policy_status,
        "lifecycle": [_state(candidate) for candidate in candidates],
        "exports": exports,
        "invalid_exports": invalid_exports,
        "locked_oos_execution_location": "EXTERNAL_ISOLATED_EVALUATOR_ONLY",
        "web_holds_locked_data": False,
        "web_holds_private_approval_keys": False,
    }


async def validate_locked_request(payload: Mapping[str, object]) -> dict[str, object]:
    """Authenticate one path-free Locked request before browser-side owner signing."""
    try:
        request = locked_evaluation_request_from_dict(payload)
    except Exception as exc:  # noqa: BLE001
        raise GovernanceError(str(exc)) from None
    state = _state(request.candidate_id)
    if state["stage"] != CandidateStage.RESEARCH_CANDIDATE.value:
        raise GovernanceError(
            "Locked OOS 请求只能由 RESEARCH_CANDIDATE 发起；" f"当前阶段为 {state['stage']}"
        )
    raw_evidence = state.get("evidence_hashes")
    if not isinstance(raw_evidence, Mapping):
        raise GovernanceError("lifecycle evidence 结构非法")
    research = raw_evidence.get(CandidateStage.RESEARCH_CANDIDATE.value)
    if not isinstance(research, Mapping):
        raise GovernanceError("RESEARCH_CANDIDATE evidence 不存在")
    if request.protocol_hash != research.get("sealed_protocol_hash"):
        raise GovernanceError("Locked request protocol_hash 与已晋级协议不一致")
    if request.evaluator_identity_hash != research.get("external_evaluator_identity_hash"):
        raise GovernanceError("Locked request evaluator identity 与已晋级证据不一致")
    return {
        "request": request.to_dict(),
        "request_hash": request.request_hash,
        "owner_role": ApprovalRole.RESEARCH_OWNER.value,
        "signature_algorithm": "Ed25519",
        "signature_payload": "REQUEST_HASH_BYTES",
        "web_reads_locked_data": False,
    }


async def freeze_candidate(
    *,
    m6_run_id: str,
    candidate_id: str,
    approved_by: str,
    approval_reference: str,
) -> dict[str, object]:
    try:
        handoff = load_m6_handoff(m6_run_id)
        result = optimization_result_from_dict(handoff.result)
    except (M7HandoffError, ValueError) as exc:
        raise GovernanceError(str(exc)) from None
    if candidate_id not in result.ranked_candidate_ids:
        raise GovernanceError("只能冻结 M6 已通过硬约束并进入排名的候选")
    registry = ExperimentRegistry(EXPERIMENT_REGISTRY_PATH)
    run_id = handoff.run_manifest.get("run_id")
    attempts = registry.attempts(result.family_id)
    existing = next(
        (
            event.payload
            for event in attempts
            if event.stage == "human.freeze"
            and event.payload.get("candidate_id") == candidate_id
            and event.payload.get("optimization_result_hash") == result.result_hash
        ),
        None,
    )
    if existing is not None:
        return {**existing, "already_frozen": True}
    context_event = next(
        (
            event
            for event in attempts
            if event.context.get("run_id") == run_id
            and event.stage == "selection"
            and event.payload.get("candidate_id") == candidate_id
        ),
        None,
    )
    if context_event is None:
        raise GovernanceError("找不到与 M6 bundle 匹配的 experiment selection event")
    try:
        frozen = freeze_optimization_candidate(
            result,
            candidate_id=candidate_id,
            approved_by=approved_by,
            approval_reference=approval_reference,
            experiment_registry=registry,
            experiment_context=context_event.context,
        )
    except Exception as exc:  # noqa: BLE001
        raise GovernanceError(str(exc)) from None
    payload = frozen.to_dict()
    _write_immutable_json(FROZEN_CANDIDATES_DIR / f"{frozen.freeze_hash}.json", payload)
    return {**payload, "already_frozen": False}


async def build_transition_request(
    *,
    candidate_id: str,
    to_stage: str,
    evidence_hashes: Mapping[str, str],
    actor: str,
    reason: str,
    nonce: str,
) -> dict[str, object]:
    state = _state(candidate_id)
    try:
        request = LifecycleTransitionRequest(
            candidate_id=candidate_id,
            from_stage=state["stage"],
            to_stage=to_stage,
            evidence_hashes=evidence_hashes,
            actor=actor,
            reason=reason,
            nonce=nonce,
        )
    except LifecycleError as exc:
        raise GovernanceError(str(exc)) from None
    return {
        "request": request.to_dict(),
        "request_hash": request.request_hash,
        "required_role": request.required_role.value,
        "signature_algorithm": "Ed25519",
        "private_key_required_outside_web": True,
    }


async def import_signed_transition(payload: Mapping[str, object]) -> dict[str, object]:
    try:
        signed = signed_lifecycle_transition_from_dict(payload)
        registry = _registry(create=True)
        assert registry is not None
        state = registry.transition(signed)
    except (LifecycleError, GovernanceError, ValueError) as exc:
        raise GovernanceError(str(exc)) from None
    return {
        "imported": True,
        "request_hash": signed.request.request_hash,
        "state": state.to_dict(),
    }


async def import_locked_chain(
    *,
    signed_request: Mapping[str, object],
    owner_public_keys: Mapping[str, str],
    receipt: Mapping[str, object],
    evaluator_public_key: str,
    actor: str,
    reason: str,
    nonce: str,
) -> dict[str, object]:
    owner_keys = {
        key_id: _decode_public_key(value, f"owner key {key_id}")
        for key_id, value in owner_public_keys.items()
    }
    try:
        signed = signed_locked_evaluation_request_from_dict(signed_request)
        request = verify_signed_locked_evaluation_request(
            signed,
            trust_policy=LockedEvaluationTrustPolicy(owner_keys),
        )
        parsed_receipt = locked_evaluation_receipt_from_dict(receipt)
        evaluator_key = _decode_public_key(evaluator_public_key, "evaluator public key")
        verify_locked_evaluation_receipt(
            parsed_receipt,
            evaluator_public_key=evaluator_key,
            expected_request=request,
        )
    except Exception as exc:  # noqa: BLE001
        raise GovernanceError(str(exc)) from None
    bundle = {
        "schema_version": "quantfactory.web-verified-locked-chain.v1",
        "signed_request": dict(signed_request),
        "owner_public_keys": dict(owner_public_keys),
        "receipt": dict(receipt),
        "evaluator_public_key": evaluator_public_key,
        "request_hash": request.request_hash,
        "receipt_hash": parsed_receipt.receipt_hash,
    }
    _write_immutable_json(
        LOCKED_RECEIPTS_DIR / f"{parsed_receipt.receipt_hash}.json",
        bundle,
    )
    current = _state(request.candidate_id)
    transition = None
    blocker = ""
    if current["stage"] == CandidateStage.RESEARCH_CANDIDATE.value:
        try:
            transition_request = locked_oos_pass_request(
                candidate_id=request.candidate_id,
                receipt=parsed_receipt,
                evaluator_public_key=evaluator_key,
                expected_request=request,
                expected_evaluator_identity_hash=request.evaluator_identity_hash,
                actor=actor,
                reason=reason,
                nonce=nonce,
            )
            transition = transition_request.to_dict()
        except LifecycleError as exc:
            raise GovernanceError(str(exc)) from None
    else:
        blocker = (
            f"签名链已验证并保存，但 lifecycle 当前为 {current['stage']}；"
            "先完成 RESEARCH_CANDIDATE 后再生成 LOCKED_OOS_PASS 签名请求"
        )
    return {
        "verified": True,
        "request_hash": request.request_hash,
        "receipt_hash": parsed_receipt.receipt_hash,
        "candidate_id": request.candidate_id,
        "outcome_status": parsed_receipt.outcome.status.value,
        "lifecycle_request": transition,
        "required_role": ApprovalRole.INDEPENDENT_EVALUATOR.value,
        "blocker": blocker,
    }


async def build_export_approval_request(
    package_id: str,
    *,
    actor: str,
    reason: str,
    nonce: str,
) -> dict[str, object]:
    if _SHA_RE.fullmatch(package_id) is None:
        raise GovernanceError("package_id 必须是 SHA-256")
    try:
        package = verify_export_candidate_package(EXPORT_CANDIDATES_DIR / package_id)
        registry = _registry(create=True)
        assert registry is not None
        state = registry.state(package.candidate_id)
        campaign_hash = state.evidence_hashes[CandidateStage.ENGINEERING_VALID.value].get(
            "campaign_binding_hash"
        )
        request = LifecycleTransitionRequest(
            candidate_id=package.candidate_id,
            from_stage=state.stage,
            to_stage=CandidateStage.EXPORT_APPROVED,
            evidence_hashes={
                "export_candidate_manifest_hash": package.manifest_hash,
                "clean_replay_report_hash": package.clean_replay_report_hash,
                "external_execution_contract_hash": package.execution_contract_hash,
                "known_limitations_hash": package.known_limitations_hash,
                **({"campaign_binding_hash": campaign_hash} if campaign_hash is not None else {}),
            },
            actor=actor,
            reason=reason,
            nonce=nonce,
        )
    except Exception as exc:  # noqa: BLE001
        raise GovernanceError(str(exc)) from None
    return {
        "request": request.to_dict(),
        "request_hash": request.request_hash,
        "required_role": request.required_role.value,
        "signature_algorithm": "Ed25519",
        "private_key_required_outside_web": True,
    }


async def export_approval_receipt(package_id: str) -> dict[str, object]:
    if _SHA_RE.fullmatch(package_id) is None:
        raise GovernanceError("package_id 必须是 SHA-256")
    try:
        package = verify_export_candidate_package(EXPORT_CANDIDATES_DIR / package_id)
        registry = _registry(create=False)
        if registry is None:
            raise GovernanceError("candidate lifecycle registry 尚未创建")
        return verify_export_approval(package, lifecycle_registry=registry).to_dict()
    except GovernanceError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise GovernanceError(str(exc)) from None


def export_package_root(package_id: str) -> Path:
    if _SHA_RE.fullmatch(package_id) is None:
        raise GovernanceError("package_id 必须是 SHA-256")
    try:
        return verify_export_candidate_package(EXPORT_CANDIDATES_DIR / package_id).root
    except Exception as exc:  # noqa: BLE001
        raise GovernanceError(str(exc)) from None


__all__ = [
    "GovernanceError",
    "build_export_approval_request",
    "build_transition_request",
    "export_approval_receipt",
    "export_package_root",
    "freeze_candidate",
    "import_locked_chain",
    "import_signed_transition",
    "initialize_trust_policy",
    "summary",
    "validate_locked_request",
]
