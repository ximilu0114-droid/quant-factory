from __future__ import annotations

import os
import sqlite3
from itertools import pairwise
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.productization import (
    ApprovalRole,
    CandidateLifecycleRegistry,
    CandidateStage,
    LifecycleError,
    LifecycleTransitionRequest,
    LifecycleTrustPolicy,
    SignedLifecycleTransition,
    lifecycle_transition_request_from_dict,
    sign_transition_request,
    signed_lifecycle_transition_from_dict,
)

CANDIDATE = "c" * 64

STAGE_EVIDENCE = {
    CandidateStage.ENGINEERING_VALID: {
        "m2_engineering_report_hash": "1" * 64,
        "m3_evidence_manifest_hash": "2" * 64,
        "m4_engineering_report_hash": "3" * 64,
        "m5_strategy_artifact_hash": "4" * 64,
        "m6_optimization_result_hash": "5" * 64,
        "m7_engineering_report_hash": "6" * 64,
    },
    CandidateStage.RESEARCH_CANDIDATE: {
        "sealed_protocol_hash": "7" * 64,
        "candidate_freeze_hash": "8" * 64,
        "external_evaluator_identity_hash": "9" * 64,
        "locked_vault_reservation_hash": "a" * 64,
    },
    CandidateStage.LOCKED_OOS_PASS: {
        "locked_oos_result_hash": "b" * 64,
        "one_time_credential_consumption_hash": "c" * 64,
        "locked_vault_audit_head_hash": "d" * 64,
        "independent_evaluator_environment_hash": "e" * 64,
    },
    CandidateStage.FORWARD_OBSERVED: {
        "forward_report_hash": "f" * 64,
        "forward_ledger_head_hash": "0" * 64,
        "forward_campaign_id": "1" * 64,
    },
    CandidateStage.EXPORT_APPROVED: {
        "export_candidate_manifest_hash": "2" * 64,
        "clean_replay_report_hash": "3" * 64,
        "external_execution_contract_hash": "4" * 64,
        "known_limitations_hash": "5" * 64,
    },
}

ROLE_FOR_STAGE = {
    CandidateStage.ENGINEERING_VALID: ApprovalRole.ENGINEERING_REVIEWER,
    CandidateStage.RESEARCH_CANDIDATE: ApprovalRole.RESEARCH_OWNER,
    CandidateStage.LOCKED_OOS_PASS: ApprovalRole.INDEPENDENT_EVALUATOR,
    CandidateStage.FORWARD_OBSERVED: ApprovalRole.FORWARD_REVIEWER,
    CandidateStage.EXPORT_APPROVED: ApprovalRole.EXPORT_OWNER,
}


def _raw_public(private: Ed25519PrivateKey) -> bytes:
    return private.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


def _keys():
    private = {role: Ed25519PrivateKey.generate() for role in ApprovalRole}
    policy = LifecycleTrustPolicy(
        {f"key-{role.value.lower()}": (role, _raw_public(key)) for role, key in private.items()}
    )
    return private, policy


def _signed(
    private,
    *,
    from_stage: CandidateStage,
    to_stage: CandidateStage,
    nonce: str,
):
    role = ROLE_FOR_STAGE[to_stage]
    request = LifecycleTransitionRequest(
        candidate_id=CANDIDATE,
        from_stage=from_stage,
        to_stage=to_stage,
        evidence_hashes=STAGE_EVIDENCE[to_stage],
        actor=f"actor-{role.value.lower()}",
        reason=f"reviewed all evidence for {to_stage.value}",
        nonce=nonce,
    )
    return sign_transition_request(
        request,
        key_id=f"key-{role.value.lower()}",
        private_key=private[role],
    )


def test_full_signed_sequence_is_non_skippable_and_persistent(tmp_path: Path) -> None:
    private, policy = _keys()
    path = tmp_path / "lifecycle.sqlite3"
    registry = CandidateLifecycleRegistry(path, trust_policy=policy)
    stages = tuple(CandidateStage)

    assert registry.state(CANDIDATE).stage is CandidateStage.IDEA
    for index, (from_stage, to_stage) in enumerate(pairwise(stages)):
        state = registry.transition(
            _signed(
                private,
                from_stage=from_stage,
                to_stage=to_stage,
                nonce=f"nonce-{index}",
            )
        )
        assert state.stage is to_stage

    reloaded = CandidateLifecycleRegistry(path, trust_policy=policy).state(CANDIDATE)
    assert reloaded.stage is CandidateStage.EXPORT_APPROVED
    assert reloaded.export_approved is True
    assert reloaded.transition_count == 5
    assert set(reloaded.evidence_hashes) == {item.value for item in stages[1:]}
    with pytest.raises(TypeError):
        reloaded.evidence_hashes["IDEA"] = {}  # type: ignore[index]
    assert registry.verify() == 5
    assert os.stat(path, follow_symlinks=False).st_mode & 0o777 == 0o600


def test_unsigned_and_signed_transition_parsers_reject_identity_changes() -> None:
    private, _policy = _keys()
    signed = _signed(
        private,
        from_stage=CandidateStage.IDEA,
        to_stage=CandidateStage.ENGINEERING_VALID,
        nonce="parser-roundtrip",
    )
    assert lifecycle_transition_request_from_dict(signed.request.to_dict()) == signed.request
    assert signed_lifecycle_transition_from_dict(signed.to_dict()) == signed
    tampered = signed.to_dict()
    tampered["request_hash"] = "0" * 64
    with pytest.raises(LifecycleError, match="request_hash"):
        signed_lifecycle_transition_from_dict(tampered)


def test_locked_oos_can_go_directly_to_export_without_forward_wait(tmp_path: Path) -> None:
    private, policy = _keys()
    registry = CandidateLifecycleRegistry(tmp_path / "lifecycle.sqlite3", trust_policy=policy)
    stages = (
        CandidateStage.IDEA,
        CandidateStage.ENGINEERING_VALID,
        CandidateStage.RESEARCH_CANDIDATE,
        CandidateStage.LOCKED_OOS_PASS,
        CandidateStage.EXPORT_APPROVED,
    )

    for index, (from_stage, to_stage) in enumerate(pairwise(stages)):
        registry.transition(
            _signed(
                private,
                from_stage=from_stage,
                to_stage=to_stage,
                nonce=f"direct-export-{index}",
            )
        )

    state = registry.state(CANDIDATE)
    assert state.stage is CandidateStage.EXPORT_APPROVED
    assert state.transition_count == 4
    assert CandidateStage.FORWARD_OBSERVED.value not in state.evidence_hashes
    assert state.export_approved is True


def test_jump_missing_or_extra_evidence_is_rejected_before_signature() -> None:
    with pytest.raises(LifecycleError, match="跳级"):
        LifecycleTransitionRequest(
            candidate_id=CANDIDATE,
            from_stage=CandidateStage.IDEA,
            to_stage=CandidateStage.RESEARCH_CANDIDATE,
            evidence_hashes=STAGE_EVIDENCE[CandidateStage.RESEARCH_CANDIDATE],
            actor="owner",
            reason="skip engineering",
            nonce="jump",
        )
    missing = dict(STAGE_EVIDENCE[CandidateStage.ENGINEERING_VALID])
    missing.pop("m2_engineering_report_hash")
    with pytest.raises(LifecycleError, match="精确包含"):
        LifecycleTransitionRequest(
            candidate_id=CANDIDATE,
            from_stage=CandidateStage.IDEA,
            to_stage=CandidateStage.ENGINEERING_VALID,
            evidence_hashes=missing,
            actor="owner",
            reason="missing evidence",
            nonce="missing",
        )
    extra = dict(STAGE_EVIDENCE[CandidateStage.ENGINEERING_VALID], unknown="f" * 64)
    with pytest.raises(LifecycleError, match="精确包含"):
        LifecycleTransitionRequest(
            candidate_id=CANDIDATE,
            from_stage=CandidateStage.IDEA,
            to_stage=CandidateStage.ENGINEERING_VALID,
            evidence_hashes=extra,
            actor="owner",
            reason="extra evidence",
            nonce="extra",
        )


def test_one_public_key_cannot_impersonate_two_approval_roles() -> None:
    shared = Ed25519PrivateKey.generate()
    with pytest.raises(LifecycleError, match="public key 复用"):
        LifecycleTrustPolicy(
            {
                "engineering": (
                    ApprovalRole.ENGINEERING_REVIEWER,
                    _raw_public(shared),
                ),
                "research": (
                    ApprovalRole.RESEARCH_OWNER,
                    _raw_public(shared),
                ),
            }
        )


def test_wrong_role_tampered_signature_and_replay_fail_closed(tmp_path: Path) -> None:
    private, policy = _keys()
    registry = CandidateLifecycleRegistry(tmp_path / "lifecycle.sqlite3", trust_policy=policy)
    signed = _signed(
        private,
        from_stage=CandidateStage.IDEA,
        to_stage=CandidateStage.ENGINEERING_VALID,
        nonce="first",
    )
    wrong_role = SignedLifecycleTransition(
        request=signed.request,
        key_id="key-research_owner",
        signature=private[ApprovalRole.RESEARCH_OWNER].sign(json_bytes(signed.request.to_dict())),
    )
    with pytest.raises(LifecycleError, match="不允许当前角色"):
        registry.transition(wrong_role)
    bad_signature = SignedLifecycleTransition(
        request=signed.request,
        key_id=signed.key_id,
        signature=bytes([signed.signature[0] ^ 1]) + signed.signature[1:],
    )
    with pytest.raises(LifecycleError, match="signature"):
        registry.transition(bad_signature)

    registry.transition(signed)
    with pytest.raises(LifecycleError, match="current stage|已使用"):
        registry.transition(signed)
    assert registry.verify() == 1


def json_bytes(value: object) -> bytes:
    import json

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def test_actor_reason_or_evidence_tamper_invalidates_signature(tmp_path: Path) -> None:
    private, policy = _keys()
    registry = CandidateLifecycleRegistry(tmp_path / "lifecycle.sqlite3", trust_policy=policy)
    signed = _signed(
        private,
        from_stage=CandidateStage.IDEA,
        to_stage=CandidateStage.ENGINEERING_VALID,
        nonce="signed-original",
    )
    changed = LifecycleTransitionRequest(
        candidate_id=CANDIDATE,
        from_stage=CandidateStage.IDEA,
        to_stage=CandidateStage.ENGINEERING_VALID,
        evidence_hashes=STAGE_EVIDENCE[CandidateStage.ENGINEERING_VALID],
        actor="different-actor",
        reason=signed.request.reason,
        nonce=signed.request.nonce,
    )
    tampered = SignedLifecycleTransition(
        request=changed,
        key_id=signed.key_id,
        signature=signed.signature,
    )

    with pytest.raises(LifecycleError, match="signature"):
        registry.transition(tampered)
    assert registry.state(CANDIDATE).stage is CandidateStage.IDEA


def test_trust_policy_change_and_database_tamper_are_detected(tmp_path: Path) -> None:
    private, policy = _keys()
    path = tmp_path / "lifecycle.sqlite3"
    registry = CandidateLifecycleRegistry(path, trust_policy=policy)
    registry.transition(
        _signed(
            private,
            from_stage=CandidateStage.IDEA,
            to_stage=CandidateStage.ENGINEERING_VALID,
            nonce="first",
        )
    )

    changed_keys = dict(policy.keys)
    replacement = Ed25519PrivateKey.generate()
    changed_keys["key-engineering_reviewer"] = (
        ApprovalRole.ENGINEERING_REVIEWER,
        _raw_public(replacement),
    )
    with pytest.raises(LifecycleError, match="trust policy|signature"):
        CandidateLifecycleRegistry(path, trust_policy=LifecycleTrustPolicy(changed_keys))

    connection = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "UPDATE candidate_lifecycle_events SET reason = 'rewrite' WHERE sequence = 1"
            )
        connection.execute("DROP TRIGGER candidate_lifecycle_events_no_update")
        connection.execute(
            "UPDATE candidate_lifecycle_events SET reason = 'out-of-band' WHERE sequence = 1"
        )
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(LifecycleError, match="request_hash|signature|event_hash"):
        registry.verify()


def test_symlink_or_deleted_database_is_never_followed_or_recreated(tmp_path: Path) -> None:
    _private, policy = _keys()
    target = tmp_path / "target.sqlite3"
    target.write_bytes(b"")
    link = tmp_path / "link.sqlite3"
    link.symlink_to(target)
    with pytest.raises((ValueError, LifecycleError), match="symlink|唯一私有"):
        CandidateLifecycleRegistry(link, trust_policy=policy)

    path = tmp_path / "lifecycle.sqlite3"
    registry = CandidateLifecycleRegistry(path, trust_policy=policy)
    path.unlink()
    with pytest.raises(LifecycleError, match="数据库缺失"):
        registry.verify()
    assert not path.exists()
