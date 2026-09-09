from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import ValidationError

import src.research_protocol.paths as protocol_paths
from src.data_access import DateWindow
from src.data_layer import universe
from src.locked_evaluator import LockedEvaluationRequest
from src.productization import (
    ApprovalRole,
    CandidateStage,
    LifecycleTransitionRequest,
    sign_transition_request,
)
from src.research_protocol import (
    BacktestKernel,
    Benchmark,
    CostProfile,
    ExecutionTiming,
    LiquidityFloor,
    OOSWindow,
    PromotionGate,
    ResearchProtocol,
    TrialBudget,
    TurnoverCap,
    WebDeploymentScope,
)
from src.web.contracts import DataSnapshotRequest
from src.web.services import data_admin, governance, protocols


def _decided_protocol(name: str) -> ResearchProtocol:
    return ResearchProtocol(
        name=name,
        backtest_kernel=BacktestKernel.SELF_BUILT.value,
        asset_scope="a_share_common_stock",
        default_universe="point_in_time_hs300",
        benchmark=Benchmark(code="000300.SH", total_return=True, risk_free_code="ZERO"),
        gross_exposure_cap=0.95,
        single_name_weight_cap=0.10,
        turnover_cap=TurnoverCap(daily_max=0.20, annual_max=20.0),
        liquidity_floor=LiquidityFloor(
            min_avg_daily_amount=50_000_000.0,
            max_participation_rate=0.05,
        ),
        locked_oos_window=OOSWindow(
            train_start="2020-01-02",
            train_end="2022-12-30",
            valid_end="2023-12-29",
            locked_oos_start="2024-01-02",
            locked_oos_end="2025-12-31",
            min_effective_n=120,
        ),
        web_deployment_scope=WebDeploymentScope.LOCAL_ONLY.value,
        cost=CostProfile(
            commission_bps=1.5,
            commission_min=5.0,
            stamp_tax_bps=5.0,
            transfer_fee_bps=0.1,
            slippage_bps=10.0,
            impact_enabled=True,
            stress_multiplier=2.0,
        ),
        execution=ExecutionTiming(signal_decision_time="close", execution_time="open_next"),
        trial_budget=TrialBudget(
            max_candidates=200,
            max_wallclock_seconds=3600,
            max_family_size=50,
        ),
        promotion_gate=PromotionGate(
            min_wf_robustness=0.6,
            min_cpcv_ci_low=0.0,
            max_holm_p_adjusted=0.05,
            min_param_plateau=0.4,
            min_locked_oos_effective_n=60,
            significance_alpha=0.05,
            min_statistical_power=0.8,
        ),
    )


def test_protocol_web_service_saves_seals_and_revises_immutably(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "protocols"
    monkeypatch.setattr(protocols, "PROTOCOLS_DIR", root)
    monkeypatch.setattr(protocol_paths, "PROTOCOLS_DIR", root)
    draft = _decided_protocol("campaign_web")

    saved = asyncio.run(
        protocols.save_draft(
            draft.name,
            draft.to_dict(),
            expected_revision=None,
        )
    )
    assert saved["saved"] is True
    assert saved["seal_ready"] is True
    with pytest.raises(protocols.ProtocolServiceError, match="已变化"):
        asyncio.run(
            protocols.save_draft(
                draft.name,
                draft.to_dict(),
                expected_revision="0" * 64,
            )
        )

    sealed = asyncio.run(
        protocols.seal(
            draft.name,
            author="owner",
            expected_revision=saved["draft_revision"],
        )
    )
    assert sealed["sealed"] is True
    assert sealed["version"] == "0.0.1"
    revised = asyncio.run(
        protocols.revise(
            draft.name,
            base_content_hash=sealed["content_hash"],
            patch={"gross_exposure_cap": 0.90},
            author="owner",
            bump="patch",
        )
    )
    assert revised["version"] == "0.0.2"
    assert revised["parent_content_hash"] == sealed["content_hash"]
    assert len(list((root / draft.name).glob("*.yaml"))) == 2


def test_snapshot_plan_is_explicit_and_performs_no_network_or_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A clean checkout has no owner's local stock pools; supply the test's own inputs.
    pool_root = tmp_path / "universe"
    pool_root.mkdir()
    (pool_root / "test.csv").write_text("ts_code\n000001.SZ\n600000.SH\n", encoding="utf-8")
    (pool_root / "pools.json").write_text(
        json.dumps({"pools": {"default": {"file": "test.csv"}}}), encoding="utf-8"
    )
    monkeypatch.setattr(universe, "UNIVERSE_DIR", pool_root)
    payload = DataSnapshotRequest.model_validate(
        {
            "snapshot_id": "web-plan-only",
            "start": "2025-01-02",
            "end": "2025-01-10",
            "pool_name": "default",
            "tables": ["trade_cal", "daily"],
            "fields": ["close", "volume"],
            "index_codes": [],
            "benchmark_codes": [],
            "protocol_name": None,
            "protocol_content_hash": None,
        }
    )
    result = asyncio.run(data_admin.plan(payload.model_dump(mode="json")))
    assert result["status"] == "PLAN_READY"
    assert result["network_started"] is False
    assert result["snapshot_created"] is False
    assert result["request_count"] == 3  # One calendar request plus one per stock.
    assert result["protocol_binding"]["sealed"] is False

    with pytest.raises(ValidationError, match="必须同时提供"):
        DataSnapshotRequest.model_validate(
            {
                **payload.model_dump(mode="json"),
                "protocol_name": "campaign_web",
                "protocol_content_hash": None,
            }
        )


def _raw_public(private: Ed25519PrivateKey) -> bytes:
    return private.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


def _evidence(stage: CandidateStage) -> dict[str, str]:
    keys = {
        CandidateStage.ENGINEERING_VALID: (
            "m2_engineering_report_hash",
            "m3_evidence_manifest_hash",
            "m4_engineering_report_hash",
            "m5_strategy_artifact_hash",
            "m6_optimization_result_hash",
            "m7_engineering_report_hash",
        ),
        CandidateStage.RESEARCH_CANDIDATE: (
            "sealed_protocol_hash",
            "candidate_freeze_hash",
            "external_evaluator_identity_hash",
            "locked_vault_reservation_hash",
        ),
    }[stage]
    return {key: f"{index:x}" * 64 for index, key in enumerate(keys, start=1)}


def test_governance_imports_role_signatures_and_validates_locked_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(governance, "LIFECYCLE_TRUST_POLICY_PATH", tmp_path / "trust.json")
    monkeypatch.setattr(governance, "CANDIDATE_LIFECYCLE_PATH", tmp_path / "lifecycle.sqlite3")
    monkeypatch.setattr(governance, "EXPERIMENT_REGISTRY_PATH", tmp_path / "missing.sqlite3")
    monkeypatch.setattr(governance, "EXPORT_CANDIDATES_DIR", tmp_path / "exports")
    monkeypatch.setattr(governance, "_M6_ROOT", tmp_path / "m6")
    private = {role: Ed25519PrivateKey.generate() for role in ApprovalRole}
    keys = [
        {
            "key_id": f"key-{role.value.lower()}",
            "role": role.value,
            "public_key": base64.b64encode(_raw_public(private[role])).decode("ascii"),
        }
        for role in ApprovalRole
    ]
    policy = asyncio.run(governance.initialize_trust_policy(keys))
    assert policy["configured"] is True
    candidate_id = "a" * 64

    engineering = LifecycleTransitionRequest(
        candidate_id=candidate_id,
        from_stage=CandidateStage.IDEA,
        to_stage=CandidateStage.ENGINEERING_VALID,
        evidence_hashes=_evidence(CandidateStage.ENGINEERING_VALID),
        actor="engineering-reviewer",
        reason="verified engineering evidence",
        nonce="engineering-1",
    )
    engineering_signed = sign_transition_request(
        engineering,
        key_id="key-engineering_reviewer",
        private_key=private[ApprovalRole.ENGINEERING_REVIEWER],
    )
    imported = asyncio.run(governance.import_signed_transition(engineering_signed.to_dict()))
    assert imported["state"]["stage"] == CandidateStage.ENGINEERING_VALID.value

    research_evidence = _evidence(CandidateStage.RESEARCH_CANDIDATE)
    research = LifecycleTransitionRequest(
        candidate_id=candidate_id,
        from_stage=CandidateStage.ENGINEERING_VALID,
        to_stage=CandidateStage.RESEARCH_CANDIDATE,
        evidence_hashes=research_evidence,
        actor="research-owner",
        reason="candidate and evaluator identities frozen",
        nonce="research-1",
    )
    research_signed = sign_transition_request(
        research,
        key_id="key-research_owner",
        private_key=private[ApprovalRole.RESEARCH_OWNER],
    )
    asyncio.run(governance.import_signed_transition(research_signed.to_dict()))

    now = datetime.now(UTC)
    request = LockedEvaluationRequest(
        reservation_id="reservation-1",
        candidate_id=candidate_id,
        protocol_hash=research_evidence["sealed_protocol_hash"],
        snapshot_id="locked-snapshot-1",
        window=DateWindow("2025-01-02", "2025-12-31"),
        locked_manifest_hash="b" * 64,
        candidate_package_hash="c" * 64,
        decision_policy_hash="d" * 64,
        evaluator_identity_hash=research_evidence["external_evaluator_identity_hash"],
        evaluator_environment_hash="e" * 64,
        credential_hash="f" * 64,
        issued_at=now.isoformat(),
        expires_at=(now + timedelta(hours=1)).isoformat(),
        nonce="locked-request-1",
    )
    validated = asyncio.run(governance.validate_locked_request(request.to_dict()))
    assert validated["request_hash"] == request.request_hash
    assert validated["owner_role"] == ApprovalRole.RESEARCH_OWNER.value
    assert validated["web_reads_locked_data"] is False
    summary = asyncio.run(governance.summary())
    assert summary["lifecycle"][0]["candidate_id"] == candidate_id
    assert summary["lifecycle"][0]["stage"] == CandidateStage.RESEARCH_CANDIDATE.value

    mismatched = replace(request, protocol_hash="0" * 64)
    with pytest.raises(governance.GovernanceError, match="protocol_hash"):
        asyncio.run(governance.validate_locked_request(mismatched.to_dict()))
