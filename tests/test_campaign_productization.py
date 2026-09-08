"""Synthetic-only full-history promotion, permanent exposure, and export binding tests."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from src.anti_overfit.capacity_replay import CapacityReplayObservation, evaluate_capacity_replay
from src.anti_overfit.capacity_surface import (
    CapacitySurfaceReport,
    CapacitySurfaceScenario,
    CapacitySurfaceSlice,
    _scenario_hash,
)
from src.anti_overfit.family_statistics import evaluate_oos_candidate_family
from src.anti_overfit.m7_artifact_replay import _scenario_cost
from src.anti_overfit.m7_gate import evaluate_m7_engineering_gate
from src.anti_overfit.pbo import estimate_probability_of_backtest_overfitting
from src.anti_overfit.perturbation import (
    PerturbationObservation,
    PerturbationSpec,
    evaluate_perturbation_matrix,
)
from src.backtest.costs import CostConfig
from src.experiments.campaign import LockedExposureRequest, sign_campaign_document
from src.experiments.campaign_evidence import canonical_hash
from src.locked_evaluator import (
    LockedEvaluationOutcome,
    LockedEvaluationTrustPolicy,
    sign_locked_evaluation_request,
)
from src.locked_evaluator.contracts import sign_locked_evaluation_receipt
from src.locked_evaluator.strategy_adapter import LockedStrategyPackage
from src.optimization.campaign_binding import optimization_universe_identity
from src.optimization.orchestrator import optimization_result_from_dict
from src.productization.campaign_binding import verify_campaign_promotion_binding
from src.productization.evidence_binding import _m6_hash, locked_oos_pass_request
from src.productization.lifecycle import LifecycleError
from tests.test_campaign_m7_evidence import _load, _policy, _run
from tests.test_campaign_registry import _setup
from tests.test_locked_evaluator import _raw_public
from tests.test_locked_strategy_adapter import _package, _request
from tests.test_locked_strategy_adapter import _policy as _locked_policy
from tests.test_web_m7_handoff import _artifact


def _rehashed(payload):
    return {
        **payload,
        "report_hash": canonical_hash({k: v for k, v in payload.items() if k != "report_hash"}),
    }


@pytest.fixture
def promotion(tmp_path):
    registry, keys, trust, authority, signed = _setup(tmp_path, budget=10)
    # Explicitly permissive synthetic assessment thresholds test plumbing only.
    policy = replace(
        _policy(),
        capacity_aums=(1_000_000.0, 2_000_000.0),
        pbo_blocks=4,
        maximum_family_reality_check_p_value=1.0,
        maximum_pbo_probability=1.0,
        minimum_deflated_sharpe_probability=0.0,
    )
    universe = optimization_universe_identity(["000001.SZ"])
    revision = replace(
        signed.document,
        campaign=replace(
            signed.document.campaign,
            universe_id=universe["universe_id"],
            analysis_policy_hash=canonical_hash(policy.to_dict()),
        ),
    )
    registry.register_campaign(
        sign_campaign_document(revision, key_id="owner", private_key=keys["owner"])
    )
    campaign = SimpleNamespace(
        registry=registry,
        revision=revision,
        root=tmp_path,
        artifact=_artifact(1),
        universe=universe,
        paths=[],
    )
    _, first = _run(campaign, "first")
    _run(
        campaign,
        "second",
        curve_change=lambda stages: stages["validation"].update(
            portfolio_nav=[1.0, 1.03, 0.99, 1.02, 1.01]
        ),
    )
    evidence = _load(campaign)
    result = optimization_result_from_dict(first["optimization_result.json"])
    alias = next(
        item["trial_id"] for item in evidence.trials if item["result_hash"] == result.result_hash
    )
    family = evaluate_oos_candidate_family(
        evidence.expected_active_returns,
        family_candidate_count=2,
        n_resamples=policy.n_resamples,
        expected_block_length=policy.expected_block_length,
        confidence_level=policy.confidence_level,
        trading_days_per_year=policy.trading_days_per_year,
        seed=policy.seed,
    )
    pbo = estimate_probability_of_backtest_overfitting(
        evidence.expected_active_returns,
        family_candidate_count=2,
        n_blocks=policy.pbo_blocks,
        selection_metric=policy.pbo_selection_metric,
        max_combinations=policy.pbo_max_combinations,
    )
    base_cost = CostConfig(**evidence.run_contract["cost_config"])
    specs = (
        PerturbationSpec("baseline", "baseline", 0.0, canonical_hash(asdict(base_cost))),
        PerturbationSpec(
            "cost-stress",
            "cost",
            policy.cost_stress_multiplier - 1.0,
            canonical_hash(
                asdict(
                    _scenario_cost(
                        base_cost,
                        participation=base_cost.volume_participation,
                        multiplier=policy.cost_stress_multiplier,
                    )
                )
            ),
        ),
    )
    observations = [
        PerturbationObservation(spec, 0.04 - i * 0.01, -0.01, 1.0 + i, 100, 100, str(i + 1) * 64)
        for i, spec in enumerate(specs)
    ]
    perturbation = evaluate_perturbation_matrix(
        observations,
        candidate_id=alias,
        baseline_scenario_id="baseline",
        required_dimensions=("cost",),
        maximum_return_degradation={"cost": policy.maximum_perturbation_return_degradation},
        maximum_allowed_improvement=policy.maximum_allowed_improvement,
    )
    universe_hash = canonical_hash(["000001.SZ"])
    scenario = CapacitySurfaceScenario(
        0.1,
        0.0,
        universe_hash,
        _scenario_hash(participation_rate=0.1, liquidity_floor=0.0, universe_hash=universe_hash),
    )
    capacity = evaluate_capacity_replay(
        [
            CapacityReplayObservation(
                aum,
                0.04 - i * 0.3,
                100,
                100 - 90 * i,
                1.0,
                1,
                1,
                0,
                i,
                str(i + 3) * 64,
                scenario.scenario_hash,
            )
            for i, aum in enumerate(policy.capacity_aums)
        ],
        baseline_aum=policy.capacity_aums[0],
        minimum_quantity_fill_ratio=policy.minimum_fill_ratio,
        maximum_return_degradation=policy.maximum_capacity_return_degradation,
    )
    surface = CapacitySurfaceReport(
        alias,
        policy.capacity_aums[0],
        policy.capacity_aums,
        policy.participation_rates,
        (0.0,),
        2,
        0,
        0,
        (CapacitySurfaceSlice(scenario, capacity),),
        "0" * 64,
    )
    body = {
        k: v
        for k, v in surface.to_dict().items()
        if k not in {"report_hash", "research_ready", "blockers"}
    }
    surface = replace(surface, report_hash=canonical_hash(body))
    gate = evaluate_m7_engineering_gate(
        family,
        pbo,
        perturbation,
        surface,
        candidate_id=alias,
        maximum_family_reality_check_p_value=policy.maximum_family_reality_check_p_value,
        maximum_pbo_probability=policy.maximum_pbo_probability,
        minimum_deflated_sharpe_probability=policy.minimum_deflated_sharpe_probability,
    )
    matrix = {
        "dates": [day.strftime("%Y-%m-%d") for day in evidence.expected_active_returns.index],
        "columns": list(evidence.expected_active_returns.columns),
        "values": evidence.expected_active_returns.to_numpy().tolist(),
    }
    replay = {
        "selected_candidate_id": alias,
        "candidate_results": {
            key: {
                "total_return": 0.04,
                "max_drawdown": -0.01,
                "sharpe": 0.2,
                "n_days": 5,
                "n_trades": 1,
                "ledger_hash": "1" * 64,
            }
            for key in matrix["columns"]
        },
        "active_returns": matrix,
        "active_returns_hash": canonical_hash(matrix),
        "family_statistics": family.to_dict(),
        "pbo": pbo.to_dict(),
        "perturbation": perturbation.to_dict(),
        "capacity_surface": surface.to_dict(),
        "m7_gate": gate.to_dict(),
        "replay_count": 6,
        "policy": policy.to_dict(),
        "cost_stress_fields": ["commission_rate", "commission_min", "slippage_rate"],
    }
    report = _rehashed(
        {
            "schema_version": "quantfactory.campaign-m7-replay.v1",
            "credibility": "EXPERIMENTAL",
            "campaign_evidence": evidence.public_dict(),
            "selected_trial_id": alias,
            "replay": replay,
            "promotion_allowed": False,
            "research_ready": False,
        }
    )
    kwargs = {
        "registry": registry,
        "campaign_id": revision.campaign.campaign_id,
        "bundle_paths": campaign.paths,
        "artifacts": [campaign.artifact],
        "campaign_m7_report": report,
        "m6_result": result,
        "candidate_id": result.recommended_candidate_id,
        "strategy_artifact": campaign.artifact,
    }
    return SimpleNamespace(**locals())


def test_campaign_m6_hash_and_authoritative_alias_mapping(promotion):
    case = promotion
    assert _m6_hash(case.result) == case.result.result_hash
    changed = replace(
        case.result,
        campaign_identity={**case.result.campaign_identity, "analysis_policy_hash": "9" * 64},
    )
    assert _m6_hash(changed) != case.result.result_hash
    binding = verify_campaign_promotion_binding(**case.kwargs)
    assert binding.to_dict()["candidate_id"] == case.result.recommended_candidate_id
    assert binding.to_dict()["trial_id"] == case.alias != case.result.recommended_candidate_id
    assert binding.verify() == binding.to_dict()
    assert case.gate.status == "ENGINEERING_VALID"


@pytest.mark.parametrize(
    "change", ["alias", "mapping", "policy", "curve", "gate", "stress_threshold", "omit", "head"]
)
def test_campaign_mapping_policy_history_and_reports_cannot_be_forged(promotion, change):
    case = promotion
    kwargs = dict(case.kwargs)
    report = json.loads(json.dumps(case.report))
    if change == "alias":
        report["selected_trial_id"] = "9" * 64
    elif change == "mapping":
        report["campaign_evidence"]["trials"][0]["candidate_id"] = "9" * 64
    elif change == "policy":
        report["replay"]["policy"]["seed"] += 1
    elif change == "curve":
        report["replay"]["active_returns"]["values"][0][0] += 0.1
    elif change == "gate":
        report["replay"]["m7_gate"]["observed"]["pbo_probability"] = 0.123
        gate = report["replay"]["m7_gate"]
        gate["report_hash"] = canonical_hash(
            {
                k: v
                for k, v in gate.items()
                if k not in {"report_hash", "research_ready", "blockers"}
            }
        )
    elif change == "stress_threshold":
        stress = report["replay"]["perturbation"]
        stress["assessments"][0]["maximum_allowed_degradation"] += 1.0
        stress["report_hash"] = canonical_hash(
            {
                k: v
                for k, v in stress.items()
                if k not in {"report_hash", "research_ready", "blockers"}
            }
        )
        gate = report["replay"]["m7_gate"]
        gate["evidence_hashes"]["perturbation"] = stress["report_hash"]
        gate["report_hash"] = canonical_hash(
            {
                k: v
                for k, v in gate.items()
                if k not in {"report_hash", "research_ready", "blockers"}
            }
        )
    elif change == "omit":
        kwargs["bundle_paths"] = case.campaign.paths[:1]
    elif change == "head":
        _run(case.campaign, "third")
    kwargs["campaign_m7_report"] = _rehashed(report)
    with pytest.raises(LifecycleError):
        verify_campaign_promotion_binding(**kwargs)


def test_campaign_engineering_evidence_never_becomes_batch_execution_capability(promotion):
    from src.optimization.orchestrator import FrozenOptimizationCandidate
    from src.productization import research_candidate_request

    case = promotion
    binding = verify_campaign_promotion_binding(**case.kwargs)
    body = {
        "schema_version": "quantfactory.frozen-optimization-candidate.v1",
        "family_id": case.result.family_id,
        "candidate_id": case.result.recommended_candidate_id,
        "optimization_result_hash": case.result.result_hash,
        "approved_by": "synthetic-owner",
        "approval_reference_hash": "1" * 64,
    }
    frozen = FrozenOptimizationCandidate(
        **{k: v for k, v in body.items() if k != "schema_version"}, freeze_hash=canonical_hash(body)
    )
    with pytest.raises(LifecycleError, match="execution capability"):
        research_candidate_request(
            candidate_id=frozen.candidate_id,
            frozen_candidate=frozen,
            sealed_protocol_hash=case.revision.protocol_hash,
            external_evaluator_identity_hash="2" * 64,
            locked_vault_reservation_hash="3" * 64,
            actor="synthetic-owner",
            reason="synthetic-only",
            nonce="research-not-authorized",
            campaign_binding=binding,
        )


def _locked(case):
    binding = verify_campaign_promotion_binding(**case.kwargs)
    original = _package(warmup_days=0)
    values = original.body_dict()
    values.pop("schema_version")
    values.update(
        candidate_id=case.result.recommended_candidate_id, strategy_artifact=case.campaign.artifact
    )
    # Existing factory takes typed objects; do not alter any production scope or policy.
    values["cost_config"] = dict(original.cost_config)
    values["window"] = original.window
    package = LockedStrategyPackage.create(**values)
    now = datetime.now(UTC)
    exposure = LockedExposureRequest(
        case.revision.campaign.campaign_id,
        case.revision.content_hash,
        package.window,
        case.campaign.artifact.artifact_hash,
        case.revision.authority_hash,
        case.registry.campaign_snapshot(case.revision.campaign.campaign_id).ledger_head_hash,
        "locked-nonce",
        (now + timedelta(hours=1)).isoformat(),
    )
    signed_exposure = sign_campaign_document(
        exposure, key_id="evaluator", private_key=case.keys["evaluator"]
    )
    exposure_receipt = case.registry.claim_locked_exposure(signed_exposure)
    request = replace(
        _request(package, _locked_policy()), campaign_exposure_request_hash=exposure.content_hash
    )
    signed_owner = sign_locked_evaluation_request(
        request, owner_key_id="owner", private_key=case.keys["owner"]
    )
    outcome = LockedEvaluationOutcome(
        status="PASSED",
        metrics={},
        evidence_hashes={
            "campaign_locked_exposure": exposure_receipt.event_hash,
            "campaign_locked_request": exposure.content_hash,
        },
    )
    receipt = sign_locked_evaluation_receipt(
        request=request,
        outcome=outcome,
        credential_consumption_hash="3" * 64,
        locked_vault_audit_head_hash="4" * 64,
        evaluated_at=now.isoformat(),
        evaluator_key_id="evaluator",
        private_key=case.keys["evaluator"],
    )
    kwargs = {
        "candidate_id": request.candidate_id,
        "receipt": receipt,
        "evaluator_public_key": _raw_public(case.keys["evaluator"]),
        "expected_evaluator_identity_hash": request.evaluator_identity_hash,
        "actor": "synthetic",
        "reason": "synthetic only",
        "nonce": "locked-pass",
        "signed_owner_request": signed_owner,
        "owner_trust_policy": LockedEvaluationTrustPolicy(
            {"owner": _raw_public(case.keys["owner"])}
        ),
        "campaign_binding": binding,
        "exposure_receipt": exposure_receipt,
        "frozen_package": package,
    }
    return SimpleNamespace(**locals())


def test_real_persistent_exposure_consumption_is_positive_and_identity_bound(promotion):
    case = _locked(promotion)
    transition = locked_oos_pass_request(**case.kwargs)
    assert transition.evidence_hashes["campaign_binding_hash"] == case.binding.binding_hash
    assert (
        transition.evidence_hashes["campaign_locked_exposure_hash"]
        == case.exposure_receipt.event_hash
    )


def test_certified_review_locked_consumer_binds_reservation_environment_and_full_window(
    promotion, monkeypatch
):
    # Test only the new consumer branch; the old fixture supplies real owner,
    # evaluator signatures and persistent global exposure, not production data.
    from src.experiments.independence import review_campaign_snapshot
    from src.productization.certified_batch import CertifiedBatchPromotionReview

    case = _locked(promotion)
    details = case.binding.verify(exposure_receipt=case.exposure_receipt)
    before = review_campaign_snapshot(
        promotion.registry, details["campaign_id"], case.exposure_receipt, details["history_hash"]
    )
    assert before.history_hash == details["history_hash"]
    with pytest.raises((ValueError, RuntimeError)):
        review_campaign_snapshot(
            promotion.registry,
            details["campaign_id"],
            replace(case.exposure_receipt, event_hash="0" * 64),
            details["history_hash"],
        )
    details["deployment"] = {
        "locked_vault_reservation_hash": case.request.request_hash,
        "evaluator_identity_hash": case.request.evaluator_identity_hash,
        "evaluator_environment_hash": case.request.evaluator_environment_hash,
        "locked_window": case.exposure.window.to_dict(),
    }
    adapter = CertifiedBatchPromotionReview({"registry": promotion.registry}, json.dumps(details))
    monkeypatch.setattr(CertifiedBatchPromotionReview, "verify", lambda self, **kw: details)
    kwargs = {**case.kwargs, "campaign_binding": adapter}
    assert (
        locked_oos_pass_request(**kwargs).evidence_hashes["campaign_binding_hash"]
        == adapter.binding_hash
    )
    for field in (
        "locked_vault_reservation_hash",
        "evaluator_identity_hash",
        "evaluator_environment_hash",
    ):
        original = details["deployment"][field]
        details["deployment"][field] = "0" * 64
        with pytest.raises(LifecycleError, match="frozen reservation"):
            locked_oos_pass_request(**kwargs)
        details["deployment"][field] = original
    details["deployment"]["locked_window"] = {"start": "2099-01-01", "end": "2099-01-02"}
    with pytest.raises(LifecycleError, match="frozen reservation"):
        locked_oos_pass_request(**kwargs)
    assert (
        promotion.registry.campaign_ledger_events()[-1].event_hash
        == case.exposure_receipt.event_hash
    )


@pytest.mark.parametrize(
    "change", ["no_owner", "fake_receipt", "wrong_artifact", "claim_hash", "history"]
)
def test_locked_consumption_rejects_missing_forged_or_stale_campaign_evidence(promotion, change):
    case = _locked(promotion)
    kwargs = dict(case.kwargs)
    if change == "no_owner":
        kwargs["signed_owner_request"] = None
    elif change == "fake_receipt":
        kwargs["exposure_receipt"] = replace(case.exposure_receipt, event_hash="9" * 64)
    elif change == "wrong_artifact":
        kwargs["frozen_package"] = _package(warmup_days=0)
    elif change == "claim_hash":
        outcome = LockedEvaluationOutcome(
            status="PASSED",
            metrics={},
            evidence_hashes={
                "campaign_locked_exposure": "9" * 64,
                "campaign_locked_request": case.exposure.content_hash,
            },
        )
        kwargs["receipt"] = sign_locked_evaluation_receipt(
            request=case.request,
            outcome=outcome,
            credential_consumption_hash="3" * 64,
            locked_vault_audit_head_hash="4" * 64,
            evaluated_at=case.now.isoformat(),
            evaluator_key_id="evaluator",
            private_key=promotion.keys["evaluator"],
        )
    elif change == "history":
        _run(promotion.campaign, "third")
    with pytest.raises(LifecycleError):
        locked_oos_pass_request(**kwargs)


def test_campaign_engineering_locked_lifecycle_and_export_preserve_complete_chain(
    promotion, tmp_path
):
    from src.backtest.m2_gate import (
        REQUIRED_M2_SCENARIOS,
        M2ScenarioEvidence,
        evaluate_m2_engineering_gate,
    )
    from src.evaluation.evidence import seal_evidence_bundle, verify_evidence_bundle
    from src.experiments.m4_gate import M4EngineeringReport
    from src.optimization.m6 import build_artifact_candidates
    from src.productization import (
        CandidateLifecycleRegistry,
        CandidateStage,
        EvidenceLocator,
        ExportPackageError,
        LifecycleTransitionRequest,
        engineering_valid_request,
        seal_export_candidate_package,
        sign_transition_request,
        verify_export_approval,
        verify_export_candidate_package,
    )
    from src.productization.evidence_binding import _m4_hash
    from tests.test_export_package import (
        _contract,
        _keys,
        _limitations,
        _m9_context_claims,
        _replay_report,
        _write_replay_artifacts,
    )

    case = promotion
    binding = verify_campaign_promotion_binding(**case.kwargs)
    artifact = case.campaign.artifact
    m3 = verify_evidence_bundle(case.campaign.paths[0])
    # These ephemeral engineering signatures exercise transport only, not real qualification.
    m2 = evaluate_m2_engineering_gate(
        tuple(
            M2ScenarioEvidence(name, "PASSED", canonical_hash({"synthetic_scenario": name}))
            for name in REQUIRED_M2_SCENARIOS
        ),
        runner_source_hash="2" * 64,
    )
    m4 = M4EngineeringReport(
        case.result.family_id,
        case.revision.protocol_hash,
        "synthetic-dev",
        2,
        2,
        1,
        "1" * 64,
        "2" * 64,
        "3" * 64,
        "4" * 64,
        "ENGINEERING_VALID",
        "0" * 64,
    )
    m4 = replace(m4, report_hash=_m4_hash(m4))
    engineering = engineering_valid_request(
        candidate_id=case.result.recommended_candidate_id,
        m2_report=m2,
        m3_bundle=m3,
        m4_report=m4,
        strategy_artifact=artifact,
        optimization_candidate=build_artifact_candidates([artifact])[0].candidate,
        m6_result=case.result,
        m7_report=case.gate,
        actor="synthetic-reviewer",
        reason="synthetic-only chain",
        nonce="engineering",
        campaign_binding=binding,
    )
    assert m4.research_ready is False
    assert engineering.evidence_hashes["campaign_binding_hash"] == binding.binding_hash
    locked_case = _locked(case)
    locked = locked_oos_pass_request(**locked_case.kwargs)
    private, trust = _keys()
    lifecycle_path = tmp_path / "lifecycle.sqlite3"
    lifecycle = CandidateLifecycleRegistry(lifecycle_path, trust_policy=trust)

    def sign(request):
        role = request.required_role
        return sign_transition_request(
            request, key_id=f"key-{role.value.lower()}", private_key=private[role]
        )

    lifecycle.transition(sign(engineering))
    research = LifecycleTransitionRequest(
        candidate_id=engineering.candidate_id,
        from_stage=CandidateStage.ENGINEERING_VALID,
        to_stage=CandidateStage.RESEARCH_CANDIDATE,
        evidence_hashes={
            "campaign_binding_hash": binding.binding_hash,
            "sealed_protocol_hash": locked_case.request.protocol_hash,
            "candidate_freeze_hash": locked_case.package.candidate_freeze_hash,
            "external_evaluator_identity_hash": locked_case.request.evaluator_identity_hash,
            "locked_vault_reservation_hash": "5" * 64,
        },
        actor="synthetic-owner",
        reason="ephemeral fixture approval, not research execution authorization",
        nonce="research",
    )
    # The public campaign research request builder stays blocked pending formal batch execution evidence.
    lifecycle.transition(sign(research))
    lifecycle.transition(sign(locked))
    replay_artifacts = _write_replay_artifacts(tmp_path / "clean-artifacts")
    replay_report = _replay_report(
        replay_artifacts, bundle=m3, artifact_hash=artifact.artifact_hash
    )
    claims = {
        key: value
        for request in (engineering, research, locked)
        for key, value in request.evidence_hashes.items()
    }
    context_claims = _m9_context_claims(replay_artifacts)
    claims.update(context_claims)
    proof_root = tmp_path / "campaign-proof"
    proof_root.mkdir()
    (proof_root / "claims.json").write_text(json.dumps({"claims": claims}))
    archive = {
        "binding": binding.to_dict(),
        "binding_hash": binding.binding_hash,
        "campaign_m7_report": case.report,
        "exposure_receipt": locked_case.exposure_receipt.to_dict(),
        "signed_owner_request": locked_case.signed_owner.to_dict(),
        "locked_receipt": locked_case.receipt.to_dict(),
    }
    (proof_root / "campaign.json").write_text(json.dumps(archive))
    seal_evidence_bundle(
        proof_root,
        run_id="synthetic-export-proof",
        credibility="EXPERIMENTAL",
        run_config={},
        data_snapshot={},
        strategy={},
        environment={},
        metrics={},
        blockers=("synthetic_fixture_only",),
    )
    locators = {
        key: EvidenceLocator("proof", "claims.json", ("claims", key))
        for key in claims
        if key != "m5_strategy_artifact_hash"
    }
    locators["campaign_binding_hash"] = EvidenceLocator("proof", "campaign.json", ("binding_hash",))
    locators["m3_evidence_manifest_hash"] = EvidenceLocator("m3", None, ("manifest_hash",))
    export_kwargs = {
        "lifecycle_registry": lifecycle,
        "candidate_id": engineering.candidate_id,
        "strategy_artifact": artifact,
        "execution_contract": _contract(artifact),
        "known_limitations": _limitations(),
        "clean_replay_report": replay_report,
        "clean_replay_artifacts": replay_artifacts,
        "evidence_bundles": {
            "m3": m3.root,
            "history2": case.campaign.paths[1],
            "proof": proof_root,
        },
        "evidence_claims": locators,
    }
    with pytest.raises(ExportPackageError, match="完整历史"):
        seal_export_candidate_package(
            tmp_path / "missing-history",
            **{**export_kwargs, "evidence_bundles": {"m3": m3.root, "proof": proof_root}},
        )
    with pytest.raises(ExportPackageError, match="精确覆盖"):
        seal_export_candidate_package(
            tmp_path / "missing-binding",
            **{
                **export_kwargs,
                "evidence_claims": {
                    key: value for key, value in locators.items() if key != "campaign_binding_hash"
                },
            },
        )
    package = seal_export_candidate_package(tmp_path / "exports", **export_kwargs)
    assert (
        verify_export_candidate_package(package.root).manifest["lifecycle_evidence"][
            "LOCKED_OOS_PASS"
        ]["campaign_binding_hash"]
        == binding.binding_hash
    )
    approval_claims = {
        "export_candidate_manifest_hash": package.manifest_hash,
        "clean_replay_report_hash": package.clean_replay_report_hash,
        "external_execution_contract_hash": package.execution_contract_hash,
        "known_limitations_hash": package.known_limitations_hash,
    }
    for forged in (approval_claims, {**approval_claims, "campaign_binding_hash": "9" * 64}):
        stripped = LifecycleTransitionRequest(
            candidate_id=engineering.candidate_id,
            from_stage=CandidateStage.LOCKED_OOS_PASS,
            to_stage=CandidateStage.EXPORT_APPROVED,
            evidence_hashes=forged,
            actor="synthetic-export-owner",
            reason="must reject",
            nonce="stripped",
        )
        with pytest.raises(LifecycleError, match="campaign binding"):
            lifecycle.transition(sign(stripped))
    approval = LifecycleTransitionRequest(
        candidate_id=engineering.candidate_id,
        from_stage=CandidateStage.LOCKED_OOS_PASS,
        to_stage=CandidateStage.EXPORT_APPROVED,
        evidence_hashes={**approval_claims, "campaign_binding_hash": binding.binding_hash},
        actor="synthetic-export-owner",
        reason="synthetic chain preserved",
        nonce="approved",
    )
    lifecycle.transition(sign(approval))
    reloaded = CandidateLifecycleRegistry(lifecycle_path, trust_policy=trust)
    assert reloaded.state(engineering.candidate_id).export_approved
    assert (
        verify_export_approval(package, lifecycle_registry=reloaded).export_manifest_hash
        == package.manifest_hash
    )
