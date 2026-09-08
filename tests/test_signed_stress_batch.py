"""Durable stress controller on invented market inputs; no production source claim."""

from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from src.anti_overfit.certified_batch import evaluate_certified_batch_campaign
from src.anti_overfit.certified_stress import reconcile_stress_sources
from src.backtest.corporate_action_events import hash_explicit_corporate_action_schedule
from src.backtest.costs import CostConfig
from src.backtest.runner import DailyBacktestRunner
from src.experiments.campaign_evidence import CampaignEvidenceError, canonical_hash
from src.research_protocol import RunBlockedError, execution
from src.research_protocol.batch_evidence import verify_certified_batch_evidence
from src.research_protocol.batch_execution import run_certified_batch
from src.research_protocol.batch_execution_contract import sign_research_batch_execution_request
from src.research_protocol.batch_risk import recompute_batch_item_risk
from src.research_protocol.stress_batch import build_stress_batch_request
from tests import test_certified_execution_controller as controllers
from tests.test_backtest_runner import DateTargets, FakeExchange, make_quotes
from tests.test_campaign_m7_evidence import _policy
from tests.test_certified_batch_execution import batch_controller
from tests.test_certified_continuous_account import _continuous


@pytest.fixture
def case(tmp_path, monkeypatch):
    policy = replace(
        _policy(),
        capacity_aums=(100000.0, 200000.0),
        participation_rates=(0.05, 0.025),
        pbo_blocks=4,
    )
    constructor = controllers.ResearchCampaign

    def campaign(*a, **kw):
        kw.update(total_trial_budget=20, analysis_policy_hash=canonical_hash(policy.to_dict()))
        return constructor(*a, **kw)

    monkeypatch.setattr(controllers, "ResearchCampaign", campaign)
    base = controllers.controller.__wrapped__(tmp_path, monkeypatch)
    base.kwargs["certificate"].corporate_action_schedule_hash = (
        hash_explicit_corporate_action_schedule(())
    )
    batch = batch_controller.__wrapped__(base, monkeypatch, tmp_path)
    source_request = _continuous(batch.kwargs["signed_batch_request"].request)
    source_request = replace(
        source_request,
        items=tuple(
            replace(
                item,
                execution=replace(
                    item.execution,
                    cost_config={**item.execution.cost_config, "volume_lookback_sessions": 1},
                    corporate_action_schedule_hash=hash_explicit_corporate_action_schedule(()),
                ),
            )
            for item in source_request.items
        ),
    )
    batch.kwargs["signed_batch_request"] = sign_research_batch_execution_request(
        source_request, key_id="owner", private_key=base.key
    )
    days = ["2026-08-01", "2026-08-02", "2026-08-03"]
    quotes = make_quotes(days, opens=[10.0] * 3, closes=[10.0] * 3, volumes=[1000000.0] * 3)
    quotes.index = pd.MultiIndex.from_arrays(
        [quotes.index.get_level_values("datetime"), ["000001.SZ"] * 3],
        names=["datetime", "instrument"],
    )
    quotes["$amount"] = 1000000.0
    calls = []

    def kernel(**kwargs):
        request = kwargs["contract"].request
        replay = request.account_replay_window or request.score_window
        result = DailyBacktestRunner(
            exchange=FakeExchange(quotes),
            strategy=DateTargets({days[0]: {"000001.SZ": 0.05}, days[1]: {"000001.SZ": 0.10}}, {}),
            init_cash=request.init_cash,
            cost_cfg=CostConfig(**dict(request.cost_config)),
            start_date=replay["start"],
            end_date=replay["end"],
            corporate_action_mode="explicit",
            explicit_corporate_actions=(),
            use_adjusted_signal_prices=False,
        ).run()
        risk = recompute_batch_item_risk(
            payload=result.ledger_payload,
            request=request,
            certificate=batch.kwargs["certificate"],
            quotes=quotes,
            stress="stress_scenario" in kwargs["contract"].to_dict(),
        )
        calls.append(request)
        return result, SimpleNamespace(to_dict=lambda: risk)

    monkeypatch.setattr(execution, "_execute_verified_kernel", kernel)
    source = run_certified_batch(**batch.kwargs)
    verification = {
        name: batch.kwargs[name]
        for name in (
            "evidence_directory",
            "registry",
            "approval_trust_policy",
            "certificate",
            "protocol",
        )
    }
    receipt = verify_certified_batch_evidence(**verification)
    snapshot = base.registry.campaign_snapshot(base.revision.campaign.campaign_id)
    template = replace(
        source_request.items[1].execution,
        attempt_number=2,
        expected_ledger_head_hash=snapshot.ledger_head_hash,
        expected_campaign_history_hash=snapshot.history_hash,
    )
    request = build_stress_batch_request(
        batch_id="fixed-m7",
        source_evidence=receipt,
        execution_template=template,
        policy=policy,
        evaluation_policy=source_request.evaluation_policy,
    )
    kwargs = {
        **batch.kwargs,
        "signed_batch_request": sign_research_batch_execution_request(
            request, key_id="owner", private_key=base.key
        ),
        "evidence_directory": tmp_path / "stress",
        "source_batch_evidence": receipt,
    }
    return SimpleNamespace(
        base=base,
        request=request,
        kwargs=kwargs,
        source=source,
        verification=verification,
        receipt=receipt,
        policy=policy,
        kernel=kernel,
        calls=calls,
    )


def test_signed_complete_stress_grid_executes_real_accounts_and_keeps_all_claims(case):
    result = run_certified_batch(**case.kwargs)
    assert len(result["items"]) == 6
    assert result["items"][0]["ledger_hash"] == case.source["items"][1]["ledger_hash"]
    assert result["manifest"]["execution_scope"] == "DEV_M7_PREDECLARED_STRESS"
    assert result["manifest"]["ranking"] == []
    assert (
        case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id).trial_count
        == 8
    )
    facts = verify_certified_batch_evidence(
        **{**case.verification, "evidence_directory": case.kwargs["evidence_directory"]}
    ).to_dict()
    assert facts["execution_count"] == 6 and facts["current_campaign_trial_count"] == 8
    assert facts["promotion_allowed"] is False


def test_missing_source_receipt_stops_before_any_stress_claim(case):
    before = len(case.calls)
    with pytest.raises(RunBlockedError, match="receipt"):
        run_certified_batch(**{**case.kwargs, "source_batch_evidence": None})
    assert len(case.calls) == before


def test_stress_profile_cannot_change_candidate_cost_grid_or_skip_scenario(case):
    with pytest.raises(RunBlockedError, match="missing or extra"):
        replace(case.request, items=case.request.items[:-1], total_execution_budget=5)
    item = case.request.items[-1]
    with pytest.raises(RunBlockedError, match="outside its fixed"):
        replace(
            case.request,
            items=(
                *case.request.items[:-1],
                replace(item, execution=replace(item.execution, init_cash=999999)),
            ),
        )


def test_stress_receipts_join_original_all_trial_statistics_without_new_hypotheses(
    case, monkeypatch
):
    run_certified_batch(**case.kwargs)
    source = verify_certified_batch_evidence(**case.verification)
    stress = verify_certified_batch_evidence(
        **{**case.verification, "evidence_directory": case.kwargs["evidence_directory"]}
    )
    monkeypatch.setattr(
        execution,
        "_execute_verified_kernel",
        lambda **kw: pytest.fail("read-only statistics cannot replay"),
    )
    report = evaluate_certified_batch_campaign(
        registry=case.base.registry,
        campaign_id=case.base.revision.campaign.campaign_id,
        evidences=(stress, source),
        policy=case.policy,
        benchmark_session=None,
    )
    assert report["execution_trial_count"] == 8
    assert report["statistical_hypothesis_count"] == 1
    assert report["signed_stress_execution_verified"] is True
    assert "signed_m7_capacity_and_perturbation_execution_required" not in report["blockers"]
    assessment = report["stress_assessments"][0]
    assert assessment["perturbation"]["status"] == "PASSED"
    assert assessment["capacity_surface"]["replay_count"] == 4
    assert all(
        s["capacity"]["capacity_status"] == "LOWER_BOUND_ONLY"
        for s in assessment["capacity_surface"]["slices"]
    )
    assert "complete_family_statistics_required" in assessment["blockers"]
    assert report["promotion_allowed"] is False
    with pytest.raises(CampaignEvidenceError, match="original source"):
        reconcile_stress_sources((stress,))
    with pytest.raises(CampaignEvidenceError, match="current history"):
        # The parent receipt from before stress executions cannot conceal later claims.
        reconcile_stress_sources((case.receipt, stress))


def test_modified_baseline_records_permanent_failure(case, monkeypatch):
    from src.backtest.runner import hash_backtest_ledger_payload
    from src.experiments import ExperimentStatus

    def changed(**kw):
        result, risk = case.kernel(**kw)
        payload = result.ledger_payload
        payload["daily"][0]["cash"] += 1
        return (
            SimpleNamespace(
                ledger_payload=payload, ledger_hash=hash_backtest_ledger_payload(payload)
            ),
            risk,
        )

    monkeypatch.setattr(execution, "_execute_verified_kernel", changed)
    with pytest.raises(RunBlockedError, match="baseline"):
        run_certified_batch(**case.kwargs)
    snapshot = case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id)
    assert snapshot.trial_count == 3
    assert snapshot.claims[-1].terminal_events[0].status is ExperimentStatus.ERROR
    assert not (case.kwargs["evidence_directory"] / "manifest.json").exists()


def test_prepare_stress_cli_reverifies_files_writes_unsigned_and_does_not_execute(
    case, monkeypatch, tmp_path
):
    import json

    from cli import campaign, research
    from src.research_protocol.batch_execution_contract import (
        research_batch_execution_request_from_dict,
    )

    template = case.request.items[0].execution.to_dict()
    template_path, policy_path, output = (
        tmp_path / "template.json",
        tmp_path / "policy.json",
        tmp_path / "unsigned.json",
    )
    template_path.write_text(json.dumps(template))
    policy_path.write_text(json.dumps(case.policy.to_dict()))
    monkeypatch.setattr(
        research,
        "_verify_data",
        lambda a: (case.kwargs["certificate"], case.kwargs["protocol"], None),
    )
    monkeypatch.setattr(
        research, "_approval_policy", lambda a: case.kwargs["approval_trust_policy"]
    )
    monkeypatch.setattr(campaign, "open_campaign_registry", lambda **kw: case.base.registry)
    monkeypatch.setattr(
        execution, "_execute_verified_kernel", lambda **kw: pytest.fail("prepare must not execute")
    )
    args = SimpleNamespace(
        output=output,
        source_batch_directory=case.verification["evidence_directory"],
        campaign_ledger="unused",
        campaign_authority="unused",
        campaign_trust_policy="unused",
        execution_template=template_path,
        policy=policy_path,
        batch_id="prepared",
    )
    result = research.cmd_prepare_stress_batch(args)
    assert result["execution_started"] is False and result["execution_count"] == 6
    parsed = research_batch_execution_request_from_dict(json.loads(output.read_text()))
    assert parsed.to_dict()["schema_version"].endswith(".v3")
    assert (
        parsed.stress_plan["source_batch_request_hash"]
        == case.receipt.to_dict()["batch_request_hash"]
    )
    assert (
        case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id).trial_count
        == 2
    )


def test_assessments_feed_existing_identity_bound_aggregate_gate(case):
    import numpy as np

    from src.anti_overfit.certified_stress import assess_certified_stress
    from src.anti_overfit.family_statistics import evaluate_oos_candidate_family
    from src.anti_overfit.pbo import estimate_probability_of_backtest_overfitting

    run_certified_batch(**case.kwargs)
    source = verify_certified_batch_evidence(**case.verification)
    stress = verify_certified_batch_evidence(
        **{**case.verification, "evidence_directory": case.kwargs["evidence_directory"]}
    )
    frozen = source.to_dict()
    candidate = case.request.stress_plan["selected_candidate_id"]
    hypothesis = canonical_hash(
        {"batch_contract_hash": frozen["batch_contract_hash"], "candidate_id": candidate}
    )
    # Separate invented full-family input exercises report identity/hash wiring only.
    active = pd.DataFrame(
        np.random.default_rng(9).normal(0.001, 0.01, (40, 2)),
        index=pd.bdate_range("2020-01-01", periods=40),
        columns=[hypothesis, "other-synthetic-candidate"],
    )
    policy = case.policy
    family = evaluate_oos_candidate_family(
        active,
        family_candidate_count=2,
        n_resamples=policy.n_resamples,
        expected_block_length=policy.expected_block_length,
        confidence_level=policy.confidence_level,
        trading_days_per_year=policy.trading_days_per_year,
        seed=policy.seed,
    )
    pbo = estimate_probability_of_backtest_overfitting(
        active,
        family_candidate_count=2,
        n_blocks=policy.pbo_blocks,
        selection_metric=policy.pbo_selection_metric,
        max_combinations=policy.pbo_max_combinations,
    )
    result = assess_certified_stress(
        reconcile_stress_sources((source, stress)), policy, family=family, pbo=pbo
    )[0]
    gate = result["m7_gate"]
    assert gate is not None, result["blockers"]
    assert gate["candidate_id"] == hypothesis
    assert gate["status"] in {"BLOCKED", "INDETERMINATE"}
    assert gate["evidence_hashes"]["capacity_surface"] == result["capacity_surface"]["report_hash"]
    assert gate["research_ready"] is False
