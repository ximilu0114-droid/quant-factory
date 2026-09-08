"""All-trial reconciliation uses synthetic signatures, curves and temporary ledgers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pandas as pd
import pytest

from src.anti_overfit import campaign_replay, m7_artifact_replay
from src.backtest.costs import CostConfig
from src.evaluation.evidence import seal_evidence_bundle
from src.experiments import sign_campaign_document
from src.experiments.campaign_evidence import (
    CampaignEvidenceError,
    canonical_hash,
    load_campaign_m6_evidence,
)
from src.optimization.campaign_binding import optimization_universe_identity
from src.optimization.m6 import build_artifact_candidates
from tests.test_campaign_registry import _context, _setup
from tests.test_web_m7_handoff import _artifact


def _policy():
    # Invented numerical values exercise plumbing; no production decisions use them.
    return m7_artifact_replay.M7ReplayPolicy(
        capacity_aums=(1_000_000.0,),
        participation_rates=(0.1,),
        minimum_fill_ratio=0.5,
        maximum_capacity_return_degradation=0.1,
        cost_stress_multiplier=2.0,
        maximum_perturbation_return_degradation=0.1,
        maximum_allowed_improvement=0.0,
        n_resamples=20,
        expected_block_length=2.0,
        confidence_level=0.95,
        trading_days_per_year=252,
        seed=7,
        pbo_blocks=2,
        pbo_selection_metric="sharpe",
        pbo_max_combinations=20,
        maximum_family_reality_check_p_value=0.05,
        maximum_pbo_probability=0.5,
        minimum_deflated_sharpe_probability=0.95,
        max_total_replays=20,
    )


@pytest.fixture
def campaign(tmp_path):
    registry, keys, _policy_value, _authority, signed = _setup(tmp_path, budget=10)
    universe = optimization_universe_identity(["000001.SZ"])
    revision = replace(
        signed.document,
        campaign=replace(
            signed.document.campaign,
            universe_id=universe["universe_id"],
            analysis_policy_hash=canonical_hash(_policy().to_dict()),
        ),
    )
    registry.register_campaign(
        sign_campaign_document(revision, key_id="owner", private_key=keys["owner"])
    )
    return SimpleNamespace(
        registry=registry,
        revision=revision,
        root=tmp_path,
        artifact=_artifact(1),
        universe=universe,
        paths=[],
    )


def _seal(path, payloads):
    path.mkdir()
    for name, payload in payloads.items():
        if name == "run_manifest.json":
            continue
        (path / name).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    run = payloads["run_manifest.json"]
    run["curve_evidence"] = {
        "path": "candidate_traces.json",
        "content_hash": hashlib.sha256((path / "candidate_traces.json").read_bytes()).hexdigest(),
    }
    (path / "run_manifest.json").write_text(json.dumps(run, allow_nan=False), encoding="utf-8")
    seal_evidence_bundle(
        path,
        run_id=run["run_id"],
        credibility="EXPERIMENTAL",
        run_config={},
        data_snapshot=run["data_snapshot"],
        strategy={},
        environment={},
        metrics={},
        blockers=("synthetic_fixture_only",),
    )


def _run(campaign, name, *, seed=1, status="success", curve_change=None, annotation=None):
    registry, revision = campaign.registry, campaign.revision
    candidate = build_artifact_candidates([campaign.artifact])[0]
    candidate_id = candidate.candidate.candidate_id
    execution = {
        "signal_price": "adjusted",
        "corporate_actions": "strict",
        "unknown_st_policy": "block",
        "max_stale_mark_sessions": 20,
        "init_cash": 1_000_000.0,
        "warmup_days": 365,
    }
    data = {
        "snapshot_id": "synthetic-dev",
        "manifest_hash": "b" * 64,
        "authorized_window": {"start": "2020-01-01", "end": "2020-12-31"},
    }
    contract = {
        "train_window": {"start": "2020-01-01", "end": "2020-06-30"},
        "validation_window": {"start": "2020-07-01", "end": "2020-12-31"},
        "cost_config": asdict(CostConfig()),
        "benchmark": {"index_code": "000300.SH", "return_basis": "PRICE_INDEX"},
        "strategy_family": {
            "candidate_ids": [candidate_id],
            "execution_policy": execution,
            "universe": campaign.universe,
        },
        "seed": seed,
    }
    objective = {"metric": "sharpe", "direction": "maximize"}
    context = _context(name)
    family = registry.register_family(
        context=context,
        experiment_type="bounded_parameter_code_optimization",
        definition={
            "candidates": [candidate.candidate.to_dict()],
            "data_snapshot": data,
            "run_contract": contract,
            "objective": objective,
        },
        campaign_revision_hash=revision.content_hash,
    )
    outcome = {
        "candidate_id": candidate_id,
        "attempt_number": 0,
        "status": status,
        "train_metrics": {"sharpe": 0.5},
        "validation_metrics": {"sharpe": 0.4},
        "objective_value": 0.4,
        "failed_constraints": [],
        "reason_code": None,
    }
    identity = {
        "campaign_id": revision.campaign.campaign_id,
        "campaign_hash": revision.campaign.content_hash,
        "revision_hash": revision.content_hash,
        "authority_hash": revision.authority_hash,
        "analysis_policy_hash": revision.campaign.analysis_policy_hash,
    }
    result = {
        "schema_version": "quantfactory.bounded-optimization-result.v1",
        "family_id": family.family_id,
        "status": "candidate_recommended" if status == "success" else "no_candidate",
        "recommended_candidate_id": candidate_id if status == "success" else None,
        "ranked_candidate_ids": [candidate_id] if status == "success" else [],
        "outcomes": [outcome],
        "stopped_reason": "candidate_budget_exhausted",
        "data_snapshot": data,
        "run_contract": contract,
        "campaign_identity": identity,
    }
    result["result_hash"] = canonical_hash(result)
    registry.claim_attempt(
        context=context,
        family_id=family.family_id,
        attempt_number=0,
        stage="candidate",
        payload={"candidate_id": candidate_id},
    )
    if annotation is not None:
        registry.record_attempt(
            context=context,
            family_id=family.family_id,
            attempt_number=0,
            stage="control.annotation",
            status="success",
            payload={"candidate_id": candidate_id, **annotation},
        )
    registry.record_attempt(
        context=context,
        family_id=family.family_id,
        attempt_number=0,
        stage="candidate",
        status=status,
        payload=outcome,
    )
    if status == "success":
        registry.record_attempt(
            context=context,
            family_id=family.family_id,
            attempt_number=0,
            stage="selection",
            status="accepted",
            payload={
                "candidate_id": candidate_id,
                "rank": 1,
                "objective": objective,
                "objective_value": 0.4,
            },
        )
    stages = {
        stage: {
            "dates": dates,
            "portfolio_nav": [1.0, 1.01, 1.02, 1.01, 1.04],
            "benchmark_nav": [1.0, 1.0, 1.01, 1.0, 1.02],
        }
        for stage, dates in (
            ("train", ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"]),
            ("validation", ["2020-07-01", "2020-07-02", "2020-07-03", "2020-07-06", "2020-07-07"]),
        )
    }
    if curve_change:
        curve_change(stages)
    payloads = {
        "optimization_result.json": result,
        "candidate_manifest.json": {
            candidate_id: {"artifact_hash": campaign.artifact.artifact_hash, "parameters": {}}
        },
        "candidate_traces.json": {
            "family_id": family.family_id,
            "result_hash": result["result_hash"],
            "candidate_ids": [candidate_id],
            "traces": {candidate_id: stages},
        },
        "run_manifest.json": {
            "run_id": name,
            "data_snapshot": data,
            "execution_policy": execution,
            "universe": campaign.universe,
            "campaign_identity": identity,
        },
    }
    path = campaign.root / name
    _seal(path, payloads)
    campaign.paths.append(path)
    return family, payloads


def _load(campaign, paths=None):
    return load_campaign_m6_evidence(
        registry=campaign.registry,
        campaign_id=campaign.revision.campaign.campaign_id,
        bundle_paths=campaign.paths if paths is None else paths,
        artifacts=[campaign.artifact],
    )


def test_repeated_strategy_counts_across_runs_and_changed_families(campaign):
    first, _ = _run(campaign, "first", seed=1)
    second, _ = _run(campaign, "second", seed=1)
    third, _ = _run(campaign, "third", seed=2)
    assert first.family_id == second.family_id != third.family_id
    evidence = _load(campaign)
    assert len(evidence.candidates) == evidence.snapshot.trial_count == 3
    assert len({trial["candidate_id"] for trial in evidence.trials}) == 1
    assert len({trial["trial_id"] for trial in evidence.trials}) == 3
    assert list(evidence.expected_active_returns.columns) == [
        item.candidate.candidate_id for item in evidence.candidates
    ]
    assert evidence.public_dict()["promotion_allowed"] is False


def test_cannot_omit_prior_run_or_supply_duplicate_bundle(campaign):
    _run(campaign, "first")
    _run(campaign, "second")
    with pytest.raises(CampaignEvidenceError, match="every historical"):
        _load(campaign, campaign.paths[-1:])
    with pytest.raises(CampaignEvidenceError, match="duplicate evidence"):
        _load(campaign, [*campaign.paths, campaign.paths[0]])


def test_interrupted_execution_is_not_dropped(campaign):
    family, _ = _run(campaign, "first")
    campaign.registry.claim_attempt(
        context=_context("crashed-run"),
        family_id=family.family_id,
        attempt_number=0,
        stage="candidate",
    )
    with pytest.raises(CampaignEvidenceError, match="every historical"):
        _load(campaign)
    assert campaign.registry.campaign_snapshot("research-one").trial_count == 2


def test_annotations_cannot_hide_extra_evaluation_results(campaign):
    _run(campaign, "first", annotation={"actor": "synthetic-owner", "note_hash": "d" * 64})
    assert _load(campaign).snapshot.trial_count == 1
    _run(
        campaign,
        "second",
        annotation={
            "actor": "synthetic-owner",
            "note_hash": "d" * 64,
            "hidden_validation_metrics": {"sharpe": 10},
        },
    )
    with pytest.raises(CampaignEvidenceError, match="annotation chronology"):
        _load(campaign)


def test_scored_rejection_is_retained_but_error_cannot_be_turned_into_curve(campaign):
    _run(campaign, "first", status="rejected")
    assert _load(campaign).trials[0]["status"] == "rejected"
    _run(campaign, "second", status="backtest_error")
    with pytest.raises(CampaignEvidenceError, match="terminal history"):
        _load(campaign)


@pytest.mark.parametrize("bad", [0.0, -1.0, True])
def test_bad_nav_is_blocked_before_statistics(campaign, bad):
    _run(
        campaign,
        "first",
        curve_change=lambda stages: stages["validation"]["portfolio_nav"].__setitem__(2, bad),
    )
    with pytest.raises(CampaignEvidenceError, match="finite and positive"):
        _load(campaign)


def test_different_calendar_or_benchmark_cannot_be_aligned_away(campaign):
    _run(campaign, "first")
    _run(
        campaign,
        "second",
        seed=2,
        curve_change=lambda stages: stages["validation"]["benchmark_nav"].__setitem__(2, 1.03),
    )
    with pytest.raises(CampaignEvidenceError, match="exact stage calendar/benchmark"):
        _load(campaign)


def test_changed_signature_identity_is_rejected_even_after_resealing(campaign):
    _, payloads = _run(campaign, "first")
    payloads["run_manifest.json"]["campaign_identity"]["authority_hash"] = "f" * 64
    _seal(campaign.root / "forged", payloads)
    with pytest.raises(CampaignEvidenceError):
        _load(campaign, [campaign.root / "forged"])


def _replay_context(evidence):
    execution = evidence.run_manifest["execution_policy"]
    pool = evidence.run_manifest["universe"]["members"]
    return SimpleNamespace(
        data_session=SimpleNamespace(
            to_manifest_dict=lambda: evidence.data_snapshot,
            assert_strategy_execution_allowed=lambda: None,
        ),
        start=evidence.run_contract["validation_window"]["start"],
        end=evidence.run_contract["validation_window"]["end"],
        cost_cfg=CostConfig(**evidence.run_contract["cost_config"]),
        pool=pool,
        point_in_time_universe=None,
        exchange=SimpleNamespace(codes=pool, quote=SimpleNamespace(get_all_stock=lambda: pool)),
        init_cash=execution["init_cash"],
        signal_price=execution["signal_price"],
        corporate_actions=execution["corporate_actions"],
        unknown_st_policy=execution["unknown_st_policy"],
        max_stale_mark_sessions=execution["max_stale_mark_sessions"],
        warmup_days=execution["warmup_days"],
    )


def test_replay_policy_cannot_be_changed_after_seeing_results(campaign, monkeypatch):
    _run(campaign, "first")
    _run(campaign, "second", seed=2)
    evidence = _load(campaign)
    monkeypatch.setattr(
        campaign_replay, "run_m7_artifact_replay", lambda **kw: pytest.fail("no replay allowed")
    )
    with pytest.raises(CampaignEvidenceError, match="immutable campaign policy"):
        campaign_replay.run_campaign_m7_replay(
            registry=campaign.registry,
            campaign_id="research-one",
            bundle_paths=campaign.paths,
            artifacts=[campaign.artifact],
            selected_trial_id=evidence.trials[0]["trial_id"],
            context=_replay_context(evidence),
            benchmark=None,
            policy=replace(_policy(), seed=8),
        )


def test_replay_binds_every_curve_and_rechecks_new_trials(campaign, monkeypatch):
    family, _ = _run(campaign, "first")
    _run(campaign, "second", seed=2)
    evidence = _load(campaign)
    monkeypatch.setattr(
        campaign_replay,
        "_inputs_from_evidence",
        lambda proof, session: (
            _replay_context(proof),
            SimpleNamespace(optimization_identity=lambda: proof.run_contract["benchmark"]),
        ),
    )
    called = []

    def replay(**kwargs):
        assert kwargs["expected_active_returns"].equals(evidence.expected_active_returns)
        assert len(kwargs["candidates"]) == 2
        called.append(1)
        campaign.registry.claim_attempt(
            context=_context("during-replay"),
            family_id=family.family_id,
            attempt_number=0,
            stage="candidate",
        )
        return {"not_a_real_statistical_result": True}

    monkeypatch.setattr(campaign_replay, "run_m7_artifact_replay", replay)
    with pytest.raises(CampaignEvidenceError, match="every historical"):
        campaign_replay.run_campaign_m7_replay(
            registry=campaign.registry,
            campaign_id="research-one",
            bundle_paths=campaign.paths,
            artifacts=[campaign.artifact],
            selected_trial_id=evidence.trials[0]["trial_id"],
            context=_replay_context(evidence),
            benchmark=SimpleNamespace(
                optimization_identity=lambda: evidence.run_contract["benchmark"]
            ),
            policy=_policy(),
        )
    assert called == [1]


def test_caller_market_object_cannot_replace_a_sealed_session(campaign):
    _run(campaign, "first")
    evidence = _load(campaign)
    with pytest.raises(CampaignEvidenceError, match="replay session"):
        campaign_replay._inputs_from_evidence(evidence, _replay_context(evidence).data_session)


def test_changed_replay_returns_fail_before_any_statistical_call(monkeypatch):
    candidates = build_artifact_candidates([_artifact(1), _artifact(2)])
    dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
    matrix = pd.DataFrame(
        {item.candidate.candidate_id: [0.01, 0.02] for item in candidates}, index=dates
    )
    monkeypatch.setattr(m7_artifact_replay, "_active_return_matrix", lambda **kw: (matrix, {}))
    monkeypatch.setattr(
        m7_artifact_replay,
        "evaluate_oos_candidate_family",
        lambda *a, **kw: pytest.fail("stats must not run"),
    )
    context = SimpleNamespace(
        init_cash=1_000_000.0,
        data_session=SimpleNamespace(context=SimpleNamespace(snapshot_id="same")),
    )
    with pytest.raises(ValueError, match="封存"):
        m7_artifact_replay.run_m7_artifact_replay(
            candidates=candidates,
            selected_candidate_id=candidates[0].candidate.candidate_id,
            context=context,
            benchmark=SimpleNamespace(snapshot_id="same"),
            policy=_policy(),
            expected_active_returns=matrix + 0.01,
        )
