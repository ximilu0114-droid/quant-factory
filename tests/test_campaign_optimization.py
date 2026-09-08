"""Synthetic signed campaigns exercise real budget accounting without production execution."""

from __future__ import annotations

import base64
import hashlib
from dataclasses import replace

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.data_access import DateWindow, DevDataSession
from src.experiments import (
    ExperimentIntegrityError,
    ExperimentRegistry,
    evaluate_nested_walk_forward,
)
from src.experiments.campaign import (
    CampaignBudgetExhaustedError,
    CampaignError,
    CampaignLedgerAuthority,
    CampaignRevision,
    ResearchCampaign,
    sign_campaign_document,
)
from src.optimization import (
    CandidateEvaluation,
    MetricObjective,
    OptimizationCandidate,
    run_bounded_optimization,
)
from src.optimization.campaign_binding import optimization_universe_identity
from src.optimization.orchestrator import OptimizationContractError, optimization_result_from_dict
from src.productization.lifecycle import ApprovalRole, LifecycleTrustPolicy
from tests.test_nested_walk_forward import _schedule
from tests.test_optimization_orchestrator import SHA_A, SHA_B, _budget, _contract
from tests.test_optimization_orchestrator import _session as _engineering_session


def bind_synthetic_physical_window(monkeypatch, session, *, window=None):
    """Explicit test double for store-verified physical coverage; never a production certificate."""
    previous = DevDataSession.physical_snapshot_window
    physical_window = session.window if window is None else window
    monkeypatch.setattr(
        DevDataSession,
        "physical_snapshot_window",
        lambda self: physical_window if self is session else previous(self),
    )
    return session


def _session(monkeypatch, tmp_path, **kwargs):
    return bind_synthetic_physical_window(
        monkeypatch, _engineering_session(monkeypatch, tmp_path, **kwargs)
    )


def synthetic_campaign_bundle(tmp_path, *, total_trial_budget=2):
    """Fixed invented owner keys and data identities; never real research approval."""
    private_keys = {
        f"role-{i}": Ed25519PrivateKey.from_private_bytes(bytes([i + 1]) * 32)
        for i, _role in enumerate(ApprovalRole)
    }
    roles = {f"role-{i}": role for i, role in enumerate(ApprovalRole)}
    public = {
        key_id: (
            roles[key_id],
            key.public_key().public_bytes(
                serialization.Encoding.Raw, serialization.PublicFormat.Raw
            ),
        )
        for key_id, key in private_keys.items()
    }
    policy = LifecycleTrustPolicy(public)
    owner_id = next(key for key, role in roles.items() if role is ApprovalRole.RESEARCH_OWNER)
    authority = CampaignLedgerAuthority(
        "synthetic-ledger",
        str(tmp_path / "campaign.sqlite3"),
        policy.policy_hash,
        "authority-nonce",
    )
    signed_authority = sign_campaign_document(
        authority, key_id=owner_id, private_key=private_keys[owner_id]
    )
    campaign = ResearchCampaign(
        campaign_id="synthetic-campaign",
        research_question="Synthetic ranking regression",
        data_lineage_id="invented-data",
        snapshot_lineage=(SHA_B,),
        development_window=DateWindow("2024-01-02", "2024-12-31"),
        universe_id=optimization_universe_identity(["000001.SZ"])["universe_id"],
        benchmark_id="000300.SH",
        benchmark_return_basis="PRICE_INDEX",
        total_trial_budget=total_trial_budget,
        source_protocol_hash=SHA_A,
        analysis_policy_hash="c" * 64,
    )
    revision = CampaignRevision(campaign, SHA_A, None, authority.content_hash, "root-revision")
    signed_revision = sign_campaign_document(
        revision, key_id=owner_id, private_key=private_keys[owner_id]
    )
    registry = ExperimentRegistry(
        authority.ledger_path, campaign_authority=signed_authority, campaign_trust_policy=policy
    )
    registry.register_campaign(signed_revision)
    return {
        "registry": registry,
        "authority": authority,
        "signed_authority": signed_authority,
        "revision": revision,
        "signed_revision": signed_revision,
        "policy": policy,
        "owner_id": owner_id,
        "owner_key": private_keys[owner_id],
        "public_policy": {
            "schema_version": "quantfactory.lifecycle-trust-policy-public.v1",
            "keys": [
                {"key_id": key_id, "role": role.value, "public_key": base64.b64encode(key).decode()}
                for key_id, (role, key) in public.items()
            ],
        },
    }


def _run_campaign(bundle, session, *, seed, evaluator, revision_hash=None):
    contract = replace(
        _contract(seed=seed),
        benchmark={"code": "000300.SH", "return_basis": "PRICE_INDEX"},
        strategy_family={"universe": optimization_universe_identity(["000001.SZ"])},
    )
    return run_bounded_optimization(
        candidates=[
            OptimizationCandidate(
                "code",
                {
                    "prompt": f"version-{seed}",
                    "code": f"code-{seed}",
                    "artifact_hash": hashlib.sha256(f"code-{seed}".encode()).hexdigest(),
                },
            )
        ],
        evaluator=evaluator,
        data_session=session,
        run_contract=contract,
        objective=MetricObjective("score", "maximize"),
        constraints=(),
        parameter_relations=(),
        budget=_budget(),
        experiment_registry=bundle["registry"],
        experiment_context=session.context,
        campaign_revision_hash=revision_hash or bundle["revision"].content_hash,
    )


def test_m6_prompt_seed_and_code_changes_cannot_reset_campaign_budget(monkeypatch, tmp_path):
    bundle = synthetic_campaign_bundle(tmp_path)
    session = _session(monkeypatch, tmp_path)
    calls = []

    def evaluate(request):
        snapshot = bundle["registry"].campaign_snapshot("synthetic-campaign")
        assert snapshot.trial_count == len(calls) + 1
        calls.append(request.candidate.candidate_id)
        return CandidateEvaluation(train_metrics={"score": 1}, validation_metrics={"score": 1})

    results = [_run_campaign(bundle, session, seed=seed, evaluator=evaluate) for seed in (1, 2, 3)]
    assert len({result.family_id for result in results}) == 3
    assert len(calls) == 2
    assert results[-1].stopped_reason == "campaign_budget_exhausted"
    snapshot = bundle["registry"].campaign_snapshot("synthetic-campaign")
    assert snapshot.trial_count == 2
    assert "campaign_independence_not_certified" in snapshot.promotion_blockers
    payload = results[0].to_dict()
    assert payload["campaign_identity"]["campaign_id"] == "synthetic-campaign"
    assert optimization_result_from_dict(payload).result_hash == results[0].result_hash
    payload.pop("campaign_identity")
    with pytest.raises(OptimizationContractError, match="result_hash"):
        optimization_result_from_dict(payload)


def test_m6_protocol_revision_preserves_consumed_trials(monkeypatch, tmp_path):
    bundle = synthetic_campaign_bundle(tmp_path, total_trial_budget=1)
    session = _session(monkeypatch, tmp_path)
    calls = []

    def evaluate(_request):
        calls.append(1)
        raise RuntimeError("failed trials must remain counted")

    _run_campaign(bundle, session, seed=1, evaluator=evaluate)
    revision = replace(
        bundle["revision"],
        protocol_hash="d" * 64,
        parent_revision_hash=bundle["revision"].content_hash,
        nonce="revision-2",
    )
    bundle["registry"].register_campaign(
        sign_campaign_document(revision, key_id=bundle["owner_id"], private_key=bundle["owner_key"])
    )
    object.__setattr__(
        session, "context", replace(session.context, protocol_hash="d" * 64, run_id="revised-run")
    )
    result = _run_campaign(
        bundle, session, seed=2, evaluator=evaluate, revision_hash=revision.content_hash
    )
    assert result.stopped_reason == "campaign_budget_exhausted"
    assert calls == [1]
    assert bundle["registry"].campaign_snapshot("synthetic-campaign").trial_count == 1


def test_m6_cannot_strip_binding_or_substitute_snapshot(monkeypatch, tmp_path):
    bundle = synthetic_campaign_bundle(tmp_path)
    session = _session(monkeypatch, tmp_path)
    with pytest.raises(CampaignError, match="requires explicit"):
        run_bounded_optimization(
            candidates=[OptimizationCandidate("parameters", {"parameters": {"x": 1}})],
            evaluator=lambda _request: pytest.fail("binding must fail before evaluation"),
            data_session=session,
            run_contract=_contract(),
            objective=MetricObjective("score", "maximize"),
            constraints=(),
            parameter_relations=(),
            budget=_budget(),
            experiment_registry=bundle["registry"],
        )
    other_session = _session(monkeypatch, tmp_path, manifest_hash="e" * 64)
    with pytest.raises(ExperimentIntegrityError, match="lineage"):
        _run_campaign(
            bundle,
            other_session,
            seed=1,
            evaluator=lambda _request: pytest.fail("snapshot mismatch"),
        )
    assert bundle["registry"].campaign_snapshot("synthetic-campaign").trial_count == 0


def test_nested_claims_before_scores_and_cannot_evaluate_unbudgeted_oos(monkeypatch, tmp_path):
    bundle = synthetic_campaign_bundle(tmp_path, total_trial_budget=1)
    session = _session(monkeypatch, tmp_path)
    schedule = _schedule(sessions=19)
    family = bundle["registry"].register_family(
        context=session.context,
        experiment_type="nested",
        definition={"schedule": schedule.to_dict()},
        campaign_revision_hash=bundle["revision"].content_hash,
    )
    calls = []

    def score(_candidate, _dates, stage):
        assert bundle["registry"].campaign_snapshot("synthetic-campaign").trial_count == 1
        calls.append(stage)
        return 1.0

    kwargs = {
        "candidate_ids": ["one"],
        "score_candidate": score,
        "run_oos": lambda *_args: pytest.fail("OOS cannot run after budget exhaustion"),
        "experiment_registry": bundle["registry"],
        "experiment_context": session.context,
        "family_id": family.family_id,
        "data_session": session,
    }
    with pytest.raises(CampaignError, match="omitted"):
        evaluate_nested_walk_forward(schedule, **kwargs)
    assert calls == []
    with pytest.raises(CampaignBudgetExhaustedError):
        evaluate_nested_walk_forward(
            schedule, campaign_revision_hash=bundle["revision"].content_hash, **kwargs
        )
    assert calls == ["train", "validation"]


def test_code_iteration_claims_before_the_next_llm_call(monkeypatch, tmp_path):
    from src.optimization import code_iter
    from tests.test_code_iter import _BASE_METRICS, _GOOD_FUNC_CODE, _ScriptedClient

    bundle = synthetic_campaign_bundle(tmp_path, total_trial_budget=1)
    session = _session(monkeypatch, tmp_path)
    backtests = []

    def baseline(**_kwargs):
        assert bundle["registry"].campaign_snapshot("synthetic-campaign").trial_count == 1
        backtests.append(1)
        return {"metrics": dict(_BASE_METRICS)}

    monkeypatch.setattr(code_iter, "_backtest_once", baseline)
    client = _ScriptedClient([_GOOD_FUNC_CODE])
    with pytest.raises(CampaignBudgetExhaustedError):
        code_iter.iterate_strategy(
            _GOOD_FUNC_CODE,
            "func",
            user_request="synthetic",
            pool=["000001.SZ"],
            start="2024-01-02",
            end="2024-12-31",
            n_rounds=1,
            client=client,
            data_session=session,
            experiment_registry=bundle["registry"],
            experiment_context=session.context,
            campaign_revision_hash=bundle["revision"].content_hash,
        )
    assert backtests == [1]
    assert client.calls == 0


def test_parameter_grid_claims_final_validation_separately(monkeypatch, tmp_path):
    from src.optimization import param_opt
    from tests.test_param_opt import AlwaysWinStrategy, _make_ctx

    bundle = synthetic_campaign_bundle(tmp_path, total_trial_budget=1)
    session = _session(monkeypatch, tmp_path)
    monkeypatch.setattr(param_opt, "FileFeatureExchange", lambda **_kwargs: object())
    context = _make_ctx()
    context.pool = ["000001.SZ"]
    context.data_session = session
    calls = []

    def backtest(*_args, **kwargs):
        assert bundle["registry"].campaign_snapshot("synthetic-campaign").trial_count == 1
        calls.append(kwargs["slice_start"])
        return {"sharpe": 1.0}

    monkeypatch.setattr(param_opt, "_run_slice", backtest)
    spec = param_opt.StrategySpec(
        name="synthetic",
        strategy_cls=AlwaysWinStrategy,
        space={"short_window": param_opt.IntRange(2, 10)},
    )
    with pytest.raises(CampaignBudgetExhaustedError):
        param_opt.optimize_grid(
            spec,
            context,
            grid={"short_window": [3]},
            experiment_registry=bundle["registry"],
            experiment_context=session.context,
            campaign_revision_hash=bundle["revision"].content_hash,
        )
    assert calls == [context.start]


def test_campaign_cannot_hide_broader_physical_data_below_a_narrow_logical_session(
    monkeypatch, tmp_path
):
    bundle = synthetic_campaign_bundle(tmp_path)
    session = _session(monkeypatch, tmp_path)
    bind_synthetic_physical_window(
        monkeypatch, session, window=DateWindow("2023-01-01", "2025-12-31")
    )
    with pytest.raises(ExperimentIntegrityError, match="physical window"):
        _run_campaign(
            bundle,
            session,
            seed=1,
            evaluator=lambda _request: pytest.fail("broader root must fail before evaluation"),
        )
    assert bundle["registry"].campaign_snapshot("synthetic-campaign").trial_count == 0
