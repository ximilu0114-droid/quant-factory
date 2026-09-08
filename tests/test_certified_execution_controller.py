"""Controller ordering and durable accounting, not production market certification.

Positive scheduling cases explicitly substitute the source-fact verifier and the
kernel in pytest. Owner signatures, process-local data/execution grants, sealed
store/session, campaign authority, SQLite claims and terminals remain real. The
invented certificate/empty kernel is never evidence for production eligibility.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from threading import Barrier
from types import SimpleNamespace

import pytest

from src.backtest.costs import CostConfig
from src.backtest.research_risk import ResearchRiskPolicy
from src.data_access import DataAccessDenied, DateWindow, open_sealed_dev_session
from src.experiments import (
    CampaignBudgetExhaustedError,
    CampaignError,
    CampaignLedgerAuthority,
    CampaignRevision,
    ExperimentIntegrityError,
    ExperimentRegistry,
    ExperimentStatus,
    ResearchCampaign,
    sign_campaign_document,
)
from src.research_protocol import (
    RunBlockedError,
    authorize_research_run,
    execution,
    execution_contract,
    from_yaml,
    sign_research_run_request,
    verify_research_run_authorization,
)
from src.research_protocol.execution_contract import (
    ResearchExecutionRequest,
    execution_contract_hash,
    sign_research_execution_request,
)
from tests.test_campaign_registry import _claim, _context, _family, _registered
from tests.test_research_authorization import _inputs
from tests.test_research_risk import measurement_dict
from tests.test_strategy_artifact_adapter import _artifact


@pytest.fixture
def controller(tmp_path, monkeypatch):
    kwargs, store, key = _inputs(tmp_path, monkeypatch)
    certificate = kwargs["certificate"]
    protocol = from_yaml(kwargs["protocol_path"])
    trust = kwargs["approval_trust_policy"]
    data_request = replace(kwargs["signed_request"].request, purpose="backtest")
    kwargs["signed_request"] = sign_research_run_request(
        data_request, key_id="owner", private_key=key
    )
    certificate.fields = tuple(sorted(execution._EXECUTION_FIELDS))
    certificate.corporate_action_contract_hash = "e" * 64
    certificate.corporate_action_schedule_hash = "f" * 64
    certificate.corporate_action_instructions = ()
    cutoffs = {f"2026-08-0{day}": f"2026-08-0{day}T15:30:00+08:00" for day in (1, 2, 3)}
    certificate.to_dict = lambda: {"scope": {"session_cutoffs": dict(cutoffs)}}

    # Only this explicitly invented object substitutes source-fact verification.
    # Other objects still go through the genuine source verifier/HMAC checker.
    original_checker = execution_contract.assert_verified_research_data_certification

    def trusted_source_verifier_substitute(value):
        if value is certificate:
            return
        return original_checker(value)

    monkeypatch.setattr(
        execution, "assert_verified_research_data_certification", trusted_source_verifier_substitute
    )
    monkeypatch.setattr(
        execution_contract,
        "assert_verified_research_data_certification",
        trusted_source_verifier_substitute,
    )
    authorization = authorize_research_run(**kwargs)
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=certificate.snapshot_id,
        start=data_request.start,
        end=data_request.end,
        actor=data_request.actor,
    )
    path = tmp_path / "campaign.sqlite3"
    authority = CampaignLedgerAuthority(
        "controller-test-ledger", str(path), trust.policy_hash, "test-authority"
    )
    signed_authority = sign_campaign_document(authority, key_id="owner", private_key=key)
    registry = ExperimentRegistry(
        path, campaign_authority=signed_authority, campaign_trust_policy=trust
    )
    campaign = ResearchCampaign(
        campaign_id="controller-test-campaign",
        research_question="Synthetic controller scheduling only",
        data_lineage_id="test-only-lineage",
        snapshot_lineage=(certificate.manifest_hash,),
        development_window=session.physical_snapshot_window(),
        universe_id=certificate.universe_id,
        benchmark_id=certificate.benchmark_id,
        benchmark_return_basis=certificate.benchmark_return_basis,
        total_trial_budget=3,
        source_protocol_hash=protocol.content_hash,
        analysis_policy_hash="c" * 64,
    )
    revision = CampaignRevision(
        campaign, protocol.content_hash, None, authority.content_hash, "test-revision"
    )
    registry.register_campaign(sign_campaign_document(revision, key_id="owner", private_key=key))
    context = {
        "run_id": authorization.run_id,
        "protocol_hash": protocol.content_hash,
        "actor": data_request.actor,
        "purpose": "research",
    }
    family = registry.register_family(
        context=context,
        experiment_type="controller-test",
        definition={"test_only": True},
        campaign_revision_hash=revision.content_hash,
    )
    snapshot = registry.campaign_snapshot(campaign.campaign_id)
    artifact = _artifact("expr", "$close", lookback=1, rebalance=1, selection_count=1)
    request = ResearchExecutionRequest(
        run_id=authorization.run_id,
        actor=data_request.actor,
        purpose="backtest",
        family_id=family.family_id,
        attempt_number=0,
        data_approval_request_hash=data_request.request_hash,
        certificate_hash=certificate.certificate_hash,
        protocol_hash=protocol.content_hash,
        snapshot_id=certificate.snapshot_id,
        manifest_hash=certificate.manifest_hash,
        campaign_identity=execution._campaign_identity(registry, revision),
        expected_ledger_head_hash=snapshot.ledger_head_hash,
        expected_campaign_history_hash=snapshot.history_hash,
        artifact_hash=artifact.artifact_hash,
        parameters={},
        cost_config=asdict(
            CostConfig(
                volume_participation=protocol.liquidity_floor.max_participation_rate,
                impact_rate=0.001,
            )
        ),
        risk_policy=ResearchRiskPolicy.from_protocol(protocol).to_dict(),
        risk_measurement_contract=measurement_dict(),
        init_cash=100_000.0,
        signal_price="raw",
        warmup_window=None,
        score_window={"start": data_request.start, "end": data_request.end},
        max_stale_mark_sessions=0,
        runtime_policy={
            "hash_seed": 0,
            "schema_version": "quantfactory.strict-runtime-policy.v1",
            "wall_seconds": 15.0,
            "cpu_seconds": 10,
            "memory_bytes": 1024**3,
            "output_bytes": 1_000_000,
            "file_bytes": 1_000_000,
            "open_files": 64,
        },
        state_contract="STATELESS_VERIFIED",
        decision_cutoffs_hash=execution_contract_hash(cutoffs),
        corporate_action_contract_hash=certificate.corporate_action_contract_hash,
        corporate_action_schedule_hash=certificate.corporate_action_schedule_hash,
        approval_trust_policy_hash=trust.policy_hash,
        nonce="controller-execution-test",
        expires_at=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    )
    signed = sign_research_execution_request(request, key_id="owner", private_key=key)
    calls = []

    def kernel_substitute(**kernel_kwargs):
        # No backtest, market facts, or production execution is asserted here.
        active = registry.campaign_snapshot(campaign.campaign_id)
        assert active.trial_count == 1
        assert active.claims[0].terminal_events == ()
        assert active.claims[0].stage == "certified_backtest"
        execution.assert_execution_session_scope(kernel_kwargs["session"])
        calls.append("kernel")
        return SimpleNamespace(ledger_hash="d" * 64), SimpleNamespace(
            to_dict=lambda: {"test_only": True}
        )

    monkeypatch.setattr(execution, "_execute_verified_kernel", kernel_substitute)
    return SimpleNamespace(
        kwargs={
            "signed_execution_request": signed,
            "data_authorization": authorization,
            "certificate": certificate,
            "protocol": protocol,
            "session": session,
            "registry": registry,
            "approval_trust_policy": trust,
            "artifact": artifact,
        },
        calls=calls,
        registry=registry,
        family=family,
        revision=revision,
        context=context,
        key=key,
        auth_kwargs=kwargs,
        store=store,
        authority=signed_authority,
        trust=trust,
        kernel=kernel_substitute,
    )


def _resign(controller, **changes):
    signed = controller.kwargs["signed_execution_request"]
    request = replace(signed.request, **changes)
    return sign_research_execution_request(request, key_id="owner", private_key=controller.key)


def _current_request(controller, **changes):
    snapshot = controller.registry.campaign_snapshot(controller.revision.campaign.campaign_id)
    return _resign(
        controller,
        expected_ledger_head_hash=snapshot.ledger_head_hash,
        expected_campaign_history_hash=snapshot.history_hash,
        **changes,
    )


def test_controller_claims_atomically_before_kernel_and_returns_no_promotion(controller):
    result, envelope = execution.run_certified_backtest(**controller.kwargs)
    assert controller.calls == ["kernel"]
    snapshot = controller.registry.campaign_snapshot(controller.revision.campaign.campaign_id)
    assert snapshot.trial_count == 1
    terminal = snapshot.claims[0].terminal_events
    assert len(terminal) == 1 and terminal[0].status is ExperimentStatus.SUCCESS
    report = envelope["report"]
    assert envelope["terminal_event_hash"] == terminal[0].event_hash
    assert report["ledger_hash"] == result.ledger_hash
    assert report["research_ready"] is report["promotion_allowed"] is False
    assert report["report_hash"] == execution_contract_hash(
        {k: v for k, v in report.items() if k != "report_hash"}
    )
    with pytest.raises(RunBlockedError, match="DEV_DATA_ONLY"):
        execution.assert_execution_session_scope(controller.kwargs["session"])


@pytest.mark.parametrize(
    "field,value", [("run_id", "another-run"), ("actor", "another-actor"), ("purpose", "optimize")]
)
def test_signed_execution_cannot_replace_data_approval_identity(controller, field, value):
    signed = _resign(controller, **{field: value})
    with pytest.raises(RunBlockedError, match="differs from data approval"):
        execution.run_certified_backtest(
            **(controller.kwargs | {"signed_execution_request": signed})
        )
    assert controller.calls == []
    assert (
        controller.registry.campaign_snapshot(controller.revision.campaign.campaign_id).trial_count
        == 0
    )


@pytest.mark.parametrize("replacement", ["same_values_new_object", "tampered", "self_constructed"])
def test_controller_rejects_unissued_or_replaced_data_authorization(controller, replacement):
    original = controller.kwargs["data_authorization"]
    if replacement == "same_values_new_object":
        authorization = replace(original)
        # A valid HMAC on copied values still cannot replace the exact session grant.
        verify_research_run_authorization(authorization)
    elif replacement == "tampered":
        authorization = replace(original, run_id="modified-run")
    else:
        authorization = replace(original, _research_identity_json="", _research_signature="")
    with pytest.raises(RunBlockedError):
        execution.run_certified_backtest(
            **(controller.kwargs | {"data_authorization": authorization})
        )
    assert controller.calls == []
    assert (
        controller.registry.campaign_snapshot(controller.revision.campaign.campaign_id).trial_count
        == 0
    )


@pytest.mark.parametrize(
    "field,value",
    [("run_id", "other-run"), ("actor", "other-actor"), ("snapshot_id", "other-snapshot")],
)
def test_session_context_cannot_be_substituted_under_same_valid_grant(controller, field, value):
    session = controller.kwargs["session"]
    replaced = replace(session, context=replace(session.context, **{field: value}))
    with pytest.raises(DataAccessDenied, match="RESEARCH session"):
        execution.run_certified_backtest(**(controller.kwargs | {"session": replaced}))
    assert controller.calls == []


def test_real_synthetic_certificate_is_never_promoted_by_controller(controller, tmp_path):
    from tests.test_research_execution_contract import execution_contract_fixture

    _, synthetic, _ = execution_contract_fixture(tmp_path / "real-synthetic")
    certificate = synthetic["certificate"]
    assert certificate.evidence_class == "SYNTHETIC_TEST_ONLY"
    with pytest.raises(RunBlockedError, match="synthetic certificates"):
        execution.run_certified_backtest(**(controller.kwargs | {"certificate": certificate}))
    assert controller.calls == []


@pytest.mark.parametrize("invalid", ["expired", "bad_signature"])
def test_real_signature_and_expiry_rejection_precede_claim(controller, invalid):
    signed = controller.kwargs["signed_execution_request"]
    if invalid == "expired":
        signed = _resign(controller, expires_at="2000-01-01T00:00:00+00:00")
    else:
        signed = replace(signed, signature=b"0" * 64)
    with pytest.raises(RunBlockedError, match="expired|signature"):
        execution.run_certified_backtest(
            **(controller.kwargs | {"signed_execution_request": signed})
        )
    assert controller.calls == []
    assert (
        controller.registry.campaign_snapshot(controller.revision.campaign.campaign_id).trial_count
        == 0
    )


def test_owner_execution_cannot_bind_a_different_certificate_to_data_grant_before_claim(controller):
    # Explicit trusted-verifier substitute only: a different certified identity
    # is supplied while the real data capability still binds the original hash.
    controller.kwargs["certificate"].certificate_hash = "9" * 64
    signed = _resign(controller, certificate_hash="9" * 64)
    with pytest.raises(RunBlockedError, match="scope|certificate|approval|replaced"):
        execution.run_certified_backtest(
            **(controller.kwargs | {"signed_execution_request": signed})
        )
    assert controller.calls == []
    assert (
        controller.registry.campaign_snapshot(controller.revision.campaign.campaign_id).trial_count
        == 0
    )


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_kernel_failure_or_interrupt_keeps_durable_budget_and_error_terminal(
    controller, monkeypatch, failure
):
    def failed_kernel(**kwargs):
        controller.kernel(**kwargs)
        raise failure("test-only-secret-must-not-enter-ledger")

    monkeypatch.setattr(execution, "_execute_verified_kernel", failed_kernel)
    with pytest.raises(failure):
        execution.run_certified_backtest(**controller.kwargs)
    # Reopen from the independently signed authority to verify durable state.
    reopened = ExperimentRegistry(
        controller.registry.path,
        campaign_authority=controller.authority,
        campaign_trust_policy=controller.trust,
    )
    snapshot = reopened.campaign_snapshot(controller.revision.campaign.campaign_id)
    assert snapshot.trial_count == 1
    terminal = snapshot.claims[0].terminal_events
    assert len(terminal) == 1 and terminal[0].status is ExperimentStatus.ERROR
    assert terminal[0].payload["error_type"] == failure.__name__
    assert "test-only-secret" not in str(snapshot.to_dict())
    with pytest.raises(RunBlockedError, match="ledger head"):
        execution.run_certified_backtest(**controller.kwargs)
    # Even a new owner signature on the latest head cannot rerun the same trial.
    resigned = _current_request(controller, nonce="retry-approved-identity")
    with pytest.raises(ExperimentIntegrityError, match="已开始或完成"):
        execution.run_certified_backtest(
            **(controller.kwargs | {"signed_execution_request": resigned})
        )
    assert controller.calls == ["kernel"]
    assert reopened.campaign_snapshot(controller.revision.campaign.campaign_id).trial_count == 1


def test_expiry_after_kernel_blocks_success_but_retains_claim(controller, monkeypatch):
    class AfterExpiry(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(hours=2)

    def expiring_kernel(**kwargs):
        result = controller.kernel(**kwargs)
        monkeypatch.setattr(execution, "datetime", AfterExpiry)
        return result

    monkeypatch.setattr(execution, "_execute_verified_kernel", expiring_kernel)
    with pytest.raises(RunBlockedError, match="expired"):
        execution.run_certified_backtest(**controller.kwargs)
    snapshot = controller.registry.campaign_snapshot(controller.revision.campaign.campaign_id)
    assert snapshot.trial_count == 1
    assert snapshot.claims[0].terminal_events[0].status is ExperimentStatus.ERROR


def test_failed_execution_and_new_run_id_share_total_campaign_budget(controller, monkeypatch):
    def failed_kernel(**kwargs):
        controller.kernel(**kwargs)
        raise RuntimeError("synthetic worker unavailable")

    monkeypatch.setattr(execution, "_execute_verified_kernel", failed_kernel)
    with pytest.raises(RuntimeError):
        execution.run_certified_backtest(**controller.kwargs)
    for index in (1, 2):
        controller.registry.claim_attempt(
            context=controller.context | {"run_id": f"other-counted-run-{index}"},
            family_id=controller.family.family_id,
            attempt_number=0,
            stage="test-counted-attempt",
        )
    before = controller.registry.campaign_snapshot(controller.revision.campaign.campaign_id)
    assert before.trial_count == before.campaign.total_trial_budget == 3
    data_request = replace(
        controller.auth_kwargs["signed_request"].request,
        run_id="explicit-new-run",
        nonce="new-data-approval",
    )
    signed_data = sign_research_run_request(
        data_request, key_id="owner", private_key=controller.key
    )
    authorization = authorize_research_run(
        **(controller.auth_kwargs | {"signed_request": signed_data})
    )
    session = open_sealed_dev_session(
        authorization,
        snapshot_store=controller.store,
        snapshot_id=controller.kwargs["certificate"].snapshot_id,
        start=data_request.start,
        end=data_request.end,
        actor=data_request.actor,
    )
    signed = _current_request(
        controller,
        run_id=data_request.run_id,
        data_approval_request_hash=data_request.request_hash,
        nonce="new-execution-approval",
    )
    with pytest.raises(CampaignBudgetExhaustedError):
        execution.run_certified_backtest(
            **(
                controller.kwargs
                | {
                    "signed_execution_request": signed,
                    "data_authorization": authorization,
                    "session": session,
                }
            )
        )
    assert controller.calls == ["kernel"]
    assert (
        controller.registry.campaign_snapshot(controller.revision.campaign.campaign_id).to_dict()
        == before.to_dict()
    )


def test_session_logical_window_cannot_be_narrowed_under_unchanged_capability(controller):
    altered = replace(controller.kwargs["session"], window=DateWindow("2026-08-03", "2026-08-03"))
    with pytest.raises(DataAccessDenied, match="RESEARCH session"):
        execution.run_certified_backtest(**(controller.kwargs | {"session": altered}))
    assert controller.calls == []


@pytest.mark.parametrize("change", ["terminal", "annotation", "another_claim"])
def test_approval_to_claim_toctou_is_blocked_inside_controller(controller, monkeypatch, change):
    registry = controller.registry
    earlier = controller.context | {"run_id": "earlier-run"}
    registry.claim_attempt(
        context=earlier, family_id=controller.family.family_id, attempt_number=0, stage="earlier"
    )
    signed = _current_request(controller)
    before = registry.campaign_snapshot(controller.revision.campaign.campaign_id)
    original_check = execution._check_supported_execution

    def changed_after_verification(*args):
        original_check(*args)
        if change == "another_claim":
            registry.claim_attempt(
                context=earlier | {"run_id": "racing-run"},
                family_id=controller.family.family_id,
                attempt_number=0,
                stage="race",
            )
        else:
            registry.record_attempt(
                context=earlier,
                family_id=controller.family.family_id,
                attempt_number=0,
                stage="earlier" if change == "terminal" else "control.annotation",
                status="success",
                payload={},
            )
        current = registry.campaign_snapshot(controller.revision.campaign.campaign_id)
        assert current.history_hash != before.history_hash
        if change != "another_claim":
            assert current.ledger_head_hash == before.ledger_head_hash

    monkeypatch.setattr(execution, "_check_supported_execution", changed_after_verification)
    with pytest.raises(CampaignError, match="head changed|history changed"):
        execution.run_certified_backtest(
            **(controller.kwargs | {"signed_execution_request": signed})
        )
    assert controller.calls == []
    claims = registry.campaign_snapshot(controller.revision.campaign.campaign_id).claims
    assert all(item.stage != "certified_backtest" for item in claims)


@pytest.mark.parametrize("change", ["terminal", "annotation"])
def test_history_binding_catches_non_head_changes_in_actual_sqlite_transaction(tmp_path, change):
    registry, _, _, _, signed = _registered(tmp_path)
    family = _family(registry, signed.document)
    _claim(registry, family)
    before = registry.campaign_snapshot("research-one")
    registry.record_attempt(
        context=_context(),
        family_id=family.family_id,
        attempt_number=0,
        stage="candidate.execution" if change == "terminal" else "control.annotation",
        status="success",
    )
    mutated = registry.campaign_snapshot("research-one")
    assert mutated.ledger_head_hash == before.ledger_head_hash
    assert mutated.history_hash != before.history_hash
    with pytest.raises(CampaignError, match="history changed"):
        registry.claim_attempt(
            context=_context("new-run"),
            family_id=family.family_id,
            attempt_number=0,
            stage="certified_backtest",
            expected_campaign_head_hash=before.ledger_head_hash,
            expected_campaign_history_hash=before.history_hash,
        )
    assert registry.campaign_snapshot("research-one").to_dict() == mutated.to_dict()


def test_concurrent_claims_cannot_both_consume_same_approved_head_and_history(tmp_path):
    registry, _, trust, authority, signed = _registered(tmp_path, budget=3)
    families = [_family(registry, signed.document, index) for index in (1, 2)]
    approved = registry.campaign_snapshot("research-one")
    start = Barrier(2)

    def claim(index):
        local = ExperimentRegistry(
            registry.path, campaign_authority=authority, campaign_trust_policy=trust
        )
        start.wait(timeout=10)
        try:
            return local.claim_attempt(
                context=_context(f"parallel-{index}"),
                family_id=families[index].family_id,
                attempt_number=0,
                stage="certified_backtest",
                expected_campaign_head_hash=approved.ledger_head_hash,
                expected_campaign_history_hash=approved.history_hash,
            )
        except CampaignError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(claim, (0, 1)))
    assert sum(isinstance(item, CampaignError) for item in outcomes) == 1
    assert registry.campaign_snapshot("research-one").trial_count == 1


def test_history_binding_cannot_be_used_without_global_head(tmp_path):
    registry, _, _, _, signed = _registered(tmp_path)
    family = _family(registry, signed.document)
    before = registry.campaign_snapshot("research-one")
    with pytest.raises(CampaignError, match="requires the global head"):
        registry.claim_attempt(
            context=_context(),
            family_id=family.family_id,
            attempt_number=0,
            stage="certified_backtest",
            expected_campaign_history_hash=before.history_hash,
        )
    assert registry.campaign_snapshot("research-one").to_dict() == before.to_dict()
