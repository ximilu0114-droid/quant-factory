"""Synthetic owner/evaluator signatures test one global, durable campaign budget."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from src.data_access import DateWindow
from src.experiments import (
    CampaignBudgetExhaustedError,
    CampaignError,
    CampaignLedgerAuthority,
    CampaignRevision,
    ExperimentIntegrityError,
    ExperimentRegistry,
    LockedExposureRequest,
    ResearchCampaign,
    locked_exposure_receipt_from_dict,
    sign_campaign_document,
    signed_campaign_document_from_dict,
)
from src.productization.lifecycle import ApprovalRole, LifecycleTrustPolicy


def _setup(tmp_path, *, budget=3, existing=False):
    keys = {"owner": Ed25519PrivateKey.generate(), "evaluator": Ed25519PrivateKey.generate()}
    policy = LifecycleTrustPolicy(
        {
            name: (role, keys[name].public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
            for name, role in (
                ("owner", ApprovalRole.RESEARCH_OWNER),
                ("evaluator", ApprovalRole.INDEPENDENT_EVALUATOR),
            )
        }
    )
    path = tmp_path / "global.sqlite3"
    if existing:
        ExperimentRegistry(path)
    authority = CampaignLedgerAuthority(
        "global-ledger", str(path), policy.policy_hash, "authority-nonce"
    )
    signed_authority = sign_campaign_document(authority, key_id="owner", private_key=keys["owner"])
    registry = ExperimentRegistry(
        path, campaign_authority=signed_authority, campaign_trust_policy=policy
    )
    campaign = ResearchCampaign(
        campaign_id="research-one",
        research_question="Does this predeclared hypothesis generalize?",
        data_lineage_id="explicit-market-lineage",
        snapshot_lineage=("b" * 64,),
        development_window=DateWindow("2020-01-01", "2020-12-31"),
        universe_id="000300.SH",
        benchmark_id="000300.SH",
        benchmark_return_basis="PRICE_INDEX",
        total_trial_budget=budget,
        source_protocol_hash="a" * 64,
        analysis_policy_hash="c" * 64,
    )
    revision = CampaignRevision(campaign, "a" * 64, None, authority.content_hash, "revision-one")
    signed = sign_campaign_document(revision, key_id="owner", private_key=keys["owner"])
    return registry, keys, policy, signed_authority, signed


def _registered(tmp_path, *, budget=3):
    values = _setup(tmp_path, budget=budget)
    values[0].register_campaign(values[-1])
    return values


def _context(run="run-one", protocol="a" * 64):
    return {"run_id": run, "protocol_hash": protocol, "purpose": "demo", "actor": "test-owner"}


def _family(registry, revision, index=0, *, context=None):
    return registry.register_family(
        context=context or _context(),
        experiment_type="synthetic-candidate-family",
        definition={"prompt": f"explicit prompt {index}", "seed": index},
        campaign_revision_hash=revision.content_hash,
    )


def _claim(
    registry, family, *, run="run-one", attempt=0, stage="candidate.execution", protocol="a" * 64
):
    return registry.claim_attempt(
        context=_context(run, protocol),
        family_id=family.family_id,
        attempt_number=attempt,
        stage=stage,
    )


def _exposure(registry, revision, authority, key, *, nonce="locked-one", window=None):
    request = LockedExposureRequest(
        campaign_id=revision.campaign.campaign_id,
        campaign_revision_hash=revision.content_hash,
        window=window or DateWindow("2021-01-01", "2021-06-30"),
        artifact_hash="d" * 64,
        authority_hash=authority.document.content_hash,
        expected_ledger_head_hash=registry.campaign_snapshot(
            revision.campaign.campaign_id
        ).ledger_head_hash,
        nonce=nonce,
        expires_at=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    )
    return sign_campaign_document(request, key_id="evaluator", private_key=key)


def test_owner_signature_binds_every_scope_and_no_budget_default(tmp_path):
    registry, keys, _, _, signed = _setup(tmp_path)
    altered = replace(signed, document=replace(signed.document, nonce="altered"))
    with pytest.raises(CampaignError, match="signature"):
        registry.register_campaign(altered)
    wrong_role = sign_campaign_document(
        signed.document, key_id="evaluator", private_key=keys["evaluator"]
    )
    with pytest.raises(CampaignError, match="role"):
        registry.register_campaign(wrong_role)
    for budget in (True, 0, -1, 3.0, None):
        with pytest.raises(CampaignError, match="budget"):
            replace(signed.document.campaign, total_trial_budget=budget)
    parsed = signed_campaign_document_from_dict(signed.to_dict())
    assert registry.register_campaign(parsed) == signed.document
    assert registry.register_campaign(parsed) == signed.document
    assert len(registry.campaign_ledger_events()) == 1


def test_all_started_trials_across_families_and_runs_share_one_budget(tmp_path):
    registry, _, _, _, signed = _registered(tmp_path, budget=2)
    first, second = (_family(registry, signed.document, index) for index in (1, 2))
    started = _claim(registry, first)
    registry.record_attempt(
        context=_context(),
        family_id=first.family_id,
        attempt_number=0,
        stage="candidate.execution",
        status="backtest_error",
    )
    _claim(registry, second, run="another-run")  # a crashed callback has no terminal outcome
    with pytest.raises(CampaignBudgetExhaustedError):
        _claim(registry, first, run="new-run")
    snapshot = registry.campaign_snapshot(signed.document.campaign.campaign_id)
    assert snapshot.trial_count == 2
    assert snapshot.claims[0].started_event_hash == started.event_hash
    assert len(snapshot.claims[0].terminal_events) == 1
    assert snapshot.claims[1].terminal_events == ()
    assert "campaign_trials_missing_terminal_outcomes" in snapshot.promotion_blockers
    assert registry.candidate_count(first.family_id) == 1
    assert (
        registry.campaign_snapshot(snapshot.campaign.campaign_id).history_hash
        == snapshot.history_hash
    )


def test_retries_are_refused_before_any_second_callback(tmp_path):
    registry, _, _, _, signed = _registered(tmp_path)
    family = _family(registry, signed.document)
    called = []

    def run():
        _claim(registry, family)
        called.append("callback")
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run()
    with pytest.raises(ExperimentIntegrityError, match="已开始"):
        run()
    assert called == ["callback"]
    assert registry.campaign_snapshot("research-one").trial_count == 1


def test_fold_and_oos_stages_are_separate_budget_qualifications(tmp_path):
    registry, _, _, _, signed = _registered(tmp_path, budget=2)
    family = _family(registry, signed.document)
    _claim(registry, family, stage="wf.0.evaluation")
    _claim(registry, family, stage="wf.0.oos")
    with pytest.raises(CampaignBudgetExhaustedError):
        _claim(registry, family, stage="wf.1.evaluation")
    assert registry.campaign_snapshot("research-one").trial_count == 2


def test_protocol_revision_is_append_only_and_never_resets_analysis_or_budget(tmp_path):
    registry, keys, _, _, signed = _registered(tmp_path, budget=1)
    family = _family(registry, signed.document)
    _claim(registry, family)
    revised = replace(
        signed.document,
        protocol_hash="e" * 64,
        parent_revision_hash=signed.document.content_hash,
        nonce="revision-two",
    )
    registry.register_campaign(
        sign_campaign_document(revised, key_id="owner", private_key=keys["owner"])
    )
    another = _family(registry, revised, 2, context=_context("run-two", "e" * 64))
    with pytest.raises(CampaignBudgetExhaustedError):
        _claim(registry, another, run="run-two", protocol="e" * 64)
    for changed in (
        replace(revised.campaign, total_trial_budget=2),
        replace(revised.campaign, analysis_policy_hash="f" * 64),
        replace(revised.campaign, research_question="Renamed research"),
    ):
        bad = replace(
            revised,
            campaign=changed,
            parent_revision_hash=revised.content_hash,
            nonce="revision-three",
        )
        with pytest.raises(CampaignError, match="cannot change"):
            registry.register_campaign(
                sign_campaign_document(bad, key_id="owner", private_key=keys["owner"])
            )
    assert len(registry.campaign_snapshot("research-one").revisions) == 2


def test_authority_cannot_be_omitted_copied_or_replaced(tmp_path):
    registry, _, policy, authority, signed = _registered(tmp_path)
    with pytest.raises(CampaignError, match="explicit"):
        registry.register_family(context=_context(), experiment_type="legacy", definition={"x": 1})
    with pytest.raises(CampaignError, match="authority"):
        ExperimentRegistry(registry.path)
    with pytest.raises(CampaignError, match="another global ledger"):
        ExperimentRegistry(
            tmp_path / "copy.sqlite3", campaign_authority=authority, campaign_trust_policy=policy
        )
    family = _family(registry, signed.document)
    assert (
        registry.assert_family_campaign(family.family_id, signed.document.content_hash)
        == signed.document
    )
    with pytest.raises(CampaignError, match="omitted"):
        registry.assert_family_campaign(family.family_id, None)
    with pytest.raises(CampaignError, match="self-construct"):
        registry.register_family(
            context=_context(),
            experiment_type="legacy",
            definition=family.definition,
            campaign_revision_hash=signed.document.content_hash,
        )


def test_new_campaign_cannot_reset_trials_by_renaming_lineage_or_question(tmp_path):
    registry, keys, _, _, signed = _registered(tmp_path)
    renamed = replace(
        signed.document.campaign,
        campaign_id="totally-different",
        data_lineage_id="new-lineage",
        research_question="different words",
        snapshot_lineage=("f" * 64,),
    )
    new = replace(signed.document, campaign=renamed, nonce="new-campaign")
    with pytest.raises(CampaignError, match="overlaps"):
        registry.register_campaign(
            sign_campaign_document(new, key_id="owner", private_key=keys["owner"])
        )


def test_known_legacy_window_is_not_unseen_and_unknown_history_remains_blocked(tmp_path):
    registry, keys, policy, authority, signed = _setup(tmp_path)
    # Prepare a separate legacy ledger before applying its owner-signed authority.
    legacy_path = tmp_path / "legacy.sqlite3"
    legacy = ExperimentRegistry(legacy_path)
    original = legacy.register_family(
        context=_context(),
        experiment_type="legacy",
        definition={"window": {"start": "2020-01-01", "end": "2020-02-01"}},
    )
    authority_doc = replace(
        authority.document, ledger_path=str(legacy_path), ledger_id="legacy-global"
    )
    signed_authority = sign_campaign_document(
        authority_doc, key_id="owner", private_key=keys["owner"]
    )
    bound = ExperimentRegistry(
        legacy_path, campaign_authority=signed_authority, campaign_trust_policy=policy
    )
    revision = replace(signed.document, authority_hash=authority_doc.content_hash)
    with pytest.raises(CampaignError, match="overlaps"):
        bound.register_campaign(
            sign_campaign_document(revision, key_id="owner", private_key=keys["owner"])
        )
    assert bound.families()[0].family_id == original.family_id
    assert registry.campaign_ledger_events() == ()


def test_concurrent_families_never_exceed_campaign_budget(tmp_path):
    registry, _, _, _, signed = _registered(tmp_path, budget=3)
    families = [_family(registry, signed.document, index) for index in range(12)]

    def attempt(index):
        try:
            _claim(registry, families[index], run=f"run-{index}")
            return True
        except CampaignBudgetExhaustedError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt, range(12)))
    assert sum(results) == 3
    assert registry.campaign_snapshot("research-one").trial_count == 3
    assert sum(registry.candidate_count(family.family_id) for family in families) == 3


def test_claim_and_started_are_one_transaction_even_if_append_fails(tmp_path, monkeypatch):
    registry, _, _, _, signed = _registered(tmp_path)
    family = _family(registry, signed.document)
    previous = registry.head_identity()

    def fail(*args, **kwargs):
        raise OSError("simulated ledger storage failure")

    monkeypatch.setattr(registry._campaign, "_append", fail)
    with pytest.raises(OSError):
        _claim(registry, family)
    assert registry.head_identity() == previous
    assert registry.campaign_snapshot("research-one").trial_count == 0


def test_locked_pre_read_receipt_is_durable_global_and_never_reusable(tmp_path):
    registry, keys, policy, authority, signed = _registered(tmp_path)
    exposure = _exposure(registry, signed.document, authority, keys["evaluator"])
    receipt = registry.claim_locked_exposure(exposure)
    assert registry.verify_locked_exposure_receipt(receipt) == exposure.document
    reopened = ExperimentRegistry(
        registry.path, campaign_authority=authority, campaign_trust_policy=policy
    )
    assert reopened.verify_locked_exposure_receipt(receipt) == exposure.document
    with pytest.raises(CampaignError):
        reopened.claim_locked_exposure(exposure)
    repeated = _exposure(reopened, signed.document, authority, keys["evaluator"], nonce="new-nonce")
    with pytest.raises(CampaignError, match="already seen"):
        reopened.claim_locked_exposure(repeated)
    changed = replace(
        signed.document.campaign,
        campaign_id="rebranded",
        data_lineage_id="another",
        development_window=DateWindow("2021-01-01", "2021-12-31"),
    )
    with pytest.raises(CampaignError, match="overlaps"):
        reopened.register_campaign(
            sign_campaign_document(
                replace(signed.document, campaign=changed, nonce="renamed"),
                key_id="owner",
                private_key=keys["owner"],
            )
        )


def test_locked_claim_refuses_stale_head_known_dev_and_wrong_role(tmp_path):
    registry, keys, _, authority, signed = _registered(tmp_path)
    stale = _exposure(registry, signed.document, authority, keys["evaluator"])
    _family(registry, signed.document)
    with pytest.raises(CampaignError, match="head changed"):
        registry.claim_locked_exposure(stale)
    dev = _exposure(
        registry,
        signed.document,
        authority,
        keys["evaluator"],
        window=DateWindow("2020-12-31", "2021-01-31"),
    )
    with pytest.raises(CampaignError, match="already seen"):
        registry.claim_locked_exposure(dev)
    owner_signed = sign_campaign_document(dev.document, key_id="owner", private_key=keys["owner"])
    with pytest.raises(CampaignError, match="role"):
        registry.claim_locked_exposure(owner_signed)


def test_truncating_locked_history_is_detected_by_durable_head(tmp_path):
    registry, keys, _, authority, signed = _registered(tmp_path)
    registry.claim_locked_exposure(
        _exposure(registry, signed.document, authority, keys["evaluator"])
    )
    with sqlite3.connect(registry.path) as connection:
        connection.execute("DROP TRIGGER campaign_events_no_delete")
        connection.execute("DELETE FROM campaign_events WHERE kind='locked_exposure'")
    with pytest.raises(CampaignError, match="head state"):
        registry.verify()


def test_read_only_campaign_snapshot_cannot_mutate(tmp_path):
    registry, _, policy, authority, signed = _registered(tmp_path)
    readonly = ExperimentRegistry(
        registry.path, read_only=True, campaign_authority=authority, campaign_trust_policy=policy
    )
    assert (
        readonly.campaign_snapshot("research-one").history_hash
        == registry.campaign_snapshot("research-one").history_hash
    )
    with pytest.raises(ExperimentIntegrityError, match="read-only"):
        readonly.register_campaign(signed)


def test_unknown_legacy_scope_is_preserved_and_cannot_be_retroactively_bound(tmp_path):
    _, keys, policy, authority, signed = _setup(tmp_path)
    legacy_path = tmp_path / "unknown-legacy.sqlite3"
    legacy = ExperimentRegistry(legacy_path)
    original = legacy.register_family(
        context=_context(),
        experiment_type="legacy",
        definition={"old_prompt": "unbounded old research"},
    )
    legacy.record_attempt(
        context=_context(),
        family_id=original.family_id,
        attempt_number=0,
        stage="evaluation",
        status="success",
    )
    before = legacy.head_identity()
    auth = replace(authority.document, ledger_id="unknown-legacy", ledger_path=str(legacy_path))
    signed_auth = sign_campaign_document(auth, key_id="owner", private_key=keys["owner"])
    bound = ExperimentRegistry(
        legacy_path, campaign_authority=signed_auth, campaign_trust_policy=policy
    )
    revision = replace(signed.document, authority_hash=auth.content_hash)
    bound.register_campaign(
        sign_campaign_document(revision, key_id="owner", private_key=keys["owner"])
    )
    assert bound.head_identity() == before
    assert (
        "legacy_unbound_history_scope_unresolved"
        in bound.campaign_snapshot("research-one").promotion_blockers
    )
    with pytest.raises(CampaignError, match="retroactively"):
        bound.register_family(
            context=_context(),
            experiment_type="legacy",
            definition=original.definition,
            campaign_revision_hash=revision.content_hash,
        )
    with pytest.raises(CampaignError, match="unbound historical"):
        _claim(bound, original, run="fresh-run")
    exposure = _exposure(bound, revision, signed_auth, keys["evaluator"])
    with pytest.raises(CampaignError, match="legacy unbound history"):
        bound.claim_locked_exposure(exposure)
    assert bound.head_identity() == before


def test_campaign_outcomes_cannot_be_inserted_without_preclaim(tmp_path):
    registry, _, _, _, signed = _registered(tmp_path)
    family = _family(registry, signed.document)
    with pytest.raises(CampaignError, match="prior atomic"):
        registry.record_attempt(
            context=_context(),
            family_id=family.family_id,
            attempt_number=0,
            stage="candidate.execution",
            status="success",
        )
    with pytest.raises(CampaignError, match="prior atomic"):
        registry.record_attempt(
            context=_context(),
            family_id=family.family_id,
            attempt_number=0,
            stage="candidate.execution.started",
            status="started",
        )
    assert registry.campaign_snapshot("research-one").trial_count == 0


def test_same_family_cannot_switch_run_protocol_or_unsigned_revision(tmp_path):
    registry, _, _, _, signed = _registered(tmp_path)
    family = _family(registry, signed.document)
    with pytest.raises(CampaignError, match="protocol differs"):
        _claim(registry, family, protocol="e" * 64)
    assert registry.campaign_snapshot("research-one").trial_count == 0
    assert registry.candidate_count(family.family_id) == 0
    with pytest.raises(CampaignError, match="not registered"):
        registry.campaign_revision("f" * 64)


def test_global_locked_claim_is_atomic_across_concurrent_evaluators(tmp_path):
    registry, keys, _, authority, signed = _registered(tmp_path)
    requests = [
        _exposure(registry, signed.document, authority, keys["evaluator"], nonce=f"nonce-{index}")
        for index in range(8)
    ]
    callbacks = []

    def evaluate(index):
        try:
            receipt = registry.claim_locked_exposure(requests[index])
            callbacks.append(receipt.event_hash)
            return True
        except CampaignError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        successes = list(pool.map(evaluate, range(8)))
    assert sum(successes) == len(callbacks) == 1
    assert (
        len(
            [
                event
                for event in registry.campaign_ledger_events()
                if event.kind == "locked_exposure"
            ]
        )
        == 1
    )


def test_locked_receipt_roundtrip_does_not_reissue_or_allow_tampering(tmp_path):
    registry, keys, _, authority, signed = _registered(tmp_path)
    receipt = registry.claim_locked_exposure(
        _exposure(registry, signed.document, authority, keys["evaluator"])
    )
    restored = locked_exposure_receipt_from_dict(receipt.to_dict())
    assert registry.verify_locked_exposure_receipt(restored) == receipt.signed_request.document
    with pytest.raises(CampaignError, match="absent or altered"):
        registry.verify_locked_exposure_receipt(replace(restored, event_hash="f" * 64))
    assert registry.campaign_authority == authority.document


def test_disjoint_campaign_has_no_automatic_research_independence_claim(tmp_path):
    registry, keys, _, _, signed = _registered(tmp_path)
    new = replace(
        signed.document.campaign,
        campaign_id="disjoint",
        data_lineage_id="another",
        development_window=DateWindow("2018-01-01", "2018-12-31"),
    )
    revision = replace(signed.document, campaign=new, nonce="disjoint")
    registry.register_campaign(
        sign_campaign_document(revision, key_id="owner", private_key=keys["owner"])
    )
    snapshot = registry.campaign_snapshot("disjoint")
    assert snapshot.trial_count == 0
    assert "campaign_independence_not_certified" in snapshot.promotion_blockers


def test_pre_locked_snapshot_recovers_only_the_exact_signed_exposure_suffix(tmp_path):
    registry, keys, policy, authority, signed = _registered(tmp_path)
    family = _family(registry, signed.document)
    _claim(registry, family)
    registry.record_attempt(
        context=_context(),
        family_id=family.family_id,
        attempt_number=0,
        stage="candidate.execution",
        status="success",
    )
    before = registry.campaign_snapshot("research-one")
    receipt = registry.claim_locked_exposure(
        _exposure(registry, signed.document, authority, keys["evaluator"])
    )
    current = registry.campaign_snapshot("research-one")
    assert before.history_hash != current.history_hash
    readonly = ExperimentRegistry(
        authority.document.ledger_path,
        read_only=True,
        campaign_authority=authority,
        campaign_trust_policy=policy,
    )
    restored = readonly.campaign_snapshot_before_locked_exposure(
        receipt, expected_history_hash=before.history_hash
    )
    assert restored.to_dict() == before.to_dict()
    assert registry.campaign_snapshot("research-one").to_dict() == current.to_dict()
    with pytest.raises(CampaignError, match="history"):
        registry.campaign_snapshot_before_locked_exposure(
            receipt, expected_history_hash=current.history_hash
        )


@pytest.mark.parametrize("mutation", ["trial", "family", "revision", "terminal", "annotation"])
def test_pre_locked_snapshot_cannot_hide_post_exposure_research_history(tmp_path, mutation):
    registry, keys, _, authority, signed = _registered(tmp_path)
    family = _family(registry, signed.document)
    _claim(registry, family)
    before = registry.campaign_snapshot("research-one")
    receipt = registry.claim_locked_exposure(
        _exposure(registry, signed.document, authority, keys["evaluator"])
    )
    if mutation == "trial":
        _claim(registry, family, run="post-locked-run")
    elif mutation == "family":
        _family(registry, signed.document, index=1)
    elif mutation == "revision":
        registry.register_campaign(
            sign_campaign_document(
                replace(
                    signed.document,
                    parent_revision_hash=signed.document.content_hash,
                    protocol_hash="f" * 64,
                    nonce="post-locked-revision",
                ),
                key_id="owner",
                private_key=keys["owner"],
            )
        )
    else:
        registry.record_attempt(
            context=_context(),
            family_id=family.family_id,
            attempt_number=0,
            stage="candidate.execution" if mutation == "terminal" else "control.annotation",
            status="success",
        )
        # Ordinary outcomes do not append a campaign event. The old history hash
        # must nevertheless prevent pretending that they existed before Locked.
        assert registry.campaign_snapshot("research-one").ledger_head_hash == receipt.event_hash
    with pytest.raises(CampaignError, match="tail|history"):
        registry.campaign_snapshot_before_locked_exposure(
            receipt, expected_history_hash=before.history_hash
        )


def test_pre_locked_snapshot_rejects_foreign_or_changed_receipts(tmp_path):
    registry, keys, _, authority, signed = _registered(tmp_path)
    before = registry.campaign_snapshot("research-one")
    receipt = registry.claim_locked_exposure(
        _exposure(registry, signed.document, authority, keys["evaluator"])
    )
    changes = (
        {"ledger_id": "foreign-ledger"},
        {"event_hash": "f" * 64},
        {"signed_request": replace(receipt.signed_request, signature=b"0" * 64)},
    )
    for change in changes:
        with pytest.raises(CampaignError, match="tail|ledger"):
            registry.campaign_snapshot_before_locked_exposure(
                replace(receipt, **change), expected_history_hash=before.history_hash
            )
    with pytest.raises(CampaignError, match="receipt"):
        registry.campaign_snapshot_before_locked_exposure(
            receipt.to_dict(), expected_history_hash=before.history_hash
        )


def test_pre_locked_snapshot_does_not_crop_a_later_different_campaign(tmp_path):
    registry, keys, _, authority, signed = _registered(tmp_path)
    before = registry.campaign_snapshot("research-one")
    receipt = registry.claim_locked_exposure(
        _exposure(registry, signed.document, authority, keys["evaluator"])
    )
    other = replace(
        signed.document,
        campaign=replace(
            signed.document.campaign,
            campaign_id="other-campaign",
            development_window=DateWindow("2018-01-01", "2018-12-31"),
        ),
        nonce="other-campaign",
    )
    registry.register_campaign(
        sign_campaign_document(other, key_id="owner", private_key=keys["owner"])
    )
    with pytest.raises(CampaignError, match="tail"):
        registry.campaign_snapshot_before_locked_exposure(
            receipt, expected_history_hash=before.history_hash
        )


def test_pre_locked_snapshot_authenticates_the_current_experiment_chain_first(tmp_path):
    registry, keys, _, authority, signed = _registered(tmp_path)
    family = _family(registry, signed.document)
    started = _claim(registry, family)
    before = registry.campaign_snapshot("research-one")
    receipt = registry.claim_locked_exposure(
        _exposure(registry, signed.document, authority, keys["evaluator"])
    )
    with sqlite3.connect(authority.document.ledger_path) as connection:
        connection.execute("DROP TRIGGER experiment_events_no_update")
        connection.execute(
            "UPDATE experiment_events SET payload_json=? WHERE event_hash=?",
            ('{"concealed_result":99}', started.event_hash),
        )
    with pytest.raises(ExperimentIntegrityError):
        registry.campaign_snapshot_before_locked_exposure(
            receipt, expected_history_hash=before.history_hash
        )
