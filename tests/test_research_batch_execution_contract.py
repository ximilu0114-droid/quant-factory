"""Synthetic signatures prove catalogue integrity, never production eligibility."""

from __future__ import annotations

import json
from dataclasses import fields, replace

import pytest

from src.research_protocol import RunBlockedError
from src.research_protocol.batch_execution_contract import (
    BatchExecutionItem,
    ResearchBatchExecutionRequest,
    SignedResearchBatchExecutionRequest,
    VerifiedBatchItemExecutionContract,
    VerifiedResearchBatchExecutionContract,
    _derive_batch_item_contract,
    assert_verified_batch_item_execution_contract,
    assert_verified_research_batch_execution_contract,
    research_batch_execution_request_from_dict,
    sign_research_batch_execution_request,
    signed_research_batch_execution_request_from_json,
    verify_signed_research_batch_execution_request,
)
from tests.test_research_execution_contract import execution_contract_fixture
from tests.test_strategy_artifact_adapter import _artifact


def evaluation_policy():
    return {
        "schema_version": "quantfactory.batch-evaluation-policy.v1",
        "return_measure": "ARITHMETIC_MEAN_VALIDATION_TOTAL_RETURN_AFTER_COSTS",
        "win_rate_measure": "POSITIVE_VALIDATION_NAV_CHANGES_OVER_ALL_VALIDATION_NAV_CHANGES",
        "drawdown_measure": "MAX_WITHIN_VALIDATION_WINDOW_DRAWDOWN",
        "tie_break": "RETURN_DESC_WIN_RATE_DESC_DRAWDOWN_ASC_CANDIDATE_ID_ASC",
        "failure_policy": "STOP_BATCH_KEEP_CLAIMS",
        "portfolio_initialization": "FLAT_PER_WINDOW",
        "validation_activity": "AT_LEAST_ONE_FILL_REQUIRED",
        "promotion": "M7_REQUIRED",
        "max_drawdown_cap": 0.2,
        "minimum_validation_nav_changes": 1,
    }


def batch_request(request, artifact, *, train, validation, engine_hash="7" * 64):
    return ResearchBatchExecutionRequest(
        batch_id="synthetic-fixed-batch",
        items=tuple(
            BatchExecutionItem(
                candidate_id="candidate-a",
                window_id="window-1",
                stage=stage,
                artifact=artifact.to_dict(),
                execution=replace(
                    request,
                    artifact_hash=artifact.artifact_hash,
                    parameters={},
                    warmup_window=None,
                    score_window=window,
                    attempt_number=index,
                    nonce=f"batch-test-{index}",
                ),
            )
            for index, (stage, window) in enumerate((("train", train), ("validation", validation)))
        ),
        total_execution_budget=2,
        evaluation_policy=evaluation_policy(),
        execution_engine_identity_hash=engine_hash,
    )


@pytest.fixture
def batch_contract(tmp_path):
    original, bindings, key = execution_contract_fixture(tmp_path)
    artifact = _artifact("expr", "$close", lookback=1, rebalance=1, selection_count=1)
    request = batch_request(
        original.request,
        artifact,
        train={"start": "2024-01-02", "end": "2024-01-02"},
        validation={"start": "2024-01-03", "end": "2024-01-03"},
    )
    signed = sign_research_batch_execution_request(request, key_id="test-owner", private_key=key)
    return signed, bindings, key


def test_one_signature_verifies_all_items_without_minting_production_permission(batch_contract):
    signed, bindings, _ = batch_contract
    parsed = signed_research_batch_execution_request_from_json(json.dumps(signed.to_dict()))
    assert parsed == signed
    contract = verify_signed_research_batch_execution_request(parsed, **bindings)
    assert_verified_research_batch_execution_contract(contract)
    assert contract.evidence_class == "SYNTHETIC_TEST_ONLY"
    assert contract.production_eligible is False
    assert contract.to_dict()["research_ready"] is contract.to_dict()["executable"] is False
    derived = _derive_batch_item_contract(
        contract, 1, ledger_head_hash="1" * 64, campaign_history_hash="2" * 64
    )
    assert_verified_batch_item_execution_contract(derived)
    assert derived.request.expected_ledger_head_hash == "1" * 64
    assert derived.request.score_window == signed.request.items[1].execution.score_window
    assert derived.production_eligible is False
    assert derived.to_dict()["batch_contract_hash"] == contract.contract_hash


@pytest.mark.parametrize(
    "cls", [VerifiedBatchItemExecutionContract, VerifiedResearchBatchExecutionContract]
)
def test_capabilities_cannot_be_constructed_or_deserialized(cls):
    with pytest.raises(TypeError, match="only"):
        cls()
    checker = (
        assert_verified_batch_item_execution_contract
        if cls is VerifiedBatchItemExecutionContract
        else assert_verified_research_batch_execution_contract
    )
    with pytest.raises(RunBlockedError, match="required"):
        checker({"production_eligible": True})


@pytest.mark.parametrize(
    "field",
    [field.name for field in fields(ResearchBatchExecutionRequest) if field.name != "stress_plan"],
)
def test_batch_inputs_have_no_missing_defaults(batch_contract, field):
    signed, _, _ = batch_contract
    value = signed.request.to_dict()
    value.pop(field)
    with pytest.raises(RunBlockedError, match="missing"):
        research_batch_execution_request_from_dict(value)


@pytest.mark.parametrize("setting", list(evaluation_policy()))
def test_evaluation_policy_has_no_invented_defaults(batch_contract, setting):
    signed, _, _ = batch_contract
    policy = evaluation_policy()
    policy.pop(setting)
    with pytest.raises(RunBlockedError, match="missing"):
        replace(signed.request, evaluation_policy=policy)


@pytest.mark.parametrize(
    "change",
    [
        "artifact",
        "parameters",
        "costs",
        "window",
        "missing",
        "duplicate",
        "order",
        "overlap",
        "budget",
        "stage",
    ],
)
def test_catalogue_cannot_change_identity_fairness_or_budget(batch_contract, change):
    signed, _, _ = batch_contract
    request = signed.request
    train, valid = request.items
    with pytest.raises((RunBlockedError, ValueError), match="."):
        if change == "artifact":
            artifact = _artifact("expr", "$close * 2", lookback=1, rebalance=1, selection_count=1)
            valid = replace(
                valid,
                artifact=artifact.to_dict(),
                execution=replace(valid.execution, artifact_hash=artifact.artifact_hash),
            )
        elif change == "parameters":
            valid = replace(valid, execution=replace(valid.execution, parameters={"unknown": 1}))
        elif change == "costs":
            valid = replace(valid, execution=replace(valid.execution, init_cash=200_000.0))
        elif change == "window":
            valid = replace(valid, window_id="window-2")
        elif change == "missing":
            replace(request, items=(train,), total_execution_budget=1)
        elif change == "duplicate":
            valid = replace(
                valid,
                execution=replace(valid.execution, attempt_number=train.execution.attempt_number),
            )
        elif change == "order":
            replace(request, items=(valid, train))
        elif change == "overlap":
            valid = replace(
                valid, execution=replace(valid.execution, score_window=train.execution.score_window)
            )
        elif change == "budget":
            replace(request, total_execution_budget=3)
        elif change == "stage":
            replace(valid, stage="locked")
        replace(request, items=(train, valid))


def test_all_candidates_must_have_same_complete_windows(batch_contract):
    signed, _, _ = batch_contract
    artifact = _artifact("expr", "$close * 2", lookback=1, rebalance=1, selection_count=1)
    second = tuple(
        replace(
            item,
            candidate_id="candidate-b",
            execution=replace(
                item.execution,
                artifact_hash=artifact.artifact_hash,
                attempt_number=index + 2,
                nonce=f"second-{index}",
            ),
            artifact=artifact.to_dict(),
        )
        for index, item in enumerate(signed.request.items)
    )
    accepted = replace(
        signed.request, items=signed.request.items + second, total_execution_budget=4
    )
    assert len(accepted.items) == 4
    changed = replace(
        second[1],
        execution=replace(
            second[1].execution, warmup_window={"start": "2024-01-02", "end": "2024-01-02"}
        ),
    )
    with pytest.raises(RunBlockedError, match="identical"):
        replace(accepted, items=signed.request.items + (second[0], changed))


@pytest.mark.parametrize(
    "binding",
    [
        "expected_ledger_head_hash",
        "expected_campaign_history_hash",
        "expected_data_approval_request_hash",
    ],
)
def test_current_authority_bindings_cannot_come_from_submitted_batch(batch_contract, binding):
    signed, bindings, _ = batch_contract
    with pytest.raises(RunBlockedError, match="mismatch"):
        verify_signed_research_batch_execution_request(signed, **{**bindings, binding: "8" * 64})


def test_owner_signature_covers_policy_and_every_catalogue_item(batch_contract):
    signed, bindings, _ = batch_contract
    altered = replace(
        signed.request, evaluation_policy={**evaluation_policy(), "max_drawdown_cap": 0.9}
    )
    forged = SignedResearchBatchExecutionRequest(altered, signed.key_id, signed.signature)
    with pytest.raises(RunBlockedError, match="signature"):
        verify_signed_research_batch_execution_request(forged, **bindings)


def test_stage_labels_cannot_expose_validation_as_training(batch_contract):
    signed, bindings, key = batch_contract
    train, valid = signed.request.items
    train = replace(
        train,
        execution=replace(
            train.execution, score_window={"start": "2024-01-02", "end": "2024-01-03"}
        ),
    )
    valid = replace(
        valid,
        execution=replace(
            valid.execution, score_window={"start": "2024-01-04", "end": "2024-01-04"}
        ),
    )
    changed = sign_research_batch_execution_request(
        replace(signed.request, items=(train, valid)), key_id=signed.key_id, private_key=key
    )
    with pytest.raises(RunBlockedError, match="boundary"):
        verify_signed_research_batch_execution_request(changed, **bindings)


@pytest.mark.parametrize("value", ['{"schema_version":1,"schema_version":2}', '{"bad":NaN}'])
def test_batch_json_rejects_duplicate_keys_and_nonfinite_values(value):
    with pytest.raises(RunBlockedError, match="duplicate|nonfinite"):
        signed_research_batch_execution_request_from_json(value)


def test_hmac_capabilities_reject_tampering(batch_contract):
    signed, bindings, _ = batch_contract
    contract = verify_signed_research_batch_execution_request(signed, **bindings)
    derived = _derive_batch_item_contract(
        contract, 0, ledger_head_hash="1" * 64, campaign_history_hash="2" * 64
    )
    object.__setattr__(derived, "production_eligible", True)
    with pytest.raises(RunBlockedError, match="tampered"):
        assert_verified_batch_item_execution_contract(derived)
    object.__setattr__(contract, "production_eligible", True)
    with pytest.raises(RunBlockedError, match="tampered"):
        assert_verified_research_batch_execution_contract(contract)


def test_renamed_candidate_aliases_cannot_inflate_search_diversity(batch_contract):
    signed, _, _ = batch_contract
    aliases = tuple(
        replace(
            item,
            candidate_id="renamed-same-strategy",
            execution=replace(item.execution, attempt_number=index + 2, nonce=f"alias-{index}"),
        )
        for index, item in enumerate(signed.request.items)
    )
    with pytest.raises(RunBlockedError, match="duplicate candidate aliases"):
        replace(signed.request, items=signed.request.items + aliases, total_execution_budget=4)


def test_validation_days_cannot_be_counted_twice_under_new_window_ids(batch_contract):
    signed, _, _ = batch_contract
    repeated = tuple(
        replace(
            item,
            window_id="window-2",
            execution=replace(item.execution, attempt_number=index + 2, nonce=f"window-2-{index}"),
        )
        for index, item in enumerate(signed.request.items)
    )
    with pytest.raises(RunBlockedError, match="validation windows cannot overlap"):
        replace(signed.request, items=signed.request.items + repeated, total_execution_budget=4)


def test_expired_signature_cannot_open_any_item(batch_contract):
    signed, bindings, key = batch_contract
    expired = tuple(
        replace(item, execution=replace(item.execution, expires_at="2000-01-01T00:00:00+00:00"))
        for item in signed.request.items
    )
    signed = sign_research_batch_execution_request(
        replace(signed.request, items=expired), key_id=signed.key_id, private_key=key
    )
    with pytest.raises(RunBlockedError, match="expired"):
        verify_signed_research_batch_execution_request(signed, **bindings)


@pytest.mark.parametrize(
    "field", ["corporate_action_schedule_hash", "certificate_hash", "decision_cutoffs_hash"]
)
def test_owner_batch_signature_cannot_override_verified_source_facts(batch_contract, field):
    signed, bindings, key = batch_contract
    changed = tuple(
        replace(item, execution=replace(item.execution, **{field: "9" * 64}))
        for item in signed.request.items
    )
    signed = sign_research_batch_execution_request(
        replace(signed.request, items=changed), key_id=signed.key_id, private_key=key
    )
    with pytest.raises(RunBlockedError, match="differs|cutoffs"):
        verify_signed_research_batch_execution_request(signed, **bindings)
