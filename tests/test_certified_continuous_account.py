"""Signed continuous account replay preserves positions and economic history at score boundaries."""

from copy import deepcopy
from dataclasses import replace

import pytest

from src.experiments import ExperimentStatus
from src.research_protocol import RunBlockedError, execution
from src.research_protocol.batch_evidence import verify_certified_batch_evidence
from src.research_protocol.batch_execution import _ledger_statistics
from src.research_protocol.batch_execution_contract import (
    _derive_batch_item_contract,
    sign_research_batch_execution_request,
    verify_signed_research_batch_execution_request,
)
from src.research_protocol.continuous_account import (
    account_prefix_hash,
    check_continuous_prefix,
    scored_account,
)
from src.research_protocol.execution_contract import (
    execution_contract_hash,
    research_execution_request_from_dict,
)
from tests.test_certified_batch_evidence import completed
from tests.test_certified_batch_execution import batch_controller
from tests.test_certified_execution_controller import controller
from tests.test_certified_execution_kernel import MAC, _kernel_inputs
from tests.test_research_batch_execution_contract import batch_request
from tests.test_research_execution_contract import execution_contract_fixture


def _continuous(request):
    anchor = request.items[0].execution.score_window["start"]
    return replace(
        request,
        items=tuple(
            replace(
                item,
                execution=replace(
                    item.execution,
                    account_replay_window={
                        "start": anchor,
                        "end": item.execution.score_window["end"],
                    },
                ),
            )
            for item in request.items
        ),
        evaluation_policy={
            **request.evaluation_policy,
            "portfolio_initialization": "CONTINUOUS_REPLAY_PREFIX_VERIFIED",
        },
    )


def test_old_request_bytes_stay_v1_and_continuous_requires_explicit_v2(tmp_path):
    signed, _, _ = execution_contract_fixture(tmp_path)
    original = signed.request.to_dict()
    assert original["schema_version"].endswith(".v1")
    assert "account_replay_window" not in original
    current = replace(signed.request, account_replay_window=signed.request.score_window)
    encoded = current.to_dict()
    assert encoded["schema_version"].endswith(".v2")
    assert research_execution_request_from_dict(encoded) == current
    assert current.request_hash != signed.request.request_hash
    for bad in (
        {**encoded, "schema_version": original["schema_version"]},
        {**encoded, "account_replay_window": None},
        {k: v for k, v in encoded.items() if k != "account_replay_window"},
    ):
        with pytest.raises(RunBlockedError):
            research_execution_request_from_dict(bad)


def _controller_case(tmp_path, monkeypatch):
    base = controller.__wrapped__(tmp_path, monkeypatch)
    case = batch_controller.__wrapped__(base, monkeypatch, tmp_path)
    case.kwargs["signed_batch_request"] = sign_research_batch_execution_request(
        _continuous(case.kwargs["signed_batch_request"].request),
        key_id="owner",
        private_key=base.key,
    )
    return case


def test_full_controller_reconciles_signed_continuous_account_and_score_only_curves(
    tmp_path, monkeypatch
):
    case = completed.__wrapped__(_controller_case(tmp_path, monkeypatch), monkeypatch)
    result = verify_certified_batch_evidence(**case.verification).to_dict()
    assert result["continuous_account_verified"] is True
    assert [len(curve["dates"]) for curve in result["execution_curves"]] == [2, 1]
    assert len(case.envelope["items"][1]["ledger"]["daily"]) == 3
    assert result["execution_count"] == result["current_campaign_trial_count"] == 2
    assert result["promotion_allowed"] is False


def test_controller_keeps_failed_prefix_trial_and_does_not_write_complete_manifest(
    tmp_path, monkeypatch
):
    case = _controller_case(tmp_path, monkeypatch)

    def alter_validation_prefix(request, ledger):
        if request.score_window["start"] == "2026-08-03":
            ledger["daily"][0]["nav"] += 1

    case.ledger_transform = alter_validation_prefix
    with pytest.raises(RunBlockedError, match="prefix differs"):
        completed.__wrapped__(case, monkeypatch)
    snapshot = case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id)
    assert snapshot.trial_count == 2
    assert snapshot.claims[-1].terminal_events[0].status is ExperimentStatus.ERROR
    assert not (case.kwargs["evidence_directory"] / "manifest.json").exists()


def test_account_anchor_cannot_reset_on_validation_stage(tmp_path, monkeypatch):
    case = _controller_case(tmp_path, monkeypatch)
    request = case.kwargs["signed_batch_request"].request
    validation = request.items[1]
    with pytest.raises(RunBlockedError, match="one account anchor"):
        replace(
            request,
            items=(
                request.items[0],
                replace(
                    validation,
                    execution=replace(
                        validation.execution,
                        account_replay_window=validation.execution.score_window,
                    ),
                ),
            ),
        )


@MAC
@pytest.mark.parametrize("corporate_action", [False, True])
def test_signed_real_kernel_carries_holdings_and_dividends_across_validation(
    tmp_path, monkeypatch, corporate_action
):
    session, certificate, original, artifact, bindings, key = _kernel_inputs(
        tmp_path,
        form="func",
        corporate_action=corporate_action,
        include_verification_bindings=True,
        train_end="2024-01-03",
    )
    request = _continuous(
        batch_request(
            original.request,
            artifact,
            train={"start": "2024-01-02", "end": "2024-01-03"},
            validation={"start": "2024-01-04", "end": "2024-01-04"},
            engine_hash=execution_contract_hash(execution.execution_engine_identity()),
        )
    )
    signed = sign_research_batch_execution_request(request, key_id="test-owner", private_key=key)
    batch = verify_signed_research_batch_execution_request(signed, **bindings)
    assert not batch.production_eligible
    monkeypatch.setattr(execution, "assert_execution_session_scope", lambda value: None)
    prior, results = {}, []
    for index, item in enumerate(request.items):
        contract = _derive_batch_item_contract(
            batch, index, ledger_head_hash="1" * 64, campaign_history_hash="2" * 64
        )
        result, risk = execution._execute_verified_kernel(
            session=session, certificate=certificate, contract=contract, artifact=artifact
        )
        if results:
            for section in ("daily", "holdings", "orders", "trades", "corporate_actions"):
                before = results[0].ledger_payload[section]
                after = [
                    row
                    for row in result.ledger_payload[section]
                    if row["date"][:10] <= "2024-01-03"
                ]
                assert before == after, section
                differences = [
                    (n, k, repr(v), repr(after[n][k]))
                    for n, row in enumerate(before)
                    for k, v in row.items()
                    if repr(v) != repr(after[n][k])
                ]
                assert execution_contract_hash(before) == execution_contract_hash(after), (
                    section,
                    differences,
                )
        check_continuous_prefix(item, result.ledger_payload, prior)
        assert risk.to_dict()["ledger_hash"] == result.ledger_hash
        results.append(result)
    training, validation = results
    assert training.ledger_payload["daily"][-1]["position_value"] > 0
    assert account_prefix_hash(training.ledger_payload, "2024-01-03") == account_prefix_hash(
        validation.ledger_payload, "2024-01-03"
    )
    base, scored = scored_account(
        validation.ledger_payload, request.items[1].execution, certificate
    )
    assert len(scored) == 1 and len(validation.ledger_payload["daily"]) == 3
    assert base == training.ledger_payload["daily"][-1]["nav"]
    stats = _ledger_statistics(validation, request.items[1].execution, certificate)
    assert stats["nav_changes"] == 1
    assert stats["total_return_after_costs"] == scored[-1]["nav"] / base - 1
    assert validation.ledger_payload["daily"][-1]["total_position_shares"] > 0
    if corporate_action:
        assert validation.ledger_payload["corporate_actions"]
        assert any(
            row["date"][:10] == "2024-01-04"
            for row in validation.ledger_payload["corporate_actions"]
        )
    bad = deepcopy(validation.ledger_payload)
    bad["daily"][0]["nav"] += 1
    with pytest.raises(RunBlockedError, match="prefix differs"):
        check_continuous_prefix(
            request.items[1],
            bad,
            {request.items[0].candidate_id: ("2024-01-03", training.ledger_payload)},
        )
