"""Real source verification and sealed kernel for signed synthetic batch items.

Synthetic evidence cannot obtain production data authority. As in the existing
single-kernel integration, only the private scope assertion is substituted here;
source facts, signature, publication, strict OS worker, fills and risk are real.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.research_protocol import execution
from src.research_protocol.batch_execution import _ledger_statistics, _rank_candidates
from src.research_protocol.batch_execution_contract import (
    _derive_batch_item_contract,
    assert_verified_batch_item_execution_contract,
    sign_research_batch_execution_request,
    verify_signed_research_batch_execution_request,
)
from src.research_protocol.execution_contract import execution_contract_hash
from tests.test_certified_execution_kernel import MAC, _kernel_inputs
from tests.test_research_batch_execution_contract import batch_request


@MAC
@pytest.mark.parametrize("form", ["func", "class"])
def test_real_strict_kernel_consumes_each_exact_signed_synthetic_window(
    tmp_path, monkeypatch, form
):
    session, certificate, original, artifact, bindings, key = _kernel_inputs(
        tmp_path,
        form=form,
        corporate_action=False,
        include_verification_bindings=True,
    )
    request = batch_request(
        original.request,
        artifact,
        train={"start": "2024-01-02", "end": "2024-01-02"},
        validation={"start": "2024-01-03", "end": "2024-01-04"},
        engine_hash=execution_contract_hash(execution.execution_engine_identity()),
    )
    training, validation = request.items
    validation = replace(
        validation,
        execution=replace(validation.execution, warmup_window=training.execution.score_window),
    )
    request = replace(request, items=(training, validation))
    signed = sign_research_batch_execution_request(request, key_id="test-owner", private_key=key)
    batch = verify_signed_research_batch_execution_request(signed, **bindings)
    assert batch.evidence_class == "SYNTHETIC_TEST_ONLY"
    assert batch.production_eligible is False
    seen = []

    def synthetic_scope_only(value):
        assert value is session
        seen.append(value)

    monkeypatch.setattr(execution, "assert_execution_session_scope", synthetic_scope_only)
    reports = []
    for index, item in enumerate(batch.request.items):
        contract = _derive_batch_item_contract(
            batch, index, ledger_head_hash="1" * 64, campaign_history_hash="2" * 64
        )
        assert_verified_batch_item_execution_contract(contract)
        assert contract.production_eligible is False
        result, risk = execution._execute_verified_kernel(
            session=session, certificate=certificate, contract=contract, artifact=artifact
        )
        assert risk.to_dict()["ledger_hash"] == result.ledger_hash
        reports.append(
            {
                "candidate_id": item.candidate_id,
                "stage": item.stage,
                "statistics": _ledger_statistics(result, contract.request, certificate),
            }
        )
    assert seen
    assert reports[0]["statistics"]["filled_trade_count"] == 0
    assert reports[1]["statistics"]["filled_trade_count"] > 0
    ranked = _rank_candidates(reports, request.evaluation_policy)
    assert ranked[0]["candidate_id"] == "candidate-a"
    # Prices are flat. Fees make the actual executable strategy lose money;
    # the platform preserves this instead of adjusting assumptions to win.
    assert ranked[0]["mean_validation_total_return_after_costs"] < 0
