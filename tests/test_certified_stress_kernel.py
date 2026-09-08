"""Signed stress profiles exercise the actual sealed synthetic source and OS kernel."""

from dataclasses import replace

from src.research_protocol import execution
from src.research_protocol.batch_execution_contract import (
    BatchExecutionItem,
    ResearchBatchExecutionRequest,
    _derive_batch_item_contract,
    sign_research_batch_execution_request,
    verify_signed_research_batch_execution_request,
)
from src.research_protocol.execution_contract import execution_contract_hash
from src.research_protocol.stress_batch import stress_profiles
from tests.test_campaign_m7_evidence import _policy
from tests.test_certified_continuous_account import _continuous
from tests.test_certified_execution_kernel import MAC, _kernel_inputs
from tests.test_research_batch_execution_contract import batch_request


@MAC
def test_actual_strict_kernel_reproduces_baseline_and_executes_every_fixed_stress(
    tmp_path, monkeypatch
):
    session, certificate, original, artifact, bindings, key = _kernel_inputs(
        tmp_path, form="class", corporate_action=True, include_verification_bindings=True
    )
    base = original.request
    cap = base.cost_config["volume_participation"]
    policy = replace(
        _policy(),
        capacity_aums=(base.init_cash, base.init_cash * 2),
        participation_rates=(cap, cap / 2),
        pbo_blocks=4,
    )
    identity = {
        **base.campaign_identity,
        "analysis_policy_hash": execution_contract_hash(policy.to_dict()),
    }
    bindings = {**bindings, "expected_campaign_identity": identity}
    source = _continuous(
        batch_request(
            replace(base, campaign_identity=identity),
            artifact,
            train={"start": "2024-01-02", "end": "2024-01-02"},
            validation={"start": "2024-01-03", "end": "2024-01-04"},
            engine_hash=execution_contract_hash(execution.execution_engine_identity()),
        )
    )
    plan = {
        "schema_version": "quantfactory.m7-stress-plan.v1",
        "source_batch_request_hash": source.request_hash,
        "selected_candidate_id": source.items[1].candidate_id,
        "source_items": [source.items[1].to_dict()],
        "policy": policy.to_dict(),
    }
    items = []
    for index, (scenario_id, item, profile) in enumerate(stress_profiles(plan)):
        request = replace(
            item.execution,
            init_cash=profile["init_cash"],
            cost_config=profile["cost_config"],
            attempt_number=2 + index,
            nonce=execution_contract_hash(
                {
                    "batch_id": "strict-stress",
                    "scenario_id": scenario_id,
                    "anchor_nonce": source.request_hash,
                }
            ),
        )
        items.append(
            BatchExecutionItem(item.candidate_id, scenario_id, "stress", item.artifact, request)
        )
    stress = ResearchBatchExecutionRequest(
        "strict-stress",
        tuple(items),
        len(items),
        source.evaluation_policy,
        source.execution_engine_identity_hash,
        plan,
    )
    source_contract, stress_contract = [
        verify_signed_research_batch_execution_request(
            sign_research_batch_execution_request(request, key_id="test-owner", private_key=key),
            **bindings,
        )
        for request in (source, stress)
    ]
    assert not stress_contract.production_eligible
    monkeypatch.setattr(execution, "assert_execution_session_scope", lambda value: None)

    def run(parent, index):
        contract = _derive_batch_item_contract(
            parent, index, ledger_head_hash="1" * 64, campaign_history_hash="2" * 64
        )
        result, risk = execution._execute_verified_kernel(
            session=session, certificate=certificate, contract=contract, artifact=artifact
        )
        assert risk.to_dict()["ledger_hash"] == result.ledger_hash
        assert result.trades
        return result

    original_result = run(source_contract, 1)
    results = [run(stress_contract, index) for index in range(6)]
    assert results[0].ledger_hash == original_result.ledger_hash
    assert results[1].ledger_hash != results[0].ledger_hash
    assert results[1].total_return < results[0].total_return
    assert results[-1].init_cash == base.init_cash * 2
