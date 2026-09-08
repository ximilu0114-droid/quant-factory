"""Completed evidence reconciliation; controller source/kernel substitution is explicit.

The inherited source fixture remains invented. Here the kernel produces a complete
flat cash ledger so the adapter can independently check accounting and all signed
claims without granting production authority or executing any strategy itself.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from src.backtest.runner import A_SHARE_EQUITY_T1_MODEL_ID, hash_backtest_ledger_payload
from src.research_protocol import RunBlockedError, execution
from src.research_protocol.batch_evidence import (
    VerifiedBatchEvidence,
    assert_verified_batch_evidence,
    verify_certified_batch_evidence,
)
from src.research_protocol.batch_execution import run_certified_batch
from src.research_protocol.batch_execution_contract import sign_research_batch_execution_request
from src.research_protocol.execution_contract import execution_contract_hash
from tests.test_certified_batch_execution import batch_controller  # noqa: F401
from tests.test_certified_execution_controller import controller  # noqa: F401


@pytest.fixture
def completed(batch_controller, monkeypatch):  # noqa: F811
    case = batch_controller

    def complete_cash_kernel(**kwargs):
        request = kwargs["contract"].request
        replay = request.account_replay_window or request.score_window
        cash = request.init_cash
        days = [
            day
            for day in sorted(case.kwargs["certificate"].to_dict()["scope"]["session_cutoffs"])
            if replay["start"] <= day <= replay["end"]
        ]
        ledger = {
            "schema_version": 3,
            "init_cash": cash,
            "start_date": replay["start"],
            "end_date": replay["end"],
            "cost_config": dict(request.cost_config),
            "corporate_action_mode": "explicit",
            "corporate_action_schedule_hash": request.corporate_action_schedule_hash,
            "use_adjusted_signal_prices": request.signal_price == "adjusted",
            "settlement_model": A_SHARE_EQUITY_T1_MODEL_ID,
            "daily": [
                {
                    "date": day,
                    "nav": cash,
                    "cash": cash,
                    "position_value": 0.0,
                    "corporate_action_receivable": 0.0,
                    "other_assets": 0.0,
                    "liabilities": 0.0,
                    "accounting_invariant_passed": True,
                    "settlement_invariant_passed": True,
                    "accounting_expected_nav": cash,
                    "accounting_tolerance": 16 * math.ulp(cash),
                    "accounting_residual": 0.0,
                    "total_position_shares": 0.0,
                    "sellable_shares": 0.0,
                    "frozen_shares": 0.0,
                }
                for day in days
            ],
            "holdings": [],
            "trades": [],
            "orders": [],
            "corporate_actions": [],
        }
        if hasattr(case, "ledger_transform"):
            case.ledger_transform(request, ledger)
        digest = hash_backtest_ledger_payload(ledger)
        risk = {
            "schema_version": "quantfactory.research-risk-measurements.v1",
            "ledger_hash": digest,
            "measurement_contract_hash": execution_contract_hash(request.risk_measurement_contract),
            "policy_hash": execution_contract_hash(request.risk_policy),
            "daily": [],
            "annual": {},
            "liquidity": [],
            "participation": [],
        }
        if hasattr(case, "risk_calculator"):
            risk = case.risk_calculator(request, ledger)
        return SimpleNamespace(ledger_payload=ledger, ledger_hash=digest), SimpleNamespace(
            to_dict=lambda: risk
        )

    monkeypatch.setattr(execution, "_execute_verified_kernel", complete_cash_kernel)
    envelope = run_certified_batch(**case.kwargs)
    arguments = {
        name: case.kwargs[name]
        for name in (
            "evidence_directory",
            "registry",
            "approval_trust_policy",
            "certificate",
            "protocol",
        )
    }
    case.verification = arguments
    case.envelope = envelope
    case.complete_kernel = complete_cash_kernel
    return case


def _read(case, name):
    return json.loads((case.kwargs["evidence_directory"] / name).read_text())


def _write(case, name, value):
    (case.kwargs["evidence_directory"] / name).write_text(json.dumps(value))


def _rehash(value, name):
    value[name] = execution_contract_hash({key: item for key, item in value.items() if key != name})


def test_adapter_rebuilds_all_real_claims_and_metrics_without_executing(completed, monkeypatch):
    case = completed
    before = case.base.registry.verified_snapshot()

    def forbidden(**_kwargs):
        raise AssertionError("read-only verification must never execute a strategy")

    monkeypatch.setattr(execution, "_execute_verified_kernel", forbidden)
    receipt = verify_certified_batch_evidence(**case.verification)
    assert_verified_batch_evidence(receipt)
    result = receipt.to_dict()
    assert result["execution_count"] == 2
    assert result["strategy_candidate_count"] == 1
    assert result["current_campaign_trial_count"] == 2
    assert [item["stage"] for item in result["execution_claims"]] == ["train", "validation"]
    assert result["executable"] is result["promotion_allowed"] is result["research_ready"] is False
    assert result["market_risk_recomputed"] is False
    assert result["ranking"][0]["blockers"] == ["no_validation_fills"]
    assert case.base.registry.verified_snapshot() == before
    assert not hasattr(receipt, "request")


@pytest.mark.parametrize(
    "field,value",
    [
        ("ranking", []),
        ("execution_count", 1),
        ("campaign_total_trial_count", 1),
        ("selected_dev_candidate_id", "invented-winner"),
        ("final_campaign_history_hash", "9" * 64),
        ("initial_ledger_head_hash", "8" * 64),
        ("promotion_allowed", True),
    ],
)
def test_manifest_rehash_cannot_change_ranking_counts_or_history(completed, field, value):
    manifest = _read(completed, "manifest.json")
    manifest[field] = value
    _rehash(manifest, "manifest_hash")
    _write(completed, "manifest.json", manifest)
    with pytest.raises(RunBlockedError, match="manifest|counts|ranking|prefix"):
        verify_certified_batch_evidence(**completed.verification)


@pytest.mark.parametrize(
    "change", ["cash", "hash", "statistics", "parameters", "completion", "receipt", "missing"]
)
def test_item_tampering_or_omission_cannot_be_hidden_by_self_hashes(completed, change):
    filename = "item-0000.json"
    payload = _read(completed, filename)
    if change == "missing":
        (completed.kwargs["evidence_directory"] / filename).unlink()
    elif change == "receipt":
        filename = "item-0000-terminal.json"
        payload = _read(completed, filename)
        payload["terminal_event_hash"] = "1" * 64
        _write(completed, filename, payload)
    else:
        if change == "cash":
            payload["ledger"]["daily"][0]["cash"] = 1.0
            payload["report"]["ledger_hash"] = hash_backtest_ledger_payload(payload["ledger"])
        elif change == "hash":
            payload["report"]["ledger_hash"] = "2" * 64
        elif change == "statistics":
            payload["report"]["statistics"]["total_return_after_costs"] = 100.0
        elif change == "parameters":
            payload["report"]["parameters_hash"] = "3" * 64
        elif change == "completion":
            payload["completion_authority"] = "OWNER_SAYS_SUCCESS"
        _rehash(payload["report"], "report_hash")
        _write(completed, filename, payload)
    with pytest.raises((RunBlockedError, ValueError, OSError)):
        verify_certified_batch_evidence(**completed.verification)


def test_owner_signature_covers_altered_batch_catalogue(completed):
    manifest = _read(completed, "manifest.json")
    declaration = _read(completed, "batch-request.json")
    batch = manifest["batch_contract"]
    batch["signed_request"]["request"]["evaluation_policy"]["max_drawdown_cap"] = 0.8
    _rehash(batch["signed_request"]["request"], "request_hash")
    # request_hash belongs in its envelope, not in the request schema.
    batch["signed_request"]["request"].pop("request_hash")
    batch["signed_request"]["request_hash"] = execution_contract_hash(
        batch["signed_request"]["request"]
    )
    _rehash(batch, "contract_hash")
    declaration["batch_contract"] = batch
    _rehash(manifest, "manifest_hash")
    _write(completed, "batch-request.json", declaration)
    _write(completed, "manifest.json", manifest)
    with pytest.raises(RunBlockedError, match="signature"):
        verify_certified_batch_evidence(**completed.verification)


@pytest.mark.parametrize("event_type", ["source_factor_revision", "dev_suspended_ex_date_mark"])
def test_production_evidence_explicitly_rejects_dev_action_records(completed, event_type):
    assert completed.verification["certificate"].evidence_class == "PRODUCTION"
    filename = "item-0000.json"
    payload = _read(completed, filename)
    payload["ledger"]["corporate_actions"].append({"event_type": event_type})
    digest = hash_backtest_ledger_payload(payload["ledger"])
    payload["report"]["ledger_hash"] = digest
    payload["report"]["risk_measurement"]["ledger_hash"] = digest
    _rehash(payload["report"], "report_hash")
    _write(completed, filename, payload)
    with pytest.raises(RunBlockedError, match="DEV.*production"):
        verify_certified_batch_evidence(**completed.verification)


def test_later_campaign_history_is_visible_and_never_subtracted(completed):
    case = completed
    case.base.registry.claim_attempt(
        context=case.base.context,
        family_id=case.base.family.family_id,
        attempt_number=90,
        stage="later-independent-attempt",
    )
    result = verify_certified_batch_evidence(**case.verification).to_dict()
    assert result["later_campaign_history_present"] is True
    assert result["execution_count"] == 2
    assert result["current_campaign_trial_count"] == 3
    assert result["promotion_allowed"] is False


def test_arbitrary_in_memory_registry_cannot_authenticate_files(completed):
    with pytest.raises(RunBlockedError, match="real authority"):
        verify_certified_batch_evidence(**{**completed.verification, "registry": SimpleNamespace()})


def test_evidence_capability_is_immutable_and_cannot_be_deserialized(completed):
    with pytest.raises(TypeError):
        VerifiedBatchEvidence()
    receipt = verify_certified_batch_evidence(**completed.verification)
    with pytest.raises(RunBlockedError, match="required"):
        assert_verified_batch_evidence(receipt.to_dict())
    object.__setattr__(receipt, "evidence_hash", "7" * 64)
    with pytest.raises(RunBlockedError, match="tampered"):
        assert_verified_batch_evidence(receipt)


def test_evidence_reader_rejects_symlink_and_duplicate_json(completed, tmp_path):
    original = completed.kwargs["evidence_directory"] / "item-0000.json"
    target = tmp_path / "moved.json"
    original.rename(target)
    original.symlink_to(target)
    with pytest.raises(OSError):
        verify_certified_batch_evidence(**completed.verification)
    original.unlink()
    original.write_text('{"report":{},"report":{}}')
    with pytest.raises(RunBlockedError, match="duplicate"):
        verify_certified_batch_evidence(**completed.verification)


def test_historical_verification_does_not_require_approval_to_remain_unexpired_today(
    completed, monkeypatch
):
    from src.research_protocol import batch_evidence

    expiry = datetime.fromisoformat(
        completed.kwargs["signed_batch_request"].request.items[0].execution.expires_at
    )

    class FutureDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return (expiry + timedelta(days=1)).astimezone(tz or UTC)

    monkeypatch.setattr(batch_evidence, "datetime", FutureDatetime)
    assert FutureDatetime.now(UTC) > expiry
    verified = verify_certified_batch_evidence(**completed.verification)
    assert verified.to_dict()["executable"] is False


def test_real_claim_after_signed_expiry_cannot_be_relabelled_as_approved(completed):
    original = completed.kwargs["signed_batch_request"]
    items = tuple(
        replace(item, execution=replace(item.execution, expires_at="2000-01-01T00:00:00+00:00"))
        for item in original.request.items
    )
    expired = sign_research_batch_execution_request(
        replace(original.request, items=items),
        key_id=original.key_id,
        private_key=completed.base.key,
    )
    manifest = _read(completed, "manifest.json")
    declaration = _read(completed, "batch-request.json")
    manifest["batch_contract"]["signed_request"] = expired.to_dict()
    _rehash(manifest["batch_contract"], "contract_hash")
    _rehash(manifest, "manifest_hash")
    declaration["batch_contract"] = manifest["batch_contract"]
    _write(completed, "batch-request.json", declaration)
    _write(completed, "manifest.json", manifest)
    with pytest.raises(RunBlockedError, match="chronology|expiry"):
        verify_certified_batch_evidence(**completed.verification)


def test_file_mutation_during_recheck_is_rejected(completed, monkeypatch):
    from src.research_protocol.batch_evidence import _EvidenceReader

    original = _EvidenceReader.read
    reads = []

    def concurrent_change(reader, name):
        if name == "item-0000.json" and name in reads:
            path = completed.kwargs["evidence_directory"] / name
            path.write_text(path.read_text() + " ")
        reads.append(name)
        return original(reader, name)

    monkeypatch.setattr(_EvidenceReader, "read", concurrent_change)
    with pytest.raises(RunBlockedError, match="changed during verification"):
        verify_certified_batch_evidence(**completed.verification)
