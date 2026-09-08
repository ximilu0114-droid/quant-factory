"""Real owner/data grants and durable accounting with explicitly fake source/kernel.

These controller tests do not manufacture production evidence: the inherited
fixture substitutes only one invented source object and the kernel in pytest.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace

import pytest

from src.backtest.runner import hash_backtest_ledger_payload
from src.experiments import CampaignError, ExperimentRegistry, ExperimentStatus
from src.research_protocol import RunBlockedError, execution
from src.research_protocol.batch_execution import (
    _BatchEvidenceStore,
    _rank_candidates,
    run_certified_batch,
)
from src.research_protocol.batch_execution_contract import sign_research_batch_execution_request
from src.research_protocol.execution_contract import execution_contract_hash
from tests.test_certified_execution_controller import controller  # noqa: F401
from tests.test_research_batch_execution_contract import batch_request, evaluation_policy
from tests.test_strategy_artifact_adapter import _artifact


@pytest.fixture
def batch_controller(controller, monkeypatch, tmp_path):  # noqa: F811
    base = controller.kwargs["signed_execution_request"].request
    request = batch_request(
        base,
        controller.kwargs["artifact"],
        train={"start": "2026-08-01", "end": "2026-08-02"},
        validation={"start": "2026-08-03", "end": "2026-08-03"},
        engine_hash=execution_contract_hash(execution.execution_engine_identity()),
    )
    signed = sign_research_batch_execution_request(
        request, key_id="owner", private_key=controller.key
    )
    kwargs = {
        key: value
        for key, value in controller.kwargs.items()
        if key not in {"signed_execution_request", "artifact"}
    }
    kwargs["signed_batch_request"] = signed
    kwargs["evidence_directory"] = tmp_path / "batch-evidence"
    calls = []

    def fake_kernel(**values):
        contract = values["contract"]
        index = contract.to_dict()["catalogue_index"]
        active = controller.registry.campaign_snapshot(controller.revision.campaign.campaign_id)
        assert active.trial_count == index + 1
        assert active.claims[-1].terminal_events == ()
        assert active.claims[-1].stage == f"certified_batch.{request.items[index].stage}"
        execution.assert_execution_session_scope(values["session"])
        calls.append(index)
        req = contract.request
        days = sorted(
            day
            for day in kwargs["certificate"].to_dict()["scope"]["session_cutoffs"]
            if req.score_window["start"] <= day <= req.score_window["end"]
        )
        ledger = {
            "init_cash": req.init_cash,
            "daily": [
                {"date": day, "nav": req.init_cash * (1 + 0.01 * (index + 1))} for day in days
            ],
            "trades": [{"synthetic": True}],
        }
        return SimpleNamespace(
            ledger_payload=ledger, ledger_hash=hash_backtest_ledger_payload(ledger)
        ), SimpleNamespace(to_dict=lambda: {"synthetic_kernel_only": True})

    monkeypatch.setattr(execution, "_execute_verified_kernel", fake_kernel)
    return SimpleNamespace(base=controller, kwargs=kwargs, calls=calls, kernel=fake_kernel)


def test_batch_claims_each_real_kernel_entry_once_and_retains_full_evidence(batch_controller):
    case = batch_controller
    envelope = run_certified_batch(**case.kwargs)
    assert case.calls == [0, 1]
    directory = case.kwargs["evidence_directory"]
    assert (
        json.loads((directory / "manifest.json").read_text())["manifest_hash"]
        == envelope["manifest"]["manifest_hash"]
    )
    snapshot = case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id)
    assert snapshot.trial_count == 2
    assert all(
        claim.terminal_events[0].status is ExperimentStatus.SUCCESS for claim in snapshot.claims
    )
    manifest = envelope["manifest"]
    assert manifest["execution_count"] == 2
    assert manifest["selected_dev_candidate_id"] == "candidate-a"
    assert manifest["research_ready"] is manifest["promotion_allowed"] is False
    assert manifest["manifest_hash"] == execution_contract_hash(
        {key: value for key, value in manifest.items() if key != "manifest_hash"}
    )
    assert manifest["final_campaign_history_hash"] == snapshot.history_hash
    assert manifest["ranking"][0]["mean_validation_total_return_after_costs"] == pytest.approx(0.02)
    for index, item in enumerate(envelope["items"]):
        assert item["catalogue_index"] == index
        assert item["ledger_hash"] == hash_backtest_ledger_payload(item["ledger"])
        assert item["terminal_event_hash"] == snapshot.claims[index].terminal_events[0].event_hash
        assert (
            item["execution_contract"]["batch_contract_hash"]
            == manifest["batch_contract"]["contract_hash"]
        )
        persisted = json.loads((directory / f"item-{index:04d}.json").read_text())
        assert hash_backtest_ledger_payload(persisted["ledger"]) == item["ledger_hash"]
        assert (
            json.loads((directory / f"item-{index:04d}-terminal.json").read_text())["status"]
            == "success"
        )
    with pytest.raises(RunBlockedError, match="DEV_DATA_ONLY"):
        execution.assert_execution_session_scope(case.kwargs["session"])
    with pytest.raises(RunBlockedError, match="mismatch"):
        run_certified_batch(**case.kwargs)
    assert case.calls == [0, 1]


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_failed_or_cancelled_kernel_keeps_permanent_claim_and_stops_batch(
    batch_controller, monkeypatch, failure
):
    case = batch_controller

    def failed(**_kwargs):
        raise failure("do not persist generated sensitive exception contents")

    monkeypatch.setattr(execution, "_execute_verified_kernel", failed)
    with pytest.raises(failure):
        run_certified_batch(**case.kwargs)
    snapshot = case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id)
    assert snapshot.trial_count == 1
    terminal = snapshot.claims[0].terminal_events[0]
    assert terminal.status is ExperimentStatus.ERROR
    assert terminal.payload["error_type"] == failure.__name__
    assert "sensitive" not in str(terminal.payload)
    with pytest.raises(RunBlockedError, match="mismatch"):
        run_certified_batch(**case.kwargs)


def test_batch_cannot_expand_signed_global_budget(batch_controller):
    case = batch_controller
    signed = case.kwargs["signed_batch_request"]
    artifact = _artifact("expr", "$close * 2", lookback=1, rebalance=1, selection_count=1)
    extra = tuple(
        replace(
            item,
            candidate_id="candidate-b",
            artifact=artifact.to_dict(),
            execution=replace(
                item.execution,
                artifact_hash=artifact.artifact_hash,
                attempt_number=index + 2,
                nonce=f"candidate-b-{index}",
            ),
        )
        for index, item in enumerate(signed.request.items)
    )
    request = replace(signed.request, items=signed.request.items + extra, total_execution_budget=4)
    signed = sign_research_batch_execution_request(
        request, key_id="owner", private_key=case.base.key
    )
    with pytest.raises(RunBlockedError, match="remaining campaign budget"):
        run_certified_batch(**{**case.kwargs, "signed_batch_request": signed})
    assert not case.calls
    assert (
        case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id).trial_count
        == 0
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("actor", "different-owner"),
        ("certificate_hash", "9" * 64),
        ("snapshot_id", "another-snapshot"),
        ("data_approval_request_hash", "8" * 64),
    ],
)
def test_bad_data_grant_identity_never_consumes_budget(batch_controller, field, value):
    case = batch_controller
    original = case.kwargs["signed_batch_request"].request
    items = tuple(
        replace(item, execution=replace(item.execution, **{field: value}))
        for item in original.items
    )
    signed = sign_research_batch_execution_request(
        replace(original, items=items), key_id="owner", private_key=case.base.key
    )
    with pytest.raises(RunBlockedError, match="data authorization"):
        run_certified_batch(**{**case.kwargs, "signed_batch_request": signed})
    assert not case.calls
    assert (
        case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id).trial_count
        == 0
    )


def test_synthetic_source_never_grants_production_batch_authority(batch_controller):
    case = batch_controller
    case.kwargs["certificate"].evidence_class = "SYNTHETIC_TEST_ONLY"
    with pytest.raises(RunBlockedError, match="synthetic"):
        run_certified_batch(**case.kwargs)
    assert not case.calls


def test_unapproved_engine_change_blocks_before_claim(batch_controller):
    case = batch_controller
    changed = replace(
        case.kwargs["signed_batch_request"].request, execution_engine_identity_hash="4" * 64
    )
    signed = sign_research_batch_execution_request(
        changed, key_id="owner", private_key=case.base.key
    )
    with pytest.raises(RunBlockedError, match="engine differs"):
        run_certified_batch(**{**case.kwargs, "signed_batch_request": signed})
    assert not case.calls


def test_modified_result_ledger_cannot_produce_a_success_report(batch_controller, monkeypatch):
    case = batch_controller

    def tampered(**kwargs):
        result, risk = case.kernel(**kwargs)
        result.ledger_payload["daily"][-1]["nav"] *= 10
        return result, risk

    monkeypatch.setattr(execution, "_execute_verified_kernel", tampered)
    with pytest.raises(RunBlockedError, match="ledger hash mismatch"):
        run_certified_batch(**case.kwargs)
    snapshot = case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id)
    assert snapshot.trial_count == 1
    assert snapshot.claims[0].terminal_events[0].status is ExperimentStatus.ERROR
    assert case.calls == [0]


def test_concurrent_annotation_is_not_absorbed_into_next_item_head(batch_controller, monkeypatch):
    case = batch_controller

    def annotated(**kwargs):
        result = case.kernel(**kwargs)
        case.base.registry.record_attempt(
            context=case.base.context,
            family_id=case.base.family.family_id,
            attempt_number=0,
            stage="control.annotation",
            status="success",
            payload={"external": True},
        )
        return result

    monkeypatch.setattr(execution, "_execute_verified_kernel", annotated)
    with pytest.raises(RunBlockedError, match="outside its own"):
        run_certified_batch(**case.kwargs)
    assert case.calls == [0]
    snapshot = case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id)
    assert snapshot.trial_count == 1
    assert len(snapshot.claims[0].terminal_events) == 1


def test_two_competing_controllers_cannot_claim_the_same_initial_head(
    batch_controller, monkeypatch
):
    case = batch_controller
    barrier = Barrier(2)
    original = ExperimentRegistry.claim_attempt

    def claim(registry, **kwargs):
        if kwargs["attempt_number"] == 0:
            barrier.wait(timeout=10)
        return original(registry, **kwargs)

    monkeypatch.setattr(ExperimentRegistry, "claim_attempt", claim)

    def attempt(index):
        try:
            return run_certified_batch(
                **{
                    **case.kwargs,
                    "evidence_directory": case.kwargs["evidence_directory"].with_name(
                        f"racing-batch-{index}"
                    ),
                }
            )
        except CampaignError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, range(2)))
    assert sum(isinstance(result, CampaignError) for result in results) == 1
    assert case.calls == [0, 1]
    assert (
        case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id).trial_count
        == 2
    )


def test_ranking_uses_return_first_drawdown_gate_and_declared_daily_win_denominator():
    def row(candidate, net, wins, days, drawdown, fills=2):
        return {
            "candidate_id": candidate,
            "stage": "validation",
            "statistics": {
                "total_return_after_costs": net,
                "positive_nav_changes": wins,
                "nav_changes": days,
                "max_drawdown": drawdown,
                "filled_trade_count": fills,
            },
        }

    ranked = _rank_candidates(
        [
            row("high-win", 0.1, 9, 10, 0.1),
            row("high-net", 0.2, 5, 10, 0.1),
            row("unsafe", 1.0, 10, 10, 0.21),
            row("cash", 0.0, 0, 10, 0, 0),
        ],
        evaluation_policy(),
    )
    assert [row["candidate_id"] for row in ranked] == ["high-net", "high-win", "unsafe", "cash"]
    assert ranked[0]["validation_daily_win_rate"] == 0.5
    assert ranked[2]["blockers"] == ["validation_drawdown_cap_breached"]
    assert ranked[3]["blockers"] == ["no_validation_fills"]


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_later_failure_retains_earlier_successful_ledger(batch_controller, monkeypatch, failure):
    case = batch_controller

    def later_failed(**kwargs):
        if kwargs["contract"].to_dict()["catalogue_index"] == 1:
            raise failure("synthetic interruption")
        return case.kernel(**kwargs)

    monkeypatch.setattr(execution, "_execute_verified_kernel", later_failed)
    with pytest.raises(failure):
        run_certified_batch(**case.kwargs)
    directory = case.kwargs["evidence_directory"]
    persisted = json.loads((directory / "item-0000.json").read_text())
    assert hash_backtest_ledger_payload(persisted["ledger"]) == persisted["report"]["ledger_hash"]
    assert json.loads((directory / "item-0000-terminal.json").read_text())["status"] == "success"
    assert (
        json.loads((directory / "item-0001-error.json").read_text())["error_type"]
        == failure.__name__
    )
    assert not (directory / "manifest.json").exists()
    snapshot = case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id)
    assert snapshot.trial_count == 2
    assert [claim.terminal_events[0].status for claim in snapshot.claims] == [
        ExperimentStatus.SUCCESS,
        ExperimentStatus.ERROR,
    ]


def test_evidence_write_failure_records_error_instead_of_success(batch_controller, monkeypatch):
    case = batch_controller
    original = _BatchEvidenceStore.write

    def disk_full(store, name, value):
        if name == "item-0000.json":
            raise OSError("synthetic disk full")
        return original(store, name, value)

    monkeypatch.setattr(_BatchEvidenceStore, "write", disk_full)
    with pytest.raises(OSError, match="disk full"):
        run_certified_batch(**case.kwargs)
    snapshot = case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id)
    assert snapshot.trial_count == 1
    assert snapshot.claims[0].terminal_events[0].status is ExperimentStatus.ERROR
    assert not (case.kwargs["evidence_directory"] / "manifest.json").exists()


def test_receipt_write_failure_retains_durable_ledger_and_authoritative_terminal(
    batch_controller, monkeypatch
):
    case = batch_controller
    original = _BatchEvidenceStore.write

    def disk_full(store, name, value):
        if name == "item-0000-terminal.json":
            raise OSError("synthetic receipt volume failure")
        return original(store, name, value)

    monkeypatch.setattr(_BatchEvidenceStore, "write", disk_full)
    with pytest.raises(OSError, match="receipt volume"):
        run_certified_batch(**case.kwargs)
    directory = case.kwargs["evidence_directory"]
    persisted = json.loads((directory / "item-0000.json").read_text())
    snapshot = case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id)
    assert snapshot.trial_count == 1
    terminal = snapshot.claims[0].terminal_events[0]
    assert terminal.status is ExperimentStatus.SUCCESS
    assert terminal.payload["ledger_hash"] == hash_backtest_ledger_payload(persisted["ledger"])
    assert not (directory / "manifest.json").exists()


def test_evidence_directory_is_create_only_before_any_claim(batch_controller):
    case = batch_controller
    case.kwargs["evidence_directory"].mkdir()
    sentinel = case.kwargs["evidence_directory"] / "existing.json"
    sentinel.write_text("unchanged")
    with pytest.raises(FileExistsError):
        run_certified_batch(**case.kwargs)
    assert sentinel.read_text() == "unchanged"
    assert (
        case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id).trial_count
        == 0
    )


def test_evidence_store_rejects_symlink_overwrite_and_directory_replacement(tmp_path):
    directory = tmp_path / "evidence"
    store = _BatchEvidenceStore(directory)
    store.write("item.json", {"first": True})
    with pytest.raises(FileExistsError):
        store.write("item.json", {"replace": True})
    assert json.loads((directory / "item.json").read_text()) == {"first": True}
    target = tmp_path / "outside.json"
    target.write_text("unchanged")
    (directory / "linked.json.incomplete").symlink_to(target)
    with pytest.raises(FileExistsError):
        store.write("linked.json", {"replace": True})
    assert target.read_text() == "unchanged"
    directory.rename(tmp_path / "moved-evidence")
    directory.mkdir()
    with pytest.raises(RunBlockedError, match="replaced"):
        store.write("new.json", {"unexpected": True})


def test_evidence_store_fsyncs_every_created_directory_parent(tmp_path, monkeypatch):
    synchronized = []
    original = os.fsync

    def observed(descriptor):
        info = os.fstat(descriptor)
        synchronized.append((info.st_dev, info.st_ino))
        original(descriptor)

    monkeypatch.setattr(os, "fsync", observed)
    _BatchEvidenceStore(tmp_path / "first" / "second" / "evidence")
    expected = [tmp_path, tmp_path / "first", tmp_path / "first" / "second"]
    assert synchronized == [(path.stat().st_dev, path.stat().st_ino) for path in expected]


def test_error_evidence_preserves_bounded_reason_and_redacts_known_secret(
    batch_controller, monkeypatch
):
    case = batch_controller
    secret = "synthetic-minimax-secret-for-error-test"
    monkeypatch.setenv("MINIMAX_API_KEY", secret)

    def failed(**_kwargs):
        raise RuntimeError(f"source revision missing; credential={secret}; " + "诊断" * 5000)

    monkeypatch.setattr(execution, "_execute_verified_kernel", failed)
    with pytest.raises(RuntimeError, match="source revision missing"):
        run_certified_batch(**case.kwargs)
    value = json.loads((case.kwargs["evidence_directory"] / "item-0000-error.json").read_text())
    assert "source revision missing" in value["reason"]
    assert "<redacted>" in value["reason"]
    assert secret not in value["reason"]
    assert len(value["reason"].encode("utf-8")) <= 4096
    snapshot = case.base.registry.campaign_snapshot(case.base.revision.campaign.campaign_id)
    assert snapshot.claims[0].terminal_events[0].status is ExperimentStatus.ERROR
    assert "reason" not in snapshot.claims[0].terminal_events[0].payload
