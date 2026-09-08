"""Authenticated synthetic batch plumbing; no production certification is asserted."""

from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from src.anti_overfit.certified_batch import (
    _collect,
    _validation_returns,
    evaluate_certified_batch_campaign,
)
from src.experiments.campaign_evidence import CampaignEvidenceError, canonical_hash
from src.research_protocol import RunBlockedError, execution
from src.research_protocol.batch_evidence import verify_certified_batch_evidence
from tests import test_certified_execution_controller as controller_tests
from tests.test_campaign_m7_evidence import _policy
from tests.test_certified_batch_evidence import completed
from tests.test_certified_batch_execution import batch_controller


@pytest.fixture
def case(tmp_path, monkeypatch):
    constructor = controller_tests.ResearchCampaign

    def signed_policy_campaign(*args, **kwargs):
        kwargs["analysis_policy_hash"] = canonical_hash(_policy().to_dict())
        return constructor(*args, **kwargs)

    # Only the invented fixture policy changes; real signing and ledger remain intact.
    monkeypatch.setattr(controller_tests, "ResearchCampaign", signed_policy_campaign)
    base = controller_tests.controller.__wrapped__(tmp_path, monkeypatch)
    batch = batch_controller.__wrapped__(base, monkeypatch, tmp_path)
    result = completed.__wrapped__(batch, monkeypatch)
    result.receipt = verify_certified_batch_evidence(**result.verification)
    result.arguments = {
        "registry": result.base.registry,
        "campaign_id": result.base.revision.campaign.campaign_id,
        "evidences": (result.receipt,),
        "policy": _policy(),
        "benchmark_session": None,
    }
    return result


def test_curves_rebuilt_from_full_ledgers_and_both_claims_preserved(case, monkeypatch):
    before = case.base.registry.verified_snapshot()
    monkeypatch.setattr(
        execution, "_execute_verified_kernel", lambda **kw: pytest.fail("must never replay")
    )
    receipt = case.receipt.to_dict()
    assert [len(curve["dates"]) for curve in receipt["execution_curves"]] == [2, 1]
    assert all(
        nav == curve["initial_cash"]
        for curve in receipt["execution_curves"]
        for nav in curve["portfolio_nav"]
    )
    report = evaluate_certified_batch_campaign(**case.arguments)
    assert report["execution_trial_count"] == 2
    assert report["statistical_hypothesis_count"] == 1
    assert len(next(iter(report["hypotheses"].values()))["claims"]) == 2
    assert report["statistics"] is None
    assert "sealed_benchmark_session_required" in report["blockers"]
    assert all(
        report[key] is False for key in ("executable", "research_ready", "promotion_allowed")
    )
    snapshot = case.base.registry.campaign_snapshot(case.arguments["campaign_id"])
    _, _, _, returns = _collect(snapshot, (case.receipt,))
    assert returns.shape == (1, 1)
    assert returns.iloc[0, 0] == 0.0  # Initial capital anchors the single validation day.
    assert case.base.registry.verified_snapshot() == before


def test_signed_policy_cannot_be_tuned_after_results(case):
    with pytest.raises(CampaignEvidenceError, match="policy"):
        evaluate_certified_batch_campaign(
            **{**case.arguments, "policy": replace(_policy(), seed=99)}
        )


@pytest.mark.parametrize("kind", ["empty", "duplicate", "serialized"])
def test_no_missing_duplicate_or_plain_json_receipts(case, kind):
    evidences = {
        "empty": (),
        "duplicate": (case.receipt, case.receipt),
        "serialized": (case.receipt.to_dict(),),
    }[kind]
    with pytest.raises((CampaignEvidenceError, RunBlockedError)):
        evaluate_certified_batch_campaign(**{**case.arguments, "evidences": evidences})


def test_later_trial_cannot_be_hidden_or_removed_from_statistics(case):
    case.base.registry.claim_attempt(
        context=case.base.context,
        family_id=case.base.family.family_id,
        attempt_number=100,
        stage="later-independent-attempt",
    )
    with pytest.raises(CampaignEvidenceError, match="stale"):
        evaluate_certified_batch_campaign(**case.arguments)
    fresh = verify_certified_batch_evidence(**case.verification)
    with pytest.raises(CampaignEvidenceError, match="all historical"):
        evaluate_certified_batch_campaign(**{**case.arguments, "evidences": (fresh,)})


def test_unbound_benchmark_object_cannot_supply_returns(case):
    with pytest.raises(CampaignEvidenceError, match="benchmark session"):
        evaluate_certified_batch_campaign(**{**case.arguments, "benchmark_session": object()})


@pytest.mark.parametrize("missing_previous", [False, True])
def test_benchmark_alignment_never_fills_missing_return_or_promotes_short_history(
    case, monkeypatch, missing_previous
):
    from src.anti_overfit import certified_batch

    dates = ["2026-08-03"] if missing_previous else ["2026-08-02", "2026-08-03"]
    source = case.receipt.to_dict()["source_identity"]
    benchmark = SimpleNamespace(
        optimization_identity=lambda: {"return_basis": "UNVERIFIED_PRICE_OR_TOTAL_RETURN"},
        close_series=lambda: pd.Series(100.0, index=pd.to_datetime(dates)),
        research_blockers=("synthetic_test_benchmark",),
    )
    monkeypatch.setattr(certified_batch, "load_sealed_benchmark_series", lambda *a: benchmark)
    arguments = {**case.arguments, "benchmark_session": case.base.kwargs["session"]}
    if missing_previous:
        with pytest.raises(CampaignEvidenceError, match="preceding close"):
            evaluate_certified_batch_campaign(**arguments)
    else:
        report = evaluate_certified_batch_campaign(**arguments)
        assert report["statistics"] is None
        assert report["benchmark"]["return_basis"] == source["benchmark_return_basis"]
        assert any(b.startswith("statistical_evidence_insufficient") for b in report["blockers"])
        assert report["promotion_allowed"] is False


def test_benchmark_read_window_must_match_certificate(case):
    from src.data_access import DateWindow

    session = replace(case.base.kwargs["session"], window=DateWindow("2026-08-03", "2026-08-03"))
    with pytest.raises(CampaignEvidenceError, match="benchmark session"):
        evaluate_certified_batch_campaign(**{**case.arguments, "benchmark_session": session})


def test_return_conversion_preserves_first_session_loss_and_compounds_correctly():
    returns = _validation_returns(
        {"dates": ["2024-01-02", "2024-01-03"], "portfolio_nav": [90, 99], "initial_cash": 100}
    )
    assert returns.tolist() == pytest.approx([-0.1, 0.1])
    assert (1 + returns).prod() - 1 == pytest.approx(-0.01)
