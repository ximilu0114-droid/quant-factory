"""Read-only M7 statistics over authenticated complete fixed-batch execution facts.

No strategy factory, replay callback, execution grant, or promotion token is issued.
Every campaign execution remains counted, including both sides of each window.
"""

from __future__ import annotations

from collections import defaultdict
from math import isfinite

import pandas as pd

from src.anti_overfit.certified_stress import assess_certified_stress, reconcile_stress_sources
from src.anti_overfit.family_statistics import evaluate_oos_candidate_family
from src.anti_overfit.m7_artifact_replay import M7ReplayPolicy
from src.anti_overfit.pbo import estimate_probability_of_backtest_overfitting
from src.data_access import DateWindow, DevDataSession
from src.data_layer.benchmark import load_sealed_benchmark_series
from src.experiments.campaign_evidence import CampaignEvidenceError, canonical_hash
from src.experiments.registry import ExperimentRegistry
from src.research_protocol.batch_evidence import (
    VerifiedBatchEvidence,
    assert_verified_batch_evidence,
)


def _fail(reason: str) -> None:
    raise CampaignEvidenceError("certified batch statistics: " + reason)


def _validation_returns(curve):
    """Use already authenticated NAV values, including first-session costs and losses."""
    nav = pd.Series(curve["portfolio_nav"], index=pd.DatetimeIndex(curve["dates"]), dtype=float)
    if (
        nav.empty
        or not nav.index.is_unique
        or not nav.index.is_monotonic_increasing
        or not nav.gt(0).all()
        or not nav.map(isfinite).all()
        or not isfinite(curve["initial_cash"])
        or curve["initial_cash"] <= 0
    ):
        _fail("invalid validated NAV curve")
    previous = nav.shift(1)
    previous.iloc[0] = curve["initial_cash"]
    return nav / previous - 1.0


def _collect(snapshot, evidences):
    if type(evidences) is not tuple or not evidences:
        _fail("complete nonempty tuple of verified batch receipts required")
    actual = {claim.claim_event_hash: claim for claim in snapshot.claims}
    covered, receipts, hypotheses = set(), [], {}
    common = None
    source = None
    for evidence in evidences:
        assert_verified_batch_evidence(evidence)
        receipt = evidence.to_dict()
        if (
            receipt["campaign_id"] != snapshot.campaign.campaign_id
            or receipt["current_ledger_head_hash"] != snapshot.ledger_head_hash
            or receipt["current_campaign_history_hash"] != snapshot.history_hash
        ):
            _fail("receipt belongs to another or stale campaign history")
        current_source = receipt["source_identity"]
        if source is not None and source != current_source:
            _fail("batch source/certificate scopes are incomparable")
        source = current_source
        campaign = snapshot.campaign
        if (
            source["manifest_hash"] not in campaign.snapshot_lineage
            or source["universe_id"] != campaign.universe_id
            or source["benchmark_id"] != campaign.benchmark_id
            or source["benchmark_return_basis"] != campaign.benchmark_return_basis
        ):
            _fail("batch source identity differs from signed campaign scope")
        items = receipt["signed_catalogue"]["request"]["items"]
        claims = receipt["execution_claims"]
        curves = receipt["execution_curves"]
        if len(items) != len(claims) or len(items) != len(curves):
            _fail("incomplete signed catalogue or curve evidence")
        for index, (item, claim, curve) in enumerate(zip(items, claims, curves, strict=True)):
            key = claim["campaign_claim_event_hash"]
            if key in covered or key not in actual:
                _fail("duplicate or unknown actual execution claim")
            recorded = actual[key]
            execution = item["execution"]
            if (
                claim["catalogue_index"] != index
                or curve["catalogue_index"] != index
                or claim["ledger_hash"] != curve["ledger_hash"]
                or recorded.started_event_hash != claim["started_event_hash"]
                or tuple(v.event_hash for v in recorded.terminal_events)
                != (claim["terminal_event_hash"],)
                or recorded.family_id != execution["family_id"]
                or recorded.run_id != execution["run_id"]
                or recorded.attempt_number != execution["attempt_number"]
                or recorded.stage != "certified_batch." + item["stage"]
            ):
                _fail("curve/catalogue/claim mapping differs from actual history")
            covered.add(key)
            if item["stage"] == "stress":
                continue
            settings = {
                name: execution[name]
                for name in (
                    "cost_config",
                    "risk_policy",
                    "risk_measurement_contract",
                    "init_cash",
                    "signal_price",
                    "max_stale_mark_sessions",
                    "runtime_policy",
                    "state_contract",
                    "corporate_action_contract_hash",
                    "corporate_action_schedule_hash",
                )
            }
            if common is not None and settings != common:
                _fail("cost, risk, accounting or execution settings are incomparable")
            common = settings
            hypothesis_id = canonical_hash(
                {
                    "batch_contract_hash": receipt["batch_contract_hash"],
                    "candidate_id": item["candidate_id"],
                }
            )
            hypothesis = hypotheses.setdefault(
                hypothesis_id,
                {
                    "candidate_id": item["candidate_id"],
                    "batch_contract_hash": receipt["batch_contract_hash"],
                    "claims": [],
                    "windows": defaultdict(dict),
                },
            )
            hypothesis["claims"].append(key)
            if item["stage"] in hypothesis["windows"][item["window_id"]]:
                _fail("duplicate candidate/window/stage")
            hypothesis["windows"][item["window_id"]][item["stage"]] = (item, curve)
        receipts.append(receipt["evidence_hash"])
    if covered != set(actual) or len(covered) != snapshot.trial_count:
        _fail(
            "all historical campaign claims must be covered; missing or failed trials cannot disappear"
        )
    calendar = None
    portfolios = {}
    for key, hypothesis in sorted(hypotheses.items()):
        series = []
        schedule = []
        for window in hypothesis["windows"].values():
            if set(window) != {"train", "validation"}:
                _fail("each hypothesis needs both training and validation evidence")
            item, curve = window["validation"]
            series.append(_validation_returns(curve))
            schedule.append(
                {
                    stage: {
                        name: window[stage][0]["execution"][name]
                        for name in ("score_window", "warmup_window", "account_replay_window")
                        if name in window[stage][0]["execution"]
                    }
                    for stage in ("train", "validation")
                }
            )
        returns = pd.concat(series).sort_index()
        identity = {
            "dates": [day.isoformat() for day in returns.index],
            "windows": sorted(schedule, key=canonical_hash),
        }
        if not returns.index.is_unique or (calendar is not None and identity != calendar):
            _fail("hypotheses must share identical non-overlapping score and training calendars")
        calendar = identity
        portfolios[key] = returns
    if not hypotheses:
        _fail("original candidate hypotheses required")
    return receipts, source, hypotheses, pd.DataFrame(portfolios)


def evaluate_certified_batch_campaign(
    *,
    registry: ExperimentRegistry,
    campaign_id: str,
    evidences: tuple[VerifiedBatchEvidence, ...],
    policy: M7ReplayPolicy,
    benchmark_session: DevDataSession | None,
    independence_evidence=None,
    exposure_receipt=None,
    expected_campaign_history_hash=None,
) -> dict[str, object]:
    """Map all signed executions to statistical hypotheses without replay authority.

    A train/validation pair is one statistical hypothesis and two irrevocable
    execution claims. Repeated batches remain separate hypotheses. The preceding
    account NAV anchors a continuous suffix, preserving its first-session changes.
    """
    from src.experiments.independence import review_campaign_snapshot

    snapshot = review_campaign_snapshot(
        registry, campaign_id, exposure_receipt, expected_campaign_history_hash
    )
    if (
        type(policy) is not M7ReplayPolicy
        or canonical_hash(policy.to_dict()) != snapshot.campaign.analysis_policy_hash
    ):
        _fail("statistical policy differs from the immutable signed campaign policy")
    receipts, source, hypotheses, portfolios = _collect(snapshot, evidences)
    stress_sources = reconcile_stress_sources(evidences)
    blockers = [
        "campaign_independence_not_certified",
        *snapshot.promotion_blockers,
    ]
    if not stress_sources:
        blockers.append("signed_m7_capacity_and_perturbation_execution_required")
    independence_hash = None
    if independence_evidence is not None:
        from src.experiments.independence import assert_verified_campaign_independence

        assert_verified_campaign_independence(independence_evidence)
        independent = independence_evidence.to_dict()
        attestation = independent["attestation"]
        expected = {
            "campaign_id": campaign_id,
            "campaign_history_hash": snapshot.history_hash,
            "ledger_head_hash": snapshot.ledger_head_hash,
            "analysis_policy_hash": snapshot.campaign.analysis_policy_hash,
            "certificate_hash": source["certificate_hash"],
            "trial_count": snapshot.trial_count,
        }
        if any(attestation[name] != value for name, value in expected.items()):
            _fail("independence evidence differs from current campaign/source history")
        independence_hash = independent["evidence_hash"]
        if independent["production_eligible"]:
            blockers = [
                reason for reason in blockers if reason != "campaign_independence_not_certified"
            ]
        else:
            blockers.append("synthetic_independence_attestation_cannot_qualify_research")
    continuous_account_verified = all(
        evidence.to_dict()["continuous_account_verified"] for evidence in evidences
    )
    if not continuous_account_verified:
        blockers.append("holding_horizon_or_continuous_account_evidence_required")
    market_risk_recomputed = all(
        evidence.to_dict()["market_risk_recomputed"] for evidence in evidences
    )
    if not market_risk_recomputed:
        blockers.append("certified_market_risk_recomputation_required")
    statistics = None
    family = pbo = None
    benchmark_identity = None
    if benchmark_session is None:
        blockers.append("sealed_benchmark_session_required")
    else:
        if (
            not isinstance(benchmark_session, DevDataSession)
            or benchmark_session.context.snapshot_id != source["snapshot_id"]
            or benchmark_session.window != DateWindow(**source["authorized_window"])
            or benchmark_session.to_manifest_dict()["manifest_hash"] != source["manifest_hash"]
            or not snapshot.campaign.development_window.contains(benchmark_session.window)
        ):
            _fail("benchmark session differs from authenticated batch source")
        benchmark = load_sealed_benchmark_series(benchmark_session, source["benchmark_id"])
        raw_identity = benchmark.optimization_identity()
        if raw_identity["return_basis"] not in {
            "UNVERIFIED_PRICE_OR_TOTAL_RETURN",
            source["benchmark_return_basis"],
        }:
            _fail("sealed benchmark return basis differs from signed campaign")
        # The source verifier already reconciled every signed benchmark level with
        # these exact snapshot bytes. Its authenticated receipt supplies semantics;
        # the generic raw loader deliberately cannot certify them on its own.
        benchmark_identity = {
            "raw_series": raw_identity,
            "certificate_hash": source["certificate_hash"],
            "return_basis": source["benchmark_return_basis"],
            "interpretation_authority": "VERIFIED_BATCH_SOURCE_CERTIFICATE",
            "raw_loader_diagnostics": list(benchmark.research_blockers),
        }
        levels = benchmark.close_series()
        reference = levels.pct_change(fill_method=None).reindex(portfolios.index)
        if reference.isna().any():
            _fail("benchmark must cover every scored change including its preceding close")
        active = portfolios.sub(reference, axis=0)
        try:
            family = evaluate_oos_candidate_family(
                active,
                family_candidate_count=len(hypotheses),
                n_resamples=policy.n_resamples,
                expected_block_length=policy.expected_block_length,
                confidence_level=policy.confidence_level,
                trading_days_per_year=policy.trading_days_per_year,
                seed=policy.seed,
            )
            pbo = estimate_probability_of_backtest_overfitting(
                active,
                family_candidate_count=len(hypotheses),
                n_blocks=policy.pbo_blocks,
                selection_metric=policy.pbo_selection_metric,
                max_combinations=policy.pbo_max_combinations,
            )
            statistics = {
                "family": family.to_dict(),
                "pbo": pbo.to_dict(),
                "active_returns_hash": canonical_hash(
                    {
                        "dates": [d.isoformat() for d in active.index],
                        "values": {name: active[name].tolist() for name in active.columns},
                    }
                ),
            }
        except ValueError as error:
            blockers.append("statistical_evidence_insufficient: " + str(error))
    stress_reports = assess_certified_stress(stress_sources, policy, family=family, pbo=pbo)
    for item in stress_reports:
        blockers.extend(item["blockers"])
    current = review_campaign_snapshot(
        registry, campaign_id, exposure_receipt, expected_campaign_history_hash
    )
    if (current.ledger_head_hash, current.history_hash) != (
        snapshot.ledger_head_hash,
        snapshot.history_hash,
    ):
        _fail("campaign changed during statistical verification")
    report = {
        "schema_version": "quantfactory.certified-batch-m7-statistics.v1",
        "status": (
            "STATISTICS_RECONCILED"
            if statistics is not None
            else "EVIDENCE_RECONCILED_STATISTICS_BLOCKED"
        ),
        "campaign_id": campaign_id,
        "campaign_history_hash": snapshot.history_hash,
        "analysis_policy_hash": snapshot.campaign.analysis_policy_hash,
        "batch_evidence_hashes": sorted(receipts),
        "execution_trial_count": snapshot.trial_count,
        "statistical_hypothesis_count": len(hypotheses),
        "market_risk_recomputed": market_risk_recomputed,
        "continuous_account_verified": continuous_account_verified,
        "signed_stress_execution_verified": bool(stress_sources),
        "independence_evidence_hash": independence_hash,
        "stress_assessments": stress_reports,
        "hypotheses": {
            key: {name: value[name] for name in ("candidate_id", "batch_contract_hash", "claims")}
            for key, value in hypotheses.items()
        },
        "return_measure": "DAILY_NAV_CHANGE_FROM_VERIFIED_SCORE_BASE_MINUS_SEALED_BENCHMARK_RETURN",
        "benchmark": benchmark_identity,
        "statistics": statistics,
        "blockers": sorted(set(blockers)),
        "execution_started": False,
        "executable": False,
        "research_ready": False,
        "promotion_allowed": False,
    }
    report["evidence_hash"] = canonical_hash(report)
    return report
