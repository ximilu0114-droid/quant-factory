"""M7 replay uses the fixed policy and every execution in the global campaign ledger."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from src.anti_overfit.m7_artifact_replay import M7ReplayPolicy, run_m7_artifact_replay
from src.backtest.costs import CostConfig
from src.data_access import DevDataSession, open_runtime_dev_session
from src.data_layer.benchmark import SealedBenchmarkSeries, load_sealed_benchmark_series
from src.data_layer.index_universe import load_point_in_time_index_universe
from src.experiments.campaign_evidence import (
    CampaignEvidenceError,
    VerifiedCampaignEvidence,
    canonical_hash,
    load_campaign_m6_evidence,
)
from src.experiments.registry import ExperimentRegistry
from src.optimization.campaign_binding import optimization_universe_identity
from src.optimization.param_opt import BacktestContext
from src.research_protocol import RunAuthorization
from src.strategy_factory.artifact import StrategyArtifact


def _inputs_from_evidence(evidence: VerifiedCampaignEvidence, session: DevDataSession):
    """Rebuild all executable market inputs from the sealed session, not caller quotes."""
    if (
        not isinstance(session, DevDataSession)
        or session.to_manifest_dict() != evidence.data_snapshot
    ):
        raise CampaignEvidenceError("replay session differs from sealed campaign data")
    session.assert_strategy_execution_allowed()
    if not evidence.snapshot.campaign.development_window.contains(
        session.physical_snapshot_window()
    ):
        raise CampaignEvidenceError(
            "physical replay snapshot exceeds signed campaign development dates"
        )
    universe = evidence.run_manifest["universe"]
    execution = evidence.run_manifest["execution_policy"]
    window = evidence.run_contract["validation_window"]
    pit = (
        load_point_in_time_index_universe(session, universe["index_code"])
        if universe["mode"] != "static_pool"
        else None
    )
    context = BacktestContext(
        pool=list(universe["members"]),
        start=window["start"],
        end=window["end"],
        warmup_days=execution["warmup_days"],
        cost_cfg=CostConfig(**evidence.run_contract["cost_config"]),
        data_session=session,
        point_in_time_universe=pit,
        train_end=evidence.run_contract["train_window"]["end"],
        valid_end=window["end"],
        signal_price=execution["signal_price"],
        corporate_actions=execution["corporate_actions"],
        unknown_st_policy=execution["unknown_st_policy"],
        max_stale_mark_sessions=execution["max_stale_mark_sessions"],
        init_cash=execution["init_cash"],
    )
    if optimization_universe_identity(context.pool, pit) != universe:
        raise CampaignEvidenceError("reloaded PIT/static universe differs from sealed M6 inputs")
    benchmark = load_sealed_benchmark_series(session, evidence.snapshot.campaign.benchmark_id)
    if benchmark.optimization_identity() != evidence.run_contract["benchmark"]:
        raise CampaignEvidenceError("reloaded benchmark differs from sealed M6 inputs")
    return context, benchmark


def open_campaign_replay_inputs(
    *,
    evidence: VerifiedCampaignEvidence,
    authorization: RunAuthorization,
    policy: M7ReplayPolicy,
    snapshot_store_dir: str | Path,
    audit_path: str | Path,
) -> tuple[BacktestContext, SealedBenchmarkSeries]:
    """Open exactly the recorded DEV window; CLI supplies no new market assumptions."""
    if canonical_hash(policy.to_dict()) != evidence.snapshot.campaign.analysis_policy_hash:
        raise CampaignEvidenceError("M7 policy differs from immutable campaign policy")
    if authorization.label != "DEMO" or authorization.protocol_hash not in {
        revision.protocol_hash for revision in evidence.snapshot.revisions
    }:
        raise CampaignEvidenceError("campaign M7 requires an explicit matching DEMO protocol")
    window = evidence.data_snapshot["authorized_window"]
    session = open_runtime_dev_session(
        authorization,
        start=window["start"],
        end=window["end"],
        actor="cli.campaign.m7",
        snapshot_id=evidence.data_snapshot["snapshot_id"],
        snapshot_store_dir=snapshot_store_dir,
        audit_path=audit_path,
    )
    return _inputs_from_evidence(evidence, session)


def run_campaign_m7_replay(
    *,
    registry: ExperimentRegistry,
    campaign_id: str,
    bundle_paths: Sequence[str | Path],
    artifacts: Sequence[StrategyArtifact],
    selected_trial_id: str,
    context: BacktestContext,
    benchmark: SealedBenchmarkSeries,
    policy: M7ReplayPolicy,
) -> dict[str, object]:
    """Reconcile, replay and recheck global history; missing trials never disappear."""
    evidence = load_campaign_m6_evidence(
        registry=registry,
        campaign_id=campaign_id,
        bundle_paths=bundle_paths,
        artifacts=artifacts,
    )
    if canonical_hash(policy.to_dict()) != evidence.snapshot.campaign.analysis_policy_hash:
        raise CampaignEvidenceError(
            "M7 policy differs from the owner-signed immutable campaign policy"
        )
    if context.data_session is None:
        raise CampaignEvidenceError("campaign replay requires a sealed DEV session")
    context.data_session.assert_strategy_execution_allowed()
    validation = evidence.run_contract["validation_window"]
    execution = {
        "signal_price": context.signal_price,
        "corporate_actions": context.corporate_actions,
        "unknown_st_policy": context.unknown_st_policy,
        "max_stale_mark_sessions": context.max_stale_mark_sessions,
        "init_cash": context.init_cash,
        "warmup_days": context.warmup_days,
    }
    universe = optimization_universe_identity(context.pool, context.point_in_time_universe)
    if (
        context.data_session.to_manifest_dict() != evidence.data_snapshot
        or (context.start, context.end) != (validation["start"], validation["end"])
        or asdict(context.cost_cfg) != evidence.run_contract["cost_config"]
        or execution != evidence.run_manifest["execution_policy"]
        or universe != evidence.run_manifest["universe"]
        or universe["universe_id"] != evidence.snapshot.campaign.universe_id
        or sorted(context.exchange.codes) != universe["members"]
        or not set(context.exchange.quote.get_all_stock()).issubset(universe["members"])
        or benchmark.optimization_identity() != evidence.run_contract["benchmark"]
    ):
        raise CampaignEvidenceError(
            "campaign replay context differs from sealed M6 comparison contract"
        )
    # A caller could replace only volume/limit quotes while preserving baseline NAV.
    # Capacity and stress must instead use a freshly loaded sealed exchange/benchmark.
    context, benchmark = _inputs_from_evidence(evidence, context.data_session)
    report = run_m7_artifact_replay(
        candidates=evidence.candidates,
        selected_candidate_id=selected_trial_id,
        context=context,
        benchmark=benchmark,
        policy=policy,
        expected_active_returns=evidence.expected_active_returns,
    )
    # Repeat artifact verification as well as history verification: evidence cannot be
    # replaced during an expensive replay and then be reported as current.
    current = load_campaign_m6_evidence(
        registry=registry,
        campaign_id=campaign_id,
        bundle_paths=bundle_paths,
        artifacts=artifacts,
    )
    if current.public_dict() != evidence.public_dict():
        raise CampaignEvidenceError("campaign evidence or global ledger changed during M7 replay")
    body = {
        "schema_version": "quantfactory.campaign-m7-replay.v1",
        "credibility": "EXPERIMENTAL",
        "campaign_evidence": evidence.public_dict(),
        "selected_trial_id": selected_trial_id,
        "replay": report,
        "promotion_allowed": False,
        "research_ready": False,
    }
    return {**body, "report_hash": canonical_hash(body)}
