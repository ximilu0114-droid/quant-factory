"""Reconcile campaign engineering evidence without granting research execution access."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from src.anti_overfit.family_statistics import evaluate_oos_candidate_family
from src.anti_overfit.m7_artifact_replay import M7ReplayPolicy
from src.anti_overfit.m7_gate import _verify_report_hash
from src.anti_overfit.pbo import estimate_probability_of_backtest_overfitting
from src.experiments.campaign import LockedExposureReceipt
from src.experiments.campaign_evidence import canonical_hash, load_campaign_m6_evidence
from src.experiments.registry import ExperimentRegistry
from src.optimization.orchestrator import OptimizationResult, optimization_result_from_dict
from src.strategy_factory.artifact import StrategyArtifact

from .lifecycle import LifecycleError
from .m7_report_validation import verify_campaign_m7_assessments


@dataclass(frozen=True, slots=True)
class CampaignPromotionBinding:
    """Replayable verification inputs; consumers always reverify, never trust construction."""

    registry: ExperimentRegistry
    campaign_id: str
    bundle_paths: tuple[Path, ...]
    artifacts: tuple[StrategyArtifact, ...]
    campaign_m7_json: str
    m6_result: OptimizationResult
    candidate_id: str
    strategy_artifact: StrategyArtifact
    binding_json: str

    @property
    def binding_hash(self) -> str:
        return canonical_hash(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return json.loads(self.binding_json)

    def verify(self, *, exposure_receipt: LockedExposureReceipt | None = None) -> dict[str, object]:
        """Require fresh full history and source bytes, including a verified exposure tail."""
        current = verify_campaign_promotion_binding(
            registry=self.registry,
            campaign_id=self.campaign_id,
            bundle_paths=self.bundle_paths,
            artifacts=self.artifacts,
            campaign_m7_report=json.loads(self.campaign_m7_json),
            m6_result=self.m6_result,
            candidate_id=self.candidate_id,
            strategy_artifact=self.strategy_artifact,
            exposure_receipt=exposure_receipt,
        )
        if current.binding_hash != self.binding_hash:
            raise LifecycleError("campaign promotion binding changed")
        return current.to_dict()


def verify_campaign_promotion_binding(
    *,
    registry: ExperimentRegistry,
    campaign_id: str,
    bundle_paths: Sequence[str | Path],
    artifacts: Sequence[StrategyArtifact],
    campaign_m7_report: Mapping[str, object],
    m6_result: OptimizationResult,
    candidate_id: str,
    strategy_artifact: StrategyArtifact,
    exposure_receipt: LockedExposureReceipt | None = None,
) -> CampaignPromotionBinding:
    """Derive trial mapping from authenticated M6 history and verify complete M7 evidence."""
    try:
        return _verify(
            registry,
            campaign_id,
            tuple(Path(path) for path in bundle_paths),
            tuple(artifacts),
            campaign_m7_report,
            m6_result,
            candidate_id,
            strategy_artifact,
            exposure_receipt,
        )
    except LifecycleError:
        raise
    except (ValueError, TypeError, RuntimeError, KeyError, OSError) as exc:
        raise LifecycleError(f"campaign promotion evidence blocked: {exc}") from None


def _verify(
    registry, campaign_id, paths, artifacts, report, result, candidate_id, artifact, exposure
):
    if not isinstance(registry, ExperimentRegistry) or not isinstance(result, OptimizationResult):
        raise LifecycleError("campaign promotion requires a trusted registry and M6 result")
    if not isinstance(report, Mapping):
        raise LifecycleError("campaign M7 report must be a complete object")
    report = json.loads(json.dumps(dict(report), allow_nan=False))
    required = {
        "schema_version",
        "credibility",
        "campaign_evidence",
        "selected_trial_id",
        "replay",
        "promotion_allowed",
        "research_ready",
        "report_hash",
    }
    if set(report) != required or report["schema_version"] != "quantfactory.campaign-m7-replay.v1":
        raise LifecycleError("campaign M7 report schema mismatch")
    if report["report_hash"] != canonical_hash(
        {k: v for k, v in report.items() if k != "report_hash"}
    ):
        raise LifecycleError("campaign M7 report hash mismatch")
    if (
        report["credibility"] != "EXPERIMENTAL"
        or report["research_ready"] is not False
        or report["promotion_allowed"] is not False
    ):
        raise LifecycleError("campaign engineering JSON cannot grant research authorization")
    evidence = load_campaign_m6_evidence(
        registry=registry,
        campaign_id=campaign_id,
        bundle_paths=paths,
        artifacts=artifacts,
    )
    if exposure is not None:
        before = registry.campaign_snapshot_before_locked_exposure(
            exposure, expected_history_hash=report["campaign_evidence"]["history_hash"]
        )
        if before.campaign.campaign_id != campaign_id:
            raise LifecycleError("Locked exposure belongs to another campaign")
        evidence = replace(evidence, snapshot=before)
    if report["campaign_evidence"] != evidence.public_dict():
        raise LifecycleError("campaign M7 evidence differs from full current ledger and bundles")
    parsed = optimization_result_from_dict(result.to_dict())
    if parsed.result_hash != result.result_hash or result.campaign_identity is None:
        raise LifecycleError("campaign M6 result is not authenticated")
    trial = next(
        (item for item in evidence.trials if item["trial_id"] == report["selected_trial_id"]), None
    )
    if (
        trial is None
        or trial["candidate_id"] != candidate_id
        or trial["result_hash"] != result.result_hash
        or trial["family_id"] != result.family_id
    ):
        raise LifecycleError("campaign trial alias does not map to the exact original M6 candidate")
    definition = next(
        item.candidate
        for item in evidence.candidates
        if item.candidate.candidate_id == trial["trial_id"]
    )
    if (
        definition.parent_candidate_id != candidate_id
        or definition.payload.get("artifact_hash") != artifact.artifact_hash
    ):
        raise LifecycleError("campaign selected trial artifact differs from candidate")
    revision = registry.campaign_revision(trial["campaign_revision_hash"])
    identity = {
        "campaign_id": campaign_id,
        "campaign_hash": revision.campaign.content_hash,
        "revision_hash": revision.content_hash,
        "authority_hash": revision.authority_hash,
        "analysis_policy_hash": revision.campaign.analysis_policy_hash,
    }
    if dict(result.campaign_identity) != identity:
        raise LifecycleError("campaign M6 revision identity mismatch")
    replay = report["replay"]
    expected_keys = {
        "selected_candidate_id",
        "candidate_results",
        "active_returns",
        "active_returns_hash",
        "family_statistics",
        "pbo",
        "perturbation",
        "capacity_surface",
        "m7_gate",
        "replay_count",
        "policy",
        "cost_stress_fields",
    }
    if not isinstance(replay, dict) or set(replay) != expected_keys:
        raise LifecycleError("campaign M7 replay evidence incomplete")
    policy = M7ReplayPolicy(**replay["policy"])
    if canonical_hash(policy.to_dict()) != revision.campaign.analysis_policy_hash:
        raise LifecycleError("campaign M7 policy differs from owner-fixed policy")
    ids = list(evidence.expected_active_returns.columns)
    matrix = {
        "dates": [item.strftime("%Y-%m-%d") for item in evidence.expected_active_returns.index],
        "columns": ids,
        "values": evidence.expected_active_returns.to_numpy(dtype=float).tolist(),
    }
    if (
        replay["active_returns"] != matrix
        or replay["active_returns_hash"] != canonical_hash(matrix)
        or set(replay["candidate_results"]) != set(ids)
    ):
        raise LifecycleError("campaign M7 omitted or replaced historical trial curves")
    if replay["selected_candidate_id"] != trial["trial_id"]:
        raise LifecycleError("campaign M7 selected trial mismatch")
    for item in replay["candidate_results"].values():
        if not isinstance(item, dict) or set(item) != {
            "total_return",
            "max_drawdown",
            "sharpe",
            "n_days",
            "n_trades",
            "ledger_hash",
        }:
            raise LifecycleError("campaign M7 candidate result incomplete")
        if (
            any(
                type(item[key]) not in (int, float) or not math.isfinite(item[key])
                for key in ("total_return", "max_drawdown", "sharpe")
            )
            or type(item["n_days"]) is not int
            or item["n_days"] != len(matrix["dates"]) + 1
            or type(item["n_trades"]) is not int
            or item["n_trades"] < 0
            or not isinstance(item["ledger_hash"], str)
            or re.fullmatch("[0-9a-f]{64}", item["ledger_hash"]) is None
        ):
            raise LifecycleError("campaign M7 candidate result values/ledger identity invalid")
    family = evaluate_oos_candidate_family(
        evidence.expected_active_returns,
        family_candidate_count=len(ids),
        n_resamples=policy.n_resamples,
        expected_block_length=policy.expected_block_length,
        confidence_level=policy.confidence_level,
        trading_days_per_year=policy.trading_days_per_year,
        seed=policy.seed,
    )
    pbo = estimate_probability_of_backtest_overfitting(
        evidence.expected_active_returns,
        family_candidate_count=len(ids),
        n_blocks=policy.pbo_blocks,
        selection_metric=policy.pbo_selection_metric,
        max_combinations=policy.pbo_max_combinations,
    )
    if replay["family_statistics"] != family.to_dict() or replay["pbo"] != pbo.to_dict():
        raise LifecycleError("campaign M7 statistics differ from complete sealed trial matrix")
    for name in ("perturbation", "capacity_surface", "m7_gate"):
        _verify_report_hash(dict(replay[name]), name)
        if replay[name]["candidate_id"] != trial["trial_id"]:
            raise LifecycleError("campaign M7 stress/gate bound to another trial")
    gate = replay["m7_gate"]
    if gate["evidence_hashes"] != {
        name: replay[name]["report_hash"]
        for name in ("family_statistics", "pbo", "perturbation", "capacity_surface")
    }:
        raise LifecycleError("campaign M7 gate child evidence mismatch")
    thresholds = {
        name: getattr(policy, name)
        for name in (
            "maximum_family_reality_check_p_value",
            "maximum_pbo_probability",
            "minimum_deflated_sharpe_probability",
        )
    }
    if gate["thresholds"] != thresholds:
        raise LifecycleError("campaign M7 gate thresholds differ from fixed policy")
    verify_campaign_m7_assessments(replay, evidence, policy, family, pbo)
    payload = {
        "schema_version": "quantfactory.campaign-promotion-binding.v1",
        **identity,
        "protocol_hash": revision.protocol_hash,
        "history_hash": evidence.snapshot.history_hash,
        "ledger_head_hash": evidence.snapshot.ledger_head_hash,
        "trial_id": trial["trial_id"],
        "candidate_id": candidate_id,
        "artifact_hash": artifact.artifact_hash,
        "m6_result_hash": result.result_hash,
        "m7_report_hash": report["report_hash"],
        "m7_gate_hash": gate["report_hash"],
    }
    return CampaignPromotionBinding(
        registry,
        campaign_id,
        paths,
        artifacts,
        json.dumps(report, allow_nan=False),
        result,
        candidate_id,
        artifact,
        json.dumps(payload, allow_nan=False),
    )
