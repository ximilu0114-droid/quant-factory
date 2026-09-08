"""Reconcile every campaign execution with sealed M6 evidence before statistics."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from src.data_access import DateWindow
from src.evaluation.evidence import read_verified_evidence_artifact, verify_evidence_bundle
from src.experiments.campaign import CampaignError, CampaignSnapshot
from src.experiments.registry import ExperimentRegistry, ExperimentStatus
from src.optimization.m6 import UnifiedStrategyCandidate, build_artifact_candidates
from src.optimization.orchestrator import OptimizationCandidate, optimization_result_from_dict
from src.strategy_factory.artifact import StrategyArtifact, strategy_artifact_from_dict


class CampaignEvidenceError(CampaignError):
    """Missing, changed, or incomparable trials prevent a complete-family conclusion."""


def canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def _mapping(value, label):
    if not isinstance(value, Mapping):
        raise CampaignEvidenceError(f"{label}: object required")
    return value


def _verified_json(bundle, name):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise CampaignEvidenceError(f"{name}: duplicate JSON key")
            result[key] = value
        return result

    def invalid(value):
        raise CampaignEvidenceError(f"{name}: non-finite JSON number {value}")

    def finite(value):
        number = float(value)
        return number if math.isfinite(number) else invalid(value)

    try:
        value = json.loads(
            read_verified_evidence_artifact(bundle, name),
            object_pairs_hook=unique,
            parse_constant=invalid,
            parse_float=finite,
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise CampaignEvidenceError(f"{name}: invalid evidence JSON") from exc
    return dict(_mapping(value, name))


@dataclass(frozen=True, slots=True)
class VerifiedCampaignEvidence:
    """A freshly reconciled engineering snapshot; never a research authorization."""

    snapshot: CampaignSnapshot
    candidates: tuple[UnifiedStrategyCandidate, ...]
    trials: tuple[dict[str, object], ...]
    run_contract: dict[str, object]
    run_manifest: dict[str, object]
    data_snapshot: dict[str, object]
    expected_active_returns: pd.DataFrame
    bundle_hashes: tuple[str, ...]

    def public_dict(self) -> dict[str, object]:
        return {
            "status": "COMPLETE_CAMPAIGN_EVIDENCE",
            "credibility": "EXPERIMENTAL",
            "campaign_id": self.snapshot.campaign.campaign_id,
            "campaign_hash": self.snapshot.campaign.content_hash,
            "analysis_policy_hash": self.snapshot.campaign.analysis_policy_hash,
            "history_hash": self.snapshot.history_hash,
            "ledger_head_hash": self.snapshot.ledger_head_hash,
            "trial_count": self.snapshot.trial_count,
            "trials": list(self.trials),
            "validation_observations": len(self.expected_active_returns) + 1,
            "data_snapshot": self.data_snapshot,
            "run_contract": self.run_contract,
            "execution_policy": self.run_manifest["execution_policy"],
            "universe": self.run_manifest["universe"],
            "bundle_hashes": list(self.bundle_hashes),
            "promotion_allowed": False,
            "promotion_blockers": sorted(
                set(self.snapshot.promotion_blockers) | {"locked_oos_promotion_forbidden"}
            ),
        }


def _curve(raw, window, label):
    value = _mapping(raw, label)
    dates = value.get("dates")
    nav = value.get("portfolio_nav")
    benchmark = value.get("benchmark_nav")
    if (
        not isinstance(dates, list)
        or len(dates) < 2
        or not isinstance(nav, list)
        or not isinstance(benchmark, list)
        or len(nav) != len(dates)
        or len(benchmark) != len(dates)
    ):
        raise CampaignEvidenceError(f"{label}: missing complete NAV/benchmark curve")
    try:
        parsed = [date.fromisoformat(item) for item in dates]
    except (TypeError, ValueError) as exc:
        raise CampaignEvidenceError(f"{label}: invalid dates") from exc
    if (
        dates != [item.isoformat() for item in parsed]
        or parsed != sorted(set(parsed))
        or any(not window.start <= item <= window.end for item in parsed)
    ):
        raise CampaignEvidenceError(f"{label}: dates outside the sealed stage or duplicated")
    for item in (*nav, *benchmark):
        if type(item) not in (int, float) or not math.isfinite(item) or item <= 0:
            raise CampaignEvidenceError(f"{label}: NAV/benchmark must be finite and positive")
    if nav[0] != 1.0 or benchmark[0] != 1.0:
        raise CampaignEvidenceError(f"{label}: first-observation normalization missing")
    active = (
        pd.Series(nav, index=pd.to_datetime(dates), dtype=float).pct_change()
        - pd.Series(benchmark, index=pd.to_datetime(dates), dtype=float).pct_change()
    ).iloc[1:]
    return tuple(dates), tuple(benchmark), active


def _rebuild_catalog(catalog, artifacts):
    definitions = {}
    for candidate_id, raw in catalog.items():
        item = _mapping(raw, "candidate manifest entry")
        artifact_hash = item.get("artifact_hash")
        parameters = _mapping(item.get("parameters"), "candidate parameters")
        if artifact_hash not in artifacts:
            raise CampaignEvidenceError(f"missing verified StrategyArtifact: {artifact_hash}")
        rebuilt = build_artifact_candidates(
            [artifacts[artifact_hash]],
            parameter_sets={artifact_hash: [parameters]} if parameters else {},
        )
        if len(rebuilt) != 1 or rebuilt[0].candidate.candidate_id != candidate_id:
            raise CampaignEvidenceError("sealed candidate ID differs from rebuilt artifact")
        definitions[candidate_id] = rebuilt[0]
    return definitions


def _load_run(path, snapshot, artifacts):
    try:
        bundle = verify_evidence_bundle(path)
        result = _verified_json(bundle, "optimization_result.json")
        parsed = optimization_result_from_dict(result)
        run = _verified_json(bundle, "run_manifest.json")
        catalog = _verified_json(bundle, "candidate_manifest.json")
        traces = _verified_json(bundle, "candidate_traces.json")
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise CampaignEvidenceError(f"M6 bundle cannot be authenticated: {path}: {exc}") from exc
    family = next((item for item in snapshot.families if item.family_id == parsed.family_id), None)
    if family is None or family.experiment_type != "bounded_parameter_code_optimization":
        raise CampaignEvidenceError("bundle is not a registered campaign M6 family")
    run_id = run.get("run_id")
    if not isinstance(run_id, str) or run_id != bundle.manifest.get("run_id"):
        raise CampaignEvidenceError("bundle authorization run ID mismatch")
    binding = family.definition["campaign_binding"]
    revision = next(
        item
        for item in snapshot.revisions
        if item.content_hash == binding["campaign_revision_hash"]
    )
    expected_identity = {
        "campaign_id": snapshot.campaign.campaign_id,
        "campaign_hash": snapshot.campaign.content_hash,
        "revision_hash": revision.content_hash,
        "authority_hash": revision.authority_hash,
        "analysis_policy_hash": snapshot.campaign.analysis_policy_hash,
    }
    if (
        result.get("campaign_identity") != expected_identity
        or run.get("campaign_identity") != expected_identity
    ):
        raise CampaignEvidenceError("sealed result/run missing exact campaign identity")
    data = dict(_mapping(result.get("data_snapshot"), "data snapshot"))
    contract = dict(_mapping(result.get("run_contract"), "run contract"))
    if (
        data != run.get("data_snapshot")
        or data != bundle.manifest.get("data_snapshot")
        or data != family.definition.get("data_snapshot")
        or contract != family.definition.get("run_contract")
        or data.get("manifest_hash") not in snapshot.campaign.snapshot_lineage
    ):
        raise CampaignEvidenceError("M6 ledger/result/run/data identity mismatch")
    for stage in ("train", "validation"):
        window = DateWindow(**contract[f"{stage}_window"])
        if not snapshot.campaign.development_window.contains(window):
            raise CampaignEvidenceError("M6 stage outside signed campaign development dates")
    if not snapshot.campaign.development_window.contains(
        DateWindow(**_mapping(data.get("authorized_window"), "snapshot authorized window"))
    ):
        raise CampaignEvidenceError("M6 physical data access exceeds signed campaign dates")
    benchmark = _mapping(contract.get("benchmark"), "benchmark")
    if (
        benchmark.get("index_code", benchmark.get("code")) != snapshot.campaign.benchmark_id
        or benchmark.get("return_basis") != snapshot.campaign.benchmark_return_basis
    ):
        raise CampaignEvidenceError("M6 benchmark differs from signed campaign")
    definitions = _rebuild_catalog(catalog, artifacts)
    registered = family.definition.get("candidates")
    if not isinstance(registered, list) or sorted(
        registered, key=lambda item: item["candidate_id"]
    ) != [definitions[key].candidate.to_dict() for key in sorted(definitions)]:
        raise CampaignEvidenceError("candidate catalog differs from registered complete family")
    trace_file = next(
        (item for item in bundle.artifacts if item.relative_path == "candidate_traces.json"), None
    )
    curve_binding = _mapping(run.get("curve_evidence"), "curve evidence")
    outcome_ids = [item["candidate_id"] for item in result["outcomes"]]
    raw_traces = _mapping(traces.get("traces"), "traces")
    if (
        trace_file is None
        or curve_binding.get("path") != "candidate_traces.json"
        or curve_binding.get("content_hash") != trace_file.content_hash
        or traces.get("family_id") != family.family_id
        or traces.get("result_hash") != result["result_hash"]
        or not isinstance(traces.get("candidate_ids"), list)
        or sorted(traces["candidate_ids"]) != sorted(catalog)
        or len(set(outcome_ids)) != len(outcome_ids)
        or set(raw_traces) != set(outcome_ids)
        or not set(outcome_ids).issubset(catalog)
    ):
        raise CampaignEvidenceError("M6 sealed curves omit or substitute attempted candidates")
    execution = _mapping(run.get("execution_policy"), "execution policy")
    universe = _mapping(run.get("universe"), "universe")
    strategy_family = _mapping(contract.get("strategy_family"), "strategy family")
    if (
        strategy_family.get("execution_policy") != execution
        or strategy_family.get("universe") != universe
        or universe.get("universe_id") != snapshot.campaign.universe_id
    ):
        raise CampaignEvidenceError(
            "M6 execution/universe metadata differs from registered contract"
        )
    return family, run_id, result, run, raw_traces, definitions, bundle.manifest_hash


def _check_trial_history(snapshot, family, run_id, result, outcome, claim):
    events = [
        event
        for event in snapshot.experiment_events
        if event.family_id == family.family_id
        and event.event_type == "attempt"
        and event.context.get("run_id") == run_id
        and event.attempt_number == claim.attempt_number
    ]
    starts = [event for event in events if event.stage == "candidate.started"]
    terminal = [event for event in events if event.stage == "candidate"]
    selections = [event for event in events if event.stage == "selection"]
    if (
        claim.stage != "candidate"
        or len(starts) != 1
        or len(terminal) != 1
        or starts[0].event_hash != claim.started_event_hash
        or starts[0].status is not ExperimentStatus.STARTED
        or starts[0].payload != {"candidate_id": outcome["candidate_id"]}
        or terminal[0].status not in {ExperimentStatus.SUCCESS, ExperimentStatus.REJECTED}
        or starts[0].sequence >= terminal[0].sequence
        or starts[0].context != terminal[0].context
        or terminal[0].status.value != outcome["status"]
        or any(terminal[0].payload.get(key) != value for key, value in outcome.items())
        or any(event.payload.get("candidate_id") != outcome["candidate_id"] for event in events)
        or any(
            event.stage
            not in {
                "candidate.started",
                "candidate",
                "selection",
                "control.annotation",
                "human.freeze",
            }
            for event in events
        )
    ):
        raise CampaignEvidenceError("trial has incomplete or inconsistent start/terminal history")
    ranked = result["ranked_candidate_ids"]
    if terminal[0].status is ExperimentStatus.SUCCESS:
        final_sequence = max(
            event.sequence
            for event in snapshot.experiment_events
            if event.family_id == family.family_id
            and event.context.get("run_id") == run_id
            and event.stage == "candidate"
        )
        expected = (
            ExperimentStatus.ACCEPTED
            if outcome["candidate_id"] == result["recommended_candidate_id"]
            else ExperimentStatus.REJECTED
        )
        if (
            outcome["candidate_id"] not in ranked
            or len(selections) != 1
            or selections[0].status is not expected
            or selections[0].sequence <= final_sequence
            or selections[0].payload.get("rank") != ranked.index(outcome["candidate_id"]) + 1
            or selections[0].payload.get("objective") != family.definition.get("objective")
            or selections[0].payload.get("objective_value") != outcome["objective_value"]
        ):
            raise CampaignEvidenceError("trial ranking does not follow complete run evaluation")
    elif outcome["candidate_id"] in ranked or selections:
        raise CampaignEvidenceError("scored rejected trial cannot enter selection")
    for event in events:
        if event.stage == "control.annotation" and (
            event.status is not ExperimentStatus.SUCCESS
            or not starts[0].sequence < event.sequence < terminal[0].sequence
            or set(event.payload) != {"candidate_id", "actor", "note_hash"}
            or not isinstance(event.payload.get("actor"), str)
            or not event.payload["actor"].strip()
            or not isinstance(event.payload.get("note_hash"), str)
            or len(event.payload["note_hash"]) != 64
            or any(char not in "0123456789abcdef" for char in event.payload["note_hash"])
        ):
            raise CampaignEvidenceError("trial annotation chronology mismatch")
        if event.stage == "human.freeze":
            payload = event.payload
            body = {
                key: value
                for key, value in payload.items()
                if key not in {"freeze_hash", "frozen", "promotion_allowed"}
            }
            if (
                len(selections) != 1
                or event.status is not ExperimentStatus.FROZEN
                or event.sequence <= selections[0].sequence
                or payload.get("family_id") != family.family_id
                or payload.get("optimization_result_hash") != result["result_hash"]
                or payload.get("freeze_hash") != canonical_hash(body)
                or payload.get("frozen") is not True
                or payload.get("promotion_allowed") is not False
            ):
                raise CampaignEvidenceError("trial freeze does not bind exact evaluated result")


def load_campaign_m6_evidence(
    *,
    registry: ExperimentRegistry,
    campaign_id: str,
    bundle_paths: Sequence[str | Path],
    artifacts: Sequence[StrategyArtifact],
) -> VerifiedCampaignEvidence:
    """Require all historical executions, retaining duplicate strategies as distinct trials."""
    snapshot = registry.campaign_snapshot(campaign_id)
    if not snapshot.claims:
        raise CampaignEvidenceError("campaign has no executed trials")
    if any(claim.stage != "candidate" for claim in snapshot.claims):
        raise CampaignEvidenceError(
            "campaign includes non-M6 or incomparable stages; full statistics BLOCKED"
        )
    verified_artifacts = {}
    for artifact in artifacts:
        verified = strategy_artifact_from_dict(artifact.to_dict())
        if verified.artifact_hash in verified_artifacts:
            raise CampaignEvidenceError("duplicate artifact input")
        verified_artifacts[verified.artifact_hash] = verified
    runs = {}
    for path in bundle_paths:
        loaded = _load_run(path, snapshot, verified_artifacts)
        key = (loaded[0].family_id, loaded[1])
        if key in runs:
            raise CampaignEvidenceError("duplicate evidence bundle for one family/run")
        runs[key] = loaded
    required = {(claim.family_id, claim.run_id) for claim in snapshot.claims}
    if set(runs) != required:
        raise CampaignEvidenceError(
            "full campaign requires exact evidence for every historical family/run"
        )
    candidates, trials, active, hashes = [], [], {}, []
    common = None
    calendars = {}
    for key, (family, run_id, result, run, traces, definitions, bundle_hash) in sorted(
        runs.items()
    ):
        claims = {
            claim.attempt_number: claim
            for claim in snapshot.claims
            if (claim.family_id, claim.run_id) == key
        }
        if set(claims) != {item["attempt_number"] for item in result["outcomes"]}:
            raise CampaignEvidenceError(
                "result omits campaign claims or contains unclaimed executions"
            )
        contract = result["run_contract"]
        comparison = {
            "data_snapshot": result["data_snapshot"],
            "train_window": contract["train_window"],
            "validation_window": contract["validation_window"],
            "benchmark": contract["benchmark"],
            "cost_config": contract["cost_config"],
            "execution_policy": run["execution_policy"],
            "universe": run["universe"],
        }
        if common is not None and common != comparison:
            raise CampaignEvidenceError(
                "campaign trials use different data/calendars/benchmark/cost/universe"
            )
        common = comparison
        hashes.append(bundle_hash)
        for outcome in result["outcomes"]:
            claim = claims[outcome["attempt_number"]]
            _check_trial_history(snapshot, family, run_id, result, outcome, claim)
            original_id = outcome["candidate_id"]
            stages = _mapping(traces.get(original_id), "trial curves")
            if set(stages) != {"train", "validation"}:
                raise CampaignEvidenceError(
                    "trial lacks train/validation evidence; cannot drop failed trial"
                )
            validation_active = None
            for stage in ("train", "validation"):
                dates, benchmark, values = _curve(
                    stages[stage], DateWindow(**contract[f"{stage}_window"]), stage
                )
                if stage in calendars and calendars[stage] != (dates, benchmark):
                    raise CampaignEvidenceError(
                        "campaign curves do not share exact stage calendar/benchmark"
                    )
                calendars[stage] = (dates, benchmark)
                if stage == "validation":
                    validation_active = values
            original = definitions[original_id]
            trial_identity = {**claim.to_dict(), "candidate_id": original_id}
            alias = OptimizationCandidate(
                kind=original.candidate.kind,
                payload={
                    **original.candidate.to_dict()["payload"],
                    "campaign_trial": trial_identity,
                },
                parent_candidate_id=original_id,
            )
            trial_id = alias.candidate_id
            candidates.append(UnifiedStrategyCandidate(alias, original.strategy_factory))
            trials.append(
                {
                    **trial_identity,
                    "trial_id": trial_id,
                    "status": outcome["status"],
                    "result_hash": result["result_hash"],
                    "bundle_hash": bundle_hash,
                }
            )
            active[trial_id] = validation_active
    if len(trials) != snapshot.trial_count:
        raise CampaignEvidenceError(
            "trial count differs from authoritative campaign qualifications"
        )
    current = registry.campaign_snapshot(campaign_id)
    if (current.history_hash, current.ledger_head_hash) != (
        snapshot.history_hash,
        snapshot.ledger_head_hash,
    ):
        raise CampaignEvidenceError("campaign history changed during evidence verification")
    first = next(iter(runs.values()))
    return VerifiedCampaignEvidence(
        snapshot,
        tuple(candidates),
        tuple(trials),
        first[2]["run_contract"],
        first[3],
        first[2]["data_snapshot"],
        pd.DataFrame(active),
        tuple(hashes),
    )
