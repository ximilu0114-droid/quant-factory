"""Assess signed stress receipts from full ledgers without re-executing strategies."""

from collections import defaultdict
from dataclasses import replace

from src.anti_overfit.capacity_replay import CapacityReplayObservation, evaluate_capacity_replay
from src.anti_overfit.capacity_surface import (
    CapacitySurfaceReport,
    CapacitySurfaceScenario,
    CapacitySurfaceSlice,
    _scenario_hash,
)
from src.anti_overfit.m7_gate import evaluate_m7_engineering_gate
from src.anti_overfit.perturbation import (
    PerturbationObservation,
    PerturbationSpec,
    evaluate_perturbation_matrix,
)
from src.experiments.campaign_evidence import CampaignEvidenceError, canonical_hash
from src.research_protocol.batch_execution_contract import (
    research_batch_execution_request_from_dict,
)
from src.research_protocol.stress_batch import assert_stress_source, stress_profiles


def reconcile_stress_sources(evidences):
    """Require the original source receipt and byte-identical baseline reproduction."""
    by_request = {e.to_dict()["batch_request_hash"]: e for e in evidences}
    results, used = [], set()
    for evidence in evidences:
        receipt = evidence.to_dict()
        raw_request = receipt["signed_catalogue"]["request"]
        if raw_request.get("stress_plan") is None:
            continue
        request = research_batch_execution_request_from_dict(raw_request)
        source_hash = request.stress_plan["source_batch_request_hash"]
        if source_hash not in by_request or source_hash in used:
            raise CampaignEvidenceError(
                "stress requires one original source batch, with no repeated stress selection"
            )
        source = by_request[source_hash]
        assert_stress_source(request, source)
        if (
            source.to_dict()["current_ledger_head_hash"],
            source.to_dict()["current_campaign_history_hash"],
        ) != (receipt["current_ledger_head_hash"], receipt["current_campaign_history_hash"]):
            raise CampaignEvidenceError("stress/source receipts must share current history")
        source_claims = {
            item["window_id"]: claim
            for item, claim in zip(
                source.to_dict()["signed_catalogue"]["request"]["items"],
                source.to_dict()["execution_claims"],
                strict=True,
            )
            if item["stage"] == "validation"
            and item["candidate_id"] == request.stress_plan["selected_candidate_id"]
        }
        profiles = stress_profiles(request.stress_plan)
        if len(profiles) != len(receipt["execution_observations"]):
            raise CampaignEvidenceError("stress observations incomplete")
        for index, ((_, item, profile), obs) in enumerate(
            zip(profiles, receipt["execution_observations"], strict=True)
        ):
            if (
                obs["catalogue_index"] != index
                or obs["ledger_hash"] != receipt["execution_claims"][index]["ledger_hash"]
            ):
                raise CampaignEvidenceError("stress observation claim mapping differs")
            if (
                profile["kind"] == "baseline"
                and obs["ledger_hash"] != source_claims[item.window_id]["ledger_hash"]
            ):
                raise CampaignEvidenceError(
                    "stress baseline did not reproduce original complete ledger"
                )
        used.add(source_hash)
        results.append((receipt, source.to_dict(), profiles))
    return results


def assess_certified_stress(reconciled, policy, *, family=None, pbo=None):
    """Apply each fixed threshold per window; no averaging away a failed window."""
    reports = []
    for receipt, source, profiles in reconciled:
        candidate = receipt["signed_catalogue"]["request"]["stress_plan"]["selected_candidate_id"]
        hypothesis = canonical_hash(
            {"batch_contract_hash": source["batch_contract_hash"], "candidate_id": candidate}
        )
        windows = defaultdict(list)
        for profile, obs in zip(profiles, receipt["execution_observations"], strict=True):
            windows[profile[1].window_id].append((profile, obs))
        for window_id, rows in windows.items():
            result = {
                "source_batch_request_hash": source["batch_request_hash"],
                "candidate_id": candidate,
                "hypothesis_id": hypothesis,
                "source_window_id": window_id,
                "perturbation": None,
                "capacity_surface": None,
                "m7_gate": None,
                "blockers": [],
            }
            try:
                perturbations = []
                for (scenario_id, _, profile), obs in rows[:2]:
                    baseline = profile["kind"] == "baseline"
                    perturbations.append(
                        PerturbationObservation(
                            PerturbationSpec(
                                scenario_id,
                                "baseline" if baseline else "cost",
                                0.0 if baseline else policy.cost_stress_multiplier - 1,
                                canonical_hash(profile["cost_config"]),
                            ),
                            **{
                                name: obs[name]
                                for name in (
                                    "total_return",
                                    "max_drawdown",
                                    "total_cost",
                                    "requested_shares",
                                    "dealt_shares",
                                    "ledger_hash",
                                )
                            },
                        )
                    )
                perturbation = evaluate_perturbation_matrix(
                    perturbations,
                    candidate_id=hypothesis,
                    baseline_scenario_id=perturbations[0].spec.scenario_id,
                    required_dimensions=("cost",),
                    maximum_return_degradation={
                        "cost": policy.maximum_perturbation_return_degradation
                    },
                    maximum_allowed_improvement=policy.maximum_allowed_improvement,
                )
                result["perturbation"] = perturbation.to_dict()
                slices = []
                # Bind the exact certified universe and its data scope, without adding a liquidity filter.
                universe_hash = canonical_hash(source["source_identity"])
                for rate in sorted(policy.participation_rates):
                    scenario = CapacitySurfaceScenario(
                        rate,
                        0.0,
                        universe_hash,
                        _scenario_hash(
                            participation_rate=rate,
                            liquidity_floor=0.0,
                            universe_hash=universe_hash,
                        ),
                    )
                    observations = []
                    for (_, _, profile), obs in rows[2:]:
                        if profile["cost_config"]["volume_participation"] != rate:
                            continue
                        observations.append(
                            CapacityReplayObservation(
                                aum=profile["init_cash"],
                                scenario_hash=scenario.scenario_hash,
                                **{
                                    name: obs[name]
                                    for name in (
                                        "total_return",
                                        "requested_shares",
                                        "dealt_shares",
                                        "total_cost",
                                        "trade_count",
                                        "order_count",
                                        "rejected_order_count",
                                        "partial_order_count",
                                        "ledger_hash",
                                    )
                                },
                            )
                        )
                    capacity = evaluate_capacity_replay(
                        observations,
                        baseline_aum=policy.capacity_aums[0],
                        minimum_quantity_fill_ratio=policy.minimum_fill_ratio,
                        maximum_return_degradation=policy.maximum_capacity_return_degradation,
                    )
                    slices.append(CapacitySurfaceSlice(scenario, capacity))
                surface = CapacitySurfaceReport(
                    hypothesis,
                    policy.capacity_aums[0],
                    tuple(policy.capacity_aums),
                    tuple(sorted(policy.participation_rates)),
                    (0.0,),
                    len(rows) - 2,
                    sum(s.capacity.return_improvement_observed for s in slices),
                    sum(
                        s.capacity.capacity_status == "INDETERMINATE_NON_MONOTONIC" for s in slices
                    ),
                    tuple(slices),
                    "",
                )
                body = {
                    k: v
                    for k, v in surface.to_dict().items()
                    if k not in {"report_hash", "research_ready", "blockers"}
                }
                surface = replace(surface, report_hash=canonical_hash(body))
                result["capacity_surface"] = surface.to_dict()
                if family is not None and pbo is not None:
                    gate = evaluate_m7_engineering_gate(
                        family,
                        pbo,
                        perturbation,
                        surface,
                        candidate_id=hypothesis,
                        maximum_family_reality_check_p_value=policy.maximum_family_reality_check_p_value,
                        maximum_pbo_probability=policy.maximum_pbo_probability,
                        minimum_deflated_sharpe_probability=policy.minimum_deflated_sharpe_probability,
                    )
                    result["m7_gate"] = gate.to_dict()
                    result["blockers"].extend(gate.blockers)
                else:
                    result["blockers"].append("complete_family_statistics_required")
            except ValueError as error:
                result["blockers"].append("stress_evidence_insufficient: " + str(error))
            reports.append(result)
    return reports
