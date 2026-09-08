"""Recompute M7 assessments under the recorded policy; never execute market data."""

from dataclasses import asdict, fields

from src.anti_overfit.capacity_replay import CapacityReplayObservation, evaluate_capacity_replay
from src.anti_overfit.capacity_surface import (
    CapacitySurfaceReport,
    CapacitySurfaceScenario,
    CapacitySurfaceSlice,
    _scenario_hash,
)
from src.anti_overfit.m7_artifact_replay import _scenario_cost
from src.anti_overfit.m7_gate import evaluate_m7_engineering_gate
from src.anti_overfit.perturbation import (
    PerturbationAssessment,
    PerturbationObservation,
    PerturbationReport,
    PerturbationSpec,
)
from src.backtest.costs import CostConfig
from src.experiments.campaign_evidence import canonical_hash

from .lifecycle import LifecycleError


def verify_campaign_m7_assessments(replay, evidence, policy, family, pbo):
    """Require exact frozen scenarios and mechanically rebuild their assessments."""
    selected = replay["selected_candidate_id"]
    base_cost = CostConfig(**evidence.run_contract["cost_config"])
    stressed = _scenario_cost(
        base_cost,
        participation=base_cost.volume_participation,
        multiplier=policy.cost_stress_multiplier,
    )
    expected_specs = {
        "baseline": PerturbationSpec(
            "baseline", "baseline", 0.0, canonical_hash(asdict(base_cost))
        ),
        "cost-stress": PerturbationSpec(
            "cost-stress",
            "cost",
            policy.cost_stress_multiplier - 1.0,
            canonical_hash(asdict(stressed)),
        ),
    }
    raw = replay["perturbation"]
    observations = []
    for item in raw["assessments"]:
        spec = PerturbationSpec(
            **{field.name: item[field.name] for field in fields(PerturbationSpec)}
        )
        if expected_specs.get(spec.scenario_id) != spec:
            raise LifecycleError("campaign perturbation changed owner-fixed cost scenario")
        observations.append(
            PerturbationObservation(
                spec,
                **{
                    field.name: item[field.name]
                    for field in fields(PerturbationObservation)
                    if field.name != "spec"
                },
            )
        )
    if len(observations) != 1 or observations[0].spec.scenario_id != "cost-stress":
        raise LifecycleError("campaign perturbation must contain the exact cost-stress observation")
    baseline_return = replay["candidate_results"][selected]["total_return"]
    observation = observations[0]
    degradation = baseline_return - observation.total_return
    improvement = observation.total_return - baseline_return > policy.maximum_allowed_improvement
    passed = degradation <= policy.maximum_perturbation_return_degradation and not improvement
    perturbation = PerturbationReport(
        selected,
        "PASSED" if passed else "BLOCKED",
        "baseline",
        baseline_return,
        ("cost",),
        policy.maximum_allowed_improvement,
        (
            PerturbationAssessment(
                observation,
                degradation,
                policy.maximum_perturbation_return_degradation,
                passed,
                improvement,
            ),
        ),
        raw["report_hash"],
    )
    if perturbation.to_dict() != raw:
        raise LifecycleError("campaign perturbation report differs from recomputed assessment")
    raw = replay["capacity_surface"]
    universe = evidence.run_manifest["universe"]
    universe_hash = (
        universe["schedule_hash"]
        if universe["mode"] != "static_pool"
        else canonical_hash(sorted(universe["members"]))
    )
    expected_scenarios = {
        rate: CapacitySurfaceScenario(
            rate,
            0.0,
            universe_hash,
            _scenario_hash(
                participation_rate=rate, liquidity_floor=0.0, universe_hash=universe_hash
            ),
        )
        for rate in policy.participation_rates
    }
    slices = []
    for item in raw["slices"]:
        scenario = CapacitySurfaceScenario(**item["scenario"])
        if expected_scenarios.get(scenario.participation_rate) != scenario:
            raise LifecycleError("campaign capacity scenario differs from fixed universe/policy")
        observations = [
            CapacityReplayObservation(
                **{field.name: value[field.name] for field in fields(CapacityReplayObservation)}
            )
            for value in item["capacity"]["assessments"]
        ]
        if sorted(obs.aum for obs in observations) != sorted(policy.capacity_aums):
            raise LifecycleError("campaign capacity AUM grid incomplete or changed")
        capacity = evaluate_capacity_replay(
            observations,
            baseline_aum=evidence.run_manifest["execution_policy"]["init_cash"],
            minimum_quantity_fill_ratio=policy.minimum_fill_ratio,
            maximum_return_degradation=policy.maximum_capacity_return_degradation,
        )
        if (
            capacity.to_dict() != item["capacity"]
            or capacity.scenario_hash != scenario.scenario_hash
        ):
            raise LifecycleError("campaign capacity report differs from recomputed assessment")
        slices.append(CapacitySurfaceSlice(scenario, capacity))
    if sorted(item.scenario.participation_rate for item in slices) != sorted(
        policy.participation_rates
    ):
        raise LifecycleError("campaign capacity participation grid incomplete or duplicated")
    surface = CapacitySurfaceReport(
        candidate_id=selected,
        baseline_aum=evidence.run_manifest["execution_policy"]["init_cash"],
        aum_grid=tuple(sorted(policy.capacity_aums)),
        participation_rates=tuple(sorted(policy.participation_rates)),
        liquidity_floors=(0.0,),
        replay_count=len(policy.capacity_aums) * len(policy.participation_rates),
        return_improvement_slice_count=sum(
            item.capacity.return_improvement_observed for item in slices
        ),
        non_monotonic_slice_count=sum(
            item.capacity.capacity_status == "INDETERMINATE_NON_MONOTONIC" for item in slices
        ),
        slices=tuple(sorted(slices, key=lambda item: item.scenario.participation_rate)),
        report_hash=raw["report_hash"],
    )
    if surface.to_dict() != raw:
        raise LifecycleError("campaign capacity surface aggregate mismatch")
    gate = evaluate_m7_engineering_gate(
        family,
        pbo,
        perturbation,
        surface,
        candidate_id=selected,
        maximum_family_reality_check_p_value=policy.maximum_family_reality_check_p_value,
        maximum_pbo_probability=policy.maximum_pbo_probability,
        minimum_deflated_sharpe_probability=policy.minimum_deflated_sharpe_probability,
    )
    if gate.to_dict() != replay["m7_gate"]:
        raise LifecycleError("campaign M7 gate differs from recomputed full evidence")
    expected_count = len(evidence.trials) + 2 + surface.replay_count
    if (
        replay["replay_count"] != expected_count
        or expected_count > policy.max_total_replays
        or replay["cost_stress_fields"] != ["commission_rate", "commission_min", "slippage_rate"]
    ):
        raise LifecycleError("campaign M7 replay count or fixed cost fields mismatch")
