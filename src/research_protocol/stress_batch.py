"""Finite owner-signed M7 scenarios derived from a verified frozen candidate."""

from __future__ import annotations

from dataclasses import asdict, fields, replace

from src.anti_overfit.m7_artifact_replay import M7ReplayPolicy, _scenario_cost
from src.backtest.costs import CostConfig

from . import execution_contract as single
from .runtime import RunBlockedError


def _fail(reason):
    raise RunBlockedError("signed M7 stress batch: " + reason)


def stress_profiles(plan):
    """Return the complete precommitted baseline, cost and capacity grid."""
    from .batch_execution_contract import batch_execution_item_from_dict

    single._exact(
        plan,
        {
            "schema_version",
            "source_batch_request_hash",
            "selected_candidate_id",
            "source_items",
            "policy",
        },
        "M7 stress plan",
    )
    if plan["schema_version"] != "quantfactory.m7-stress-plan.v1":
        _fail("unsupported stress plan")
    single._sha(plan["source_batch_request_hash"], "source_batch_request_hash")
    single._identifier(plan["selected_candidate_id"], "selected_candidate_id")
    single._exact(plan["policy"], {f.name for f in fields(M7ReplayPolicy)}, "M7 policy")
    policy = M7ReplayPolicy(**single._plain(plan["policy"]))
    for name in (
        "minimum_fill_ratio",
        "maximum_family_reality_check_p_value",
        "maximum_pbo_probability",
        "minimum_deflated_sharpe_probability",
    ):
        value = getattr(policy, name)
        single._number(value, name)
        if not 0 <= value <= 1:
            _fail(name + " must be within [0, 1]")
    for name in (
        "maximum_capacity_return_degradation",
        "maximum_perturbation_return_degradation",
        "maximum_allowed_improvement",
    ):
        value = getattr(policy, name)
        single._number(value, name)
        if value < 0:
            _fail(name + " must be nonnegative")
    single._number(policy.confidence_level, "confidence_level")
    if not 0 < policy.confidence_level < 1:
        _fail("confidence_level must be within (0, 1)")
    single._number(policy.expected_block_length, "expected_block_length", positive=True)
    if policy.expected_block_length < 1:
        _fail("expected_block_length must be at least one")
    for name in ("n_resamples", "trading_days_per_year", "pbo_blocks", "pbo_max_combinations"):
        if type(getattr(policy, name)) is not int or getattr(policy, name) < 1:
            _fail(name + " must be a positive integer")
    if policy.n_resamples < 2:
        _fail("n_resamples must be at least two")
    if (
        policy.pbo_blocks < 4
        or policy.pbo_blocks % 2
        or policy.pbo_selection_metric not in {"sharpe", "mean"}
    ):
        _fail("invalid PBO block count or selection metric")
    if type(policy.seed) is not int or policy.seed < 0:
        _fail("seed must be a nonnegative integer")
    if not isinstance(plan["source_items"], (list, tuple)) or not plan["source_items"]:
        _fail("complete source validation items required")
    sources = tuple(batch_execution_item_from_dict(value) for value in plan["source_items"])
    if any(
        item.stage != "validation" or item.candidate_id != plan["selected_candidate_id"]
        for item in sources
    ):
        _fail("source catalogue must contain only the frozen candidate validation windows")
    if len({item.window_id for item in sources}) != len(sources):
        _fail("duplicate source window")
    base = sources[0].execution
    if (
        single.execution_contract_hash(policy.to_dict())
        != base.campaign_identity["analysis_policy_hash"]
    ):
        _fail("M7 policy differs from precommitted campaign")
    for values, label in (
        (policy.capacity_aums, "AUM"),
        (policy.participation_rates, "participation"),
    ):
        if not isinstance(values, (tuple, list)) or not values or len(set(values)) != len(values):
            _fail("explicit nonempty unique " + label + " grid required")
        for value in values:
            single._number(value, label, positive=True)
    if (
        list(policy.capacity_aums) != sorted(policy.capacity_aums)
        or policy.capacity_aums[0] != base.init_cash
    ):
        _fail("capacity AUM grid must start at original capital and strictly increase")
    if any(
        rate > base.risk_policy["max_participation_rate"] for rate in policy.participation_rates
    ):
        _fail("capacity execution cap may not exceed signed risk cap")
    single._number(policy.cost_stress_multiplier, "cost_stress_multiplier", positive=True)
    if policy.cost_stress_multiplier <= 1:
        _fail("cost stress must increase costs")
    if type(policy.max_total_replays) is not int or policy.max_total_replays < 1:
        _fail("explicit M7 replay budget required")
    count = len(sources) * (2 + len(policy.capacity_aums) * len(policy.participation_rates))
    if count > policy.max_total_replays:
        _fail("complete stress grid exceeds precommitted M7 replay budget")
    profiles = []
    for source in sources:
        cost = CostConfig(**dict(source.execution.cost_config))
        if (
            source.execution.init_cash,
            dict(source.execution.cost_config),
            source.execution.artifact_hash,
            dict(source.execution.parameters),
        ) != (base.init_cash, dict(base.cost_config), base.artifact_hash, dict(base.parameters)):
            _fail("source validation windows use incomparable candidate settings")
        for name, aum, rate, multiplier in (
            ("baseline", base.init_cash, cost.volume_participation, 1.0),
            ("cost", base.init_cash, cost.volume_participation, policy.cost_stress_multiplier),
            *(
                (f"capacity-{a}-{r}", aum, rate, 1.0)
                for a, aum in enumerate(policy.capacity_aums)
                for r, rate in enumerate(policy.participation_rates)
            ),
        ):
            profile = {
                "source_window_id": source.window_id,
                "kind": name,
                "init_cash": aum,
                "cost_config": asdict(
                    _scenario_cost(cost, participation=rate, multiplier=multiplier)
                ),
            }
            profiles.append((single.execution_contract_hash(profile), source, profile))
    return profiles


def validate_stress_catalogue(request):
    """No adaptive additions or changes beyond the exact signed scenario derivation."""
    profiles = stress_profiles(request.stress_plan)
    if len(profiles) != len(request.items):
        _fail("missing or extra stress executions")
    first = request.items[0].execution
    contexts = {
        "run_id",
        "actor",
        "data_approval_request_hash",
        "expected_ledger_head_hash",
        "expected_campaign_history_hash",
        "nonce",
        "expires_at",
        "attempt_number",
    }
    for index, (item, (scenario_id, source, profile)) in enumerate(
        zip(request.items, profiles, strict=True)
    ):
        if (item.stage, item.window_id, item.candidate_id, single._plain(item.artifact)) != (
            "stress",
            scenario_id,
            source.candidate_id,
            single._plain(source.artifact),
        ):
            _fail("scenario catalogue differs from declared derivation")
        expected = source.execution.to_dict()
        for name in contexts:
            expected[name] = getattr(first, name)
        expected.update(
            init_cash=profile["init_cash"],
            cost_config=profile["cost_config"],
            attempt_number=first.attempt_number + index,
            nonce=single.execution_contract_hash(
                {
                    "batch_id": request.batch_id,
                    "scenario_id": scenario_id,
                    "anchor_nonce": request.stress_plan["source_batch_request_hash"],
                }
            ),
        )
        if item.execution.to_dict() != expected:
            _fail("execution changed outside its fixed stress profile")


def assert_stress_source(request, source_evidence, *, ledger_head=None, campaign_history=None):
    from .batch_evidence import assert_verified_batch_evidence

    assert_verified_batch_evidence(source_evidence)
    source = source_evidence.to_dict()
    plan = request.stress_plan
    if plan is None or source["batch_request_hash"] != plan["source_batch_request_hash"]:
        _fail("verified source batch differs from stress plan")
    if source["execution_count"] + len(request.items) > plan["policy"]["max_total_replays"]:
        _fail("source and stress executions exceed the precommitted M7 replay budget")
    if ledger_head is not None and (
        source["current_ledger_head_hash"],
        source["current_campaign_history_hash"],
    ) != (ledger_head, campaign_history):
        _fail("source receipt is stale against the current campaign")
    selected = next(
        (item["candidate_id"] for item in source["ranking"] if item["eligible_for_dev_ranking"]),
        None,
    )
    if selected is None or selected != plan["selected_candidate_id"]:
        _fail("stress must use the frozen source ranking winner")
    expected = [
        item
        for item in source["signed_catalogue"]["request"]["items"]
        if item["candidate_id"] == selected and item["stage"] == "validation"
    ]
    if expected != single._plain(plan["source_items"]):
        _fail("source windows/artifacts/settings were replaced")
    if (
        source["signed_catalogue"]["request"]["execution_engine_identity_hash"]
        != request.execution_engine_identity_hash
    ):
        _fail("stress and source must use the same execution engine")


def build_stress_batch_request(
    *, batch_id, source_evidence, execution_template, policy, evaluation_policy
):
    """Prepare the full unsigned catalogue; signing and execution remain separate."""
    from .batch_evidence import assert_verified_batch_evidence
    from .batch_execution_contract import BatchExecutionItem, ResearchBatchExecutionRequest
    from .execution import execution_engine_identity

    assert_verified_batch_evidence(source_evidence)
    source = source_evidence.to_dict()
    selected = next(
        (item["candidate_id"] for item in source["ranking"] if item["eligible_for_dev_ranking"]),
        None,
    )
    if selected is None:
        _fail("no eligible source candidate")
    plan = {
        "schema_version": "quantfactory.m7-stress-plan.v1",
        "source_batch_request_hash": source["batch_request_hash"],
        "selected_candidate_id": selected,
        "source_items": [
            item
            for item in source["signed_catalogue"]["request"]["items"]
            if item["candidate_id"] == selected and item["stage"] == "validation"
        ],
        "policy": policy.to_dict(),
    }
    items = []
    for index, (scenario_id, item, profile) in enumerate(stress_profiles(plan)):
        request = replace(
            execution_template,
            init_cash=profile["init_cash"],
            cost_config=profile["cost_config"],
            score_window=item.execution.score_window,
            warmup_window=item.execution.warmup_window,
            account_replay_window=item.execution.account_replay_window,
            attempt_number=execution_template.attempt_number + index,
            nonce=single.execution_contract_hash(
                {
                    "batch_id": batch_id,
                    "scenario_id": scenario_id,
                    "anchor_nonce": plan["source_batch_request_hash"],
                }
            ),
        )
        items.append(BatchExecutionItem(selected, scenario_id, "stress", item.artifact, request))
    result = ResearchBatchExecutionRequest(
        batch_id,
        tuple(items),
        len(items),
        evaluation_policy,
        single.execution_contract_hash(execution_engine_identity()),
        stress_plan=plan,
    )
    assert_stress_source(
        result,
        source_evidence,
        ledger_head=execution_template.expected_ledger_head_hash,
        campaign_history=execution_template.expected_campaign_history_hash,
    )
    return result
