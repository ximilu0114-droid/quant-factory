from __future__ import annotations

from argparse import ArgumentTypeError, Namespace

import pytest

from scripts import m7_snapshot_replay as replay


def test_candidate_contract_is_explicit_and_ordered() -> None:
    candidate = replay._candidate("candidate-a:5:20:5")

    assert candidate.to_dict() == {
        "candidate_id": "candidate-a",
        "short_window": 5,
        "long_window": 20,
        "top_n": 5,
    }
    with pytest.raises(ArgumentTypeError, match="short_window"):
        replay._candidate("candidate-b:20:5:5")


def test_m7_policy_arguments_have_no_research_defaults() -> None:
    parser = replay._parser()
    actions = {action.dest: action for action in parser._actions}
    explicit_policy_fields = {
        "candidate",
        "selected_candidate",
        "commission_rate",
        "commission_min",
        "slippage",
        "volume_cap",
        "corporate_actions",
        "unknown_st_policy",
        "baseline_aum",
        "capacity_aums",
        "participation_rates",
        "minimum_fill_ratio",
        "maximum_capacity_return_degradation",
        "cost_stress_multiplier",
        "maximum_perturbation_return_degradation",
        "maximum_allowed_improvement",
        "n_resamples",
        "expected_block_length",
        "confidence_level",
        "trading_days_per_year",
        "seed",
        "pbo_blocks",
        "pbo_selection_metric",
        "pbo_max_combinations",
        "maximum_family_reality_check_p_value",
        "maximum_pbo_probability",
        "minimum_deflated_sharpe_probability",
    }

    assert all(actions[field].required for field in explicit_policy_fields)


def test_cost_stress_scales_only_declared_cost_inputs() -> None:
    args = Namespace(
        commission_rate=0.00015,
        commission_min=5.0,
        slippage=0.001,
        volume_cap=0.1,
    )

    baseline = replay._cost_config(args, multiplier=1.0, participation=0.1)
    stressed = replay._cost_config(args, multiplier=2.0, participation=0.05)

    assert stressed.commission_rate == baseline.commission_rate * 2
    assert stressed.commission_min == baseline.commission_min * 2
    assert stressed.slippage_rate == baseline.slippage_rate * 2
    assert stressed.volume_participation == 0.05
    assert stressed.stamp_tax_mode == baseline.stamp_tax_mode == "historical"
    assert stressed.transfer_fee_mode == baseline.transfer_fee_mode == "historical"
