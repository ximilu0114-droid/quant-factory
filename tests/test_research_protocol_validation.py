"""M0 ResearchProtocol structural and fail-closed gate tests."""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.research_protocol import (
    BacktestKernel,
    Benchmark,
    CostProfile,
    ExecutionTiming,
    HumanApproval,
    LiquidityFloor,
    OOSWindow,
    PromotionGate,
    ProtocolValidationError,
    ResearchProtocol,
    TrialBudget,
    TurnoverCap,
    WebDeploymentScope,
    assert_research_ready,
    assert_valid_protocol,
    assign_version,
    validate_protocol,
)


def _decided_protocol() -> ResearchProtocol:
    return ResearchProtocol(
        author="owner",
        backtest_kernel=BacktestKernel.SELF_BUILT.value,
        asset_scope="a_share_common_stock",
        default_universe="point_in_time_index",
        benchmark=Benchmark(code="000300.SH", total_return=True, risk_free_code="ZERO"),
        gross_exposure_cap=0.95,
        single_name_weight_cap=0.10,
        turnover_cap=TurnoverCap(daily_max=0.20, annual_max=20.0),
        liquidity_floor=LiquidityFloor(
            min_avg_daily_amount=50_000_000.0,
            max_participation_rate=0.05,
        ),
        locked_oos_window=OOSWindow(
            train_start="2018-01-02",
            train_end="2022-12-30",
            valid_end="2023-12-29",
            locked_oos_start="2024-01-02",
            locked_oos_end="2025-12-31",
            min_effective_n=120,
        ),
        web_deployment_scope=WebDeploymentScope.LOCAL_ONLY.value,
        execution=ExecutionTiming(
            signal_decision_time="close",
            execution_time="open_next",
        ),
        cost=CostProfile(
            commission_bps=1.5,
            commission_min=5.0,
            stamp_tax_bps=5.0,
            transfer_fee_bps=0.1,
            slippage_bps=10.0,
            impact_enabled=True,
            stress_multiplier=2.0,
        ),
        trial_budget=TrialBudget(
            max_candidates=200,
            max_wallclock_seconds=3600,
            max_family_size=50,
        ),
        promotion_gate=PromotionGate(
            min_wf_robustness=0.6,
            min_cpcv_ci_low=-0.2,
            max_holm_p_adjusted=0.05,
            min_param_plateau=0.4,
            min_locked_oos_effective_n=60,
            significance_alpha=0.05,
            min_statistical_power=0.8,
        ),
    )


def test_default_draft_is_structurally_valid_but_not_research_ready():
    protocol = ResearchProtocol()
    assert_valid_protocol(protocol)
    with pytest.raises(ProtocolValidationError) as exc_info:
        assert_research_ready(protocol)
    message = str(exc_info.value)
    assert "TBD-USER" in message
    assert "author" in message


def test_qlib_native_kernel_is_rejected_after_architecture_decision() -> None:
    issues = validate_protocol(
        ResearchProtocol(backtest_kernel="qlib_native"),
        require_decided=False,
    )

    assert any(
        issue.path == "backtest_kernel" and "self_built" in issue.message for issue in issues
    )


def test_decided_sealed_protocol_is_research_ready():
    protocol = assign_version(_decided_protocol(), author="owner")
    assert_research_ready(protocol)


def test_research_gate_rejects_unsealed_protocol():
    protocol = _decided_protocol()
    with pytest.raises(ProtocolValidationError, match="已封存"):
        assert_research_ready(protocol)


def test_validation_rejects_invalid_ranges_and_project_boundaries():
    protocol = replace(
        _decided_protocol(),
        tushare_credit_limit=3000,
        no_leverage=False,
        single_name_weight_cap=1.5,
        locked_oos_window=OOSWindow(
            train_start="2024-01-01",
            train_end="2023-01-01",
            valid_end="2023-06-01",
            locked_oos_start="2023-07-01",
            locked_oos_end="2023-12-01",
            min_effective_n=0,
        ),
    )
    issues = validate_protocol(protocol)
    paths = {issue.path for issue in issues}
    assert "tushare_credit_limit" in paths
    assert "no_leverage" in paths
    assert "single_name_weight_cap" in paths
    assert "locked_oos_window" in paths
    assert "locked_oos_window.min_effective_n" in paths


def test_validation_blocks_same_close_signal_and_fill():
    protocol = replace(
        _decided_protocol(),
        execution=ExecutionTiming(
            signal_decision_time="close",
            execution_time="close",
        ),
    )
    issues = validate_protocol(protocol)
    assert any(issue.path == "execution" and "同一收盘价" in issue.message for issue in issues)


def test_validation_requires_local_web_scope():
    protocol = replace(_decided_protocol(), web_deployment_scope="public")
    issues = validate_protocol(protocol)
    assert any(issue.path == "web_deployment_scope" for issue in issues)


def test_validation_keeps_forward_and_external_fidelity_validation_out_of_scope() -> None:
    protocol = replace(
        _decided_protocol(),
        human_approval=HumanApproval(
            internal_forward_observation_required=True,
            external_fidelity_validation_required=True,
        ),
    )

    paths = {issue.path for issue in validate_protocol(protocol)}

    assert "human_approval.internal_forward_observation_required" in paths
    assert "human_approval.external_fidelity_validation_required" in paths


def test_validation_rejects_unsafe_name_and_unhashable_choice_cleanly():
    protocol = replace(
        _decided_protocol(),
        name="../escape",
        web_deployment_scope=["local_only"],  # type: ignore[arg-type]
    )

    issues = validate_protocol(protocol)

    assert any(issue.path == "name" for issue in issues)
    assert any(issue.path == "web_deployment_scope" for issue in issues)
