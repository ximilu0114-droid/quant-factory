"""Tests for the M0 protocol runtime gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.research_protocol import (
    BacktestKernel,
    Benchmark,
    CostProfile,
    ExecutionTiming,
    LiquidityFloor,
    OOSWindow,
    PromotionGate,
    ResearchProtocol,
    RunBlockedError,
    RunMode,
    RunPurpose,
    TrialBudget,
    TurnoverCap,
    WebDeploymentScope,
    assign_version,
    authorize_run,
    execute_authorized,
    to_yaml,
)
from src.research_protocol.io import write_draft


def _decided_protocol() -> ResearchProtocol:
    return ResearchProtocol(
        author="owner",
        backtest_kernel=BacktestKernel.SELF_BUILT.value,
        asset_scope="a_share_equity",
        default_universe="point_in_time_index",
        benchmark=Benchmark(code="000300.SH", total_return=True, risk_free_code="cash"),
        gross_exposure_cap=1.0,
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
        cost=CostProfile(
            commission_bps=1.5,
            commission_min=5.0,
            stamp_tax_bps=10.0,
            transfer_fee_bps=0.1,
            slippage_bps=10.0,
            impact_enabled=True,
            stress_multiplier=2.0,
        ),
        execution=ExecutionTiming(
            signal_decision_time="close",
            execution_time="open_next",
        ),
        trial_budget=TrialBudget(
            max_candidates=200,
            max_wallclock_seconds=3600,
            max_family_size=50,
        ),
        promotion_gate=PromotionGate(
            min_wf_robustness=0.6,
            min_cpcv_ci_low=0.0,
            max_holm_p_adjusted=0.05,
            min_param_plateau=0.4,
            min_locked_oos_effective_n=60,
            significance_alpha=0.05,
            min_statistical_power=0.8,
        ),
    )


def _write_protocol(tmp_path: Path, protocol: ResearchProtocol) -> Path:
    path = tmp_path / "protocol.yaml"
    to_yaml(protocol, path)
    return path


def _write_draft(tmp_path: Path) -> Path:
    return write_draft(
        ResearchProtocol(cost=CostProfile(impact_enabled=True)), tmp_path / "draft.yaml"
    )


def test_blocked_before_protocol_io_or_payload_callback(tmp_path: Path):
    called = {"loader": 0, "payload": 0}

    def loader(_: Path) -> ResearchProtocol:
        called["loader"] += 1
        return ResearchProtocol(cost=CostProfile(impact_enabled=True))

    def payload(_):
        called["payload"] += 1

    with pytest.raises(RunBlockedError, match=r"\[BLOCKED\].*尚未支持"):
        execute_authorized(
            payload,
            mode=RunMode.RESEARCH,
            purpose=RunPurpose.BACKTEST,
            explicit_protocol=False,
            protocol_path=tmp_path / "unused.yaml",
            protocol_loader=loader,
        )

    assert called == {"loader": 0, "payload": 0}


def test_draft_protocol_is_blocked_for_research_before_payload(tmp_path: Path):
    draft_path = _write_draft(tmp_path)
    payload_called = False

    def payload(_):
        nonlocal payload_called
        payload_called = True

    with pytest.raises(RunBlockedError, match=r"\[BLOCKED\].*尚未支持"):
        execute_authorized(
            payload,
            mode="research",
            purpose="backtest",
            explicit_protocol=True,
            protocol_path=draft_path,
        )

    assert payload_called is False


def test_demo_allows_structurally_valid_draft_and_returns_serializable_authorization(
    tmp_path: Path,
):
    authorization = authorize_run(
        mode=RunMode.DEMO,
        purpose=RunPurpose.GENERATE,
        protocol_path=_write_draft(tmp_path),
    )

    assert authorization.label == "DEMO"
    assert authorization.purpose == "generate"
    assert authorization.protocol_name == "default"
    manifest = authorization.to_dict()
    assert manifest["run_id"] == authorization.run_id
    assert manifest["requested_run_mode"] == "demo"
    assert manifest["credibility"] == "DEMO"
    assert manifest["protocol"]["content_hash"] == ""
    assert len(manifest["protocol"]["provenance_hash"]) == 64
    assert manifest["protocol"]["provenance_hash"] == authorization.protocol_provenance_hash
    assert manifest["data_boundary"] == {"locked_oos_start": None}
    assert manifest["blocked_reasons"] == []


def test_demo_data_pull_does_not_require_a_global_locked_oos_date(tmp_path: Path):
    authorization = authorize_run(
        mode=RunMode.DEMO,
        purpose=RunPurpose.DATA_PULL,
        protocol_path=_write_draft(tmp_path),
        start="2026-08-04",
        end="2026-08-05",
    )

    assert authorization.label == "DEMO"
    assert authorization.locked_oos_start is None


def test_demo_still_rejects_an_inverted_range_before_oos_is_selected(tmp_path: Path):
    with pytest.raises(RunBlockedError, match=r"\[BLOCKED\].*start 不得晚于 end"):
        authorize_run(
            mode=RunMode.DEMO,
            purpose=RunPurpose.DATA_PULL,
            protocol_path=_write_draft(tmp_path),
            start="2026-08-05",
            end="2026-08-04",
        )


@pytest.mark.parametrize("field,value", [("start", "2024-01-02"), ("end", "2024-01-02")])
@pytest.mark.parametrize("purpose", [RunPurpose.OPTIMIZE, RunPurpose.DATA_PULL])
def test_range_touching_locked_oos_is_blocked_without_clipping(
    tmp_path: Path, field: str, value: str, purpose: RunPurpose
):
    path = _write_protocol(tmp_path, assign_version(_decided_protocol(), author="owner"))
    kwargs = {field: value}

    with pytest.raises(RunBlockedError, match=r"\[BLOCKED\].*锁定 OOS.*禁止自动裁切"):
        authorize_run(
            mode="demo",
            purpose=purpose,
            protocol_path=path,
            **kwargs,
        )


def test_research_capability_false_blocks_before_protocol_io(tmp_path: Path):
    attempted = False

    def loader(_: Path) -> ResearchProtocol:
        nonlocal attempted
        attempted = True
        return _decided_protocol()

    with pytest.raises(RunBlockedError, match=r"\[BLOCKED\].*尚未支持"):
        authorize_run(
            mode="research",
            purpose="anti_overfit",
            explicit_protocol=True,
            protocol_path=tmp_path / "unused.yaml",
            protocol_loader=loader,
            research_capable=False,
        )

    assert attempted is False


def test_library_cannot_self_grant_research_with_sealed_protocol(tmp_path: Path):
    path = _write_protocol(tmp_path, assign_version(_decided_protocol(), author="owner"))

    with pytest.raises(RunBlockedError, match=r"\[BLOCKED\].*自行授予"):
        authorize_run(
            mode="research",
            purpose="backtest",
            explicit_protocol=True,
            protocol_path=path,
            research_capable=True,
        )
