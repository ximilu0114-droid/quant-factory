"""Regression coverage for ``protocol draft create`` and ``draft clone``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from cli import protocol as protocol_cli
from src.research_protocol import (
    Benchmark,
    CostProfile,
    ExecutionTiming,
    LiquidityFloor,
    OOSWindow,
    PromotionGate,
    ResearchProtocol,
    TrialBudget,
    TurnoverCap,
    from_yaml,
    to_yaml,
    write_draft,
)
from src.research_protocol.io import ProtocolIntegrityError


def _invoke(*argv: str) -> None:
    args = protocol_cli.build_parser().parse_args(list(argv))
    args.func(args)


def _template(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    template = tmp_path / "default.yaml"
    write_draft(ResearchProtocol(), template)
    monkeypatch.setattr(protocol_cli, "default_protocol_path", lambda: template)
    return template


def _sealed_source(tmp_path: Path) -> Path:
    """A complete source is needed because clone must accept sealed campaigns."""
    source = ResearchProtocol(
        name="source-campaign",
        backtest_kernel="self_built",
        asset_scope="a_share_common_stock",
        default_universe="point_in_time_hs300",
        benchmark=Benchmark(code="000300.SH", total_return=True, risk_free_code="ZERO"),
        gross_exposure_cap=0.95,
        single_name_weight_cap=0.10,
        turnover_cap=TurnoverCap(daily_max=0.20, annual_max=20.0),
        liquidity_floor=LiquidityFloor(
            min_avg_daily_amount=50_000_000.0,
            max_participation_rate=0.05,
        ),
        locked_oos_window=OOSWindow(
            train_start="2020-01-02",
            train_end="2022-12-30",
            valid_end="2023-12-29",
            locked_oos_start="2024-01-02",
            locked_oos_end="2025-12-31",
            min_effective_n=120,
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
        execution=ExecutionTiming(signal_decision_time="close", execution_time="open_next"),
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
    path = tmp_path / "source.yaml"
    return to_yaml(source, path, author="owner")


def test_draft_create_without_dates_writes_unsealed_tbd_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _template(tmp_path, monkeypatch)
    output = tmp_path / "demo.yaml"

    _invoke("draft", "create", "--name", "demo", "--output", str(output))

    draft = from_yaml(output)
    assert draft.name == "demo"
    assert draft.version == "0.0.0"
    assert draft.content_hash == draft.parent_content_hash == draft.created_at == draft.author == ""
    assert draft.backtest_kernel == "self_built"
    assert draft.locked_oos_window == OOSWindow()


def test_draft_create_with_complete_dates_writes_campaign_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _template(tmp_path, monkeypatch)
    output = tmp_path / "campaign.yaml"

    _invoke(
        "draft",
        "create",
        "--name",
        "campaign",
        "--output",
        str(output),
        "--train-start",
        "2020-01-02",
        "--train-end",
        "2022-12-30",
        "--valid-end",
        "2023-12-29",
        "--locked-oos-start",
        "2024-01-02",
        "--locked-oos-end",
        "2025-12-31",
        "--min-effective-n",
        "120",
    )

    assert from_yaml(output).locked_oos_window == OOSWindow(
        train_start="2020-01-02",
        train_end="2022-12-30",
        valid_end="2023-12-29",
        locked_oos_start="2024-01-02",
        locked_oos_end="2025-12-31",
        min_effective_n=120,
    )


def test_draft_create_rejects_partial_campaign_window_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _template(tmp_path, monkeypatch)
    output = tmp_path / "partial.yaml"

    with pytest.raises(ProtocolIntegrityError, match="六项一起提供"):
        _invoke(
            "draft",
            "create",
            "--name",
            "partial",
            "--output",
            str(output),
            "--train-start",
            "2020-01-02",
        )

    assert not output.exists()


def test_draft_clone_requires_new_name_and_does_not_inherit_sealed_identity_or_oos(tmp_path: Path):
    source = _sealed_source(tmp_path)
    output = tmp_path / "clone.yaml"

    _invoke(
        "draft",
        "clone",
        "--protocol",
        str(source),
        "--name",
        "next-campaign",
        "--output",
        str(output),
    )

    draft = from_yaml(output)
    assert draft.name == "next-campaign"
    assert draft.version == "0.0.0"
    assert draft.content_hash == draft.parent_content_hash == draft.created_at == draft.author == ""
    assert draft.locked_oos_window == OOSWindow()

    duplicate = tmp_path / "duplicate.yaml"
    with pytest.raises(ProtocolIntegrityError, match="不同的 protocol name"):
        _invoke(
            "draft",
            "clone",
            "--protocol",
            str(source),
            "--name",
            "source-campaign",
            "--output",
            str(duplicate),
        )
    assert not duplicate.exists()


def test_draft_create_refuses_to_overwrite_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _template(tmp_path, monkeypatch)
    output = tmp_path / "existing.yaml"
    output.write_text("keep me", encoding="utf-8")

    with pytest.raises(ProtocolIntegrityError, match="拒绝覆盖"):
        _invoke("draft", "create", "--name", "existing", "--output", str(output))

    assert output.read_text(encoding="utf-8") == "keep me"
