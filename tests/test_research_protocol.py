"""M0 ResearchProtocol 的单元测试（PLAN §7 M0 / §10 P3）。

覆盖：
- TBD-USER 哨兵 + find_undecided / is_decided
- 内容哈希稳定性 + 字段变化时哈希变化
- assign_version 行为
- YAML round-trip
- 默认协议 yaml 加载（已确认的 local-only 范围不再算 TBD）
- 协议名合法性校验
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.research_protocol import (
    TBD_USER,
    TBD_USER_FIELDS,
    BacktestKernel,
    Benchmark,
    CostProfile,
    ExecutionTiming,
    LiquidityFloor,
    OOSWindow,
    PromotionGate,
    ProtocolIntegrityError,
    ProtocolVersionError,
    ResearchProtocol,
    TrialBudget,
    TurnoverCap,
    WebDeploymentScope,
    assign_version,
    bump_version,
    compute_content_hash,
    default_protocol_path,
    find_undecided,
    from_yaml,
    is_decided,
    is_tbd,
    protocol_path,
    to_yaml,
    write_draft,
)


def _fully_decided_protocol() -> ResearchProtocol:
    """Complete values used only to exercise sealing; they are not product defaults."""
    return ResearchProtocol(
        backtest_kernel=BacktestKernel.SELF_BUILT.value,
        asset_scope="a_share_common_stock",
        default_universe="point_in_time_hs300",
        benchmark=Benchmark(
            code="000300.SH",
            total_return=True,
            risk_free_code="ZERO",
        ),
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
        web_deployment_scope=WebDeploymentScope.LOCAL_ONLY.value,
        cost=CostProfile(
            commission_bps=1.5,
            commission_min=5.0,
            stamp_tax_bps=5.0,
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


# ============= 哨兵 =============


def test_tbd_user_is_string_sentinel():
    assert TBD_USER == "TBD-USER"
    assert is_tbd("TBD-USER") is True
    assert is_tbd("") is False
    assert is_tbd(None) is False
    assert is_tbd(0) is False
    assert is_tbd("not-tbd") is False


def test_tbd_user_fields_exclude_confirmed_platform_choices():
    """Web scope and execution kernel no longer occupy undecided slots."""
    assert len(TBD_USER_FIELDS) == 7
    expected = {
        "asset_scope",
        "default_universe",
        "benchmark",
        "single_name_weight_cap",
        "turnover_cap",
        "liquidity_floor",
        "locked_oos_window",
    }
    assert set(TBD_USER_FIELDS) == expected
    assert ResearchProtocol().web_deployment_scope == "local_only"
    assert ResearchProtocol().backtest_kernel == "self_built"


def test_platform_protocol_does_not_own_strategy_timing_or_global_aum():
    payload = ResearchProtocol().to_dict()

    assert "aum" not in payload
    assert payload["capital_policy"] == {
        "initial_capital_source": "per_run_explicit",
        "capacity_sweep_required": True,
    }
    assert payload["execution"]["strategy_timing_source"] == "strategy_artifact"
    assert "holding_period_days" not in payload["execution"]
    assert "rebalance_freq_days" not in payload["execution"]


# ============= find_undecided / is_decided =============


class TestFindUndecided:
    def test_default_protocol_has_undecided(self):
        p = ResearchProtocol()
        tbd = find_undecided(p)
        # 其余研究决策仍为 TBD，嵌套字段会展开为多条路径。
        assert len(tbd) >= 9
        # 所有仍未决的一级决策项必须都在。
        for top in TBD_USER_FIELDS:
            assert any(path == top or path.startswith(top + ".") for path in tbd)

    def test_find_undecided_handles_scalars(self):
        assert find_undecided("TBD-USER") == ["<root>"]
        assert find_undecided("value") == []
        assert find_undecided(123) == []
        assert find_undecided(None) == []

    def test_find_undecided_handles_list(self):
        # 列表根无字段名，所以路径以 "[" 开头（不带 <root> 前缀）
        assert find_undecided(["TBD-USER", "ok", "TBD-USER"]) == [
            "[0]",
            "[2]",
        ]

    def test_find_undecided_handles_dict(self):
        assert find_undecided({"a": "TBD-USER", "b": 1}) == ["a"]

    def test_find_undecided_handles_nested_dataclass(self):
        bm = Benchmark(code="TBD-USER", total_return=False, risk_free_code="")
        assert find_undecided(bm) == ["code"]

    def test_is_decided_returns_false_for_default(self):
        p = ResearchProtocol()
        assert is_decided(p) is False

    def test_is_decided_returns_true_when_all_filled(self):
        p = _fully_decided_protocol()
        assert is_decided(p) is True
        assert find_undecided(p) == []


# ============= 内容哈希 =============


class TestContentHash:
    def test_hash_is_stable(self):
        p = ResearchProtocol()
        assert compute_content_hash(p) == compute_content_hash(p)

    def test_hash_changes_on_field_change(self):
        p = ResearchProtocol()
        h0 = compute_content_hash(p)
        p2 = replace(p, gross_exposure_cap=0.95)
        h2 = compute_content_hash(p2)
        assert h0 != h2

    def test_hash_protects_signature_metadata(self):
        """Author and timestamp changes must invalidate the sealed record."""
        p = ResearchProtocol()
        h0 = compute_content_hash(p)
        for meta_name, meta_val in [
            ("author", "alice"),
            ("created_at", "2026-08-05T00:00:00"),
        ]:
            p3 = replace(p, **{meta_name: meta_val})
            assert compute_content_hash(p3) != h0

    def test_hash_changes_on_nested_field(self):
        p = ResearchProtocol()
        h0 = compute_content_hash(p)
        p2 = replace(
            p,
            benchmark=Benchmark(code="000300.SH", total_return=True, risk_free_code=""),
        )
        h_nested = compute_content_hash(p2)
        assert h0 != h_nested

    def test_hash_format(self):
        h = compute_content_hash(ResearchProtocol())
        assert len(h) == 64
        int(h, 16)  # 必须是合法的 hex


# ============= assign_version =============


class TestAssignVersion:
    def test_initial_version_is_0_0_1(self):
        p = ResearchProtocol()
        v = assign_version(p, author="alice")
        assert v.version == "0.0.1"
        assert v.content_hash != ""  # 自动填了
        assert v.author == "alice"
        assert v.created_at != ""

    def test_unsealed_draft_cannot_claim_existing_version(self):
        p = ResearchProtocol(version="1.2.3")
        with pytest.raises(ProtocolVersionError):
            assign_version(p, author="bob")

    def test_assign_version_rejects_changed_sealed_object(self):
        p = assign_version(ResearchProtocol(), author="alice")
        changed = replace(p, gross_exposure_cap=0.95)
        with pytest.raises(ProtocolVersionError, match="canonical latest"):
            assign_version(changed)

    def test_assign_version_rejects_unrelated_carried_hash(self):
        base = assign_version(ResearchProtocol(), author="alice")
        unrelated = assign_version(
            replace(ResearchProtocol(), gross_exposure_cap=0.90),
            author="mallory",
        )
        forged = replace(
            base,
            gross_exposure_cap=0.95,
            content_hash=unrelated.content_hash,
        )

        with pytest.raises(ProtocolVersionError, match="canonical latest"):
            assign_version(forged)

    def test_bump_version_supports_semver_levels(self):
        assert bump_version("1.2.3", "patch") == "1.2.4"
        assert bump_version("1.2.3", "minor") == "1.3.0"
        assert bump_version("1.2.3", "major") == "2.0.0"

    def test_assign_version_does_not_mutate_original(self):
        p = ResearchProtocol()
        _ = assign_version(p, author="x")
        # 原对象保持不可变
        assert p.version == "0.0.0"
        assert p.author == ""


# ============= YAML I/O =============


class TestYAMLIO:
    def test_yaml_round_trip(self, tmp_path: Path):
        p = ResearchProtocol()
        path = tmp_path / "p.yaml"
        written = write_draft(p, path)
        assert written == path
        assert path.exists()
        loaded = from_yaml(path)
        # 所有字段一致（content_hash / version / created_at / author 由 assign 重算）
        assert loaded.name == p.name
        assert loaded.capital_policy == p.capital_policy
        assert loaded.benchmark == p.benchmark
        assert loaded.cost == p.cost

    def test_yaml_preserves_hash_after_reload(self, tmp_path: Path):
        p = assign_version(_fully_decided_protocol(), author="test")
        path = tmp_path / "p.yaml"
        to_yaml(p, path, author="test")
        loaded = from_yaml(path)
        # reload 后 content_hash 应等于第一次写入时的 hash
        assert loaded.content_hash == p.content_hash

    def test_yaml_round_trip_with_decisions(self, tmp_path: Path):
        p = _fully_decided_protocol()
        path = tmp_path / "p.yaml"
        to_yaml(p, path, author="test")
        loaded = from_yaml(path)
        assert loaded.backtest_kernel == "self_built"
        assert loaded.default_universe == "point_in_time_hs300"
        assert loaded.capital_policy.initial_capital_source == "per_run_explicit"
        assert loaded.single_name_weight_cap == 0.10

    def test_yaml_detects_tampered_hash(self, tmp_path: Path):
        p = assign_version(_fully_decided_protocol(), author="test")
        path = tmp_path / "p.yaml"
        to_yaml(p, path)
        # 手动改 yaml 里的某个字段
        content = path.read_text(encoding="utf-8")
        content = content.replace("tushare_credit_limit: 2100", "tushare_credit_limit: 9999")
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ProtocolIntegrityError, match="content_hash"):
            from_yaml(path)

    def test_yaml_rejects_duplicate_keys(self, tmp_path: Path):
        path = tmp_path / "duplicate.yaml"
        path.write_text("name: first\nname: second\n", encoding="utf-8")
        with pytest.raises(ProtocolIntegrityError, match="重复键"):
            from_yaml(path)

    def test_yaml_refuses_overwrite(self, tmp_path: Path):
        path = tmp_path / "draft.yaml"
        write_draft(ResearchProtocol(), path)
        with pytest.raises(ProtocolIntegrityError, match="拒绝覆盖"):
            write_draft(ResearchProtocol(), path)

    def test_metadata_tampering_invalidates_hash(self, tmp_path: Path):
        path = tmp_path / "sealed.yaml"
        to_yaml(_fully_decided_protocol(), path, author="owner")
        content = path.read_text(encoding="utf-8").replace("author: owner", "author: attacker")
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ProtocolIntegrityError, match="content_hash"):
            from_yaml(path)

    def test_generic_to_yaml_rejects_self_consistent_child_record(self, tmp_path: Path):
        base = assign_version(_fully_decided_protocol(), author="owner")
        unsigned = replace(
            base,
            version="0.0.2",
            content_hash="",
            parent_content_hash=base.content_hash,
            created_at="2026-08-06T00:00:00+00:00",
            author="mallory",
            gross_exposure_cap=0.90,
        )
        forged = replace(unsigned, content_hash=compute_content_hash(unsigned))
        path = tmp_path / "forged-child.yaml"

        with pytest.raises(ProtocolIntegrityError, match="通用 to_yaml"):
            to_yaml(forged, path)
        assert not path.exists()


# ============= 默认协议 yaml =============


class TestDefaultProtocolYAML:
    def test_default_yaml_loads(self):
        path = default_protocol_path()
        if not path.exists():
            pytest.skip("data/protocols/default.yaml 不存在（首次运行）")
        p = from_yaml(path)
        assert p.name == "default"
        assert is_decided(p) is False
        assert p.backtest_kernel == "self_built"

    def test_default_yaml_has_all_remaining_tbd_top_items(self):
        path = default_protocol_path()
        if not path.exists():
            pytest.skip("data/protocols/default.yaml 不存在（首次运行）")
        p = from_yaml(path)
        tbd = find_undecided(p)
        for top in TBD_USER_FIELDS:
            assert top in tbd or any(
                t.startswith(top + ".") for t in tbd
            ), f"默认协议应包含 TBD 字段 {top}，实际: {tbd}"
        assert p.web_deployment_scope == "local_only"

    def test_default_yaml_hard_constraints_preserved(self):
        path = default_protocol_path()
        if not path.exists():
            pytest.skip("data/protocols/default.yaml 不存在（首次运行）")
        p = from_yaml(path)
        assert p.tushare_credit_limit == 2100
        assert p.no_short is True
        assert p.no_leverage is True
        assert p.ai_locked_oos_blocked is True
        assert p.shadow_no_real_orders is True


# ============= 路径 =============


class TestPaths:
    def test_protocol_name_validation(self):
        # 合法
        for name in ("default", "v1", "my-protocol_2", "a" * 64):
            protocol_path(name)  # 不抛错
        # 非法
        for bad in ("../etc/passwd", "with spaces", "UPPER", "a" * 65, "", "has/slash"):
            with pytest.raises(ValueError):
                protocol_path(bad)


# ============= 短路摘要 =============


def test_short_summary_marks_tbd():
    p = ResearchProtocol()
    s = p.short_summary()
    assert "TBD-USER" in s
    assert "DECIDED" not in s
    assert "default" in s
