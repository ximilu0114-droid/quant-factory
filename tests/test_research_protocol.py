"""M0 ResearchProtocol 的单元测试（PLAN §7 M0 / §10 P3）。

覆盖：
- TBD-USER 哨兵 + find_undecided / is_decided
- 内容哈希稳定性 + 字段变化时哈希变化
- assign_version 行为
- YAML round-trip
- 默认协议 yaml 加载（9 项 TBD 全未决）
- 协议名合法性校验
"""
from __future__ import annotations

import sys
import warnings
from dataclasses import replace
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.research_protocol import (  # noqa: E402
    TBD_USER,
    TBD_USER_FIELDS,
    BacktestKernel,
    Benchmark,
    CostProfile,
    ExecutionTiming,
    HumanApproval,
    LiquidityFloor,
    OOSWindow,
    PromotionGate,
    ResearchProtocol,
    TrialBudget,
    TurnoverCap,
    WebDeploymentScope,
    assign_version,
    compute_content_hash,
    default_protocol_path,
    find_undecided,
    from_yaml,
    is_decided,
    is_tbd,
    protocol_path,
    to_yaml,
)


# ============= 哨兵 =============

def test_tbd_user_is_string_sentinel():
    assert TBD_USER == "TBD-USER"
    assert is_tbd("TBD-USER") is True
    assert is_tbd("") is False
    assert is_tbd(None) is False
    assert is_tbd(0) is False
    assert is_tbd("not-tbd") is False


def test_tbd_user_fields_tuple_has_9_items():
    """PLAN §1.3 列出 9 项 TBD-USER 决策。"""
    assert len(TBD_USER_FIELDS) == 9
    expected = {
        "backtest_kernel", "default_universe", "benchmark", "aum",
        "single_name_weight_cap", "turnover_cap", "liquidity_floor",
        "locked_oos_window", "web_deployment_scope",
    }
    assert set(TBD_USER_FIELDS) == expected


# ============= find_undecided / is_decided =============

class TestFindUndecided:
    def test_default_protocol_has_undecided(self):
        p = ResearchProtocol()
        tbd = find_undecided(p)
        # 默认协议全 9 项决策都 TBD + 嵌套字段展开，至少 17+ 条
        assert len(tbd) >= 9
        # 9 个一级决策项必须都在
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
            "[0]", "[2]",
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
        p = ResearchProtocol(
            backtest_kernel=BacktestKernel.SELF_BUILT.value,
            default_universe="hs300",
            benchmark=Benchmark(code="000300.SH", total_return=True, risk_free_code=""),
            aum=10_000_000.0,
            single_name_weight_cap=0.10,
            turnover_cap=TurnoverCap(daily_max=0.20, annual_max=5.0),
            liquidity_floor=LiquidityFloor(
                min_avg_daily_amount=50_000_000.0,
                max_participation_rate=0.10,
            ),
            locked_oos_window=OOSWindow(
                train_start="2023-01-03", train_end="2024-12-31",
                valid_end="2025-12-31", locked_oos_start="2026-01-01",
                locked_oos_end="2026-08-03", min_effective_n=120,
            ),
            web_deployment_scope=WebDeploymentScope.LOCAL_ONLY.value,
            execution=ExecutionTiming(
                signal_decision_time="close", execution_time="open_next",
                holding_period_days=10, rebalance_freq_days=5,
            ),
        )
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
        p2 = replace(p, aum=10_000_000.0)
        h2 = compute_content_hash(p2)
        assert h0 != h2

    def test_hash_ignores_meta_fields(self):
        """content_hash / version / created_at / author 不参与内容哈希。"""
        p = ResearchProtocol()
        h0 = compute_content_hash(p)
        # 修改 author / created_at / version 不应影响 hash
        for meta_name, meta_val in [
            ("author", "alice"), ("created_at", "2026-08-05T00:00:00"),
        ]:
            p3 = replace(p, **{meta_name: meta_val})
            assert compute_content_hash(p3) == h0, (
                f"{meta_name} should not affect content hash"
            )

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
        # 16 字符 hex
        assert len(h) == 16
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

    def test_assign_version_keeps_existing_version(self):
        p = ResearchProtocol(version="1.2.3")
        v = assign_version(p, author="bob")
        assert v.version == "1.2.3"  # 显式 version 不被覆盖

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
        written = to_yaml(p, path)
        assert written == path
        assert path.exists()
        loaded = from_yaml(path)
        # 所有字段一致（content_hash / version / created_at / author 由 assign 重算）
        assert loaded.name == p.name
        assert loaded.aum == p.aum
        assert loaded.benchmark == p.benchmark
        assert loaded.cost == p.cost

    def test_yaml_preserves_hash_after_reload(self, tmp_path: Path):
        p = assign_version(ResearchProtocol(), author="test")
        path = tmp_path / "p.yaml"
        to_yaml(p, path)
        loaded = from_yaml(path)
        # reload 后 content_hash 应等于第一次写入时的 hash
        assert loaded.content_hash == p.content_hash

    def test_yaml_round_trip_with_decisions(self, tmp_path: Path):
        p = ResearchProtocol(
            backtest_kernel="self_built",
            default_universe="hs300",
            aum=10_000_000.0,
            single_name_weight_cap=0.10,
        )
        path = tmp_path / "p.yaml"
        to_yaml(p, path)
        loaded = from_yaml(path)
        assert loaded.backtest_kernel == "self_built"
        assert loaded.default_universe == "hs300"
        assert loaded.aum == 10_000_000.0
        assert loaded.single_name_weight_cap == 0.10

    def test_yaml_detects_tampered_hash(self, tmp_path: Path):
        p = assign_version(ResearchProtocol(), author="test")
        path = tmp_path / "p.yaml"
        to_yaml(p, path)
        # 手动改 yaml 里的某个字段
        content = path.read_text(encoding="utf-8")
        content = content.replace("tushare_credit_limit: 2100", "tushare_credit_limit: 9999")
        path.write_text(content, encoding="utf-8")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            loaded = from_yaml(path)
        # 至少一条 warning 提到 hash 不一致
        assert any("content_hash" in str(wi.message) and "不一致" in str(wi.message) for wi in w)
        # 但仍然能加载
        assert loaded.tushare_credit_limit == 9999


# ============= 默认协议 yaml =============

class TestDefaultProtocolYAML:
    def test_default_yaml_loads(self):
        path = default_protocol_path()
        if not path.exists():
            pytest.skip("data/protocols/default.yaml 不存在（首次运行）")
        p = from_yaml(path)
        assert p.name == "default"
        assert is_decided(p) is False  # 9 项全 TBD

    def test_default_yaml_has_all_9_tbd_top_items(self):
        path = default_protocol_path()
        if not path.exists():
            pytest.skip("data/protocols/default.yaml 不存在（首次运行）")
        p = from_yaml(path)
        tbd = find_undecided(p)
        for top in TBD_USER_FIELDS:
            assert top in tbd or any(t.startswith(top + ".") for t in tbd), (
                f"默认协议应包含 TBD 字段 {top}，实际: {tbd}"
            )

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
