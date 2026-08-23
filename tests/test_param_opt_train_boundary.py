"""param_opt 默认训练边界的单测（PLAN §10 P2）。

直接覆盖：
- ``make_default_train_end`` 边界/比例
- ``BacktestContext.__post_init__`` 缺省 ``train_end`` 时 fail-closed
- ``optimize()`` 缺省 ``context.train_end`` 时按 ratio 推导并打日志
- 显式传 ``train_end`` 时优先
- 区间太短 / ratio 越界抛错
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.backtest.costs import CostConfig
from src.optimization.param_opt import (
    BacktestContext,
    StrategySpec,
    make_default_train_end,
)

# ============= make_default_train_end 单元测试 =============


class TestMakeDefaultTrainEnd:
    def test_default_ratio_70pct(self):
        # 2023-01-03 ~ 2026-08-03 ≈ 1308 天，70% 切到 915 → 2025-07-05 附近
        out = make_default_train_end("2023-01-03", "2026-08-03")
        assert out == "2025-07-06"

    def test_explicit_ratio_50pct(self):
        out = make_default_train_end("2023-01-03", "2026-08-03", ratio=0.5)
        assert out == "2024-10-18"

    def test_explicit_ratio_90pct(self):
        # 切到 ~1177 天，靠近 end - 1
        out = make_default_train_end("2023-01-03", "2026-08-03", ratio=0.9)
        ts = pd.Timestamp(out)
        # 必须留至少 1 天 valid
        assert ts < pd.Timestamp("2026-08-03")
        # 0.9 * 1308 = 1177 天，2023-01-03 + 1177 ≈ 2026-03-25
        assert ts > pd.Timestamp("2026-03-01")

    @pytest.mark.parametrize("bad_ratio", [0.0, -0.1, 1.0, 1.5, 2.0])
    def test_invalid_ratio_rejected(self, bad_ratio):
        with pytest.raises(ValueError, match="ratio 必须在"):
            make_default_train_end("2023-01-03", "2026-08-03", ratio=bad_ratio)

    def test_start_equals_end_rejected(self):
        with pytest.raises(ValueError, match="必须早于"):
            make_default_train_end("2023-01-03", "2023-01-03")

    def test_one_day_span_rejected(self):
        with pytest.raises(ValueError, match="至少需要 2 天"):
            make_default_train_end("2023-01-03", "2023-01-04")

    def test_clamp_to_at_least_one_day_train(self):
        # 即便 ratio 极小（但 > 0），切点也至少是 start+1 天
        out = make_default_train_end("2023-01-03", "2026-08-03", ratio=0.001)
        ts = pd.Timestamp(out)
        assert ts >= pd.Timestamp("2023-01-04")  # 至少 1 天 train

    def test_clamp_to_at_least_one_day_valid(self):
        # 即便 ratio 极大（但 < 1），切点也至少留 1 天 valid
        out = make_default_train_end("2023-01-03", "2026-08-03", ratio=0.999)
        ts = pd.Timestamp(out)
        assert ts < pd.Timestamp("2026-08-03")

    def test_returns_iso_format(self):
        out = make_default_train_end("2023-01-03", "2026-08-03")
        # 标准 ISO YYYY-MM-DD
        assert len(out) == 10
        assert out[4] == "-" and out[7] == "-"


# ============= BacktestContext 缺省 train_end fail-closed =============


class _StubExchangeNoData:
    """用于测试 __post_init__ 校验逻辑的最小桩。"""

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs


@pytest.fixture
def patched_exchange(monkeypatch):
    from src.optimization import param_opt

    monkeypatch.setattr(param_opt, "FileFeatureExchange", _StubExchangeNoData)


class TestBacktestContextFailClosed:
    def test_empty_train_end_raises(self, patched_exchange):
        with pytest.raises(ValueError) as exc:
            BacktestContext(
                pool=["000001.SZ"],
                start="2024-01-02",
                end="2024-12-31",
                train_end="",  # 缺省
                warmup_days=60,
                cost_cfg=CostConfig(),
            )
        msg = str(exc.value)
        assert "PLAN §10 P2" in msg
        assert "make_default_train_end" in msg

    def test_explicit_train_end_accepted(self, patched_exchange):
        ctx = BacktestContext(
            pool=["000001.SZ"],
            start="2024-01-02",
            end="2024-12-31",
            train_end="2024-09-30",
            valid_end="2024-12-31",
            warmup_days=60,
            cost_cfg=CostConfig(),
        )
        assert ctx.train_end == "2024-09-30"
        assert ctx.valid_end == "2024-12-31"

    def test_empty_valid_end_defaults_to_end(self, patched_exchange):
        ctx = BacktestContext(
            pool=["000001.SZ"],
            start="2024-01-02",
            end="2024-12-31",
            train_end="2024-09-30",
            # valid_end 缺省
            warmup_days=60,
            cost_cfg=CostConfig(),
        )
        assert ctx.valid_end == "2024-12-31"


# ============= optimize() 缺省 ratio 推导 =============


class _StubStrategy:
    """优化器用的策略 stub。"""

    def generate_target(self, *args, **kwargs):
        return {"000001.SZ": 0.5}


class _StubSliceResult:
    """_run_slice 的返回 stub。"""

    def __init__(self):
        self.metrics = {"sharpe": 1.0, "annual_return": 0.1, "calmar": 1.0}
        self.error = ""


def _make_spec() -> StrategySpec:
    return StrategySpec(
        name="stub",
        strategy_cls=_StubStrategy,
        space={},
        fixed_params={},
    )


class TestOptimizeDefaultRatio:
    def test_explicit_train_end_takes_priority(self, monkeypatch):
        """显式传 train_end 时不应用 ratio 推导。"""
        import optuna

        from src.optimization import param_opt

        called_with: dict = {}

        def fake_run_slice(spec, params, context, *, slice_start, slice_end):
            called_with["train_end"] = context.train_end
            return _StubSliceResult()

        fake_study = MagicMock()
        fake_study.trials = []
        fake_study.best_params = {}
        fake_study.best_value = 0.0
        # optimize() 内部直接调 optuna.create_study
        monkeypatch.setattr(optuna, "create_study", lambda **kw: fake_study)
        monkeypatch.setattr(param_opt, "DailyBacktestRunner", MagicMock())
        monkeypatch.setattr(param_opt, "FileFeatureExchange", _StubExchangeNoData)
        monkeypatch.setattr(param_opt, "_run_slice", fake_run_slice)
        monkeypatch.setattr(param_opt, "_make_sampler", lambda *a, **kw: MagicMock())

        # 注意：这里在 optimize() 之前显式给 context.train_end 赋值
        ctx = BacktestContext(
            pool=["000001.SZ"],
            start="2023-01-03",
            end="2026-08-03",
            train_end="2024-12-31",
            warmup_days=60,
            cost_cfg=CostConfig(),
        )
        spec = _make_spec()
        param_opt.optimize(
            spec,
            ctx,
            n_trials=2,
            train_end="2024-12-31",  # 显式
        )
        assert called_with["train_end"] == "2024-12-31"

    def test_missing_train_end_uses_ratio_derivation(self, monkeypatch, capsys):
        """context.train_end 为空 + 优化器 train_end=None 时，按 ratio 推导。"""
        import optuna

        from src.optimization import param_opt

        called_with: dict = {}

        def fake_run_slice(spec, params, context, *, slice_start, slice_end):
            called_with["train_end"] = context.train_end
            return _StubSliceResult()

        fake_study = MagicMock()
        fake_study.trials = []
        fake_study.best_params = {}
        fake_study.best_value = 0.0
        monkeypatch.setattr(optuna, "create_study", lambda **kw: fake_study)
        monkeypatch.setattr(param_opt, "DailyBacktestRunner", MagicMock())
        monkeypatch.setattr(param_opt, "FileFeatureExchange", _StubExchangeNoData)
        monkeypatch.setattr(param_opt, "_run_slice", fake_run_slice)
        monkeypatch.setattr(param_opt, "_make_sampler", lambda *a, **kw: MagicMock())

        # 先构造一个合法 context（含显式 train_end 通过 __post_init__），
        # 再清空 train_end 模拟"调用方没传"。注意：这一行不能直接进
        # optimize()，否则 __post_init__ 会拦；必须构造后清空。
        ctx = BacktestContext(
            pool=["000001.SZ"],
            start="2023-01-03",
            end="2026-08-03",
            train_end="2024-12-31",
            warmup_days=60,
            cost_cfg=CostConfig(),
        )
        ctx.train_end = ""  # 模拟调用方忘传

        # param_opt 用的是 loguru，先把它接到 stderr
        from loguru import logger as _lg

        _lg.remove()
        _lg.add(sys.stderr, level="WARNING")

        param_opt.optimize(
            spec=_make_spec(),
            context=ctx,
            n_trials=2,
            default_train_ratio=0.7,
        )

        # 推导结果应该是 2025-07-06
        assert called_with["train_end"] == "2025-07-06"
        # 日志里有 "PLAN §10 P2" 提示（loguru 直接写 stderr）
        captured = capsys.readouterr()
        assert "PLAN §10 P2" in captured.err

    def test_invalid_ratio_raises(self, monkeypatch):
        from src.optimization import param_opt

        monkeypatch.setattr(param_opt, "FileFeatureExchange", _StubExchangeNoData)
        ctx = BacktestContext(
            pool=["000001.SZ"],
            start="2023-01-03",
            end="2026-08-03",
            train_end="2024-12-31",
            warmup_days=60,
            cost_cfg=CostConfig(),
        )
        ctx.train_end = ""
        with pytest.raises(ValueError, match="ratio 必须在"):
            param_opt.optimize(
                spec=_make_spec(),
                context=ctx,
                n_trials=2,
                default_train_ratio=0.0,
            )
