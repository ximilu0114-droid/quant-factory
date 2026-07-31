"""集成测试：FileFeatureExchange 不得回退到 qlib.data.D.features。"""

from __future__ import annotations

import pytest

from src.utils.paths import QLIB_DIR


@pytest.mark.integration
def test_file_exchange_and_runner_do_not_call_d_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not (QLIB_DIR / "calendars" / "day.txt").exists():
        pytest.skip("本地 Qlib 行情库不存在")

    pytest.importorskip("qlib")
    from src.utils.qlib_init import init_qlib

    init_qlib(provider_uri=QLIB_DIR, region="cn")

    from qlib.data import D

    from src.backtest.costs import CostConfig
    from src.backtest.file_exchange import FileFeatureExchange
    from src.backtest.runner import DailyBacktestRunner
    from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy

    def forbidden_features(*args, **kwargs):
        raise AssertionError(
            "D.features 被调用，FileFeatureExchange 未完全使用文件数据路径"
        )

    # pytest fixture 会在用例结束后恢复全局对象，避免污染后续测试。
    monkeypatch.setattr(D, "features", forbidden_features)

    exchange = FileFeatureExchange(
        codes=["600519.SH", "000858.SZ"],
        start_time="2024-01-02",
        end_time="2024-02-29",
        history_start_time="2023-10-01",
        provider_uri=QLIB_DIR,
    )
    runner = DailyBacktestRunner(
        exchange=exchange,
        strategy=DoubleMAStrategy(short_window=5, long_window=20, top_n=1),
        init_cash=1_000_000,
        cost_cfg=CostConfig(),
        start_date="2024-01-02",
        end_date="2024-02-29",
    )

    result = runner.run()
    assert result.n_days > 0
    assert not result.daily.empty
