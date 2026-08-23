"""集成测试：FileFeatureExchange 不得回退到 qlib.data.D.features。"""

from __future__ import annotations

import pytest

from src.data_access import open_legacy_dev_session
from src.research_protocol.runtime import RunAuthorization
from src.utils.paths import QLIB_DIR, RAW_DIR


@pytest.mark.integration
def test_file_exchange_and_runner_do_not_call_d_features(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    if not (QLIB_DIR / "calendars" / "day.txt").exists():
        pytest.skip("本地 Qlib 行情库不存在")

    pytest.importorskip("qlib")
    authorization = RunAuthorization(
        run_id="no-d-features",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash="",
        purpose="backtest",
        mode="demo",
        locked_oos_start=None,
    )
    data_session = open_legacy_dev_session(
        authorization,
        start="2023-10-01",
        end="2024-02-29",
        actor="pytest",
        raw_dir=RAW_DIR,
        qlib_dir=QLIB_DIR,
        audit_path=tmp_path / "audit.sqlite3",
    )
    from src.utils.qlib_init import init_qlib

    init_qlib(data_session=data_session, region="cn")

    from qlib.data import D

    from src.backtest.costs import CostConfig
    from src.backtest.file_exchange import FileFeatureExchange
    from src.backtest.runner import DailyBacktestRunner
    from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy

    def forbidden_features(*args, **kwargs):
        raise AssertionError("D.features 被调用，FileFeatureExchange 未完全使用文件数据路径")

    # pytest fixture 会在用例结束后恢复全局对象，避免污染后续测试。
    monkeypatch.setattr(D, "features", forbidden_features)

    exchange = FileFeatureExchange(
        codes=["600519.SH", "000858.SZ"],
        start_time="2024-01-02",
        end_time="2024-02-29",
        history_start_time="2023-10-01",
        data_session=data_session,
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
