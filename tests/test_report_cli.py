from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import cli.backtest as backtest_cli


def test_html_flag_implicitly_saves_all_backtest_outputs(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    dates = pd.to_datetime(["2025-01-02", "2025-01-03"])
    result = SimpleNamespace(
        start_date=dates[0],
        end_date=dates[-1],
        n_days=2,
        init_cash=1_000_000.0,
        final_value=1_010_000.0,
        total_return=0.01,
        annual_return=0.01,
        max_drawdown=0.0,
        sharpe=0.0,
        n_trades=0,
        n_buy=0,
        n_sell=0,
        total_commission=0.0,
        total_stamp_tax=0.0,
        total_transfer_fee=0.0,
        total_impact_cost=0.0,
        total_corporate_action_cash=0.0,
        total_corporate_action_receivable=0.0,
        corporate_actions=[],
        trades=[],
        orders=[],
        holdings=[],
        daily=pd.DataFrame({"nav": [1_000_000.0, 1_010_000.0]}, index=dates),
    )

    class FakeExchange:
        def __init__(self, **kwargs) -> None:
            self.quote_df = pd.DataFrame({"$close": [1.0]})
            self.factor_diagnostics = {
                "missing_factor_rows": 0,
                "missing_factor_codes": [],
            }
            self.rule_diagnostics = {
                "limit_rule_unknown_rows": 0,
                "rows": 1,
            }

    class FakeRunner:
        def __init__(self, **kwargs) -> None:
            pass

        def run(self):
            return result

    def fake_to_parquet(frame, path, *args, **kwargs) -> None:
        Path(path).write_text("parquet placeholder", encoding="utf-8")

    monkeypatch.setattr(backtest_cli, "_setup_logger", lambda: None)
    monkeypatch.setattr(backtest_cli, "ensure_dirs", lambda: None)
    monkeypatch.setattr(backtest_cli, "_resolve_pool", lambda args: ["000001.SZ"])
    monkeypatch.setattr(
        backtest_cli,
        "_STRATEGY_REGISTRY",
        {"double_ma": lambda **params: object()},
    )
    monkeypatch.setattr(backtest_cli, "FileFeatureExchange", FakeExchange)
    monkeypatch.setattr(backtest_cli, "DailyBacktestRunner", FakeRunner)
    monkeypatch.setattr(
        backtest_cli,
        "BACKTEST_REPORTS_DIR",
        tmp_path / "backtest",
    )
    monkeypatch.setattr(pd.DataFrame, "to_parquet", fake_to_parquet)

    args = SimpleNamespace(
        strategy="double_ma",
        params="",
        start="2025-01-02",
        end="2025-01-03",
        pool=None,
        cash=1_000_000.0,
        commission_rate=0.00015,
        commission_min=5.0,
        stamp_tax_mode="historical",
        stamp_tax_rate=0.001,
        transfer_fee_rate=0.00001,
        slippage=0.001,
        impact_rate=0.0,
        volume_cap=0.10,
        volume_reference="none",
        transfer_fee_mode="historical",
        warmup_days=10,
        signal_price="raw",
        corporate_actions="none",
        unknown_st_policy="assume_non_st",
        max_stale_mark_sessions=20,
        save=False,
        html=True,
    )

    backtest_cli.cmd_run(args)

    reports = list(tmp_path.rglob("report.html"))
    assert len(reports) == 1
    output_dir = reports[0].parent
    assert (output_dir / "daily.parquet").exists()
    assert (output_dir / "summary.json").exists()
    output = capsys.readouterr().out
    assert "HTML 报告:" in output
    assert "报告已保存到:" in output
