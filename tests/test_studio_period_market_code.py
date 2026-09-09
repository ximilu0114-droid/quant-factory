"""Date selection, historical membership, and recorded source boundaries."""

import asyncio
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

from src.data_access import DataAccessDenied, DateWindow, DevDataSession
from src.data_layer.market_universe import (
    PointInTimeMarketUniverse,
    is_a_share,
    load_point_in_time_market_universe,
)
from src.web import jobs
from src.web.contracts import StudioRequest
from src.web.services import studio, studio_library
from tests.test_web_studio import pipeline  # noqa: F401


@pytest.mark.parametrize(
    "payload",
    [
        {"start": "2024-01-01"},
        {"start": "2024-02-30", "end": "2024-03-01"},
        {"start": "2025-01-01", "end": "2024-01-01"},
    ],
)
def test_bad_periods_are_rejected(payload):
    with pytest.raises((ValidationError, ValueError)):
        StudioRequest(**payload)


def test_historical_market_includes_delisted_but_not_future_listings():
    universe = PointInTimeMarketUniverse(
        (
            ("000001.SZ", date(2020, 1, 1), None),
            ("600000.SH", date(2020, 1, 1), date(2024, 6, 1)),
            ("920001.BJ", date(2024, 7, 1), None),
        ),
        DateWindow("2024-01-01", "2024-12-31"),
    )
    assert universe.members_on("2024-05-31") == {"000001.SZ", "600000.SH"}
    assert universe.members_on("2024-06-01") == {"000001.SZ"}
    assert universe.members_on("2024-07-01") == {"000001.SZ", "920001.BJ"}
    assert universe.members_between("2024-01-01", "2024-12-31") == {
        "000001.SZ",
        "600000.SH",
        "920001.BJ",
    }
    with pytest.raises(DataAccessDenied):
        universe.members_on("2025-01-01")
    assert not is_a_share("900001.SH") and not is_a_share("200001.SZ")
    assert not is_a_share("000300.SH")


def test_market_requires_delisted_source_and_complete_lifecycle(monkeypatch):
    session = object.__new__(DevDataSession)
    object.__setattr__(session, "window", DateWindow("2024-01-01", "2024-12-31"))
    object.__setattr__(session, "raw_permit", SimpleNamespace(snapshot_manifest_hash="a" * 64))
    columns = ["ts_code", "list_status", "list_date", "delist_date"]
    shards = [
        SimpleNamespace(
            source="tushare.stock_basic",
            request={
                "endpoint": "stock_basic",
                "params": {"list_status": status, "fields": ",".join(columns)},
            },
            frame=pd.DataFrame(
                (
                    [
                        {
                            "ts_code": "000001.SZ",
                            "list_status": "L",
                            "list_date": "19910403",
                            "delist_date": None,
                        }
                    ]
                    if status == "L"
                    else []
                ),
                columns=columns,
            ),
        )
        for status in ("L", "D", "P", "G")
    ]
    monkeypatch.setattr(
        DevDataSession, "read_sealed_raw_parquet_table", lambda *args: tuple(shards)
    )
    assert load_point_in_time_market_universe(session).members_on("2024-01-01") == {"000001.SZ"}
    removed = shards.pop(1)
    with pytest.raises(DataAccessDenied, match="完整上市"):
        load_point_in_time_market_universe(session)
    shards.append(removed)
    shards[0].frame.loc[0, "list_date"] = None
    with pytest.raises(DataAccessDenied, match="日期缺失"):
        load_point_in_time_market_universe(session)


def test_replay_only_uses_selected_entire_period_and_does_not_generate(pipeline):  # noqa: F811
    plan, prompts, calls = pipeline
    original = asyncio.run(studio.run(jobs.Job(job_id="a" * 64, name="studio"), plan=plan))
    plan.update(rounds=0, source_artifact_hash=original["artifact_hash"], replay_full_period=True)
    prompts.clear()
    calls.clear()
    result = asyncio.run(studio.run(jobs.Job(job_id="b" * 64, name="studio"), plan=plan))
    assert not prompts
    assert calls == [
        (original["artifact_hash"], plan["scenario"]["start"], plan["scenario"]["end"])
    ]
    assert result["replay_full_period"]


def test_selected_period_is_frozen_before_job_and_replay_needs_no_ai(monkeypatch):
    source = {
        "schema_version": studio.SCHEMA,
        "idea": "idea",
        "artifact_hash": "a" * 64,
        "scenario": {},
    }
    monkeypatch.setattr(
        jobs, "get_job_history", lambda _: {"job": {"status": "done", "result": source}}
    )
    scenario = {
        "start": "2024-01-01",
        "end": "2025-12-31",
        "train_end": "2025-06-30",
        "validation_start": "2025-07-01",
        "execution_contract_hash": studio.CORE_EXECUTION_CONTRACT.contract_hash,
    }
    seen = []
    monkeypatch.setattr(
        studio, "_scenario", lambda start, end: seen.append((start, end)) or scenario
    )
    monkeypatch.setattr(studio, "_validation_exposed", lambda _: False)
    monkeypatch.setattr(studio, "_backend", lambda: pytest.fail("No AI needed for a replay"))
    plan = studio.prepare("", 0, "b" * 64, start="2024-01-01", end="2025-12-31")
    assert seen == [("2024-01-01", "2025-12-31")]
    assert plan["scenario"] == scenario
    assert plan["backend"] == "NO_GENERATION"


def test_code_view_refuses_unrelated_artifact_and_preserves_code(monkeypatch):
    from src.web.services import optimize

    code = 'def factor_func(df):\n    return df["$close"]\n'
    result = {
        "schema_version": studio.SCHEMA,
        "artifact_hash": "a" * 64,
        "idea": "idea",
        "rounds": [{"round": 0, "artifact_hash": "a" * 64}],
    }
    monkeypatch.setattr(
        jobs, "get_job_history", lambda _: {"job": {"name": "studio", "result": result}}
    )
    monkeypatch.setattr(studio_library, "_names", dict)
    monkeypatch.setattr(
        optimize,
        "_load_generated_artifact",
        lambda _: SimpleNamespace(
            artifact_hash="a" * 64, code=code, form="func", to_dict=lambda: {"contract": {}}
        ),
    )
    assert studio_library.strategy_code("b" * 64)["code"] == code
    with pytest.raises(ValueError, match="不属于"):
        studio_library.strategy_code("b" * 64, "c" * 64)
    with pytest.raises(ValueError):
        studio_library.strategy_code("../file")


def test_overlapping_dates_stay_exposed_after_snapshot_change(monkeypatch):
    monkeypatch.setattr(
        jobs, "list_jobs", lambda: [{"name": "studio", "status": "done", "job_id": "a" * 64}]
    )
    monkeypatch.setattr(
        jobs,
        "get_job_history",
        lambda _: {
            "job": {
                "result": {
                    "backtest": {"metrics": {"start_date": "2025-07-01", "end_date": "2025-12-31"}}
                }
            }
        },
    )
    assert studio._validation_exposed({"validation_start": "2025-10-01", "end": "2026-01-31"})
    assert not studio._validation_exposed({"validation_start": "2026-02-01", "end": "2026-03-31"})


def test_runner_hides_future_listings_and_rejects_buy_after_delisting():
    from src.backtest.runner import DailyBacktestRunner, Strategy
    from tests.test_backtest_runner import FakeExchange, make_multi_quotes, zero_cost_config

    quotes = make_multi_quotes(
        ["2024-01-02", "2024-01-03", "2024-01-04"],
        ("000001.SZ", "000002.SZ"),
        opens=[10.0, 10.0, 10.0],
        closes=[10.0, 10.0, 10.0],
    )
    market = PointInTimeMarketUniverse(
        (
            ("000001.SZ", date(2020, 1, 1), date(2024, 1, 3)),
            ("000002.SZ", date(2024, 1, 4), None),
        ),
        DateWindow("2024-01-01", "2024-01-04"),
    )
    seen = {}

    class Record(Strategy):
        def generate_target(self, trade_date, current_holdings, history, cash):
            day = str(pd.Timestamp(trade_date).date())
            seen[day] = set(history.index.get_level_values("instrument"))
            return {"000001.SZ": 1.0} if day == "2024-01-02" else {}

    result = DailyBacktestRunner(
        exchange=FakeExchange(quotes),
        strategy=Record(),
        init_cash=10000.0,
        cost_cfg=zero_cost_config(),
        corporate_action_mode="none",
        point_in_time_universe=market,
    ).run()
    assert seen["2024-01-02"] == {"000001.SZ"}
    assert seen["2024-01-03"] == set()
    assert not result.trades
    assert any(order.reason == "not_listed_on_execution_day" for order in result.orders)
    assert result.universe_diagnostics["mode"] == "point_in_time_all_a_share"


def test_market_discovery_requests_all_statuses_and_includes_old_delistings(monkeypatch):
    from src.data_layer import market_ingest
    from src.data_layer.staged_ingest import _ENDPOINT_FIELDS
    from src.data_layer.tushare_policy import TushareEndpoint

    requested = []

    def response(context, client, request, audit, sleep):
        status = request.params["list_status"]
        requested.append(status)
        rows = {
            "L": [("000001.SZ", "20200101", None), ("000002.SZ", "20250101", None)],
            "D": [("600000.SH", "20200101", "20240601"), ("600001.SH", "20200101", "20230101")],
        }.get(status, [])
        frame = pd.DataFrame(
            [
                {
                    "ts_code": code,
                    "list_status": status,
                    "list_date": listed,
                    "delist_date": delisted,
                    "name": "test",
                    "industry": None,
                    "market": "主板",
                    "exchange": "SZSE" if code.endswith("SZ") else "SSE",
                }
                for code, listed, delisted in rows
            ],
            columns=_ENDPOINT_FIELDS[TushareEndpoint.STOCK_BASIC],
        )
        return frame, 1

    monkeypatch.setattr(market_ingest, "_open_environment_client", lambda **kwargs: object())
    monkeypatch.setattr(market_ingest, "AuditLedger", lambda _: object())
    monkeypatch.setattr(market_ingest, "_request_with_retry", response)
    pool = market_ingest.discover_pool(DateWindow("2024-01-01", "2024-12-31"), "studio-market-test")
    assert requested == ["L", "D", "P", "G"]
    assert pool == ["000001.SZ", "600000.SH"]


def test_studio_uses_year_of_warmup(pipeline, monkeypatch):  # noqa: F811
    plan, _, _ = pipeline
    original = studio.backtest._run_strategy_backtest
    observed = []

    async def capture(artifact, pool, start, end, *args, **kwargs):
        observed.append((start, kwargs["history_start_time"]))
        return await original(artifact, pool, start, end, *args, **kwargs)

    monkeypatch.setattr(studio.backtest, "_run_strategy_backtest", capture)
    asyncio.run(studio.run(jobs.Job(job_id="b" * 64, name="studio"), plan=plan))
    assert all(history == "2024-01-02" for _, history in observed)
    assert observed[0][0] == "2025-01-01"
    assert observed[-1][0] == "2025-10-02"
