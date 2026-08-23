from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_layer import tushare_fetcher


@pytest.fixture(autouse=True)
def _exercise_retained_m1_ingest_algorithms(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests cover helpers retained for M1, not the public M0 gate."""
    monkeypatch.setattr(
        tushare_fetcher,
        "assert_mutable_ingest_available",
        lambda: None,
    )


class FakeDailyPro:
    def __init__(self):
        self.calls: dict[str, list[dict]] = {
            "daily": [],
            "adj_factor": [],
            "daily_basic": [],
        }

    def _response(self, endpoint: str, **kwargs) -> pd.DataFrame:
        self.calls[endpoint].append(dict(kwargs))
        dates = pd.date_range(
            pd.to_datetime(kwargs["start_date"], format="%Y%m%d"),
            pd.to_datetime(kwargs["end_date"], format="%Y%m%d"),
            freq="D",
        )
        rows = [
            {
                "ts_code": kwargs["ts_code"],
                "trade_date": date.strftime("%Y%m%d"),
                "payload": float(date.day),
            }
            for date in reversed(dates)
        ]
        # 模拟接口在单个响应中返回重复键；最后一行应该获胜。
        if rows:
            duplicate = dict(rows[0])
            duplicate["payload"] = 10_000.0 + duplicate["payload"]
            rows.append(duplicate)
        return pd.DataFrame(rows)

    def daily(self, **kwargs) -> pd.DataFrame:
        return self._response("daily", **kwargs)

    def adj_factor(self, **kwargs) -> pd.DataFrame:
        return self._response("adj_factor", **kwargs)

    def daily_basic(self, **kwargs) -> pd.DataFrame:
        return self._response("daily_basic", **kwargs)


@pytest.mark.parametrize(
    ("table", "fetch_name", "extra_kwargs"),
    [
        ("daily", "fetch_daily", {"incremental": False}),
        ("adj_factor", "fetch_adj_factor", {}),
        ("daily_basic", "fetch_daily_basic", {}),
    ],
)
def test_daily_endpoints_use_complete_windows_and_merge_cache(
    monkeypatch,
    table: str,
    fetch_name: str,
    extra_kwargs: dict,
) -> None:
    pro = FakeDailyPro()
    existing = pd.DataFrame(
        [
            {"ts_code": "000001.SZ", "trade_date": "20240103", "payload": -1.0},
            {"ts_code": "999999.SZ", "trade_date": "20231229", "payload": 7.0},
        ]
    )
    saved: dict[str, object] = {}

    monkeypatch.setattr(tushare_fetcher, "get_pro", lambda: pro)
    monkeypatch.setattr(tushare_fetcher, "DAILY_REQUEST_WINDOW_DAYS", 3)
    monkeypatch.setattr(
        tushare_fetcher,
        "_load_existing",
        lambda requested_table: (existing.copy() if requested_table == table else pd.DataFrame()),
    )

    def fake_save(frame: pd.DataFrame, requested_table: str) -> Path:
        saved["table"] = requested_table
        saved["frame"] = frame.copy()
        return Path("/tmp") / requested_table / "all.parquet"

    monkeypatch.setattr(tushare_fetcher, "_save_parquet", fake_save)
    monkeypatch.setattr(tushare_fetcher.time, "sleep", lambda _seconds: None)

    result = getattr(tushare_fetcher, fetch_name)(
        ["000001.SZ"],
        "2024-01-01",
        "2024-01-08",
        **extra_kwargs,
    )

    calls = pro.calls[table]
    assert [(call["start_date"], call["end_date"]) for call in calls] == [
        ("20240101", "20240103"),
        ("20240104", "20240106"),
        ("20240107", "20240108"),
    ]
    if table == "daily_basic":
        assert all("fields" in call for call in calls)

    stock_rows = result[result["ts_code"].eq("000001.SZ")]
    assert stock_rows["trade_date"].tolist() == [
        "20240101",
        "20240102",
        "20240103",
        "20240104",
        "20240105",
        "20240106",
        "20240107",
        "20240108",
    ]
    assert not result.duplicated(["ts_code", "trade_date"]).any()
    assert (
        stock_rows.loc[
            stock_rows["trade_date"].eq("20240103"),
            "payload",
        ].item()
        == 10_003.0
    )
    assert result.loc[result["ts_code"].eq("999999.SZ"), "payload"].item() == 7.0
    assert saved["table"] == table
    pd.testing.assert_frame_equal(saved["frame"], result)


def test_incremental_daily_uses_each_security_cache_boundary(
    monkeypatch,
) -> None:
    pro = FakeDailyPro()
    existing = pd.DataFrame(
        [
            {"ts_code": "000001.SZ", "trade_date": "20240102", "payload": 2.0},
            {"ts_code": "000002.SZ", "trade_date": "20240104", "payload": 4.0},
        ]
    )

    monkeypatch.setattr(tushare_fetcher, "get_pro", lambda: pro)
    monkeypatch.setattr(tushare_fetcher, "DAILY_REQUEST_WINDOW_DAYS", 3)
    monkeypatch.setattr(
        tushare_fetcher,
        "_load_existing",
        lambda table: existing.copy() if table == "daily" else pd.DataFrame(),
    )
    monkeypatch.setattr(
        tushare_fetcher,
        "_save_parquet",
        lambda frame, table: Path("/tmp") / table / "all.parquet",
    )
    monkeypatch.setattr(tushare_fetcher.time, "sleep", lambda _seconds: None)

    result = tushare_fetcher.fetch_daily(
        ["000001.SZ", "000002.SZ"],
        "2024-01-01",
        "2024-01-08",
    )

    assert [
        (call["ts_code"], call["start_date"], call["end_date"]) for call in pro.calls["daily"]
    ] == [
        ("000001.SZ", "20240103", "20240105"),
        ("000001.SZ", "20240106", "20240108"),
        ("000002.SZ", "20240105", "20240107"),
        ("000002.SZ", "20240108", "20240108"),
    ]
    assert result[result["ts_code"].eq("000001.SZ")]["trade_date"].min() == "20240102"
    assert result[result["ts_code"].eq("000002.SZ")]["trade_date"].min() == "20240104"
    assert not result.duplicated(["ts_code", "trade_date"]).any()


def test_request_windows_cover_leap_day_without_overlap_or_gaps(
    monkeypatch,
) -> None:
    monkeypatch.setattr(tushare_fetcher, "DAILY_REQUEST_WINDOW_DAYS", 3)

    windows = tushare_fetcher._request_date_windows(
        "2024-02-27",
        "2024-03-05",
    )

    assert windows == [
        ("20240227", "20240229"),
        ("20240301", "20240303"),
        ("20240304", "20240305"),
    ]
