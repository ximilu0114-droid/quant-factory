from __future__ import annotations

import pandas as pd
import pytest

from src.data_access import DataAccessDenied
from src.data_layer import qlib_converter


def test_calendar_keeps_market_day_missing_from_narrow_stock_pool(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    raw_dir = tmp_path / "raw"
    (raw_dir / "trade_cal").mkdir(parents=True)
    pd.DataFrame(
        {
            "cal_date": ["20240102", "20240103", "20240104"],
            "is_open": [1, 1, 1],
        }
    ).to_parquet(raw_dir / "trade_cal" / "all.parquet", index=False)
    monkeypatch.setattr(qlib_converter, "RAW_DIR", raw_dir)
    # 单股在 1 月 3 日停牌，因此 daily 没有这一行。
    daily = pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ"],
            "trade_date": pd.to_datetime(["2024-01-02", "2024-01-04"]),
        }
    )

    assert qlib_converter._build_calendar(daily) == [
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
    ]


def test_calendar_keeps_leading_and_trailing_days_without_pool_quotes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    raw_dir = tmp_path / "raw"
    (raw_dir / "trade_cal").mkdir(parents=True)
    pd.DataFrame(
        {
            "cal_date": ["20240102", "20240103", "20240104"],
            "is_open": [1, 1, 1],
        }
    ).to_parquet(raw_dir / "trade_cal" / "all.parquet", index=False)
    monkeypatch.setattr(qlib_converter, "RAW_DIR", raw_dir)
    daily = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "trade_date": pd.to_datetime(["2024-01-03"]),
        }
    )

    assert qlib_converter._build_calendar(daily) == [
        "2024-01-02",
        "2024-01-03",
        "2024-01-04",
    ]


def test_calendar_requires_explicit_degraded_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(qlib_converter, "RAW_DIR", tmp_path / "raw")
    daily = pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "trade_date": pd.to_datetime(["2024-01-02"]),
        }
    )

    with pytest.raises(FileNotFoundError, match="trade_cal"):
        qlib_converter._build_calendar(daily)
    assert qlib_converter._build_calendar(
        daily,
        allow_daily_fallback=True,
    ) == ["2024-01-02"]


def test_existing_bin_calendar_only_allows_tail_extension(tmp_path) -> None:
    target = tmp_path / "qlib"
    (target / "calendars").mkdir(parents=True)
    (target / "features" / "000001.sz").mkdir(parents=True)
    (target / "calendars" / "day.txt").write_text(
        "2024-01-02\n2024-01-04\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="clean"):
        qlib_converter._resolve_calendar_update(
            ["2024-01-02", "2024-01-03", "2024-01-04"],
            target,
        )

    assert qlib_converter._resolve_calendar_update(
        ["2024-01-02", "2024-01-04", "2024-01-05"],
        target,
    ) == ["2024-01-02", "2024-01-04", "2024-01-05"]
    assert qlib_converter._resolve_calendar_update(
        ["2024-01-04"],
        target,
    ) == ["2024-01-02", "2024-01-04"]


def test_legacy_convert_is_permanently_blocked_before_read_or_clean(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    target = tmp_path / "qlib"
    target.mkdir()
    sentinel = target / "keep.bin"
    sentinel.write_bytes(b"must-survive")
    monkeypatch.setattr(
        qlib_converter,
        "_load_daily",
        lambda: (_ for _ in ()).throw(AssertionError("RAW read attempted")),
    )

    with pytest.raises(DataAccessDenied, match=r"\[BLOCKED\].*永久关闭.*snapshot"):
        qlib_converter.convert(target_dir=target, clean=True)

    assert sentinel.read_bytes() == b"must-survive"
