from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data_access import DateWindow, DevDataSession
from src.data_layer.index_universe import (
    IndexConstituentSnapshot,
    IndexUniverseError,
    PointInTimeIndexUniverse,
    load_point_in_time_index_universe,
)


def _part(path: Path, rows: list[dict[str, object]]) -> Path:
    frame = pd.DataFrame(
        rows,
        columns=("index_code", "con_code", "trade_date", "weight"),
    )
    frame.to_parquet(path, index=False)
    return path


def _session(
    monkeypatch: pytest.MonkeyPatch,
    parts: tuple[Path, ...],
    *,
    start: str = "2024-01-01",
    end: str = "2024-12-31",
) -> DevDataSession:
    session = object.__new__(DevDataSession)
    object.__setattr__(session, "window", DateWindow(start, end))
    object.__setattr__(
        session,
        "raw_permit",
        SimpleNamespace(snapshot_manifest_hash="a" * 64),
    )
    object.__setattr__(
        session,
        "qlib_permit",
        SimpleNamespace(snapshot_manifest_hash="a" * 64),
    )
    shards = []
    for sequence, part in enumerate(parts, start=1):
        frame = pd.read_parquet(part)
        if frame.empty:
            month = pd.Timestamp("2024-01-01")
            index_code = "000300.SH"
        else:
            first_date = str(frame.iloc[0]["trade_date"]).replace("-", "")
            parsed = pd.to_datetime(first_date, format="%Y%m%d", errors="coerce")
            month = (
                pd.Timestamp("2024-01-01")
                if pd.isna(parsed)
                else pd.Timestamp(parsed).replace(day=1)
            )
            index_code = str(frame.iloc[0]["index_code"])
        shards.append(
            SimpleNamespace(
                relative_path=f"index_weight/request-{sequence:06d}.parquet",
                request={
                    "endpoint": "index_weight",
                    "params": {
                        "index_code": index_code,
                        "start_date": month.strftime("%Y%m%d"),
                        "end_date": (month + pd.offsets.MonthEnd(0)).strftime("%Y%m%d"),
                    },
                },
                frame=frame,
            )
        )
    monkeypatch.setattr(
        DevDataSession,
        "read_sealed_raw_parquet_table",
        lambda _self, table: tuple(shards) if table == "index_weight" else (),
    )
    return session


def test_loaded_membership_is_bound_to_the_session_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parts = tuple(
        _part(
            tmp_path / f"{month}.parquet",
            [
                {
                    "index_code": "000300.SH",
                    "con_code": f"00000{month}.SZ",
                    "trade_date": f"20240{month}02",
                    "weight": 100.0,
                }
            ],
        )
        for month in (1, 2, 3)
    )
    universe = load_point_in_time_index_universe(
        _session(monkeypatch, parts, start="2024-02-01", end="2024-02-29"),
        "000300.SH",
    )

    # A prior constituent seed remains necessary before the first in-window
    # effective date, but future membership cannot enter the candidate union.
    assert universe.members_on("2024-02-01") == frozenset({"000001.SZ"})
    assert universe.members_on("2024-02-02") == frozenset({"000002.SZ"})
    assert universe.all_members == frozenset({"000001.SZ", "000002.SZ"})
    assert universe.last_effective_date == pd.Timestamp("2024-02-02")
    assert universe.diagnostics()["authorized_window"] == {
        "start": "2024-02-01",
        "end": "2024-02-29",
    }
    for day in ("2024-01-31", "2024-03-01"):
        with pytest.raises(IndexUniverseError, match="授权窗口"):
            universe.members_on(day)
    with pytest.raises(IndexUniverseError, match="授权窗口"):
        universe.members_between("2024-02-01", "2024-03-01")


def test_membership_uses_only_latest_snapshot_effective_on_the_requested_day(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    january = _part(
        tmp_path / "january.parquet",
        [
            {
                "index_code": "000300.SH",
                "con_code": "000001.SZ",
                "trade_date": "20240102",
                "weight": 100.0,
            },
        ],
    )
    february = _part(
        tmp_path / "february.parquet",
        [
            {
                "index_code": "000300.SH",
                "con_code": "000002.SZ",
                "trade_date": "20240201",
                "weight": 100.0,
            },
        ],
    )
    universe = load_point_in_time_index_universe(
        _session(monkeypatch, (january, february)),
        "000300.sh",
    )

    with pytest.raises(IndexUniverseError, match="之前没有已生效"):
        universe.members_on("2024-01-01")
    assert universe.members_on("2024-01-31") == frozenset({"000001.SZ"})
    assert universe.members_on("2024-02-01") == frozenset({"000002.SZ"})
    assert universe.snapshot_on("2024-01-31").effective_date == pd.Timestamp("2024-01-02")
    assert universe.members_between("2024-01-15", "2024-02-02") == frozenset(
        {"000001.SZ", "000002.SZ"}
    )
    assert len(universe.schedule_hash) == 64
    assert universe.diagnostics()["historical_availability"] == "UNVERIFIED"
    assert universe.research_ready is False
    assert universe.diagnostics()["research_blockers"] == [
        "index_weight_historical_available_at_unverified",
        "index_weight_provider_completeness_unverified",
    ]
    with pytest.raises(IndexUniverseError, match="DEMO/UNVERIFIED"):
        universe.assert_research_ready()


def test_loader_rejects_cross_shard_duplicate_primary_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = {
        "index_code": "000300.SH",
        "con_code": "000001.SZ",
        "trade_date": "20240102",
        "weight": 100.0,
    }
    parts = (
        _part(tmp_path / "one.parquet", [row]),
        _part(tmp_path / "two.parquet", [row]),
    )

    with pytest.raises(IndexUniverseError, match="跨 shard 重复主键"):
        load_point_in_time_index_universe(_session(monkeypatch, parts), "000300.SH")


@pytest.mark.parametrize(
    ("row_update", "match"),
    [
        ({"trade_date": "2024-01-02"}, "YYYYMMDD"),
        ({"con_code": "AAPL.US"}, "非规范 con_code"),
        ({"weight": float("inf")}, r"\(0, 100\]"),
    ],
)
def test_loader_rejects_invalid_constituent_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    row_update: dict[str, object],
    match: str,
) -> None:
    row = {
        "index_code": "000300.SH",
        "con_code": "000001.SZ",
        "trade_date": "20240102",
        "weight": 100.0,
    }
    row.update(row_update)
    part = _part(tmp_path / "invalid.parquet", [row])

    with pytest.raises(IndexUniverseError, match=match):
        load_point_in_time_index_universe(_session(monkeypatch, (part,)), "000300.SH")


def test_loader_requires_an_authorized_index_weight_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(IndexUniverseError, match="不含 index_weight"):
        load_point_in_time_index_universe(_session(monkeypatch, ()), "000300.SH")


def test_loader_rejects_legacy_unsealed_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    part = _part(
        tmp_path / "weights.parquet",
        [
            {
                "index_code": "000300.SH",
                "con_code": "000001.SZ",
                "trade_date": "20240102",
                "weight": 100.0,
            }
        ],
    )
    session = _session(monkeypatch, (part,))
    object.__setattr__(session, "raw_permit", SimpleNamespace(snapshot_manifest_hash=None))

    with pytest.raises(IndexUniverseError, match="sealed DEV snapshot"):
        load_point_in_time_index_universe(session, "000300.SH")


def test_monthly_snapshot_cannot_be_forward_filled_beyond_the_next_month() -> None:
    universe = PointInTimeIndexUniverse(
        "000300.SH",
        (
            IndexConstituentSnapshot(
                effective_date=pd.Timestamp("2024-01-31"),
                weights={"000001.SZ": 100.0},
            ),
        ),
    )

    assert universe.members_on("2024-02-29") == frozenset({"000001.SZ"})
    with pytest.raises(IndexUniverseError, match="月度成分快照已过期"):
        universe.members_on("2024-03-01")


def test_snapshot_weight_sum_must_prove_complete_membership() -> None:
    with pytest.raises(IndexUniverseError, match="权重合计 60.*无法证明完整"):
        IndexConstituentSnapshot(
            effective_date=pd.Timestamp("2024-01-31"),
            weights={"000001.SZ": 60.0},
        )


def test_loader_rejects_missing_complete_request_month(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    january = _part(
        tmp_path / "january.parquet",
        [
            {
                "index_code": "000300.SH",
                "con_code": "000001.SZ",
                "trade_date": "20240131",
                "weight": 100.0,
            }
        ],
    )
    march = _part(
        tmp_path / "march.parquet",
        [
            {
                "index_code": "000300.SH",
                "con_code": "000001.SZ",
                "trade_date": "20240329",
                "weight": 100.0,
            }
        ],
    )

    with pytest.raises(IndexUniverseError, match="月度覆盖不连续"):
        load_point_in_time_index_universe(
            _session(monkeypatch, (january, march)),
            "000300.SH",
        )
