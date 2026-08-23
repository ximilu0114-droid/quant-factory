"""Contracts for the isolated M1 RAW-shard to Qlib converter."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from src.data_access import AccessPurpose, AuditLedger, DataPlane, DateWindow, RunDataContext
from src.data_access.snapshot import ImmutableDevSnapshotStore, SnapshotObjectProvenance
from src.data_layer import qlib_converter

SHA_A = "a" * 64
STAMP = datetime(2026, 8, 4, 9, 30, tzinfo=UTC)


def _context() -> RunDataContext:
    return RunDataContext(
        run_id="staged-convert-test",
        actor="pytest",
        protocol_hash=SHA_A,
        snapshot_id="staged-raw-1",
        plane=DataPlane.DEV,
        purpose=AccessPurpose.INGEST,
    )


def _write_raw_tree(tmp_path: Path) -> tuple[Path, tuple[SnapshotObjectProvenance, ...]]:
    raw = tmp_path / "isolated-raw"
    daily_path = raw / "daily" / "part-000.parquet"
    calendar_path = raw / "trade_cal" / "part-000.parquet"
    daily_path.parent.mkdir(parents=True)
    calendar_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ"],
            "trade_date": ["20240102", "20240104"],
            "close": [10.0, 11.0],
        }
    ).to_parquet(daily_path, index=False)
    pd.DataFrame(
        {
            "exchange": ["SSE", "SSE", "SSE"],
            "cal_date": ["20240102", "20240103", "20240104"],
            "is_open": [1, 1, 1],
        }
    ).to_parquet(calendar_path, index=False)
    provenance = tuple(
        SnapshotObjectProvenance(
            root_id="raw",
            relative_path=path.relative_to(raw).as_posix(),
            source=f"tushare.{path.parent.name}",
            event_time=DateWindow("2024-01-02", "2024-01-04"),
            available_at=STAMP,
            fetched_at=STAMP,
            as_of="2024-01-04",
            request={"endpoint": path.parent.name},
        )
        for path in (daily_path, calendar_path)
    )
    return raw, provenance


def _raw_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _convert(raw: Path, provenance: tuple[SnapshotObjectProvenance, ...], target: Path):
    return qlib_converter.convert_staged(
        context=_context(),
        source_raw_root=raw,
        target_qlib_root=target,
        raw_provenance=provenance,
        window=DateWindow("2024-01-02", "2024-01-04"),
        fields=("close",),
    )


def test_convert_staged_writes_isolated_qlib_tree_and_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw, provenance = _write_raw_tree(tmp_path)
    legacy = tmp_path / "legacy-raw"
    legacy.mkdir()
    monkeypatch.setattr(qlib_converter, "RAW_DIR", legacy)
    monkeypatch.setattr(
        qlib_converter, "_load_daily", lambda: (_ for _ in ()).throw(AssertionError("legacy read"))
    )
    monkeypatch.setattr(
        qlib_converter,
        "convert",
        lambda **_: (_ for _ in ()).throw(AssertionError("legacy convert")),
    )

    result = _convert(raw, provenance, tmp_path / "fresh-qlib")

    assert (result.qlib_root / "calendars/day.txt").read_text() == (
        "2024-01-02\n2024-01-03\n2024-01-04\n"
    )
    assert (
        result.qlib_root / "instruments/all.txt"
    ).read_text() == "000001.SZ\t2024-01-02\t2024-01-04\n"
    assert (result.qlib_root / "features/000001.sz/close.day.bin").is_file()
    actual = {
        path.relative_to(result.qlib_root).as_posix()
        for path in result.qlib_root.rglob("*")
        if path.is_file()
    }
    assert {item.relative_path for item in result.provenance} == actual
    assert all(item.root_id == "qlib" for item in result.provenance)


def test_convert_staged_validates_and_writes_official_limit_prices(tmp_path: Path) -> None:
    raw, provenance = _write_raw_tree(tmp_path)
    limit_path = raw / "stk_limit" / "part-000.parquet"
    limit_path.parent.mkdir()
    pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ"],
            "trade_date": ["20240102", "20240104"],
            "pre_close": [10.0, 10.0],
            "up_limit": [10.8, 10.8],
            "down_limit": [9.2, 9.2],
        }
    ).to_parquet(limit_path, index=False)
    provenance += (
        SnapshotObjectProvenance(
            root_id="raw",
            relative_path=limit_path.relative_to(raw).as_posix(),
            source="tushare.stk_limit",
            event_time=DateWindow("2024-01-02", "2024-01-04"),
            available_at=STAMP,
            fetched_at=STAMP,
            as_of="2024-01-04",
            request={"endpoint": "stk_limit"},
        ),
    )

    result = qlib_converter.convert_staged(
        context=_context(),
        source_raw_root=raw,
        target_qlib_root=tmp_path / "fresh-limit-qlib",
        raw_provenance=provenance,
        window=DateWindow("2024-01-02", "2024-01-04"),
        fields=("close", "up_limit", "down_limit"),
    )

    feature_root = result.qlib_root / "features" / "000001.sz"
    assert (feature_root / "up_limit.day.bin").is_file()
    assert (feature_root / "down_limit.day.bin").is_file()


def test_convert_staged_uses_sealed_daily_reference_for_missing_limit_pre_close(
    tmp_path: Path,
) -> None:
    raw, provenance = _write_raw_tree(tmp_path)
    daily_path = raw / "daily" / "part-000.parquet"
    daily = pd.read_parquet(daily_path).assign(pre_close=[9.8, 10.8])
    daily.to_parquet(daily_path, index=False)
    limit_path = raw / "stk_limit" / "part-000.parquet"
    limit_path.parent.mkdir()
    pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ"],
            "trade_date": ["20240102", "20240104"],
            "pre_close": [float("nan"), float("nan")],
            "up_limit": [10.8, 11.8],
            "down_limit": [8.8, 9.8],
        }
    ).to_parquet(limit_path, index=False)
    provenance += (
        SnapshotObjectProvenance(
            root_id="raw",
            relative_path=limit_path.relative_to(raw).as_posix(),
            source="tushare.stk_limit",
            event_time=DateWindow("2024-01-02", "2024-01-04"),
            available_at=STAMP,
            fetched_at=STAMP,
            as_of="2024-01-04",
            request={"endpoint": "stk_limit"},
        ),
    )

    result = qlib_converter.convert_staged(
        context=_context(),
        source_raw_root=raw,
        target_qlib_root=tmp_path / "missing-limit-reference-qlib",
        raw_provenance=provenance,
        window=DateWindow("2024-01-02", "2024-01-04"),
        fields=("close", "up_limit", "down_limit"),
    )

    assert (result.qlib_root / "features/000001.sz/up_limit.day.bin").is_file()


def test_convert_staged_preserves_official_limits_without_daily_reference(
    tmp_path: Path,
) -> None:
    raw, provenance = _write_raw_tree(tmp_path)
    daily_path = raw / "daily" / "part-000.parquet"
    daily = pd.read_parquet(daily_path).assign(pre_close=[9.8, 10.8])
    daily.to_parquet(daily_path, index=False)
    limit_path = raw / "stk_limit" / "part-000.parquet"
    limit_path.parent.mkdir()
    pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "trade_date": ["20240103"],
            "pre_close": [float("nan")],
            "up_limit": [10.8],
            "down_limit": [9.2],
        }
    ).to_parquet(limit_path, index=False)
    provenance += (
        SnapshotObjectProvenance(
            root_id="raw",
            relative_path=limit_path.relative_to(raw).as_posix(),
            source="tushare.stk_limit",
            event_time=DateWindow("2024-01-03", "2024-01-03"),
            available_at=STAMP,
            fetched_at=STAMP,
            as_of="2024-01-04",
            request={"endpoint": "stk_limit"},
        ),
    )

    result = qlib_converter.convert_staged(
        context=_context(),
        source_raw_root=raw,
        target_qlib_root=tmp_path / "missing-daily-reference-qlib",
        raw_provenance=provenance,
        window=DateWindow("2024-01-02", "2024-01-04"),
        fields=("close", "up_limit", "down_limit"),
    )

    validation = result.report["limit_reference_validation"]
    assert validation == {
        "row_count": 1,
        "provider_pre_close_observed_count": 0,
        "daily_pre_close_fallback_count": 0,
        "unmatched_reference_count": 1,
        "unmatched_reference_sample": [{"ts_code": "000001.SZ", "trade_date": "2024-01-03"}],
        "policy": "OFFICIAL_LIMITS_WITH_REFERENCE_WHEN_AVAILABLE",
    }
    assert all(
        item.request["limit_reference_validation"]["unmatched_reference_count"] == 1
        for item in result.provenance
    )


def test_convert_staged_rejects_inverted_official_limit_prices(tmp_path: Path) -> None:
    raw, provenance = _write_raw_tree(tmp_path)
    limit_path = raw / "stk_limit" / "part-000.parquet"
    limit_path.parent.mkdir()
    pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "trade_date": ["20240102"],
            "pre_close": [10.0],
            "up_limit": [9.0],
            "down_limit": [9.2],
        }
    ).to_parquet(limit_path, index=False)
    provenance += (
        SnapshotObjectProvenance(
            root_id="raw",
            relative_path=limit_path.relative_to(raw).as_posix(),
            source="tushare.stk_limit",
            event_time=DateWindow("2024-01-02", "2024-01-02"),
            available_at=STAMP,
            fetched_at=STAMP,
            as_of="2024-01-04",
            request={"endpoint": "stk_limit"},
        ),
    )

    with pytest.raises(qlib_converter.StagedConversionError, match="down_limit <= pre_close"):
        qlib_converter.convert_staged(
            context=_context(),
            source_raw_root=raw,
            target_qlib_root=tmp_path / "invalid-limit-qlib",
            raw_provenance=provenance,
            window=DateWindow("2024-01-02", "2024-01-04"),
            fields=("close", "up_limit", "down_limit"),
        )


def test_convert_result_publishes_as_immutable_snapshot_with_frozen_nested_request(
    tmp_path: Path,
) -> None:
    raw, raw_provenance = _write_raw_tree(tmp_path)
    result = _convert(raw, raw_provenance, tmp_path / "fresh-qlib")

    published = ImmutableDevSnapshotStore(
        tmp_path / "snapshots", audit=AuditLedger(tmp_path / "audit.sqlite3")
    ).publish(
        context=_context(),
        source_roots={"raw": raw, "qlib": result.qlib_root},
        provenance=raw_provenance + result.provenance,
    )

    qlib_entry = next(entry for entry in published.manifest.entries if entry.root_id == "qlib")
    assert qlib_entry.request["window"] == {"start": "2024-01-02", "end": "2024-01-04"}
    with pytest.raises(TypeError):
        qlib_entry.request["window"]["start"] = "2000-01-01"  # type: ignore[index]


def test_snapshot_publish_rejects_qlib_tampering_after_staged_conversion(tmp_path: Path) -> None:
    raw, raw_provenance = _write_raw_tree(tmp_path)
    result = _convert(raw, raw_provenance, tmp_path / "fresh-qlib")
    feature = result.qlib_root / "features/000001.sz/close.day.bin"
    payload = bytearray(feature.read_bytes())
    payload[-1] ^= 0x01
    feature.write_bytes(payload)

    store = ImmutableDevSnapshotStore(
        tmp_path / "snapshots", audit=AuditLedger(tmp_path / "audit.sqlite3")
    )
    with pytest.raises(Exception, match="transform proof|content set"):
        store.publish(
            context=_context(),
            source_roots={"raw": raw, "qlib": result.qlib_root},
            provenance=raw_provenance + result.provenance,
        )

    assert not (store.root / _context().snapshot_id).exists()


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("missing_provenance", "一一对应"),
        ("extra_provenance", "一一对应"),
        ("duplicate_daily_key", "重复主键"),
        ("out_of_window", "越出请求窗口"),
        ("missing_calendar", "缺少 trade_cal"),
        ("symlink", "staging tree"),
    ],
)
def test_convert_staged_rejects_bad_inputs_and_cleans_new_target(
    tmp_path: Path, mutation: str, match: str
) -> None:
    raw, provenance = _write_raw_tree(tmp_path)
    target = tmp_path / f"qlib-{mutation}"
    if mutation == "missing_provenance":
        provenance = provenance[:1]
    elif mutation == "extra_provenance":
        provenance = provenance + (
            SnapshotObjectProvenance(
                root_id="raw",
                relative_path="daily/not-present.parquet",
                source="tushare.daily",
                event_time=DateWindow("2024-01-02", "2024-01-04"),
                available_at=STAMP,
                fetched_at=STAMP,
                as_of="2024-01-04",
                request={"endpoint": "daily"},
            ),
        )
    elif mutation == "duplicate_daily_key":
        pd.DataFrame(
            {"ts_code": ["000001.SZ"], "trade_date": ["20240102"], "close": [12.0]}
        ).to_parquet(raw / "daily" / "part-001.parquet", index=False)
        provenance = provenance + (
            provenance[0].__class__(
                root_id="raw",
                relative_path="daily/part-001.parquet",
                source="tushare.daily",
                event_time=DateWindow("2024-01-02", "2024-01-04"),
                available_at=STAMP,
                fetched_at=STAMP,
                as_of="2024-01-04",
                request={"endpoint": "daily"},
            ),
        )
    elif mutation == "out_of_window":
        pd.DataFrame(
            {"ts_code": ["000001.SZ"], "trade_date": ["20240105"], "close": [12.0]}
        ).to_parquet(raw / "daily" / "part-001.parquet", index=False)
        provenance = provenance + (
            provenance[0].__class__(
                root_id="raw",
                relative_path="daily/part-001.parquet",
                source="tushare.daily",
                event_time=DateWindow("2024-01-02", "2024-01-05"),
                available_at=STAMP,
                fetched_at=STAMP,
                as_of="2024-01-04",
                request={"endpoint": "daily"},
            ),
        )
    elif mutation == "missing_calendar":
        for path in (raw / "trade_cal").iterdir():
            path.unlink()
        (raw / "trade_cal").rmdir()
        provenance = (provenance[0],)
    elif mutation == "symlink":
        (raw / "daily" / "link.parquet").symlink_to(raw / "daily" / "part-000.parquet")

    before = _raw_bytes(raw)
    with pytest.raises(qlib_converter.StagedConversionError, match=match):
        _convert(raw, provenance, target)
    assert not target.exists()
    assert _raw_bytes(raw) == before


def test_convert_staged_rejects_legacy_source_and_existing_target(
    tmp_path: Path, monkeypatch
) -> None:
    raw, provenance = _write_raw_tree(tmp_path)
    monkeypatch.setattr(qlib_converter, "RAW_DIR", raw)
    with pytest.raises(qlib_converter.StagedConversionError, match="legacy RAW_DIR"):
        _convert(raw, provenance, tmp_path / "target")

    other_raw, other_provenance = _write_raw_tree(tmp_path / "other")
    target = tmp_path / "already-there"
    target.mkdir()
    marker = target / "keep"
    marker.write_text("preserve")
    with pytest.raises(qlib_converter.StagedConversionError, match="全新"):
        _convert(other_raw, other_provenance, target)
    assert marker.read_text() == "preserve"


@pytest.mark.parametrize(
    ("daily_update", "fields", "match"),
    [
        ({"close": [1e39, 11.0]}, ("close",), "float32 有限范围"),
        (
            {
                "open": [10.0, 11.0],
                "high": [9.0, 12.0],
                "low": [8.0, 10.0],
                "close": [9.5, 11.5],
            },
            ("close",),
            "OHLC 不满足",
        ),
    ],
)
def test_convert_staged_rejects_invalid_market_values_and_cleans_target(
    tmp_path: Path, daily_update: dict[str, list[float]], fields: tuple[str, ...], match: str
) -> None:
    raw, provenance = _write_raw_tree(tmp_path)
    path = raw / "daily" / "part-000.parquet"
    daily = pd.read_parquet(path)
    for column, values in daily_update.items():
        daily[column] = values
    daily.to_parquet(path, index=False)
    target = tmp_path / "bad-values"

    with pytest.raises(qlib_converter.StagedConversionError, match=match):
        qlib_converter.convert_staged(
            context=_context(),
            source_raw_root=raw,
            target_qlib_root=target,
            raw_provenance=provenance,
            window=DateWindow("2024-01-02", "2024-01-04"),
            fields=fields,
        )
    assert not target.exists()


@pytest.mark.parametrize(
    ("calendar", "match"),
    [
        ({"exchange": ["SSE"] * 3, "cal_date": ["20240102", "20240103", "20240104"]}, "is_open"),
        (
            {
                "exchange": ["SSE"] * 3,
                "cal_date": ["20240102", "20240103", "20240104"],
                "is_open": [1, 0, 1],
            },
            "is_open=1",
        ),
    ],
)
def test_convert_staged_requires_open_sse_calendar(
    tmp_path: Path, calendar: dict[str, list[object]], match: str
) -> None:
    raw, provenance = _write_raw_tree(tmp_path)
    pd.DataFrame(calendar).to_parquet(raw / "trade_cal" / "part-000.parquet", index=False)
    target = tmp_path / "bad-calendar"

    with pytest.raises(qlib_converter.StagedConversionError, match=match):
        _convert(raw, provenance, target)
    assert not target.exists()


def test_convert_staged_allows_root_owned_system_compatibility_symlink_when_available(
    tmp_path: Path,
) -> None:
    compatibility_link = Path("/var")
    if not compatibility_link.is_symlink() or compatibility_link.lstat().st_uid != 0:
        pytest.skip("no root-owned /var compatibility symlink")
    raw, provenance = _write_raw_tree(tmp_path)
    resolved_base = compatibility_link.resolve()
    try:
        suffix = raw.resolve().relative_to(resolved_base)
    except ValueError:
        pytest.skip("pytest temporary directory is not reachable through /var")
    lexical_raw = compatibility_link / suffix
    if lexical_raw.resolve() != raw.resolve():
        pytest.skip("/var does not provide a canonical equivalent for this temporary directory")

    result = _convert(lexical_raw, provenance, tmp_path / "compatibility-qlib")
    assert result.qlib_root.is_dir()
