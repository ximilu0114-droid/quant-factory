"""Campaign scope comes from verified physical snapshots, never a logical slice."""

from dataclasses import replace

import pandas as pd
import pytest

from src.data_access import (
    DataAccessDenied,
    DateWindow,
    SnapshotObjectProvenance,
    open_sealed_dev_session,
)
from tests.test_dev_snapshot_store import _authorization, _context, _sources, _store


def _published_session(tmp_path, *, later_information=False, older_reference=False):
    roots, provenance = _sources(tmp_path / "source")
    if not later_information:
        provenance = tuple(
            replace(
                entry,
                available_at="2026-08-03T16:00:00+08:00",
                fetched_at="2026-08-03T16:00:00+08:00",
            )
            for entry in provenance
        )
    if older_reference:
        pd.DataFrame(
            {"ts_code": ["000001.SZ"], "list_date": ["20000101"], "delist_date": [None]}
        ).to_parquet(roots["raw"] / "stock-basic.parquet", index=False)
        provenance += (
            SnapshotObjectProvenance(
                root_id="raw",
                relative_path="stock-basic.parquet",
                source="tushare.stock_basic",
                event_time=DateWindow("2000-01-01", "2000-01-01"),
                available_at="2026-08-03T16:00:00+08:00",
                fetched_at="2026-08-03T16:00:00+08:00",
                as_of="2026-08-03",
                request={"endpoint": "stock_basic", "list_status": "L"},
            ),
        )
    store = _store(tmp_path)
    published = store.publish(context=_context(), source_roots=roots, provenance=provenance)
    session = open_sealed_dev_session(
        _authorization(locked_oos_start=None),
        snapshot_store=store,
        snapshot_id=published.manifest.snapshot_id,
        start="2026-08-03",
        end="2026-08-03",
        actor="synthetic-campaign-scope",
    )
    return session, published


def test_narrow_logical_session_reports_complete_verified_physical_coverage(tmp_path):
    session, published = _published_session(tmp_path)
    assert session.window == DateWindow("2026-08-03", "2026-08-03")
    assert session.physical_snapshot_window() == published.manifest.coverage
    assert session.physical_snapshot_window() == DateWindow("2026-08-01", "2026-08-03")
    assert not session.window.contains(session.physical_snapshot_window())


def test_physical_scope_rejects_missing_manifest_and_substituted_permit(tmp_path):
    session, _ = _published_session(tmp_path)
    with pytest.raises(DataAccessDenied, match="physical snapshot"):
        replace(session, _sealed_manifest=None).physical_snapshot_window()
    with pytest.raises(DataAccessDenied, match="physical snapshot"):
        replace(
            session,
            raw_permit=replace(session.raw_permit, snapshot_manifest_hash="a" * 64),
        ).physical_snapshot_window()


def test_physical_scope_includes_information_beyond_market_coverage(tmp_path):
    session, published = _published_session(tmp_path, later_information=True)
    assert published.manifest.max_event_date > published.manifest.coverage.end
    assert session.physical_snapshot_window() == DateWindow("2026-08-01", "2026-08-04")
    assert not published.manifest.coverage.contains(session.physical_snapshot_window())


def test_physical_scope_includes_historical_reference_dates(tmp_path):
    session, published = _published_session(tmp_path, older_reference=True)
    assert published.manifest.coverage == DateWindow("2026-08-01", "2026-08-03")
    assert session.physical_snapshot_window() == DateWindow("2000-01-01", "2026-08-03")


def test_physical_scope_revalidates_actual_sealed_bytes(tmp_path):
    session, published = _published_session(tmp_path)
    target = published.roots["raw"] / "daily.parquet"
    target.chmod(0o600)
    original = target.read_bytes()
    target.write_bytes(original + b"tampered")
    target.chmod(0o444)
    with pytest.raises(DataAccessDenied, match="physical snapshot"):
        session.physical_snapshot_window()
