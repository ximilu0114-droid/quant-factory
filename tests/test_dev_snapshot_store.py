"""Unit contracts for the M1 immutable DEV snapshot store.

The writer must attest both real file formats and caller-supplied acquisition
provenance; it must not infer a market waterline from a file name or from an
arbitrary legacy cache.
"""

from __future__ import annotations

import hashlib
import os
import stat
import struct
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

snapshot_module = pytest.importorskip(
    "src.data_access.snapshot",
    reason="M1 immutable DEV snapshot store has not been implemented",
)

from src.data_access import (
    AccessPurpose,
    AuditLedger,
    DataAccessDenied,
    DataPlane,
    DateWindow,
    RunDataContext,
    open_runtime_dev_session,
    open_sealed_dev_session,
)
from src.research_protocol.runtime import RunAuthorization

ImmutableDevSnapshotStore = snapshot_module.ImmutableDevSnapshotStore
SnapshotObjectProvenance = snapshot_module.SnapshotObjectProvenance
SnapshotIntegrityError = snapshot_module.SnapshotIntegrityError

SHA_A = "a" * 64
_STAMP = datetime(2026, 8, 4, 9, 30, tzinfo=UTC)


def _context(
    *, snapshot_id: str = "dev-20260803", purpose: AccessPurpose = AccessPurpose.INGEST
) -> RunDataContext:
    return RunDataContext(
        run_id="m1-publish-test",
        actor="pytest",
        protocol_hash=SHA_A,
        snapshot_id=snapshot_id,
        plane=DataPlane.DEV,
        purpose=purpose,
    )


def _sources(tmp_path: Path) -> tuple[dict[str, Path], tuple[SnapshotObjectProvenance, ...]]:
    """Create minimal RAW/Qlib objects plus explicit, authoritative waterlines."""
    raw = tmp_path / "raw"
    qlib = tmp_path / "qlib"
    (qlib / "calendars").mkdir(parents=True)
    (qlib / "instruments").mkdir()
    (qlib / "features" / "000001.SZ").mkdir(parents=True)
    raw.mkdir()

    pd.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ", "000001.SZ"],
            "trade_date": ["2026-08-01", "2026-08-02", "2026-08-03"],
            "close": [10.0, 10.1, 10.2],
        }
    ).to_parquet(raw / "daily.parquet", index=False)
    (qlib / "calendars" / "day.txt").write_text(
        "2026-08-01\n2026-08-02\n2026-08-03\n", encoding="utf-8"
    )
    (qlib / "instruments" / "all.txt").write_text(
        "000001.SZ\t2026-08-01\t2026-08-03\n", encoding="utf-8"
    )
    (qlib / "features" / "000001.SZ" / "close.day.bin").write_bytes(
        struct.pack("<3f", 0.0, 10.0, 10.2)
    )

    waterline = DateWindow("2026-08-01", "2026-08-03")
    provenance = (
        SnapshotObjectProvenance(
            root_id="raw",
            relative_path="daily.parquet",
            source="tushare.daily",
            event_time=waterline,
            available_at=_STAMP,
            fetched_at=_STAMP,
            as_of="2026-08-03",
            request={"endpoint": "daily", "trade_date": "20260803"},
        ),
        SnapshotObjectProvenance(
            root_id="qlib",
            relative_path="calendars/day.txt",
            source="qlib.convert",
            event_time=waterline,
            available_at=_STAMP,
            fetched_at=_STAMP,
            as_of=date(2026, 8, 3),
            request={"artifact": "calendar"},
        ),
        SnapshotObjectProvenance(
            root_id="qlib",
            relative_path="instruments/all.txt",
            source="qlib.convert",
            event_time=waterline,
            available_at=_STAMP,
            fetched_at=_STAMP,
            as_of="2026-08-03",
            request={"artifact": "instruments"},
        ),
        SnapshotObjectProvenance(
            root_id="qlib",
            relative_path="features/000001.SZ/close.day.bin",
            source="qlib.convert",
            event_time=waterline,
            available_at=_STAMP,
            fetched_at=_STAMP,
            as_of="2026-08-03",
            request={"artifact": "feature"},
        ),
    )
    return {"raw": raw, "qlib": qlib}, provenance


def _store(tmp_path: Path) -> ImmutableDevSnapshotStore:
    return ImmutableDevSnapshotStore(
        tmp_path / "store", audit=AuditLedger(tmp_path / "audit.sqlite3")
    )


def _entry_root_id(entry: object) -> str:
    """Make the root binding explicit in failure output, rather than assume a path layout."""
    return entry.root_id  # type: ignore[attr-defined]


def _load(store: ImmutableDevSnapshotStore, *, locked_oos_start: str | None = None):
    return store.load(
        context=_context(purpose=AccessPurpose.DEMO),
        window=DateWindow("2026-08-03", "2026-08-03"),
        locked_oos_start=locked_oos_start,
    )


def _authorization(*, locked_oos_start: str | None) -> RunAuthorization:
    return RunAuthorization(
        run_id="m1-session-test",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash="",
        purpose="backtest",
        mode="demo",
        locked_oos_start=locked_oos_start,
    )


def test_publish_copies_all_provenanced_objects_and_attests_every_byte(tmp_path: Path):
    sources, provenance = _sources(tmp_path)
    published = _store(tmp_path).publish(
        context=_context(), source_roots=sources, provenance=provenance
    )

    assert published.max_event_date == date(2026, 8, 4)
    assert published.manifest_hash == published.manifest.manifest_hash
    assert len(published.manifest_hash) == 64
    assert set(published.roots) == {"raw", "qlib"}
    assert len(published.manifest.entries) == len(provenance)
    for entry in published.manifest.entries:
        target = published.roots[_entry_root_id(entry)] / entry.relative_path
        assert target.is_file()
        assert entry.size_bytes == target.stat().st_size
        assert entry.content_hash == hashlib.sha256(target.read_bytes()).hexdigest()


def test_manifest_size_limit_is_enforced_before_atomic_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources, provenance = _sources(tmp_path)
    store = _store(tmp_path)
    monkeypatch.setattr(snapshot_module, "MAX_SNAPSHOT_MANIFEST_BYTES", 10)

    with pytest.raises(SnapshotIntegrityError, match="manifest 过大"):
        store.publish(context=_context(), source_roots=sources, provenance=provenance)

    assert not (store.root / "dev-20260803").exists()


def test_reference_metadata_dates_do_not_widen_executable_market_coverage(tmp_path: Path):
    sources, provenance = _sources(tmp_path)
    reference_path = sources["raw"] / "stock-basic.parquet"
    pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "list_date": ["20000101"],
            "delist_date": [None],
        }
    ).to_parquet(reference_path, index=False)
    provenance = provenance + (
        SnapshotObjectProvenance(
            root_id="raw",
            relative_path=reference_path.relative_to(sources["raw"]).as_posix(),
            source="tushare.stock_basic",
            event_time=DateWindow("2000-01-01", "2000-01-01"),
            available_at=_STAMP,
            fetched_at=_STAMP,
            as_of="2026-08-04",
            request={"endpoint": "stock_basic", "list_status": "L"},
        ),
    )
    store = _store(tmp_path)
    published = store.publish(
        context=_context(),
        source_roots=sources,
        provenance=provenance,
    )

    assert published.manifest.coverage == DateWindow("2026-08-01", "2026-08-03")
    with pytest.raises(SnapshotIntegrityError, match="requested window.*coverage"):
        store.load(
            context=_context(purpose=AccessPurpose.DEMO),
            window=DateWindow("2020-01-02", "2020-01-03"),
            locked_oos_start=None,
        )


def test_publish_rejects_duplicate_snapshot_id_without_replacing_original(tmp_path: Path):
    sources, provenance = _sources(tmp_path)
    store = _store(tmp_path)
    first = store.publish(context=_context(), source_roots=sources, provenance=provenance)
    original_hash = first.manifest_hash

    with pytest.raises(Exception, match="snapshot|存在|重复|publish"):
        store.publish(context=_context(), source_roots=sources, provenance=provenance)

    assert _load(store).manifest_hash == original_hash


@pytest.mark.parametrize("relative_path", ["../outside", "/absolute/outside", ""])
def test_publish_rejects_provenance_path_escape_before_final_publish(
    tmp_path: Path, relative_path: str
):
    with pytest.raises(ValueError, match="relative|路径|path"):
        SnapshotObjectProvenance(
            root_id="raw",
            relative_path=relative_path,
            source="tushare.daily",
            event_time=DateWindow("2026-08-01", "2026-08-03"),
            available_at=_STAMP,
            fetched_at=_STAMP,
            as_of="2026-08-03",
            request={},
        )

    assert not (tmp_path / "store" / "dev-20260803").exists()


def test_publish_rejects_symlinked_source_and_leaves_no_final_snapshot(tmp_path: Path):
    sources, provenance = _sources(tmp_path)
    outside = tmp_path / "outside.parquet"
    outside.write_bytes(b"outside")
    (sources["raw"] / "daily.parquet").unlink()
    try:
        (sources["raw"] / "daily.parquet").symlink_to(outside)
    except OSError as exc:  # pragma: no cover - filesystem without symlink support
        pytest.skip(f"symlinks unavailable: {exc}")

    store = _store(tmp_path)
    with pytest.raises(Exception, match="符号|symlink|link"):
        store.publish(context=_context(), source_roots=sources, provenance=provenance)

    assert not (tmp_path / "store" / "dev-20260803").exists()


def test_future_known_event_advances_waterline_and_blocks_locked_boundary_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sources, provenance = _sources(tmp_path)
    pd.DataFrame(
        {
            "ts_code": ["000001.SZ"] * 4,
            "trade_date": ["2026-08-01", "2026-08-02", "2026-08-03", "2026-08-04"],
            "close": [10.0, 10.1, 10.2, 10.3],
        }
    ).to_parquet(sources["raw"] / "daily.parquet", index=False)
    future_known = SnapshotObjectProvenance(
        root_id="raw",
        relative_path="daily.parquet",
        source="tushare.daily",
        event_time=DateWindow("2026-08-01", "2026-08-04"),
        available_at=_STAMP,
        fetched_at=_STAMP,
        as_of="2026-08-03",
        request={"endpoint": "daily", "trade_date": "20260803"},
    )
    store = _store(tmp_path)
    published = store.publish(
        context=_context(),
        source_roots=sources,
        provenance=(future_known, *provenance[1:]),
    )

    assert published.max_event_date == date(2026, 8, 4)
    attempted_object_verification = False

    def fail_if_objects_are_opened(*_args, **_kwargs):
        nonlocal attempted_object_verification
        attempted_object_verification = True
        raise AssertionError("locked boundary must reject before reading snapshot objects")

    monkeypatch.setattr(snapshot_module, "_verify_snapshot_tree", fail_if_objects_are_opened)
    with pytest.raises(SnapshotIntegrityError, match="信息水位触及"):
        _load(store, locked_oos_start="2026-08-04")

    assert not attempted_object_verification


def test_raw_parquet_rejects_unregistered_time_column(tmp_path: Path):
    sources, provenance = _sources(tmp_path)
    pd.DataFrame(
        {
            "ts_code": ["000001.SZ"],
            "trade_date": ["2026-08-03"],
            "end_date": ["2026-09-01"],
            "close": [10.2],
        }
    ).to_parquet(sources["raw"] / "daily.parquet", index=False)
    store = _store(tmp_path)

    with pytest.raises(SnapshotIntegrityError, match="未注册时间列.*end_date"):
        store.publish(context=_context(), source_roots=sources, provenance=provenance)

    assert not (store.root / "dev-20260803").exists()


def test_staging_bytes_are_inspected_after_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sources, provenance = _sources(tmp_path)
    original_copy = snapshot_module._copy_regular_file

    def copy_then_replace_staging(source, destination):
        result = original_copy(source, destination)
        if source.root_id == "raw":
            pd.DataFrame(
                {
                    "ts_code": ["000001.SZ"],
                    "trade_date": ["2026-09-01"],
                    "close": [99.0],
                }
            ).to_parquet(destination, index=False)
        return result

    monkeypatch.setattr(snapshot_module, "_copy_regular_file", copy_then_replace_staging)
    store = _store(tmp_path)
    with pytest.raises(SnapshotIntegrityError, match="observed event_time.*provenance"):
        store.publish(context=_context(), source_roots=sources, provenance=provenance)

    assert not (store.root / "dev-20260803").exists()


def test_publish_missing_source_object_fails_without_final_snapshot(tmp_path: Path):
    sources, provenance = _sources(tmp_path)
    (sources["qlib"] / "features" / "000001.SZ" / "close.day.bin").unlink()
    store = _store(tmp_path)

    with pytest.raises(Exception, match="不存在|missing|source|object"):
        store.publish(context=_context(), source_roots=sources, provenance=provenance)

    assert not (tmp_path / "store" / "dev-20260803").exists()


def test_source_change_during_copy_removes_staging_and_never_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sources, provenance = _sources(tmp_path)
    original_copy = snapshot_module._copy_regular_file

    def copy_then_change_source(source, destination):
        result = original_copy(source, destination)
        if source.root_id == "raw":
            with source.path.open("ab") as stream:
                stream.write(b"changed-after-copy")
        return result

    monkeypatch.setattr(snapshot_module, "_copy_regular_file", copy_then_change_source)
    store = _store(tmp_path)
    with pytest.raises(SnapshotIntegrityError, match="source tree.*变化"):
        store.publish(context=_context(), source_roots=sources, provenance=provenance)

    assert not (tmp_path / "store" / "dev-20260803").exists()
    assert not list((tmp_path / "store").glob(".staging-*"))


def test_copy_io_failure_removes_staging_and_never_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sources, provenance = _sources(tmp_path)

    def fail_copy(*_args, **_kwargs):
        raise OSError("injected copy failure")

    monkeypatch.setattr(snapshot_module, "_copy_regular_file", fail_copy)
    store = _store(tmp_path)
    with pytest.raises(SnapshotIntegrityError, match="发布失败.*OSError"):
        store.publish(context=_context(), source_roots=sources, provenance=provenance)

    assert not (tmp_path / "store" / "dev-20260803").exists()
    assert not list((tmp_path / "store").glob(".staging-*"))


def test_load_detects_tampered_published_object_or_manifest(tmp_path: Path):
    sources, provenance = _sources(tmp_path)
    store = _store(tmp_path)
    published = store.publish(context=_context(), source_roots=sources, provenance=provenance)
    target = published.roots["raw"] / "daily.parquet"
    os.chmod(target, target.stat().st_mode | stat.S_IWUSR)
    target.write_bytes(b"tampered")

    with pytest.raises(SnapshotIntegrityError, match="hash|完整|manifest|篡改|只读"):
        _load(store)


def test_load_detects_manifest_tampering(tmp_path: Path):
    sources, provenance = _sources(tmp_path)
    store = _store(tmp_path)
    published = store.publish(context=_context(), source_roots=sources, provenance=provenance)
    manifest_path = published.snapshot_root / "manifest.json"
    os.chmod(manifest_path, manifest_path.stat().st_mode | stat.S_IWUSR)
    manifest_path.write_text("{}", encoding="utf-8")

    with pytest.raises(SnapshotIntegrityError, match="manifest"):
        _load(store)


def test_load_rejects_duplicate_manifest_json_key(tmp_path: Path):
    sources, provenance = _sources(tmp_path)
    store = _store(tmp_path)
    published = store.publish(context=_context(), source_roots=sources, provenance=provenance)
    manifest_path = published.snapshot_root / "manifest.json"
    text = manifest_path.read_text(encoding="utf-8")
    duplicate = text.replace(
        '"schema_version":1',
        '"schema_version":1,"schema_version":1',
        1,
    )
    os.chmod(manifest_path, manifest_path.stat().st_mode | stat.S_IWUSR)
    manifest_path.write_text(duplicate, encoding="utf-8")

    with pytest.raises(SnapshotIntegrityError, match="重复 key.*schema_version"):
        _load(store)


def test_published_snapshot_tree_is_read_only(tmp_path: Path):
    sources, provenance = _sources(tmp_path)
    published = _store(tmp_path).publish(
        context=_context(), source_roots=sources, provenance=provenance
    )

    for root in published.roots.values():
        for path in (root, *root.rglob("*")):
            assert path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH) == 0


def test_open_sealed_session_rejects_locked_boundary_before_objects_then_opens_safe_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sources, provenance = _sources(tmp_path)
    store = _store(tmp_path)
    store.publish(context=_context(), source_roots=sources, provenance=provenance)
    attempted_object_verification = False

    def fail_if_objects_are_opened(*_args, **_kwargs):
        nonlocal attempted_object_verification
        attempted_object_verification = True
        raise AssertionError("locked boundary must reject before reading snapshot objects")

    monkeypatch.setattr(snapshot_module, "_verify_snapshot_tree", fail_if_objects_are_opened)
    with pytest.raises(SnapshotIntegrityError, match="信息水位触及"):
        open_sealed_dev_session(
            _authorization(locked_oos_start="2026-08-04"),
            snapshot_store=store,
            snapshot_id="dev-20260803",
            start="2026-08-03",
            end="2026-08-03",
            actor="pytest-session",
        )
    assert not attempted_object_verification

    monkeypatch.undo()
    session = open_sealed_dev_session(
        _authorization(locked_oos_start="2026-08-05"),
        snapshot_store=store,
        snapshot_id="dev-20260803",
        start="2026-08-03",
        end="2026-08-03",
        actor="pytest-session",
    )
    assert session.raw_root() == store.root / "dev-20260803" / "objects" / "raw"
    assert session.qlib_root() == store.root / "dev-20260803" / "objects" / "qlib"


def test_runtime_session_selects_existing_sealed_snapshot_and_exports_lineage(
    tmp_path: Path,
) -> None:
    sources, provenance = _sources(tmp_path)
    store = _store(tmp_path)
    published = store.publish(
        context=_context(),
        source_roots=sources,
        provenance=provenance,
    )

    session = open_runtime_dev_session(
        _authorization(locked_oos_start="2026-08-05"),
        snapshot_id="dev-20260803",
        snapshot_store_dir=store.root,
        audit_path=store.audit.path,
        start="2026-08-03",
        end="2026-08-03",
        actor="pytest-runtime-session",
    )

    assert session.qlib_root() == published.roots["qlib"]
    assert session.to_manifest_dict() == {
        "snapshot_id": "dev-20260803",
        "manifest_hash": published.manifest_hash,
        "authorized_window": {"start": "2026-08-03", "end": "2026-08-03"},
    }


def test_runtime_session_does_not_create_missing_snapshot_store(tmp_path: Path) -> None:
    missing = tmp_path / "missing" / "store"

    with pytest.raises(DataAccessDenied, match="store 不存在"):
        open_runtime_dev_session(
            _authorization(locked_oos_start=None),
            snapshot_id="missing-snapshot",
            snapshot_store_dir=missing,
            audit_path=tmp_path / "unused-audit.sqlite3",
            start="2026-08-03",
            end="2026-08-03",
            actor="pytest-runtime-session",
        )

    assert not missing.exists()


def test_runtime_session_does_not_create_missing_publish_audit(tmp_path: Path) -> None:
    store_root = tmp_path / "store"
    store_root.mkdir(mode=0o700)
    missing_audit = tmp_path / "missing" / "audit.sqlite3"

    with pytest.raises(DataAccessDenied, match="audit ledger 不存在"):
        open_runtime_dev_session(
            _authorization(locked_oos_start=None),
            snapshot_id="missing-snapshot",
            snapshot_store_dir=store_root,
            audit_path=missing_audit,
            start="2026-08-03",
            end="2026-08-03",
            actor="pytest-runtime-session",
        )

    assert not missing_audit.parent.exists()


def test_sealed_session_rejects_root_replacement_after_store_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sources, provenance = _sources(tmp_path)
    store = _store(tmp_path)
    store.publish(context=_context(), source_roots=sources, provenance=provenance)
    real_load = store.load

    def load_then_replace_root(**kwargs):
        published = real_load(**kwargs)
        objects = published.snapshot_root / "objects"
        raw = objects / "raw"
        os.chmod(objects, 0o755)
        raw.rename(objects / "raw-verified-old")
        raw.mkdir()
        return published

    monkeypatch.setattr(store, "load", load_then_replace_root)
    with pytest.raises(Exception, match="attestation.*root|manifest/root"):
        open_sealed_dev_session(
            _authorization(locked_oos_start="2026-08-05"),
            snapshot_store=store,
            snapshot_id="dev-20260803",
            start="2026-08-03",
            end="2026-08-03",
            actor="pytest-session",
        )


def test_load_rejects_root_replacement_between_tree_check_and_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sources, provenance = _sources(tmp_path)
    store = _store(tmp_path)
    store.publish(context=_context(), source_roots=sources, provenance=provenance)
    real_published = snapshot_module._published

    def replace_before_attestation(snapshot_root, manifest, *, verified_root_identities):
        objects = snapshot_root / "objects"
        raw = objects / "raw"
        os.chmod(objects, 0o755)
        raw.rename(objects / "raw-verified-old")
        raw.mkdir()
        return real_published(
            snapshot_root,
            manifest,
            verified_root_identities=verified_root_identities,
        )

    monkeypatch.setattr(snapshot_module, "_published", replace_before_attestation)
    with pytest.raises(Exception, match="roots.*attestation.*替换"):
        _load(store)
