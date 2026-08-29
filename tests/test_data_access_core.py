"""Security and integrity tests for the M0 data-access core."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from pathlib import Path

import pytest

import src.data_access.gateway as gateway_module
from src.data_access import (
    UNSEALED_DEMO_PROTOCOL,
    AccessPurpose,
    AuditDecision,
    AuditIntegrityError,
    AuditLedger,
    DataAccessDenied,
    DataPlane,
    DateWindow,
    DevDataGateway,
    DevDataSession,
    DevSnapshot,
    LockedManifest,
    LockedManifestEntry,
    LockedVaultAdmin,
    LockedVaultError,
    LockedVaultState,
    LockedVaultStatus,
    RunDataContext,
    default_audit_path,
    open_legacy_dev_session,
)
from src.research_protocol.runtime import RunAuthorization

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def _authorization(*, locked_oos_start: str | None = None) -> RunAuthorization:
    return RunAuthorization(
        run_id="runtime-run",
        label="DEMO",
        protocol_name="default",
        protocol_version="0.0.0",
        protocol_hash="",
        purpose="backtest",
        mode="demo",
        locked_oos_start=locked_oos_start,
    )


def _context(
    *,
    run_id: str = "run-1",
    snapshot_id: str = "dev-snapshot",
    plane: DataPlane = DataPlane.DEV,
    purpose: AccessPurpose = AccessPurpose.DEMO,
    protocol_hash: str = UNSEALED_DEMO_PROTOCOL,
) -> RunDataContext:
    return RunDataContext(
        run_id=run_id,
        actor="pytest",
        protocol_hash=protocol_hash,
        snapshot_id=snapshot_id,
        plane=plane,
        purpose=purpose,
    )


def _locked_context(
    *,
    run_id: str = "vault-run",
    snapshot_id: str = "locked-snapshot",
    protocol_hash: str = SHA_A,
    purpose: AccessPurpose = AccessPurpose.LOCKED_ADMIN,
) -> RunDataContext:
    return _context(
        run_id=run_id,
        snapshot_id=snapshot_id,
        plane=DataPlane.LOCKED,
        purpose=purpose,
        protocol_hash=protocol_hash,
    )


def _gateway(
    tmp_path: Path,
    *,
    locked_oos_start: str | None = None,
    max_event_date: str = "2026-08-03",
    manifest_hash: str | None = None,
) -> tuple[DevDataGateway, AuditLedger, Path]:
    root = tmp_path / "dev"
    root.mkdir()
    (root / "prices.bin").write_bytes(b"dev-only")
    audit = AuditLedger(tmp_path / "audit.sqlite3")
    snapshot = DevSnapshot("dev-snapshot", max_event_date, manifest_hash)
    attestations = (
        {snapshot.snapshot_id: gateway_module._attest_dev_snapshot(snapshot, {"qlib": root})}
        if manifest_hash is not None
        else {}
    )
    gateway = DevDataGateway(
        roots={"qlib": root},
        snapshots={snapshot.snapshot_id: snapshot},
        attestations=attestations,
        locked_oos_start=locked_oos_start,
        audit=audit,
    )
    return gateway, audit, root


def _manifest(
    *,
    snapshot_id: str = "locked-snapshot",
    protocol_hash: str = SHA_A,
    window: DateWindow | None = None,
) -> LockedManifest:
    return LockedManifest(
        snapshot_id=snapshot_id,
        protocol_hash=protocol_hash,
        window=window or DateWindow("2026-09-01", "2027-08-31"),
        entries=(LockedManifestEntry("daily/prices.bin", SHA_B, 128),),
    )


def test_types_require_complete_context_and_exact_date_window():
    context = _context()

    assert context.plane is DataPlane.DEV
    assert context.purpose is AccessPurpose.DEMO
    assert DateWindow("2026-01-01", "2026-01-02").to_dict() == {
        "start": "2026-01-01",
        "end": "2026-01-02",
    }
    outer = DateWindow("2026-01-01", "2026-01-31")
    assert outer.contains(DateWindow("2026-01-02", "2026-01-30"))
    assert outer.contains(outer)
    assert not outer.contains(DateWindow("2026-01-31", "2026-02-01"))
    with pytest.raises(TypeError, match="other 必须是 DateWindow"):
        outer.contains("2026-01-01")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="start 不得晚于 end"):
        DateWindow("2026-01-02", "2026-01-01")
    with pytest.raises(ValueError, match="仅允许用于 DEV/DEMO"):
        _context(purpose=AccessPurpose.OPTIMIZE)
    with pytest.raises(ValueError, match="完整 SHA-256"):
        _context(protocol_hash="draft")


def test_default_audit_path_has_no_creation_side_effect(tmp_path: Path):
    path = default_audit_path(tmp_path)

    assert path == tmp_path / "data_access.sqlite3"
    assert not path.exists()


def test_legacy_session_binds_both_roots_and_physical_window(tmp_path: Path):
    raw = tmp_path / "raw"
    qlib = tmp_path / "qlib"
    raw.mkdir()
    qlib.mkdir()

    session = open_legacy_dev_session(
        _authorization(),
        start="2025-09-01",
        end="2026-08-03",
        actor="pytest-cli",
        raw_dir=raw,
        qlib_dir=qlib,
        audit_path=tmp_path / "audit.sqlite3",
    )

    assert isinstance(session, DevDataSession)
    assert session.window == DateWindow("2025-09-01", "2026-08-03")
    assert session.raw_root() == raw
    assert session.qlib_root() == qlib
    assert session.context.actor == "pytest-cli"
    assert session.context.protocol_hash == UNSEALED_DEMO_PROTOCOL

    raw_file = raw / "daily.parquet"
    qlib_file = qlib / "day.txt"
    raw_file.write_bytes(b"raw")
    qlib_file.write_text("2026-08-03\n", encoding="utf-8")
    assert session.raw_resource("daily.parquet") == raw_file
    assert session.qlib_resource("day.txt") == qlib_file


def test_decided_lock_refuses_unverified_legacy_cache(tmp_path: Path):
    raw = tmp_path / "raw"
    qlib = tmp_path / "qlib"
    raw.mkdir()
    qlib.mkdir()

    with pytest.raises(DataAccessDenied, match="已封存 DEV snapshot manifest"):
        open_legacy_dev_session(
            _authorization(locked_oos_start="2026-09-01"),
            start="2025-01-01",
            end="2026-08-03",
            actor="pytest-cli",
            raw_dir=raw,
            qlib_dir=qlib,
            audit_path=tmp_path / "audit.sqlite3",
        )


def test_audit_records_allow_and_deny_in_one_verifiable_chain(tmp_path: Path):
    ledger = AuditLedger(tmp_path / "audit.sqlite3")
    context = _context()
    allowed = ledger.append(
        context=context,
        action="dev.read",
        decision=AuditDecision.ALLOW,
        reason="approved",
        details={"root_id": "qlib"},
    )
    denied = ledger.append(
        context=context,
        action="dev.read",
        decision="deny",
        reason="boundary",
    )

    assert ledger.verify() == 2
    assert denied.previous_hash == allowed.event_hash
    assert [event.decision for event in ledger.events()] == [
        AuditDecision.ALLOW,
        AuditDecision.DENY,
    ]


def test_audit_exposes_only_successfully_published_snapshot_ids(tmp_path: Path) -> None:
    ledger = AuditLedger(tmp_path / "audit.sqlite3")
    context = _context()
    ledger.append(
        context=context,
        action="dev.snapshot.publish.commit",
        decision=AuditDecision.ALLOW,
        reason="published",
        details={"snapshot_id": "snapshot-allowed"},
    )
    ledger.append(
        context=context,
        action="dev.snapshot.publish.commit",
        decision=AuditDecision.DENY,
        reason="blocked",
        details={"snapshot_id": "snapshot-denied"},
    )
    ledger.append(
        context=context,
        action="dev.read",
        decision=AuditDecision.ALLOW,
        reason="read",
        details={"snapshot_id": "snapshot-read-only"},
    )

    assert ledger.published_snapshot_ids() == frozenset({"snapshot-allowed"})


def test_audit_append_checks_authenticated_tail_without_full_history_rescan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = AuditLedger(tmp_path / "audit.sqlite3")
    ledger.append(
        context=_context(),
        action="dev.read",
        decision=AuditDecision.ALLOW,
        reason="first",
    )
    monkeypatch.setattr(
        ledger,
        "_verify_connection",
        lambda *_args, **_kwargs: pytest.fail("append rescanned the complete audit history"),
    )

    second = ledger.append(
        context=_context(),
        action="dev.read",
        decision=AuditDecision.ALLOW,
        reason="second",
    )

    assert second.sequence == 2


def test_audit_membership_checks_tail_without_full_history_rescan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = AuditLedger(tmp_path / "audit.sqlite3")
    event = ledger.append(
        context=_context(),
        action="dev.read",
        decision=AuditDecision.ALLOW,
        reason="authorized",
    )
    monkeypatch.setattr(
        ledger,
        "_verify_connection",
        lambda *_args, **_kwargs: pytest.fail("has_event rescanned complete audit history"),
    )

    assert ledger.has_event(event.event_hash)
    assert not ledger.has_event("f" * 64)


def test_audit_append_rejects_state_that_does_not_match_tail(tmp_path: Path) -> None:
    ledger = AuditLedger(tmp_path / "audit.sqlite3")
    ledger.append(
        context=_context(),
        action="dev.read",
        decision=AuditDecision.ALLOW,
        reason="first",
    )
    with sqlite3.connect(ledger.path) as connection:
        connection.execute(
            "UPDATE data_access_audit_state SET head_hash = ? WHERE singleton = 1",
            ("f" * 64,),
        )

    with pytest.raises(AuditIntegrityError, match="head_hash"):
        ledger.append(
            context=_context(),
            action="dev.read",
            decision=AuditDecision.ALLOW,
            reason="must fail",
        )


def test_audit_append_rejects_state_behind_event_table(tmp_path: Path) -> None:
    ledger = AuditLedger(tmp_path / "audit.sqlite3")
    first = ledger.append(
        context=_context(),
        action="dev.read",
        decision=AuditDecision.ALLOW,
        reason="first",
    )
    ledger.append(
        context=_context(),
        action="dev.read",
        decision=AuditDecision.ALLOW,
        reason="second",
    )
    with sqlite3.connect(ledger.path) as connection:
        connection.execute(
            """
            UPDATE data_access_audit_state
            SET event_count = 1, head_hash = ?
            WHERE singleton = 1
            """,
            (first.event_hash,),
        )

    with pytest.raises(AuditIntegrityError, match="落后"):
        ledger.append(
            context=_context(),
            action="dev.read",
            decision=AuditDecision.ALLOW,
            reason="must fail",
        )


def test_audit_database_rejects_update_and_delete(tmp_path: Path):
    ledger = AuditLedger(tmp_path / "audit.sqlite3")
    ledger.append(
        context=_context(),
        action="dev.read",
        decision="allow",
        reason="approved",
    )

    with sqlite3.connect(ledger.path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "UPDATE data_access_audit_events SET reason = 'tampered' WHERE sequence = 1"
            )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("DELETE FROM data_access_audit_events WHERE sequence = 1")


def test_audit_rejects_unsafe_creation_boundary_before_writing(tmp_path: Path):
    unsafe = tmp_path / "unsafe"
    unsafe.mkdir(mode=0o700)
    unsafe.chmod(0o777)
    target = unsafe / "new" / "audit.sqlite3"

    with pytest.raises(ValueError, match="可写祖先目录"):
        AuditLedger(target)

    assert not target.parent.exists()


def test_audit_verify_detects_tampering_even_if_trigger_is_removed(tmp_path: Path):
    ledger = AuditLedger(tmp_path / "audit.sqlite3")
    ledger.append(
        context=_context(),
        action="dev.read",
        decision="allow",
        reason="approved",
    )
    with sqlite3.connect(ledger.path) as connection:
        connection.execute("DROP TRIGGER data_access_audit_no_update")
        connection.execute(
            "UPDATE data_access_audit_events SET reason = 'tampered' WHERE sequence = 1"
        )

    with pytest.raises(AuditIntegrityError, match="event_hash"):
        ledger.verify()
    with pytest.raises(AuditIntegrityError):
        ledger.append(
            context=_context(),
            action="dev.read",
            decision="allow",
            reason="must not extend corrupt chain",
        )


def test_audit_serializes_concurrent_writers_without_forks(tmp_path: Path):
    ledger = AuditLedger(tmp_path / "audit.sqlite3")

    def append(index: int) -> None:
        ledger.append(
            context=_context(run_id=f"run-{index}"),
            action="dev.read",
            decision="allow" if index % 2 else "deny",
            reason="concurrency test",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(append, range(24)))

    events = ledger.events()
    assert ledger.verify() == 24
    assert [event.sequence for event in events] == list(range(1, 25))


def test_gateway_allows_existing_dev_demo_when_boundary_is_undecided(tmp_path: Path):
    gateway, audit, root = _gateway(tmp_path)
    context = _context()
    window = DateWindow("2025-01-01", "2025-12-31")

    permit = gateway.authorize_read(
        context=context,
        window=window,
        root_id="qlib",
        relative_path="prices.bin",
    )

    assert gateway.verify_permit(permit, context=context, window=window) == root / "prices.bin"
    assert audit.events()[-1].decision is AuditDecision.ALLOW


def test_undecided_boundary_denies_non_demo_and_records_denial(tmp_path: Path):
    gateway, audit, _ = _gateway(tmp_path)
    context = _context(purpose=AccessPurpose.OPTIMIZE, protocol_hash=SHA_A)

    with pytest.raises(DataAccessDenied, match="locked_oos_start 未确定"):
        gateway.authorize_read(
            context=context,
            window=DateWindow("2025-01-01", "2025-12-31"),
            root_id="qlib",
        )

    assert audit.events()[-1].decision is AuditDecision.DENY


def test_gateway_refuses_contaminated_snapshot_before_path_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gateway, audit, _ = _gateway(
        tmp_path,
        locked_oos_start="2026-09-01",
        max_event_date="2026-09-01",
        manifest_hash=SHA_C,
    )
    attempted = False

    def fail_if_called(*_args, **_kwargs):
        nonlocal attempted
        attempted = True
        raise AssertionError("path resolution must happen after snapshot boundary checks")

    monkeypatch.setattr(gateway_module, "_resolve_existing_resource", fail_if_called)
    with pytest.raises(DataAccessDenied, match="snapshot 本身触及"):
        gateway.authorize_read(
            context=_context(protocol_hash=SHA_A),
            window=DateWindow("2026-01-01", "2026-08-31"),
            root_id="qlib",
            relative_path="does-not-matter.bin",
        )

    assert attempted is False
    assert audit.events()[-1].decision is AuditDecision.DENY


def test_gateway_never_clips_window_and_requires_sealed_snapshot(tmp_path: Path):
    gateway, audit, _ = _gateway(
        tmp_path,
        locked_oos_start="2026-09-01",
        max_event_date="2026-08-03",
        manifest_hash=SHA_C,
    )
    context = _context(protocol_hash=SHA_A)

    with pytest.raises(DataAccessDenied, match="禁止自动裁剪"):
        gateway.authorize_read(
            context=context,
            window=DateWindow("2026-08-01", "2026-09-01"),
            root_id="qlib",
        )
    assert audit.events()[-1].details["window"]["end"] == "2026-09-01"

    other_root = tmp_path / "other"
    other_root.mkdir()
    unsealed = DevDataGateway(
        roots={"qlib": other_root},
        snapshots={"dev-snapshot": DevSnapshot("dev-snapshot", "2026-08-03")},
        locked_oos_start="2026-09-01",
        audit=audit,
    )
    with pytest.raises(DataAccessDenied, match="已封存 DEV snapshot manifest"):
        unsealed.authorize_read(
            context=context,
            window=DateWindow("2026-01-01", "2026-08-01"),
            root_id="qlib",
        )


def test_gateway_rejects_forged_sealed_metadata_without_store_attestation(tmp_path: Path):
    root = tmp_path / "legacy"
    root.mkdir()
    (root / "prices.bin").write_bytes(b"legacy-cache")
    audit = AuditLedger(tmp_path / "audit.sqlite3")
    snapshot = DevSnapshot("dev-snapshot", "2026-08-03", SHA_C)
    gateway = DevDataGateway(
        roots={"qlib": root},
        snapshots={snapshot.snapshot_id: snapshot},
        locked_oos_start="2026-09-01",
        audit=audit,
    )

    with pytest.raises(DataAccessDenied, match="verified snapshot store"):
        gateway.authorize_read(
            context=_context(protocol_hash=SHA_A),
            window=DateWindow("2026-01-01", "2026-08-01"),
            root_id="qlib",
        )


@pytest.mark.parametrize("relative_path", ["", "/etc/passwd", "../outside.bin"])
def test_gateway_rejects_empty_absolute_and_traversal_paths(tmp_path: Path, relative_path: str):
    gateway, audit, _ = _gateway(tmp_path)

    with pytest.raises(DataAccessDenied):
        gateway.authorize_read(
            context=_context(),
            window=DateWindow("2025-01-01", "2025-12-31"),
            root_id="qlib",
            relative_path=relative_path,
        )

    event = audit.events()[-1]
    assert event.decision is AuditDecision.DENY
    assert "/etc/passwd" not in str(event.details)


def test_gateway_rejects_symlink_root_and_resource(tmp_path: Path):
    real_root = tmp_path / "real"
    real_root.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"locked-like")
    root_link = tmp_path / "root-link"
    root_link.symlink_to(real_root, target_is_directory=True)
    audit = AuditLedger(tmp_path / "audit.sqlite3")
    snapshot = DevSnapshot("dev-snapshot", "2026-08-03")

    with pytest.raises(ValueError, match="root 不得是符号链接"):
        DevDataGateway(
            roots={"qlib": root_link},
            snapshots={snapshot.snapshot_id: snapshot},
            locked_oos_start=None,
            audit=audit,
        )

    link = real_root / "prices.bin"
    link.symlink_to(outside)
    gateway = DevDataGateway(
        roots={"qlib": real_root},
        snapshots={snapshot.snapshot_id: snapshot},
        locked_oos_start=None,
        audit=audit,
    )
    with pytest.raises(DataAccessDenied, match="符号链接"):
        gateway.authorize_read(
            context=_context(),
            window=DateWindow("2025-01-01", "2025-12-31"),
            root_id="qlib",
            relative_path="prices.bin",
        )
    assert audit.events()[-1].decision is AuditDecision.DENY


def test_permit_is_bound_to_gateway_context_window_and_resource_identity(tmp_path: Path):
    gateway, audit, root = _gateway(tmp_path)
    context = _context()
    window = DateWindow("2025-01-01", "2025-12-31")
    permit = gateway.authorize_read(
        context=context,
        window=window,
        root_id="qlib",
        relative_path="prices.bin",
    )

    with pytest.raises(DataAccessDenied, match="context/window"):
        gateway.verify_permit(
            permit,
            context=_context(run_id="different-run"),
            window=window,
        )
    with pytest.raises(DataAccessDenied, match="签名无效"):
        gateway.verify_permit(
            replace(permit, relative_path=None),
            context=context,
            window=window,
        )
    assert audit.events()[-1].action == "dev.permit.verify"
    assert audit.events()[-1].decision is AuditDecision.DENY

    (root / "prices.bin").rename(root / "old.bin")
    (root / "prices.bin").write_bytes(b"replacement")
    with pytest.raises(DataAccessDenied, match="发生替换"):
        gateway.verify_permit(permit, context=context, window=window)
    assert audit.events()[-1].action == "dev.permit.verify"


def test_verify_denial_preserves_original_error_when_audit_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gateway, audit, _ = _gateway(tmp_path)
    context = _context()
    window = DateWindow("2025-01-01", "2025-12-31")
    permit = gateway.authorize_read(
        context=context,
        window=window,
        root_id="qlib",
        relative_path="prices.bin",
    )

    def fail_audit(**_kwargs):
        raise sqlite3.OperationalError("audit unavailable")

    monkeypatch.setattr(audit, "append", fail_audit)
    with pytest.raises(DataAccessDenied, match="签名无效"):
        gateway.verify_permit(
            replace(permit, relative_path=None),
            context=context,
            window=window,
        )


def test_denial_audit_failure_remains_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    gateway, audit, _ = _gateway(tmp_path)

    def fail_audit(**_kwargs):
        raise sqlite3.OperationalError("audit unavailable")

    monkeypatch.setattr(audit, "append", fail_audit)
    with pytest.raises(sqlite3.OperationalError, match="audit unavailable"):
        gateway.authorize_read(
            context=_context(),
            window=DateWindow("2025-01-01", "2025-12-31"),
            root_id="qlib",
            relative_path="../outside.bin",
        )


def test_locked_vault_reserve_seal_status_never_exposes_a_path(tmp_path: Path):
    audit = AuditLedger(tmp_path / "audit.sqlite3")
    admin = LockedVaultAdmin(audit)
    context = _locked_context()
    window = DateWindow("2026-09-01", "2027-08-31")

    reserved = admin.reserve(context=context, reservation_id="oos-2026", window=window)
    sealed = admin.seal(
        context=context,
        reservation_id="oos-2026",
        manifest=_manifest(window=window),
    )
    status = admin.status(context=context, reservation_id="oos-2026")

    assert reserved.state is LockedVaultState.RESERVED
    assert sealed.state is status.state is LockedVaultState.SEALED
    assert status.eval_access_count == 0
    assert status.file_count == 1
    assert all("path" not in field.name and "root" not in field.name for field in fields(status))
    assert not hasattr(admin, "read")
    assert not hasattr(admin, "evaluate")
    assert all(event.context.purpose is not AccessPurpose.LOCKED_EVAL for event in audit.events())


@pytest.mark.parametrize("relative_path", ["/vault/secret.bin", "../secret.bin", ""])
def test_locked_manifest_rejects_unsafe_paths(relative_path: str):
    with pytest.raises(ValueError, match="relative_path"):
        LockedManifestEntry(relative_path, SHA_B, 1)


def test_locked_seal_identity_mismatch_is_denied_and_does_not_change_state(
    tmp_path: Path,
):
    audit = AuditLedger(tmp_path / "audit.sqlite3")
    admin = LockedVaultAdmin(audit)
    context = _locked_context()
    window = DateWindow("2026-09-01", "2027-08-31")
    admin.reserve(context=context, reservation_id="oos-2026", window=window)

    with pytest.raises(LockedVaultError, match="manifest snapshot_id"):
        admin.seal(
            context=context,
            reservation_id="oos-2026",
            manifest=_manifest(snapshot_id="wrong", window=window),
        )

    status = admin.status(context=context, reservation_id="oos-2026")
    assert status.state is LockedVaultState.RESERVED
    assert status.eval_access_count == 0
    assert [event.decision for event in audit.events()] == [
        AuditDecision.ALLOW,
        AuditDecision.DENY,
        AuditDecision.ALLOW,
    ]


def test_locked_admin_rejects_wrong_context_and_duplicate_reservation(tmp_path: Path):
    audit = AuditLedger(tmp_path / "audit.sqlite3")
    admin = LockedVaultAdmin(audit)
    window = DateWindow("2026-09-01", "2027-08-31")

    with pytest.raises(LockedVaultError, match="purpose 无效"):
        admin.reserve(
            context=_locked_context(purpose=AccessPurpose.LOCKED_EVAL),
            reservation_id="oos-2026",
            window=window,
        )
    context = _locked_context()
    admin.reserve(context=context, reservation_id="oos-2026", window=window)
    with pytest.raises(LockedVaultError, match="已存在"):
        admin.reserve(context=context, reservation_id="oos-2026", window=window)

    assert audit.events()[-1].decision is AuditDecision.DENY
    assert admin.status(context=context, reservation_id="oos-2026").eval_access_count == 0


def test_locked_registry_forbids_eval_count_mutation_and_delete(tmp_path: Path):
    audit = AuditLedger(tmp_path / "audit.sqlite3")
    admin = LockedVaultAdmin(audit)
    context = _locked_context()
    admin.reserve(
        context=context,
        reservation_id="oos-2026",
        window=DateWindow("2026-09-01", "2027-08-31"),
    )

    with sqlite3.connect(audit.path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="invalid locked reservation"):
            connection.execute(
                "UPDATE locked_vault_reservations SET eval_access_count = 1 "
                "WHERE reservation_id = 'oos-2026'"
            )
        with pytest.raises(sqlite3.IntegrityError, match="cannot be deleted"):
            connection.execute(
                "DELETE FROM locked_vault_reservations WHERE reservation_id = 'oos-2026'"
            )


def test_locked_status_type_has_no_hidden_filesystem_field():
    names = {field.name for field in fields(LockedVaultStatus)}

    assert not names.intersection({"path", "root", "vault_path", "vault_root", "entries"})
