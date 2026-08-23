"""Application-facing DEV market-data session construction."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from types import MappingProxyType

import pandas as pd
from pyarrow import parquet

from src.research_protocol.runtime import RunAuthorization
from src.utils.paths import DEV_SNAPSHOTS_DIR, QLIB_DIR, RAW_DIR

from .audit import AuditLedger
from .gateway import DataAccessDenied, DevDataGateway, DevDataPermit, DevSnapshot
from .paths import default_audit_path
from .snapshot import DevSnapshotManifestEntry, ImmutableDevSnapshotStore
from .types import (
    UNSEALED_DEMO_PROTOCOL,
    AccessPurpose,
    DataPlane,
    DateWindow,
    RunDataContext,
)

LEGACY_DEV_SNAPSHOT_ID = "legacy-unverified-dev-cache"
_RAW_TABLE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_PROVIDER_RESPONSE_METADATA_KEY = b"quantfactory.tushare.response-body.v1"
_PROVIDER_RESPONSE_INFO_KEY = b"quantfactory.tushare.response-info.v1"


@dataclass(frozen=True, slots=True)
class VerifiedRawParquetShard:
    """One sealed manifest object parsed from its already-verified bytes."""

    relative_path: str
    content_hash: str
    size_bytes: int
    row_count: int
    schema_hash: str | None
    source: str
    event_time: DateWindow
    available_at: datetime
    fetched_at: datetime
    as_of: date
    request: Mapping[str, object]
    frame: pd.DataFrame = field(repr=False, compare=False)
    provider_response_body: bytes | None = field(default=None, repr=False, compare=False)
    provider_response: Mapping[str, object] | None = field(
        default=None,
        repr=False,
        compare=False,
    )


@dataclass(frozen=True, slots=True)
class DevDataSession:
    """Two root permits bound to one run context and physical read window."""

    gateway: DevDataGateway
    context: RunDataContext
    window: DateWindow
    raw_permit: DevDataPermit
    qlib_permit: DevDataPermit
    _sealed_raw_entries: Mapping[str, DevSnapshotManifestEntry] | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def raw_root(self) -> Path:
        """Verify and return the authorized RAW root at point of use."""
        return self.gateway.verify_permit(
            self.raw_permit,
            context=self.context,
            window=self.window,
        )

    def qlib_root(self) -> Path:
        """Verify and return the authorized Qlib root at point of use."""
        return self.gateway.verify_permit(
            self.qlib_permit,
            context=self.context,
            window=self.window,
        )

    def raw_resource(self, relative_path: str | Path) -> Path:
        """Authorize and immediately verify one resource below the RAW root."""
        permit = self.gateway.authorize_read(
            context=self.context,
            window=self.window,
            root_id="raw",
            relative_path=relative_path,
        )
        return self.gateway.verify_permit(
            permit,
            context=self.context,
            window=self.window,
        )

    def raw_table_parts(self, table: str) -> tuple[Path, ...]:
        """Authorize paths in a RAW table directory.

        Paths are location handles, not content attestations.  Consumers whose
        result depends on sealed bytes must use
        :meth:`read_sealed_raw_parquet_table`, which binds parsing to the
        manifest hash and reads from one stable file descriptor.
        """
        if not isinstance(table, str) or _RAW_TABLE_RE.fullmatch(table) is None:
            raise DataAccessDenied("RAW table 必须是规范的单层名称")
        raw_root = self.raw_root()
        relative_dir = Path(table)
        candidate = raw_root / relative_dir
        if not candidate.exists() and not candidate.is_symlink():
            return ()
        authorized_dir = self.raw_resource(relative_dir)
        if not authorized_dir.is_dir():
            raise DataAccessDenied(f"RAW table {table} 不是目录")

        parts: list[Path] = []
        for child in sorted(authorized_dir.iterdir(), key=lambda path: path.name):
            authorized = self.raw_resource(relative_dir / child.name)
            if authorized.suffix.lower() != ".parquet" or not authorized.is_file():
                raise DataAccessDenied(f"RAW table {table} 含非 Parquet 对象: {child.name}")
            parts.append(authorized)
        return tuple(parts)

    def sealed_raw_tables(self) -> tuple[str, ...]:
        """Return manifest-registered RAW table names without filesystem discovery.

        This is an inventory operation, not a content read.  It deliberately
        refuses legacy caches so callers cannot mistake mutable directory names
        for a sealed acquisition contract.
        """
        entries = self._sealed_raw_entries
        manifest_hash = self.raw_permit.snapshot_manifest_hash
        if (
            entries is None
            or manifest_hash is None
            or self.qlib_permit.snapshot_manifest_hash != manifest_hash
        ):
            raise DataAccessDenied("RAW table inventory 只允许 sealed DEV snapshot")
        tables: set[str] = set()
        for relative_path in entries:
            parts = Path(relative_path).parts
            if len(parts) != 2 or _RAW_TABLE_RE.fullmatch(parts[0]) is None:
                raise DataAccessDenied(f"sealed RAW object 路径非法: {relative_path}")
            tables.add(parts[0])
        return tuple(sorted(tables))

    def read_sealed_raw_parquet_table(
        self,
        table: str,
    ) -> tuple[VerifiedRawParquetShard, ...]:
        """Parse every manifest-registered shard without trusting a bare path.

        The snapshot store hashes objects when the session opens, but a local
        owner can otherwise modify a read-only file in place afterwards.  This
        method therefore selects objects from the verified manifest, authorizes
        each current path, reads it through ``O_NOFOLLOW``, and compares the
        exact bytes and size with that manifest before Parquet parsing.
        """
        if not isinstance(table, str) or _RAW_TABLE_RE.fullmatch(table) is None:
            raise DataAccessDenied("RAW table 必须是规范的单层名称")
        entries = self._sealed_raw_entries
        manifest_hash = self.raw_permit.snapshot_manifest_hash
        if (
            entries is None
            or manifest_hash is None
            or self.qlib_permit.snapshot_manifest_hash != manifest_hash
        ):
            raise DataAccessDenied("RAW 稳定解析只允许 sealed DEV snapshot")

        prefix = f"{table}/"
        selected = {
            relative_path: entry
            for relative_path, entry in entries.items()
            if relative_path.startswith(prefix) and len(Path(relative_path).parts) == 2
        }
        if not selected:
            return ()

        authorized_dir = self.raw_resource(table)
        if not authorized_dir.is_dir():
            raise DataAccessDenied(f"RAW table {table} 不是目录")
        actual: set[str] = set()
        for child in authorized_dir.iterdir():
            relative_path = f"{table}/{child.name}"
            # Authorize before inspecting type; links and traversal fail in the
            # gateway and cannot be smuggled in as an unregistered extra.
            authorized = self.raw_resource(relative_path)
            if authorized.suffix.lower() != ".parquet" or not authorized.is_file():
                raise DataAccessDenied(f"RAW table {table} 含非 Parquet 对象: {child.name}")
            actual.add(relative_path)
        if actual != set(selected):
            raise DataAccessDenied(f"RAW table {table} 与 sealed manifest 对象集不一致")

        shards: list[VerifiedRawParquetShard] = []
        for relative_path, entry in sorted(selected.items()):
            if entry.source != f"tushare.{table}":
                raise DataAccessDenied(
                    f"RAW table {table} 的 manifest source/path 不一致: {relative_path}"
                )
            path = self.raw_resource(relative_path)
            frame, provider_body, provider_info = _read_manifest_verified_parquet(
                path,
                entry=entry,
            )
            shards.append(
                VerifiedRawParquetShard(
                    relative_path=relative_path,
                    content_hash=entry.content_hash,
                    size_bytes=entry.size_bytes,
                    row_count=entry.row_count,
                    schema_hash=entry.schema_hash,
                    source=entry.source,
                    event_time=entry.event_time,
                    available_at=entry.available_at,
                    fetched_at=entry.fetched_at,
                    as_of=entry.as_of,
                    request=entry.request,
                    frame=frame,
                    provider_response_body=provider_body,
                    provider_response=provider_info,
                )
            )
        return tuple(shards)

    def qlib_resource(self, relative_path: str | Path) -> Path:
        """Authorize and immediately verify one resource below the Qlib root."""
        permit = self.gateway.authorize_read(
            context=self.context,
            window=self.window,
            root_id="qlib",
            relative_path=relative_path,
        )
        return self.gateway.verify_permit(
            permit,
            context=self.context,
            window=self.window,
        )

    def to_manifest_dict(self) -> dict[str, object]:
        """Return the immutable data identity that run artifacts must record."""
        return {
            "snapshot_id": self.context.snapshot_id,
            "manifest_hash": self.qlib_permit.snapshot_manifest_hash,
            "authorized_window": self.window.to_dict(),
        }


def open_legacy_dev_session(
    authorization: RunAuthorization,
    *,
    start: date | str,
    end: date | str,
    actor: str,
    raw_dir: str | Path = RAW_DIR,
    qlib_dir: str | Path = QLIB_DIR,
    audit_path: str | Path | None = None,
) -> DevDataSession:
    """Authorize the existing unversioned cache for a DEMO run.

    The current cache predates immutable M1 manifests.  It is therefore marked
    explicitly as unverified and receives no invented content hash.  It remains
    usable only while ``locked_oos_start`` is undecided.  Once a boundary is
    configured, :class:`DevDataGateway` refuses this session until a sealed DEV
    snapshot registry replaces this compatibility constructor.
    """
    if not isinstance(authorization, RunAuthorization):
        raise TypeError("authorization 必须是 RunAuthorization")
    if authorization.label != "DEMO":
        raise ValueError("legacy DEV cache 只允许 DEMO 运行")

    window = DateWindow(start, end)
    protocol_hash = authorization.protocol_hash or UNSEALED_DEMO_PROTOCOL
    context = RunDataContext(
        run_id=authorization.run_id,
        actor=actor,
        protocol_hash=protocol_hash,
        snapshot_id=LEGACY_DEV_SNAPSHOT_ID,
        plane=DataPlane.DEV,
        purpose=AccessPurpose.DEMO,
    )
    audit = AuditLedger(audit_path or default_audit_path())
    # ``date.max`` means "coverage is not attested", not that the cache really
    # contains future observations.  This guarantees a decided lock boundary
    # can never accidentally treat the legacy cache as sealed and clean.
    snapshot = DevSnapshot(
        snapshot_id=LEGACY_DEV_SNAPSHOT_ID,
        max_event_date=date.max,
        manifest_hash=None,
    )
    gateway = DevDataGateway(
        roots={"raw": raw_dir, "qlib": qlib_dir},
        snapshots={snapshot.snapshot_id: snapshot},
        locked_oos_start=authorization.locked_oos_start,
        audit=audit,
    )
    raw_permit = gateway.authorize_read(
        context=context,
        window=window,
        root_id="raw",
    )
    qlib_permit = gateway.authorize_read(
        context=context,
        window=window,
        root_id="qlib",
    )
    return DevDataSession(
        gateway=gateway,
        context=context,
        window=window,
        raw_permit=raw_permit,
        qlib_permit=qlib_permit,
    )


def open_sealed_dev_session(
    authorization: RunAuthorization,
    *,
    snapshot_store: ImmutableDevSnapshotStore,
    snapshot_id: str,
    start: date | str,
    end: date | str,
    actor: str,
) -> DevDataSession:
    """Open a manifest-verified immutable DEV snapshot.

    The store checks the manifest boundary before hashing or opening any market
    object.  Only then are context-bound gateway permits issued for the exact
    requested window.
    """
    if not isinstance(authorization, RunAuthorization):
        raise TypeError("authorization 必须是 RunAuthorization")
    if not isinstance(snapshot_store, ImmutableDevSnapshotStore):
        raise TypeError("snapshot_store 必须是 ImmutableDevSnapshotStore")
    if authorization.label != "DEMO":
        raise ValueError("当前 sealed DEV session 只接受 DEMO authorization")

    window = DateWindow(start, end)
    protocol_hash = authorization.protocol_hash or UNSEALED_DEMO_PROTOCOL
    context = RunDataContext(
        run_id=authorization.run_id,
        actor=actor,
        protocol_hash=protocol_hash,
        snapshot_id=snapshot_id,
        plane=DataPlane.DEV,
        purpose=AccessPurpose.DEMO,
    )
    published = snapshot_store.load(
        context=context,
        window=window,
        locked_oos_start=authorization.locked_oos_start,
    )
    gateway = DevDataGateway(
        roots={"raw": published.roots["raw"], "qlib": published.roots["qlib"]},
        snapshots={snapshot_id: published.snapshot},
        attestations={snapshot_id: published.attestation},
        locked_oos_start=authorization.locked_oos_start,
        audit=snapshot_store.audit,
    )
    raw_permit = gateway.authorize_read(
        context=context,
        window=window,
        root_id="raw",
    )
    qlib_permit = gateway.authorize_read(
        context=context,
        window=window,
        root_id="qlib",
    )
    return DevDataSession(
        gateway=gateway,
        context=context,
        window=window,
        raw_permit=raw_permit,
        qlib_permit=qlib_permit,
        _sealed_raw_entries=MappingProxyType(
            {
                entry.relative_path: entry
                for entry in published.manifest.entries
                if entry.root_id == "raw"
            }
        ),
    )


def _read_manifest_verified_parquet(
    path: Path,
    *,
    entry: DevSnapshotManifestEntry,
) -> tuple[pd.DataFrame, bytes | None, Mapping[str, object] | None]:
    """Read and hash the same descriptor whose immutable bytes are parsed."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise DataAccessDenied(f"sealed RAW object 无法打开: {entry.relative_path}") from exc
    payload = bytearray()
    digest = hashlib.sha256()
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_size != entry.size_bytes
        ):
            raise DataAccessDenied(
                f"sealed RAW object 身份/大小与 manifest 不一致: {entry.relative_path}"
            )
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            payload.extend(chunk)
            digest.update(chunk)
        after = os.fstat(descriptor)
        if _open_file_identity(after) != _open_file_identity(before):
            raise DataAccessDenied(f"sealed RAW object 在读取期间发生变化: {entry.relative_path}")
    finally:
        os.close(descriptor)

    if len(payload) != entry.size_bytes or digest.hexdigest() != entry.content_hash:
        raise DataAccessDenied(f"sealed RAW object content_hash 校验失败: {entry.relative_path}")
    try:
        payload_buffer = io.BytesIO(payload)
        parquet_file = parquet.ParquetFile(payload_buffer)
        frame = parquet_file.read().to_pandas()
    except Exception as exc:
        raise DataAccessDenied(f"sealed RAW parquet 无法解析: {entry.relative_path}") from exc
    if len(frame) != entry.row_count:
        raise DataAccessDenied(
            f"sealed RAW parquet row_count 与 manifest 不一致: {entry.relative_path}"
        )
    provider_body, provider_info = _verified_provider_response_from_metadata(
        parquet_file,
        entry=entry,
    )
    return frame, provider_body, provider_info


def _verified_provider_response_from_metadata(
    parquet_file,
    *,
    entry: DevSnapshotManifestEntry,
) -> tuple[bytes | None, Mapping[str, object] | None]:
    metadata = parquet_file.schema_arrow.metadata or {}
    body = metadata.get(_PROVIDER_RESPONSE_METADATA_KEY)
    info = metadata.get(_PROVIDER_RESPONSE_INFO_KEY)
    declared = entry.request.get("provider_response")
    if declared is None:
        if body is not None or info is not None:
            raise DataAccessDenied(
                f"sealed RAW object 含未声明 provider response: {entry.relative_path}"
            )
        return None, None
    if not isinstance(declared, Mapping) or body is None or info is None:
        raise DataAccessDenied(
            f"sealed RAW provider response metadata 不完整: {entry.relative_path}"
        )
    plain = _plain_json(declared)
    canonical = json.dumps(
        plain,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    expected_hash = declared.get("body_sha256")
    expected_size = declared.get("body_size")
    if (
        info != canonical
        or not isinstance(expected_hash, str)
        or hashlib.sha256(body).hexdigest() != expected_hash
        or not isinstance(expected_size, int)
        or isinstance(expected_size, bool)
        or len(body) != expected_size
    ):
        raise DataAccessDenied(
            f"sealed RAW provider response hash/size 不一致: {entry.relative_path}"
        )
    return body, MappingProxyType(dict(plain))


def _plain_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _plain_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain_json(item) for item in value]
    if isinstance(value, list):
        return [_plain_json(item) for item in value]
    return value


def _open_file_identity(item: os.stat_result) -> tuple[int, ...]:
    """Include in-place mutation signals, not only inode and mode."""
    return (
        item.st_dev,
        item.st_ino,
        item.st_mode,
        item.st_nlink,
        item.st_size,
        item.st_mtime_ns,
        item.st_ctime_ns,
    )


def open_runtime_dev_session(
    authorization: RunAuthorization,
    *,
    start: date | str,
    end: date | str,
    actor: str,
    snapshot_id: str | None = None,
    snapshot_store_dir: str | Path = DEV_SNAPSHOTS_DIR,
    audit_path: str | Path | None = None,
) -> DevDataSession:
    """Open a sealed snapshot when selected, otherwise the DEMO legacy cache.

    The high-level constructor gives application entry points one safe switch
    without accepting caller-supplied raw/Qlib roots.  A selected store must
    already exist; a read typo must not create a new empty registry.
    """
    if snapshot_id is None:
        return open_legacy_dev_session(
            authorization,
            start=start,
            end=end,
            actor=actor,
            audit_path=audit_path,
        )
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        raise DataAccessDenied("data snapshot_id 不得为空")

    try:
        store_root = Path(snapshot_store_dir).expanduser().absolute()
    except TypeError:
        raise DataAccessDenied("selected DEV snapshot store 路径非法") from None
    if store_root.is_symlink() or not store_root.is_dir():
        raise DataAccessDenied("selected DEV snapshot store 不存在或不是安全目录")
    try:
        selected_audit_path = Path(audit_path or default_audit_path()).expanduser().absolute()
    except TypeError:
        raise DataAccessDenied("selected DEV snapshot audit ledger 路径非法") from None
    if selected_audit_path.is_symlink() or not selected_audit_path.is_file():
        raise DataAccessDenied("selected DEV snapshot 的原始 audit ledger 不存在")
    try:
        store = ImmutableDevSnapshotStore(
            store_root,
            audit=AuditLedger(selected_audit_path),
        )
    except DataAccessDenied:
        raise
    except (OSError, TypeError, ValueError) as exc:
        raise DataAccessDenied(
            f"selected DEV snapshot store 校验失败: {type(exc).__name__}"
        ) from None
    return open_sealed_dev_session(
        authorization,
        snapshot_store=store,
        snapshot_id=snapshot_id.strip(),
        start=start,
        end=end,
        actor=actor,
    )
