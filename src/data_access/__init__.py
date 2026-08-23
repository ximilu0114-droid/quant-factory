"""M0 data-plane authorization, audit, and locked metadata primitives."""

from __future__ import annotations

from .audit import AuditDecision, AuditEvent, AuditIntegrityError, AuditLedger
from .gateway import (
    DataAccessDenied,
    DevDataGateway,
    DevDataPermit,
    DevSnapshot,
)
from .paths import default_audit_path
from .session import (
    LEGACY_DEV_SNAPSHOT_ID,
    DevDataSession,
    open_legacy_dev_session,
    open_runtime_dev_session,
    open_sealed_dev_session,
)
from .snapshot import (
    DevSnapshotManifest,
    DevSnapshotManifestEntry,
    ImmutableDevSnapshotStore,
    PublishedDevSnapshot,
    SnapshotIntegrityError,
    SnapshotObjectProvenance,
)
from .types import (
    UNSEALED_DEMO_PROTOCOL,
    AccessPurpose,
    DataPlane,
    DateWindow,
    RunDataContext,
)
from .vault import (
    LockedManifest,
    LockedManifestEntry,
    LockedVaultAdmin,
    LockedVaultError,
    LockedVaultState,
    LockedVaultStatus,
)

__all__ = [
    "LEGACY_DEV_SNAPSHOT_ID",
    "UNSEALED_DEMO_PROTOCOL",
    "AccessPurpose",
    "AuditDecision",
    "AuditEvent",
    "AuditIntegrityError",
    "AuditLedger",
    "DataAccessDenied",
    "DataPlane",
    "DateWindow",
    "DevDataGateway",
    "DevDataPermit",
    "DevDataSession",
    "DevSnapshot",
    "DevSnapshotManifest",
    "DevSnapshotManifestEntry",
    "ImmutableDevSnapshotStore",
    "LockedManifest",
    "LockedManifestEntry",
    "LockedVaultAdmin",
    "LockedVaultError",
    "LockedVaultState",
    "LockedVaultStatus",
    "PublishedDevSnapshot",
    "RunDataContext",
    "SnapshotIntegrityError",
    "SnapshotObjectProvenance",
    "default_audit_path",
    "open_legacy_dev_session",
    "open_runtime_dev_session",
    "open_sealed_dev_session",
]
