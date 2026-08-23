"""Fail-closed DEV data gateway and context-bound read permits."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .audit import AuditDecision, AuditIntegrityError, AuditLedger
from .types import (
    AccessPurpose,
    DataPlane,
    DateWindow,
    RunDataContext,
    is_sha256,
    parse_date,
)

_ROOT_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_SNAPSHOT_ATTESTATION_SECRET = secrets.token_bytes(32)


class DataAccessDenied(RuntimeError):
    """A data request refused before the resource may be used."""

    label = "BLOCKED"

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"[{self.label}] {reason}")


@dataclass(frozen=True, slots=True)
class DevSnapshot:
    """Trusted DEV snapshot metadata supplied by a snapshot registry."""

    snapshot_id: str
    max_event_date: date | str
    manifest_hash: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot_id, str) or not self.snapshot_id.strip():
            raise ValueError("snapshot_id 不得为空")
        object.__setattr__(
            self,
            "max_event_date",
            parse_date(self.max_event_date, "max_event_date"),
        )
        if self.manifest_hash is not None and not is_sha256(self.manifest_hash):
            raise ValueError("manifest_hash 必须是完整 SHA-256")


@dataclass(frozen=True, slots=True)
class DevSnapshotAttestation:
    """Process-local proof that a store verified one sealed snapshot tree."""

    snapshot_id: str
    max_event_date: date
    manifest_hash: str
    root_identities: tuple[tuple[str, int, int], ...]
    _signature: str


@dataclass(frozen=True, slots=True)
class DevDataPermit:
    """Opaque evidence bound to one gateway, context, window, root, and inode."""

    context: RunDataContext
    window: DateWindow
    root_id: str
    relative_path: str | None
    snapshot_max_event_date: date
    snapshot_manifest_hash: str | None
    audit_event_hash: str
    _resource_identity: tuple[int, int, int]
    _signature: str


class DevDataGateway:
    """Authorize existing DEV resources without exposing the LOCKED plane."""

    def __init__(
        self,
        *,
        roots: Mapping[str, str | Path],
        snapshots: Mapping[str, DevSnapshot],
        attestations: Mapping[str, DevSnapshotAttestation] | None = None,
        locked_oos_start: date | str | None,
        audit: AuditLedger,
    ) -> None:
        if not isinstance(audit, AuditLedger):
            raise TypeError("audit 必须是 AuditLedger")
        if not roots:
            raise ValueError("至少需要一个 DEV root")
        if not snapshots:
            raise ValueError("至少需要一个 DEV snapshot")
        self._audit = audit
        self._secret = secrets.token_bytes(32)
        self._locked_oos_start = (
            parse_date(locked_oos_start, "locked_oos_start")
            if locked_oos_start is not None
            else None
        )
        self._roots = self._normalize_roots(roots)
        self._snapshots = self._normalize_snapshots(snapshots)
        self._attestations = self._normalize_attestations(attestations or {})

    def authorize_read(
        self,
        *,
        context: RunDataContext,
        window: DateWindow,
        root_id: str,
        relative_path: str | Path | None = None,
    ) -> DevDataPermit:
        """Authorize one existing path; never clip the requested date window."""
        details = {
            "root_id": root_id if isinstance(root_id, str) else "<invalid>",
            "resource": _safe_resource_label(relative_path),
            "window": window.to_dict() if isinstance(window, DateWindow) else "<invalid>",
        }
        try:
            if not isinstance(context, RunDataContext):
                raise DataAccessDenied("context 必须是 RunDataContext")
            if not isinstance(window, DateWindow):
                raise DataAccessDenied("window 必须是完整 DateWindow")
            snapshot = self._authorize_boundary(context, window)
            if not isinstance(root_id, str):
                raise DataAccessDenied("root_id 必须是字符串")
            root = self._roots.get(root_id)
            if root is None:
                raise DataAccessDenied("root_id 未在 DEV gateway 注册")
            normalized_relative, resource = _resolve_existing_resource(root, relative_path)
            identity = _resource_identity(resource)
            details["resource"] = normalized_relative or "<root>"
        except DataAccessDenied as exc:
            if isinstance(context, RunDataContext):
                self._audit.append(
                    context=context,
                    action="dev.read",
                    decision=AuditDecision.DENY,
                    reason=exc.reason,
                    details=details,
                )
            raise

        event = self._audit.append(
            context=context,
            action="dev.read",
            decision=AuditDecision.ALLOW,
            reason="DEV read permit issued",
            details={
                **details,
                "snapshot_max_event_date": snapshot.max_event_date.isoformat(),
                "snapshot_manifest_hash": snapshot.manifest_hash,
            },
        )
        unsigned = {
            "context": context.to_dict(),
            "window": window.to_dict(),
            "root_id": root_id,
            "relative_path": normalized_relative,
            "snapshot_max_event_date": snapshot.max_event_date.isoformat(),
            "snapshot_manifest_hash": snapshot.manifest_hash,
            "audit_event_hash": event.event_hash,
            "resource_identity": list(identity),
        }
        signature = self._sign(unsigned)
        return DevDataPermit(
            context=context,
            window=window,
            root_id=root_id,
            relative_path=normalized_relative,
            snapshot_max_event_date=snapshot.max_event_date,
            snapshot_manifest_hash=snapshot.manifest_hash,
            audit_event_hash=event.event_hash,
            _resource_identity=identity,
            _signature=signature,
        )

    def verify_permit(
        self,
        permit: DevDataPermit,
        *,
        context: RunDataContext,
        window: DateWindow,
    ) -> Path:
        """Revalidate at point of use; successful verification does not add an event."""
        try:
            return self._verify_permit(permit, context=context, window=window)
        except DataAccessDenied as exc:
            # Point-of-use remains denied even if a damaged/unavailable ledger
            # cannot record this best-effort evidence. Never replace the original
            # security refusal with an audit exception.
            if isinstance(context, RunDataContext):
                self._record_verify_denial(permit, context, exc)
            raise

    def _record_verify_denial(
        self,
        permit: object,
        context: RunDataContext,
        denial: DataAccessDenied,
    ) -> None:
        try:
            self._audit.append(
                context=context,
                action="dev.permit.verify",
                decision=AuditDecision.DENY,
                reason=denial.reason,
                details={
                    "root_id": getattr(permit, "root_id", "<invalid>"),
                    "audit_event_hash": getattr(permit, "audit_event_hash", "<invalid>"),
                },
            )
        except (AuditIntegrityError, OSError, sqlite3.Error, ValueError):
            return

    def _verify_permit(
        self,
        permit: DevDataPermit,
        *,
        context: RunDataContext,
        window: DateWindow,
    ) -> Path:
        if not isinstance(permit, DevDataPermit):
            raise DataAccessDenied("缺少有效 DEV data permit")
        if permit.context != context or permit.window != window:
            raise DataAccessDenied("permit 与本次 context/window 不匹配")
        unsigned = {
            "context": permit.context.to_dict(),
            "window": permit.window.to_dict(),
            "root_id": permit.root_id,
            "relative_path": permit.relative_path,
            "snapshot_max_event_date": permit.snapshot_max_event_date.isoformat(),
            "snapshot_manifest_hash": permit.snapshot_manifest_hash,
            "audit_event_hash": permit.audit_event_hash,
            "resource_identity": list(permit._resource_identity),
        }
        if not hmac.compare_digest(permit._signature, self._sign(unsigned)):
            raise DataAccessDenied("DEV data permit 签名无效")
        if not self._audit.has_event(permit.audit_event_hash):
            raise DataAccessDenied("DEV data permit 的审计事件不存在")
        root = self._roots.get(permit.root_id)
        if root is None:
            raise DataAccessDenied("permit root 已失效")
        _, resource = _resolve_existing_resource(root, permit.relative_path)
        if _resource_identity(resource) != permit._resource_identity:
            raise DataAccessDenied("permit 资源在授权后发生替换")
        # Re-run boundary checks so a gateway cannot use an old permit after its
        # registered snapshot metadata was replaced in a future implementation.
        snapshot = self._authorize_boundary(context, window)
        if (
            snapshot.max_event_date != permit.snapshot_max_event_date
            or snapshot.manifest_hash != permit.snapshot_manifest_hash
        ):
            raise DataAccessDenied("permit 绑定的 DEV snapshot 已变化")
        return resource

    def _authorize_boundary(
        self,
        context: RunDataContext,
        window: DateWindow,
    ) -> DevSnapshot:
        if context.plane is not DataPlane.DEV:
            raise DataAccessDenied("DEV gateway 不得授权 LOCKED data plane")
        if context.purpose in {AccessPurpose.LOCKED_ADMIN, AccessPurpose.LOCKED_EVAL}:
            raise DataAccessDenied("DEV gateway 不得执行 locked OOS 操作")
        snapshot = self._snapshots.get(context.snapshot_id)
        if snapshot is None:
            raise DataAccessDenied("snapshot_id 未在 DEV gateway 注册")
        if snapshot.manifest_hash is not None:
            self._verify_snapshot_attestation(snapshot)

        boundary = self._locked_oos_start
        if boundary is None:
            if context.purpose is not AccessPurpose.DEMO:
                raise DataAccessDenied("locked_oos_start 未确定，仅允许读取现有 DEV/DEMO 快照")
            return snapshot
        if snapshot.manifest_hash is None:
            raise DataAccessDenied("已确定 locked OOS 边界时必须使用已封存 DEV snapshot manifest")
        if snapshot.max_event_date >= boundary:
            raise DataAccessDenied("DEV snapshot 本身触及 locked OOS；不能靠裁剪请求窗口规避")
        if window.start >= boundary or window.end >= boundary:
            raise DataAccessDenied("请求窗口触及 locked OOS；禁止自动裁剪")
        return snapshot

    def _verify_snapshot_attestation(self, snapshot: DevSnapshot) -> None:
        attestation = self._attestations.get(snapshot.snapshot_id)
        if attestation is None:
            raise DataAccessDenied("已确定 locked OOS 边界时必须由 verified snapshot store 封存")
        current_identities = _root_identities(self._roots)
        payload = {
            "snapshot_id": attestation.snapshot_id,
            "max_event_date": attestation.max_event_date.isoformat(),
            "manifest_hash": attestation.manifest_hash,
            "root_identities": [list(item) for item in attestation.root_identities],
        }
        expected_signature = _sign_snapshot_attestation(payload)
        if not hmac.compare_digest(attestation._signature, expected_signature):
            raise DataAccessDenied("DEV snapshot attestation 签名无效")
        if (
            attestation.snapshot_id != snapshot.snapshot_id
            or attestation.max_event_date != snapshot.max_event_date
            or attestation.manifest_hash != snapshot.manifest_hash
            or attestation.root_identities != current_identities
        ):
            raise DataAccessDenied("DEV snapshot attestation 与 manifest/root 不一致")

    def _sign(self, payload: object) -> str:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hmac.new(self._secret, serialized, hashlib.sha256).hexdigest()

    @staticmethod
    def _normalize_roots(roots: Mapping[str, str | Path]) -> dict[str, Path]:
        normalized: dict[str, Path] = {}
        seen: set[Path] = set()
        for root_id, raw_root in roots.items():
            if not isinstance(root_id, str) or _ROOT_ID_RE.fullmatch(root_id) is None:
                raise ValueError(f"非法 DEV root_id: {root_id!r}")
            root = Path(raw_root).expanduser().absolute()
            if root.is_symlink():
                raise ValueError(f"DEV root 不得是符号链接: {root_id}")
            try:
                resolved = root.resolve(strict=True)
            except (FileNotFoundError, OSError) as exc:
                raise ValueError(f"DEV root 不存在: {root_id}") from exc
            if not resolved.is_dir():
                raise ValueError(f"DEV root 不是目录: {root_id}")
            if resolved in seen:
                raise ValueError("同一 DEV root 不得注册多个别名")
            normalized[root_id] = resolved
            seen.add(resolved)
        return normalized

    @staticmethod
    def _normalize_snapshots(
        snapshots: Mapping[str, DevSnapshot],
    ) -> dict[str, DevSnapshot]:
        normalized: dict[str, DevSnapshot] = {}
        for snapshot_id, snapshot in snapshots.items():
            if not isinstance(snapshot, DevSnapshot):
                raise TypeError("snapshots 的值必须是 DevSnapshot")
            if snapshot_id != snapshot.snapshot_id:
                raise ValueError("snapshot mapping key 与 snapshot_id 不一致")
            normalized[snapshot_id] = snapshot
        return normalized

    @staticmethod
    def _normalize_attestations(
        attestations: Mapping[str, DevSnapshotAttestation],
    ) -> dict[str, DevSnapshotAttestation]:
        normalized: dict[str, DevSnapshotAttestation] = {}
        for snapshot_id, attestation in attestations.items():
            if not isinstance(attestation, DevSnapshotAttestation):
                raise TypeError("attestations 的值必须是 DevSnapshotAttestation")
            if snapshot_id != attestation.snapshot_id:
                raise ValueError("attestation mapping key 与 snapshot_id 不一致")
            normalized[snapshot_id] = attestation
        return normalized


def _attest_dev_snapshot(
    snapshot: DevSnapshot,
    roots: Mapping[str, str | Path],
    *,
    expected_root_identities: tuple[tuple[str, int, int], ...] | None = None,
) -> DevSnapshotAttestation:
    """Issue a process-local capability after the immutable store verifies bytes."""
    if not isinstance(snapshot, DevSnapshot) or snapshot.manifest_hash is None:
        raise TypeError("sealed snapshot attestation 要求完整 DevSnapshot manifest")
    normalized_roots = DevDataGateway._normalize_roots(roots)
    identities = _root_identities(normalized_roots)
    if expected_root_identities is not None and identities != expected_root_identities:
        raise DataAccessDenied("DEV snapshot roots 在校验与 attestation 之间发生替换")
    payload = {
        "snapshot_id": snapshot.snapshot_id,
        "max_event_date": snapshot.max_event_date.isoformat(),
        "manifest_hash": snapshot.manifest_hash,
        "root_identities": [list(item) for item in identities],
    }
    return DevSnapshotAttestation(
        snapshot_id=snapshot.snapshot_id,
        max_event_date=snapshot.max_event_date,
        manifest_hash=snapshot.manifest_hash,
        root_identities=identities,
        _signature=_sign_snapshot_attestation(payload),
    )


def _resolve_existing_resource(
    root: Path,
    relative_path: str | Path | None,
) -> tuple[str | None, Path]:
    if relative_path is None:
        if root.is_symlink():
            raise DataAccessDenied("DEV root 在授权后变成符号链接")
        return None, root
    if not isinstance(relative_path, (str, Path)):
        raise DataAccessDenied("relative_path 必须是相对路径")
    if isinstance(relative_path, str) and not relative_path.strip():
        raise DataAccessDenied("relative_path 不得为空；授权 root 请显式传 None")
    relative = Path(relative_path)
    if relative.is_absolute():
        raise DataAccessDenied("relative_path 不得是绝对路径")
    if not relative.parts or relative == Path("."):
        raise DataAccessDenied("relative_path 不得为空；授权 root 请显式传 None")
    if ".." in relative.parts:
        raise DataAccessDenied("relative_path 禁止路径穿越")
    resource = root.joinpath(relative)
    _reject_symlink_components(root, relative)
    try:
        resolved = resource.resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        raise DataAccessDenied("DEV resource 不存在") from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise DataAccessDenied("DEV resource 越出授权 root") from exc
    normalized = relative.as_posix()
    return normalized, resolved


def _reject_symlink_components(root: Path, relative: Path) -> None:
    if root.is_symlink():
        raise DataAccessDenied("DEV root 是符号链接")
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise DataAccessDenied(f"路径组件是符号链接: {part}")


def _resource_identity(path: Path) -> tuple[int, int, int]:
    stat_result = os.stat(path, follow_symlinks=False)
    return stat_result.st_dev, stat_result.st_ino, stat_result.st_mode


def _root_identities(roots: Mapping[str, Path]) -> tuple[tuple[str, int, int], ...]:
    identities: list[tuple[str, int, int]] = []
    for root_id, root in sorted(roots.items()):
        if root.is_symlink():
            raise DataAccessDenied(f"DEV root 发生 symlink 替换: {root_id}")
        try:
            resolved = root.resolve(strict=True)
            root_stat = os.stat(root, follow_symlinks=False)
        except OSError as exc:
            raise DataAccessDenied(f"DEV root 已失效: {root_id}") from exc
        if resolved != root or not resolved.is_dir():
            raise DataAccessDenied(f"DEV root 发生替换: {root_id}")
        identities.append((root_id, root_stat.st_dev, root_stat.st_ino))
    return tuple(identities)


def _sign_snapshot_attestation(payload: object) -> str:
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(_SNAPSHOT_ATTESTATION_SECRET, serialized, hashlib.sha256).hexdigest()


def _safe_resource_label(relative_path: object) -> str:
    if relative_path is None:
        return "<root>"
    if not isinstance(relative_path, (str, Path)):
        return "<invalid>"
    candidate = Path(relative_path)
    if candidate.is_absolute():
        return "<absolute-rejected>"
    if ".." in candidate.parts:
        return "<traversal-rejected>"
    return candidate.as_posix() or "<empty-rejected>"
