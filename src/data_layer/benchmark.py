"""Manifest-verified benchmark levels and explicit semantics evidence.

Tushare ``index_daily`` publishes index levels but does not establish whether
an arbitrary code is a price or total-return index.  The loader therefore
keeps that meaning unverified.  A separate attestation step can bind official
documents and a complete independent reference series, but it never selects a
default index or promotes evidence to RESEARCH without owner approval.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from urllib.parse import urlparse

import pandas as pd

from src.data_access import DataAccessDenied, DateWindow, DevDataSession
from src.data_access.fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_directory_ancestors,
)

_INDEX_CODE_RE = re.compile(r"^[A-Z0-9]{3,16}\.[A-Z0-9]{2,8}$")
_INDEX_DAILY_COLUMNS = (
    "ts_code",
    "trade_date",
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "change",
    "pct_chg",
    "vol",
    "amount",
)
_INDEX_DAILY_FIELDS = ",".join(_INDEX_DAILY_COLUMNS)
_TRADE_CAL_COLUMNS = ("exchange", "cal_date", "is_open", "pretrade_date")
_TRADE_CAL_FIELDS = ",".join(_TRADE_CAL_COLUMNS)
_CAPTURE_FORMAT = "tushare-dataframe-parquet-v1"
_BENCHMARK_SEMANTICS = {
    "value_type": "PROVIDER_INDEX_LEVEL",
    "return_basis": "UNVERIFIED_PRICE_OR_TOTAL_RETURN",
    "dividend_treatment": "UNVERIFIED",
    "historical_availability": "UNVERIFIED",
    "request_completeness": "UNVERIFIED_NO_DOCUMENTED_ROW_CAP",
    "trust": "DEMO_UNVERIFIED",
}
_SEMANTICS_EVIDENCE_SCHEMA = "quantfactory.benchmark-semantics-evidence.v1"
_OWNER_APPROVAL_SCHEMA = "quantfactory.owner-benchmark-semantics-approval.v1"
_OWNER_APPROVAL_SCOPE = "SEMANTICS_MAPPING_AND_TOLERANCE_ONLY"
_OWNER_APPROVAL_AUTHENTICATION = "OWNER_EXPLICIT_CONFIRMATION_RECORDED_BY_CODEX_UNAUTHENTICATED"
_SEMANTICS_ARTIFACT_NAMES = frozenset({"methodology", "provider_mapping", "reference_series"})
_REFERENCE_COLUMNS = ("official_index_code", "trade_date", "close")
_RETURN_BASIS_DIVIDEND_TREATMENT = {
    "PRICE_INDEX": "NOT_REINVESTED",
    "GROSS_TOTAL_RETURN_INDEX": "GROSS_REINVESTED",
    "NET_TOTAL_RETURN_INDEX": "NET_REINVESTED",
}
_OFFICIAL_INDEX_CODE_RE = re.compile(r"^[A-Z0-9]{3,16}$")


class BenchmarkDataError(DataAccessDenied):
    """A benchmark series is absent, inconsistent, or not research-ready."""


@dataclass(frozen=True, slots=True)
class BenchmarkLevelObservation:
    """One independently captured provider index level."""

    trade_date: date
    close: float
    pre_close: float


@dataclass(frozen=True, slots=True)
class BenchmarkSemanticsAttestation:
    """Evidence-bound benchmark meaning and full-session reference comparison."""

    provider_index_code: str
    official_index_code: str
    official_index_name: str
    issuer: str
    return_basis: str
    dividend_treatment: str
    evidence_manifest_hash: str
    methodology_document_hash: str
    provider_mapping_document_hash: str
    reference_document_hash: str
    reference_series_hash: str
    matched_session_count: int
    max_observed_absolute_error: float
    allowed_absolute_error: float
    source_uris: Mapping[str, str]
    attestation_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_uris", MappingProxyType(dict(self.source_uris)))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.benchmark-semantics-attestation.v1",
            "status": "EVIDENCE_BOUND_SEMANTICS_MATCHED",
            "provider_index_code": self.provider_index_code,
            "official_index_code": self.official_index_code,
            "official_index_name": self.official_index_name,
            "issuer": self.issuer,
            "return_basis": self.return_basis,
            "dividend_treatment": self.dividend_treatment,
            "evidence_manifest_hash": self.evidence_manifest_hash,
            "methodology_document_hash": self.methodology_document_hash,
            "provider_mapping_document_hash": self.provider_mapping_document_hash,
            "reference_document_hash": self.reference_document_hash,
            "reference_series_hash": self.reference_series_hash,
            "matched_session_count": self.matched_session_count,
            "max_observed_absolute_error": self.max_observed_absolute_error,
            "allowed_absolute_error": self.allowed_absolute_error,
            "source_uris": dict(self.source_uris),
            "attestation_hash": self.attestation_hash,
        }


@dataclass(frozen=True, slots=True)
class OwnerBenchmarkSemanticsApproval:
    """Tamper-evident owner decision for one exact semantics attestation.

    This record binds the repository owner's explicit choice, but deliberately
    does not pretend that a local JSON file is an authenticated signature.
    """

    decision_id: str
    approved_by: str
    approved_on: date
    provider_index_code: str
    official_index_code: str
    return_basis: str
    dividend_treatment: str
    evidence_manifest_hash: str
    semantics_attestation_hash: str
    allowed_absolute_error: float
    scope: str
    authentication: str
    approval_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": _OWNER_APPROVAL_SCHEMA,
            "decision_id": self.decision_id,
            "approved_by": self.approved_by,
            "approved_on": self.approved_on.isoformat(),
            "provider_index_code": self.provider_index_code,
            "official_index_code": self.official_index_code,
            "return_basis": self.return_basis,
            "dividend_treatment": self.dividend_treatment,
            "evidence_manifest_hash": self.evidence_manifest_hash,
            "semantics_attestation_hash": self.semantics_attestation_hash,
            "allowed_absolute_error": self.allowed_absolute_error,
            "scope": self.scope,
            "authentication": self.authentication,
            "approval_hash": self.approval_hash,
        }


@dataclass(frozen=True, slots=True)
class SealedBenchmarkSeries:
    """Calendar-complete index levels with immutable replay identity."""

    snapshot_id: str
    manifest_hash: str
    authorized_window: DateWindow
    index_code: str
    observations: tuple[BenchmarkLevelObservation, ...]
    first_available_at: datetime
    last_available_at: datetime
    series_hash: str
    semantics_attestation: BenchmarkSemanticsAttestation | None = None
    semantics_owner_approval: OwnerBenchmarkSemanticsApproval | None = None

    @property
    def research_ready(self) -> bool:
        return False

    @property
    def research_blockers(self) -> tuple[str, ...]:
        blockers = [
            "provider_request_completeness_unverified",
            "historical_available_at_unverified",
            "owner_benchmark_selection_not_bound_here",
        ]
        if self.semantics_attestation is None:
            blockers[:0] = [
                "benchmark_price_or_total_return_basis_unverified",
                "benchmark_dividend_treatment_unverified",
            ]
        elif self.semantics_owner_approval is None:
            blockers.append("benchmark_semantics_evidence_requires_owner_approval")
        return tuple(blockers)

    def close_series(self) -> pd.Series:
        """Return a defensive close-level series on the SSE session calendar."""
        return pd.Series(
            [item.close for item in self.observations],
            index=pd.DatetimeIndex([item.trade_date for item in self.observations]),
            name=self.index_code,
            dtype="float64",
        )

    def normalized_nav(self) -> pd.Series:
        """Normalize levels for display only; this does not certify return basis."""
        levels = self.close_series()
        return levels / float(levels.iloc[0])

    def optimization_identity(self) -> dict[str, object]:
        """Return the immutable identity bound into an optimization contract."""
        attestation = self.semantics_attestation
        return {
            "mode": "sealed_index_daily_benchmark",
            "trust": (
                "DEMO_SEMANTICS_OWNER_CONFIRMED"
                if self.semantics_owner_approval is not None
                else (
                    "DEMO_SEMANTICS_EVIDENCE_MATCHED"
                    if attestation is not None
                    else "DEMO_UNVERIFIED"
                )
            ),
            "snapshot_id": self.snapshot_id,
            "manifest_hash": self.manifest_hash,
            "authorized_window": self.authorized_window.to_dict(),
            "index_code": self.index_code,
            "series_hash": self.series_hash,
            "return_basis": (
                attestation.return_basis
                if attestation is not None
                else _BENCHMARK_SEMANTICS["return_basis"]
            ),
            "dividend_treatment": (
                attestation.dividend_treatment
                if attestation is not None
                else _BENCHMARK_SEMANTICS["dividend_treatment"]
            ),
            "semantics_attestation_hash": (
                attestation.attestation_hash if attestation is not None else None
            ),
            "semantics_owner_approval_hash": (
                self.semantics_owner_approval.approval_hash
                if self.semantics_owner_approval is not None
                else None
            ),
        }

    def diagnostics(self) -> dict[str, object]:
        attestation = self.semantics_attestation
        diagnostics = {
            **_BENCHMARK_SEMANTICS,
            "mode": "sealed_index_daily_benchmark",
            "trust": (
                "DEMO_SEMANTICS_OWNER_CONFIRMED"
                if self.semantics_owner_approval is not None
                else (
                    "DEMO_SEMANTICS_EVIDENCE_MATCHED"
                    if attestation is not None
                    else "DEMO_UNVERIFIED"
                )
            ),
            "snapshot_id": self.snapshot_id,
            "manifest_hash": self.manifest_hash,
            "authorized_window": self.authorized_window.to_dict(),
            "index_code": self.index_code,
            "session_count": len(self.observations),
            "first_session": self.observations[0].trade_date.isoformat(),
            "last_session": self.observations[-1].trade_date.isoformat(),
            "first_available_at": self.first_available_at.isoformat(),
            "last_available_at": self.last_available_at.isoformat(),
            "series_hash": self.series_hash,
            "calendar_alignment": "EXACT_SSE_OPEN_SESSIONS",
            "research_ready": self.research_ready,
            "research_blockers": list(self.research_blockers),
        }
        if attestation is not None:
            diagnostics.update(
                {
                    "return_basis": attestation.return_basis,
                    "dividend_treatment": attestation.dividend_treatment,
                    "semantics_attestation": attestation.to_dict(),
                }
            )
        if self.semantics_owner_approval is not None:
            diagnostics["semantics_owner_approval"] = self.semantics_owner_approval.to_dict()
        return diagnostics

    def assert_research_ready(self) -> None:
        raise BenchmarkDataError(
            "benchmark 仍为 DEMO/UNVERIFIED: " + ", ".join(self.research_blockers)
        )


def attest_benchmark_semantics(
    benchmark: SealedBenchmarkSeries,
    *,
    evidence_dir: str | Path,
    max_absolute_error: float,
) -> SealedBenchmarkSeries:
    """Bind explicit semantics documents to a complete independent level series.

    The caller must choose the tolerance.  This function never guesses an index
    code mapping, dividend treatment, or acceptable point difference.
    """
    if not isinstance(benchmark, SealedBenchmarkSeries):
        raise TypeError("benchmark 必须是 SealedBenchmarkSeries")
    if benchmark.semantics_attestation is not None:
        raise BenchmarkDataError("benchmark 已绑定 semantics attestation")
    if isinstance(max_absolute_error, bool):
        raise BenchmarkDataError("max_absolute_error 必须是有限非负数")
    try:
        allowed_error = float(max_absolute_error)
    except (TypeError, ValueError) as exc:
        raise BenchmarkDataError("max_absolute_error 必须是有限非负数") from exc
    if not math.isfinite(allowed_error) or allowed_error < 0:
        raise BenchmarkDataError("max_absolute_error 必须是有限非负数")

    root = _validated_evidence_root(evidence_dir)
    evidence_payload = _read_stable_regular_file(
        root,
        "evidence.json",
        label="evidence.json",
    )
    evidence_hash = hashlib.sha256(evidence_payload).hexdigest()
    evidence = _strict_evidence_json(evidence_payload)
    normalized = _validated_semantics_evidence(evidence)
    if normalized["provider_index_code"] != benchmark.index_code:
        raise BenchmarkDataError("semantics evidence 与 sealed benchmark 代码不一致")

    artifact_payloads: dict[str, bytes] = {}
    for name, artifact in normalized["artifacts"].items():
        relative_path = str(artifact["relative_path"])
        payload = _read_stable_regular_file(root, relative_path, label=name)
        if hashlib.sha256(payload).hexdigest() != artifact["sha256"]:
            raise BenchmarkDataError(f"{name} 文档 SHA-256 与 evidence 不一致")
        artifact_payloads[name] = payload

    reference, reference_series_hash = _validated_reference_series(
        artifact_payloads["reference_series"],
        official_index_code=str(normalized["official_index_code"]),
    )
    observed_dates = tuple(item.trade_date for item in benchmark.observations)
    reference_dates = tuple(reference["trade_date"].tolist())
    if reference_dates != observed_dates:
        missing = sorted(set(observed_dates) - set(reference_dates))
        extra = sorted(set(reference_dates) - set(observed_dates))
        raise BenchmarkDataError(
            "official reference 与 sealed benchmark 交易日不完全一致 "
            f"(missing={_preview_dates(missing)}, extra={_preview_dates(extra)})"
        )
    provider_values = [item.close for item in benchmark.observations]
    reference_values = reference["close"].tolist()
    errors = [
        abs(float(provider) - float(official))
        for provider, official in zip(provider_values, reference_values, strict=True)
    ]
    maximum_error = max(errors, default=0.0)
    if maximum_error > allowed_error:
        raise BenchmarkDataError(
            "sealed benchmark 与 official reference 点位超出显式容差 "
            f"(max_error={maximum_error:.17g}, allowed={allowed_error:.17g})"
        )

    artifacts = normalized["artifacts"]
    source_uris = {name: str(item["source_uri"]) for name, item in artifacts.items()}
    body = {
        "schema_version": "quantfactory.benchmark-semantics-attestation.v1",
        "provider_index_code": normalized["provider_index_code"],
        "official_index_code": normalized["official_index_code"],
        "official_index_name": normalized["official_index_name"],
        "issuer": normalized["issuer"],
        "return_basis": normalized["return_basis"],
        "dividend_treatment": normalized["dividend_treatment"],
        "evidence_manifest_hash": evidence_hash,
        "methodology_document_hash": artifacts["methodology"]["sha256"],
        "provider_mapping_document_hash": artifacts["provider_mapping"]["sha256"],
        "reference_document_hash": artifacts["reference_series"]["sha256"],
        "reference_series_hash": reference_series_hash,
        "matched_session_count": len(reference),
        "max_observed_absolute_error": maximum_error,
        "allowed_absolute_error": allowed_error,
        "source_uris": source_uris,
    }
    attestation_hash = hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
    return replace(
        benchmark,
        semantics_attestation=BenchmarkSemanticsAttestation(
            provider_index_code=str(normalized["provider_index_code"]),
            official_index_code=str(normalized["official_index_code"]),
            official_index_name=str(normalized["official_index_name"]),
            issuer=str(normalized["issuer"]),
            return_basis=str(normalized["return_basis"]),
            dividend_treatment=str(normalized["dividend_treatment"]),
            evidence_manifest_hash=evidence_hash,
            methodology_document_hash=str(artifacts["methodology"]["sha256"]),
            provider_mapping_document_hash=str(artifacts["provider_mapping"]["sha256"]),
            reference_document_hash=str(artifacts["reference_series"]["sha256"]),
            reference_series_hash=reference_series_hash,
            matched_session_count=len(reference),
            max_observed_absolute_error=maximum_error,
            allowed_absolute_error=allowed_error,
            source_uris=source_uris,
            attestation_hash=attestation_hash,
        ),
    )


def bind_owner_benchmark_semantics_approval(
    benchmark: SealedBenchmarkSeries,
    *,
    approval_path: str | Path,
) -> SealedBenchmarkSeries:
    """Bind an explicit owner decision to one already verified attestation.

    The record only approves the index mapping, return basis and point tolerance.
    It does not select a default benchmark for every campaign and is not a
    cryptographic identity credential.
    """
    if not isinstance(benchmark, SealedBenchmarkSeries):
        raise TypeError("benchmark 必须是 SealedBenchmarkSeries")
    attestation = benchmark.semantics_attestation
    if attestation is None:
        raise BenchmarkDataError("owner approval 只能绑定已验证的 semantics attestation")
    if benchmark.semantics_owner_approval is not None:
        raise BenchmarkDataError("benchmark 已绑定 owner semantics approval")

    requested = Path(approval_path).expanduser().absolute()
    root = _validated_evidence_root(requested.parent)
    payload = _read_stable_regular_file(root, requested.name, label="owner approval")
    decoded = _strict_json_object(payload, label="owner approval")
    approval = _validated_owner_approval(decoded)

    expected = {
        "provider_index_code": attestation.provider_index_code,
        "official_index_code": attestation.official_index_code,
        "return_basis": attestation.return_basis,
        "dividend_treatment": attestation.dividend_treatment,
        "evidence_manifest_hash": attestation.evidence_manifest_hash,
        "semantics_attestation_hash": attestation.attestation_hash,
        "allowed_absolute_error": attestation.allowed_absolute_error,
    }
    actual = {key: approval[key] for key in expected}
    if actual != expected:
        raise BenchmarkDataError("owner approval 与已验证 semantics attestation 不一致")

    return replace(
        benchmark,
        semantics_owner_approval=OwnerBenchmarkSemanticsApproval(
            decision_id=str(approval["decision_id"]),
            approved_by=str(approval["approved_by"]),
            approved_on=approval["approved_on"],
            provider_index_code=str(approval["provider_index_code"]),
            official_index_code=str(approval["official_index_code"]),
            return_basis=str(approval["return_basis"]),
            dividend_treatment=str(approval["dividend_treatment"]),
            evidence_manifest_hash=str(approval["evidence_manifest_hash"]),
            semantics_attestation_hash=str(approval["semantics_attestation_hash"]),
            allowed_absolute_error=float(approval["allowed_absolute_error"]),
            scope=str(approval["scope"]),
            authentication=str(approval["authentication"]),
            approval_hash=str(approval["approval_hash"]),
        ),
    )


def _validated_evidence_root(evidence_dir: str | Path) -> Path:
    if isinstance(evidence_dir, str) and not evidence_dir.strip():
        raise BenchmarkDataError("semantics evidence_dir 不得为空")
    requested = Path(evidence_dir).expanduser().absolute()
    try:
        _reject_user_symlink_components(requested, label="semantics evidence_dir")
        root_stat = requested.lstat()
        if stat.S_ISLNK(root_stat.st_mode) or not stat.S_ISDIR(root_stat.st_mode):
            raise BenchmarkDataError("semantics evidence_dir 必须是普通目录且不得为 symlink")
        resolved = requested.resolve(strict=True)
        assert_trusted_directory_ancestors(resolved, label="semantics evidence_dir")
    except BenchmarkDataError:
        raise
    except (OSError, UnsafeFilesystemBoundary) as exc:
        raise BenchmarkDataError(f"semantics evidence_dir 不安全或不存在: {exc}") from exc
    return resolved


def _read_stable_regular_file(root: Path, relative_path: str, *, label: str) -> bytes:
    candidate = _validated_evidence_relative_path(root, relative_path, label=label)
    flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(candidate, flags)
    except OSError as exc:
        raise BenchmarkDataError(f"无法安全读取 {label}: {exc}") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise BenchmarkDataError(f"{label} 必须是 single-link regular file")
        allowed_owners = {0, os.geteuid()}
        if before.st_uid not in allowed_owners or before.st_mode & 0o022:
            raise BenchmarkDataError(f"{label} 必须由当前用户/root 持有且不得 group/world writable")
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            payload = handle.read()
        after = os.fstat(descriptor)
        if _file_identity(before) != _file_identity(after):
            raise BenchmarkDataError(f"读取 {label} 时文件发生变化")
        if len(payload) != before.st_size:
            raise BenchmarkDataError(f"{label} 实际读取字节数与文件身份不一致")
        return payload
    finally:
        os.close(descriptor)


def _validated_evidence_relative_path(root: Path, value: str, *, label: str) -> Path:
    if not isinstance(value, str) or not value or value.strip() != value or "\\" in value:
        raise BenchmarkDataError(f"{label} relative_path 非规范")
    relative = Path(value)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise BenchmarkDataError(f"{label} relative_path 必须是受限相对路径")
    candidate = root.joinpath(relative)
    try:
        current = root
        for component in relative.parts:
            current = current / component
            item_stat = current.lstat()
            if stat.S_ISLNK(item_stat.st_mode):
                raise BenchmarkDataError(f"{label} 路径不得包含 symlink")
        resolved = candidate.resolve(strict=True)
        assert_trusted_directory_ancestors(resolved.parent, label=f"{label} parent")
    except BenchmarkDataError:
        raise
    except (OSError, UnsafeFilesystemBoundary) as exc:
        raise BenchmarkDataError(f"{label} 文件不存在、无法解析或目录边界不安全") from exc
    if resolved.parent != root and root not in resolved.parents:
        raise BenchmarkDataError(f"{label} 路径逃出 evidence_dir")
    return resolved


def _reject_user_symlink_components(path: Path, *, label: str) -> None:
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        item_stat = current.lstat()
        if stat.S_ISLNK(item_stat.st_mode) and item_stat.st_uid != 0:
            raise BenchmarkDataError(f"{label} 路径不得包含用户可控 symlink")


def _file_identity(item_stat: os.stat_result) -> tuple[int, ...]:
    return (
        item_stat.st_dev,
        item_stat.st_ino,
        item_stat.st_mode,
        item_stat.st_nlink,
        item_stat.st_uid,
        item_stat.st_gid,
        item_stat.st_size,
        item_stat.st_mtime_ns,
        item_stat.st_ctime_ns,
    )


def _strict_evidence_json(payload: bytes) -> Mapping[str, object]:
    return _strict_json_object(payload, label="evidence.json")


def _strict_json_object(payload: bytes, *, label: str) -> Mapping[str, object]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BenchmarkDataError(f"{label} 必须是 UTF-8") from exc

    def object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise BenchmarkDataError(f"{label} 含重复 key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise BenchmarkDataError(f"{label} 不允许非有限 JSON 数值: {value}")

    try:
        decoded = json.loads(
            text,
            object_pairs_hook=object_pairs,
            parse_constant=reject_constant,
        )
    except BenchmarkDataError:
        raise
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise BenchmarkDataError(f"{label} 不是严格 JSON") from exc
    if not isinstance(decoded, Mapping):
        raise BenchmarkDataError(f"{label} 顶层必须是 object")
    return decoded


def _validated_owner_approval(approval: Mapping[str, object]) -> dict[str, object]:
    expected_keys = {
        "schema_version",
        "decision_id",
        "approved_by",
        "approved_on",
        "provider_index_code",
        "official_index_code",
        "return_basis",
        "dividend_treatment",
        "evidence_manifest_hash",
        "semantics_attestation_hash",
        "allowed_absolute_error",
        "scope",
        "authentication",
        "approval_hash",
    }
    if set(approval) != expected_keys:
        raise BenchmarkDataError("owner approval 字段不符合固定 schema")
    if approval.get("schema_version") != _OWNER_APPROVAL_SCHEMA:
        raise BenchmarkDataError("owner approval schema_version 不支持")

    body = dict(approval)
    approval_hash = _required_text(body.pop("approval_hash"), "approval_hash")
    if re.fullmatch(r"[0-9a-f]{64}", approval_hash) is None:
        raise BenchmarkDataError("approval_hash 必须是小写 SHA-256")
    if hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest() != approval_hash:
        raise BenchmarkDataError("owner approval_hash 与内容不一致")

    decision_id = _required_text(approval.get("decision_id"), "decision_id")
    approved_by = _required_text(approval.get("approved_by"), "approved_by")
    approved_on_text = _required_text(approval.get("approved_on"), "approved_on")
    try:
        approved_on = date.fromisoformat(approved_on_text)
    except ValueError as exc:
        raise BenchmarkDataError("approved_on 必须是 ISO 日期") from exc
    if approved_on.isoformat() != approved_on_text:
        raise BenchmarkDataError("approved_on 必须是规范 ISO 日期")

    provider_code = _required_text(approval.get("provider_index_code"), "provider_index_code")
    official_code = _required_text(approval.get("official_index_code"), "official_index_code")
    return_basis = _required_text(approval.get("return_basis"), "return_basis")
    dividend_treatment = _required_text(
        approval.get("dividend_treatment"),
        "dividend_treatment",
    )
    evidence_hash = _required_text(
        approval.get("evidence_manifest_hash"),
        "evidence_manifest_hash",
    )
    attestation_hash = _required_text(
        approval.get("semantics_attestation_hash"),
        "semantics_attestation_hash",
    )
    if _INDEX_CODE_RE.fullmatch(provider_code) is None:
        raise BenchmarkDataError("owner approval provider_index_code 非规范")
    if _OFFICIAL_INDEX_CODE_RE.fullmatch(official_code) is None:
        raise BenchmarkDataError("owner approval official_index_code 非规范")
    if return_basis not in _RETURN_BASIS_DIVIDEND_TREATMENT:
        raise BenchmarkDataError("owner approval return_basis 不受支持")
    if dividend_treatment != _RETURN_BASIS_DIVIDEND_TREATMENT[return_basis]:
        raise BenchmarkDataError("owner approval return_basis/dividend_treatment 不一致")
    for value, field in (
        (evidence_hash, "evidence_manifest_hash"),
        (attestation_hash, "semantics_attestation_hash"),
    ):
        if re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise BenchmarkDataError(f"owner approval {field} 必须是小写 SHA-256")

    raw_tolerance = approval.get("allowed_absolute_error")
    if isinstance(raw_tolerance, bool):
        raise BenchmarkDataError("owner approval allowed_absolute_error 必须是有限非负数")
    try:
        tolerance = float(raw_tolerance)
    except (TypeError, ValueError) as exc:
        raise BenchmarkDataError("owner approval allowed_absolute_error 必须是有限非负数") from exc
    if not math.isfinite(tolerance) or tolerance < 0:
        raise BenchmarkDataError("owner approval allowed_absolute_error 必须是有限非负数")
    if approval.get("scope") != _OWNER_APPROVAL_SCOPE:
        raise BenchmarkDataError("owner approval scope 不受支持")
    if approval.get("authentication") != _OWNER_APPROVAL_AUTHENTICATION:
        raise BenchmarkDataError("owner approval authentication 声明不受支持")

    return {
        "decision_id": decision_id,
        "approved_by": approved_by,
        "approved_on": approved_on,
        "provider_index_code": provider_code,
        "official_index_code": official_code,
        "return_basis": return_basis,
        "dividend_treatment": dividend_treatment,
        "evidence_manifest_hash": evidence_hash,
        "semantics_attestation_hash": attestation_hash,
        "allowed_absolute_error": tolerance,
        "scope": _OWNER_APPROVAL_SCOPE,
        "authentication": _OWNER_APPROVAL_AUTHENTICATION,
        "approval_hash": approval_hash,
    }


def _validated_semantics_evidence(evidence: Mapping[str, object]) -> dict[str, object]:
    expected_keys = {
        "schema_version",
        "provider_index_code",
        "official_index_code",
        "official_index_name",
        "issuer",
        "return_basis",
        "dividend_treatment",
        "artifacts",
    }
    if set(evidence) != expected_keys:
        raise BenchmarkDataError("evidence.json 顶层字段不符合固定 schema")
    if evidence.get("schema_version") != _SEMANTICS_EVIDENCE_SCHEMA:
        raise BenchmarkDataError("evidence.json schema_version 不支持")

    provider_code = _required_text(evidence.get("provider_index_code"), "provider_index_code")
    official_code = _required_text(evidence.get("official_index_code"), "official_index_code")
    official_name = _required_text(evidence.get("official_index_name"), "official_index_name")
    issuer = _required_text(evidence.get("issuer"), "issuer")
    return_basis = _required_text(evidence.get("return_basis"), "return_basis")
    dividend_treatment = _required_text(
        evidence.get("dividend_treatment"),
        "dividend_treatment",
    )
    if _INDEX_CODE_RE.fullmatch(provider_code) is None:
        raise BenchmarkDataError("provider_index_code 非规范")
    if _OFFICIAL_INDEX_CODE_RE.fullmatch(official_code) is None:
        raise BenchmarkDataError("official_index_code 非规范")
    if return_basis not in _RETURN_BASIS_DIVIDEND_TREATMENT:
        raise BenchmarkDataError("return_basis 不在受支持的显式枚举中")
    if dividend_treatment != _RETURN_BASIS_DIVIDEND_TREATMENT[return_basis]:
        raise BenchmarkDataError("return_basis 与 dividend_treatment 组合不一致")

    raw_artifacts = evidence.get("artifacts")
    if not isinstance(raw_artifacts, Mapping) or set(raw_artifacts) != _SEMANTICS_ARTIFACT_NAMES:
        raise BenchmarkDataError(
            "artifacts 必须精确包含 methodology/provider_mapping/reference_series"
        )
    artifacts: dict[str, dict[str, str]] = {}
    used_paths: set[str] = set()
    for name in sorted(_SEMANTICS_ARTIFACT_NAMES):
        raw = raw_artifacts.get(name)
        if not isinstance(raw, Mapping) or set(raw) != {
            "relative_path",
            "sha256",
            "source_uri",
        }:
            raise BenchmarkDataError(f"{name} artifact 字段不符合固定 schema")
        relative_path = _required_text(raw.get("relative_path"), f"{name}.relative_path")
        if relative_path == "evidence.json" or relative_path in used_paths:
            raise BenchmarkDataError("artifact relative_path 必须互异且不得指向 evidence.json")
        _validate_relative_path_text(relative_path, f"{name}.relative_path")
        used_paths.add(relative_path)
        digest = _required_text(raw.get("sha256"), f"{name}.sha256")
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise BenchmarkDataError(f"{name}.sha256 必须是小写 SHA-256")
        source_uri = _validated_https_uri(raw.get("source_uri"), f"{name}.source_uri")
        artifacts[name] = {
            "relative_path": relative_path,
            "sha256": digest,
            "source_uri": source_uri,
        }
    return {
        "schema_version": _SEMANTICS_EVIDENCE_SCHEMA,
        "provider_index_code": provider_code,
        "official_index_code": official_code,
        "official_index_name": official_name,
        "issuer": issuer,
        "return_basis": return_basis,
        "dividend_treatment": dividend_treatment,
        "artifacts": artifacts,
    }


def _validated_reference_series(
    payload: bytes,
    *,
    official_index_code: str,
) -> tuple[pd.DataFrame, str]:
    if payload.lstrip().startswith(b"{"):
        return _validated_csi_json_reference_series(
            payload,
            official_index_code=official_index_code,
        )
    return _validated_csv_reference_series(
        payload,
        official_index_code=official_index_code,
    )


def _validated_csv_reference_series(
    payload: bytes,
    *,
    official_index_code: str,
) -> tuple[pd.DataFrame, str]:
    try:
        frame = pd.read_csv(
            io.BytesIO(payload),
            dtype="string",
            keep_default_na=False,
        )
    except Exception as exc:
        raise BenchmarkDataError("official reference_series 不是可解析 CSV") from exc
    if tuple(frame.columns) != _REFERENCE_COLUMNS or frame.empty:
        raise BenchmarkDataError(
            f"official reference_series schema 必须精确为 {list(_REFERENCE_COLUMNS)} 且非空"
        )
    codes = frame["official_index_code"].tolist()
    if any(value != official_index_code for value in codes):
        raise BenchmarkDataError("official reference_series 含错误指数代码")
    raw_dates = frame["trade_date"].tolist()
    if any(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) is None for value in raw_dates):
        raise BenchmarkDataError("official reference_series trade_date 必须是 YYYY-MM-DD")
    try:
        parsed_dates = [date.fromisoformat(value) for value in raw_dates]
    except ValueError as exc:
        raise BenchmarkDataError("official reference_series trade_date 无效") from exc
    if parsed_dates != sorted(parsed_dates) or len(parsed_dates) != len(set(parsed_dates)):
        raise BenchmarkDataError("official reference_series 日期必须严格递增且唯一")
    numeric = pd.to_numeric(frame["close"], errors="coerce")
    values = numeric.to_numpy(dtype="float64")
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise BenchmarkDataError("official reference_series close 必须是有限正数")
    return _normalized_reference_series(
        official_index_code=official_index_code,
        parsed_dates=parsed_dates,
        values=values,
    )


def _validated_csi_json_reference_series(
    payload: bytes,
    *,
    official_index_code: str,
) -> tuple[pd.DataFrame, str]:
    response = _strict_evidence_json(payload)
    if set(response) != {"code", "msg", "data", "success"}:
        raise BenchmarkDataError("official CSI reference JSON 顶层字段非法")
    rows = response.get("data")
    if response.get("code") != "200" or response.get("success") is not True:
        raise BenchmarkDataError("official CSI reference JSON 返回失败")
    if not isinstance(response.get("msg"), str) or not isinstance(rows, list) or not rows:
        raise BenchmarkDataError("official CSI reference JSON data 必须是非空数组")

    raw_dates: list[str] = []
    values: list[float] = []
    required = {"tradeDate", "indexCode", "close"}
    for row in rows:
        if not isinstance(row, Mapping) or not required.issubset(row):
            raise BenchmarkDataError("official CSI reference JSON row 缺少必要字段")
        if row.get("indexCode") != official_index_code:
            raise BenchmarkDataError("official CSI reference JSON 含错误指数代码")
        raw_date = row.get("tradeDate")
        if not isinstance(raw_date, str) or re.fullmatch(r"\d{8}", raw_date) is None:
            raise BenchmarkDataError("official CSI reference JSON tradeDate 必须是 YYYYMMDD")
        close = row.get("close")
        if isinstance(close, bool):
            raise BenchmarkDataError("official CSI reference JSON close 必须是有限正数")
        try:
            numeric = float(close)
        except (TypeError, ValueError) as exc:
            raise BenchmarkDataError("official CSI reference JSON close 必须是有限正数") from exc
        if not math.isfinite(numeric) or numeric <= 0:
            raise BenchmarkDataError("official CSI reference JSON close 必须是有限正数")
        raw_dates.append(raw_date)
        values.append(numeric)

    try:
        parsed_dates = [
            date.fromisoformat(f"{value[:4]}-{value[4:6]}-{value[6:]}") for value in raw_dates
        ]
    except ValueError as exc:
        raise BenchmarkDataError("official CSI reference JSON tradeDate 无效") from exc
    if parsed_dates != sorted(parsed_dates) or len(parsed_dates) != len(set(parsed_dates)):
        raise BenchmarkDataError("official CSI reference JSON 日期必须严格递增且唯一")
    return _normalized_reference_series(
        official_index_code=official_index_code,
        parsed_dates=parsed_dates,
        values=values,
    )


def _normalized_reference_series(
    *,
    official_index_code: str,
    parsed_dates: list[date],
    values: Sequence[float],
) -> tuple[pd.DataFrame, str]:
    normalized = pd.DataFrame(
        {
            "trade_date": parsed_dates,
            "close": values,
        }
    )
    canonical = [
        {
            "official_index_code": official_index_code,
            "trade_date": trade_day.isoformat(),
            "close": format(float(close), ".17g"),
        }
        for trade_day, close in zip(parsed_dates, values, strict=True)
    ]
    series_hash = hashlib.sha256(_canonical_json(canonical).encode("utf-8")).hexdigest()
    return normalized, series_hash


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise BenchmarkDataError(f"{label} 必须是非空、无首尾空白的字符串")
    return value


def _validate_relative_path_text(value: str, label: str) -> None:
    relative = Path(value)
    if (
        "\\" in value
        or relative.is_absolute()
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise BenchmarkDataError(f"{label} 必须是受限相对路径")


def _validated_https_uri(value: object, label: str) -> str:
    text = _required_text(value, label)
    parsed = urlparse(text)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise BenchmarkDataError(f"{label} 必须是无凭据的 HTTPS URL")
    return text


def load_sealed_benchmark_series(
    data_session: DevDataSession,
    index_code: str,
) -> SealedBenchmarkSeries:
    """Load one explicit index and require exact authorized SSE calendar coverage."""
    if not isinstance(data_session, DevDataSession):
        raise BenchmarkDataError("加载 benchmark 需要 DEV data session")
    manifest_hash = data_session.raw_permit.snapshot_manifest_hash
    if manifest_hash is None or data_session.qlib_permit.snapshot_manifest_hash != manifest_hash:
        raise BenchmarkDataError("benchmark 只允许从 sealed DEV snapshot 读取")
    normalized_code = str(index_code).strip().upper()
    if _INDEX_CODE_RE.fullmatch(normalized_code) is None:
        raise BenchmarkDataError(f"非规范 benchmark 指数代码: {index_code!r}")

    try:
        index_shards = data_session.read_sealed_raw_parquet_table("index_daily")
        calendar_shards = data_session.read_sealed_raw_parquet_table("trade_cal")
    except DataAccessDenied as exc:
        raise BenchmarkDataError(exc.reason) from exc
    if not index_shards:
        raise BenchmarkDataError("所选 DEV snapshot 不含 index_daily 数据")
    if not calendar_shards:
        raise BenchmarkDataError("所选 DEV snapshot 不含 trade_cal 数据")

    normalized, available_times = _validated_index_daily_shards(
        index_shards,
        required_window=data_session.window,
    )
    selected = normalized.loc[normalized["ts_code"].eq(normalized_code)].copy()
    if selected.empty:
        raise BenchmarkDataError(f"所选 DEV snapshot 不含 {normalized_code} 基准点位")
    sessions = validate_sealed_trade_calendar_shards(
        calendar_shards,
        window=data_session.window,
    )
    selected_dates = tuple(selected["trade_date"].tolist())
    if selected_dates != sessions:
        missing = sorted(set(sessions) - set(selected_dates))
        extra = sorted(set(selected_dates) - set(sessions))
        raise BenchmarkDataError(
            "benchmark 与 SSE 开市日历不完全对齐 "
            f"(missing={_preview_dates(missing)}, extra={_preview_dates(extra)})"
        )

    observations = tuple(
        BenchmarkLevelObservation(
            trade_date=row.trade_date,
            close=float(row.close),
            pre_close=float(row.pre_close),
        )
        for row in selected.itertuples(index=False)
    )
    if not observations:
        raise BenchmarkDataError("授权窗口内没有 benchmark 交易日")
    selected_started_at, selected_completed_at = available_times[normalized_code]
    payload = {
        "snapshot_id": data_session.context.snapshot_id,
        "manifest_hash": manifest_hash,
        "authorized_window": data_session.window.to_dict(),
        "index_code": normalized_code,
        "observations": [
            {
                "trade_date": item.trade_date.isoformat(),
                "close": item.close,
                "pre_close": item.pre_close,
            }
            for item in observations
        ],
        "benchmark_semantics": _BENCHMARK_SEMANTICS,
    }
    series_hash = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    return SealedBenchmarkSeries(
        snapshot_id=data_session.context.snapshot_id,
        manifest_hash=manifest_hash,
        authorized_window=data_session.window,
        index_code=normalized_code,
        observations=observations,
        first_available_at=selected_started_at,
        last_available_at=selected_completed_at,
        series_hash=series_hash,
    )


def _validated_index_daily_shards(
    shards: tuple[object, ...],
    *,
    required_window: DateWindow,
) -> tuple[pd.DataFrame, dict[str, tuple[datetime, datetime]]]:
    payload: list[dict[str, object]] = []
    frames: list[pd.DataFrame] = []
    windows_by_code: dict[str, list[DateWindow]] = {}
    available_by_code: dict[str, list[datetime]] = {}
    expected_counts: set[object] = set()
    expected_hashes: set[object] = set()
    sequences: list[int] = []
    for shard in shards:
        relative_path = str(getattr(shard, "relative_path", ""))
        request = getattr(shard, "request", None)
        frame = getattr(shard, "frame", None)
        if (
            not isinstance(request, Mapping)
            or not isinstance(frame, pd.DataFrame)
            or getattr(shard, "source", None) != "tushare.index_daily"
        ):
            raise BenchmarkDataError("index_daily shard 缺少 sealed request/frame 身份")
        if tuple(frame.columns) != _INDEX_DAILY_COLUMNS:
            raise BenchmarkDataError(f"index_daily schema 必须精确为 {list(_INDEX_DAILY_COLUMNS)}")
        if request.get("endpoint") != "index_daily":
            raise BenchmarkDataError("index_daily shard request endpoint 不一致")
        if request.get("capture_format") != _CAPTURE_FORMAT:
            raise BenchmarkDataError("index_daily shard capture_format 不一致")
        params = request.get("params")
        if not isinstance(params, Mapping) or set(params) != {
            "ts_code",
            "start_date",
            "end_date",
            "fields",
        }:
            raise BenchmarkDataError("index_daily request.params 契约无效")
        code = str(params.get("ts_code", "")).strip().upper()
        if _INDEX_CODE_RE.fullmatch(code) is None or params.get("fields") != _INDEX_DAILY_FIELDS:
            raise BenchmarkDataError("index_daily request code/fields 无效")
        start = _compact_day(params.get("start_date"), "index_daily request.start_date")
        end = _compact_day(params.get("end_date"), "index_daily request.end_date")
        if start > end:
            raise BenchmarkDataError("index_daily request 日期倒置")
        semantics = request.get("benchmark_semantics")
        if not isinstance(semantics, Mapping) or dict(semantics) != _BENCHMARK_SEMANTICS:
            raise BenchmarkDataError("index_daily benchmark_semantics 无效")
        sequence = request.get("endpoint_sequence")
        if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence <= 0:
            raise BenchmarkDataError("index_daily endpoint_sequence 无效")
        expected_path = f"index_daily/request-{sequence:06d}.parquet"
        if relative_path != expected_path:
            raise BenchmarkDataError("index_daily shard path/sequence 不一致")
        expected_counts.add(request.get("endpoint_request_count"))
        expected_hashes.add(request.get("endpoint_plan_hash"))
        sequences.append(sequence)
        request_window = DateWindow(start, end)
        windows_by_code.setdefault(code, []).append(request_window)
        available = _aware_utc(getattr(shard, "available_at", None), "index_daily.available_at")
        available_by_code.setdefault(code, []).append(available)

        validated = _validated_index_frame(frame, code=code, window=request_window)
        frames.append(validated)
        payload.append(
            {
                "endpoint": "index_daily",
                "sequence": sequence,
                "params": dict(params),
                "relative_path": relative_path,
            }
        )

    if expected_counts != {len(shards)} or sorted(sequences) != list(range(1, len(shards) + 1)):
        raise BenchmarkDataError("index_daily captured request 集合数量/sequence 不完整")
    if len(expected_hashes) != 1:
        raise BenchmarkDataError("index_daily endpoint_plan_hash 缺失或不一致")
    expected_hash = next(iter(expected_hashes))
    if not isinstance(expected_hash, str) or expected_hash != _request_payload_hash(payload):
        raise BenchmarkDataError("index_daily endpoint_plan_hash 校验失败")
    for code, windows in windows_by_code.items():
        ordered = sorted(windows, key=lambda item: item.start)
        if any(
            current.start != previous.end + timedelta(days=1)
            for previous, current in pairwise(ordered)
        ):
            raise BenchmarkDataError(f"{code} index_daily request 窗口不连续")
        coverage = DateWindow(ordered[0].start, ordered[-1].end)
        if not coverage.contains(required_window):
            raise BenchmarkDataError(f"{code} index_daily request 未覆盖授权窗口")

    combined = pd.concat(frames, ignore_index=True)
    duplicate = combined.duplicated(["ts_code", "trade_date"], keep=False)
    if duplicate.any():
        raise BenchmarkDataError("index_daily 含跨 shard 重复指数日期")
    combined = combined.loc[
        combined["trade_date"].between(required_window.start, required_window.end)
    ].sort_values(["ts_code", "trade_date"], kind="mergesort")
    available_ranges = {
        code: (min(values).astimezone(UTC), max(values).astimezone(UTC))
        for code, values in available_by_code.items()
    }
    return combined.reset_index(drop=True), available_ranges


def _validated_index_frame(
    frame: pd.DataFrame,
    *,
    code: str,
    window: DateWindow,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=_INDEX_DAILY_COLUMNS)
    codes = frame["ts_code"].astype("string").str.strip().str.upper()
    dates = pd.to_datetime(
        frame["trade_date"].astype("string").str.strip(),
        format="%Y%m%d",
        errors="coerce",
    )
    if codes.isna().any() or not codes.eq(code).all() or dates.isna().any():
        raise BenchmarkDataError("index_daily 内容与 request code/date 不一致")
    parsed_dates = [value.date() for value in dates]
    if min(parsed_dates) < window.start or max(parsed_dates) > window.end:
        raise BenchmarkDataError("index_daily 内容越出 request 窗口")
    numeric_columns = _INDEX_DAILY_COLUMNS[2:]
    numeric = frame.loc[:, numeric_columns].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype="float64")
    if numeric.isna().any().any() or not all(math.isfinite(value) for value in values.flat):
        raise BenchmarkDataError("index_daily 数值不得为空或非有限数")
    prices = ("open", "high", "low", "close", "pre_close")
    if numeric.loc[:, prices].le(0).any().any():
        raise BenchmarkDataError("index_daily price/pre_close 必须大于 0")
    if numeric.loc[:, ["vol", "amount"]].lt(0).any().any():
        raise BenchmarkDataError("index_daily vol/amount 不得为负")
    upper_body = numeric.loc[:, ["open", "close"]].max(axis=1)
    lower_body = numeric.loc[:, ["open", "close"]].min(axis=1)
    if (
        numeric["high"].lt(upper_body)
        | numeric["low"].gt(lower_body)
        | numeric["high"].lt(numeric["low"])
    ).any():
        raise BenchmarkDataError("index_daily OHLC 不满足 low <= open/close <= high")
    normalized = numeric.copy()
    normalized.insert(0, "trade_date", parsed_dates)
    normalized.insert(0, "ts_code", codes.astype(str).tolist())
    if normalized.duplicated(["ts_code", "trade_date"]).any():
        raise BenchmarkDataError("index_daily shard 含重复指数日期")
    return normalized


def validate_sealed_trade_calendar_shards(
    shards: tuple[object, ...], *, window: DateWindow
) -> tuple[date, ...]:
    observed: list[date] = []
    payload: list[dict[str, object]] = []
    request_windows: list[DateWindow] = []
    expected_counts: set[object] = set()
    expected_hashes: set[object] = set()
    sequences: list[int] = []
    for shard in shards:
        frame = getattr(shard, "frame", None)
        request = getattr(shard, "request", None)
        relative_path = str(getattr(shard, "relative_path", ""))
        if (
            not isinstance(frame, pd.DataFrame)
            or not isinstance(request, Mapping)
            or getattr(shard, "source", None) != "tushare.trade_cal"
        ):
            raise BenchmarkDataError("trade_cal shard 缺少 sealed request/frame 身份")
        if (
            tuple(frame.columns) != _TRADE_CAL_COLUMNS
            or request.get("endpoint") != "trade_cal"
            or request.get("capture_format") != _CAPTURE_FORMAT
        ):
            raise BenchmarkDataError("trade_cal sealed contract 无效")
        params = request.get("params")
        if not isinstance(params, Mapping) or set(params) != {
            "exchange",
            "start_date",
            "end_date",
            "is_open",
            "fields",
        }:
            raise BenchmarkDataError("trade_cal request.params 契约无效")
        if (
            params.get("exchange") != "SSE"
            or str(params.get("is_open")) != "1"
            or params.get("fields") != _TRADE_CAL_FIELDS
        ):
            raise BenchmarkDataError("trade_cal request exchange/is_open/fields 无效")
        request_window = DateWindow(
            _compact_day(params.get("start_date"), "trade_cal request.start_date"),
            _compact_day(params.get("end_date"), "trade_cal request.end_date"),
        )
        sequence = request.get("endpoint_sequence")
        if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence <= 0:
            raise BenchmarkDataError("trade_cal endpoint_sequence 无效")
        if relative_path != f"trade_cal/request-{sequence:06d}.parquet":
            raise BenchmarkDataError("trade_cal shard path/sequence 不一致")
        sequences.append(sequence)
        expected_counts.add(request.get("endpoint_request_count"))
        expected_hashes.add(request.get("endpoint_plan_hash"))
        request_windows.append(request_window)
        payload.append(
            {
                "endpoint": "trade_cal",
                "sequence": sequence,
                "params": dict(params),
                "relative_path": relative_path,
            }
        )
        if frame.empty:
            continue
        exchanges = frame["exchange"].astype("string").str.strip()
        is_open = pd.to_numeric(frame["is_open"], errors="coerce")
        parsed = pd.to_datetime(
            frame["cal_date"].astype("string").str.strip(),
            format="%Y%m%d",
            errors="coerce",
        )
        if (
            exchanges.isna().any()
            or not exchanges.eq("SSE").all()
            or is_open.isna().any()
            or not is_open.eq(1).all()
            or parsed.isna().any()
        ):
            raise BenchmarkDataError("trade_cal 只允许有效 SSE open sessions")
        parsed_dates = [value.date() for value in parsed]
        if min(parsed_dates) < request_window.start or max(parsed_dates) > request_window.end:
            raise BenchmarkDataError("trade_cal 内容越出 request 窗口")
        observed.extend(parsed_dates)

    if expected_counts != {len(shards)} or sorted(sequences) != list(range(1, len(shards) + 1)):
        raise BenchmarkDataError("trade_cal captured request 集合数量/sequence 不完整")
    if len(expected_hashes) != 1:
        raise BenchmarkDataError("trade_cal endpoint_plan_hash 缺失或不一致")
    expected_hash = next(iter(expected_hashes))
    if not isinstance(expected_hash, str) or expected_hash != _request_payload_hash(payload):
        raise BenchmarkDataError("trade_cal endpoint_plan_hash 校验失败")
    ordered_windows = sorted(request_windows, key=lambda item: item.start)
    if any(
        current.start != previous.end + timedelta(days=1)
        for previous, current in pairwise(ordered_windows)
    ):
        raise BenchmarkDataError("trade_cal request 窗口不连续")
    coverage = DateWindow(ordered_windows[0].start, ordered_windows[-1].end)
    if not coverage.contains(window):
        raise BenchmarkDataError("trade_cal request 未覆盖授权窗口")
    selected = tuple(sorted(day for day in observed if window.start <= day <= window.end))
    if not selected or len(selected) != len(set(selected)):
        raise BenchmarkDataError("trade_cal 授权窗口为空或含重复 session")
    return selected


def _request_payload_hash(payload: list[dict[str, object]]) -> str:
    ordered = sorted(
        payload,
        key=lambda item: (
            str(item["endpoint"]),
            int(item["sequence"]),
            str(item["relative_path"]),
        ),
    )
    return hashlib.sha256(_canonical_json(ordered).encode("utf-8")).hexdigest()


def _compact_day(value: object, label: str) -> date:
    text = str(value).strip()
    if len(text) != 8 or not text.isdigit():
        raise BenchmarkDataError(f"{label} 必须是 YYYYMMDD")
    try:
        return date.fromisoformat(f"{text[:4]}-{text[4:6]}-{text[6:8]}")
    except ValueError as exc:
        raise BenchmarkDataError(f"{label} 必须是有效 YYYYMMDD") from exc


def _aware_utc(value: object, label: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise BenchmarkDataError(f"{label} 必须是带时区 timestamp")
    return value.astimezone(UTC)


def _preview_dates(values: list[date]) -> list[str]:
    return [value.isoformat() for value in values[:3]]


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
