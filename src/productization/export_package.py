"""Atomic, immutable M9 export-candidate packages and approval projection.

The package can be sealed after ``LOCKED_OOS_PASS``.  ``FORWARD_OBSERVED`` remains an
optional diagnostic stage and is never required for export.  A later signed
``EXPORT_APPROVED`` lifecycle event references the manifest hash.  Keeping approval
outside the package avoids a circular hash and makes withdrawal/audit explicit.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from src.data_access.fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_creation_boundary,
    assert_trusted_directory_ancestors,
)
from src.evaluation.evidence import (
    EVIDENCE_MANIFEST_NAME,
    SealedEvidenceBundle,
    read_verified_evidence_artifact,
    verify_evidence_bundle,
)
from src.experiments.campaign import locked_exposure_receipt_from_dict
from src.locked_evaluator import (
    locked_evaluation_receipt_from_dict,
    signed_locked_evaluation_request_from_dict,
)
from src.strategy_factory.artifact import (
    StrategyArtifact,
    StrategyArtifactError,
    strategy_artifact_from_dict,
)

from .contracts import (
    CleanReplayReport,
    EvidenceLocator,
    ExternalExecutionContract,
    KnownLimitations,
    clean_replay_report_from_dict,
    content_hash,
    external_execution_contract_from_dict,
    known_limitations_from_dict,
    sha256,
)
from .lifecycle import (
    CandidateLifecycleRegistry,
    CandidateLifecycleState,
    CandidateStage,
    LifecycleError,
    validate_evidence_keys,
)

EXPORT_MANIFEST_NAME = "export_manifest.json"
EXPORT_SCHEMA_VERSION = "quantfactory.export-candidate.v2"

_LABEL_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_TEXT_SUFFIXES = frozenset(
    {".csv", ".html", ".json", ".jsonl", ".log", ".md", ".py", ".txt", ".yaml", ".yml"}
)
_STRONG_SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |)?PRIVATE KEY-----"),
    re.compile(rb"\bsk-[A-Za-z0-9_-]{12,}\b"),
)
_SECRET_ASSIGNMENT_PATTERNS = (
    re.compile(
        rb"(?i)(?:authorization\s*[:=]\s*bearer|api[_ -]?key\s*[:=]|token\s*[:=])"
        rb"\s*[\"']?[A-Za-z0-9_./+=-]{8,}"
    ),
)
_ABSOLUTE_PATH_PATTERNS = (
    re.compile(rb"(?:^|[\"'\s=])/(?:Users|home|private|var|tmp|opt|srv|mnt)/[^\s\"']+"),
    re.compile(rb"(?:^|[\"'\s=])[A-Za-z]:\\[^\s\"']+"),
)
_CLEAN_REPLAY_ARTIFACT_PATHS = MappingProxyType(
    {
        "wheel": "clean_replay/package.whl",
        "dependency_lock": "clean_replay/dependency-lock.txt",
        "source_archive": "clean_replay/source.tar.gz",
        "install_log": "clean_replay/install.log",
        "replay_log": "clean_replay/replay.log",
    }
)
_M9_CONTEXT_CLAIMS = frozenset(
    {
        "data_snapshot_manifest_hash",
        "universe_contract_hash",
        "benchmark_contract_hash",
        "calendar_contract_hash",
        "market_state_contract_hash",
        "corporate_action_contract_hash",
        "cost_contract_hash",
        "experiment_lineage_hash",
        "simulation_ledger_hash",
        "order_fill_summary_hash",
        "capacity_report_hash",
        "stress_report_hash",
        "dependency_manifest_hash",
    }
)
_ARCHIVE_FORBIDDEN_COMPONENTS = frozenset({".env", "raw", "qlib"})
_ARCHIVE_FORBIDDEN_SUFFIXES = frozenset({".bin", ".key", ".parquet", ".pem", ".pkl"})


class ExportPackageError(RuntimeError):
    """An export candidate or approval receipt is incomplete or was modified."""


@dataclass(frozen=True, slots=True)
class ExportFile:
    relative_path: str
    content_hash: str
    size_bytes: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "relative_path", _relative_path(self.relative_path))
        object.__setattr__(self, "content_hash", sha256(self.content_hash, "content_hash"))
        if (
            isinstance(self.size_bytes, bool)
            or not isinstance(self.size_bytes, int)
            or self.size_bytes < 0
        ):
            raise ExportPackageError("export file size_bytes 非法")

    def to_dict(self) -> dict[str, object]:
        return {
            "relative_path": self.relative_path,
            "content_hash": self.content_hash,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True, slots=True)
class ExportEvidenceBundle:
    label: str
    manifest_hash: str
    replay_hash: str
    run_id: str
    artifact_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or _LABEL_RE.fullmatch(self.label) is None:
            raise ExportPackageError("evidence bundle label 非规范")
        object.__setattr__(self, "manifest_hash", sha256(self.manifest_hash, "manifest_hash"))
        object.__setattr__(self, "replay_hash", sha256(self.replay_hash, "replay_hash"))
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ExportPackageError("evidence bundle run_id 不得为空")
        if (
            isinstance(self.artifact_count, bool)
            or not isinstance(self.artifact_count, int)
            or self.artifact_count < 0
        ):
            raise ExportPackageError("evidence bundle artifact_count 非法")

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "manifest_hash": self.manifest_hash,
            "replay_hash": self.replay_hash,
            "run_id": self.run_id,
            "artifact_count": self.artifact_count,
        }


@dataclass(frozen=True, slots=True)
class ExportCandidatePackage:
    root: Path
    package_id: str
    candidate_id: str
    manifest_hash: str
    strategy_artifact_hash: str
    execution_contract_hash: str
    known_limitations_hash: str
    clean_replay_report_hash: str
    lifecycle_head_hash: str
    evidence_bundles: tuple[ExportEvidenceBundle, ...]
    files: tuple[ExportFile, ...]
    manifest: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))
        for field in (
            "package_id",
            "candidate_id",
            "manifest_hash",
            "strategy_artifact_hash",
            "execution_contract_hash",
            "known_limitations_hash",
            "clean_replay_report_hash",
            "lifecycle_head_hash",
        ):
            object.__setattr__(self, field, sha256(getattr(self, field), field))
        object.__setattr__(self, "manifest", MappingProxyType(dict(self.manifest)))

    @property
    def status(self) -> str:
        return "EXPORT_CANDIDATE"

    @property
    def export_approved(self) -> bool:
        return False

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.export-candidate-handle.v1",
            "root": str(self.root),
            "package_id": self.package_id,
            "candidate_id": self.candidate_id,
            "manifest_hash": self.manifest_hash,
            "strategy_artifact_hash": self.strategy_artifact_hash,
            "execution_contract_hash": self.execution_contract_hash,
            "known_limitations_hash": self.known_limitations_hash,
            "clean_replay_report_hash": self.clean_replay_report_hash,
            "lifecycle_head_hash": self.lifecycle_head_hash,
            "status": self.status,
            "export_approved": self.export_approved,
        }


@dataclass(frozen=True, slots=True)
class ExportApprovalReceipt:
    candidate_id: str
    package_id: str
    export_manifest_hash: str
    lifecycle_head_hash: str
    lifecycle_request_hash: str
    approval_signature_hash: str
    approval_key_id: str
    trust_policy_hash: str
    receipt_hash: str

    def __post_init__(self) -> None:
        for field in (
            "candidate_id",
            "package_id",
            "export_manifest_hash",
            "lifecycle_head_hash",
            "lifecycle_request_hash",
            "approval_signature_hash",
            "trust_policy_hash",
            "receipt_hash",
        ):
            object.__setattr__(self, field, sha256(getattr(self, field), field))
        if not isinstance(self.approval_key_id, str) or not self.approval_key_id:
            raise ExportPackageError("approval_key_id 不得为空")
        if self.receipt_hash != content_hash(self.body_dict()):
            raise ExportPackageError("export approval receipt_hash 不一致")

    def body_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.export-approval-receipt.v1",
            "candidate_id": self.candidate_id,
            "package_id": self.package_id,
            "export_manifest_hash": self.export_manifest_hash,
            "lifecycle_head_hash": self.lifecycle_head_hash,
            "lifecycle_request_hash": self.lifecycle_request_hash,
            "approval_signature_hash": self.approval_signature_hash,
            "approval_key_id": self.approval_key_id,
            "trust_policy_hash": self.trust_policy_hash,
            "status": "EXPORT_APPROVED",
            "quantfactory_order_submission": "NONE",
        }

    def to_dict(self) -> dict[str, object]:
        return {**self.body_dict(), "receipt_hash": self.receipt_hash}


def seal_export_candidate_package(
    store_root: str | Path,
    *,
    lifecycle_registry: CandidateLifecycleRegistry,
    candidate_id: str,
    strategy_artifact: StrategyArtifact,
    execution_contract: ExternalExecutionContract,
    known_limitations: KnownLimitations,
    clean_replay_report: CleanReplayReport,
    clean_replay_artifacts: Mapping[str, str | Path],
    evidence_bundles: Mapping[str, str | Path],
    evidence_claims: Mapping[str, EvidenceLocator],
) -> ExportCandidatePackage:
    """Seal one review candidate after all pre-export lifecycle stages are signed."""
    if not isinstance(lifecycle_registry, CandidateLifecycleRegistry):
        raise ExportPackageError("lifecycle_registry 类型无效")
    normalized_candidate = sha256(candidate_id, "candidate_id")
    if not isinstance(strategy_artifact, StrategyArtifact):
        raise ExportPackageError("strategy_artifact 类型无效")
    if not isinstance(execution_contract, ExternalExecutionContract):
        raise ExportPackageError("execution_contract 类型无效")
    if not isinstance(known_limitations, KnownLimitations):
        raise ExportPackageError("known_limitations 类型无效")
    if not isinstance(clean_replay_report, CleanReplayReport):
        raise ExportPackageError("clean_replay_report 类型无效")
    if execution_contract.strategy_artifact_hash != strategy_artifact.artifact_hash:
        raise ExportPackageError("execution contract 与 strategy artifact 身份不一致")
    if clean_replay_report.strategy_artifact_hash != strategy_artifact.artifact_hash:
        raise ExportPackageError("clean replay 与 strategy artifact 身份不一致")
    if clean_replay_report.status != "PASSED":
        raise ExportPackageError("clean replay 未通过，禁止封存导出候选")
    verified_replay_artifacts = _verified_clean_replay_artifacts(
        clean_replay_artifacts,
        clean_replay_report,
    )

    state = lifecycle_registry.state(normalized_candidate)
    if state.stage not in {
        CandidateStage.LOCKED_OOS_PASS,
        CandidateStage.FORWARD_OBSERVED,
    }:
        raise ExportPackageError(
            "导出候选只能在 LOCKED_OOS_PASS 后封存；可选前向观察不构成导出门禁"
        )
    _assert_strategy_bound_to_lifecycle(state, strategy_artifact)
    lifecycle_head = sha256(state.latest_event_hash, "lifecycle_head_hash")
    verified_sources = _verified_source_bundles(evidence_bundles)
    claims = _resolve_and_validate_claims(
        evidence_claims,
        verified_sources,
        lifecycle_state=state,
        execution_contract=execution_contract,
        clean_replay_report=clean_replay_report,
    )
    m3_hash = state.evidence_hashes[CandidateStage.ENGINEERING_VALID.value][
        "m3_evidence_manifest_hash"
    ]
    if m3_hash not in {bundle.manifest_hash for bundle in verified_sources.values()}:
        raise ExportPackageError("M3 evidence manifest 未纳入导出包")
    replay_bundle = next(
        bundle for bundle in verified_sources.values() if bundle.manifest_hash == m3_hash
    )
    if (
        clean_replay_report.evidence_manifest_hash != replay_bundle.manifest_hash
        or clean_replay_report.evidence_replay_hash != replay_bundle.replay_hash
    ):
        raise ExportPackageError("clean replay 未绑定 lifecycle M3 evidence bundle")

    locators = {key: locator.to_dict() for key, locator in sorted(evidence_claims.items())}

    logical_identity = {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "candidate_id": normalized_candidate,
        "strategy_artifact_hash": strategy_artifact.artifact_hash,
        "execution_contract_hash": execution_contract.contract_hash,
        "known_limitations_hash": known_limitations.limitations_hash,
        "clean_replay_report_hash": clean_replay_report.report_hash,
        "lifecycle_head_hash": lifecycle_head,
        "lifecycle_evidence": _lifecycle_evidence_dict(state),
        "evidence_bundles": {
            label: bundle.manifest_hash for label, bundle in sorted(verified_sources.items())
        },
        "evidence_claims": claims,
        "evidence_locators": locators,
    }
    package_id = content_hash(logical_identity)
    store = _prepare_private_store(store_root)
    final = store / package_id
    if os.path.lexists(final):
        raise ExportPackageError("export package_id 已封存，不得覆盖")
    staging = Path(tempfile.mkdtemp(prefix=f".{package_id}.", dir=store))
    published = False
    try:
        _write_json(staging / "strategy_artifact.json", strategy_artifact.to_dict())
        _write_json(staging / "external_execution_contract.json", execution_contract.to_dict())
        _write_json(staging / "known_limitations.json", known_limitations.to_dict())
        _write_json(staging / "clean_replay_report.json", clean_replay_report.to_dict())
        for label, (source, _payload) in sorted(verified_replay_artifacts.items()):
            target = staging / _CLEAN_REPLAY_ARTIFACT_PATHS[label]
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            _write_bytes(target, _read_regular_bytes(source, f"clean replay {label}"))
        destination_bundles: dict[str, SealedEvidenceBundle] = {}
        for label, source in sorted(verified_sources.items()):
            destination_bundles[label] = _copy_verified_bundle(
                source,
                staging / "evidence" / label,
            )
        copied_claims = _resolve_and_validate_claims(
            evidence_claims,
            destination_bundles,
            lifecycle_state=state,
            execution_contract=execution_contract,
            clean_replay_report=clean_replay_report,
        )
        if copied_claims != claims:
            raise ExportPackageError("evidence claims 复制后身份变化")
        _scan_export_tree(staging)
        files = _inventory(staging)
        bundle_records = tuple(
            ExportEvidenceBundle(
                label=label,
                manifest_hash=bundle.manifest_hash,
                replay_hash=bundle.replay_hash,
                run_id=bundle.run_id,
                artifact_count=len(bundle.artifacts),
            )
            for label, bundle in sorted(destination_bundles.items())
        )
        manifest = {
            **logical_identity,
            "package_id": package_id,
            "created_at": datetime.now(UTC).isoformat(),
            "status": "EXPORT_CANDIDATE",
            "export_approved": False,
            "approval_model": "EXTERNAL_SIGNED_LIFECYCLE_RECEIPT",
            "evidence_bundles": [item.to_dict() for item in bundle_records],
            "files": [item.to_dict() for item in files],
            "prohibited_contents": [
                "broker_credentials",
                "model_or_data_provider_secrets",
                "locked_raw_market_data",
                "qlib_market_data_tree",
                "machine_absolute_dependencies",
            ],
        }
        manifest["manifest_hash"] = content_hash(manifest)
        _write_json(staging / EXPORT_MANIFEST_NAME, manifest)
        _fsync_tree(staging)
        if os.path.lexists(final):
            raise ExportPackageError("export package_id 并发冲突")
        os.rename(staging, final)
        final_stat = final.stat(follow_symlinks=False)
        final_identity = (final_stat.st_dev, final_stat.st_ino)
        try:
            _make_tree_read_only(final)
            verified = verify_export_candidate_package(final)
            _fsync_directory(store)
        except BaseException:
            _remove_published_tree_if_same(final, expected_identity=final_identity)
            _fsync_directory(store)
            raise
        published = True
        return verified
    finally:
        if not published and os.path.lexists(staging):
            _remove_private_tree(staging)


def verify_export_candidate_package(root: str | Path) -> ExportCandidatePackage:
    package_root = _existing_private_package(root)
    manifest = _read_strict_json_file(package_root / EXPORT_MANIFEST_NAME, "export manifest")
    required = {
        "schema_version",
        "candidate_id",
        "strategy_artifact_hash",
        "execution_contract_hash",
        "known_limitations_hash",
        "clean_replay_report_hash",
        "lifecycle_head_hash",
        "lifecycle_evidence",
        "evidence_bundles",
        "evidence_claims",
        "evidence_locators",
        "package_id",
        "created_at",
        "status",
        "export_approved",
        "approval_model",
        "files",
        "prohibited_contents",
        "manifest_hash",
    }
    if set(manifest) != required or manifest.get("schema_version") != EXPORT_SCHEMA_VERSION:
        raise ExportPackageError("export manifest 字段集/schema 非法")
    claimed_manifest_hash = sha256(manifest["manifest_hash"], "manifest_hash")
    body = dict(manifest)
    body.pop("manifest_hash")
    if claimed_manifest_hash != content_hash(body):
        raise ExportPackageError("export manifest_hash 校验失败")
    if manifest.get("status") != "EXPORT_CANDIDATE" or manifest.get("export_approved") is not False:
        raise ExportPackageError("export package 内部不得自封 EXPORT_APPROVED")
    if manifest.get("approval_model") != "EXTERNAL_SIGNED_LIFECYCLE_RECEIPT":
        raise ExportPackageError("export approval model 被改写")
    package_id = sha256(manifest["package_id"], "package_id")
    if package_root.name != package_id:
        raise ExportPackageError("export package directory 与 package_id 不一致")
    expected_files = _parse_files(manifest["files"])
    actual_files = _inventory(package_root, include_manifest=False)
    if expected_files != actual_files:
        raise ExportPackageError("export file inventory/hash 已变化")
    _scan_export_tree(package_root, include_manifest=False)

    strategy = _strategy_from_package(package_root)
    contract = external_execution_contract_from_dict(
        _read_strict_json_file(
            package_root / "external_execution_contract.json",
            "external execution contract",
        )
    )
    limitations = known_limitations_from_dict(
        _read_strict_json_file(package_root / "known_limitations.json", "known limitations")
    )
    replay = clean_replay_report_from_dict(
        _read_strict_json_file(package_root / "clean_replay_report.json", "clean replay report")
    )
    if replay.status != "PASSED":
        raise ExportPackageError("export package clean replay 不是 PASSED")
    _verified_clean_replay_artifacts(
        {
            label: package_root / relative_path
            for label, relative_path in _CLEAN_REPLAY_ARTIFACT_PATHS.items()
        },
        replay,
    )
    identities = _parse_bundle_records(manifest["evidence_bundles"])
    verified_bundles: dict[str, SealedEvidenceBundle] = {}
    for identity in identities:
        bundle = verify_evidence_bundle(package_root / "evidence" / identity.label)
        if (
            bundle.manifest_hash != identity.manifest_hash
            or bundle.replay_hash != identity.replay_hash
            or bundle.run_id != identity.run_id
            or len(bundle.artifacts) != identity.artifact_count
        ):
            raise ExportPackageError(f"nested evidence identity 不一致: {identity.label}")
        verified_bundles[identity.label] = bundle
    lifecycle_evidence = _parse_lifecycle_evidence(manifest["lifecycle_evidence"])
    locators = _parse_locators(manifest["evidence_locators"])
    pre_export_stage = (
        CandidateStage.FORWARD_OBSERVED
        if CandidateStage.FORWARD_OBSERVED.value in lifecycle_evidence
        else CandidateStage.LOCKED_OOS_PASS
    )
    state = CandidateLifecycleState(
        candidate_id=sha256(manifest["candidate_id"], "candidate_id"),
        stage=pre_export_stage,
        transition_count=len(lifecycle_evidence),
        evidence_hashes=lifecycle_evidence,
        latest_event_hash=sha256(manifest["lifecycle_head_hash"], "lifecycle_head_hash"),
    )
    claims = _resolve_and_validate_claims(
        locators,
        verified_bundles,
        lifecycle_state=state,
        execution_contract=contract,
        clean_replay_report=replay,
    )
    raw_claims = manifest["evidence_claims"]
    if not isinstance(raw_claims, Mapping):
        raise ExportPackageError("export evidence_claims 必须是 object")
    manifest_claims = {
        str(key): sha256(value, f"evidence_claims.{key}") for key, value in raw_claims.items()
    }
    if claims != manifest_claims:
        raise ExportPackageError("export evidence claim 与嵌套证据实际内容不一致")

    if strategy.artifact_hash != sha256(
        manifest["strategy_artifact_hash"], "strategy_artifact_hash"
    ):
        raise ExportPackageError("strategy artifact hash 与 export manifest 不一致")
    if contract.contract_hash != sha256(
        manifest["execution_contract_hash"], "execution_contract_hash"
    ):
        raise ExportPackageError("execution contract hash 与 export manifest 不一致")
    if limitations.limitations_hash != sha256(
        manifest["known_limitations_hash"], "known_limitations_hash"
    ):
        raise ExportPackageError("known limitations hash 与 export manifest 不一致")
    if replay.report_hash != sha256(
        manifest["clean_replay_report_hash"], "clean_replay_report_hash"
    ):
        raise ExportPackageError("clean replay hash 与 export manifest 不一致")
    expected_package_id = content_hash(
        {
            "schema_version": EXPORT_SCHEMA_VERSION,
            "candidate_id": state.candidate_id,
            "strategy_artifact_hash": strategy.artifact_hash,
            "execution_contract_hash": contract.contract_hash,
            "known_limitations_hash": limitations.limitations_hash,
            "clean_replay_report_hash": replay.report_hash,
            "lifecycle_head_hash": state.latest_event_hash,
            "lifecycle_evidence": lifecycle_evidence,
            "evidence_bundles": {identity.label: identity.manifest_hash for identity in identities},
            "evidence_claims": claims,
            "evidence_locators": {
                key: locator.to_dict() for key, locator in sorted(locators.items())
            },
        }
    )
    if expected_package_id != package_id:
        raise ExportPackageError("export package_id 与证据内容不一致")
    return ExportCandidatePackage(
        root=package_root,
        package_id=package_id,
        candidate_id=state.candidate_id,
        manifest_hash=claimed_manifest_hash,
        strategy_artifact_hash=strategy.artifact_hash,
        execution_contract_hash=contract.contract_hash,
        known_limitations_hash=limitations.limitations_hash,
        clean_replay_report_hash=replay.report_hash,
        lifecycle_head_hash=state.latest_event_hash,
        evidence_bundles=identities,
        files=expected_files,
        manifest=manifest,
    )


def verify_export_approval(
    package: ExportCandidatePackage | str | Path,
    *,
    lifecycle_registry: CandidateLifecycleRegistry,
) -> ExportApprovalReceipt:
    """Project a verified signed lifecycle approval without modifying the package."""
    if not isinstance(lifecycle_registry, CandidateLifecycleRegistry):
        raise ExportPackageError("lifecycle_registry 类型无效")
    verified = (
        package
        if isinstance(package, ExportCandidatePackage)
        else verify_export_candidate_package(package)
    )
    verified = verify_export_candidate_package(verified.root)
    state = lifecycle_registry.state(verified.candidate_id)
    if not state.export_approved:
        if state.export_revoked:
            raise ExportPackageError("candidate EXPORT_APPROVED 已被签名撤销")
        raise ExportPackageError("candidate 尚未经签名进入 EXPORT_APPROVED")
    approval = state.evidence_hashes[CandidateStage.EXPORT_APPROVED.value]
    expected = {
        "export_candidate_manifest_hash": verified.manifest_hash,
        "clean_replay_report_hash": verified.clean_replay_report_hash,
        "external_execution_contract_hash": verified.execution_contract_hash,
        "known_limitations_hash": verified.known_limitations_hash,
    }
    campaign_hash = state.evidence_hashes[CandidateStage.ENGINEERING_VALID.value].get(
        "campaign_binding_hash"
    )
    if campaign_hash is not None:
        packaged = verified.manifest["lifecycle_evidence"][CandidateStage.ENGINEERING_VALID.value]
        if packaged.get("campaign_binding_hash") != campaign_hash:
            raise ExportPackageError("campaign binding missing or changed in export package")
        expected["campaign_binding_hash"] = campaign_hash
    if dict(approval) != expected:
        raise ExportPackageError("EXPORT_APPROVED 签名证据与导出包不一致")
    events = lifecycle_registry.events(verified.candidate_id)
    if not events or events[-1].to_stage is not CandidateStage.EXPORT_APPROVED:
        raise ExportPackageError("EXPORT_APPROVED lifecycle event 缺失")
    event = events[-1]
    body = {
        "schema_version": "quantfactory.export-approval-receipt.v1",
        "candidate_id": verified.candidate_id,
        "package_id": verified.package_id,
        "export_manifest_hash": verified.manifest_hash,
        "lifecycle_head_hash": event.event_hash,
        "lifecycle_request_hash": event.request_hash,
        "approval_signature_hash": hashlib.sha256(event.signature).hexdigest(),
        "approval_key_id": event.key_id,
        "trust_policy_hash": event.trust_policy_hash,
        "status": "EXPORT_APPROVED",
        "quantfactory_order_submission": "NONE",
    }
    return ExportApprovalReceipt(
        candidate_id=verified.candidate_id,
        package_id=verified.package_id,
        export_manifest_hash=verified.manifest_hash,
        lifecycle_head_hash=event.event_hash,
        lifecycle_request_hash=event.request_hash,
        approval_signature_hash=hashlib.sha256(event.signature).hexdigest(),
        approval_key_id=event.key_id,
        trust_policy_hash=event.trust_policy_hash,
        receipt_hash=content_hash(body),
    )


def _assert_strategy_bound_to_lifecycle(
    state: CandidateLifecycleState,
    artifact: StrategyArtifact,
) -> None:
    engineering = state.evidence_hashes.get(CandidateStage.ENGINEERING_VALID.value)
    if (
        engineering is None
        or engineering.get("m5_strategy_artifact_hash") != artifact.artifact_hash
    ):
        raise ExportPackageError("lifecycle M5 strategy artifact 与导出产物不一致")


def _lifecycle_evidence_dict(
    state: CandidateLifecycleState,
) -> dict[str, dict[str, str]]:
    base_stages = (
        CandidateStage.ENGINEERING_VALID,
        CandidateStage.RESEARCH_CANDIDATE,
        CandidateStage.LOCKED_OOS_PASS,
    )
    if state.stage is CandidateStage.LOCKED_OOS_PASS:
        required_stages = base_stages
    elif state.stage is CandidateStage.FORWARD_OBSERVED:
        required_stages = (*base_stages, CandidateStage.FORWARD_OBSERVED)
    else:
        raise ExportPackageError("导出候选 lifecycle 尚未通过 LOCKED_OOS_PASS")
    if set(state.evidence_hashes) != {stage.value for stage in required_stages}:
        raise ExportPackageError("pre-export lifecycle evidence 阶段不完整")
    return {stage.value: dict(state.evidence_hashes[stage.value]) for stage in required_stages}


def _required_claim_names(state: CandidateLifecycleState) -> frozenset[str]:
    names = {
        key
        for stage, values in state.evidence_hashes.items()
        if stage != CandidateStage.EXPORT_APPROVED.value
        for key in values
        if key != "m5_strategy_artifact_hash"
    }
    return frozenset(names) | _M9_CONTEXT_CLAIMS


def _resolve_and_validate_claims(
    raw_locators: Mapping[str, EvidenceLocator],
    bundles: Mapping[str, SealedEvidenceBundle],
    *,
    lifecycle_state: CandidateLifecycleState,
    execution_contract: ExternalExecutionContract,
    clean_replay_report: CleanReplayReport,
) -> dict[str, str]:
    if not isinstance(raw_locators, Mapping) or set(raw_locators) != _required_claim_names(
        lifecycle_state
    ):
        raise ExportPackageError("evidence_claims 必须精确覆盖 lifecycle 证据和导出上下文")
    claims: dict[str, str] = {}
    for claim, locator in sorted(raw_locators.items()):
        if not isinstance(locator, EvidenceLocator):
            raise ExportPackageError(f"evidence locator 类型无效: {claim}")
        bundle = bundles.get(locator.bundle_label)
        if bundle is None:
            raise ExportPackageError(f"evidence locator 引用未纳入 bundle: {claim}")
        claims[claim] = _resolve_json_hash(bundle, locator)
    expected_lifecycle = {
        key: value
        for stage, values in lifecycle_state.evidence_hashes.items()
        if stage != CandidateStage.EXPORT_APPROVED.value
        for key, value in values.items()
        if key != "m5_strategy_artifact_hash"
    }
    for key, expected in expected_lifecycle.items():
        if claims.get(key) != expected:
            raise ExportPackageError(f"evidence claim 与 signed lifecycle 不一致: {key}")
    contract_claims = {
        "universe_contract_hash": execution_contract.universe_contract_hash,
        "benchmark_contract_hash": execution_contract.benchmark_contract_hash,
        "calendar_contract_hash": execution_contract.calendar_contract_hash,
        "market_state_contract_hash": execution_contract.market_state_contract_hash,
        "corporate_action_contract_hash": execution_contract.corporate_action_contract_hash,
        "cost_contract_hash": execution_contract.cost_contract_hash,
        "dependency_manifest_hash": clean_replay_report.dependency_lock_hash,
    }
    for key, expected in contract_claims.items():
        if claims.get(key) != expected:
            raise ExportPackageError(f"evidence claim 与导出合同/干净复验不一致: {key}")
    if "campaign_binding_hash" in expected_lifecycle:
        _validate_campaign_archive(raw_locators["campaign_binding_hash"], bundles, lifecycle_state)
    return claims


def _validate_campaign_archive(locator, bundles, state):
    """Require the full hash-linked public chain, not a copied approval hash alone."""
    if locator.relative_path is None or locator.json_path != ("binding_hash",):
        raise ExportPackageError("campaign binding locator 必须指向完整 archive 的 binding_hash")
    archive = _strict_json_bytes(
        read_verified_evidence_artifact(bundles[locator.bundle_label], locator.relative_path),
        "campaign archive",
    )
    if set(archive) != {
        "binding",
        "binding_hash",
        "campaign_m7_report",
        "exposure_receipt",
        "signed_owner_request",
        "locked_receipt",
    }:
        raise ExportPackageError("campaign export archive 缺少完整公开证据链")
    engineering = state.evidence_hashes[CandidateStage.ENGINEERING_VALID.value]
    research = state.evidence_hashes[CandidateStage.RESEARCH_CANDIDATE.value]
    locked = state.evidence_hashes[CandidateStage.LOCKED_OOS_PASS.value]
    binding = archive["binding"]
    if (
        not isinstance(binding, Mapping)
        or content_hash(binding) != engineering["campaign_binding_hash"]
        or archive["binding_hash"] != engineering["campaign_binding_hash"]
    ):
        raise ExportPackageError("campaign archived binding 内容不匹配")
    expected = {
        "candidate_id": state.candidate_id,
        "artifact_hash": engineering["m5_strategy_artifact_hash"],
        "m6_result_hash": engineering["m6_optimization_result_hash"],
        "m7_gate_hash": engineering["m7_engineering_report_hash"],
        "protocol_hash": research["sealed_protocol_hash"],
    }
    if any(binding.get(key) != value for key, value in expected.items()):
        raise ExportPackageError("campaign archive 与 lifecycle candidate/stage 证据不一致")
    m7 = archive["campaign_m7_report"]
    certified = binding.get("schema_version") == "quantfactory.certified-batch-promotion-review.v1"
    if certified:
        from .certified_batch import verify_archived_certified_batch_review

        try:
            verify_archived_certified_batch_review(binding, m7, bundles)
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            raise ExportPackageError("certified batch archive invalid: " + str(exc)) from None
    elif (
        not isinstance(m7, Mapping)
        or m7.get("report_hash") != binding["m7_report_hash"]
        or content_hash({k: v for k, v in m7.items() if k != "report_hash"})
        != binding["m7_report_hash"]
    ):
        raise ExportPackageError("campaign archive 缺少原完整 M7 report")
    if not certified and not set(m7["campaign_evidence"]["bundle_hashes"]).issubset(
        {bundle.manifest_hash for bundle in bundles.values()}
    ):
        raise ExportPackageError("campaign export 缺少完整历史 M6 evidence bundles")
    try:
        exposure = locked_exposure_receipt_from_dict(archive["exposure_receipt"])
        owner = signed_locked_evaluation_request_from_dict(archive["signed_owner_request"])
        receipt = locked_evaluation_receipt_from_dict(archive["locked_receipt"])
    except (ValueError, RuntimeError, TypeError) as exc:
        raise ExportPackageError(f"campaign archived public chain invalid: {exc}") from None
    if (
        content_hash(exposure.to_dict()) != locked["campaign_locked_receipt_hash"]
        or exposure.event_hash != locked["campaign_locked_exposure_hash"]
        or exposure.signed_request.document.content_hash != locked["campaign_locked_request_hash"]
        or owner.request.campaign_exposure_request_hash != locked["campaign_locked_request_hash"]
        or receipt.request_hash != owner.request.request_hash
        or receipt.receipt_hash != locked["locked_oos_result_hash"]
    ):
        raise ExportPackageError("campaign archived Locked/owner/exposure hashes mismatch")


def _resolve_json_hash(bundle: SealedEvidenceBundle, locator: EvidenceLocator) -> str:
    if locator.relative_path is None:
        value: object = bundle.manifest
    else:
        payload = read_verified_evidence_artifact(bundle, locator.relative_path)
        value = _strict_json_bytes(
            payload, f"evidence/{locator.bundle_label}/{locator.relative_path}"
        )
    for field in locator.json_path:
        if not isinstance(value, Mapping) or field not in value:
            raise ExportPackageError(f"evidence json_path 不存在: {locator.to_dict()}")
        value = value[field]
    return sha256(value, f"evidence claim {locator.to_dict()}")


def _verified_source_bundles(
    raw: Mapping[str, str | Path],
) -> dict[str, SealedEvidenceBundle]:
    if not isinstance(raw, Mapping) or not raw:
        raise ExportPackageError("evidence_bundles 不得为空")
    result: dict[str, SealedEvidenceBundle] = {}
    for raw_label, raw_root in sorted(raw.items()):
        if not isinstance(raw_label, str) or _LABEL_RE.fullmatch(raw_label) is None:
            raise ExportPackageError("evidence bundle label 非规范")
        result[raw_label] = verify_evidence_bundle(Path(raw_root))
    return result


def _verified_clean_replay_artifacts(
    raw: Mapping[str, str | Path],
    report: CleanReplayReport,
) -> dict[str, tuple[Path, bytes]]:
    if not isinstance(raw, Mapping) or set(raw) != set(_CLEAN_REPLAY_ARTIFACT_PATHS):
        raise ExportPackageError(
            "clean_replay_artifacts 必须精确包含 wheel/dependency_lock/source_archive/"
            "install_log/replay_log"
        )
    expected_hashes = {
        "wheel": report.wheel_hash,
        "dependency_lock": report.dependency_lock_hash,
        "source_archive": report.source_archive_hash,
        "install_log": report.install_log_hash,
        "replay_log": report.replay_log_hash,
    }
    result: dict[str, tuple[Path, bytes]] = {}
    for label, raw_path in sorted(raw.items()):
        path = Path(raw_path).expanduser().absolute()
        payload = _read_regular_bytes(path, f"clean replay artifact {label}")
        if hashlib.sha256(payload).hexdigest() != expected_hashes[label]:
            raise ExportPackageError(f"clean replay artifact hash 不一致: {label}")
        _scan_payload(
            payload,
            label=f"clean replay artifact {label}",
            text_file=label in {"dependency_lock", "install_log", "replay_log"},
        )
        result[label] = (path, payload)
    _scan_zip_archive(result["wheel"][0], label="wheel")
    _scan_tar_archive(result["source_archive"][0], label="source archive")
    return result


def _safe_archive_relative_path(value: str, *, label: str) -> PurePosixPath:
    candidate = PurePosixPath(value)
    if (
        not value
        or candidate.is_absolute()
        or ".." in candidate.parts
        or str(candidate) != value.rstrip("/")
    ):
        raise ExportPackageError(f"{label} 含非规范或逃逸路径")
    lowered_parts = {part.lower() for part in candidate.parts}
    if lowered_parts & _ARCHIVE_FORBIDDEN_COMPONENTS:
        raise ExportPackageError(f"{label} 含禁止的密钥/市场数据目录")
    if candidate.suffix.lower() in _ARCHIVE_FORBIDDEN_SUFFIXES:
        raise ExportPackageError(f"{label} 含禁止的密钥/市场数据文件")
    return candidate


def _scan_zip_archive(path: Path, *, label: str) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                relative = _safe_archive_relative_path(info.filename, label=label)
                if info.flag_bits & 0x1:
                    raise ExportPackageError(f"{label} 禁止加密 member")
                mode = (info.external_attr >> 16) & 0o170000
                if mode not in {0, stat.S_IFREG, stat.S_IFDIR}:
                    raise ExportPackageError(f"{label} 禁止 symlink/非普通 member")
                if info.is_dir():
                    continue
                payload = archive.read(info)
                _scan_payload(
                    payload,
                    label=f"{label}:{relative}",
                    text_file=relative.suffix.lower() in _TEXT_SUFFIXES,
                    python_source=relative.suffix.lower() == ".py",
                )
    except ExportPackageError:
        raise
    except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
        raise ExportPackageError(f"{label} 无法安全校验") from exc


def _scan_tar_archive(path: Path, *, label: str) -> None:
    try:
        with tarfile.open(path, mode="r:gz") as archive:
            for member in archive.getmembers():
                relative = _safe_archive_relative_path(member.name, label=label)
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ExportPackageError(f"{label} 禁止 symlink/hardlink/设备 member")
                stream = archive.extractfile(member)
                if stream is None:
                    raise ExportPackageError(f"{label} member 无法读取")
                payload = stream.read()
                _scan_payload(
                    payload,
                    label=f"{label}:{relative}",
                    text_file=relative.suffix.lower() in _TEXT_SUFFIXES,
                    python_source=relative.suffix.lower() == ".py",
                )
    except ExportPackageError:
        raise
    except (OSError, tarfile.TarError) as exc:
        raise ExportPackageError(f"{label} 无法安全校验") from exc


def _copy_verified_bundle(
    source: SealedEvidenceBundle,
    destination: Path,
) -> SealedEvidenceBundle:
    destination.mkdir(parents=True, mode=0o700)
    for artifact in source.artifacts:
        payload = read_verified_evidence_artifact(source, artifact.relative_path)
        target = destination / artifact.relative_path
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        _write_bytes(target, payload)
    _write_json(destination / EVIDENCE_MANIFEST_NAME, source.manifest)
    return verify_evidence_bundle(destination)


def _parse_files(value: object) -> tuple[ExportFile, ...]:
    if not isinstance(value, list):
        raise ExportPackageError("export files 必须是 list")
    result: list[ExportFile] = []
    for raw in value:
        if not isinstance(raw, Mapping) or set(raw) != {
            "relative_path",
            "content_hash",
            "size_bytes",
        }:
            raise ExportPackageError("export file entry 非法")
        result.append(
            ExportFile(
                relative_path=raw["relative_path"],
                content_hash=raw["content_hash"],
                size_bytes=raw["size_bytes"],
            )
        )
    normalized = tuple(sorted(result, key=lambda item: item.relative_path))
    if (
        len({item.relative_path for item in normalized}) != len(normalized)
        or tuple(result) != normalized
    ):
        raise ExportPackageError("export files 必须按路径排序且唯一")
    return normalized


def _parse_bundle_records(value: object) -> tuple[ExportEvidenceBundle, ...]:
    if not isinstance(value, list) or not value:
        raise ExportPackageError("export evidence_bundles 必须是非空 list")
    result: list[ExportEvidenceBundle] = []
    for raw in value:
        if not isinstance(raw, Mapping) or set(raw) != {
            "label",
            "manifest_hash",
            "replay_hash",
            "run_id",
            "artifact_count",
        }:
            raise ExportPackageError("export evidence bundle entry 非法")
        result.append(ExportEvidenceBundle(**raw))  # type: ignore[arg-type]
    normalized = tuple(sorted(result, key=lambda item: item.label))
    if len({item.label for item in normalized}) != len(normalized) or tuple(result) != normalized:
        raise ExportPackageError("export evidence bundles 必须按 label 排序且唯一")
    return normalized


def _parse_lifecycle_evidence(value: object) -> dict[str, dict[str, str]]:
    if not isinstance(value, Mapping):
        raise ExportPackageError("lifecycle_evidence 必须是 object")
    result: dict[str, dict[str, str]] = {}
    for raw_stage, raw_claims in value.items():
        try:
            stage = CandidateStage(raw_stage)
        except (TypeError, ValueError) as exc:
            raise ExportPackageError("lifecycle_evidence stage 非法") from exc
        if stage in {CandidateStage.IDEA, CandidateStage.EXPORT_APPROVED} or not isinstance(
            raw_claims, Mapping
        ):
            raise ExportPackageError("lifecycle_evidence stage/claims 非法")
        try:
            validate_evidence_keys(stage, raw_claims)
        except LifecycleError as exc:
            raise ExportPackageError(str(exc)) from None
        result[stage.value] = {
            str(key): sha256(item, f"lifecycle_evidence.{stage.value}.{key}")
            for key, item in raw_claims.items()
        }
    base_stages = {
        CandidateStage.ENGINEERING_VALID.value,
        CandidateStage.RESEARCH_CANDIDATE.value,
        CandidateStage.LOCKED_OOS_PASS.value,
    }
    allowed_stage_sets = (
        base_stages,
        base_stages | {CandidateStage.FORWARD_OBSERVED.value},
    )
    if set(result) not in allowed_stage_sets:
        raise ExportPackageError("lifecycle_evidence 阶段不完整")
    return result


def _parse_locators(value: object) -> dict[str, EvidenceLocator]:
    if not isinstance(value, Mapping):
        raise ExportPackageError("evidence_claims 必须是 object")
    result: dict[str, EvidenceLocator] = {}
    for claim, raw in value.items():
        if (
            not isinstance(claim, str)
            or not isinstance(raw, Mapping)
            or set(raw)
            != {
                "bundle_label",
                "relative_path",
                "json_path",
            }
        ):
            raise ExportPackageError("evidence claim locator 非法")
        json_path = raw["json_path"]
        if not isinstance(json_path, list):
            raise ExportPackageError("evidence claim json_path 必须是 list")
        result[claim] = EvidenceLocator(
            bundle_label=raw["bundle_label"],
            relative_path=raw["relative_path"],
            json_path=tuple(json_path),
        )
    return result


def _strategy_from_package(root: Path) -> StrategyArtifact:
    try:
        return strategy_artifact_from_dict(
            _read_strict_json_file(root / "strategy_artifact.json", "strategy artifact")
        )
    except StrategyArtifactError as exc:
        raise ExportPackageError(f"strategy artifact 校验失败: {exc}") from exc


def _inventory(root: Path, *, include_manifest: bool = True) -> tuple[ExportFile, ...]:
    result: list[ExportFile] = []
    for directory, directory_names, file_names in os.walk(root, followlinks=False):
        directory_names.sort()
        file_names.sort()
        directory_path = Path(directory)
        for name in directory_names:
            child = directory_path / name
            if child.is_symlink() or not child.is_dir():
                raise ExportPackageError("export tree 只允许普通目录")
        for name in file_names:
            path = directory_path / name
            relative = path.relative_to(root).as_posix()
            if not include_manifest and relative == EXPORT_MANIFEST_NAME:
                continue
            payload = _read_regular_bytes(path, f"export file {relative}")
            result.append(
                ExportFile(
                    relative_path=relative,
                    content_hash=hashlib.sha256(payload).hexdigest(),
                    size_bytes=len(payload),
                )
            )
    return tuple(sorted(result, key=lambda item: item.relative_path))


def _scan_export_tree(root: Path, *, include_manifest: bool = True) -> None:
    known_secrets = {
        os.environ.get(name, "").encode("utf-8")
        for name in (
            "TUSHARE_TOKEN",
            "MINIMAX_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "DEEPSEEK_API_KEY",
            "QWEN_API_KEY",
        )
        if len(os.environ.get(name, "")) >= 8
    }
    for item in _inventory(root, include_manifest=include_manifest):
        if item.relative_path == EXPORT_MANIFEST_NAME and not include_manifest:
            continue
        parts = PurePosixPath(item.relative_path).parts
        if item.relative_path.endswith(".bin") or any(part in {"raw", "qlib"} for part in parts):
            raise ExportPackageError("export package 禁止 locked/raw/Qlib 市场数据树")
        path = root / item.relative_path
        payload = _read_regular_bytes(path, f"export scan {item.relative_path}")
        _scan_payload(
            payload,
            label=f"export package {item.relative_path}",
            text_file=path.suffix.lower() in _TEXT_SUFFIXES,
            known_secrets=known_secrets,
            python_source=path.suffix.lower() == ".py",
        )


def _scan_payload(
    payload: bytes,
    *,
    label: str,
    text_file: bool,
    known_secrets: set[bytes] | None = None,
    python_source: bool = False,
) -> None:
    secrets = known_secrets
    if secrets is None:
        secrets = {
            os.environ.get(name, "").encode("utf-8")
            for name in (
                "TUSHARE_TOKEN",
                "MINIMAX_API_KEY",
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "DEEPSEEK_API_KEY",
                "QWEN_API_KEY",
            )
            if len(os.environ.get(name, "")) >= 8
        }
    if any(secret in payload for secret in secrets):
        raise ExportPackageError(f"{label} 含环境密钥/token")
    if any(pattern.search(payload) for pattern in _STRONG_SECRET_PATTERNS):
        raise ExportPackageError(f"{label} 含疑似密钥/token")
    if python_source:
        _scan_python_secret_literals(payload, label=label)
    elif any(pattern.search(payload) for pattern in _SECRET_ASSIGNMENT_PATTERNS):
        raise ExportPackageError(f"{label} 含疑似密钥/token")
    if text_file and any(pattern.search(payload) for pattern in _ABSOLUTE_PATH_PATTERNS):
        raise ExportPackageError(f"{label} 含本机绝对路径依赖")


def _scan_python_secret_literals(payload: bytes, *, label: str) -> None:
    try:
        source = payload.decode("utf-8")
        tree = ast.parse(source)
    except (UnicodeDecodeError, SyntaxError) as exc:
        raise ExportPackageError(f"{label} Python source 无法安全解析") from exc

    def sensitive_name(value: object) -> bool:
        if not isinstance(value, str):
            return False
        normalized = value.lower().replace("-", "_").replace(" ", "_")
        return any(
            marker in normalized
            for marker in ("token", "api_key", "apikey", "secret", "password", "private_key")
        )

    def literal_secret(value: ast.AST | None) -> bool:
        if not isinstance(value, ast.Constant) or not isinstance(value.value, (str, bytes)):
            return False
        raw = (
            value.value.decode("utf-8", "ignore") if isinstance(value.value, bytes) else value.value
        )
        return len(raw.strip()) >= 8 and raw.strip().lower() not in {
            "<redacted>",
            "not_configured",
            "not_performed",
            "tbd-user",
        }

    def target_names(target: ast.AST) -> tuple[str, ...]:
        if isinstance(target, ast.Name):
            return (target.id,)
        if isinstance(target, ast.Attribute):
            return (target.attr,)
        if isinstance(target, (ast.Tuple, ast.List)):
            return tuple(name for item in target.elts for name in target_names(item))
        return ()

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            sensitive_name(name) for target in node.targets for name in target_names(target)
        ):
            if literal_secret(node.value):
                raise ExportPackageError(f"{label} 含硬编码敏感字符串")
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            if any(sensitive_name(name) for name in target_names(node.target)) and literal_secret(
                node.value
            ):
                raise ExportPackageError(f"{label} 含硬编码敏感字符串")
        elif isinstance(node, ast.keyword):
            if sensitive_name(node.arg) and literal_secret(node.value):
                raise ExportPackageError(f"{label} 含硬编码敏感参数")
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(key, ast.Constant)
                    and sensitive_name(key.value)
                    and literal_secret(value)
                ):
                    raise ExportPackageError(f"{label} 含硬编码敏感配置")


def _prepare_private_store(value: str | Path) -> Path:
    requested = Path(value).expanduser().absolute()
    if requested == Path(requested.anchor):
        raise ExportPackageError("export store 不得是文件系统根")
    try:
        assert_trusted_creation_boundary(requested, label="export store creation boundary")
    except UnsafeFilesystemBoundary as exc:
        raise ExportPackageError(str(exc)) from exc
    if requested.is_symlink():
        raise ExportPackageError("export store 不得是 symlink")
    requested.mkdir(parents=True, exist_ok=True, mode=0o700)
    resolved = requested.resolve(strict=True)
    item_stat = resolved.stat(follow_symlinks=False)
    if (
        not stat.S_ISDIR(item_stat.st_mode)
        or item_stat.st_uid != os.geteuid()
        or item_stat.st_mode & 0o077
    ):
        raise ExportPackageError("export store 必须是当前用户私有目录")
    try:
        assert_trusted_directory_ancestors(resolved, label="export store")
    except UnsafeFilesystemBoundary as exc:
        raise ExportPackageError(str(exc)) from exc
    return resolved


def _existing_private_package(value: str | Path) -> Path:
    requested = Path(value).expanduser().absolute()
    if requested.is_symlink():
        raise ExportPackageError("export package 不得是 symlink")
    try:
        resolved = requested.resolve(strict=True)
        item_stat = resolved.stat(follow_symlinks=False)
    except OSError as exc:
        raise ExportPackageError("export package 不存在") from exc
    if (
        not stat.S_ISDIR(item_stat.st_mode)
        or item_stat.st_uid != os.geteuid()
        or item_stat.st_mode & 0o022
    ):
        raise ExportPackageError("export package 目录身份/权限非法")
    try:
        assert_trusted_directory_ancestors(resolved, label="export package")
    except UnsafeFilesystemBoundary as exc:
        raise ExportPackageError(str(exc)) from exc
    return resolved


def _relative_path(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ExportPackageError("relative_path 不得为空")
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or ".." in parsed.parts or str(parsed) != value:
        raise ExportPackageError("relative_path 非规范")
    return value


def _read_strict_json_file(path: Path, label: str) -> dict[str, object]:
    return _strict_json_bytes(_read_regular_bytes(path, label), label)


def _strict_json_bytes(payload: bytes, label: str) -> dict[str, object]:
    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in items:
            if key in result:
                raise ExportPackageError(f"{label} 含重复 JSON key")
            result[key] = value
        return result

    def constant(value: str) -> object:
        raise ExportPackageError(f"{label} 禁止非有限数: {value}")

    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=pairs,
            parse_constant=constant,
        )
    except ExportPackageError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExportPackageError(f"{label} 不是严格 JSON") from exc
    if not isinstance(value, dict):
        raise ExportPackageError(f"{label} JSON 根必须是 object")
    return value


def _read_regular_bytes(path: Path, label: str) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ExportPackageError(f"{label} 无法安全打开") from exc
    try:
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_uid != os.geteuid()
        ):
            raise ExportPackageError(f"{label} 必须是当前用户唯一普通文件")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
        before_identity = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        after_identity = (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if before_identity != after_identity:
            raise ExportPackageError(f"{label} 在读取期间变化")
        payload = b"".join(chunks)
        if len(payload) != before.st_size:
            raise ExportPackageError(f"{label} 读取长度不一致")
        return payload
    finally:
        os.close(descriptor)


def _write_json(path: Path, value: object) -> None:
    payload = (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    _write_bytes(path, payload)


def _write_bytes(path: Path, payload: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_tree(root: Path) -> None:
    for directory, _names, _files in os.walk(root, topdown=False, followlinks=False):
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _make_tree_read_only(root: Path) -> None:
    directories: list[Path] = []
    for directory, _names, file_names in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        directories.append(directory_path)
        for name in file_names:
            os.chmod(directory_path / name, 0o400, follow_symlinks=False)
    for directory in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        os.chmod(directory, 0o500, follow_symlinks=False)


def _remove_private_tree(root: Path) -> None:
    for directory, directory_names, file_names in os.walk(root, topdown=False, followlinks=False):
        directory_path = Path(directory)
        for name in file_names:
            os.chmod(directory_path / name, 0o600, follow_symlinks=False)
        for name in directory_names:
            os.chmod(directory_path / name, 0o700, follow_symlinks=False)
        os.chmod(directory_path, 0o700, follow_symlinks=False)
    shutil.rmtree(root)


def _remove_published_tree_if_same(
    root: Path,
    *,
    expected_identity: tuple[int, int],
) -> None:
    try:
        item_stat = root.stat(follow_symlinks=False)
    except OSError:
        return
    if (
        not stat.S_ISDIR(item_stat.st_mode)
        or (item_stat.st_dev, item_stat.st_ino) != expected_identity
    ):
        raise ExportPackageError("export publish 失败后目标身份变化，禁止不安全清理")
    _remove_private_tree(root)


__all__ = [
    "EXPORT_MANIFEST_NAME",
    "ExportApprovalReceipt",
    "ExportCandidatePackage",
    "ExportPackageError",
    "seal_export_candidate_package",
    "verify_export_approval",
    "verify_export_candidate_package",
]
