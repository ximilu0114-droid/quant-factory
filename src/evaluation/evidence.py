"""Deterministic, self-verifying evidence bundles for completed research runs.

The bundle manifest is deliberately independent from report rendering.  It records
the exact bytes that existed when a run finished and keeps undefined statistics
explicit instead of serialising non-standard JSON ``NaN`` values.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import platform
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.data_layer.data_quality import (
    M1DataQualityError,
    m1_snapshot_quality_report_from_dict,
)

EVIDENCE_SCHEMA_VERSION = "quantfactory.evidence.v1"
EVIDENCE_MANIFEST_NAME = "evidence_manifest.json"
_HASH_LENGTH = 64


class EvidenceIntegrityError(RuntimeError):
    """An evidence bundle is incomplete, ambiguous, or has been modified."""


@dataclass(frozen=True)
class EvidenceArtifact:
    """Identity of one file sealed into an evidence bundle."""

    relative_path: str
    content_hash: str
    size_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "relative_path": self.relative_path,
            "content_hash": self.content_hash,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class SealedEvidenceBundle:
    """Result returned after sealing or verifying a bundle."""

    root: Path
    run_id: str
    replay_hash: str
    manifest_hash: str
    artifacts: tuple[EvidenceArtifact, ...]
    manifest: Mapping[str, object]


def _reject_json_constant(value: str) -> None:
    raise EvidenceIntegrityError(f"evidence JSON 禁止非有限常量: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceIntegrityError(f"evidence JSON 存在重复键: {key}")
        result[key] = value
    return result


def _normalize_json(value: object, *, field: str) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EvidenceIntegrityError(f"{field} 不得包含 NaN/Infinity")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise EvidenceIntegrityError(f"{field} 的键必须是非空字符串")
            normalized[key] = _normalize_json(item, field=f"{field}.{key}")
        return normalized
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [
            _normalize_json(item, field=f"{field}[{index}]") for index, item in enumerate(value)
        ]
    raise EvidenceIntegrityError(f"{field} 包含不可序列化类型: {type(value).__name__}")


def normalize_metric_mapping(metrics: Mapping[str, object]) -> dict[str, dict[str, object]]:
    """Represent defined and undefined scalar metrics with strict JSON values."""
    normalized: dict[str, dict[str, object]] = {}
    for name, raw_value in sorted(metrics.items()):
        if not isinstance(name, str) or not name:
            raise EvidenceIntegrityError("metric 名称必须是非空字符串")
        if raw_value is None or (isinstance(raw_value, float) and not math.isfinite(raw_value)):
            normalized[name] = {"status": "UNDEFINED", "value": None}
            continue
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise EvidenceIntegrityError(f"metric {name} 必须是数值或 None")
        normalized[name] = {"status": "DEFINED", "value": raw_value}
    return normalized


def _canonical_json_bytes(value: object) -> bytes:
    normalized = _normalize_json(value, field="evidence")
    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _content_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _read_regular_file(path: Path) -> tuple[bytes, os.stat_result]:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise EvidenceIntegrityError(f"evidence 文件无法安全打开: {path.name}") from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise EvidenceIntegrityError(f"evidence 对象必须是单链接普通文件: {path.name}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(fd)
        identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if identity_before != identity_after:
            raise EvidenceIntegrityError(f"evidence 文件读取期间发生变化: {path.name}")
        payload = b"".join(chunks)
        if len(payload) != after.st_size:
            raise EvidenceIntegrityError(f"evidence 文件大小校验失败: {path.name}")
        return payload, after
    finally:
        os.close(fd)


def _validated_root(root: Path) -> Path:
    requested = Path(root).expanduser().absolute()
    try:
        item_stat = requested.lstat()
    except OSError as exc:
        raise EvidenceIntegrityError("evidence 目录不存在") from exc
    if stat.S_ISLNK(item_stat.st_mode) or not stat.S_ISDIR(item_stat.st_mode):
        raise EvidenceIntegrityError("evidence root 必须是非 symlink 目录")
    return requested.resolve(strict=True)


def _inventory(root: Path) -> tuple[EvidenceArtifact, ...]:
    artifacts: list[EvidenceArtifact] = []
    for current_root, dir_names, file_names in os.walk(root, followlinks=False):
        current = Path(current_root)
        for directory_name in dir_names:
            candidate = current / directory_name
            if stat.S_ISLNK(candidate.lstat().st_mode):
                raise EvidenceIntegrityError("evidence 目录树禁止 symlink")
        for file_name in file_names:
            candidate = current / file_name
            relative = candidate.relative_to(root).as_posix()
            if relative == EVIDENCE_MANIFEST_NAME:
                continue
            payload, item_stat = _read_regular_file(candidate)
            artifacts.append(
                EvidenceArtifact(
                    relative_path=relative,
                    content_hash=hashlib.sha256(payload).hexdigest(),
                    size_bytes=item_stat.st_size,
                )
            )
    artifacts.sort(key=lambda item: item.relative_path)
    if not artifacts:
        raise EvidenceIntegrityError("evidence bundle 至少需要一个产物文件")
    return tuple(artifacts)


def _write_create_only(path: Path, payload: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags, 0o444)
    except OSError as exc:
        raise EvidenceIntegrityError("evidence manifest 已存在或不可安全创建") from exc
    try:
        view = memoryview(payload)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        os.close(fd)


def _replay_payload(manifest: Mapping[str, object]) -> dict[str, object]:
    return {
        "schema_version": manifest["schema_version"],
        "credibility": manifest["credibility"],
        "run_config": manifest["run_config"],
        "data_snapshot": manifest["data_snapshot"],
        "strategy": manifest["strategy"],
        "environment": manifest["environment"],
        "metrics": manifest["metrics"],
        "blockers": manifest["blockers"],
        "artifacts": manifest["artifacts"],
    }


def seal_evidence_bundle(
    root: Path,
    *,
    run_id: str,
    credibility: str,
    run_config: Mapping[str, object],
    data_snapshot: Mapping[str, object],
    strategy: Mapping[str, object],
    environment: Mapping[str, object],
    metrics: Mapping[str, object],
    blockers: Sequence[str] = (),
) -> SealedEvidenceBundle:
    """Seal every existing file in ``root`` into a create-only manifest."""
    bundle_root = _validated_root(root)
    if not isinstance(run_id, str) or not run_id.strip():
        raise EvidenceIntegrityError("run_id 必须是非空字符串")
    if not isinstance(credibility, str) or not credibility.strip():
        raise EvidenceIntegrityError("credibility 必须是非空字符串")
    normalized_blockers = sorted(set(blockers))
    if any(not isinstance(item, str) or not item for item in normalized_blockers):
        raise EvidenceIntegrityError("blockers 必须是非空字符串列表")

    artifacts = _inventory(bundle_root)
    manifest: dict[str, object] = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "credibility": credibility,
        "run_config": _normalize_json(run_config, field="run_config"),
        "data_snapshot": _normalize_json(data_snapshot, field="data_snapshot"),
        "strategy": _normalize_json(strategy, field="strategy"),
        "environment": _normalize_json(environment, field="environment"),
        "metrics": normalize_metric_mapping(metrics),
        "blockers": normalized_blockers,
        "artifacts": [item.to_dict() for item in artifacts],
    }
    _verify_optional_m1_quality_binding(
        bundle_root,
        artifacts=artifacts,
        manifest=manifest,
    )
    manifest["replay_hash"] = _content_hash(_replay_payload(manifest))
    manifest["manifest_hash"] = _content_hash(manifest)
    payload = (
        json.dumps(
            manifest,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    _write_create_only(bundle_root / EVIDENCE_MANIFEST_NAME, payload)
    return verify_evidence_bundle(bundle_root)


def _parse_artifacts(raw: object) -> tuple[EvidenceArtifact, ...]:
    if not isinstance(raw, list):
        raise EvidenceIntegrityError("artifacts 必须是列表")
    artifacts: list[EvidenceArtifact] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict) or set(item) != {
            "relative_path",
            "content_hash",
            "size_bytes",
        }:
            raise EvidenceIntegrityError("artifact 结构非法")
        relative = item["relative_path"]
        content_hash = item["content_hash"]
        size_bytes = item["size_bytes"]
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or relative in seen
        ):
            raise EvidenceIntegrityError("artifact 相对路径非法或重复")
        if (
            not isinstance(content_hash, str)
            or len(content_hash) != _HASH_LENGTH
            or any(char not in "0123456789abcdef" for char in content_hash)
        ):
            raise EvidenceIntegrityError("artifact content_hash 非法")
        if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
            raise EvidenceIntegrityError("artifact size_bytes 非法")
        seen.add(relative)
        artifacts.append(EvidenceArtifact(relative, content_hash, size_bytes))
    if [item.relative_path for item in artifacts] != sorted(seen):
        raise EvidenceIntegrityError("artifacts 必须按路径排序")
    return tuple(artifacts)


def _verify_optional_m1_quality_binding(
    root: Path,
    *,
    artifacts: tuple[EvidenceArtifact, ...],
    manifest: Mapping[str, object],
) -> None:
    run_config = manifest.get("run_config")
    if not isinstance(run_config, Mapping):
        raise EvidenceIntegrityError("evidence run_config 必须是 object")
    declared = run_config.get("data_quality")
    artifact_names = {item.relative_path for item in artifacts}
    report_name = "data_quality_report.json"
    if declared is None:
        if report_name in artifact_names:
            raise EvidenceIntegrityError("M1 quality report 存在但未与 run_config 绑定")
        return
    if not isinstance(declared, Mapping) or set(declared) != {
        "report_hash",
        "research_ready",
        "research_blockers",
    }:
        raise EvidenceIntegrityError("run_config.data_quality 字段集非法")
    if report_name not in artifact_names:
        raise EvidenceIntegrityError("run_config 声明 M1 quality report 但证据缺文件")
    payload, _ = _read_regular_file(root / report_name)
    try:
        raw_report = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
        report = m1_snapshot_quality_report_from_dict(raw_report)
    except EvidenceIntegrityError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, M1DataQualityError) as exc:
        raise EvidenceIntegrityError(f"M1 quality report 复验失败: {type(exc).__name__}") from None

    expected_declaration = {
        "report_hash": report.report_hash,
        "research_ready": report.research_ready,
        "research_blockers": list(report.research_blockers),
    }
    if dict(declared) != expected_declaration:
        raise EvidenceIntegrityError("M1 quality report 与 run_config 声明不一致")
    data_snapshot = manifest.get("data_snapshot")
    expected_snapshot = {
        "snapshot_id": report.snapshot_id,
        "manifest_hash": report.manifest_hash,
        "authorized_window": report.authorized_window.to_dict(),
    }
    if data_snapshot != expected_snapshot:
        raise EvidenceIntegrityError("M1 quality report 与 evidence data_snapshot 身份不一致")
    blockers = manifest.get("blockers")
    if not isinstance(blockers, list) or not set(report.research_blockers).issubset(blockers):
        raise EvidenceIntegrityError("M1 quality blockers 未完整进入 evidence blocker 集合")


def verify_evidence_bundle(root: Path) -> SealedEvidenceBundle:
    """Re-read all bytes and verify manifest, replay identity, and exact inventory."""
    bundle_root = _validated_root(root)
    manifest_path = bundle_root / EVIDENCE_MANIFEST_NAME
    payload, _ = _read_regular_file(manifest_path)
    try:
        manifest = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except EvidenceIntegrityError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvidenceIntegrityError("evidence manifest 不是有效严格 JSON") from exc
    expected_keys = {
        "schema_version",
        "run_id",
        "created_at",
        "credibility",
        "run_config",
        "data_snapshot",
        "strategy",
        "environment",
        "metrics",
        "blockers",
        "artifacts",
        "replay_hash",
        "manifest_hash",
    }
    if not isinstance(manifest, dict) or set(manifest) != expected_keys:
        raise EvidenceIntegrityError("evidence manifest 字段集非法")
    if manifest["schema_version"] != EVIDENCE_SCHEMA_VERSION:
        raise EvidenceIntegrityError("evidence schema_version 不受支持")
    artifacts = _parse_artifacts(manifest["artifacts"])
    actual_artifacts = _inventory(bundle_root)
    if artifacts != actual_artifacts:
        raise EvidenceIntegrityError("evidence 产物清单或文件内容已变化")
    _verify_optional_m1_quality_binding(
        bundle_root,
        artifacts=artifacts,
        manifest=manifest,
    )

    claimed_replay_hash = manifest["replay_hash"]
    claimed_manifest_hash = manifest["manifest_hash"]
    if claimed_replay_hash != _content_hash(_replay_payload(manifest)):
        raise EvidenceIntegrityError("evidence replay_hash 校验失败")
    body = dict(manifest)
    body.pop("manifest_hash")
    if claimed_manifest_hash != _content_hash(body):
        raise EvidenceIntegrityError("evidence manifest_hash 校验失败")
    if not isinstance(manifest["run_id"], str) or not manifest["run_id"]:
        raise EvidenceIntegrityError("evidence run_id 非法")
    return SealedEvidenceBundle(
        root=bundle_root,
        run_id=manifest["run_id"],
        replay_hash=str(claimed_replay_hash),
        manifest_hash=str(claimed_manifest_hash),
        artifacts=artifacts,
        manifest=manifest,
    )


def read_verified_evidence_artifact(
    bundle: SealedEvidenceBundle,
    relative_path: str,
) -> bytes:
    """Read one manifest-listed artifact and recheck its bytes at point of use."""
    if (
        not isinstance(relative_path, str)
        or not relative_path
        or Path(relative_path).is_absolute()
        or ".." in Path(relative_path).parts
    ):
        raise EvidenceIntegrityError("evidence artifact 相对路径非法")
    expected = next(
        (item for item in bundle.artifacts if item.relative_path == relative_path),
        None,
    )
    if expected is None:
        raise EvidenceIntegrityError(f"evidence manifest 不含产物: {relative_path}")
    payload, item_stat = _read_regular_file(bundle.root / relative_path)
    if item_stat.st_size != expected.size_bytes:
        raise EvidenceIntegrityError(f"evidence 产物大小已变化: {relative_path}")
    if hashlib.sha256(payload).hexdigest() != expected.content_hash:
        raise EvidenceIntegrityError(f"evidence 产物 hash 已变化: {relative_path}")
    return payload


def strategy_identity(strategy: object, *, registry_name: str) -> dict[str, object]:
    """Describe strategy source without pretending transitive dependencies are captured."""
    strategy_type = strategy if inspect.isclass(strategy) else type(strategy)
    module_name = getattr(strategy_type, "__module__", "")
    qualname = getattr(strategy_type, "__qualname__", "")
    source_hash: str | None = None
    module_hash: str | None = None
    try:
        source_hash = hashlib.sha256(inspect.getsource(strategy_type).encode("utf-8")).hexdigest()
    except (OSError, TypeError):
        pass
    try:
        module_path = Path(inspect.getfile(strategy_type)).resolve(strict=True)
        module_payload, _ = _read_regular_file(module_path)
        module_hash = hashlib.sha256(module_payload).hexdigest()
    except (OSError, TypeError, EvidenceIntegrityError):
        pass
    return {
        "registry_name": registry_name,
        "module": module_name,
        "qualname": qualname,
        "source_hash": source_hash,
        "module_hash": module_hash,
        "transitive_dependency_capture": "NOT_IMPLEMENTED",
    }


def runtime_environment_identity() -> dict[str, object]:
    """Return stable package/runtime facts relevant to replay diagnostics."""
    packages: dict[str, str | None] = {}
    for package in ("numpy", "pandas", "pyqlib", "optuna", "plotly"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": packages,
    }
