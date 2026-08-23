"""Build a wheel and independently reconstruct one evidence bundle in a clean venv.

This proves that the sealed accounting/result evidence is consumable from an installed
distribution with a frozen dependency lock.  It deliberately does not claim to rerun the
strategy against market data; that stronger M3 gate remains a separate prerequisite.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from src.data_access.fs_safety import (
    UnsafeFilesystemBoundary,
    assert_trusted_creation_boundary,
    assert_trusted_directory_ancestors,
)
from src.evaluation.evidence import EvidenceIntegrityError, verify_evidence_bundle
from src.evaluation.reconstruction import reconstruct_backtest_evidence
from src.strategy_factory.artifact import StrategyArtifactError, strategy_artifact_from_dict
from src.utils.redaction import redact_secrets

from .contracts import (
    CleanReplayReport,
    ProductizationContractError,
    clean_replay_report_from_dict,
    content_hash,
)

_REPORT_NAME = "clean_replay_report.json"
_FILES = MappingProxyType(
    {
        "wheel": "package.whl",
        "dependency_lock": "dependency-lock.txt",
        "source_archive": "source.tar.gz",
        "install_log": "install.log",
        "replay_log": "replay.log",
    }
)
_EXPECTED_FILES = frozenset((*_FILES.values(), _REPORT_NAME))
_PYTHON_SPEC_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,2}$")
_BUILD_ROOT_FILES = ("pyproject.toml", "README.md", "MANIFEST.in")
_BUILD_PACKAGE_DIRECTORIES = ("src", "cli")


class CleanReplayError(RuntimeError):
    """A clean build, install, reconstruction, or atomic publication failed."""


@dataclass(frozen=True, slots=True)
class CleanReplayArtifacts:
    root: Path
    report: CleanReplayReport

    @property
    def artifacts(self) -> Mapping[str, Path]:
        return MappingProxyType({label: self.root / relative for label, relative in _FILES.items()})

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.clean-replay-artifacts.v1",
            "root": str(self.root),
            "report": self.report.to_dict(),
            "scope": "WHEEL_INSTALL_AND_EVIDENCE_RECONSTRUCTION",
            "strategy_reexecution": "NOT_PERFORMED",
        }


def run_clean_evidence_replay(
    *,
    source_root: str | Path,
    evidence_bundle: str | Path,
    strategy_artifact: str | Path,
    output_dir: str | Path,
    python_spec: str = "3.11",
) -> CleanReplayArtifacts:
    """Run the fixed public clean-reconstruction pipeline and publish it atomically."""
    return _run_clean_evidence_replay(
        source_root=source_root,
        evidence_bundle=evidence_bundle,
        strategy_artifact=strategy_artifact,
        output_dir=output_dir,
        python_spec=python_spec,
        uv_executable=None,
    )


def _run_clean_evidence_replay(
    *,
    source_root: str | Path,
    evidence_bundle: str | Path,
    strategy_artifact: str | Path,
    output_dir: str | Path,
    python_spec: str,
    uv_executable: str | None,
) -> CleanReplayArtifacts:
    if not isinstance(python_spec, str) or _PYTHON_SPEC_RE.fullmatch(python_spec) is None:
        raise CleanReplayError("python_spec 必须是明确的主次版本，例如 3.11")
    source = _source_root(source_root)
    lock_path = source / "uv.lock"
    for required in (*(source / name for name in _BUILD_ROOT_FILES), lock_path):
        if not required.is_file() or required.is_symlink():
            raise CleanReplayError(f"clean replay 缺少普通构建输入: {required.name}")
    for required in (source / name for name in _BUILD_PACKAGE_DIRECTORIES):
        try:
            required_stat = required.lstat()
        except OSError as exc:
            raise CleanReplayError(f"clean replay 缺少构建输入目录: {required.name}") from exc
        if not stat.S_ISDIR(required_stat.st_mode) or stat.S_ISLNK(required_stat.st_mode):
            raise CleanReplayError(f"clean replay 构建输入目录非法: {required.name}")
    try:
        bundle = verify_evidence_bundle(Path(evidence_bundle))
        baseline = reconstruct_backtest_evidence(bundle.root).to_dict()
    except EvidenceIntegrityError as exc:
        raise CleanReplayError(f"evidence bundle 不可重建: {exc}") from None
    artifact = _load_strategy_artifact(strategy_artifact)
    strategy_identity = bundle.manifest.get("strategy")
    if (
        not isinstance(strategy_identity, Mapping)
        or strategy_identity.get("artifact_hash") != artifact.artifact_hash
    ):
        raise CleanReplayError("evidence bundle 未精确绑定当前 StrategyArtifact")
    output = _prepare_output_path(output_dir)
    uv = uv_executable or shutil.which("uv")
    if not uv:
        raise CleanReplayError("未找到 uv；无法建立 frozen clean environment")

    parent = output.parent
    workspace = Path(tempfile.mkdtemp(prefix=".m9-clean-work.", dir=parent))
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging.", dir=parent))
    os.chmod(workspace, 0o700)
    os.chmod(staging, 0o700)
    published = False
    try:
        dist = workspace / "dist"
        dist.mkdir(mode=0o700)
        build_source = _prepare_isolated_build_source(source, workspace)
        base_environment = _clean_environment(workspace)
        steps: list[dict[str, object]] = []
        build = _execute(
            [uv, "build", "--wheel", "--sdist", "--out-dir", str(dist)],
            cwd=build_source,
            environment=base_environment,
            stage="build",
            timeout_seconds=900,
        )
        steps.append(_step_record("build", build))
        wheels = tuple(dist.glob("*.whl"))
        archives = tuple(dist.glob("*.tar.gz"))
        if len(wheels) != 1 or len(archives) != 1:
            raise CleanReplayError("uv build 必须精确产生一个 wheel 和一个 source archive")
        wheel, source_archive = wheels[0], archives[0]

        environment_project = workspace / "environment-project"
        environment_project.mkdir(mode=0o700)
        for name in ("pyproject.toml", "README.md", "uv.lock"):
            shutil.copyfile(source / name, environment_project / name)
        virtual_environment = workspace / "venv"
        venv = _execute(
            [uv, "venv", str(virtual_environment), "--python", python_spec],
            cwd=workspace,
            environment=base_environment,
            stage="venv",
            timeout_seconds=300,
        )
        steps.append(_step_record("venv", venv))
        python = virtual_environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        sync_environment = dict(base_environment)
        sync_environment["VIRTUAL_ENV"] = str(virtual_environment)
        sync = _execute(
            [uv, "sync", "--active", "--frozen", "--no-install-project", "--no-dev"],
            cwd=environment_project,
            environment=sync_environment,
            stage="dependency-sync",
            timeout_seconds=1800,
        )
        steps.append(_step_record("dependency-sync", sync))
        install = _execute(
            [uv, "pip", "install", "--python", str(python), "--no-deps", str(wheel)],
            cwd=workspace,
            environment=base_environment,
            stage="wheel-install",
            timeout_seconds=600,
        )
        steps.append(_step_record("wheel-install", install))

        probe = _execute(
            [python, "-B", "-c", _PROBE_SCRIPT],
            cwd=workspace,
            environment=base_environment,
            stage="environment-probe",
            timeout_seconds=120,
        )
        steps.append(_step_record("environment-probe", probe))
        probe_payload = _strict_json_object(probe.stdout, "environment probe")
        if set(probe_payload) != {
            "implementation",
            "python_version",
            "platform_tag",
            "quant_factory_version",
        }:
            raise CleanReplayError("clean environment probe 字段集非法")

        replay_environment = dict(base_environment)
        replay_environment["QUANT_FACTORY_HOME"] = str(workspace / "runtime-home")
        replay = _execute(
            [python, "-B", "-m", "cli.evidence", "reconstruct", str(bundle.root)],
            cwd=workspace,
            environment=replay_environment,
            stage="evidence-reconstruction",
            timeout_seconds=900,
        )
        clean_result = _strict_json_object(replay.stdout, "clean reconstruction")
        deterministic_match = clean_result == baseline

        wheel_hash = _hash_file(wheel, "wheel")
        lock_hash = _hash_file(lock_path, "dependency lock")
        source_hash = _hash_file(source_archive, "source archive")
        install_commands = {
            "schema_version": "quantfactory.clean-install-commands.v1",
            "commands": [
                ["uv", "build", "--wheel", "--sdist", "--out-dir", "$DIST"],
                ["uv", "venv", "$VENV", "--python", python_spec],
                [
                    "uv",
                    "sync",
                    "--active",
                    "--frozen",
                    "--no-install-project",
                    "--no-dev",
                ],
                ["uv", "pip", "install", "--python", "$PYTHON", "--no-deps", "$WHEEL"],
            ],
        }
        replay_command = {
            "schema_version": "quantfactory.clean-replay-command.v1",
            "command": [
                "$PYTHON",
                "-B",
                "-m",
                "cli.evidence",
                "reconstruct",
                "$EVIDENCE_BUNDLE",
            ],
            "scope": "EVIDENCE_RECONSTRUCTION_ONLY",
        }
        install_log = {
            "schema_version": "quantfactory.clean-install-log.v1",
            "scope": "NEW_VIRTUALENV_NO_SYSTEM_SITE_PACKAGES",
            "source": "CURRENT_SOURCE_ARCHIVE_AND_WHEEL",
            "dependency_resolution": "UV_FROZEN_LOCK_NO_PROJECT_INSTALL",
            "steps": steps,
            "wheel_hash": wheel_hash,
            "dependency_lock_hash": lock_hash,
            "source_archive_hash": source_hash,
            "python": probe_payload,
        }
        replay_log = {
            "schema_version": "quantfactory.clean-replay-log.v1",
            "scope": "EVIDENCE_RECONSTRUCTION_ONLY",
            "strategy_reexecution": "NOT_PERFORMED",
            "deterministic_result_match": deterministic_match,
            "baseline": baseline,
            "clean_result": clean_result,
            "stdout_sha256": hashlib.sha256(replay.stdout.encode("utf-8")).hexdigest(),
            "stderr_sha256": hashlib.sha256(replay.stderr.encode("utf-8")).hexdigest(),
        }
        install_log_bytes = _canonical_json_bytes(install_log)
        replay_log_bytes = _canonical_json_bytes(replay_log)
        report = CleanReplayReport.create(
            wheel_hash=wheel_hash,
            dependency_lock_hash=lock_hash,
            source_archive_hash=source_hash,
            python_implementation=_required_probe_text(probe_payload, "implementation"),
            python_version=_required_probe_text(probe_payload, "python_version"),
            platform_tag=_required_probe_text(probe_payload, "platform_tag"),
            evidence_manifest_hash=bundle.manifest_hash,
            evidence_replay_hash=bundle.replay_hash,
            reconstruction_hash=_required_hash(clean_result, "reconstruction_hash"),
            strategy_artifact_hash=artifact.artifact_hash,
            install_command_hash=content_hash(install_commands),
            replay_command_hash=content_hash(replay_command),
            install_log_hash=hashlib.sha256(install_log_bytes).hexdigest(),
            replay_log_hash=hashlib.sha256(replay_log_bytes).hexdigest(),
            install_exit_code=install.returncode,
            replay_exit_code=replay.returncode,
            deterministic_result_match=deterministic_match,
        )
        _copy_file(wheel, staging / _FILES["wheel"])
        _copy_file(lock_path, staging / _FILES["dependency_lock"])
        _copy_file(source_archive, staging / _FILES["source_archive"])
        _write_create_only(staging / _FILES["install_log"], install_log_bytes)
        _write_create_only(staging / _FILES["replay_log"], replay_log_bytes)
        _write_create_only(staging / _REPORT_NAME, _canonical_json_bytes(report.to_dict()))
        _fsync_tree(staging)
        if os.path.lexists(output):
            raise CleanReplayError("clean replay output 已存在，不得覆盖")
        os.rename(staging, output)
        identity = _directory_identity(output)
        try:
            _make_tree_read_only(output)
            verified = verify_clean_replay_artifacts(output)
            _fsync_directory(parent)
        except BaseException:
            _remove_tree_if_same(output, identity)
            _fsync_directory(parent)
            raise
        published = True
        return verified
    finally:
        _remove_private_tree(workspace)
        if not published and os.path.lexists(staging):
            _remove_private_tree(staging)


def verify_clean_replay_artifacts(root: str | Path) -> CleanReplayArtifacts:
    directory = Path(root).expanduser().absolute()
    try:
        item_stat = directory.lstat()
    except OSError as exc:
        raise CleanReplayError("clean replay output 不存在") from exc
    if (
        not stat.S_ISDIR(item_stat.st_mode)
        or stat.S_ISLNK(item_stat.st_mode)
        or item_stat.st_uid != os.geteuid()
        or item_stat.st_mode & 0o077
    ):
        raise CleanReplayError("clean replay output 必须是当前用户私有的非 symlink 目录")
    resolved = directory.resolve(strict=True)
    entries = {item.name for item in resolved.iterdir()}
    if entries != _EXPECTED_FILES or any(item.is_symlink() for item in resolved.iterdir()):
        raise CleanReplayError("clean replay output 文件集非法")
    report_payload = _strict_json_object(
        _read_regular_bytes(resolved / _REPORT_NAME, "clean replay report").decode("utf-8"),
        "clean replay report",
    )
    try:
        report = clean_replay_report_from_dict(report_payload)
    except ProductizationContractError as exc:
        raise CleanReplayError(f"clean replay report 无效: {exc}") from None
    expected_hashes = {
        "wheel": report.wheel_hash,
        "dependency_lock": report.dependency_lock_hash,
        "source_archive": report.source_archive_hash,
        "install_log": report.install_log_hash,
        "replay_log": report.replay_log_hash,
    }
    for label, expected in expected_hashes.items():
        actual = hashlib.sha256(
            _read_regular_bytes(resolved / _FILES[label], f"clean replay {label}")
        ).hexdigest()
        if actual != expected:
            raise CleanReplayError(f"clean replay {label} hash 不一致")
    return CleanReplayArtifacts(root=resolved, report=report)


def _source_root(value: str | Path) -> Path:
    requested = Path(value).expanduser().absolute()
    try:
        item_stat = requested.lstat()
    except OSError as exc:
        raise CleanReplayError("source_root 不存在") from exc
    if stat.S_ISLNK(item_stat.st_mode) or not stat.S_ISDIR(item_stat.st_mode):
        raise CleanReplayError("source_root 必须是非 symlink 目录")
    return requested.resolve(strict=True)


def _prepare_isolated_build_source(source: Path, workspace: Path) -> Path:
    """Copy only declared distribution inputs so build backends cannot dirty the repository."""
    target = workspace / "source"
    target.mkdir(mode=0o700)
    for name in _BUILD_ROOT_FILES:
        _copy_file(source / name, target / name)
    for name in _BUILD_PACKAGE_DIRECTORIES:
        _copy_build_tree(source / name, target / name)
    return target


def _copy_build_tree(source: Path, target: Path) -> None:
    try:
        root_stat = source.lstat()
    except OSError as exc:
        raise CleanReplayError(f"构建输入目录不可读取: {source.name}") from exc
    if not stat.S_ISDIR(root_stat.st_mode) or stat.S_ISLNK(root_stat.st_mode):
        raise CleanReplayError(f"构建输入必须是非 symlink 目录: {source.name}")
    target.mkdir(mode=0o700)
    try:
        children = sorted(source.iterdir(), key=lambda item: item.name)
    except OSError as exc:
        raise CleanReplayError(f"构建输入目录不可枚举: {source.name}") from exc
    for child in children:
        try:
            child_stat = child.lstat()
        except OSError as exc:
            raise CleanReplayError(f"构建输入不可检查: {child.name}") from exc
        destination = target / child.name
        if stat.S_ISLNK(child_stat.st_mode):
            raise CleanReplayError(f"构建输入禁止 symlink: {child.name}")
        if stat.S_ISDIR(child_stat.st_mode):
            _copy_build_tree(child, destination)
        elif stat.S_ISREG(child_stat.st_mode):
            _copy_file(child, destination)
        else:
            raise CleanReplayError(f"构建输入只允许普通文件和目录: {child.name}")


def _prepare_output_path(value: str | Path) -> Path:
    requested = Path(value).expanduser().absolute()
    if not requested.name or requested.name in {".", ".."}:
        raise CleanReplayError("output_dir 非法")
    try:
        assert_trusted_creation_boundary(
            requested.parent,
            label="clean replay output creation boundary",
        )
    except UnsafeFilesystemBoundary as exc:
        raise CleanReplayError(str(exc)) from None
    if os.path.lexists(requested):
        raise CleanReplayError("clean replay output 已存在，不得覆盖")
    requested.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    parent = requested.parent.resolve(strict=True)
    try:
        assert_trusted_directory_ancestors(parent, label="clean replay output")
    except UnsafeFilesystemBoundary as exc:
        raise CleanReplayError(str(exc)) from None
    if parent.stat(follow_symlinks=False).st_uid != os.geteuid():
        raise CleanReplayError("clean replay output parent 必须由当前用户持有")
    return parent / requested.name


def _clean_environment(workspace: Path) -> dict[str, str]:
    environment: dict[str, str] = {}
    for name in ("PATH", "HOME", "LANG", "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR"):
        value = os.environ.get(name)
        if value:
            environment[name] = value
    environment.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "UV_CACHE_DIR": str(workspace / "uv-cache"),
        }
    )
    return environment


def _execute(
    command: Sequence[str | Path],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    stage: str,
    timeout_seconds: int,
) -> subprocess.CompletedProcess[str]:
    normalized = [str(item) for item in command]
    try:
        result = subprocess.run(
            normalized,
            cwd=cwd,
            env=dict(environment),
            text=True,
            capture_output=True,
            check=False,
            timeout=timeout_seconds,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CleanReplayError(f"{stage} 无法完成: {redact_secrets(exc)}") from None
    if result.returncode != 0:
        diagnostic = redact_secrets(result.stderr or result.stdout).strip()
        if len(diagnostic) > 4_000:
            diagnostic = diagnostic[-4_000:]
        raise CleanReplayError(f"{stage} 失败(exit={result.returncode}): {diagnostic}")
    return result


def _step_record(stage: str, result: subprocess.CompletedProcess[str]) -> dict[str, object]:
    return {
        "stage": stage,
        "exit_code": result.returncode,
        "stdout_sha256": hashlib.sha256(result.stdout.encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(result.stderr.encode("utf-8")).hexdigest(),
    }


def _load_strategy_artifact(path: str | Path):
    payload = _strict_json_object(
        _read_regular_bytes(Path(path), "strategy artifact").decode("utf-8"),
        "strategy artifact",
    )
    try:
        return strategy_artifact_from_dict(payload)
    except StrategyArtifactError as exc:
        raise CleanReplayError(f"StrategyArtifact 无效: {exc}") from None


def _strict_json_object(payload: str, label: str) -> dict[str, Any]:
    def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in items:
            if key in result:
                raise CleanReplayError(f"{label} 含重复 JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise CleanReplayError(f"{label} 禁止非有限 JSON 数: {value}")

    try:
        value = json.loads(payload, object_pairs_hook=pairs, parse_constant=reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CleanReplayError(f"{label} 不是严格 JSON object") from exc
    if not isinstance(value, dict):
        raise CleanReplayError(f"{label} 必须是 JSON object")
    return value


def _required_probe_text(payload: Mapping[str, object], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise CleanReplayError(f"environment probe.{field} 无效")
    return value.strip()


def _required_hash(payload: Mapping[str, object], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise CleanReplayError(f"clean reconstruction.{field} 无效")
    return value


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _read_regular_bytes(path: Path, label: str) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise CleanReplayError(f"{label} 无法安全读取") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise CleanReplayError(f"{label} 必须是单链接普通文件")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
        identity_before = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        identity_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        payload = b"".join(chunks)
        if identity_before != identity_after or len(payload) != after.st_size:
            raise CleanReplayError(f"{label} 读取期间发生变化")
        return payload
    finally:
        os.close(descriptor)


def _hash_file(path: Path, label: str) -> str:
    return hashlib.sha256(_read_regular_bytes(path, label)).hexdigest()


def _copy_file(source: Path, target: Path) -> None:
    _write_create_only(target, _read_regular_bytes(source, source.name))


def _write_create_only(path: Path, payload: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as exc:
        raise CleanReplayError(f"clean replay 文件不可安全创建: {path.name}") from exc
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_tree(root: Path) -> None:
    for path in sorted(root.iterdir(), key=lambda item: item.name):
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    _fsync_directory(root)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _make_tree_read_only(root: Path) -> None:
    for path in root.iterdir():
        os.chmod(path, 0o400, follow_symlinks=False)
    os.chmod(root, 0o500, follow_symlinks=False)


def _directory_identity(path: Path) -> tuple[int, int]:
    item_stat = path.stat(follow_symlinks=False)
    if not stat.S_ISDIR(item_stat.st_mode):
        raise CleanReplayError("published clean replay 不是目录")
    return item_stat.st_dev, item_stat.st_ino


def _remove_tree_if_same(path: Path, identity: tuple[int, int]) -> None:
    try:
        if _directory_identity(path) != identity:
            raise CleanReplayError("clean replay rollback 目标身份变化")
    except FileNotFoundError:
        return
    os.chmod(path, 0o700, follow_symlinks=False)
    for child in path.iterdir():
        os.chmod(child, 0o600, follow_symlinks=False)
    shutil.rmtree(path)


def _remove_private_tree(path: Path) -> None:
    if not os.path.lexists(path):
        return
    item_stat = path.lstat()
    if not stat.S_ISDIR(item_stat.st_mode) or stat.S_ISLNK(item_stat.st_mode):
        raise CleanReplayError("cleanup 目标不是预期私有目录")
    shutil.rmtree(path)


_PROBE_SCRIPT = (
    "import importlib.metadata,json,platform,sys,sysconfig;"
    "print(json.dumps({'implementation':platform.python_implementation(),"
    "'python_version':platform.python_version(),'platform_tag':sysconfig.get_platform(),"
    "'quant_factory_version':importlib.metadata.version('quant-factory')},"
    "sort_keys=True,separators=(',',':')))"
)


__all__ = [
    "CleanReplayArtifacts",
    "CleanReplayError",
    "run_clean_evidence_replay",
    "verify_clean_replay_artifacts",
]
