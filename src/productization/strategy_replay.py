"""Re-execute a frozen StrategyArtifact from an installed wheel in a clean venv."""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from src.backtest.costs import CostConfig
from src.evaluation.evidence import (
    EvidenceIntegrityError,
    read_verified_evidence_artifact,
    verify_evidence_bundle,
)
from src.evaluation.execution_recipe import (
    EXECUTION_RECIPE_NAME,
    REPLAY_BENCHMARK_DIRECTORY,
    REPLAY_BENCHMARK_OWNER_APPROVAL_NAME,
    REPLAY_INPUTS_DIRECTORY,
    REPLAY_PROTOCOL_NAME,
    REPLAY_STRATEGY_ARTIFACT_NAME,
    REPLAY_UNIVERSE_NAME,
    BacktestExecutionRecipe,
    ExecutionRecipeError,
    execution_recipe_from_dict,
)
from src.evaluation.reconstruction import (
    EvidenceReconstructionError,
    reconstruct_backtest_evidence,
)
from src.strategy_factory.artifact import StrategyArtifactError, strategy_artifact_from_dict

from .clean_replay import (
    _PROBE_SCRIPT,
    CleanReplayError,
    _canonical_json_bytes,
    _clean_environment,
    _copy_file,
    _directory_identity,
    _execute,
    _fsync_directory,
    _fsync_tree,
    _hash_file,
    _make_tree_read_only,
    _prepare_isolated_build_source,
    _prepare_output_path,
    _read_regular_bytes,
    _remove_private_tree,
    _remove_tree_if_same,
    _required_probe_text,
    _source_root,
    _step_record,
    _strict_json_object,
    _write_create_only,
)
from .contracts import (
    CleanStrategyReplayReport,
    ProductizationContractError,
    clean_strategy_replay_report_from_dict,
    content_hash,
)
from .export_package import _scan_tar_archive, _scan_zip_archive

_REPORT_NAME = "clean_strategy_replay_report.json"
_FILES = MappingProxyType(
    {
        "wheel": "package.whl",
        "dependency_lock": "dependency-lock.txt",
        "source_archive": "source.tar.gz",
        "install_log": "install.log",
        "execution_log": "execution.log",
        "original_reconstruction": "original_reconstruction.json",
        "replayed_reconstruction": "replayed_reconstruction.json",
    }
)
_EXPECTED_FILES = frozenset((*_FILES.values(), _REPORT_NAME))
_PYTHON_SPEC_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,2}$")
_BUILD_ROOT_FILES = ("pyproject.toml", "README.md", "MANIFEST.in")
_BUILD_PACKAGE_DIRECTORIES = ("src", "cli")


class CleanStrategyReplayError(RuntimeError):
    """The clean install or full strategy execution could not be proved."""


@dataclass(frozen=True, slots=True)
class CleanStrategyReplayArtifacts:
    root: Path
    report: CleanStrategyReplayReport

    @property
    def artifacts(self) -> Mapping[str, Path]:
        return MappingProxyType({label: self.root / name for label, name in _FILES.items()})

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": "quantfactory.clean-strategy-replay-artifacts.v1",
            "root": str(self.root),
            "report": self.report.to_dict(),
            "scope": "FULL_STRATEGY_REEXECUTION",
            "strategy_reexecution": "PERFORMED",
        }


def run_clean_strategy_replay(
    *,
    source_root: str | Path,
    evidence_bundle: str | Path,
    snapshot_store: str | Path,
    data_audit_ledger: str | Path,
    output_dir: str | Path,
    python_spec: str = "3.11",
) -> CleanStrategyReplayArtifacts:
    """Build, install, execute, compare, and atomically publish one replay proof."""
    return _run_clean_strategy_replay(
        source_root=source_root,
        evidence_bundle=evidence_bundle,
        snapshot_store=snapshot_store,
        data_audit_ledger=data_audit_ledger,
        output_dir=output_dir,
        python_spec=python_spec,
        uv_executable=None,
    )


def _run_clean_strategy_replay(
    *,
    source_root: str | Path,
    evidence_bundle: str | Path,
    snapshot_store: str | Path,
    data_audit_ledger: str | Path,
    output_dir: str | Path,
    python_spec: str,
    uv_executable: str | None,
) -> CleanStrategyReplayArtifacts:
    if not isinstance(python_spec, str) or _PYTHON_SPEC_RE.fullmatch(python_spec) is None:
        raise CleanStrategyReplayError("python_spec 必须是明确的主次版本，例如 3.11")
    requested_python = tuple(int(part) for part in python_spec.split("."))
    runtime_python = tuple(sys.version_info[: len(requested_python)])
    if requested_python != runtime_python:
        raise CleanStrategyReplayError("python_spec 必须与启动 clean replay 的已验证解释器版本一致")
    try:
        source = _source_root(source_root)
        lock_path = source / "uv.lock"
        for required in (*(source / name for name in _BUILD_ROOT_FILES), lock_path):
            if not required.is_file() or required.is_symlink():
                raise CleanStrategyReplayError(
                    f"clean strategy replay 缺少普通源文件: {required.name}"
                )
        for required in (source / name for name in _BUILD_PACKAGE_DIRECTORIES):
            item = required.lstat()
            if not stat.S_ISDIR(item.st_mode) or stat.S_ISLNK(item.st_mode):
                raise CleanStrategyReplayError(
                    f"clean strategy replay 缺少普通源目录: {required.name}"
                )
        store, audit = _external_data_inputs(snapshot_store, data_audit_ledger)
        bundle = verify_evidence_bundle(Path(evidence_bundle))
        original = reconstruct_backtest_evidence(bundle.root).to_dict()
        recipe, artifact_payloads = _load_recipe_inputs(bundle)
        _verify_recipe_binding(bundle.manifest, recipe, artifact_payloads, bundle)
    except (
        CleanReplayError,
        CleanStrategyReplayError,
        EvidenceIntegrityError,
        EvidenceReconstructionError,
        ExecutionRecipeError,
        StrategyArtifactError,
        TypeError,
        ValueError,
    ) as exc:
        raise CleanStrategyReplayError(f"clean strategy replay 输入不可执行: {exc}") from None
    try:
        output = _prepare_output_path(output_dir)
    except CleanReplayError as exc:
        raise CleanStrategyReplayError(str(exc)) from None
    uv = uv_executable or shutil.which("uv")
    if not uv:
        raise CleanStrategyReplayError("未找到 uv；无法建立 frozen clean environment")

    parent = output.parent
    uv_cache = _prepare_uv_cache(parent)
    # The execution workspace need not share a filesystem with the atomic
    # publication target.  Keeping the clean venv in the OS private temp area
    # also prevents a home-directory Seatbelt deny from blocking its Python
    # launcher; only the staging directory must remain beside ``output``.
    workspace = Path(tempfile.mkdtemp(prefix="m9-strategy-work.")).resolve()
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging.", dir=parent))
    os.chmod(workspace, 0o700)
    os.chmod(staging, 0o700)
    published = False
    try:
        dist = workspace / "dist"
        dist.mkdir(mode=0o700)
        build_source = _prepare_isolated_build_source(source, workspace)
        environment = _clean_environment(workspace)
        environment["UV_CACHE_DIR"] = str(uv_cache)
        install_steps: list[dict[str, object]] = []
        build = _execute(
            [uv, "build", "--wheel", "--sdist", "--out-dir", str(dist)],
            cwd=build_source,
            environment=environment,
            stage="build",
            timeout_seconds=900,
        )
        install_steps.append(_step_record("build", build))
        wheels = tuple(dist.glob("*.whl"))
        archives = tuple(dist.glob("*.tar.gz"))
        if len(wheels) != 1 or len(archives) != 1:
            raise CleanStrategyReplayError("uv build 必须精确产生一个 wheel 和一个 sdist")
        wheel, source_archive = wheels[0], archives[0]
        _scan_zip_archive(wheel, label="clean strategy wheel")
        _scan_tar_archive(source_archive, label="clean strategy sdist")

        environment_project = workspace / "environment-project"
        environment_project.mkdir(mode=0o700)
        for name in ("pyproject.toml", "README.md", "uv.lock"):
            _copy_file(source / name, environment_project / name)
        venv = workspace / "venv"
        created = _execute(
            [uv, "venv", str(venv), "--python", sys.executable],
            cwd=workspace,
            environment=environment,
            stage="venv",
            timeout_seconds=300,
        )
        install_steps.append(_step_record("venv", created))
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        sync_environment = dict(environment)
        sync_environment["VIRTUAL_ENV"] = str(venv)
        synced = _execute_with_retries(
            [uv, "sync", "--active", "--frozen", "--no-install-project", "--no-dev"],
            cwd=environment_project,
            environment=sync_environment,
            stage="dependency-sync",
            timeout_seconds=1800,
            attempts=3,
        )
        install_steps.append(_step_record("dependency-sync", synced))
        installed = _execute(
            [uv, "pip", "install", "--python", str(python), "--no-deps", str(wheel)],
            cwd=workspace,
            environment=environment,
            stage="wheel-install",
            timeout_seconds=600,
        )
        install_steps.append(_step_record("wheel-install", installed))
        probe = _execute(
            [python, "-B", "-c", _PROBE_SCRIPT],
            cwd=workspace,
            environment=environment,
            stage="environment-probe",
            timeout_seconds=120,
        )
        install_steps.append(_step_record("environment-probe", probe))
        probe_payload = _strict_json_object(probe.stdout, "environment probe")

        replay_inputs = workspace / "replay-inputs"
        replay_inputs.mkdir(mode=0o700)
        input_paths = _materialize_recipe_inputs(
            bundle,
            recipe,
            replay_inputs,
            artifact_payloads,
        )
        runtime_home = workspace / "runtime-home"
        runtime_home.mkdir(mode=0o700)
        execution_environment = dict(environment)
        execution_environment["QUANT_FACTORY_HOME"] = str(runtime_home)
        command = _backtest_command(
            python,
            recipe,
            input_paths=input_paths,
            snapshot_store=store,
            audit_ledger=audit,
        )
        executed = _execute(
            command,
            cwd=workspace,
            environment=execution_environment,
            stage="strategy-execution",
            timeout_seconds=3600,
        )
        evidence_paths = tuple(
            (runtime_home / "reports" / "backtest").rglob("evidence_manifest.json")
        )
        if len(evidence_paths) != 1:
            raise CleanStrategyReplayError("完整策略重执行必须精确产生一个 evidence bundle")
        replayed_root = evidence_paths[0].parent
        replayed_bundle = verify_evidence_bundle(replayed_root)
        replayed_recipe, replayed_artifact_inputs = _load_recipe_inputs(replayed_bundle)
        _verify_recipe_binding(
            replayed_bundle.manifest,
            replayed_recipe,
            replayed_artifact_inputs,
            replayed_bundle,
        )
        if replayed_recipe.recipe_hash != recipe.recipe_hash:
            raise CleanStrategyReplayError("重执行 execution recipe 身份变化")

        original_reconstruction = _execute(
            [python, "-B", "-m", "cli.evidence", "reconstruct", str(bundle.root)],
            cwd=workspace,
            environment=execution_environment,
            stage="original-evidence-reconstruction",
            timeout_seconds=900,
        )
        replayed_reconstruction = _execute(
            [python, "-B", "-m", "cli.evidence", "reconstruct", str(replayed_root)],
            cwd=workspace,
            environment=execution_environment,
            stage="replayed-evidence-reconstruction",
            timeout_seconds=900,
        )
        clean_original = _strict_json_object(
            original_reconstruction.stdout,
            "original clean reconstruction",
        )
        clean_replayed = _strict_json_object(
            replayed_reconstruction.stdout,
            "replayed clean reconstruction",
        )
        if clean_original != original:
            raise CleanStrategyReplayError("安装态对原始 evidence 的重建结果不一致")
        original_fingerprint = _result_fingerprint(clean_original)
        replayed_fingerprint = _result_fingerprint(clean_replayed)
        deterministic_match = original_fingerprint == replayed_fingerprint

        install_log = {
            "schema_version": "quantfactory.clean-strategy-install-log.v1",
            "scope": "NEW_VIRTUALENV_NO_SYSTEM_SITE_PACKAGES",
            "dependency_resolution": "UV_FROZEN_LOCK_NO_PROJECT_INSTALL",
            "dependency_cache": "PRIVATE_UV_CONTENT_ADDRESSED_CACHE",
            "steps": install_steps,
        }
        execution_log = {
            "schema_version": "quantfactory.clean-strategy-execution-log.v1",
            "scope": "FULL_STRATEGY_REEXECUTION",
            "strategy_reexecution": "PERFORMED",
            "execution_step": _step_record("strategy-execution", executed),
            "execution_recipe_hash": recipe.recipe_hash,
            "strategy_artifact_hash": recipe.strategy_artifact_hash,
            "data_snapshot_manifest_hash": recipe.data_snapshot["manifest_hash"],
            "original_evidence_manifest_hash": bundle.manifest_hash,
            "replayed_evidence_manifest_hash": replayed_bundle.manifest_hash,
            "original_result_fingerprint_hash": original_fingerprint,
            "replayed_result_fingerprint_hash": replayed_fingerprint,
            "deterministic_result_match": deterministic_match,
        }
        install_bytes = _canonical_json_bytes(install_log)
        execution_bytes = _canonical_json_bytes(execution_log)
        report = CleanStrategyReplayReport.create(
            wheel_hash=_hash_file(wheel, "wheel"),
            dependency_lock_hash=_hash_file(lock_path, "dependency lock"),
            source_archive_hash=_hash_file(source_archive, "source archive"),
            python_implementation=_required_probe_text(probe_payload, "implementation"),
            python_version=_required_probe_text(probe_payload, "python_version"),
            platform_tag=_required_probe_text(probe_payload, "platform_tag"),
            original_evidence_manifest_hash=bundle.manifest_hash,
            original_evidence_replay_hash=bundle.replay_hash,
            replayed_evidence_manifest_hash=replayed_bundle.manifest_hash,
            replayed_evidence_replay_hash=replayed_bundle.replay_hash,
            execution_recipe_hash=recipe.recipe_hash,
            strategy_artifact_hash=recipe.strategy_artifact_hash,
            data_snapshot_manifest_hash=str(recipe.data_snapshot["manifest_hash"]),
            original_ledger_hash=str(clean_original["ledger_hash"]),
            replayed_ledger_hash=str(clean_replayed["ledger_hash"]),
            original_result_fingerprint_hash=original_fingerprint,
            replayed_result_fingerprint_hash=replayed_fingerprint,
            install_log_hash=hashlib.sha256(install_bytes).hexdigest(),
            execution_log_hash=hashlib.sha256(execution_bytes).hexdigest(),
            install_exit_code=installed.returncode,
            execution_exit_code=executed.returncode,
            deterministic_result_match=deterministic_match,
        )
        _copy_file(wheel, staging / _FILES["wheel"])
        _copy_file(lock_path, staging / _FILES["dependency_lock"])
        _copy_file(source_archive, staging / _FILES["source_archive"])
        _write_create_only(staging / _FILES["install_log"], install_bytes)
        _write_create_only(staging / _FILES["execution_log"], execution_bytes)
        _write_create_only(
            staging / _FILES["original_reconstruction"],
            _canonical_json_bytes(clean_original),
        )
        _write_create_only(
            staging / _FILES["replayed_reconstruction"],
            _canonical_json_bytes(clean_replayed),
        )
        _write_create_only(staging / _REPORT_NAME, _canonical_json_bytes(report.to_dict()))
        _fsync_tree(staging)
        if os.path.lexists(output):
            raise CleanStrategyReplayError("clean strategy replay output 已存在，不得覆盖")
        os.rename(staging, output)
        identity = _directory_identity(output)
        try:
            _make_tree_read_only(output)
            verified = verify_clean_strategy_replay_artifacts(output)
            _fsync_directory(parent)
        except BaseException:
            _remove_tree_if_same(output, identity)
            _fsync_directory(parent)
            raise
        published = True
        return verified
    except CleanStrategyReplayError:
        raise
    except (
        CleanReplayError,
        OSError,
        ProductizationContractError,
        EvidenceIntegrityError,
        EvidenceReconstructionError,
        ExecutionRecipeError,
        StrategyArtifactError,
    ) as exc:
        raise CleanStrategyReplayError(f"clean strategy replay 失败: {exc}") from None
    finally:
        _remove_private_tree(workspace)
        if not published and os.path.lexists(staging):
            _remove_private_tree(staging)


def verify_clean_strategy_replay_artifacts(root: str | Path) -> CleanStrategyReplayArtifacts:
    directory = Path(root).expanduser().absolute()
    try:
        item_stat = directory.lstat()
    except OSError as exc:
        raise CleanStrategyReplayError("clean strategy replay output 不存在") from exc
    if (
        not stat.S_ISDIR(item_stat.st_mode)
        or stat.S_ISLNK(item_stat.st_mode)
        or item_stat.st_uid != os.geteuid()
        or item_stat.st_mode & 0o077
    ):
        raise CleanStrategyReplayError("clean strategy replay output 必须是当前用户私有目录")
    resolved = directory.resolve(strict=True)
    entries = {item.name for item in resolved.iterdir()}
    if entries != _EXPECTED_FILES or any(item.is_symlink() for item in resolved.iterdir()):
        raise CleanStrategyReplayError("clean strategy replay output 文件集非法")
    report_payload = _strict_json_object(
        _read_regular_bytes(resolved / _REPORT_NAME, "strategy replay report").decode("utf-8"),
        "strategy replay report",
    )
    try:
        report = clean_strategy_replay_report_from_dict(report_payload)
    except ProductizationContractError as exc:
        raise CleanStrategyReplayError(f"clean strategy replay report 无效: {exc}") from None
    expected_hashes = {
        "wheel": report.wheel_hash,
        "dependency_lock": report.dependency_lock_hash,
        "source_archive": report.source_archive_hash,
        "install_log": report.install_log_hash,
        "execution_log": report.execution_log_hash,
    }
    for label, expected in expected_hashes.items():
        if _hash_file(resolved / _FILES[label], label) != expected:
            raise CleanStrategyReplayError(f"clean strategy replay {label} hash 不一致")
    original = _strict_json_object(
        _read_regular_bytes(
            resolved / _FILES["original_reconstruction"],
            "original reconstruction",
        ).decode("utf-8"),
        "original reconstruction",
    )
    replayed = _strict_json_object(
        _read_regular_bytes(
            resolved / _FILES["replayed_reconstruction"],
            "replayed reconstruction",
        ).decode("utf-8"),
        "replayed reconstruction",
    )
    if _result_fingerprint(original) != report.original_result_fingerprint_hash:
        raise CleanStrategyReplayError("original result fingerprint 不一致")
    if _result_fingerprint(replayed) != report.replayed_result_fingerprint_hash:
        raise CleanStrategyReplayError("replayed result fingerprint 不一致")
    return CleanStrategyReplayArtifacts(root=resolved, report=report)


def _load_recipe_inputs(bundle):
    recipe_payload = _strict_json_object(
        read_verified_evidence_artifact(bundle, EXECUTION_RECIPE_NAME).decode("utf-8"),
        "execution recipe",
    )
    recipe = execution_recipe_from_dict(recipe_payload)
    artifact_bytes = read_verified_evidence_artifact(bundle, REPLAY_STRATEGY_ARTIFACT_NAME)
    artifact_payload = _strict_json_object(
        artifact_bytes.decode("utf-8"),
        "strategy artifact",
    )
    raw_artifact = artifact_payload.get("strategy_artifact")
    parameters = artifact_payload.get("parameters")
    if not isinstance(raw_artifact, dict) or not isinstance(parameters, dict):
        raise CleanStrategyReplayError("strategy_artifact.json 必须含 artifact 与 parameters")
    artifact = strategy_artifact_from_dict(raw_artifact)
    if artifact.artifact_hash != recipe.strategy_artifact_hash:
        raise CleanStrategyReplayError("execution recipe 与 StrategyArtifact 身份不一致")
    if parameters != dict(recipe.strategy_parameters):
        raise CleanStrategyReplayError("execution recipe 与 StrategyArtifact 参数不一致")
    return recipe, {
        "artifact": artifact_bytes,
        "protocol": read_verified_evidence_artifact(
            bundle,
            f"{REPLAY_INPUTS_DIRECTORY}/{REPLAY_PROTOCOL_NAME}",
        ),
    }


def _verify_recipe_binding(manifest, recipe, artifact_payloads, bundle) -> None:
    del artifact_payloads
    strategy = manifest.get("strategy")
    if not isinstance(strategy, Mapping):
        raise CleanStrategyReplayError("evidence strategy identity 缺失")
    expected_strategy = {
        "artifact_hash": recipe.strategy_artifact_hash,
        "relative_path": REPLAY_STRATEGY_ARTIFACT_NAME,
        "execution_recipe_hash": recipe.recipe_hash,
        "execution_recipe_relative_path": EXECUTION_RECIPE_NAME,
    }
    for field, expected in expected_strategy.items():
        if strategy.get(field) != expected:
            raise CleanStrategyReplayError(f"evidence strategy.{field} 与 recipe 不一致")
    recipe_payload = recipe.to_dict()
    if manifest.get("data_snapshot") != recipe_payload["data_snapshot"]:
        raise CleanStrategyReplayError("evidence data_snapshot 与 recipe 不一致")
    summary = _strict_json_object(
        read_verified_evidence_artifact(bundle, "summary.json").decode("utf-8"),
        "summary.json",
    )
    if summary.get("execution_recipe_hash") != recipe.recipe_hash:
        raise CleanStrategyReplayError("summary 未绑定 execution recipe")
    run_config = summary.get("run_config")
    if not isinstance(run_config, Mapping):
        raise CleanStrategyReplayError("summary.run_config 缺失")
    expected = {
        "strategy_artifact_hash": recipe.strategy_artifact_hash,
        "params": recipe_payload["strategy_parameters"],
        "start": recipe.start,
        "end": recipe.end,
        "warmup_days": recipe.warmup_days,
        "cash": recipe.init_cash,
        "signal_price": recipe.signal_price,
        "corporate_actions": recipe.corporate_action_mode,
        "unknown_st_policy": recipe.unknown_st_policy,
        "max_stale_mark_sessions": recipe.max_stale_mark_sessions,
        "universe_mode": recipe.universe_mode,
        "data_snapshot": recipe_payload["data_snapshot"],
        "cost_config": recipe_payload["cost_config"],
    }
    for field, value in expected.items():
        if run_config.get(field) != value:
            raise CleanStrategyReplayError(f"run_config.{field} 与 recipe 不一致")
    protocol = run_config.get("protocol")
    if (
        not isinstance(protocol, Mapping)
        or protocol.get("provenance_hash") != recipe.protocol_provenance_hash
    ):
        raise CleanStrategyReplayError("run_config protocol provenance 与 recipe 不一致")
    if (
        recipe.universe_codes
        and tuple(sorted(run_config.get("codes", ()))) != recipe.universe_codes
    ):
        raise CleanStrategyReplayError("run_config fixed universe 与 recipe 不一致")
    diagnostics = run_config.get("universe_diagnostics")
    if not isinstance(diagnostics, Mapping):
        raise CleanStrategyReplayError("run_config universe diagnostics 缺失")
    observed_schedule = diagnostics.get("schedule_hash")
    if observed_schedule is None and recipe.universe_codes:
        observed_schedule = hashlib.sha256(
            "\n".join(recipe.universe_codes).encode("utf-8")
        ).hexdigest()
    if observed_schedule != recipe.universe_schedule_hash:
        raise CleanStrategyReplayError("universe schedule hash 与 recipe 不一致")
    owner_approval_hash = _verify_benchmark_inputs(bundle, recipe)
    _verify_benchmark_diagnostics(
        run_config.get("benchmark"),
        recipe,
        owner_approval_hash=owner_approval_hash,
    )


def _verify_benchmark_diagnostics(
    observed: object,
    recipe: BacktestExecutionRecipe,
    *,
    owner_approval_hash: str | None,
) -> None:
    if recipe.benchmark_index is None:
        if observed is not None:
            raise CleanStrategyReplayError("未选择 benchmark 但 run_config 含基准诊断")
        return
    if not isinstance(observed, Mapping):
        raise CleanStrategyReplayError("run_config benchmark diagnostics 缺失")
    snapshot = recipe.to_dict()["data_snapshot"]
    expected = {
        "mode": "sealed_index_daily_benchmark",
        "snapshot_id": snapshot["snapshot_id"],
        "manifest_hash": snapshot["manifest_hash"],
        "authorized_window": snapshot["authorized_window"],
        "index_code": recipe.benchmark_index,
    }
    for field, value in expected.items():
        if observed.get(field) != value:
            raise CleanStrategyReplayError(f"benchmark diagnostics.{field} 与 recipe 不一致")
    attestation = observed.get("semantics_attestation")
    if recipe.benchmark_attestation_hash is None:
        if attestation is not None:
            raise CleanStrategyReplayError("recipe 未绑定 benchmark attestation")
        return
    if (
        not isinstance(attestation, Mapping)
        or attestation.get("attestation_hash") != recipe.benchmark_attestation_hash
        or attestation.get("allowed_absolute_error") != recipe.benchmark_max_absolute_error
    ):
        raise CleanStrategyReplayError("benchmark semantics attestation 与 recipe 不一致")
    approval = observed.get("semantics_owner_approval")
    if owner_approval_hash is None:
        if approval is not None:
            raise CleanStrategyReplayError("recipe 未绑定 benchmark owner approval")
    elif not isinstance(approval, Mapping) or approval.get("approval_hash") != owner_approval_hash:
        raise CleanStrategyReplayError("benchmark owner approval 与 recipe inventory 不一致")


def _verify_benchmark_inputs(bundle, recipe: BacktestExecutionRecipe) -> str | None:
    prefix = f"{REPLAY_INPUTS_DIRECTORY}/{REPLAY_BENCHMARK_DIRECTORY}/"
    entries: list[dict[str, object]] = []
    owner_approval_hash: str | None = None
    for artifact in bundle.artifacts:
        if not artifact.relative_path.startswith(prefix):
            continue
        relative = artifact.relative_path.removeprefix(prefix)
        payload = read_verified_evidence_artifact(bundle, artifact.relative_path)
        if relative == REPLAY_BENCHMARK_OWNER_APPROVAL_NAME:
            approval = _strict_json_object(
                payload.decode("utf-8"),
                "benchmark owner approval",
            )
            candidate = approval.get("approval_hash")
            if not isinstance(candidate, str) or re.fullmatch(r"[0-9a-f]{64}", candidate) is None:
                raise CleanStrategyReplayError("benchmark owner approval hash 非法")
            owner_approval_hash = candidate
        entries.append(
            {
                "relative_path": relative,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload),
            }
        )
    entries.sort(key=lambda item: str(item["relative_path"]))
    observed = content_hash(entries) if entries else None
    if observed != recipe.benchmark_evidence_inventory_hash:
        raise CleanStrategyReplayError("benchmark semantics inventory 与 recipe 不一致")
    if owner_approval_hash is not None and recipe.benchmark_attestation_hash is None:
        raise CleanStrategyReplayError("benchmark owner approval 缺少 semantics attestation")
    return owner_approval_hash


def _materialize_recipe_inputs(bundle, recipe, root: Path, artifact_payloads):
    artifact_path = root / REPLAY_STRATEGY_ARTIFACT_NAME
    protocol_path = root / REPLAY_PROTOCOL_NAME
    _write_create_only(artifact_path, artifact_payloads["artifact"])
    _write_create_only(protocol_path, artifact_payloads["protocol"])
    paths: dict[str, Path] = {"artifact": artifact_path, "protocol": protocol_path}
    if recipe.strategy_parameters:
        parameters = root / "strategy_parameters.json"
        _write_create_only(parameters, _canonical_json_bytes(dict(recipe.strategy_parameters)))
        paths["parameters"] = parameters
    if recipe.universe_codes:
        universe = root / REPLAY_UNIVERSE_NAME
        _write_create_only(
            universe,
            read_verified_evidence_artifact(
                bundle,
                f"{REPLAY_INPUTS_DIRECTORY}/{REPLAY_UNIVERSE_NAME}",
            ),
        )
        paths["universe"] = universe
    if recipe.benchmark_evidence_inventory_hash is not None:
        benchmark_root = root / REPLAY_BENCHMARK_DIRECTORY
        benchmark_root.mkdir(mode=0o700)
        prefix = f"{REPLAY_INPUTS_DIRECTORY}/{REPLAY_BENCHMARK_DIRECTORY}/"
        for entry in bundle.artifacts:
            if not entry.relative_path.startswith(prefix):
                continue
            relative = entry.relative_path.removeprefix(prefix)
            parsed = PurePosixPath(relative)
            if parsed.is_absolute() or ".." in parsed.parts or str(parsed) != relative:
                raise CleanStrategyReplayError("benchmark replay input 路径非法")
            if relative == REPLAY_BENCHMARK_OWNER_APPROVAL_NAME:
                target = root / REPLAY_BENCHMARK_OWNER_APPROVAL_NAME
                paths["benchmark_owner_approval"] = target
            else:
                target = benchmark_root / parsed
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            _write_create_only(
                target,
                read_verified_evidence_artifact(bundle, entry.relative_path),
            )
        paths["benchmark"] = benchmark_root
    return paths


def _backtest_command(
    python: Path,
    recipe: BacktestExecutionRecipe,
    *,
    input_paths: Mapping[str, Path],
    snapshot_store: Path,
    audit_ledger: Path,
) -> list[str | Path]:
    cost = dict(recipe.cost_config)
    exposed = CostConfig(
        commission_rate=cost["commission_rate"],
        commission_min=cost["commission_min"],
        stamp_tax_rate=cost["stamp_tax_rate"],
        stamp_tax_mode=cost["stamp_tax_mode"],
        transfer_fee_rate=cost["transfer_fee_rate"],
        slippage_rate=cost["slippage_rate"],
        impact_rate=cost["impact_rate"],
        volume_participation=cost["volume_participation"],
        volume_reference=cost["volume_reference"],
        transfer_fee_mode=cost["transfer_fee_mode"],
    )
    if asdict(exposed) != cost:
        raise CleanStrategyReplayError("recipe 含 backtest CLI 无法精确表达的非默认成本字段")
    command: list[str | Path] = [
        python,
        "-B",
        "-m",
        "cli.backtest",
        "run",
        "--run-mode",
        "demo",
        "--protocol",
        input_paths["protocol"],
        "--strategy-artifact",
        input_paths["artifact"],
        "--start",
        recipe.start,
        "--end",
        recipe.end,
        "--cash",
        _number(recipe.init_cash),
        "--warmup-days",
        str(recipe.warmup_days),
        "--commission-rate",
        _number(cost["commission_rate"]),
        "--commission-min",
        _number(cost["commission_min"]),
        "--stamp-tax-mode",
        str(cost["stamp_tax_mode"]),
        "--stamp-tax-rate",
        _number(cost["stamp_tax_rate"]),
        "--transfer-fee-rate",
        _number(cost["transfer_fee_rate"]),
        "--slippage",
        _number(cost["slippage_rate"]),
        "--impact-rate",
        _number(cost["impact_rate"]),
        "--volume-cap",
        _number(cost["volume_participation"]),
        "--volume-reference",
        str(cost["volume_reference"]),
        "--transfer-fee-mode",
        str(cost["transfer_fee_mode"]),
        "--signal-price",
        recipe.signal_price,
        "--corporate-actions",
        recipe.corporate_action_mode,
        "--unknown-st-policy",
        recipe.unknown_st_policy,
        "--max-stale-mark-sessions",
        str(recipe.max_stale_mark_sessions),
        "--data-snapshot",
        str(recipe.data_snapshot["snapshot_id"]),
        "--snapshot-store",
        snapshot_store,
        "--data-audit-ledger",
        audit_ledger,
        "--save",
    ]
    if "parameters" in input_paths:
        command.extend(["--artifact-params-json", input_paths["parameters"]])
    if recipe.index_universe is not None:
        command.extend(["--index-universe", recipe.index_universe])
    elif recipe.universe_mode == "fixed_user_csv":
        command.extend(["--pool", input_paths["universe"]])
    if recipe.benchmark_index is not None:
        command.extend(["--benchmark-index", recipe.benchmark_index])
    if "benchmark" in input_paths:
        command.extend(
            [
                "--benchmark-semantics-evidence",
                input_paths["benchmark"],
                "--benchmark-max-absolute-error",
                _number(recipe.benchmark_max_absolute_error),
            ]
        )
    if "benchmark_owner_approval" in input_paths:
        command.extend(["--benchmark-owner-approval", input_paths["benchmark_owner_approval"]])
    return command


def _result_fingerprint(payload: Mapping[str, object]) -> str:
    fields = {
        "ledger_hash",
        "session_count",
        "trade_count",
        "order_count",
        "accounting_max_abs_residual",
        "metrics",
    }
    if not isinstance(payload, Mapping) or not fields.issubset(payload):
        raise CleanStrategyReplayError("reconstruction 缺少结果指纹字段")
    ledger_hash = payload["ledger_hash"]
    if not isinstance(ledger_hash, str) or re.fullmatch(r"[0-9a-f]{64}", ledger_hash) is None:
        raise CleanStrategyReplayError("reconstruction ledger_hash 非法")
    return content_hash({field: payload[field] for field in sorted(fields)})


def _number(value: object) -> str:
    if isinstance(value, bool):
        raise CleanStrategyReplayError("CLI 数值不得是 bool")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CleanStrategyReplayError("CLI 数值非法") from exc
    if not math.isfinite(number):
        raise CleanStrategyReplayError("CLI 数值必须有限")
    return format(number, ".17g")


def _external_data_inputs(store: str | Path, audit: str | Path) -> tuple[Path, Path]:
    store_path = Path(store).expanduser().absolute()
    audit_path = Path(audit).expanduser().absolute()
    try:
        store_stat = store_path.lstat()
        audit_stat = audit_path.lstat()
    except OSError as exc:
        raise CleanStrategyReplayError("snapshot store 或 audit ledger 不存在") from exc
    if not stat.S_ISDIR(store_stat.st_mode) or stat.S_ISLNK(store_stat.st_mode):
        raise CleanStrategyReplayError("snapshot store 必须是非 symlink 目录")
    if not stat.S_ISREG(audit_stat.st_mode) or stat.S_ISLNK(audit_stat.st_mode):
        raise CleanStrategyReplayError("data audit ledger 必须是非 symlink 普通文件")
    return store_path.resolve(strict=True), audit_path.resolve(strict=True)


def _prepare_uv_cache(parent: Path) -> Path:
    cache = parent / ".uv-cache"
    try:
        if os.path.lexists(cache):
            item = cache.lstat()
            if (
                not stat.S_ISDIR(item.st_mode)
                or stat.S_ISLNK(item.st_mode)
                or item.st_uid != os.geteuid()
                or item.st_mode & 0o077
            ):
                raise CleanStrategyReplayError("shared uv cache 必须是当前用户私有目录")
        else:
            cache.mkdir(mode=0o700)
        return cache.resolve(strict=True)
    except OSError as exc:
        raise CleanStrategyReplayError("shared uv cache 无法安全准备") from exc


def _execute_with_retries(
    command,
    *,
    cwd: Path,
    environment: Mapping[str, str],
    stage: str,
    timeout_seconds: int,
    attempts: int,
):
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise CleanStrategyReplayError("process retry attempts 必须是正整数")
    last_error: CleanReplayError | None = None
    for _attempt in range(1, attempts + 1):
        try:
            return _execute(
                command,
                cwd=cwd,
                environment=environment,
                stage=stage,
                timeout_seconds=timeout_seconds,
            )
        except CleanReplayError as exc:
            last_error = exc
    raise CleanStrategyReplayError(
        f"{stage} 在同一 frozen workspace 重试 {attempts} 次后仍失败: {last_error}"
    ) from None


__all__ = [
    "CleanStrategyReplayArtifacts",
    "CleanStrategyReplayError",
    "run_clean_strategy_replay",
    "verify_clean_strategy_replay_artifacts",
]
