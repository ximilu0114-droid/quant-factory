"""Hash-bound inputs required to execute one StrategyArtifact backtest again."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from src.backtest.costs import CostConfig
from src.research_protocol.hash import compute_content_hash
from src.research_protocol.io import from_yaml
from src.strategy_factory.artifact import StrategyArtifact

EXECUTION_RECIPE_NAME = "execution_recipe.json"
REPLAY_INPUTS_DIRECTORY = "replay_inputs"
REPLAY_PROTOCOL_NAME = "protocol.yaml"
REPLAY_UNIVERSE_NAME = "universe.csv"
REPLAY_BENCHMARK_DIRECTORY = "benchmark_semantics"
REPLAY_BENCHMARK_OWNER_APPROVAL_NAME = "owner_approval.json"
REPLAY_STRATEGY_ARTIFACT_NAME = "strategy_artifact.json"

_SCHEMA = "quantfactory.backtest-execution-recipe.v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_STOCK_CODE_RE = re.compile(r"^[0-9]{6}\.(?:SH|SZ|BJ)$")
_INDEX_CODE_RE = re.compile(r"^[A-Z0-9]{3,16}\.[A-Z0-9]{2,8}$")


class ExecutionRecipeError(ValueError):
    """A replay input is ambiguous, mutable, or inconsistent."""


def _normalize_json(value: object, field: str) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ExecutionRecipeError(f"{field} 禁止 NaN/Infinity")
        return value
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ExecutionRecipeError(f"{field} key 必须是非空字符串")
            normalized[key] = _normalize_json(item, f"{field}.{key}")
        return normalized
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_normalize_json(item, f"{field}[]") for item in value]
    raise ExecutionRecipeError(f"{field} 含不可序列化值")


def _canonical_json(value: object) -> str:
    return json.dumps(
        _normalize_json(value, "execution_recipe"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _freeze_json(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ExecutionRecipeError(f"{field} 必须是小写 SHA-256")
    return value


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExecutionRecipeError(f"{field} 不得为空")
    normalized = value.strip()
    if any(ord(character) < 32 for character in normalized):
        raise ExecutionRecipeError(f"{field} 不得含控制字符")
    return normalized


@dataclass(frozen=True, slots=True)
class BacktestExecutionRecipe:
    strategy_artifact_hash: str
    strategy_parameters: Mapping[str, object]
    protocol_provenance_hash: str
    data_snapshot: Mapping[str, object]
    start: str
    end: str
    warmup_days: int
    universe_mode: str
    universe_codes: tuple[str, ...]
    index_universe: str | None
    universe_schedule_hash: str
    benchmark_index: str | None
    benchmark_attestation_hash: str | None
    benchmark_max_absolute_error: float | None
    benchmark_evidence_inventory_hash: str | None
    init_cash: float
    cost_config: Mapping[str, object]
    signal_price: str
    corporate_action_mode: str
    unknown_st_policy: str
    max_stale_mark_sessions: int
    recipe_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "strategy_artifact_hash",
            _sha256(self.strategy_artifact_hash, "strategy_artifact_hash"),
        )
        object.__setattr__(
            self,
            "protocol_provenance_hash",
            _sha256(self.protocol_provenance_hash, "protocol_provenance_hash"),
        )
        object.__setattr__(
            self,
            "universe_schedule_hash",
            _sha256(self.universe_schedule_hash, "universe_schedule_hash"),
        )
        object.__setattr__(self, "recipe_hash", _sha256(self.recipe_hash, "recipe_hash"))
        parameters = _normalize_json(self.strategy_parameters, "strategy_parameters")
        if not isinstance(parameters, dict):
            raise ExecutionRecipeError("strategy_parameters 必须是 object")
        object.__setattr__(self, "strategy_parameters", _freeze_json(parameters))
        snapshot = _validate_snapshot(self.data_snapshot)
        object.__setattr__(self, "data_snapshot", _freeze_json(snapshot))
        _validate_iso_date(self.start, "start")
        _validate_iso_date(self.end, "end")
        if self.start > self.end:
            raise ExecutionRecipeError("start 不得晚于 end")
        if (
            isinstance(self.warmup_days, bool)
            or not isinstance(self.warmup_days, int)
            or self.warmup_days < 0
        ):
            raise ExecutionRecipeError("warmup_days 必须是非负整数")
        codes = tuple(self.universe_codes)
        if len(set(codes)) != len(codes) or codes != tuple(sorted(codes)):
            raise ExecutionRecipeError("universe_codes 必须唯一排序")
        if any(_STOCK_CODE_RE.fullmatch(code) is None for code in codes):
            raise ExecutionRecipeError("universe_codes 含非规范 A 股代码")
        if self.universe_mode == "point_in_time_index_weight":
            if codes or not isinstance(self.index_universe, str):
                raise ExecutionRecipeError("点时指数模式只能声明 index_universe")
            if _INDEX_CODE_RE.fullmatch(self.index_universe) is None:
                raise ExecutionRecipeError("index_universe 非规范")
        elif self.universe_mode in {"fixed_user_csv", "packaged_fixed_current_selection"}:
            if not codes or self.index_universe is not None:
                raise ExecutionRecipeError("固定股票池模式必须声明精确 universe_codes")
        else:
            raise ExecutionRecipeError("universe_mode 不受支持")
        object.__setattr__(self, "universe_codes", codes)
        _validate_benchmark(self)
        if isinstance(self.init_cash, bool) or not math.isfinite(float(self.init_cash)):
            raise ExecutionRecipeError("init_cash 必须是有限正数")
        if float(self.init_cash) <= 0:
            raise ExecutionRecipeError("init_cash 必须是有限正数")
        object.__setattr__(self, "init_cash", float(self.init_cash))
        raw_cost = _normalize_json(self.cost_config, "cost_config")
        if not isinstance(raw_cost, dict):
            raise ExecutionRecipeError("cost_config 必须是 object")
        try:
            normalized_cost = asdict(CostConfig(**raw_cost))
        except (TypeError, ValueError) as exc:
            raise ExecutionRecipeError(f"cost_config 非法: {exc}") from None
        if raw_cost != normalized_cost:
            raise ExecutionRecipeError("cost_config 必须是完整规范形式")
        object.__setattr__(self, "cost_config", MappingProxyType(normalized_cost))
        if self.signal_price not in {"adjusted", "raw"}:
            raise ExecutionRecipeError("signal_price 不受支持")
        if self.corporate_action_mode not in {
            "factor_receivable",
            "factor_cash",
            "strict",
            "none",
        }:
            raise ExecutionRecipeError("corporate_action_mode 不受支持")
        if self.unknown_st_policy not in {"assume_non_st", "block", "raise"}:
            raise ExecutionRecipeError("unknown_st_policy 不受支持")
        if (
            isinstance(self.max_stale_mark_sessions, bool)
            or not isinstance(self.max_stale_mark_sessions, int)
            or self.max_stale_mark_sessions < 0
        ):
            raise ExecutionRecipeError("max_stale_mark_sessions 必须是非负整数")
        if self.recipe_hash != _hash(self.body_dict()):
            raise ExecutionRecipeError("execution recipe_hash 与内容不一致")

    @classmethod
    def create(cls, **values: object) -> BacktestExecutionRecipe:
        # Hash the canonical values that ``__post_init__`` will persist.  In
        # particular, argparse may supply the default cash as an ``int`` even
        # though explicit CLI input is converted to ``float``.
        _recipe_body(values)
        canonical = dict(values)
        init_cash = canonical.get("init_cash")
        if not isinstance(init_cash, bool) and isinstance(init_cash, (int, float)):
            canonical["init_cash"] = float(init_cash)
        raw_cost = _normalize_json(canonical.get("cost_config"), "cost_config")
        if isinstance(raw_cost, dict):
            try:
                canonical["cost_config"] = asdict(CostConfig(**raw_cost))
            except (TypeError, ValueError) as exc:
                raise ExecutionRecipeError(f"cost_config 非法: {exc}") from None
        body = _recipe_body(canonical)
        return cls(**canonical, recipe_hash=_hash(body))  # type: ignore[arg-type]

    def body_dict(self) -> dict[str, object]:
        return _recipe_body(
            {
                "strategy_artifact_hash": self.strategy_artifact_hash,
                "strategy_parameters": _thaw_json(self.strategy_parameters),
                "protocol_provenance_hash": self.protocol_provenance_hash,
                "data_snapshot": _thaw_json(self.data_snapshot),
                "start": self.start,
                "end": self.end,
                "warmup_days": self.warmup_days,
                "universe_mode": self.universe_mode,
                "universe_codes": list(self.universe_codes),
                "index_universe": self.index_universe,
                "universe_schedule_hash": self.universe_schedule_hash,
                "benchmark_index": self.benchmark_index,
                "benchmark_attestation_hash": self.benchmark_attestation_hash,
                "benchmark_max_absolute_error": self.benchmark_max_absolute_error,
                "benchmark_evidence_inventory_hash": self.benchmark_evidence_inventory_hash,
                "init_cash": self.init_cash,
                "cost_config": dict(self.cost_config),
                "signal_price": self.signal_price,
                "corporate_action_mode": self.corporate_action_mode,
                "unknown_st_policy": self.unknown_st_policy,
                "max_stale_mark_sessions": self.max_stale_mark_sessions,
            }
        )

    def to_dict(self) -> dict[str, object]:
        return {**self.body_dict(), "recipe_hash": self.recipe_hash}


def _recipe_body(values: Mapping[str, object]) -> dict[str, object]:
    required = {
        "strategy_artifact_hash",
        "strategy_parameters",
        "protocol_provenance_hash",
        "data_snapshot",
        "start",
        "end",
        "warmup_days",
        "universe_mode",
        "universe_codes",
        "index_universe",
        "universe_schedule_hash",
        "benchmark_index",
        "benchmark_attestation_hash",
        "benchmark_max_absolute_error",
        "benchmark_evidence_inventory_hash",
        "init_cash",
        "cost_config",
        "signal_price",
        "corporate_action_mode",
        "unknown_st_policy",
        "max_stale_mark_sessions",
    }
    if set(values) != required:
        raise ExecutionRecipeError("execution recipe create 参数必须精确完整")
    return {
        "schema_version": _SCHEMA,
        "engine": "DailyBacktestRunner",
        "strategy_source": "IMMUTABLE_STRATEGY_ARTIFACT",
        **{key: _normalize_json(values[key], key) for key in sorted(required)},
    }


def execution_recipe_from_dict(payload: Mapping[str, object]) -> BacktestExecutionRecipe:
    fixed = {"schema_version", "engine", "strategy_source", "recipe_hash"}
    body_keys = set(
        _recipe_body(
            {
                "strategy_artifact_hash": "0" * 64,
                "strategy_parameters": {},
                "protocol_provenance_hash": "0" * 64,
                "data_snapshot": {},
                "start": "",
                "end": "",
                "warmup_days": 0,
                "universe_mode": "",
                "universe_codes": [],
                "index_universe": None,
                "universe_schedule_hash": "0" * 64,
                "benchmark_index": None,
                "benchmark_attestation_hash": None,
                "benchmark_max_absolute_error": None,
                "benchmark_evidence_inventory_hash": None,
                "init_cash": 1.0,
                "cost_config": {},
                "signal_price": "",
                "corporate_action_mode": "",
                "unknown_st_policy": "",
                "max_stale_mark_sessions": 0,
            }
        )
    ) - {"schema_version", "engine", "strategy_source"}
    if not isinstance(payload, Mapping) or set(payload) != fixed | body_keys:
        raise ExecutionRecipeError("execution recipe 字段集非法")
    if (
        payload.get("schema_version") != _SCHEMA
        or payload.get("engine") != "DailyBacktestRunner"
        or payload.get("strategy_source") != "IMMUTABLE_STRATEGY_ARTIFACT"
    ):
        raise ExecutionRecipeError("execution recipe 固定语义非法")
    values = {key: payload[key] for key in body_keys}
    recipe = BacktestExecutionRecipe(**values, recipe_hash=payload["recipe_hash"])  # type: ignore[arg-type]
    if payload != recipe.to_dict():
        raise ExecutionRecipeError("execution recipe 非规范或 hash 不一致")
    return recipe


def seal_backtest_execution_recipe(
    root: str | Path,
    *,
    artifact: StrategyArtifact,
    parameters: Mapping[str, object],
    protocol_path: str | Path,
    protocol_provenance_hash: str,
    data_snapshot: Mapping[str, object],
    start: str,
    end: str,
    warmup_days: int,
    universe_mode: str,
    universe_codes: Sequence[str],
    index_universe: str | None,
    universe_schedule_hash: str,
    benchmark_index: str | None,
    benchmark_attestation_hash: str | None,
    benchmark_max_absolute_error: float | None,
    benchmark_evidence_dir: str | Path | None,
    init_cash: float,
    cost_config: Mapping[str, object],
    signal_price: str,
    corporate_action_mode: str,
    unknown_st_policy: str,
    max_stale_mark_sessions: int,
    benchmark_owner_approval_path: str | Path | None = None,
    benchmark_owner_approval_hash: str | None = None,
) -> BacktestExecutionRecipe:
    """Persist exact create-only replay inputs before the evidence manifest is sealed."""
    if not isinstance(artifact, StrategyArtifact):
        raise ExecutionRecipeError("artifact 必须是 StrategyArtifact")
    output = Path(root).expanduser().absolute()
    if output.is_symlink() or not output.is_dir():
        raise ExecutionRecipeError("execution recipe root 必须是现有非 symlink 目录")
    inputs = output / REPLAY_INPUTS_DIRECTORY
    inputs.mkdir(mode=0o700)
    protocol_payload = _read_regular(Path(protocol_path), "protocol")
    copied_protocol = inputs / REPLAY_PROTOCOL_NAME
    _write_create_only(copied_protocol, protocol_payload)
    try:
        protocol = from_yaml(copied_protocol)
    except (OSError, TypeError, ValueError) as exc:
        raise ExecutionRecipeError(f"protocol 无法复验: {exc}") from None
    if compute_content_hash(protocol) != protocol_provenance_hash:
        raise ExecutionRecipeError("protocol provenance hash 与运行授权不一致")

    benchmark_payloads = list(_inventory_regular_tree(benchmark_evidence_dir))
    if (benchmark_owner_approval_path is None) != (benchmark_owner_approval_hash is None):
        raise ExecutionRecipeError("benchmark owner approval 路径与 hash 必须成对提供")
    if benchmark_owner_approval_path is not None:
        if not benchmark_payloads:
            raise ExecutionRecipeError("benchmark owner approval 必须同时绑定 semantics evidence")
        if any(
            relative == REPLAY_BENCHMARK_OWNER_APPROVAL_NAME for relative, _ in benchmark_payloads
        ):
            raise ExecutionRecipeError(
                "benchmark semantics evidence 不得占用 owner approval 保留路径"
            )
        expected_approval_hash = _sha256(
            benchmark_owner_approval_hash,
            "benchmark_owner_approval_hash",
        )
        approval_payload = _read_regular(
            Path(benchmark_owner_approval_path),
            "benchmark owner approval",
        )
        if _owner_approval_hash(approval_payload) != expected_approval_hash:
            raise ExecutionRecipeError("benchmark owner approval 内容与运行时批准 hash 不一致")
        benchmark_payloads.append((REPLAY_BENCHMARK_OWNER_APPROVAL_NAME, approval_payload))
        benchmark_payloads.sort(key=lambda item: item[0])
    benchmark_inventory_hash = (
        _hash(
            [
                {
                    "relative_path": relative,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "size_bytes": len(payload),
                }
                for relative, payload in benchmark_payloads
            ]
        )
        if benchmark_payloads
        else None
    )
    recipe = BacktestExecutionRecipe.create(
        strategy_artifact_hash=artifact.artifact_hash,
        strategy_parameters=dict(parameters),
        protocol_provenance_hash=protocol_provenance_hash,
        data_snapshot=dict(data_snapshot),
        start=start,
        end=end,
        warmup_days=warmup_days,
        universe_mode=universe_mode,
        universe_codes=sorted(set(universe_codes)) if index_universe is None else [],
        index_universe=index_universe,
        universe_schedule_hash=universe_schedule_hash,
        benchmark_index=benchmark_index,
        benchmark_attestation_hash=benchmark_attestation_hash,
        benchmark_max_absolute_error=benchmark_max_absolute_error,
        benchmark_evidence_inventory_hash=benchmark_inventory_hash,
        init_cash=init_cash,
        cost_config=dict(cost_config),
        signal_price=signal_price,
        corporate_action_mode=corporate_action_mode,
        unknown_st_policy=unknown_st_policy,
        max_stale_mark_sessions=max_stale_mark_sessions,
    )
    artifact_payload = {
        "strategy_artifact": artifact.to_dict(),
        "parameters": dict(parameters),
    }
    _write_create_only(
        output / REPLAY_STRATEGY_ARTIFACT_NAME,
        (_canonical_json(artifact_payload) + "\n").encode("utf-8"),
    )
    if recipe.universe_codes:
        universe_payload = "ts_code\n" + "".join(f"{code}\n" for code in recipe.universe_codes)
        _write_create_only(inputs / REPLAY_UNIVERSE_NAME, universe_payload.encode("utf-8"))
    if benchmark_payloads:
        benchmark_root = inputs / REPLAY_BENCHMARK_DIRECTORY
        benchmark_root.mkdir(mode=0o700)
        for relative, payload in benchmark_payloads:
            target = benchmark_root / PurePosixPath(relative)
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            _write_create_only(target, payload)
    _write_create_only(
        output / EXECUTION_RECIPE_NAME,
        (_canonical_json(recipe.to_dict()) + "\n").encode("utf-8"),
    )
    return recipe


def _validate_iso_date(value: object, field: str) -> None:
    from datetime import date

    if not isinstance(value, str):
        raise ExecutionRecipeError(f"{field} 必须是 YYYY-MM-DD")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ExecutionRecipeError(f"{field} 必须是 YYYY-MM-DD") from exc
    if parsed.isoformat() != value:
        raise ExecutionRecipeError(f"{field} 必须是规范 YYYY-MM-DD")


def _validate_snapshot(value: Mapping[str, object]) -> dict[str, object]:
    normalized = _normalize_json(value, "data_snapshot")
    if not isinstance(normalized, dict) or set(normalized) != {
        "snapshot_id",
        "manifest_hash",
        "authorized_window",
    }:
        raise ExecutionRecipeError("data_snapshot 字段集非法")
    _text(normalized["snapshot_id"], "data_snapshot.snapshot_id")
    _sha256(normalized["manifest_hash"], "data_snapshot.manifest_hash")
    window = normalized["authorized_window"]
    if not isinstance(window, dict) or set(window) != {"start", "end"}:
        raise ExecutionRecipeError("data_snapshot.authorized_window 字段集非法")
    _validate_iso_date(window["start"], "data_snapshot.authorized_window.start")
    _validate_iso_date(window["end"], "data_snapshot.authorized_window.end")
    if window["start"] > window["end"]:
        raise ExecutionRecipeError("data_snapshot.authorized_window 倒置")
    return normalized


def _validate_benchmark(recipe: BacktestExecutionRecipe) -> None:
    values = (
        recipe.benchmark_attestation_hash,
        recipe.benchmark_max_absolute_error,
        recipe.benchmark_evidence_inventory_hash,
    )
    if recipe.benchmark_index is None:
        if any(value is not None for value in values):
            raise ExecutionRecipeError("未选择 benchmark 时不得声明 semantics evidence")
        return
    if _INDEX_CODE_RE.fullmatch(recipe.benchmark_index) is None:
        raise ExecutionRecipeError("benchmark_index 非规范")
    evidence_values = values[1:]
    if (recipe.benchmark_attestation_hash is None) != any(
        value is None for value in evidence_values
    ):
        raise ExecutionRecipeError("benchmark semantics 字段必须全部为空或全部提供")
    if recipe.benchmark_attestation_hash is not None:
        _sha256(recipe.benchmark_attestation_hash, "benchmark_attestation_hash")
        _sha256(
            recipe.benchmark_evidence_inventory_hash,
            "benchmark_evidence_inventory_hash",
        )
        tolerance = recipe.benchmark_max_absolute_error
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
            raise ExecutionRecipeError("benchmark_max_absolute_error 必须是有限非负数")
        if not math.isfinite(float(tolerance)) or float(tolerance) < 0:
            raise ExecutionRecipeError("benchmark_max_absolute_error 必须是有限非负数")


def _read_regular(path: Path, label: str) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ExecutionRecipeError(f"{label} 无法安全读取") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ExecutionRecipeError(f"{label} 必须是单链接普通文件")
        payload = bytearray()
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            payload.extend(chunk)
        after = os.fstat(descriptor)
        identity = lambda item: (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns)
        if identity(before) != identity(after) or len(payload) != after.st_size:
            raise ExecutionRecipeError(f"{label} 读取期间变化")
        return bytes(payload)
    finally:
        os.close(descriptor)


def _write_create_only(path: Path, payload: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags, 0o400)
    except OSError as exc:
        raise ExecutionRecipeError(f"execution recipe 对象已存在或不可创建: {path.name}") from exc
    try:
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _inventory_regular_tree(value: str | Path | None) -> tuple[tuple[str, bytes], ...]:
    if value is None:
        return ()
    root = Path(value).expanduser().absolute()
    try:
        root_stat = root.lstat()
    except OSError as exc:
        raise ExecutionRecipeError("benchmark semantics evidence 目录不存在") from exc
    if not stat.S_ISDIR(root_stat.st_mode) or stat.S_ISLNK(root_stat.st_mode):
        raise ExecutionRecipeError("benchmark semantics evidence 必须是非 symlink 目录")
    payloads: list[tuple[str, bytes]] = []
    for current_root, directories, files in os.walk(root, followlinks=False):
        current = Path(current_root)
        for directory in directories:
            candidate = current / directory
            if stat.S_ISLNK(candidate.lstat().st_mode):
                raise ExecutionRecipeError("benchmark semantics evidence 禁止 symlink")
        for name in files:
            candidate = current / name
            relative = candidate.relative_to(root).as_posix()
            parsed = PurePosixPath(relative)
            if parsed.is_absolute() or ".." in parsed.parts or str(parsed) != relative:
                raise ExecutionRecipeError("benchmark semantics evidence 相对路径非法")
            payloads.append((relative, _read_regular(candidate, relative)))
    payloads.sort(key=lambda item: item[0])
    if not payloads:
        raise ExecutionRecipeError("benchmark semantics evidence 目录为空")
    return tuple(payloads)


def _owner_approval_hash(payload: bytes) -> str:
    def strict_object(pairs):
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ExecutionRecipeError("benchmark owner approval 禁止重复 JSON key")
            result[key] = value
        return result

    try:
        decoded = json.loads(payload.decode("utf-8"), object_pairs_hook=strict_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExecutionRecipeError("benchmark owner approval 必须是规范 JSON") from exc
    if not isinstance(decoded, dict):
        raise ExecutionRecipeError("benchmark owner approval 必须是 JSON object")
    return _sha256(decoded.get("approval_hash"), "benchmark owner approval.approval_hash")


__all__ = [
    "EXECUTION_RECIPE_NAME",
    "REPLAY_BENCHMARK_DIRECTORY",
    "REPLAY_BENCHMARK_OWNER_APPROVAL_NAME",
    "REPLAY_INPUTS_DIRECTORY",
    "REPLAY_PROTOCOL_NAME",
    "REPLAY_STRATEGY_ARTIFACT_NAME",
    "REPLAY_UNIVERSE_NAME",
    "BacktestExecutionRecipe",
    "ExecutionRecipeError",
    "execution_recipe_from_dict",
    "seal_backtest_execution_recipe",
]
