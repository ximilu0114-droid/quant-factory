"""Strict Web handoff from an authenticated M6 family into canonical M7 replay."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from src.anti_overfit.m7_artifact_replay import M7ReplayPolicy, run_m7_artifact_replay
from src.backtest.costs import CostConfig
from src.data_access import DevDataSession
from src.data_layer.benchmark import load_sealed_benchmark_series
from src.evaluation.evidence import (
    read_verified_evidence_artifact,
    runtime_environment_identity,
    seal_evidence_bundle,
    verify_evidence_bundle,
)
from src.experiments import ExperimentRegistry, ExperimentStatus
from src.optimization.m6 import UnifiedStrategyCandidate, build_artifact_candidates
from src.optimization.orchestrator import optimization_result_from_dict
from src.optimization.param_opt import BacktestContext
from src.research_protocol import RunAuthorization
from src.strategy_factory.artifact import StrategyArtifact
from src.utils.paths import REPORTS_DIR
from src.utils.redaction import redact_secrets
from src.web import jobs
from src.web.services import optimize as optimize_svc
from src.web.services._data_access import require_dev_data_session
from src.web.services._paths import UnsafeWebPath, resolve_descendant

_M6_ROOT = REPORTS_DIR / "optimize" / "m6_orchestrated"
_M7_ROOT = REPORTS_DIR / "backtest" / "anti_overfit" / "m7_snapshot_replay"
_REQUIRED_M6_ARTIFACTS = frozenset(
    {
        "optimization_result.json",
        "candidate_manifest.json",
        "candidate_traces.json",
        "run_manifest.json",
        "report.html",
    }
)


class M7HandoffError(ValueError):
    """Raised when M6 evidence cannot safely seed M7."""


def _reject_constant(value: str) -> None:
    raise M7HandoffError(f"M6 JSON 禁止非有限常量: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise M7HandoffError(f"M6 JSON 含重复 key: {key}")
        result[key] = value
    return result


def _verified_json(bundle, name: str) -> dict[str, object]:
    payload = read_verified_evidence_artifact(bundle, name)
    try:
        value = json.loads(
            payload,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise M7HandoffError(f"{name} 不是严格 JSON") from exc
    if not isinstance(value, dict):
        raise M7HandoffError(f"{name} 顶层必须是对象")
    return value


@dataclass(frozen=True, slots=True)
class M6Handoff:
    run_id: str
    root: Path
    result: Mapping[str, object]
    catalog: Mapping[str, Mapping[str, object]]
    run_manifest: Mapping[str, object]
    candidates: tuple[UnifiedStrategyCandidate, ...]
    recommended_candidate_id: str
    validation_observations: int
    evidence_manifest_hash: str
    family_history_hash: str
    blockers: tuple[str, ...]

    @property
    def scenario(self) -> dict[str, object]:
        contract = self.result["run_contract"]
        assert isinstance(contract, Mapping)
        train = contract["train_window"]
        validation = contract["validation_window"]
        snapshot = self.result["data_snapshot"]
        assert isinstance(train, Mapping)
        assert isinstance(validation, Mapping)
        assert isinstance(snapshot, Mapping)
        return {
            "run_mode": "demo",
            "data_snapshot": snapshot["snapshot_id"],
            # M7 development statistics consume only the M6 validation/OOS slice.
            # Training observations remain available solely as pre-start warm-up data.
            "start": validation["start"],
            "end": validation["end"],
        }

    def public_dict(self) -> dict[str, object]:
        scenario = self.scenario
        contract = self.result["run_contract"]
        assert isinstance(contract, Mapping)
        execution = self.run_manifest["execution_policy"]
        assert isinstance(execution, Mapping)
        costs = _mapping(contract.get("cost_config"), "run_contract.cost_config")
        return {
            "m6_run_id": self.run_id,
            "family_id": self.result["family_id"],
            "result_hash": self.result["result_hash"],
            "recommended_candidate_id": self.recommended_candidate_id,
            "candidate_count": len(self.candidates),
            "validation_observations": self.validation_observations,
            "active_return_observations": self.validation_observations - 1,
            "candidate_catalog": dict(self.catalog),
            "scenario": scenario,
            "train_window": contract["train_window"],
            "validation_window": contract["validation_window"],
            "benchmark": contract["benchmark"],
            "universe": self.run_manifest["universe"],
            "baseline_aum": execution["init_cash"],
            "baseline_volume_participation": costs.get("volume_participation"),
            "evidence_manifest_hash": self.evidence_manifest_hash,
            "family_history_hash": self.family_history_hash,
            "blockers": list(self.blockers),
            "locked_oos_access": "NOT_INJECTED",
            "threshold_policy": "OWNER_MUST_SUPPLY_ALL",
        }


def _mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise M7HandoffError(f"{field} 必须是对象")
    return value


def _complete_curve_family(
    traces: Mapping[str, object],
    catalog: Mapping[str, Mapping[str, object]],
) -> int:
    """Validate that every M6 candidate produced the same validation calendar."""
    raw_family = _mapping(traces.get("traces"), "candidate_traces.traces")
    if set(raw_family) != set(catalog):
        raise M7HandoffError("M6 不是已完整评估的候选家族，不能进入 M7")
    expected_dates: tuple[str, ...] | None = None
    expected_benchmark: tuple[float, ...] | None = None
    for candidate_id in sorted(catalog):
        stages = _mapping(raw_family.get(candidate_id), f"traces.{candidate_id}")
        if set(stages) != {"train", "validation"}:
            raise M7HandoffError(f"M6 候选 {candidate_id[:12]} 缺少 train/validation 曲线")
        validation = _mapping(stages.get("validation"), f"traces.{candidate_id}.validation")
        dates_raw = validation.get("dates")
        portfolio_raw = validation.get("portfolio_nav")
        benchmark_raw = validation.get("benchmark_nav")
        if (
            not isinstance(dates_raw, list)
            or not isinstance(portfolio_raw, list)
            or not isinstance(benchmark_raw, list)
            or len(dates_raw) < 5
            or len(portfolio_raw) != len(dates_raw)
            or len(benchmark_raw) != len(dates_raw)
            or any(not isinstance(item, str) or not item for item in dates_raw)
            or any(
                isinstance(item, bool) or not isinstance(item, (int, float))
                for item in (*portfolio_raw, *benchmark_raw)
            )
        ):
            raise M7HandoffError(f"M6 候选 {candidate_id[:12]} 验证曲线结构非法")
        dates = tuple(dates_raw)
        benchmark = tuple(float(item) for item in benchmark_raw)
        if len(set(dates)) != len(dates) or dates != tuple(sorted(dates)):
            raise M7HandoffError("M6 验证曲线日期必须唯一且严格递增")
        if expected_dates is None:
            expected_dates = dates
            expected_benchmark = benchmark
        elif dates != expected_dates or benchmark != expected_benchmark:
            raise M7HandoffError("M6 家族验证曲线不在同一日历或基准不一致")
    assert expected_dates is not None
    return len(expected_dates)


def _verify_family_history(
    result: Mapping[str, object],
    candidates: tuple[UnifiedStrategyCandidate, ...],
    authorization_run_id: object,
) -> str:
    """Require this bundle to account for every claimed trial in its actual family."""
    try:
        snapshot = ExperimentRegistry(
            optimize_svc.EXPERIMENT_REGISTRY_PATH, read_only=True
        ).verified_snapshot()
    except Exception as exc:
        raise M7HandoffError(f"M6 家族账本无法验证: {redact_secrets(exc)}") from exc
    family = next(
        (item for item in snapshot.families if item.family_id == result.get("family_id")), None
    )
    if family is None or family.experiment_type != "bounded_parameter_code_optimization":
        raise M7HandoffError("M6 家族账本缺少匹配的不可变 family")
    registered_candidates = family.definition.get("candidates")
    expected_candidates = [item.candidate.to_dict() for item in candidates]
    if (
        not isinstance(registered_candidates, list)
        or len(registered_candidates) != len(expected_candidates)
        or any(item not in registered_candidates for item in expected_candidates)
        or family.definition.get("data_snapshot") != result.get("data_snapshot")
        or family.definition.get("run_contract") != result.get("run_contract")
    ):
        raise M7HandoffError("M6 家族账本定义与封存候选/数据/执行合同不一致")
    events = [
        item
        for item in snapshot.events
        if item.family_id == family.family_id and item.event_type == "attempt"
    ]
    if (
        not isinstance(authorization_run_id, str)
        or not events
        or any(item.context.get("run_id") != authorization_run_id for item in events)
    ):
        raise M7HandoffError("M6 家族存在未解释的其他运行或中断尝试，不能冒充完整家族")
    outcomes = result["outcomes"]
    assert isinstance(outcomes, list)
    attempt_ids = {item.attempt_number for item in events}
    if len(attempt_ids) != len(outcomes):
        raise M7HandoffError("M6 家族存在未解释尝试，不能只用最后一轮候选做统计")
    seen: set[int] = set()
    ranked = result["ranked_candidate_ids"]
    assert isinstance(ranked, list)
    terminal_sequences = [item.sequence for item in events if item.stage == "candidate"]
    for outcome in outcomes:
        assert isinstance(outcome, Mapping)
        number = outcome.get("attempt_number")
        if isinstance(number, bool) or not isinstance(number, int) or number in seen:
            raise M7HandoffError("M6 家族 outcome 缺少唯一 attempt_number")
        seen.add(number)
        trial = [item for item in events if item.attempt_number == number]
        starts = [item for item in trial if item.stage == "candidate.started"]
        terminals = [item for item in trial if item.stage == "candidate"]
        selections = [item for item in trial if item.stage == "selection"]
        freezes = [item for item in trial if item.stage == "human.freeze"]
        if (
            len(starts) != 1
            or len(terminals) != 1
            or starts[0].status is not ExperimentStatus.STARTED
            or terminals[0].status not in {ExperimentStatus.SUCCESS, ExperimentStatus.REJECTED}
            or outcome.get("status") != terminals[0].status.value
            or starts[0].sequence >= terminals[0].sequence
            or starts[0].context != terminals[0].context
            or any(
                item.payload.get("candidate_id") != outcome.get("candidate_id") for item in trial
            )
            or any(
                item.stage
                not in {
                    "candidate.started",
                    "candidate",
                    "control.annotation",
                    "selection",
                    "human.freeze",
                }
                for item in trial
            )
            or any(terminals[0].payload.get(key) != value for key, value in outcome.items())
        ):
            raise M7HandoffError("M6 家族执行前记账/终态与完整候选结果不一致，须重新形成证据")
        candidate_id = str(outcome["candidate_id"])
        if terminals[0].status is ExperimentStatus.SUCCESS:
            if candidate_id not in ranked or len(selections) != 1:
                raise M7HandoffError("M6 家族缺少成功候选的唯一排名记录")
            selection = selections[0]
            expected_status = (
                ExperimentStatus.ACCEPTED
                if candidate_id == result["recommended_candidate_id"]
                else ExperimentStatus.REJECTED
            )
            if (
                selection.status is not expected_status
                or selection.payload.get("rank") != ranked.index(candidate_id) + 1
                or selection.payload.get("objective_value") != outcome.get("objective_value")
                or selection.payload.get("objective") != family.definition.get("objective")
                or selection.sequence <= max(terminal_sequences)
            ):
                raise M7HandoffError("M6 家族排名/推荐与先评估后选择的记录不一致")
        elif candidate_id in ranked or selections or freezes:
            raise M7HandoffError("M6 被硬约束拒绝的候选不能进入排名或冻结")
        for event in trial:
            if event.stage == "control.annotation" and (
                event.status is not ExperimentStatus.SUCCESS
                or not starts[0].sequence < event.sequence < terminals[0].sequence
            ):
                raise M7HandoffError("M6 家族人工注释顺序或状态不一致")
        for event in freezes:
            payload = event.payload
            body = {
                key: value
                for key, value in payload.items()
                if key not in {"freeze_hash", "frozen", "promotion_allowed"}
            }
            freeze_hash = hashlib.sha256(
                json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            if (
                event.status is not ExperimentStatus.FROZEN
                or event.sequence <= selections[0].sequence
                or payload.get("family_id") != family.family_id
                or payload.get("optimization_result_hash") != result["result_hash"]
                or payload.get("freeze_hash") != freeze_hash
                or payload.get("frozen") is not True
                or payload.get("promotion_allowed") is not False
            ):
                raise M7HandoffError("M6 家族人工冻结未绑定当前结果")
    return hashlib.sha256(
        json.dumps(
            [family.created_event_hash, *[item.event_hash for item in events]],
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def load_m6_handoff(run_id: str) -> M6Handoff:
    """Authenticate one direct-child M6 evidence bundle and rebuild its family."""
    if not isinstance(run_id, str) or not run_id or "/" in run_id or "\\" in run_id:
        raise M7HandoffError("m6_run_id 必须是安全的直接目录名")
    try:
        root = resolve_descendant(_M6_ROOT, run_id)
    except UnsafeWebPath as exc:
        raise M7HandoffError("M6 handoff 路径越界") from exc
    if root.parent != _M6_ROOT.resolve(strict=False) or not root.is_dir() or root.is_symlink():
        raise M7HandoffError("M6 handoff 不存在或不是直接子目录")
    try:
        bundle = verify_evidence_bundle(root)
    except Exception as exc:
        raise M7HandoffError(f"M6 evidence bundle 校验失败: {redact_secrets(exc)}") from exc
    artifact_names = {item.relative_path for item in bundle.artifacts}
    missing = sorted(_REQUIRED_M6_ARTIFACTS - artifact_names)
    if missing:
        raise M7HandoffError("M6 缺少 M7 handoff 证据: " + ", ".join(missing))

    result = _verified_json(bundle, "optimization_result.json")
    if result.get("campaign_identity") is not None:
        raise M7HandoffError(
            "此 M6 已绑定跨运行 campaign；请使用 campaign M7 完整历史入口，不能按单个 family 统计"
        )
    try:
        optimization_result_from_dict(result)
    except (TypeError, ValueError) as exc:
        raise M7HandoffError(f"M6 结果合同或内容哈希校验失败: {redact_secrets(exc)}") from exc
    catalog_raw = _verified_json(bundle, "candidate_manifest.json")
    run_manifest = _verified_json(bundle, "run_manifest.json")
    traces = _verified_json(bundle, "candidate_traces.json")
    if result.get("status") != "candidate_recommended":
        raise M7HandoffError("M6 没有可送入 M7 的推荐候选")
    recommended = result.get("recommended_candidate_id")
    ranked = result.get("ranked_candidate_ids")
    if (
        not isinstance(recommended, str)
        or not isinstance(ranked, list)
        or recommended not in ranked
    ):
        raise M7HandoffError("M6 推荐候选与排名证据不一致")
    catalog: dict[str, Mapping[str, object]] = {}
    for candidate_id, raw in catalog_raw.items():
        if not isinstance(candidate_id, str) or not isinstance(raw, Mapping):
            raise M7HandoffError("candidate_manifest 结构非法")
        catalog[candidate_id] = raw
    outcomes = result.get("outcomes")
    if not isinstance(outcomes, list):
        raise M7HandoffError("M6 outcomes 必须是列表")
    outcome_ids = [
        item.get("candidate_id")
        for item in outcomes
        if isinstance(item, Mapping) and isinstance(item.get("candidate_id"), str)
    ]
    if (
        len(outcome_ids) != len(outcomes)
        or len(set(outcome_ids)) != len(outcome_ids)
        or set(outcome_ids) != set(catalog)
    ):
        raise M7HandoffError("M6 没有记录完整候选家族的评估结果")
    trace_ids = traces.get("candidate_ids")
    if not isinstance(trace_ids, list) or set(trace_ids) != set(catalog):
        raise M7HandoffError("candidate_traces 与 candidate_manifest 家族不一致")
    if traces.get("family_id") != result.get("family_id") or traces.get(
        "result_hash"
    ) != result.get("result_hash"):
        raise M7HandoffError("candidate_traces 与 M6 结果身份不一致")
    validation_observations = _complete_curve_family(traces, catalog)

    curve_evidence = _mapping(run_manifest.get("curve_evidence"), "curve_evidence")
    trace_artifact = next(
        (item for item in bundle.artifacts if item.relative_path == "candidate_traces.json"),
        None,
    )
    if (
        trace_artifact is None
        or curve_evidence.get("path") != "candidate_traces.json"
        or curve_evidence.get("content_hash") != trace_artifact.content_hash
    ):
        raise M7HandoffError("M6 curve_evidence 没有绑定已封存的曲线字节")

    artifacts_by_hash: dict[str, StrategyArtifact] = {}
    parameter_sets: dict[str, list[Mapping[str, object]]] = {}
    for raw in catalog.values():
        artifact_hash = raw.get("artifact_hash")
        parameters = raw.get("parameters")
        if not isinstance(artifact_hash, str) or not isinstance(parameters, Mapping):
            raise M7HandoffError("candidate_manifest artifact/parameters 非法")
        if artifact_hash not in artifacts_by_hash:
            try:
                artifacts_by_hash[artifact_hash] = optimize_svc._load_generated_artifact(
                    artifact_hash
                )
            except Exception as exc:
                raise M7HandoffError(
                    f"M6 artifact {artifact_hash[:12]} 无法重新验证: {redact_secrets(exc)}"
                ) from exc
        if parameters:
            parameter_sets.setdefault(artifact_hash, []).append(parameters)
    try:
        candidates = build_artifact_candidates(
            list(artifacts_by_hash.values()),
            parameter_sets=parameter_sets,
        )
    except Exception as exc:
        raise M7HandoffError(f"M6 候选家族无法重建: {redact_secrets(exc)}") from exc
    if {item.candidate.candidate_id for item in candidates} != set(catalog):
        raise M7HandoffError("重建候选 ID 与封存的 M6 家族不一致")
    if run_manifest.get("run_id") != bundle.manifest.get("run_id"):
        raise M7HandoffError("M6 run/evidence 的授权运行身份不一致")
    family_history_hash = _verify_family_history(result, candidates, run_manifest.get("run_id"))

    contract = _mapping(result.get("run_contract"), "run_contract")
    train = _mapping(contract.get("train_window"), "train_window")
    validation = _mapping(contract.get("validation_window"), "validation_window")
    snapshot = _mapping(result.get("data_snapshot"), "data_snapshot")
    run_snapshot = _mapping(run_manifest.get("data_snapshot"), "run_manifest.data_snapshot")
    evidence_snapshot = _mapping(bundle.manifest.get("data_snapshot"), "evidence.data_snapshot")
    if dict(snapshot) != dict(run_snapshot) or dict(snapshot) != dict(evidence_snapshot):
        raise M7HandoffError("M6 result/run/evidence 的 snapshot 身份不一致")
    execution = _mapping(run_manifest.get("execution_policy"), "execution_policy")
    universe = _mapping(run_manifest.get("universe"), "universe")
    _mapping(contract.get("cost_config"), "run_contract.cost_config")
    _mapping(contract.get("benchmark"), "run_contract.benchmark")
    for field, value in (
        ("train.start", train.get("start")),
        ("validation.end", validation.get("end")),
        ("snapshot_id", snapshot.get("snapshot_id")),
        ("execution_policy.init_cash", execution.get("init_cash")),
        ("execution_policy.warmup_days", execution.get("warmup_days")),
    ):
        if value in (None, ""):
            raise M7HandoffError(f"M6 handoff 缺少 {field}")
    if execution.get("warmup_days") != 365:
        raise M7HandoffError("当前 Web M7 只接受明确记录 365 天预热的 M6 运行")
    if universe.get("mode") == "static_pool":
        source = universe.get("source")
        if not isinstance(source, str) or not source.startswith("named:"):
            raise M7HandoffError("M6 静态股票池没有可重放的命名身份")
        if (
            isinstance(universe.get("member_count"), bool)
            or not isinstance(universe.get("member_count"), int)
            or int(universe["member_count"]) <= 0
            or not isinstance(universe.get("members_hash"), str)
            or len(str(universe["members_hash"])) != 64
        ):
            raise M7HandoffError("M6 静态股票池缺少成员数与成员哈希绑定")
    elif not isinstance(universe.get("index_code"), str) or not isinstance(
        universe.get("schedule_hash"), str
    ):
        raise M7HandoffError("M6 历史指数成分身份缺失")

    blockers_raw = bundle.manifest.get("blockers")
    blockers = tuple(str(item) for item in blockers_raw) if isinstance(blockers_raw, list) else ()
    return M6Handoff(
        run_id=run_id,
        root=root,
        result=result,
        catalog=catalog,
        run_manifest=run_manifest,
        candidates=candidates,
        recommended_candidate_id=recommended,
        validation_observations=validation_observations,
        evidence_manifest_hash=bundle.manifest_hash,
        family_history_hash=family_history_hash,
        blockers=blockers,
    )


async def inspect_handoff(run_id: str) -> dict[str, object]:
    handoff = await asyncio.to_thread(load_m6_handoff, run_id)
    return handoff.public_dict()


async def run(
    job: jobs.Job,
    *,
    handoff: M6Handoff,
    settings: Mapping[str, object],
    data_session: DevDataSession | None,
    authorization: RunAuthorization,
) -> dict[str, object]:
    """Replay an authenticated handoff using only explicitly supplied M7 policy."""
    refreshed = await asyncio.to_thread(load_m6_handoff, handoff.run_id)
    if (
        refreshed.evidence_manifest_hash != handoff.evidence_manifest_hash
        or refreshed.family_history_hash != handoff.family_history_hash
    ):
        raise M7HandoffError("M6 家族证据在 M7 执行前已变化")
    session = require_dev_data_session(data_session, operation="M7 artifact family replay")
    contract = _mapping(handoff.result["run_contract"], "run_contract")
    execution = _mapping(handoff.run_manifest["execution_policy"], "execution_policy")
    universe_manifest = _mapping(handoff.run_manifest["universe"], "universe")
    scenario = handoff.scenario
    if session.context.snapshot_id != scenario["data_snapshot"]:
        raise M7HandoffError("M7 data session 与 M6 snapshot 不一致")

    from src.web.services.backtest import resolve_run_universe

    if universe_manifest.get("mode") == "static_pool":
        source = str(universe_manifest["source"])
        pool_name = source.removeprefix("named:")
        index_universe = None
    else:
        pool_name = None
        index_universe = str(universe_manifest["index_code"])
    pool, pool_source, point_in_time_universe = resolve_run_universe(
        data_session=session,
        start=str(scenario["start"]),
        end=str(scenario["end"]),
        pool_name=pool_name,
        index_universe=index_universe,
    )
    replayed_universe = optimize_svc.universe_manifest(
        point_in_time_universe,
        pool_source,
        pool,
    )
    if replayed_universe != dict(universe_manifest):
        raise M7HandoffError("M7 重放股票池身份与 M6 封存身份不一致")
    costs = _mapping(contract.get("cost_config"), "run_contract.cost_config")
    cost_config = CostConfig(**dict(costs))
    context = BacktestContext(
        pool=pool,
        start=str(scenario["start"]),
        end=str(scenario["end"]),
        train_end=str(_mapping(contract["train_window"], "train_window")["end"]),
        valid_end=str(scenario["end"]),
        warmup_days=int(execution["warmup_days"]),
        cost_cfg=cost_config,
        data_session=session,
        point_in_time_universe=point_in_time_universe,
        signal_price=str(execution["signal_price"]),
        corporate_actions=str(execution["corporate_actions"]),
        unknown_st_policy=str(execution["unknown_st_policy"]),
        max_stale_mark_sessions=int(execution["max_stale_mark_sessions"]),
        init_cash=float(execution["init_cash"]),
    )
    benchmark_identity = _mapping(contract.get("benchmark"), "run_contract.benchmark")
    benchmark = load_sealed_benchmark_series(session, str(benchmark_identity["index_code"]))
    if benchmark.optimization_identity() != dict(benchmark_identity):
        raise M7HandoffError("M7 benchmark 与 M6 封存身份不一致")

    policy = M7ReplayPolicy(
        capacity_aums=tuple(float(item) for item in settings["capacity_aums"]),
        participation_rates=tuple(float(item) for item in settings["participation_rates"]),
        minimum_fill_ratio=float(settings["minimum_fill_ratio"]),
        maximum_capacity_return_degradation=float(settings["maximum_capacity_return_degradation"]),
        cost_stress_multiplier=float(settings["cost_stress_multiplier"]),
        maximum_perturbation_return_degradation=float(
            settings["maximum_perturbation_return_degradation"]
        ),
        maximum_allowed_improvement=float(settings["maximum_allowed_improvement"]),
        n_resamples=int(settings["n_resamples"]),
        expected_block_length=float(settings["expected_block_length"]),
        confidence_level=float(settings["confidence_level"]),
        trading_days_per_year=int(settings["trading_days_per_year"]),
        seed=int(settings["seed"]),
        pbo_blocks=int(settings["pbo_blocks"]),
        pbo_selection_metric=str(settings["pbo_selection_metric"]),
        pbo_max_combinations=int(settings["pbo_max_combinations"]),
        maximum_family_reality_check_p_value=float(
            settings["maximum_family_reality_check_p_value"]
        ),
        maximum_pbo_probability=float(settings["maximum_pbo_probability"]),
        minimum_deflated_sharpe_probability=float(settings["minimum_deflated_sharpe_probability"]),
        max_total_replays=int(settings["max_total_replays"]),
    )
    await job.send_log(
        f"M7 开始：M6 family={str(handoff.result['family_id'])[:12]}，"
        f"candidate={handoff.recommended_candidate_id[:12]}，Locked OOS capability=NOT_INJECTED"
    )
    expected_replays = (
        len(handoff.candidates) + 2 + len(policy.capacity_aums) * len(policy.participation_rates)
    )
    await job.send_progress(0, expected_replays, label="M7 runner replay 与统计计算")
    replay = await asyncio.to_thread(
        run_m7_artifact_replay,
        candidates=handoff.candidates,
        selected_candidate_id=handoff.recommended_candidate_id,
        context=context,
        benchmark=benchmark,
        policy=policy,
    )
    refreshed = await asyncio.to_thread(load_m6_handoff, handoff.run_id)
    if (
        refreshed.evidence_manifest_hash != handoff.evidence_manifest_hash
        or refreshed.family_history_hash != handoff.family_history_hash
    ):
        raise M7HandoffError("M6 家族证据在 M7 执行中已变化，不能封存统计结论")
    await job.send_progress(expected_replays, expected_replays, label="M7 证据聚合完成")
    payload: dict[str, object] = {
        "schema_version": "quantfactory.web-m7-artifact-replay.v1",
        "credibility": "EXPERIMENTAL",
        "research_ready": False,
        "run_id": authorization.run_id,
        "source_m6": {
            "run_id": handoff.run_id,
            "family_id": handoff.result["family_id"],
            "result_hash": handoff.result["result_hash"],
            "evidence_manifest_hash": handoff.evidence_manifest_hash,
            "family_history_hash": handoff.family_history_hash,
        },
        "run_config": {
            **scenario,
            "benchmark_index": benchmark.index_code,
            "universe": universe_manifest,
            "pool_source": pool_source,
            "candidate_ids": sorted(handoff.catalog),
            "selected_candidate": handoff.recommended_candidate_id,
            "execution_policy": dict(execution),
            "baseline_cost": dict(costs),
            "m7_policy": policy.to_dict(),
        },
        "data_session": session.to_manifest_dict(),
        "universe": (
            point_in_time_universe.diagnostics()
            if point_in_time_universe is not None
            else {"mode": "static_pool", "source": pool_source}
        ),
        "benchmark": benchmark.diagnostics(),
        **replay,
        "blockers": sorted(
            {
                "locked_oos_not_evaluated",
                "m7_is_development_evidence_only",
                *handoff.blockers,
                *benchmark.research_blockers,
                *(getattr(point_in_time_universe, "research_blockers", ()) or ()),
            }
        ),
    }
    payload["replay_hash"] = hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    _M7_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    run_name = f"{timestamp}_{authorization.run_id[:12]}"
    out_dir = _M7_ROOT / run_name
    out_dir.mkdir(parents=False, exist_ok=False)
    target = out_dir / "m7_result.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    gate = _mapping(replay["m7_gate"], "m7_gate")
    observed = _mapping(gate.get("observed"), "m7_gate.observed")
    evidence = seal_evidence_bundle(
        out_dir,
        run_id=authorization.run_id,
        credibility="EXPERIMENTAL",
        run_config=_mapping(payload["run_config"], "run_config"),
        data_snapshot=session.to_manifest_dict(),
        strategy={
            "artifact_type": "m7_replayed_m6_family",
            "source_m6": payload["source_m6"],
            "candidate_ids": sorted(handoff.catalog),
            "selected_candidate_id": handoff.recommended_candidate_id,
        },
        environment=runtime_environment_identity(),
        metrics={
            "family_reality_check_p_value": observed.get("family_reality_check_p_value"),
            "pbo_probability": observed.get("pbo_probability"),
            "deflated_sharpe_probability": observed.get("deflated_sharpe_probability"),
        },
        blockers=tuple(str(item) for item in payload["blockers"]),
    )
    await job.send_artifact("m7_result", str(target), run_id=run_name)
    await job.send_log(f"M7 完成：status={gate['status']}，research_ready=false")
    return {
        "run_id": run_name,
        "result_url": f"/reports/{target.relative_to(REPORTS_DIR)}",
        "source_m6": payload["source_m6"],
        "m7_gate": replay["m7_gate"],
        "family_statistics": replay["family_statistics"],
        "pbo": replay["pbo"],
        "perturbation": replay["perturbation"],
        "capacity_surface": replay["capacity_surface"],
        "replay_count": replay["replay_count"],
        "replay_hash": payload["replay_hash"],
        "evidence_manifest_hash": evidence.manifest_hash,
        "evidence_replay_hash": evidence.replay_hash,
        "credibility": "EXPERIMENTAL",
        "research_ready": False,
        "locked_oos_access": "NOT_INJECTED",
        "blockers": payload["blockers"],
    }


__all__ = ["M6Handoff", "M7HandoffError", "inspect_handoff", "load_m6_handoff", "run"]
