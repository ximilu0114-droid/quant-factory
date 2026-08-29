"""参数寻优 + AI 迭代服务。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.backtest.costs import CostConfig
from src.data_access import DateWindow, DevDataSession
from src.data_layer.benchmark import load_sealed_benchmark_series
from src.evaluation.evidence import (
    runtime_environment_identity,
    seal_evidence_bundle,
    strategy_identity,
)
from src.evaluation.m6_report import render_m6_html_report
from src.experiments import ExperimentRegistry
from src.optimization.m6 import build_artifact_candidates, run_strategy_family_optimization
from src.optimization.orchestrator import (
    MetricConstraint,
    MetricObjective,
    OptimizationBudget,
    OptimizationRunContract,
    ParameterRelation,
)
from src.optimization.param_opt import BacktestContext
from src.research_protocol import RunAuthorization
from src.strategy_factory.artifact import StrategyArtifact, strategy_artifact_from_dict
from src.utils.paths import BACKTEST_REPORTS_DIR, EXPERIMENT_REGISTRY_PATH, REPORTS_DIR
from src.utils.redaction import redact_secrets
from src.web import jobs
from src.web.services._data_access import require_dev_data_session

_GENERATED_ARTIFACTS_DIR = REPORTS_DIR / "generate" / "artifacts"
_MAX_ARTIFACT_INVENTORY = 256
_MAX_DISPLAY_NAME_REPORTS = 512
_MAX_INVENTORY_JSON_BYTES = 2_000_000


def _reject_constant(value: str) -> None:
    raise ValueError(f"JSON 禁止非有限常量: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 含重复 key: {key}")
        result[key] = value
    return result


def _strict_json_file(path: Path) -> object:
    if path.stat().st_size > _MAX_INVENTORY_JSON_BYTES:
        raise ValueError(f"JSON 超过 Web 有界读取上限: {path.name}")
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _load_generated_artifact(artifact_hash: str) -> StrategyArtifact:
    if len(artifact_hash) != 64 or any(char not in "0123456789abcdef" for char in artifact_hash):
        raise ValueError("artifact_hash 必须是小写 SHA-256")
    directory = _GENERATED_ARTIFACTS_DIR / artifact_hash
    artifact_file = directory / "strategy_artifact.json"
    if directory.is_symlink() or artifact_file.is_symlink() or not artifact_file.is_file():
        raise ValueError(f"找不到已验证的 StrategyArtifact: {artifact_hash}")
    expected = _GENERATED_ARTIFACTS_DIR.resolve(strict=False)
    if expected not in artifact_file.resolve(strict=True).parents:
        raise ValueError("StrategyArtifact 路径越界")
    raw = _strict_json_file(artifact_file)
    if not isinstance(raw, dict):
        raise TypeError("StrategyArtifact 文件顶层必须是对象")
    payload = raw.get("strategy_artifact", raw)
    if not isinstance(payload, Mapping):
        raise TypeError("StrategyArtifact payload 非法")
    artifact = strategy_artifact_from_dict(payload)
    if artifact.artifact_hash != artifact_hash:
        raise ValueError("StrategyArtifact 目录名与内容哈希不一致")
    return artifact


def _artifact_display_names() -> dict[str, str]:
    """Recover owner-facing names from bounded generated backtest summaries."""
    selected: dict[str, tuple[float, str]] = {}
    if not BACKTEST_REPORTS_DIR.is_dir() or BACKTEST_REPORTS_DIR.is_symlink():
        return {}
    seen = 0
    for root, directories, filenames in os.walk(BACKTEST_REPORTS_DIR, followlinks=False):
        directories[:] = [name for name in directories if not (Path(root) / name).is_symlink()]
        if "summary.json" not in filenames:
            continue
        seen += 1
        if seen > _MAX_DISPLAY_NAME_REPORTS:
            break
        path = Path(root) / "summary.json"
        if path.is_symlink():
            continue
        try:
            raw = _strict_json_file(path)
            if not isinstance(raw, dict):
                continue
            artifact_hash = raw.get("strategy_artifact_hash")
            display_name = raw.get("display_name")
            if not isinstance(artifact_hash, str) or not isinstance(display_name, str):
                continue
            if not display_name.strip():
                continue
            mtime = path.stat().st_mtime
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        previous = selected.get(artifact_hash)
        if previous is None or mtime > previous[0]:
            selected[artifact_hash] = (mtime, display_name.strip())
    return {artifact_hash: value[1] for artifact_hash, value in selected.items()}


async def list_artifacts() -> dict[str, object]:
    """List only validated immutable artifacts from the bounded local inventory."""
    names = _artifact_display_names()
    items: list[dict[str, object]] = []
    if _GENERATED_ARTIFACTS_DIR.is_dir() and not _GENERATED_ARTIFACTS_DIR.is_symlink():
        directories = sorted(
            (
                item
                for item in _GENERATED_ARTIFACTS_DIR.iterdir()
                if item.is_dir() and not item.is_symlink()
            ),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )[:_MAX_ARTIFACT_INVENTORY]
        for directory in directories:
            if directory.is_symlink():
                continue
            try:
                artifact = _load_generated_artifact(directory.name)
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                continue
            contract = artifact.contract
            items.append(
                {
                    "artifact_hash": artifact.artifact_hash,
                    "display_name": names.get(
                        artifact.artifact_hash,
                        f"artifact-{artifact.artifact_hash[:12]}",
                    ),
                    "form": artifact.form,
                    "backend": artifact.backend,
                    "model": artifact.model,
                    "credibility": artifact.credibility,
                    "parameter_constraints": dict(contract.parameter_constraints),
                    "contract": {
                        "max_signal_lookback_sessions": contract.max_signal_lookback_sessions,
                        "rebalance_every_sessions": contract.rebalance_every_sessions,
                        "max_holding_sessions": contract.max_holding_sessions,
                        "selection_count": contract.selection_count,
                        "signal_time": contract.signal_time,
                        "execution_time": contract.execution_time,
                    },
                }
            )
    return {
        "artifacts": items,
        "n": len(items),
        "inventory_limit": _MAX_ARTIFACT_INVENTORY,
        "selection_contract": (
            "func/expr 每个 artifact 是一个固定代码候选；"
            "class 只能使用 artifact 声明边界内的显式参数组"
        ),
    }


def _family_hash(candidate_ids: list[str]) -> str:
    encoded = json.dumps(
        sorted(candidate_ids),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def universe_manifest(
    universe: object | None,
    pool_source: str,
    pool: list[str],
) -> dict[str, object]:
    """Bind PIT schedule or the exact static member set used by one M6 run."""
    if universe is not None and hasattr(universe, "diagnostics"):
        diagnostics = universe.diagnostics()
        if isinstance(diagnostics, dict):
            return diagnostics
    if not pool or any(not isinstance(code, str) or not code for code in pool):
        raise ValueError("静态股票池必须是非空代码列表")
    normalized = sorted(set(pool))
    if len(normalized) != len(pool):
        raise ValueError("静态股票池不得包含重复代码")
    member_payload = json.dumps(
        normalized,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return {
        "mode": "static_pool",
        "source": pool_source,
        "member_count": len(normalized),
        "members_hash": hashlib.sha256(member_payload).hexdigest(),
    }


async def artifact_family(
    job: jobs.Job,
    *,
    artifacts: list[dict[str, object]],
    train_end: str,
    validation_start: str,
    benchmark_index: str,
    objective_metric: str,
    objective_direction: str,
    constraints: list[dict[str, object]],
    relations: list[dict[str, str]],
    seed: int,
    budget: dict[str, object],
    start: str,
    end: str,
    cash: float,
    pool_name: str | None = None,
    index_universe: str | None = None,
    signal_price: str = "adjusted",
    corporate_actions: str = "strict",
    unknown_st_policy: str = "block",
    max_stale_mark_sessions: int = 20,
    costs: dict[str, object] | None = None,
    data_session: DevDataSession | None = None,
    authorization: RunAuthorization | None = None,
    **_: object,
) -> dict[str, object]:
    """Run the canonical bounded M6 path over owner-selected immutable artifacts."""
    session = require_dev_data_session(data_session, operation="M6 artifact optimization")
    if authorization is None:
        raise ValueError("M6 Web 运行缺少显式 authorization")

    await job.send_log("正在核验候选 artifact、DEV snapshot 与基准身份")
    loaded_artifacts: list[StrategyArtifact] = []
    parameter_sets: dict[str, list[dict[str, object]]] = {}
    for selection in artifacts:
        artifact_hash = str(selection["artifact_hash"])
        loaded_artifacts.append(_load_generated_artifact(artifact_hash))
        raw_sets = selection.get("parameter_sets")
        if raw_sets is not None:
            if not isinstance(raw_sets, list) or any(
                not isinstance(item, dict) for item in raw_sets
            ):
                raise ValueError("parameter_sets 必须是对象数组")
            parameter_sets[artifact_hash] = raw_sets

    candidates = build_artifact_candidates(
        loaded_artifacts,
        parameter_sets=parameter_sets,
    )
    if len(candidates) < 2:
        raise ValueError(
            "优化至少需要 2 个预先声明的候选："
            "请选择至少两个 func/expr artifact，"
            "或为带参数的 class artifact 提供至少两组参数。"
        )

    requested_budget = OptimizationBudget(**budget)
    if len(candidates) > requested_budget.max_family_size:
        raise ValueError(
            f"实际候选数 {len(candidates)} 超过 max_family_size="
            f"{requested_budget.max_family_size}"
        )

    from src.web.services.backtest import resolve_run_universe

    pool, pool_source, point_in_time_universe = resolve_run_universe(
        data_session=session,
        start=start,
        end=end,
        pool_name=pool_name,
        index_universe=index_universe,
    )
    bound_universe = universe_manifest(point_in_time_universe, pool_source, pool)
    cost_values = dict(costs or {})
    cost_cfg = CostConfig(
        commission_rate=cost_values.get("commission_rate", 0.00015),
        commission_min=cost_values.get("commission_min", 5.0),
        stamp_tax_mode=cost_values.get("stamp_tax_mode", "historical"),
        stamp_tax_rate=cost_values.get("stamp_tax_rate", 0.001),
        transfer_fee_mode=cost_values.get("transfer_fee_mode", "historical"),
        transfer_fee_rate=cost_values.get("transfer_fee_rate", 0.00001),
        slippage_rate=cost_values.get("slippage_rate", 0.001),
        impact_rate=cost_values.get("impact_rate", 0.0),
        volume_participation=cost_values.get("volume_participation", 0.10),
        volume_reference=cost_values.get("volume_reference", "previous_day"),
        trade_unit=100,
    )
    context = BacktestContext(
        pool=pool,
        start=start,
        end=end,
        train_end=train_end,
        valid_end=end,
        warmup_days=365,
        cost_cfg=cost_cfg,
        data_session=session,
        point_in_time_universe=point_in_time_universe,
        signal_price=signal_price,
        corporate_actions=corporate_actions,
        unknown_st_policy=unknown_st_policy,
        max_stale_mark_sessions=max_stale_mark_sessions,
        init_cash=cash,
    )
    benchmark = load_sealed_benchmark_series(session, benchmark_index)
    candidate_ids = [item.candidate.candidate_id for item in candidates]
    execution_policy = {
        "signal_price": signal_price,
        "corporate_actions": corporate_actions,
        "unknown_st_policy": unknown_st_policy,
        "max_stale_mark_sessions": max_stale_mark_sessions,
        "init_cash": cash,
        "warmup_days": 365,
    }
    run_contract = OptimizationRunContract(
        train_window=DateWindow(start, train_end),
        validation_window=DateWindow(validation_start, end),
        cost_config=asdict(cost_cfg),
        benchmark=benchmark.optimization_identity(),
        strategy_family={
            "candidate_ids": sorted(candidate_ids),
            "definition_hash": _family_hash(candidate_ids),
            "execution_policy": execution_policy,
        },
        seed=seed,
    )
    objective = MetricObjective(objective_metric, objective_direction)
    hard_constraints = tuple(MetricConstraint(**item) for item in constraints)
    parameter_relations = tuple(ParameterRelation(**item) for item in relations)
    registry = ExperimentRegistry(EXPERIMENT_REGISTRY_PATH)

    await job.send_progress(0, len(candidates), label="M6 候选评估")
    await job.send_log(
        f"已封存候选家族：{len(candidates)} 个候选，"
        f"train={start}~{train_end}，validation={validation_start}~{end}"
    )

    curve_traces: dict[str, dict[str, Mapping[str, object]]] = {}

    def capture_curve(
        candidate_id: str,
        stage: str,
        trace: Mapping[str, object],
    ) -> None:
        if candidate_id not in candidate_ids:
            raise ValueError("M6 curve trace 引用了家族外候选")
        if stage not in {"train", "validation"}:
            raise ValueError("M6 curve trace stage 非法")
        stages = curve_traces.setdefault(candidate_id, {})
        if stage in stages:
            raise ValueError("M6 curve trace stage 重复")
        stages[stage] = dict(trace)

    result = await asyncio.to_thread(
        run_strategy_family_optimization,
        candidates=candidates,
        context=context,
        run_contract=run_contract,
        objective=objective,
        constraints=hard_constraints,
        parameter_relations=parameter_relations,
        budget=requested_budget,
        benchmark=benchmark,
        experiment_registry=registry,
        experiment_context=session.context,
        trace_sink=capture_curve,
    )
    await job.send_progress(len(result.outcomes), len(candidates), label="M6 评估完成")

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    out_dir = (
        REPORTS_DIR / "optimize" / "m6_orchestrated" / f"{timestamp}_{authorization.run_id[:12]}"
    )
    out_dir.mkdir(parents=True, exist_ok=False)
    names = _artifact_display_names()
    artifact_by_hash = {artifact.artifact_hash: artifact for artifact in loaded_artifacts}
    candidate_catalog: dict[str, dict[str, object]] = {}
    for item in candidates:
        payload = dict(item.candidate.payload)
        artifact_hash = str(payload["artifact_hash"])
        artifact = artifact_by_hash[artifact_hash]
        candidate_catalog[item.candidate.candidate_id] = {
            "artifact_hash": artifact_hash,
            "display_name": names.get(artifact_hash, f"artifact-{artifact_hash[:12]}"),
            "form": artifact.form,
            "model": artifact.model,
            "parameters": dict(item.candidate.parameters),
        }

    result_payload = result.to_dict()
    (out_dir / "optimization_result.json").write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "candidate_manifest.json").write_text(
        json.dumps(candidate_catalog, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    recommended = next(
        (
            outcome
            for outcome in result.outcomes
            if outcome.candidate_id == result.recommended_candidate_id
        ),
        None,
    )
    blockers = tuple(
        sorted(
            {
                "M0_M4_research_promotion_gates_incomplete",
                "locked_oos_promotion_forbidden",
                *benchmark.research_blockers,
                *(getattr(point_in_time_universe, "research_blockers", ()) or ()),
            }
        )
    )
    trace_payload = {
        "schema_version": "quantfactory.web-m6-curves.v1",
        "family_id": result.family_id,
        "result_hash": result.result_hash,
        "candidate_ids": sorted(candidate_ids),
        "traces": curve_traces,
    }
    trace_text = (
        json.dumps(
            trace_payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    trace_hash = hashlib.sha256(trace_text.encode("utf-8")).hexdigest()
    (out_dir / "candidate_traces.json").write_text(
        trace_text,
        encoding="utf-8",
    )
    run_manifest = {
        "schema_version": "quantfactory.web-m6-run.v1",
        **authorization.to_dict(),
        "credibility": "EXPERIMENTAL",
        "promotion_allowed": False,
        "data_snapshot": session.to_manifest_dict(),
        "objective": objective.to_dict(),
        "constraints": [item.to_dict() for item in hard_constraints],
        "relations": [item.to_dict() for item in parameter_relations],
        "budget": requested_budget.to_dict(),
        "execution_policy": execution_policy,
        "benchmark": benchmark.diagnostics(),
        "universe": bound_universe,
        "curve_evidence": {
            "path": "candidate_traces.json",
            "content_hash": trace_hash,
            "normalization": "first_observation_equals_1.0",
            "stages": ["train", "validation"],
        },
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "report.html").write_text(
        render_m6_html_report(
            result=result_payload,
            candidate_catalog=candidate_catalog,
            traces=curve_traces,
            run_manifest=run_manifest,
            blockers=blockers,
        ),
        encoding="utf-8",
    )
    evidence = seal_evidence_bundle(
        out_dir,
        run_id=authorization.run_id,
        credibility="EXPERIMENTAL",
        run_config={
            "operation": "web_m6_bounded_artifact_optimization",
            "family_id": result.family_id,
            "result_hash": result.result_hash,
            "objective": objective.to_dict(),
            "constraints": [item.to_dict() for item in hard_constraints],
            "relations": [item.to_dict() for item in parameter_relations],
            "budget": requested_budget.to_dict(),
            "execution_policy": execution_policy,
            "benchmark": benchmark.diagnostics(),
            "universe": bound_universe,
        },
        data_snapshot=session.to_manifest_dict(),
        strategy={
            "artifact_type": "m6_candidate_family",
            "candidate_ids": sorted(candidate_ids),
            "recommended_candidate_id": result.recommended_candidate_id,
        },
        environment=runtime_environment_identity(),
        metrics=(dict(recommended.validation_metrics) if recommended is not None else {}),
        blockers=blockers,
    )
    await job.send_artifact(
        "optimization_result",
        str(out_dir / "optimization_result.json"),
        run_id=out_dir.name,
    )
    await job.send_artifact(
        "optimization_report",
        str(out_dir / "report.html"),
        run_id=out_dir.name,
    )
    await job.send_log(
        "M6 完成："
        + (
            f"推荐候选 {result.recommended_candidate_id[:12]}"
            if result.recommended_candidate_id
            else "没有候选通过显式硬约束"
        )
    )
    report_dir = str(out_dir.relative_to(REPORTS_DIR))
    return {
        **result_payload,
        "run_id": out_dir.name,
        "report_dir": report_dir,
        "report_url": f"/reports/{report_dir}/report.html",
        "curve_evidence_hash": trace_hash,
        "candidate_catalog": candidate_catalog,
        "objective": objective.to_dict(),
        "constraints": [item.to_dict() for item in hard_constraints],
        "budget": requested_budget.to_dict(),
        "evidence_manifest_hash": evidence.manifest_hash,
        "evidence_replay_hash": evidence.replay_hash,
        "credibility": "EXPERIMENTAL",
        "promotion_allowed": False,
        "blockers": list(blockers),
    }


# ============= 参数寻优 =============


async def param(
    job: jobs.Job,
    *,
    strategy: str = "double_ma",
    mode: str = "tpe",
    trials: int = 30,
    objective: str = "sharpe",
    seed: int = 42,
    train_end: str = "",
    valid_end: str = "",
    start: str = "2024-01-02",
    end: str = "2024-12-31",
    pool: list[str] | None = None,
    pool_name: str | None = None,
    pool_csv: str | None = None,
    warmup_days: int = 365,
    slippage: float = 0.001,
    cost_overrides: dict | None = None,
    grid: dict[str, list[Any]] | None = None,
    data_session: DevDataSession | None = None,
    **_: dict,
) -> dict:
    session = require_dev_data_session(data_session, operation="parameter optimization")
    from src.backtest.costs import CostConfig
    from src.data_layer.universe import get_default_universe
    from src.optimization.param_opt import (
        BacktestContext,
        IntRange,
        StrategySpec,
        make_default_train_end,
        optimize,
        optimize_grid,
        save_opt_result,
    )

    # 多股票池解析
    from src.web.services.backtest import resolve_effective_pool

    codes, _source = resolve_effective_pool(
        pool=pool,
        pool_name=pool_name,
        pool_csv=pool_csv,
    )
    if codes is None:
        codes = get_default_universe()
    if not codes:
        raise ValueError(
            "无法运行：未指定股票池且默认 universe 为空。"
            "请配置 data/universe/default.csv 或显式传 pool_name / pool_csv / pool"
        )
    pool = codes
    cost_kwargs = {"slippage_rate": slippage, "trade_unit": 100, "volume_participation": 0.10}
    if cost_overrides:
        cost_kwargs.update(cost_overrides)
    cost_cfg = CostConfig(**cost_kwargs)

    if strategy == "double_ma":
        from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy

        spec = StrategySpec(
            name="double_ma",
            strategy_cls=DoubleMAStrategy,
            space={
                "short_window": IntRange(3, 30),
                "long_window": IntRange(10, 60),
                "top_n": IntRange(2, 8),
            },
            fixed_params={"weight_per_stock": 0.2},
        )
    else:
        await job.send_error(f"未知策略: {strategy}")
        return {"error": f"未知策略: {strategy}"}

    await job.send_log(
        f"开始参数寻优：strategy={strategy}, mode={mode}, "
        f"trials={trials}, objective={objective}"
    )

    context = BacktestContext(
        pool=pool,
        start=start,
        end=end,
        train_end=train_end or make_default_train_end(start, end),
        valid_end=valid_end or end,
        warmup_days=warmup_days,
        cost_cfg=cost_cfg,
        data_session=session,
    )
    experiment_registry = ExperimentRegistry(EXPERIMENT_REGISTRY_PATH)

    out_dir = (
        REPORTS_DIR
        / "optimize"
        / f"param_{strategy}"
        / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    def _run_sync():
        if mode == "grid":
            return optimize_grid(
                spec,
                context,
                grid=grid or {"short_window": [5, 10, 20], "top_n": [3, 5]},
                objective=objective,
                train_end=train_end or None,
                valid_end=valid_end or None,
                experiment_registry=experiment_registry,
                experiment_context=session.context,
            )
        return optimize(
            spec,
            context,
            n_trials=trials,
            objective=objective,
            sampler="tpe",
            seed=seed,
            train_end=train_end or None,
            valid_end=valid_end or None,
            study_path=str(out_dir / "optuna.db"),
            experiment_registry=experiment_registry,
            experiment_context=session.context,
        )

    await job.send_progress(0, 1, label="寻优中")
    try:
        result = await asyncio.to_thread(_run_sync)
    except Exception as exc:  # noqa: BLE001
        safe_error = redact_secrets(exc)
        await job.send_error(f"寻优失败: {safe_error}")
        return {"error": safe_error}

    save_opt_result(result, out_dir / "opt_result.json")
    evidence = seal_evidence_bundle(
        out_dir,
        run_id=session.context.run_id,
        credibility="DEMO",
        run_config={
            "operation": "web_parameter_optimization",
            "strategy": strategy,
            "mode": mode,
            "objective": objective,
            "seed": seed,
            "trials": trials if mode == "tpe" else None,
            "grid": grid if mode == "grid" else None,
            "window": {
                "start": start,
                "end": end,
                "train_end": train_end or context.train_end,
                "valid_end": valid_end or context.valid_end,
                "warmup_days": warmup_days,
            },
            "cost_config": asdict(cost_cfg),
            "family_id": result.family_id,
        },
        data_snapshot=session.to_manifest_dict(),
        strategy=strategy_identity(spec.strategy_cls, registry_name=spec.name),
        environment=runtime_environment_identity(),
        metrics={
            "best_value": result.best_value,
            **{f"train.{key}": value for key, value in result.best_train_metrics.items()},
            **{f"valid.{key}": value for key, value in (result.best_valid_metrics or {}).items()},
        },
        blockers=(
            "benchmark_not_provided",
            "nested_walk_forward_not_implemented",
            "locked_oos_promotion_forbidden",
        ),
    )
    await job.send_progress(1, 1, label="完成")
    await job.send_artifact("optimize_dir", str(out_dir), run_id=out_dir.name)
    rel = str(out_dir.relative_to(REPORTS_DIR))
    await job.send_log(
        f"✅ 寻优完成：best params={result.best_params}, " f"best value={result.best_value:.4f}"
    )
    return {
        "run_id": out_dir.name,
        "report_dir": rel,
        "best_params": result.best_params,
        "best_value": result.best_value,
        "best_train_metrics": result.best_train_metrics,
        "best_valid_metrics": result.best_valid_metrics,
        "n_trials": result.n_trials,
        "family_id": result.family_id,
        "evidence_manifest_hash": evidence.manifest_hash,
        "evidence_replay_hash": evidence.replay_hash,
        "trials": [
            {
                "number": t.number,
                "params": t.params,
                "train_metrics": t.train_metrics,
                "error": t.error,
            }
            for t in result.trials
        ],
    }


# ============= AI 代码迭代 =============


async def code_iter(
    job: jobs.Job,
    *,
    initial_code: str = "",
    code_file: str = "",
    form: str = "func",
    user_request: str = "",
    backend: str = "mock",
    rounds: int = 3,
    accept_criterion: str = "sharpe",
    min_improvement: float = 0.0,
    top_n: int = 5,
    pool: list[str] | None = None,
    pool_name: str | None = None,
    pool_csv: str | None = None,
    start: str = "2024-01-02",
    end: str = "2024-12-31",
    warmup_days: int = 120,
    cash: float = 1_000_000.0,
    data_session: DevDataSession | None = None,
    **_: dict,
) -> dict:
    session = require_dev_data_session(data_session, operation="code optimization")
    from src.data_layer.universe import get_default_universe
    from src.optimization.code_iter import iterate_strategy, save_iter_result

    if not initial_code and code_file:
        initial_code = Path(code_file).read_text(encoding="utf-8")
    if not initial_code.strip():
        await job.send_error("initial_code 和 code_file 都为空")
        return {"error": "缺少初始代码"}
    # 多股票池解析
    from src.web.services.backtest import resolve_effective_pool

    codes, _source = resolve_effective_pool(
        pool=pool,
        pool_name=pool_name,
        pool_csv=pool_csv,
    )
    if codes is None:
        codes = get_default_universe()
    if not codes:
        raise ValueError(
            "无法运行：未指定股票池且默认 universe 为空。"
            "请配置 data/universe/default.csv 或显式传 pool_name / pool_csv / pool"
        )
    pool = codes

    await job.send_log(f"开始 AI 代码迭代：form={form}, backend={backend}, rounds={rounds}")
    experiment_registry = ExperimentRegistry(EXPERIMENT_REGISTRY_PATH)

    # 包装 iterate_strategy 让它发 stream/metric
    def _run_sync():
        from src.strategy_factory.llm_client import create_client

        client = create_client(backend)
        if hasattr(client, "set_form"):
            client.set_form(form)
        return iterate_strategy(
            initial_code=initial_code,
            form=form,  # type: ignore[arg-type]
            user_request=user_request,
            pool=pool,
            start=start,
            end=end,
            warmup_days=warmup_days,
            init_cash=cash,
            backend=backend,
            n_rounds=rounds,
            accept_criterion=accept_criterion,  # type: ignore[arg-type]
            min_improvement=min_improvement,
            top_n=top_n,
            client=client,
            data_session=session,
            experiment_registry=experiment_registry,
            experiment_context=session.context,
        )

    out_dir = (
        REPORTS_DIR
        / "optimize"
        / f"code_iter_{form}"
        / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    await job.send_progress(0, rounds, label="基线回测")
    try:
        result = await asyncio.to_thread(_run_sync)
    except Exception as exc:  # noqa: BLE001
        safe_error = redact_secrets(exc)
        await job.send_error(f"迭代失败: {safe_error}")
        return {"error": safe_error}

    save_iter_result(result, out_dir / "code_iter_result.json")
    (out_dir / "final_code.py").write_text(result.final_code, encoding="utf-8")
    (out_dir / "initial_code.py").write_text(result.initial_code, encoding="utf-8")
    evidence = seal_evidence_bundle(
        out_dir,
        run_id=session.context.run_id,
        credibility="DEMO",
        run_config={
            "operation": "web_code_iteration",
            "form": form,
            "user_request": user_request,
            "backend": backend,
            "rounds": rounds,
            "accept_criterion": accept_criterion,
            "min_improvement": min_improvement,
            "top_n": top_n,
            "window": {"start": start, "end": end, "warmup_days": warmup_days},
            "family_id": result.family_id,
        },
        data_snapshot=session.to_manifest_dict(),
        strategy={
            "artifact_type": f"generated_{form}",
            "initial_code_hash": hashlib.sha256(result.initial_code.encode("utf-8")).hexdigest(),
            "final_code_hash": hashlib.sha256(result.final_code.encode("utf-8")).hexdigest(),
            "family_id": result.family_id,
            "transitive_dependency_capture": "NOT_IMPLEMENTED",
        },
        environment=runtime_environment_identity(),
        metrics={
            "initial_value": result.initial_value,
            "final_value": result.final_value,
        },
        blockers=(
            "code_sandbox_not_certified",
            "benchmark_not_provided",
            "nested_walk_forward_not_implemented",
            "locked_oos_promotion_forbidden",
        ),
    )

    rel = str(out_dir.relative_to(REPORTS_DIR))
    await job.send_artifact("code_iter_dir", str(out_dir), run_id=out_dir.name)
    await job.send_progress(rounds, rounds, label="完成")
    await job.send_log(
        f"✅ 迭代完成：initial={result.initial_value:.4f}, " f"final={result.final_value:.4f}"
    )
    return {
        "run_id": out_dir.name,
        "report_dir": rel,
        "initial_code": result.initial_code,
        "final_code": result.final_code,
        "initial_value": result.initial_value,
        "final_value": result.final_value,
        "family_id": result.family_id,
        "evidence_manifest_hash": evidence.manifest_hash,
        "evidence_replay_hash": evidence.replay_hash,
        "rounds": [
            {
                "round": r.round,
                "accepted": r.accepted,
                "improvement": r.improvement,
                "metrics": r.metrics,
                "validation_error": r.validation_error,
                "llm_error": r.llm_error,
                "backtest_error": r.backtest_error,
            }
            for r in result.rounds
        ],
    }
