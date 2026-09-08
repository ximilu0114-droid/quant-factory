"""双重优化 CLI（参数寻优 + AI 代码迭代）。

用法:
    # 参数寻优（TPE 贝叶斯）
    python -m cli.optimize param \\
        --strategy double_ma \\
        --trials 30 \\
        --train-end 2024-09-30 \\
        --valid-end 2024-12-31

    # 参数寻优（网格）
    python -m cli.optimize param \\
        --strategy double_ma \\
        --mode grid \\
        --grid-json path/to/grid.json

    # AI 代码迭代
    python -m cli.optimize code-iter \\
        --code-file path/to/initial.py \\
        --form func \\
        --request "5 日动量" \\
        --rounds 3 \\
        --backend mock
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

# 让 `from src.xxx import ...` 能工作
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from loguru import logger

from cli._research_gate import (
    add_context_to_json,
    add_data_snapshot_args,
    add_run_gate_args,
    preflight,
    write_run_manifest,
)
from src.backtest.core_contract import CORE_EXECUTION_CONTRACT
from src.backtest.costs import CostConfig
from src.data_access import DateWindow, DevDataSession, open_runtime_dev_session
from src.data_layer.benchmark import (
    BenchmarkDataError,
    attest_benchmark_semantics,
    bind_owner_benchmark_semantics_approval,
    load_sealed_benchmark_series,
)
from src.data_layer.index_universe import (
    PointInTimeIndexUniverse,
    load_point_in_time_index_universe,
)
from src.data_layer.universe import get_default_universe, load_universe_from_csv
from src.evaluation.evidence import (
    runtime_environment_identity,
    seal_evidence_bundle,
    strategy_identity,
)
from src.experiments import ExperimentRegistry
from src.optimization.code_iter import (
    CodeIterResult,
    iterate_strategy,
    save_iter_result,
)
from src.optimization.code_iter import (
    summarize as summarize_iter,
)
from src.optimization.m6 import (
    build_artifact_candidates,
    build_parameter_grid_candidates,
    run_strategy_family_optimization,
)
from src.optimization.orchestrator import (
    MetricConstraint,
    MetricObjective,
    OptimizationBudget,
    OptimizationRunContract,
    ParameterRelation,
    freeze_optimization_candidate,
)
from src.optimization.param_opt import (
    BacktestContext,
    IntRange,
    OptResult,
    StrategySpec,
    optimize,
    optimize_grid,
    save_opt_result,
)
from src.optimization.param_opt import (
    summarize as summarize_opt,
)
from src.research_protocol import RunAuthorization, RunPurpose
from src.strategy_factory.artifact import strategy_artifact_from_dict
from src.strategy_factory.registry.baselines.double_ma import DoubleMAStrategy
from src.utils.paths import (
    DEV_SNAPSHOTS_DIR,
    EXPERIMENT_REGISTRY_PATH,
    REPORTS_DIR,
    ensure_dirs,
)

# ============= 策略族注册 =============

_STRATEGY_REGISTRY: dict[str, dict[str, Any]] = {
    "double_ma": {
        "spec": StrategySpec(
            name="double_ma",
            strategy_cls=DoubleMAStrategy,
            space={
                "short_window": IntRange(3, 30),
                "long_window": IntRange(10, 60),
                "top_n": IntRange(2, 8),
            },
            fixed_params={"weight_per_stock": 0.2},
        ),
    },
}


def list_strategies() -> list[str]:
    return list(_STRATEGY_REGISTRY)


def get_spec(name: str) -> StrategySpec:
    if name not in _STRATEGY_REGISTRY:
        raise SystemExit(f"未知策略: {name}, 可选: {list_strategies()}")
    return _STRATEGY_REGISTRY[name]["spec"]


# ============= 公共工具 =============


def _setup_logger() -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="<green>{time:HH:mm:ss}</green> | {level} | {message}",
    )


def _resolve_pool(args) -> list[str]:
    if args.pool:
        return load_universe_from_csv(args.pool)
    return get_default_universe()


def _validate_universe_args(args) -> None:
    index_code = getattr(args, "index_universe", None)
    if index_code and getattr(args, "pool", None):
        raise SystemExit("--pool 与 --index-universe 不能同时使用")
    if index_code and not getattr(args, "data_snapshot", None):
        raise SystemExit("--index-universe 必须同时指定 --data-snapshot")
    evidence_dir = getattr(args, "benchmark_semantics_evidence", None)
    tolerance = getattr(args, "benchmark_max_absolute_error", None)
    if (evidence_dir is None) != (tolerance is None):
        raise SystemExit(
            "--benchmark-semantics-evidence 与 --benchmark-max-absolute-error 必须成对指定"
        )
    if evidence_dir is not None and not getattr(args, "benchmark_index", None):
        raise SystemExit("benchmark semantics evidence 必须同时显式指定 --benchmark-index")
    if getattr(args, "benchmark_owner_approval", None) is not None and evidence_dir is None:
        raise SystemExit("--benchmark-owner-approval 必须同时指定 semantics evidence 与容差")


def _resolve_optimization_benchmark(args, data_session: DevDataSession):
    try:
        benchmark = load_sealed_benchmark_series(data_session, args.benchmark_index)
        evidence_dir = getattr(args, "benchmark_semantics_evidence", None)
        if evidence_dir is not None:
            benchmark = attest_benchmark_semantics(
                benchmark,
                evidence_dir=evidence_dir,
                max_absolute_error=args.benchmark_max_absolute_error,
            )
        approval_path = getattr(args, "benchmark_owner_approval", None)
        if approval_path is not None:
            benchmark = bind_owner_benchmark_semantics_approval(
                benchmark,
                approval_path=approval_path,
            )
        return benchmark
    except BenchmarkDataError as exc:
        raise SystemExit(str(exc)) from None


def _resolve_optimization_universe(
    args,
    data_session: DevDataSession,
) -> tuple[list[str], PointInTimeIndexUniverse | None]:
    index_code = getattr(args, "index_universe", None)
    if index_code:
        universe = load_point_in_time_index_universe(data_session, index_code)
        return sorted(universe.members_between(args.start, args.end)), universe
    return _resolve_pool(args), None


def _universe_manifest(universe: PointInTimeIndexUniverse | None) -> dict[str, object]:
    return universe.diagnostics() if universe is not None else {"mode": "static_pool"}


def _universe_research_blockers(
    universe: PointInTimeIndexUniverse | None,
) -> tuple[str, ...]:
    if universe is None:
        return ()
    return tuple(universe.research_blockers)


def _build_cost_cfg(args) -> CostConfig:
    return CostConfig(
        commission_rate=args.commission_rate,
        commission_min=args.commission_min,
        stamp_tax_rate=args.stamp_tax_rate,
        stamp_tax_mode=args.stamp_tax_mode,
        transfer_fee_rate=args.transfer_fee_rate,
        slippage_rate=args.slippage,
        trade_unit=100,
        volume_participation=args.volume_cap,
        transfer_fee_mode=args.transfer_fee_mode,
    )


def _open_data_session(
    authorization: RunAuthorization,
    args,
    *,
    actor: str,
) -> DevDataSession:
    """Open a run session that includes the CLI-requested warm-up window."""
    registry = None
    if any(
        getattr(args, f"campaign_{name}", None) is not None
        for name in ("ledger", "authority", "trust_policy", "revision_hash")
    ):
        registry = _open_selected_registry(args)
    history_start = (pd.Timestamp(args.start) - pd.Timedelta(days=args.warmup_days)).strftime(
        "%Y-%m-%d"
    )
    session = open_runtime_dev_session(
        authorization,
        start=history_start,
        end=args.end,
        actor=actor,
        snapshot_id=getattr(args, "data_snapshot", None),
        snapshot_store_dir=getattr(args, "snapshot_store", DEV_SNAPSHOTS_DIR),
        audit_path=getattr(args, "data_audit_ledger", None),
    )
    if registry is not None:
        from src.optimization.campaign_binding import verify_campaign_binding

        verify_campaign_binding(
            registry,
            args.campaign_revision_hash,
            data_session=session,
            window=DateWindow(args.start, args.end),
        )
    return session


def _build_context(
    args,
    authorization: RunAuthorization,
    *,
    actor: str = "cli.optimize.param",
) -> BacktestContext:
    from src.optimization.param_opt import make_default_train_end

    data_session = _open_data_session(
        authorization,
        args,
        actor=actor,
    )
    pool, point_in_time_universe = _resolve_optimization_universe(args, data_session)
    logger.info(f"股票池: {len(pool)} 只")
    train_end = args.train_end or make_default_train_end(
        args.start,
        args.end,
        ratio=args.train_ratio,
    )
    return BacktestContext(
        pool=pool,
        start=args.start,
        end=args.end,
        warmup_days=args.warmup_days,
        cost_cfg=_build_cost_cfg(args),
        data_session=data_session,
        point_in_time_universe=point_in_time_universe,
        train_end=train_end,
        valid_end=args.valid_end or args.end,
        signal_price=getattr(args, "signal_price", "adjusted"),
        corporate_actions=getattr(
            args,
            "corporate_actions",
            CORE_EXECUTION_CONTRACT.corporate_action_mode,
        ),
        unknown_st_policy=getattr(
            args,
            "unknown_st_policy",
            CORE_EXECUTION_CONTRACT.unknown_st_policy,
        ),
        max_stale_mark_sessions=getattr(args, "max_stale_mark_sessions", 20),
        init_cash=getattr(args, "cash", 1_000_000.0),
    )


def _make_out_dir(args, sub: str) -> Path:
    ensure_dirs()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    out = REPORTS_DIR / "optimize" / sub / f"{timestamp}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _open_experiment_registry() -> ExperimentRegistry:
    return ExperimentRegistry(EXPERIMENT_REGISTRY_PATH)


def _open_selected_registry(args) -> ExperimentRegistry:
    values = {
        name: getattr(args, f"campaign_{name}", None)
        for name in ("ledger", "authority", "trust_policy", "revision_hash")
    }
    if not any(value is not None for value in values.values()):
        return _open_experiment_registry()
    if not all(isinstance(value, str) and value for value in values.values()):
        raise SystemExit(
            "[BLOCKED] campaign ledger/authority/trust-policy/revision-hash 必须完整提供"
        )
    from cli.campaign import open_campaign_registry

    registry = open_campaign_registry(
        ledger=values["ledger"], authority=values["authority"], trust_policy=values["trust_policy"]
    )
    registry.campaign_revision(values["revision_hash"])
    return registry


def _campaign_manifest(args, registry) -> dict[str, object]:
    revision_hash = getattr(args, "campaign_revision_hash", None)
    if revision_hash is None:
        return {}
    revision = registry.campaign_revision(revision_hash)
    return {
        "campaign_identity": {
            "campaign_id": revision.campaign.campaign_id,
            "campaign_hash": revision.campaign.content_hash,
            "revision_hash": revision.content_hash,
            "authority_hash": revision.authority_hash,
            "analysis_policy_hash": revision.campaign.analysis_policy_hash,
        }
    }


def _experiment_context(data_session: DevDataSession) -> object:
    context = getattr(data_session, "context", None)
    if context is None:
        raise RuntimeError("优化数据会话缺少可审计 context")
    return context


def _prefixed_metrics(
    prefix: str,
    metrics: Mapping[str, object] | None,
) -> dict[str, object]:
    if metrics is None:
        return {}
    return {f"{prefix}.{name}": value for name, value in metrics.items()}


def _strict_json(path: str | Path) -> object:
    """Load finite JSON and reject duplicate object keys."""

    def object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"JSON 含重复 key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ValueError(f"JSON 禁止 {value}")

    try:
        return json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=object_pairs,
            parse_constant=reject_constant,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] 无法读取严格 JSON {path}: {exc}") from None


# ============= 子命令：param =============


def _load_grid(args) -> dict[str, list[Any]]:
    if not args.grid_json:
        raise SystemExit("--mode grid 必须同时传 --grid-json")
    raw = Path(args.grid_json).read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise SystemExit("--grid-json 必须是 dict {参数名: [候选值列表]}")
    return {k: list(v) for k, v in data.items()}


def cmd_param(args):
    authorization = preflight(
        args,
        RunPurpose.OPTIMIZE,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    _setup_logger()
    _validate_universe_args(args)
    if args.train_end and not args.valid_end:
        raise SystemExit("--train-end 必须配合 --valid-end 同时使用")
    spec = get_spec(args.strategy)
    context = _build_context(args, authorization)
    experiment_registry = _open_selected_registry(args)
    experiment_context = _experiment_context(context.data_session)

    # PLAN §10 P2：把 train/valid 切分信息在启动期就打到 banner
    if args.train_end:
        train_end_eff = args.train_end
        train_ratio_note = "(显式指定)"
    else:
        from src.optimization.param_opt import make_default_train_end

        train_end_eff = make_default_train_end(args.start, args.end, ratio=args.train_ratio)
        train_ratio_note = f"(按 --train-ratio={args.train_ratio} 推导)"
    valid_end_eff = args.valid_end or args.end
    print()
    print("=" * 70)
    print("  [PLAN §10 P2] 训练/验证切分")
    print(f"  train: {args.start} ~ {train_end_eff}  {train_ratio_note}")
    print(
        f"  valid: {pd.Timestamp(train_end_eff) + pd.Timedelta(days=1):%Y-%m-%d} ~ {valid_end_eff}"
    )
    print("=" * 70)
    print()

    out_dir = _make_out_dir(args, f"param_{args.strategy}")
    write_run_manifest(
        out_dir,
        authorization,
        extra={
            **_campaign_manifest(args, experiment_registry),
            "data_snapshot": context.data_session.to_manifest_dict(),
            "universe": _universe_manifest(context.point_in_time_universe),
        },
    )
    logger.info(f"输出目录: {out_dir}")

    grid_manifest: dict[str, list[Any]] | None = None
    if args.mode == "tpe":
        if args.trials <= 0:
            raise SystemExit("--trials 必须为正整数")
        result: OptResult = optimize(
            spec,
            context,
            n_trials=args.trials,
            objective=args.objective,
            sampler="tpe",
            seed=args.seed,
            train_end=args.train_end or None,
            valid_end=args.valid_end or None,
            default_train_ratio=args.train_ratio,
            study_path=str(out_dir / "optuna.db"),
            timeout=args.timeout,
            experiment_registry=experiment_registry,
            experiment_context=experiment_context,
            campaign_revision_hash=getattr(args, "campaign_revision_hash", None),
        )
    elif args.mode == "grid":
        grid = _load_grid(args)
        grid_manifest = grid
        result = optimize_grid(
            spec,
            context,
            grid=grid,
            objective=args.objective,
            train_end=args.train_end or None,
            valid_end=args.valid_end or None,
            experiment_registry=experiment_registry,
            experiment_context=experiment_context,
            campaign_revision_hash=getattr(args, "campaign_revision_hash", None),
        )
    else:
        raise SystemExit(f"未知 mode: {args.mode}")

    print("\n=== 寻优结果 ===")
    print(summarize_opt(result))
    summary_path = save_opt_result(result, out_dir / "opt_result.json")
    add_context_to_json(
        summary_path,
        authorization,
        extra={
            "data_snapshot": context.data_session.to_manifest_dict(),
            "universe": _universe_manifest(context.point_in_time_universe),
        },
    )
    evidence_metrics = {
        "best_value": result.best_value,
        **_prefixed_metrics("train", result.best_train_metrics),
        **_prefixed_metrics("valid", result.best_valid_metrics),
    }
    evidence = seal_evidence_bundle(
        out_dir,
        run_id=authorization.run_id,
        credibility=authorization.label,
        run_config={
            "operation": "parameter_optimization",
            "strategy": args.strategy,
            "mode": args.mode,
            "objective": args.objective,
            "seed": args.seed,
            "trials": args.trials if args.mode == "tpe" else None,
            "grid": grid_manifest,
            "train_start": args.start,
            "train_end": train_end_eff,
            "valid_end": valid_end_eff,
            "cost_config": asdict(context.cost_cfg),
            "universe": _universe_manifest(context.point_in_time_universe),
            "family_id": result.family_id,
        },
        data_snapshot=context.data_session.to_manifest_dict(),
        strategy=strategy_identity(spec.strategy_cls, registry_name=spec.name),
        environment=runtime_environment_identity(),
        metrics=evidence_metrics,
        blockers=(
            "benchmark_not_provided",
            "nested_walk_forward_not_implemented",
            "locked_oos_promotion_forbidden",
            *_universe_research_blockers(context.point_in_time_universe),
        ),
    )
    print(f"\n📁 寻优结果: {summary_path}")
    print(f"📁 详细 trial: {out_dir}")
    print(f"🔏 证据包: {evidence.manifest_hash[:12]}")


# ============= 子命令：code-iter =============


def cmd_code_iter(args):
    authorization = preflight(
        args,
        RunPurpose.OPTIMIZE,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    _setup_logger()
    _validate_universe_args(args)
    if not args.code_file:
        raise SystemExit("--code-file 必填")
    if args.form not in ("expr", "func", "class"):
        raise SystemExit(f"--form 必须是 expr/func/class, 实际 {args.form}")

    data_session = _open_data_session(
        authorization,
        args,
        actor="cli.optimize.code_iter",
    )
    initial_code = Path(args.code_file).read_text(encoding="utf-8")
    if not initial_code.strip():
        raise SystemExit(f"{args.code_file} 是空文件")
    pool, point_in_time_universe = _resolve_optimization_universe(args, data_session)
    logger.info(f"股票池: {len(pool)} 只")
    cost_cfg = _build_cost_cfg(args)
    experiment_registry = _open_selected_registry(args)
    experiment_context = _experiment_context(data_session)
    out_dir = _make_out_dir(args, f"code_iter_{args.form}")
    write_run_manifest(
        out_dir,
        authorization,
        extra={
            **_campaign_manifest(args, experiment_registry),
            "data_snapshot": data_session.to_manifest_dict(),
            "universe": _universe_manifest(point_in_time_universe),
        },
    )
    logger.info(f"输出目录: {out_dir}")

    result: CodeIterResult = iterate_strategy(
        initial_code=initial_code,
        form=args.form,
        user_request=args.request or "请改进这个策略",
        pool=pool,
        start=args.start,
        end=args.end,
        warmup_days=args.warmup_days,
        cost_cfg=cost_cfg,
        data_session=data_session,
        point_in_time_universe=point_in_time_universe,
        init_cash=args.cash,
        backend=args.backend,
        n_rounds=args.rounds,
        accept_criterion=args.criterion,
        min_improvement=args.min_improvement,
        top_n=args.top_n,
        signal_price=args.signal_price,
        corporate_actions=args.corporate_actions,
        unknown_st_policy=args.unknown_st_policy,
        experiment_registry=experiment_registry,
        experiment_context=experiment_context,
        campaign_revision_hash=getattr(args, "campaign_revision_hash", None),
    )

    print("\n=== 代码迭代结果 ===")
    print(summarize_iter(result))
    summary_path = save_iter_result(result, out_dir / "code_iter_result.json")
    add_context_to_json(
        summary_path,
        authorization,
        extra={
            "data_snapshot": data_session.to_manifest_dict(),
            "universe": _universe_manifest(point_in_time_universe),
        },
    )
    final_path = out_dir / "final_code.py"
    final_path.write_text(result.final_code, encoding="utf-8")
    initial_path = out_dir / "initial_code.py"
    initial_path.write_text(result.initial_code, encoding="utf-8")
    evidence = seal_evidence_bundle(
        out_dir,
        run_id=authorization.run_id,
        credibility=authorization.label,
        run_config={
            "operation": "code_iteration",
            "form": args.form,
            "user_request": args.request or "请改进这个策略",
            "window": {
                "start": args.start,
                "end": args.end,
                "warmup_days": args.warmup_days,
            },
            "backend": args.backend,
            "rounds": args.rounds,
            "criterion": args.criterion,
            "min_improvement": args.min_improvement,
            "top_n": args.top_n,
            "cost_config": asdict(cost_cfg),
            "universe": _universe_manifest(point_in_time_universe),
            "family_id": result.family_id,
        },
        data_snapshot=data_session.to_manifest_dict(),
        strategy={
            "artifact_type": f"generated_{args.form}",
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
            *_universe_research_blockers(point_in_time_universe),
        ),
    )
    print(f"\n📁 迭代结果: {summary_path}")
    print(f"📁 初始代码: {initial_path}")
    print(f"📁 终版代码: {final_path}")
    print(f"🔏 证据包: {evidence.manifest_hash[:12]}")


# ============= 子命令：orchestrate（唯一可冻结的 M6 路径） =============


def _load_m6_constraints(path: str | Path) -> tuple[MetricConstraint, ...]:
    raw = _strict_json(path)
    if not isinstance(raw, list):
        raise SystemExit("[BLOCKED] --constraints-json 顶层必须是数组（允许 []）")
    if any(
        not isinstance(item, dict) or set(item) != {"metric", "operator", "threshold"}
        for item in raw
    ):
        raise SystemExit("[BLOCKED] constraint 必须精确包含 metric/operator/threshold")
    try:
        return tuple(
            MetricConstraint(
                metric=item["metric"],
                operator=item["operator"],
                threshold=item["threshold"],
            )
            for item in raw
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] constraints 定义非法: {exc}") from None


def _load_m6_relations(path: str | Path | None) -> tuple[ParameterRelation, ...]:
    if path is None:
        return ()
    raw = _strict_json(path)
    if not isinstance(raw, list):
        raise SystemExit("[BLOCKED] --relations-json 顶层必须是数组")
    if any(
        not isinstance(item, dict) or set(item) != {"left", "operator", "right"} for item in raw
    ):
        raise SystemExit("[BLOCKED] relation 必须精确包含 left/operator/right")
    try:
        return tuple(
            ParameterRelation(
                left=item["left"],
                operator=item["operator"],
                right=item["right"],
            )
            for item in raw
        )
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"[BLOCKED] relations 定义非法: {exc}") from None


def _load_m6_artifacts(paths: list[str]) -> list[object]:
    artifacts = []
    for path in paths:
        raw = _strict_json(path)
        if not isinstance(raw, dict):
            raise SystemExit(f"[BLOCKED] StrategyArtifact 文件顶层必须是对象: {path}")
        payload = raw.get("strategy_artifact", raw)
        if not isinstance(payload, dict):
            raise SystemExit(f"[BLOCKED] StrategyArtifact payload 非法: {path}")
        try:
            artifacts.append(strategy_artifact_from_dict(payload))
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"[BLOCKED] StrategyArtifact 校验失败: {exc}") from None
    return artifacts


def _load_artifact_parameter_sets(path: str | Path | None) -> dict[str, list[dict[str, object]]]:
    if path is None:
        return {}
    raw = _strict_json(path)
    if not isinstance(raw, dict):
        raise SystemExit("[BLOCKED] artifact parameter sets 顶层必须是对象")
    result: dict[str, list[dict[str, object]]] = {}
    for artifact_hash, values in raw.items():
        if not isinstance(values, list) or any(not isinstance(item, dict) for item in values):
            raise SystemExit("[BLOCKED] 每个 artifact parameter set 必须是对象数组")
        result[artifact_hash] = values
    return result


def _m6_family_hash(candidate_ids: list[str]) -> str:
    return hashlib.sha256(
        json.dumps(
            sorted(candidate_ids),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def cmd_orchestrate(args) -> None:
    """Run the only optimization path capable of an explicit human freeze."""
    authorization = preflight(
        args,
        RunPurpose.OPTIMIZE,
        start=args.start,
        end=args.end,
        research_capable=False,
    )
    _setup_logger()
    _validate_universe_args(args)
    if not args.data_snapshot:
        raise SystemExit("[BLOCKED] M6 orchestrate 必须显式指定 --data-snapshot")
    if not args.grid_json and not args.artifact:
        raise SystemExit("[BLOCKED] 至少提供 --grid-json 或一个 --artifact")
    if args.freeze_recommended and (not args.approved_by or not args.approval_reference):
        raise SystemExit(
            "[BLOCKED] --freeze-recommended 需要 --approved-by 与 --approval-reference"
        )

    context = _build_context(args, authorization, actor="cli.optimize.orchestrate")
    candidates = []
    artifacts = []
    if args.grid_json:
        raw_grid = _strict_json(args.grid_json)
        if not isinstance(raw_grid, dict) or any(
            not isinstance(value, list) for value in raw_grid.values()
        ):
            raise SystemExit("[BLOCKED] grid JSON 必须是 {参数名: [候选值]} 对象")
        candidates.extend(
            build_parameter_grid_candidates(
                get_spec(args.strategy),
                raw_grid,
                max_candidates=args.max_family_size,
            )
        )
    if args.artifact:
        artifacts = _load_m6_artifacts(args.artifact)
        candidates.extend(
            build_artifact_candidates(
                artifacts,
                parameter_sets=_load_artifact_parameter_sets(args.artifact_parameters_json),
            )
        )

    benchmark = _resolve_optimization_benchmark(args, context.data_session)
    valid_start = (pd.Timestamp(args.train_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    execution_policy = {
        "signal_price": args.signal_price,
        "corporate_actions": args.corporate_actions,
        "unknown_st_policy": args.unknown_st_policy,
        "max_stale_mark_sessions": args.max_stale_mark_sessions,
        "init_cash": args.cash,
        "warmup_days": args.warmup_days,
    }
    bound_universe = _universe_manifest(context.point_in_time_universe)
    if getattr(args, "campaign_revision_hash", None) is not None:
        from src.optimization.campaign_binding import optimization_universe_identity

        bound_universe = optimization_universe_identity(
            context.pool, context.point_in_time_universe
        )
    run_contract = OptimizationRunContract(
        train_window=DateWindow(args.start, args.train_end),
        validation_window=DateWindow(valid_start, args.valid_end),
        cost_config=asdict(context.cost_cfg),
        benchmark=benchmark.optimization_identity(),
        strategy_family={
            "candidate_ids": sorted(item.candidate.candidate_id for item in candidates),
            "definition_hash": _m6_family_hash(
                [item.candidate.candidate_id for item in candidates]
            ),
            "execution_policy": execution_policy,
            **(
                {"universe": bound_universe}
                if getattr(args, "campaign_revision_hash", None)
                else {}
            ),
        },
        seed=args.seed,
    )
    budget = OptimizationBudget(
        max_candidates=args.max_candidates,
        max_failures=args.max_failures,
        max_wallclock_seconds=args.max_wallclock_seconds,
        max_family_size=args.max_family_size,
        early_stop_patience=args.early_stop_patience,
    )
    constraints = _load_m6_constraints(args.constraints_json)
    relations = _load_m6_relations(args.relations_json)
    registry = _open_selected_registry(args)
    experiment_context = _experiment_context(context.data_session)
    curve_traces = {}
    candidate_ids = {item.candidate.candidate_id for item in candidates}

    def capture_curve(candidate_id, stage, trace):
        if candidate_id not in candidate_ids or stage not in {"train", "validation"}:
            raise ValueError("M6 curve trace 引用了家族外候选或未知stage")
        stages = curve_traces.setdefault(candidate_id, {})
        if stage in stages:
            raise ValueError("M6 curve trace stage 重复")
        stages[stage] = dict(trace)

    result = run_strategy_family_optimization(
        candidates=candidates,
        context=context,
        run_contract=run_contract,
        objective=MetricObjective(args.objective, args.direction),
        constraints=constraints,
        parameter_relations=relations,
        budget=budget,
        benchmark=benchmark,
        experiment_registry=registry,
        experiment_context=experiment_context,
        campaign_revision_hash=getattr(args, "campaign_revision_hash", None),
        trace_sink=capture_curve,
    )

    out_dir = _make_out_dir(args, "m6_orchestrated")
    artifact_by_hash = {artifact.artifact_hash: artifact for artifact in artifacts}
    catalog = {}
    for item in candidates:
        artifact_hash = item.candidate.payload.get("artifact_hash")
        artifact = artifact_by_hash.get(artifact_hash)
        catalog[item.candidate.candidate_id] = {
            "artifact_hash": artifact_hash,
            "display_name": f"candidate-{item.candidate.candidate_id[:12]}",
            "form": artifact.form if artifact is not None else "registered_parameters",
            "model": artifact.model if artifact is not None else None,
            "parameters": dict(item.candidate.parameters),
        }
    traces_payload = {
        "schema_version": "quantfactory.web-m6-curves.v1",
        "family_id": result.family_id,
        "result_hash": result.result_hash,
        "candidate_ids": sorted(candidate_ids),
        "traces": {
            outcome.candidate_id: curve_traces.get(outcome.candidate_id, {})
            for outcome in result.outcomes
        },
    }
    trace_text = (
        json.dumps(traces_payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )
    trace_hash = hashlib.sha256(trace_text.encode("utf-8")).hexdigest()
    for name, payload in (
        ("candidate_manifest.json", catalog),
        ("candidate_traces.json", traces_payload),
    ):
        with (out_dir / name).open("x", encoding="utf-8") as stream:
            if name == "candidate_traces.json":
                stream.write(trace_text)
            else:
                json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
    write_run_manifest(
        out_dir,
        authorization,
        credibility="EXPERIMENTAL",
        extra={
            **_campaign_manifest(args, registry),
            "data_snapshot": context.data_session.to_manifest_dict(),
            "universe": bound_universe,
            "family_id": result.family_id,
            "execution_policy": execution_policy,
            "curve_evidence": {
                "path": "candidate_traces.json",
                "content_hash": trace_hash,
                "normalization": "first_observation_equals_1.0",
                "stages": ["train", "validation"],
            },
        },
    )
    result_path = out_dir / "optimization_result.json"
    with result_path.open("x", encoding="utf-8") as stream:
        json.dump(result.to_dict(), stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")

    frozen = None
    if args.freeze_recommended:
        if result.recommended_candidate_id is None:
            raise SystemExit("[BLOCKED] 本次没有通过全部硬约束的候选可冻结")
        frozen = freeze_optimization_candidate(
            result,
            candidate_id=result.recommended_candidate_id,
            approved_by=args.approved_by,
            approval_reference=args.approval_reference,
            experiment_registry=registry,
            experiment_context=experiment_context,
        )
        freeze_path = out_dir / "frozen_candidate.json"
        with freeze_path.open("x", encoding="utf-8") as stream:
            json.dump(frozen.to_dict(), stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")

    recommended = next(
        (
            outcome
            for outcome in result.outcomes
            if outcome.candidate_id == result.recommended_candidate_id
        ),
        None,
    )
    evidence = seal_evidence_bundle(
        out_dir,
        run_id=authorization.run_id,
        credibility="EXPERIMENTAL",
        run_config={
            "operation": "m6_bounded_parameter_code_optimization",
            "family_id": result.family_id,
            "result_hash": result.result_hash,
            "objective": {"metric": args.objective, "direction": args.direction},
            "constraints": [item.to_dict() for item in constraints],
            "relations": [item.to_dict() for item in relations],
            "budget": budget.to_dict(),
            "execution_policy": execution_policy,
            "benchmark": benchmark.diagnostics(),
            "universe": bound_universe,
            **_campaign_manifest(args, registry),
            "freeze_hash": frozen.freeze_hash if frozen is not None else None,
        },
        data_snapshot=context.data_session.to_manifest_dict(),
        strategy={
            "artifact_type": "m6_candidate_family",
            "candidate_ids": sorted(item.candidate.candidate_id for item in candidates),
            "recommended_candidate_id": result.recommended_candidate_id,
        },
        environment=runtime_environment_identity(),
        metrics=(dict(recommended.validation_metrics) if recommended is not None else {}),
        blockers=tuple(
            sorted(
                {
                    "M0_M4_research_promotion_gates_incomplete",
                    "locked_oos_promotion_forbidden",
                    *benchmark.research_blockers,
                    *_universe_research_blockers(context.point_in_time_universe),
                }
            )
        ),
    )
    print(
        json.dumps(
            {
                "status": result.status.value,
                "family_id": result.family_id,
                "result_hash": result.result_hash,
                "recommended_candidate_id": result.recommended_candidate_id,
                "frozen_candidate": frozen.to_dict() if frozen is not None else None,
                "result_path": str(result_path),
                "evidence_manifest_hash": evidence.manifest_hash,
                "promotion_allowed": False,
            },
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


# ============= 主入口 =============


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    add_run_gate_args(parser)
    add_data_snapshot_args(parser)
    parser.add_argument(
        "--campaign-ledger", default=None, help="owner authority绑定的全局campaign账本"
    )
    parser.add_argument(
        "--campaign-authority", default=None, help="已签署的campaign ledger authority JSON"
    )
    parser.add_argument(
        "--campaign-trust-policy", default=None, help="现有owner公钥trust policy JSON"
    )
    parser.add_argument("--campaign-revision-hash", default=None, help="已注册campaign修订hash")
    universe_group = parser.add_mutually_exclusive_group()
    universe_group.add_argument("--pool", default=None, help="固定股票池 CSV 路径")
    universe_group.add_argument(
        "--index-universe",
        default=None,
        help="sealed snapshot 中的历史指数成分（如 000300.SH）",
    )
    parser.add_argument("--start", default="2024-01-02")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--warmup-days", type=int, default=365)
    parser.add_argument(
        "--commission-rate", type=float, default=CORE_EXECUTION_CONTRACT.commission_rate
    )
    parser.add_argument(
        "--commission-min", type=float, default=CORE_EXECUTION_CONTRACT.commission_min
    )
    parser.add_argument(
        "--stamp-tax-mode",
        default=CORE_EXECUTION_CONTRACT.stamp_tax_mode,
        choices=["historical", "fixed"],
    )
    parser.add_argument("--stamp-tax-rate", type=float, default=0.001)
    parser.add_argument("--transfer-fee-rate", type=float, default=0.00001)
    parser.add_argument(
        "--transfer-fee-mode",
        default=CORE_EXECUTION_CONTRACT.transfer_fee_mode,
        choices=["historical", "fixed"],
    )
    parser.add_argument("--slippage", type=float, default=CORE_EXECUTION_CONTRACT.slippage_rate)
    parser.add_argument(
        "--volume-cap", type=float, default=CORE_EXECUTION_CONTRACT.volume_participation
    )


def main():
    parser = argparse.ArgumentParser(description="QuantFactory 双重优化 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_param = sub.add_parser("param", help="参数寻优（Optuna TPE / 网格）")
    _add_common_args(p_param)
    p_param.add_argument("--strategy", default="double_ma", help="策略名")
    p_param.add_argument("--mode", default="tpe", choices=["tpe", "grid"])
    p_param.add_argument("--trials", type=int, default=30, help="TPE trial 数")
    p_param.add_argument(
        "--objective", default="sharpe", choices=["sharpe", "calmar", "annual_return"]
    )
    p_param.add_argument("--seed", type=int, default=42)
    p_param.add_argument(
        "--train-end",
        default="",
        help="train 段结束日期；不传则按 --train-ratio 推导（PLAN §10 P2）",
    )
    p_param.add_argument("--valid-end", default="", help="valid 段结束日期；不传则等于 --end")
    p_param.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="默认 train 段占整体比例（0,1），仅在 --train-end 缺省时生效。默认 0.7。",
    )
    p_param.add_argument("--timeout", type=float, default=None, help="全局超时（秒）")
    p_param.add_argument(
        "--grid-json", default=None, help="网格搜索的候选值 JSON，--mode grid 时必填"
    )
    p_param.set_defaults(func=cmd_param)

    p_ci = sub.add_parser("code-iter", help="AI 代码迭代")
    _add_common_args(p_ci)
    p_ci.add_argument("--code-file", required=True, help="初始代码文件路径")
    p_ci.add_argument("--form", default="func", choices=["expr", "func", "class"])
    p_ci.add_argument("--request", default="", help="用户原始需求")
    p_ci.add_argument("--rounds", type=int, default=3)
    p_ci.add_argument(
        "--criterion", default="sharpe", choices=["sharpe", "calmar", "annual_return"]
    )
    p_ci.add_argument("--min-improvement", type=float, default=0.0, help="采纳新代码的最小目标提升")
    p_ci.add_argument("--top-n", type=int, default=5)
    p_ci.add_argument("--cash", type=float, default=1_000_000)
    p_ci.add_argument(
        "--backend", default="mock", choices=["mock", "openai", "anthropic", "deepseek", "qwen"]
    )
    p_ci.add_argument(
        "--signal-price",
        default=CORE_EXECUTION_CONTRACT.signal_price,
        choices=["adjusted", "raw"],
    )
    p_ci.add_argument(
        "--corporate-actions",
        default=CORE_EXECUTION_CONTRACT.corporate_action_mode,
        choices=["factor_receivable", "factor_cash", "strict", "none"],
    )
    p_ci.add_argument(
        "--unknown-st-policy",
        default=CORE_EXECUTION_CONTRACT.unknown_st_policy,
        choices=["assume_non_st", "block", "raise"],
    )
    p_ci.set_defaults(func=cmd_code_iter)

    p_m6 = sub.add_parser(
        "orchestrate",
        help="M6 统一参数/AI 代码候选选择（唯一可人工冻结的优化路径）",
    )
    _add_common_args(p_m6)
    p_m6.add_argument("--strategy", default="double_ma", help="--grid-json 对应的注册策略")
    p_m6.add_argument("--signal-price", required=True, choices=["adjusted", "raw"])
    p_m6.add_argument(
        "--corporate-actions",
        required=True,
        choices=["factor_receivable", "strict", "none"],
    )
    p_m6.add_argument(
        "--unknown-st-policy",
        required=True,
        choices=["block", "raise"],
    )
    p_m6.add_argument("--max-stale-mark-sessions", required=True, type=int)
    p_m6.add_argument("--cash", required=True, type=float, help="每个候选共用的初始资金")
    p_m6.add_argument("--grid-json", default=None, help="可选显式参数网格 JSON")
    p_m6.add_argument(
        "--artifact",
        action="append",
        default=[],
        help="可重复指定已封存 strategy_artifact.json",
    )
    p_m6.add_argument(
        "--artifact-parameters-json",
        default=None,
        help="artifact_hash -> [构造参数对象]；带参数 artifact 必填",
    )
    p_m6.add_argument("--train-end", required=True, help="训练段最后一个日历日")
    p_m6.add_argument("--valid-end", required=True, help="验证段最后一个日历日")
    p_m6.set_defaults(train_ratio=0.7)
    p_m6.add_argument("--objective", required=True, help="验证集优化指标名")
    p_m6.add_argument("--direction", required=True, choices=["maximize", "minimize"])
    p_m6.add_argument(
        "--constraints-json",
        required=True,
        help='硬约束数组，例如 [{"metric":"max_drawdown","operator":">=","threshold":-0.2}]',
    )
    p_m6.add_argument(
        "--relations-json",
        default=None,
        help='参数关系数组，例如 [{"left":"short_window","operator":"<","right":"long_window"}]',
    )
    p_m6.add_argument(
        "--benchmark-index",
        required=True,
        help="同一 sealed snapshot 中的显式基准指数（如 000300.SH）",
    )
    p_m6.add_argument(
        "--benchmark-semantics-evidence",
        default=None,
        metavar="DIR",
        help=(
            "绑定官方方法文档、provider 映射和完整参考点位的本地证据目录；"
            "必须与 --benchmark-max-absolute-error 成对指定"
        ),
    )
    p_m6.add_argument(
        "--benchmark-max-absolute-error",
        type=float,
        default=None,
        metavar="POINTS",
        help="逐交易日 provider 点位与官方参考点位允许的最大绝对误差；无默认值",
    )
    p_m6.add_argument(
        "--benchmark-owner-approval",
        default=None,
        metavar="JSON",
        help="绑定精确 attestation 的 owner semantics 决策记录；不等于 campaign 默认选择",
    )
    p_m6.add_argument("--seed", type=int, required=True)
    p_m6.add_argument("--max-candidates", type=int, required=True)
    p_m6.add_argument("--max-failures", type=int, required=True)
    p_m6.add_argument("--max-wallclock-seconds", type=float, required=True)
    p_m6.add_argument("--max-family-size", type=int, required=True)
    p_m6.add_argument("--early-stop-patience", type=int, default=None)
    p_m6.add_argument("--freeze-recommended", action="store_true")
    p_m6.add_argument("--approved-by", default=None)
    p_m6.add_argument(
        "--approval-reference",
        default=None,
        help="人工审批引用；只保存 SHA-256，不保存原文",
    )
    p_m6.set_defaults(func=cmd_orchestrate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
