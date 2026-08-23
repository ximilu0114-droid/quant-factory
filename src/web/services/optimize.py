"""参数寻优 + AI 迭代服务。"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.data_access import DevDataSession
from src.evaluation.evidence import (
    runtime_environment_identity,
    seal_evidence_bundle,
    strategy_identity,
)
from src.experiments import ExperimentRegistry
from src.utils.paths import EXPERIMENT_REGISTRY_PATH, REPORTS_DIR
from src.utils.redaction import redact_secrets
from src.web import jobs
from src.web.services._data_access import require_dev_data_session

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
