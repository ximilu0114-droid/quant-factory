"""AI 策略生成服务。"""

from __future__ import annotations

from typing import Literal

from src.backtest.core_contract import CORE_EXECUTION_CONTRACT
from src.data_access import DevDataSession
from src.utils.paths import REPORTS_DIR
from src.web import jobs
from src.web.services._data_access import require_dev_data_session

StrategyForm = Literal["expr", "func", "class"]


async def generate(
    job: jobs.Job,
    *,
    user_request: str,
    display_name: str = "未命名策略",
    form: StrategyForm = "func",
    backend: str = "mock",
    top_n: int = 5,
    pool: list[str] | None = None,
    pool_name: str | None = None,
    pool_csv: str | None = None,
    index_universe: str | None = None,
    start: str = "2024-01-02",
    end: str = "2024-12-31",
    cash: float = 1_000_000.0,
    slippage: float = 0.001,
    signal_price: str = CORE_EXECUTION_CONTRACT.signal_price,
    corporate_actions: str = CORE_EXECUTION_CONTRACT.corporate_action_mode,
    unknown_st_policy: str = CORE_EXECUTION_CONTRACT.unknown_st_policy,
    max_stale_mark_sessions: int = CORE_EXECUTION_CONTRACT.max_stale_mark_sessions,
    costs: dict | None = None,
    auto_backtest: bool = True,
    data_session: DevDataSession | None = None,
    **_: dict,
) -> dict:
    """AI 生成 + 可选回测。"""
    session = require_dev_data_session(data_session, operation="generate")
    if not user_request.strip():
        raise ValueError("user_request 不能为空")

    # 多股票池解析
    from src.web.services.backtest import resolve_run_universe

    codes, pool_source, point_in_time_universe = resolve_run_universe(
        data_session=session,
        start=start,
        end=end,
        pool=pool,
        pool_name=pool_name,
        pool_csv=pool_csv,
        index_universe=index_universe,
    )
    pool = codes

    await job.send_log(f"开始 AI 生成：strategy={display_name}, form={form}, backend={backend}")
    await job.send_progress(0, 4, label="准备 LLM")

    # 1. 调用与 CLI 相同的 StrategyArtifact 生成/验证服务。
    await job.send_progress(1, 4, label="调用 LLM")
    await job.send_log(f"调 LLM (backend={backend})")
    try:
        from src.strategy_factory.generator import generate_strategy

        generated = generate_strategy(
            user_request,
            form=form,
            backend=backend,
            top_n=top_n,
        )
        code = generated.code
        chunk_size = 30
        for i in range(0, len(code), chunk_size):
            await job.send_stream(code[i : i + chunk_size])
    except Exception as exc:  # noqa: BLE001
        from src.utils.redaction import redact_secrets

        safe_error = redact_secrets(exc)
        return {"error": safe_error, "code": ""}
    await job.send_log(f"生成代码 {len(code)} 字符")
    await job.send_log(f"LLM 生成尝试次数：{generated.attempts}")

    # 2. 校验结果由共享服务给出；Web 不得另造一套解析契约。
    await job.send_progress(2, 4, label="校验代码")
    if generated.strategy is None or not generated.validation.ok or generated.artifact is None:
        return {
            "code": code,
            "validation_ok": False,
            "validation_error": generated.error,
        }
    await job.send_log("✅ 校验通过")

    # 3. 已由共享服务适配。
    strategy = generated.strategy
    from src.strategy_factory.generator import save_strategy_artifact

    artifact_dir = save_strategy_artifact(generated, REPORTS_DIR / "generate" / "artifacts")
    artifact_file = artifact_dir / "strategy_artifact.json"
    await job.send_artifact(
        "strategy_artifact",
        str(artifact_file),
        artifact_hash=generated.artifact.artifact_hash,
    )
    await job.send_artifact("generated_code", str(artifact_file), inline_code=code)
    result: dict = {
        "code": code,
        "form": form,
        "backend": backend,
        "model": generated.model,
        "display_name": display_name,
        "generation_attempts": generated.attempts,
        "auto_backtest_requested": auto_backtest,
        "validation_ok": True,
        "strategy_artifact": generated.artifact.to_dict(),
        "strategy_artifact_path": str(artifact_file.relative_to(REPORTS_DIR)),
        "pool_source": pool_source,
    }

    # 4. 可选：自动回测
    if auto_backtest and pool:
        from src.web.services.backtest import _run_strategy_backtest

        await job.send_progress(3, 4, label="自动回测")
        cost_values = dict(costs or {})
        effective_slippage = float(cost_values.pop("slippage_rate", slippage))
        bt = await _run_strategy_backtest(
            strategy,
            pool,
            start,
            end,
            cash,
            effective_slippage,
            data_session=session,
            cost_overrides=cost_values,
            signal_price=signal_price,
            corporate_actions=corporate_actions,
            unknown_st_policy=unknown_st_policy,
            max_stale_mark_sessions=max_stale_mark_sessions,
            point_in_time_universe=point_in_time_universe,
            strategy_name=f"generated_{generated.artifact.artifact_hash[:12]}",
            strategy_display_name=display_name,
            strategy_params={"artifact_hash": generated.artifact.artifact_hash},
            strategy_artifact_hash=generated.artifact.artifact_hash,
        )
        if bt.get("error"):
            raise RuntimeError(f"策略已生成，但自动回测失败：{bt['error']}")
        result["backtest"] = bt
        if bt.get("report_dir"):
            await job.send_artifact(
                "report_dir",
                str(REPORTS_DIR / bt["report_dir"]),
                run_id=bt["run_id"],
            )
        if bt.get("metrics"):
            await job.send_metric(bt["metrics"])

    await job.send_progress(4, 4, label="完成")
    await job.send_log("✅ 生成完成")
    return result
