"""AI 策略生成服务。"""

from __future__ import annotations

from typing import Literal

from src.data_access import DevDataSession
from src.utils.paths import REPORTS_DIR
from src.web import jobs
from src.web.services._data_access import require_dev_data_session

StrategyForm = Literal["expr", "func", "class"]


async def generate(
    job: jobs.Job,
    *,
    user_request: str,
    form: StrategyForm = "func",
    backend: str = "mock",
    top_n: int = 5,
    pool: list[str] | None = None,
    pool_name: str | None = None,
    pool_csv: str | None = None,
    start: str = "2024-01-02",
    end: str = "2024-12-31",
    cash: float = 1_000_000.0,
    slippage: float = 0.001,
    auto_backtest: bool = True,
    data_session: DevDataSession | None = None,
    **_: dict,
) -> dict:
    """AI 生成 + 可选回测。"""
    session = require_dev_data_session(data_session, operation="generate")
    if not user_request.strip():
        raise ValueError("user_request 不能为空")

    # 多股票池解析
    from src.data_layer.universe import get_default_universe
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

    await job.send_log(f"开始 AI 生成：form={form}, backend={backend}")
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
        await job.send_error(f"LLM 调用失败: {safe_error}")
        return {"error": safe_error, "code": ""}
    await job.send_log(f"生成代码 {len(code)} 字符")

    # 2. 校验结果由共享服务给出；Web 不得另造一套解析契约。
    await job.send_progress(2, 4, label="校验代码")
    if generated.strategy is None or not generated.validation.ok or generated.artifact is None:
        await job.send_error(f"校验失败: {generated.error}")
        return {
            "code": code,
            "validation_ok": False,
            "validation_error": generated.error,
        }
    await job.send_log("✅ 校验通过")

    # 3. 已由共享服务适配。
    strategy = generated.strategy

    await job.send_artifact(
        "generated_code", str(REPORTS_DIR / "generate" / f"{job.job_id}.py"), inline_code=code
    )
    result: dict = {
        "code": code,
        "form": form,
        "backend": backend,
        "model": generated.model,
        "validation_ok": True,
        "strategy_artifact": generated.artifact.to_dict(),
    }

    # 4. 可选：自动回测
    if auto_backtest and pool:
        from src.web.services.backtest import _run_strategy_backtest

        await job.send_progress(3, 4, label="自动回测")
        bt = await _run_strategy_backtest(
            strategy,
            pool,
            start,
            end,
            cash,
            slippage,
            data_session=session,
        )
        result["backtest"] = bt

    await job.send_progress(4, 4, label="完成")
    await job.send_log("✅ 生成完成")
    return result
