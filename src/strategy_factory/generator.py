"""AI 策略生成器。

流程：
1. 加载提示词模板
2. 调 LLM 生成代码
3. 校验器检查
4. 适配成 Strategy
5. 返回（Strategy, code, validation_result）
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from loguru import logger

from src.backtest.signals import (
    ClassStrategy,
    ExprStrategy,
    FuncStrategy,
)
from src.strategy_factory.artifact import (
    StrategyArtifact,
    StrategyArtifactError,
    build_strategy_artifact,
)
from src.strategy_factory.llm_client import LLMClient, create_client
from src.strategy_factory.validator import (
    ValidationResult,
    get_strategy_class_name,
    validate_expr,
    validate_factor_func,
    validate_full_strategy,
)
from src.utils.redaction import redact_secrets

PROMPT_DIR = Path(__file__).parent / "prompts"


StrategyForm = Literal["expr", "func", "class"]


@dataclass
class GenerationResult:
    form: StrategyForm
    code: str
    strategy: object  # Strategy 实例
    validation: ValidationResult
    backend: str
    model: str
    user_request: str
    error: str = ""
    artifact: StrategyArtifact | None = None
    attempts: int = 1


def _load_prompt(form: StrategyForm, user_request: str, selection_limit: int = 5) -> str:
    """加载并填充提示词。"""
    fname = {
        "expr": "factor_expr.txt",
        "func": "factor_func.txt",
        "class": "full_strategy.txt",
    }[form]
    p = PROMPT_DIR / fname
    # 用 str.replace 而不是 str.format，避免提示词里的 {code}/{class} 等 dict 字面量被误伤
    return (
        p.read_text(encoding="utf-8")
        .replace("{user_request}", user_request)
        .replace("{top_n}", str(selection_limit))
    )


def _strip_code_block(text: str) -> str:
    """从 LLM 响应里剥出代码（去掉 markdown 包装）。"""
    text = text.strip()
    # 如果以 ``` 开头，去掉开头和结尾的 ```
    if text.startswith("```"):
        # 找到第一个换行
        first_nl = text.find("\n")
        if first_nl > 0:
            text = text[first_nl + 1 :]
        # 去掉结尾的 ```
        text = text.removesuffix("```")
    return text.strip()


def _repair_prompt(prompt: str, error: str) -> str:
    """Request one complete replacement without echoing the rejected provider response."""
    return (
        f"{prompt}\n\n"
        "上一次响应未通过 StrategyArtifact 校验。"
        f"校验错误：{error}\n"
        "请重新生成完整结果。只返回一个符合上述字段和约束的 JSON 对象；"
        "不要解释，不要使用 Markdown，也不要只返回 code 字段。"
    )


def _validate_artifact_code(form: StrategyForm, code: str) -> ValidationResult:
    if form == "expr":
        return validate_expr(code)
    if form == "func":
        return validate_factor_func(code)
    return validate_full_strategy(code)


# ============= 主入口 =============


def generate_strategy(
    user_request: str,
    form: StrategyForm = "func",
    backend: str = "mock",
    top_n: int = 5,
    client: LLMClient | None = None,
) -> GenerationResult:
    """生成一个策略。

    Args:
        user_request: 用户的策略需求（自然语言）
        form: 产出形态 - "expr" / "func" / "class"
        backend: LLM backend - "openai" / "anthropic" / "deepseek" / "qwen" / "mock"
        top_n: 策略可声明的最大选股数量（实际数量由 artifact 决定）
        client: 自定义 client（None=自动创建）
    """
    if client is None:
        client = create_client(backend)
        # 告诉 mock 该返回什么形态
        if hasattr(client, "set_form"):
            client.set_form(form)

    base_prompt = _load_prompt(form, user_request, top_n)
    active_prompt = base_prompt
    logger.info(f"📝 提示词 ({form}): {len(base_prompt)} 字符")

    artifact: StrategyArtifact | None = None
    validation = ValidationResult(ok=False, error="StrategyArtifact 尚未生成")
    resp = None
    attempts = 0
    code = ""
    for attempt in (1, 2):
        attempts = attempt
        logger.info(f"🤖 调用 LLM ({client.backend})，第 {attempt}/2 次 ...")
        call_error: str | None = None
        try:
            resp = client.chat(
                active_prompt,
                system=f"只返回严格 StrategyArtifact JSON，不要解释。form={form}",
                temperature=0.7,
                # MiniMax reasoning and final JSON share the completion budget.
                # 2048 can exhaust it before any executable artifact is emitted.
                max_tokens=8192 if client.backend == "minimax" else 2048,
                json_mode=True,
            )
        except Exception as exc:  # noqa: BLE001 - provider exceptions are not uniform.
            call_error = redact_secrets(exc)
            resp = None
        if call_error is not None:
            # Log outside the provider exception handler. A failing logging sink must
            # never receive the active exception chain containing credentials.
            logger.error(f"LLM 调用失败: {call_error}")
            return GenerationResult(
                form=form,
                code="",
                strategy=None,
                validation=ValidationResult(ok=False, error=call_error),
                backend=client.backend,
                model=getattr(client, "model", ""),
                user_request=user_request,
                error=call_error,
                attempts=attempts,
            )
        assert resp is not None

        try:
            artifact = build_strategy_artifact(
                resp.content,
                expected_form=form,
                backend=client.backend,
                model=resp.model,
                prompt=active_prompt,
                selection_limit=top_n,
            )
            code = artifact.code
            validation = _validate_artifact_code(form, code)
            if validation.ok:
                break
            safe_error = redact_secrets(validation.error or "; ".join(validation.issues))
        except StrategyArtifactError as exc:
            artifact = None
            code = ""
            safe_error = redact_secrets(exc)
            validation = ValidationResult(ok=False, error=safe_error)

        logger.warning(f"❌ 第 {attempt}/2 次 StrategyArtifact 拒绝: {safe_error}")
        if attempt == 1:
            active_prompt = _repair_prompt(base_prompt, safe_error)
            logger.info("↻ 使用校验反馈重试一次，不复用被拒绝的模型响应")
            continue
        return GenerationResult(
            form=form,
            code=code,
            strategy=None,
            validation=validation,
            backend=client.backend,
            model=resp.model,
            user_request=user_request,
            error=f"两次生成均未通过校验：{safe_error}",
            artifact=artifact,
            attempts=attempts,
        )

    assert resp is not None and artifact is not None and validation.ok
    logger.info(f"📄 生成代码 ({len(code)} 字符): {code[:200]}{'...' if len(code) > 200 else ''}")

    # 适配成 Strategy
    try:
        if form == "expr":
            strategy = ExprStrategy(
                code,
                top_n=artifact.contract.selection_count,
                rebalance_every_sessions=artifact.contract.rebalance_every_sessions,
            )
        elif form == "func":
            # 源码保留为数据，验证期和回测期都只在受限子进程执行。
            strategy = FuncStrategy(
                code,
                top_n=artifact.contract.selection_count,
                rebalance_every_sessions=artifact.contract.rebalance_every_sessions,
            )
        else:  # class
            class_name = (
                validation.parsed
                if isinstance(validation.parsed, str)
                else get_strategy_class_name(code)
            )
            strategy = ClassStrategy(
                code,
                class_name=class_name,
                rebalance_every_sessions=artifact.contract.rebalance_every_sessions,
                selection_count=artifact.contract.selection_count,
            )
        strategy.strategy_artifact = artifact
    except Exception as e:  # noqa: BLE001 - return a structured generation failure.
        safe_error = redact_secrets(e)
        logger.error(f"适配失败: {safe_error}")
        return GenerationResult(
            form=form,
            code=code,
            strategy=None,
            validation=ValidationResult(ok=False, error=safe_error),
            backend=client.backend,
            model=resp.model,
            user_request=user_request,
            error=safe_error,
            artifact=artifact,
            attempts=attempts,
        )

    logger.info("✅ 策略生成成功")
    return GenerationResult(
        form=form,
        code=code,
        strategy=strategy,
        validation=validation,
        backend=client.backend,
        model=resp.model,
        user_request=user_request,
        artifact=artifact,
        attempts=attempts,
    )


# ============= 批量生成 =============


def generate_batch(
    user_requests: list[tuple[str, StrategyForm]],
    backend: str = "mock",
    top_n: int = 5,
) -> list[GenerationResult]:
    """批量生成策略。"""
    results = []
    for req, form in user_requests:
        logger.info(f"\n=== 生成: [{form}] {req[:50]}... ===")
        r = generate_strategy(req, form=form, backend=backend, top_n=top_n)
        results.append(r)
    return results


def save_strategy_artifact(result: GenerationResult, root: str | Path) -> Path:
    """Atomically persist one validated artifact without raw prompt/response or secrets."""
    if result.artifact is None or result.strategy is None or not result.validation.ok:
        raise ValueError("只有完整通过验证的 StrategyArtifact 才能保存")
    parent = Path(root)
    parent.mkdir(parents=True, exist_ok=True)
    final = parent / result.artifact.artifact_hash
    payload = {
        "strategy_artifact": result.artifact.to_dict(),
        "generation": {
            "user_request_hash": hashlib.sha256(result.user_request.encode("utf-8")).hexdigest(),
            "validation_ok": True,
            "validation_issues": list(result.validation.issues),
        },
    }
    encoded = (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if final.exists():
        existing = final / "strategy_artifact.json"
        if not existing.is_file() or existing.read_text(encoding="utf-8") != encoded:
            raise RuntimeError("StrategyArtifact hash 目录已存在但内容不一致")
        return final
    with tempfile.TemporaryDirectory(prefix=".strategy-artifact-", dir=parent) as tmp:
        staging = Path(tmp)
        (staging / "strategy_artifact.json").write_text(encoded, encoding="utf-8")
        try:
            os.rename(staging, final)
        except FileExistsError:
            existing = final / "strategy_artifact.json"
            if not existing.is_file() or existing.read_text(encoding="utf-8") != encoded:
                raise RuntimeError("并发 StrategyArtifact 发布冲突") from None
    return final
