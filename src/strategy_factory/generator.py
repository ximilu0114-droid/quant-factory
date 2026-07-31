"""AI 策略生成器。

流程：
1. 加载提示词模板
2. 调 LLM 生成代码
3. 校验器检查
4. 适配成 Strategy
5. 返回（Strategy, code, validation_result）
"""
from __future__ import annotations

import sys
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
from src.strategy_factory.llm_client import LLMClient, create_client
from src.strategy_factory.validator import (
    ValidationResult,
    get_strategy_class_name,
    validate_expr,
    validate_factor_func,
    validate_full_strategy,
)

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


def _load_prompt(form: StrategyForm, user_request: str) -> str:
    """加载并填充提示词。"""
    fname = {
        "expr": "factor_expr.txt",
        "func": "factor_func.txt",
        "class": "full_strategy.txt",
    }[form]
    p = PROMPT_DIR / fname
    # 用 str.replace 而不是 str.format，避免提示词里的 {code}/{class} 等 dict 字面量被误伤
    return p.read_text(encoding="utf-8").replace("{user_request}", user_request)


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
        top_n: 选股数量
        client: 自定义 client（None=自动创建）
    """
    if client is None:
        client = create_client(backend)
        # 告诉 mock 该返回什么形态
        if hasattr(client, "set_form"):
            client.set_form(form)

    prompt = _load_prompt(form, user_request)
    logger.info(f"📝 提示词 ({form}): {len(prompt)} 字符")

    # 调 LLM
    logger.info(f"🤖 调用 LLM ({client.backend}) ...")
    try:
        # 在 system 里追加 form 提示（让 LLM 知道）
        resp = client.chat(
            prompt,
            system=f"请只返回代码，不要解释。form={form}",
            temperature=0.7, max_tokens=2048,
        )
    except Exception as e:  # noqa: BLE001 - LLM backend exceptions are not uniform.
        logger.error(f"LLM 调用失败: {e}")
        return GenerationResult(
            form=form, code="", strategy=None, validation=ValidationResult(ok=False, error=str(e)),
            backend=client.backend, model=getattr(client, "model", ""), user_request=user_request,
            error=str(e),
        )

    code = _strip_code_block(resp.content)
    logger.info(f"📄 生成代码 ({len(code)} 字符): {code[:200]}{'...' if len(code) > 200 else ''}")

    # 校验
    if form == "expr":
        validation = validate_expr(code)
    elif form == "func":
        validation = validate_factor_func(code)
    else:  # class
        validation = validate_full_strategy(code)

    if not validation.ok:
        logger.warning(f"❌ 校验失败: {validation.error or validation.issues}")
        return GenerationResult(
            form=form, code=code, strategy=None, validation=validation,
            backend=client.backend, model=resp.model, user_request=user_request,
            error=validation.error or "; ".join(validation.issues),
        )

    # 适配成 Strategy
    try:
        if form == "expr":
            strategy = ExprStrategy(code, top_n=top_n)
        elif form == "func":
            # 源码保留为数据，验证期和回测期都只在受限子进程执行。
            strategy = FuncStrategy(code, top_n=top_n)
        else:  # class
            class_name = (
                validation.parsed
                if isinstance(validation.parsed, str)
                else get_strategy_class_name(code)
            )
            strategy = ClassStrategy(code, class_name=class_name)
    except Exception as e:  # noqa: BLE001 - return a structured generation failure.
        logger.error(f"适配失败: {e}")
        return GenerationResult(
            form=form, code=code, strategy=None,
            validation=ValidationResult(ok=False, error=str(e)),
            backend=client.backend, model=resp.model, user_request=user_request,
            error=str(e),
        )

    logger.info("✅ 策略生成成功")
    return GenerationResult(
        form=form, code=code, strategy=strategy, validation=validation,
        backend=client.backend, model=resp.model, user_request=user_request,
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
