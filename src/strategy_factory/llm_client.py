"""多模型 LLM 客户端。

支持的 backend：
- openai     OpenAI（gpt-4o / gpt-4o-mini）
- anthropic  Anthropic（claude-3-5-sonnet）
- deepseek   DeepSeek（deepseek-chat）
- qwen       阿里 Qwen（qwen-max / qwen-plus）
- minimax    MiniMax 中国区 OpenAI 兼容 API（MiniMax-M3）
- mock       离线 mock（用于测试和没 key 的情况）

用法：
    client = LLMClient.create(backend="openai")
    resp = client.chat("你好", system="你是助手")
    print(resp)
"""

from __future__ import annotations

import json
import os
import re
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import dotenv_values

_ENV_PATH = _PROJECT_ROOT / ".env"
_LLM_ENV_KEYS = frozenset(
    {
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_MODEL",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_MODEL",
        "DEEPSEEK_BASE_URL",
        "QWEN_API_KEY",
        "QWEN_MODEL",
        "QWEN_BASE_URL",
        "MINIMAX_API_KEY",
        "MINIMAX_MODEL",
        "MINIMAX_BASE_URL",
    }
)


def _load_llm_environment(path: Path) -> None:
    """Load only LLM settings; never inject data-provider credentials."""
    if not path.exists():
        return
    values = dotenv_values(path)
    for key in _LLM_ENV_KEYS:
        value = values.get(key)
        if value:
            os.environ.setdefault(key, value)


_load_llm_environment(_ENV_PATH)


def is_minimax_compat_endpoint(base_url: str | None, model: str | None) -> bool:
    """Identify MiniMax settings stored in legacy OPENAI_* compatibility fields."""
    host = (urlparse(base_url or "").hostname or "").lower()
    normalized_model = (model or "").lower()
    return host == "api.minimaxi.com" or normalized_model.startswith("minimax-")


@dataclass
class LLMResponse:
    """统一响应格式。"""

    content: str
    backend: str
    model: str
    usage: dict | None = None
    raw: object | None = None


class LLMClient(ABC):
    """LLM 客户端基类。"""

    backend: str = ""

    @abstractmethod
    def chat(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> LLMResponse:
        """发起对话，返回 LLMResponse。"""
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        """检查 backend 是否可用（key 是否配置）。"""
        raise NotImplementedError


# ============= Mock Backend =============


class MockClient(LLMClient):
    """离线 mock，用于测试和没 key 的情况。

    接受 form 参数（'expr' / 'func' / 'class'）控制返回内容。
    可以通过 set_form() 或在 system 提示中传 form=xxx 切换。
    """

    backend = "mock"

    def __init__(self, model: str = "mock-1", form: str | None = None):
        self.model = model
        self.form = form

    def set_form(self, form: str) -> None:
        """设置下次返回的形态。"""
        self.form = form

    def _detect_form(self, prompt: str, system: str = "") -> str:
        """从 prompt/system 推断 form。"""
        if self.form:
            return self.form
        if "form=expr" in prompt or "form=expr" in system:
            return "expr"
        if "form=func" in prompt or "form=func" in system:
            return "func"
        if "form=class" in prompt or "form=class" in system:
            return "class"
        # 看 prompt 模板特征
        if "Qlib 算子白名单" in prompt and "Python 函数签名" not in prompt:
            return "expr"
        if "Python 因子函数" in prompt or "def factor_func" in prompt:
            return "func"
        if "Python 策略类" in prompt or "完整策略类" in prompt:
            return "class"
        return "func"  # 兜底

    def chat(
        self,
        prompt,
        system="",
        temperature=0.7,
        max_tokens=2048,
        json_mode=False,
    ) -> LLMResponse:
        _ = json_mode
        form = self._detect_form(prompt, system)
        if form == "expr":
            code = "($close - Ref($close, 20)) / Ref($close, 20)"
        elif form == "func":
            code = (
                "def factor_func(df):\n"
                "    import pandas as pd\n"
                "    return (df['$close'] - df['$close'].shift(20)) / df['$close'].shift(20)\n"
            )
        else:  # class
            code = (
                "import pandas as pd\n"
                "import numpy as np\n"
                "\n"
                "class MomentumStrategy:\n"
                "    def __init__(self, lookback=20, top_n=5):\n"
                "        self.lookback = lookback\n"
                "        self.top_n = top_n\n"
                "\n"
                "    def generate_target(self, trade_date, current_holdings, history, cash):\n"
                "        closes = history['$close'].unstack(level='instrument')\n"
                "        mom = (closes.iloc[-1] - closes.iloc[-1 - self.lookback]) / closes.iloc[-1 - self.lookback]\n"
                "        top = mom.dropna().sort_values(ascending=False).head(self.top_n)\n"
                "        w = 1.0 / self.top_n\n"
                "        return {c: w for c in top.index}\n"
            )
        limit_match = re.search(r"selection_count`? 不得超过 (\d+)", prompt)
        selection_count = int(limit_match.group(1)) if limit_match else 5
        parameter_constraints = (
            {
                "lookback": {"type": "integer", "minimum": 1, "maximum": 20},
                "top_n": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": selection_count,
                },
            }
            if form == "class"
            else {}
        )
        content = json.dumps(
            {
                "schema_version": 1,
                "form": form,
                "code": code,
                "contract": {
                    "required_fields": ["$close"],
                    "max_signal_lookback_sessions": 20,
                    "signal_time": "close",
                    "execution_time": "next_open",
                    "rebalance_every_sessions": 1,
                    "max_holding_sessions": None,
                    "selection_count": selection_count,
                    "parameter_constraints": parameter_constraints,
                },
            },
            ensure_ascii=False,
            sort_keys=True,
        )

        return LLMResponse(
            content=content,
            backend=self.backend,
            model=self.model,
        )

    def is_available(self) -> bool:
        return True


# ============= OpenAI Backend =============


class OpenAIClient(LLMClient):
    backend = "openai"

    def __init__(
        self, api_key: str | None = None, model: str | None = None, base_url: str | None = None
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY 未配置")
        if is_minimax_compat_endpoint(self.base_url, self.model):
            raise ValueError("OPENAI_* 当前指向 MiniMax；请选择 AI 工厂中的 MiniMax M3")

    def chat(
        self,
        prompt,
        system="",
        temperature=0.7,
        max_tokens=2048,
        json_mode=False,
    ) -> LLMResponse:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")
        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        request = {
            "model": self.model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        resp = client.chat.completions.create(
            **request,
        )
        content = resp.choices[0].message.content
        return LLMResponse(
            content=content,
            backend=self.backend,
            model=self.model,
            usage=(
                resp.usage.model_dump()
                if hasattr(resp.usage, "model_dump")
                else dict(resp.usage) if resp.usage else None
            ),
            raw=resp,
        )

    def is_available(self) -> bool:
        return bool(self.api_key)


# ============= Anthropic Backend =============


class AnthropicClient(LLMClient):
    backend = "anthropic"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20240620")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY 未配置")

    def chat(
        self,
        prompt,
        system="",
        temperature=0.7,
        max_tokens=2048,
        json_mode=False,
    ) -> LLMResponse:
        _ = json_mode
        try:
            import anthropic
        except ImportError:
            raise ImportError("请安装 anthropic: pip install anthropic")
        client = anthropic.Anthropic(api_key=self.api_key)
        resp = client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system or "You are a helpful assistant.",
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        content = resp.content[0].text
        return LLMResponse(
            content=content,
            backend=self.backend,
            model=self.model,
            usage={
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
            },
            raw=resp,
        )

    def is_available(self) -> bool:
        return bool(self.api_key)


# ============= DeepSeek Backend =============


class DeepSeekClient(LLMClient):
    """DeepSeek 用 OpenAI 兼容 API。"""

    backend = "deepseek"

    def __init__(
        self, api_key: str | None = None, model: str | None = None, base_url: str | None = None
    ):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.model = model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        self.base_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY 未配置")

    def chat(
        self,
        prompt,
        system="",
        temperature=0.7,
        max_tokens=2048,
        json_mode=False,
    ) -> LLMResponse:
        _ = json_mode
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")
        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(
            model=self.model,
            messages=msgs,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content
        return LLMResponse(
            content=content,
            backend=self.backend,
            model=self.model,
            usage=(
                resp.usage.model_dump()
                if hasattr(resp.usage, "model_dump")
                else dict(resp.usage) if resp.usage else None
            ),
            raw=resp,
        )

    def is_available(self) -> bool:
        return bool(self.api_key)


# ============= Qwen Backend =============


class QwenClient(LLMClient):
    """Qwen（DashScope）用 OpenAI 兼容 API。"""

    backend = "qwen"

    def __init__(
        self, api_key: str | None = None, model: str | None = None, base_url: str | None = None
    ):
        self.api_key = api_key or os.getenv("QWEN_API_KEY")
        self.model = model or os.getenv("QWEN_MODEL", "qwen-max")
        self.base_url = base_url or os.getenv(
            "QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        if not self.api_key:
            raise ValueError("QWEN_API_KEY 未配置")

    def chat(
        self,
        prompt,
        system="",
        temperature=0.7,
        max_tokens=2048,
        json_mode=False,
    ) -> LLMResponse:
        _ = json_mode
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")
        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(
            model=self.model,
            messages=msgs,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content
        return LLMResponse(
            content=content,
            backend=self.backend,
            model=self.model,
            usage=(
                resp.usage.model_dump()
                if hasattr(resp.usage, "model_dump")
                else dict(resp.usage) if resp.usage else None
            ),
            raw=resp,
        )

    def is_available(self) -> bool:
        return bool(self.api_key)


# ============= MiniMax Backend =============


class MiniMaxClient(LLMClient):
    """MiniMax M3 through the official China OpenAI-compatible endpoint."""

    backend = "minimax"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ):
        legacy_minimax = is_minimax_compat_endpoint(
            os.getenv("OPENAI_BASE_URL"),
            os.getenv("OPENAI_MODEL"),
        )
        legacy_key = os.getenv("OPENAI_API_KEY") if legacy_minimax else None
        self.api_key = api_key or os.getenv("MINIMAX_API_KEY") or legacy_key
        self.model = (
            model
            or os.getenv("MINIMAX_MODEL")
            or (os.getenv("OPENAI_MODEL") if legacy_minimax else None)
            or "MiniMax-M3"
        )
        self.base_url = (
            base_url
            or os.getenv("MINIMAX_BASE_URL")
            or (os.getenv("OPENAI_BASE_URL") if legacy_minimax else None)
            or "https://api.minimaxi.com/v1"
        )
        if not self.api_key:
            raise ValueError("MINIMAX_API_KEY 未配置")

    def chat(
        self,
        prompt,
        system="",
        temperature=0.7,
        max_tokens=2048,
        json_mode=False,
    ) -> LLMResponse:
        _ = json_mode
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError('请安装 LLM 依赖: pip install -e ".[llm]"') from None
        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_tokens,
                extra_body={"reasoning_split": True},
            )
        except Exception as exc:  # noqa: BLE001 - SDK/provider errors are not uniform
            raise RuntimeError(f"MiniMax API 调用失败: {type(exc).__name__}") from None
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            if getattr(response.choices[0], "finish_reason", None) == "length":
                raise RuntimeError("MiniMax 生成长度不足，未返回完整策略")
            raise RuntimeError("MiniMax API 返回空 content")
        return LLMResponse(
            content=content,
            backend=self.backend,
            model=self.model,
            usage=(
                response.usage.model_dump()
                if hasattr(response.usage, "model_dump")
                else dict(response.usage) if response.usage else None
            ),
            raw=response,
        )

    def is_available(self) -> bool:
        return bool(self.api_key)


# ============= Factory =============

_BACKENDS: dict[str, type[LLMClient]] = {
    "openai": OpenAIClient,
    "anthropic": AnthropicClient,
    "deepseek": DeepSeekClient,
    "qwen": QwenClient,
    "minimax": MiniMaxClient,
    "mock": MockClient,
}


def create_client(backend: str = "mock", **kwargs) -> LLMClient:
    """创建明确请求的客户端；真实 backend 失败时不得伪装成 mock。"""
    backend = backend.lower()
    if backend not in _BACKENDS:
        raise ValueError(f"未知 backend: {backend}, 可选: {list(_BACKENDS.keys())}")
    cls = _BACKENDS[backend]
    client = cls(**kwargs)
    if not client.is_available():
        raise RuntimeError(f"[BLOCKED] {backend} 不可用")
    return client


# 兼容旧调用
LLMClient.create = staticmethod(create_client)


# ============= CLI 入口 =============


def _cli():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="mock")
    parser.add_argument("--prompt", default="你好")
    parser.add_argument("--system", default="")
    args = parser.parse_args()

    client = create_client(args.backend)
    print(f"backend: {client.backend}")
    print(f"available: {client.is_available()}")
    resp = client.chat(args.prompt, system=args.system)
    print(f"\n=== 响应 ===\n{resp.content}\n===")


if __name__ == "__main__":
    _cli()
