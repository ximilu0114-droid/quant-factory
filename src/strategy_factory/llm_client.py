"""多模型 LLM 客户端。

支持的 backend：
- openai     OpenAI（gpt-4o / gpt-4o-mini）
- anthropic  Anthropic（claude-3-5-sonnet）
- deepseek   DeepSeek（deepseek-chat）
- qwen       阿里 Qwen（qwen-max / qwen-plus）
- mock       离线 mock（用于测试和没 key 的情况）

用法：
    client = LLMClient.create(backend="openai")
    resp = client.chat("你好", system="你是助手")
    print(resp)
"""
from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
from loguru import logger

# 加载 .env
_ENV_PATH = _PROJECT_ROOT / ".env"
if _ENV_PATH.exists():
    load_dotenv(_ENV_PATH, override=False)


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

    def chat(self, prompt, system="", temperature=0.7, max_tokens=2048) -> LLMResponse:
        form = self._detect_form(prompt, system)
        if form == "expr":
            content = "($close - Ref($close, 20)) / Ref($close, 20)"
        elif form == "func":
            content = (
                "def factor_func(df):\n"
                "    import pandas as pd\n"
                "    return (df['$close'] - df['$close'].shift(20)) / df['$close'].shift(20)\n"
            )
        else:  # class
            content = (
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

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 base_url: str | None = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY 未配置")

    def chat(self, prompt, system="", temperature=0.7, max_tokens=2048) -> LLMResponse:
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
            usage=resp.usage.model_dump() if hasattr(resp.usage, "model_dump") else dict(resp.usage) if resp.usage else None,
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

    def chat(self, prompt, system="", temperature=0.7, max_tokens=2048) -> LLMResponse:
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
            usage={"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens},
            raw=resp,
        )

    def is_available(self) -> bool:
        return bool(self.api_key)


# ============= DeepSeek Backend =============

class DeepSeekClient(LLMClient):
    """DeepSeek 用 OpenAI 兼容 API。"""
    backend = "deepseek"

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 base_url: str | None = None):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.model = model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        self.base_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY 未配置")

    def chat(self, prompt, system="", temperature=0.7, max_tokens=2048) -> LLMResponse:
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
            usage=resp.usage.model_dump() if hasattr(resp.usage, "model_dump") else dict(resp.usage) if resp.usage else None,
            raw=resp,
        )

    def is_available(self) -> bool:
        return bool(self.api_key)


# ============= Qwen Backend =============

class QwenClient(LLMClient):
    """Qwen（DashScope）用 OpenAI 兼容 API。"""
    backend = "qwen"

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 base_url: str | None = None):
        self.api_key = api_key or os.getenv("QWEN_API_KEY")
        self.model = model or os.getenv("QWEN_MODEL", "qwen-max")
        self.base_url = base_url or os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        if not self.api_key:
            raise ValueError("QWEN_API_KEY 未配置")

    def chat(self, prompt, system="", temperature=0.7, max_tokens=2048) -> LLMResponse:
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
            usage=resp.usage.model_dump() if hasattr(resp.usage, "model_dump") else dict(resp.usage) if resp.usage else None,
            raw=resp,
        )

    def is_available(self) -> bool:
        return bool(self.api_key)


# ============= Factory =============

_BACKENDS: dict[str, type[LLMClient]] = {
    "openai": OpenAIClient,
    "anthropic": AnthropicClient,
    "deepseek": DeepSeekClient,
    "qwen": QwenClient,
    "mock": MockClient,
}


def create_client(backend: str = "mock", **kwargs) -> LLMClient:
    """工厂方法创建 LLM 客户端。

    如果 backend 不可用（缺 key），自动 fallback 到 mock。
    """
    backend = backend.lower()
    if backend not in _BACKENDS:
        raise ValueError(f"未知 backend: {backend}, 可选: {list(_BACKENDS.keys())}")
    cls = _BACKENDS[backend]
    try:
        client = cls(**kwargs)
        if hasattr(client, "is_available") and not client.is_available():
            raise ValueError(f"{backend} 不可用")
        return client
    except Exception as e:
        logger.warning(f"创建 {backend} 客户端失败 ({e})，fallback 到 mock")
        return MockClient()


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
