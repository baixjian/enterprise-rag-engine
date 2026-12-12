"""OpenAI 兼容 Chat 客户端（改写与答案生成共用）。"""
from __future__ import annotations

from typing import Sequence

from ..config import LLMConfig
from ..errors import ConfigError, UpstreamError
from ..http import JsonClient


class ChatClient:
    def __init__(self, cfg: LLMConfig):
        if not cfg.base_url or not cfg.model:
            raise ConfigError("需要配置 llm.base_url 与 llm.model")
        self.cfg = cfg
        self.url = cfg.base_url.rstrip("/") + "/chat/completions"
        self._client = JsonClient(api_key=cfg.api_key, timeout_s=cfg.timeout_s, max_retries=1, name="llm")

    def chat(self, messages: Sequence[dict[str, str]], *, temperature: float | None = None, max_tokens: int | None = None) -> str:
        data = self._client.post(
            self.url,
            {
                "model": self.cfg.model,
                "messages": list(messages),
                "temperature": self.cfg.temperature if temperature is None else temperature,
                "max_tokens": max_tokens or self.cfg.max_tokens,
            },
        )
        try:
            return str(data["choices"][0]["message"]["content"] or "")
        except (KeyError, IndexError, TypeError) as exc:
            raise UpstreamError("LLM 响应格式不符合 OpenAI 规范") from exc
