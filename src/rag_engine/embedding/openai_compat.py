"""OpenAI 兼容 Embedding 服务（OpenAI / vLLM / HuggingFace TEI / Ollama / 各云厂商）。"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..config import EmbeddingConfig
from ..errors import ConfigError, UpstreamError
from ..http import JsonClient
from .base import Embedder, l2_normalize


class OpenAICompatEmbedder(Embedder):
    def __init__(self, cfg: EmbeddingConfig):
        if not cfg.base_url:
            raise ConfigError("embedding.base_url 未配置")
        self.cfg = cfg
        self.url = cfg.base_url.rstrip("/") + "/embeddings"
        self.model_id = cfg.model
        self._client = JsonClient(api_key=cfg.api_key, timeout_s=cfg.timeout_s, max_retries=cfg.max_retries, name="embedding")
        self.dim = cfg.dim or 0
        if not self.dim:  # 探测维度
            self.dim = int(self._embed_batch(["dimension probe"]).shape[1])

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        data = self._client.post(self.url, {"model": self.cfg.model, "input": texts})
        try:
            items = sorted(data["data"], key=lambda x: x["index"])
            arr = np.asarray([it["embedding"] for it in items], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise UpstreamError("Embedding 响应格式不符合 OpenAI 规范") from exc
        if arr.shape[0] != len(texts):
            raise UpstreamError(f"Embedding 返回数量不匹配: 期望 {len(texts)}，得到 {arr.shape[0]}")
        if getattr(self, "dim", 0) and arr.shape[1] != self.dim:
            raise UpstreamError(f"Embedding 维度不匹配: 配置 {self.dim}，实际 {arr.shape[1]}")
        return arr

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = []
        bs = max(1, self.cfg.batch_size)
        for i in range(0, len(texts), bs):
            out.append(self._embed_batch(list(texts[i : i + bs])))
        arr = np.concatenate(out, axis=0)
        return l2_normalize(arr) if self.cfg.normalize else arr

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        p = self.cfg.doc_prefix
        return self._embed([p + t for t in texts] if p else texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self.cfg.query_prefix + text])[0]
