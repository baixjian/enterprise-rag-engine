"""Embedding 抽象与工厂。"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from ..config import EmbeddingConfig
from ..errors import ConfigError


class Embedder(ABC):
    model_id: str = ""
    dim: int = 0

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """返回 shape=(n, dim) 的 float32 数组。"""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """返回 shape=(dim,) 的 float32 数组。"""

    @property
    def fingerprint(self) -> str:
        """模型标识：写入文档 content_hash，更换模型后同一文档会被重新向量化。"""
        return hashlib.sha1(f"{self.model_id}:{self.dim}".encode()).hexdigest()[:10]


def l2_normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    if m.ndim == 1:
        n = np.linalg.norm(m)
        return m / n if n > 0 else m
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


def build_embedder(cfg: EmbeddingConfig) -> Embedder:
    p = cfg.provider.lower()
    if p == "hash":
        from .hash_embedder import HashEmbedder

        return HashEmbedder(dim=cfg.dim or 256, model_id=cfg.model or "hash-v1")
    if p == "openai":
        from .openai_compat import OpenAICompatEmbedder

        return OpenAICompatEmbedder(cfg)
    if p == "sentence_transformers":
        from .local import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(cfg)
    raise ConfigError(f"未知 embedding.provider: {cfg.provider}")
