"""哈希特征向量（Feature Hashing）：确定性、零依赖、无需下载模型。

仅用于开发 / 测试 / 演示：它只能捕捉词面相似，没有真正的语义理解。生产请使用 openai 兼容服务或本地模型。
"""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from ..text.tokenizer import tokenize
from .base import Embedder, l2_normalize


class HashEmbedder(Embedder):
    def __init__(self, dim: int = 256, model_id: str = "hash-v1"):
        self.dim = dim
        self.model_id = f"{model_id}-{dim}"

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text, unigrams=True):
            h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
            idx = h % self.dim
            sign = 1.0 if (h >> 63) & 1 else -1.0
            v[idx] += sign
        return v

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.stack([self._one(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._one(text))
