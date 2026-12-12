"""本地 sentence-transformers 模型（需 pip install 'rag-engine[local-models]'）。"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..config import EmbeddingConfig
from ..errors import ConfigError
from .base import Embedder


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, cfg: EmbeddingConfig):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ConfigError("需要安装 sentence-transformers: pip install 'rag-engine[local-models]'") from exc
        self.cfg = cfg
        self._model = SentenceTransformer(cfg.model)
        self.model_id = cfg.model
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        p = self.cfg.doc_prefix
        return np.asarray(
            self._model.encode([p + t for t in texts], batch_size=self.cfg.batch_size, normalize_embeddings=self.cfg.normalize),
            dtype=np.float32,
        )

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(
            self._model.encode([self.cfg.query_prefix + text], normalize_embeddings=self.cfg.normalize)[0], dtype=np.float32
        )
