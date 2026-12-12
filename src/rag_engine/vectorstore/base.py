"""向量存储抽象。检索层只依赖该接口，因此 Milvus 可被替换（或在测试中使用内存后端）。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from ..config import Settings
from ..errors import ConfigError
from ..models import Candidate, ChunkRecord
from ..retrieval.fusion import FusionConfig
from ..security.filters import SearchFilter


class VectorStore(ABC):
    name = "store"

    @abstractmethod
    def ensure_ready(self, dim: int, *, create: bool = True) -> None:
        """创建（或校验）collection/索引并加载。dim 为 Embedding 维度。"""

    @abstractmethod
    def upsert(self, records: Sequence[ChunkRecord]) -> int: ...

    @abstractmethod
    def delete_doc(self, tenant_id: str, doc_id: str, *, version: int | None = None, below_version: int | None = None) -> None: ...

    @abstractmethod
    def count_doc(self, tenant_id: str, doc_id: str, *, version: int, status: str | None = None) -> int: ...

    @abstractmethod
    def dense_search(self, vector: np.ndarray, flt: SearchFilter, limit: int) -> list[Candidate]: ...

    @abstractmethod
    def sparse_search(self, text: str, flt: SearchFilter, limit: int) -> list[Candidate]: ...

    @abstractmethod
    def hybrid_search(
        self,
        vector: np.ndarray,
        text: str,
        flt: SearchFilter,
        *,
        limit: int,
        dense_limit: int,
        sparse_limit: int,
        fusion: FusionConfig,
    ) -> list[Candidate]: ...

    @abstractmethod
    def update_acl(self, tenant_id: str, doc_id: str, acl_groups: list[str], access_level: int) -> int:
        """更新某文档所有块的 acl_groups / access_level，返回受影响块数。"""

    @abstractmethod
    def ping(self) -> bool: ...

    def close(self) -> None:  # pragma: no cover
        return None


def build_store(settings: Settings) -> VectorStore:
    backend = settings.store.backend
    if backend == "memory":
        from .memory import MemoryVectorStore

        return MemoryVectorStore()
    if backend == "milvus":
        from .milvus_store import MilvusVectorStore

        return MilvusVectorStore(settings.milvus)
    raise ConfigError(f"未知 store.backend: {backend}")
