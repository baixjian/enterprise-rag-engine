"""内存向量后端：稠密(余弦) + BM25 + RRF/加权融合，语义与 Milvus 后端对齐。

用途：单元测试、本地演示、无 Milvus 的开发环境。进程内存储，重启即丢失；规模建议 < 10 万块。
"""
from __future__ import annotations

import math
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..models import Candidate, ChunkRecord
from ..retrieval.fusion import FusionConfig, rrf_fuse, weighted_fuse
from ..security.filters import SearchFilter
from ..text.tokenizer import tokenize
from .base import VectorStore


@dataclass
class _Row:
    rec: ChunkRecord
    vec: np.ndarray
    tf: Counter
    length: int


class MemoryVectorStore(VectorStore):
    name = "memory"
    K1 = 1.2
    B = 0.75

    def __init__(self) -> None:
        self._rows: dict[str, _Row] = {}
        self._df: Counter = Counter()
        self._total_len = 0
        self._lock = threading.RLock()
        self._dim = 0

    # ------------------------------------------------------------------
    def ensure_ready(self, dim: int, *, create: bool = True) -> None:
        self._dim = dim

    def ping(self) -> bool:
        return True

    def __len__(self) -> int:
        return len(self._rows)

    def _remove(self, chunk_id: str) -> None:
        row = self._rows.pop(chunk_id, None)
        if row is None:
            return
        for t in row.tf:
            self._df[t] -= 1
            if self._df[t] <= 0:
                del self._df[t]
        self._total_len -= row.length

    def upsert(self, records: Sequence[ChunkRecord]) -> int:
        with self._lock:
            for r in records:
                self._remove(r.chunk_id)
                vec = np.asarray(r.dense_vector, dtype=np.float32)
                n = np.linalg.norm(vec)
                vec = vec / n if n > 0 else vec
                toks = tokenize(r.content)
                tf = Counter(toks)
                self._rows[r.chunk_id] = _Row(r, vec, tf, len(toks))
                for t in tf:
                    self._df[t] += 1
                self._total_len += len(toks)
        return len(records)

    def delete_doc(self, tenant_id, doc_id, *, version=None, below_version=None) -> None:
        with self._lock:
            for cid in [
                cid
                for cid, row in self._rows.items()
                if row.rec.tenant_id == tenant_id
                and row.rec.doc_id == doc_id
                and (version is None or row.rec.doc_version == version)
                and (below_version is None or row.rec.doc_version < below_version)
            ]:
                self._remove(cid)

    def count_doc(self, tenant_id, doc_id, *, version, status=None) -> int:
        with self._lock:
            return sum(
                1
                for row in self._rows.values()
                if row.rec.tenant_id == tenant_id
                and row.rec.doc_id == doc_id
                and row.rec.doc_version == version
                and (status is None or row.rec.status == status)
            )

    def update_acl(self, tenant_id, doc_id, acl_groups, access_level) -> int:
        n = 0
        with self._lock:
            for row in self._rows.values():
                if row.rec.tenant_id == tenant_id and row.rec.doc_id == doc_id:
                    row.rec.acl_groups = list(acl_groups)
                    row.rec.access_level = access_level
                    n += 1
        return n

    def iter_records(self):
        with self._lock:
            return [row.rec for row in self._rows.values()]

    # ------------------------------------------------------------------
    @staticmethod
    def _cand(rec: ChunkRecord, key: str, score: float) -> Candidate:
        return Candidate(
            chunk_id=rec.chunk_id,
            doc_id=rec.doc_id,
            doc_version=rec.doc_version,
            kb_id=rec.kb_id,
            parent_id=rec.parent_id,
            content=rec.content,
            title_path=rec.title_path,
            source=rec.source,
            score=score,
            scores={key: score},
            category=rec.category,
            doc_type=rec.doc_type,
            access_level=rec.access_level,
            updated_at=rec.updated_at,
        )

    def _visible(self, flt: SearchFilter) -> list[_Row]:
        return [row for row in self._rows.values() if flt.matches(row.rec)]

    def dense_search(self, vector, flt, limit) -> list[Candidate]:
        q = np.asarray(vector, dtype=np.float32)
        n = np.linalg.norm(q)
        q = q / n if n > 0 else q
        with self._lock:
            rows = self._visible(flt)
            if not rows:
                return []
            mat = np.stack([r.vec for r in rows])
            sims = mat @ q
            order = sorted(range(len(rows)), key=lambda i: (-float(sims[i]), rows[i].rec.chunk_id))[:limit]
            return [self._cand(rows[i].rec, "dense", float(sims[i])) for i in order]

    def sparse_search(self, text, flt, limit) -> list[Candidate]:
        q_tokens = set(tokenize(text))
        if not q_tokens:
            return []
        with self._lock:
            n_docs = max(len(self._rows), 1)
            avgdl = (self._total_len / n_docs) or 1.0
            idf = {t: math.log(1 + (n_docs - self._df.get(t, 0) + 0.5) / (self._df.get(t, 0) + 0.5)) for t in q_tokens}
            scored: list[tuple[float, _Row]] = []
            for row in self._visible(flt):
                s = 0.0
                for t in q_tokens:
                    f = row.tf.get(t, 0)
                    if f:
                        s += idf[t] * f * (self.K1 + 1) / (f + self.K1 * (1 - self.B + self.B * row.length / avgdl))
                if s > 0:
                    scored.append((s, row))
            scored.sort(key=lambda x: (-x[0], x[1].rec.chunk_id))
            return [self._cand(r.rec, "sparse", s) for s, r in scored[:limit]]

    def hybrid_search(self, vector, text, flt, *, limit, dense_limit, sparse_limit, fusion: FusionConfig) -> list[Candidate]:
        dense = self.dense_search(vector, flt, dense_limit)
        sparse = self.sparse_search(text, flt, sparse_limit)
        if fusion.type == "weighted":
            return weighted_fuse([dense, sparse], ["dense", "sparse"], fusion.weights, limit)
        return rrf_fuse([dense, sparse], ["dense", "sparse"], fusion.rrf_k, limit)
