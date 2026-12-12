"""多路召回融合：RRF 与加权融合（供内存后端使用；Milvus 后端使用服务端 RRFRanker/WeightedRanker）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from ..models import Candidate


@dataclass
class FusionConfig:
    type: str = "rrf"  # rrf | weighted
    rrf_k: int = 60
    weights: list[float] = field(default_factory=lambda: [0.6, 0.4])  # [dense, sparse]


def rrf_fuse(routes: Sequence[Sequence[Candidate]], names: Sequence[str], k: int = 60, limit: int = 50) -> list[Candidate]:
    """score(d) = Σ 1 / (k + rank_i(d))，rank 从 1 开始。不依赖各路原始分数的量纲。"""
    merged: dict[str, Candidate] = {}
    fused: dict[str, float] = {}
    for route, name in zip(routes, names):
        for rank, c in enumerate(route, start=1):
            if c.chunk_id not in merged:
                merged[c.chunk_id] = Candidate(**{**c.__dict__, "scores": dict(c.scores)})
            merged[c.chunk_id].scores[name] = c.scores.get(name, c.score)
            fused[c.chunk_id] = fused.get(c.chunk_id, 0.0) + 1.0 / (k + rank)
    return _finish(merged, fused, limit)


def weighted_fuse(
    routes: Sequence[Sequence[Candidate]], names: Sequence[str], weights: Sequence[float], limit: int = 50
) -> list[Candidate]:
    """各路分数先做 min-max 归一化，再加权求和。"""
    merged: dict[str, Candidate] = {}
    fused: dict[str, float] = {}
    for route, name, w in zip(routes, names, weights):
        if not route:
            continue
        vals = [c.scores.get(name, c.score) for c in route]
        lo, hi = min(vals), max(vals)
        for c, v in zip(route, vals):
            if c.chunk_id not in merged:
                merged[c.chunk_id] = Candidate(**{**c.__dict__, "scores": dict(c.scores)})
            merged[c.chunk_id].scores[name] = v
            norm = 1.0 if hi == lo else (v - lo) / (hi - lo)
            fused[c.chunk_id] = fused.get(c.chunk_id, 0.0) + w * norm
    return _finish(merged, fused, limit)


def _finish(merged: dict[str, Candidate], fused: dict[str, float], limit: int) -> list[Candidate]:
    out = []
    for cid, c in merged.items():
        c.score = fused[cid]
        c.scores["fused"] = fused[cid]
        out.append(c)
    out.sort(key=lambda x: (-x.score, x.chunk_id))
    return out[:limit]
