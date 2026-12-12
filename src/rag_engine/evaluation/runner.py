"""离线评测：同一数据集对比 Dense / Sparse / Hybrid / Hybrid+Rerank，输出 Recall/MRR/NDCG/延迟。

数据集 JSONL，每行：{"query": "...", "relevant": ["文档标题或doc_id或文件名", ...], "kb_ids": ["可选"]}
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from ..models import Identity, RetrievalRequest
from ..retrieval.service import RetrievalService
from .metrics import mrr_at_k, ndcg_at_k, percentile, precision_at_k, recall_at_k

STRATEGIES: dict[str, dict[str, Any]] = {
    "dense": {"mode": "dense", "rerank": False},
    "sparse": {"mode": "sparse", "rerank": False},
    "hybrid": {"mode": "hybrid", "rerank": False},
    "hybrid_rerank": {"mode": "hybrid", "rerank": True},
}


@dataclass
class EvalCase:
    query: str
    relevant: list[str]
    kb_ids: list[str] | None = None


def load_dataset(path: str | Path) -> list[EvalCase]:
    cases = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        d = json.loads(line)
        if "query" not in d or not d.get("relevant"):
            raise ValueError(f"数据集第 {n} 行缺少 query 或 relevant")
        cases.append(EvalCase(d["query"], list(d["relevant"]), d.get("kb_ids")))
    return cases


@dataclass
class StrategyReport:
    strategy: str
    k: int
    n: int
    recall: float
    precision: float
    mrr: float
    ndcg: float
    p50_ms: float
    p95_ms: float
    errors: int = 0
    per_query: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d.pop("per_query")
        return d


def evaluate(service: RetrievalService, identity: Identity, cases: list[EvalCase], *, k: int = 10, strategies: list[str] | None = None) -> list[StrategyReport]:
    names = strategies or list(STRATEGIES)
    saved_cache = service.cache
    service.cache = None  # 评测不使用缓存，保证延迟真实
    try:
        return [_run_strategy(service, identity, cases, name, k) for name in names]
    finally:
        service.cache = saved_cache


def _run_strategy(service: RetrievalService, identity: Identity, cases: list[EvalCase], name: str, k: int) -> StrategyReport:
    if name not in STRATEGIES:
        raise ValueError(f"未知策略 {name}，可选 {sorted(STRATEGIES)}")
    opts = STRATEGIES[name]
    recalls, precs, mrrs, ndcgs, lat = [], [], [], [], []
    per_query, errors = [], 0
    for case in cases:
        t0 = time.perf_counter()
        try:
            res = service.retrieve(
                RetrievalRequest(query=case.query, kb_ids=case.kb_ids, top_k=k, mode=opts["mode"], rerank=opts["rerank"]), identity
            )
        except Exception as exc:
            errors += 1
            per_query.append({"query": case.query, "error": str(exc)})
            continue
        lat.append((time.perf_counter() - t0) * 1000)
        relevant = set(case.relevant)
        seen_docs: set[str] = set()
        hits: list[bool] = []
        matched: set[str] = set()
        for it in res.items:
            if it.doc_id in seen_docs:
                continue
            seen_docs.add(it.doc_id)
            keys = {it.doc_id, it.title, it.source}
            hit_keys = keys & relevant
            hits.append(bool(hit_keys))
            matched |= hit_keys
        total = len(relevant)
        recalls.append(len(matched) / total)
        precs.append(precision_at_k(hits, k))
        mrrs.append(mrr_at_k(hits, k))
        ndcgs.append(ndcg_at_k(hits, total, k))
        per_query.append({"query": case.query, "hit": any(hits), "ranked_docs": [i.title for i in res.items][:k]})
    n = len(recalls)
    avg = lambda xs: round(mean(xs), 4) if xs else 0.0  # noqa: E731
    return StrategyReport(
        strategy=name, k=k, n=n, recall=avg(recalls), precision=avg(precs), mrr=avg(mrrs), ndcg=avg(ndcgs),
        p50_ms=round(percentile(lat, 50), 2), p95_ms=round(percentile(lat, 95), 2), errors=errors, per_query=per_query,
    )  # fmt: skip


def format_table(reports: list[StrategyReport]) -> str:
    k = reports[0].k if reports else 10
    head = f"{'strategy':<16}{'n':>4}{f'Recall@{k}':>12}{f'P@{k}':>8}{f'MRR@{k}':>9}{f'NDCG@{k}':>10}{'P50ms':>9}{'P95ms':>9}{'err':>5}"
    rows = [head, "-" * len(head)]
    for r in reports:
        rows.append(f"{r.strategy:<16}{r.n:>4}{r.recall:>12.4f}{r.precision:>8.3f}{r.mrr:>9.4f}{r.ndcg:>10.4f}{r.p50_ms:>9.1f}{r.p95_ms:>9.1f}{r.errors:>5}")
    return "\n".join(rows)
