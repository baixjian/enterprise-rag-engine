"""RetrievalService：对外唯一的检索入口（LangChain/LangGraph/HTTP 都只依赖它）。

流程：权限过滤 → 查询处理 → 缓存 → Embedding → 混合召回（含降级）→ 元数据库权威校验 → 精排（含降级）→ 上下文构建 → 审计。
每个阶段独立计时、独立超时；任一非关键阶段失败都会降级而不是让请求失败，但降级路径同样带权限过滤。
"""
from __future__ import annotations

import concurrent.futures
import contextvars
import json
import logging
import threading
from collections import OrderedDict
from typing import Any, Callable, TypeVar

import numpy as np

from ..config import RetrievalConfig
from ..embedding.base import Embedder
from ..errors import OverloadedError, StageTimeout, UpstreamError, ValidationError
from ..metadata.store import MetadataStore
from ..models import Candidate, DocumentRecord, Identity, RetrievalRequest, RetrievalResult
from ..observability.audit import AuditLogger
from ..observability.metrics import CACHE_TOTAL, INFLIGHT, RESULTS_COUNT
from ..observability.tracing import Trace
from ..rerank.base import Reranker
from ..security.filters import SearchFilter
from ..vectorstore.base import VectorStore
from .cache import CacheBackend, make_key
from .context_builder import ContextBuilder
from .fusion import FusionConfig
from .query_processor import ProcessedQuery, QueryProcessor

log = logging.getLogger("rag.retrieval")
T = TypeVar("T")


class RetrievalService:
    def __init__(
        self,
        cfg: RetrievalConfig,
        *,
        embedder: Embedder,
        store: VectorStore,
        meta: MetadataStore,
        reranker: Reranker | None,
        cache: CacheBackend | None,
        query_processor: QueryProcessor,
        context_builder: ContextBuilder,
        audit: AuditLogger | None = None,
        store_tag: str = "",
    ):
        self.cfg = cfg
        self.embedder = embedder
        self.store = store
        self.meta = meta
        self.reranker = reranker
        self.cache = cache if cfg.cache_enabled else None
        self.qp = query_processor
        self.cb = context_builder
        self.audit = audit
        self.store_tag = store_tag or store.name
        self.fusion = FusionConfig(type=cfg.fusion, rrf_k=cfg.rrf_k, weights=list(cfg.fusion_weights))
        self._sem = threading.BoundedSemaphore(cfg.max_concurrency)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(4, cfg.max_concurrency * 2), thread_name_prefix="stage")
        self._emb_cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._emb_lock = threading.Lock()

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------
    def retrieve(self, req: RetrievalRequest, identity: Identity) -> RetrievalResult:
        if not self._sem.acquire(timeout=self.cfg.acquire_timeout_s):
            raise OverloadedError("检索并发已达上限，请稍后重试")
        INFLIGHT.inc()
        try:
            return self._retrieve(req, identity)
        finally:
            INFLIGHT.dec()
            self._sem.release()

    def invalidate(self, tenant_id: str) -> None:
        """入库/删除/ACL 变更后调用：递增租户 epoch，使旧缓存失效。"""
        if self.cache is not None:
            try:
                self.cache.bump_epoch(tenant_id)
            except Exception:
                log.exception("cache epoch bump failed")

    # ------------------------------------------------------------------
    def _retrieve(self, req: RetrievalRequest, identity: Identity) -> RetrievalResult:
        trace = Trace()
        top_k = req.top_k if req.top_k is not None else self.cfg.default_top_k
        if top_k < 1 or top_k > self.cfg.max_top_k:
            raise ValidationError(f"top_k 必须在 1~{self.cfg.max_top_k} 之间")
        flt = SearchFilter.for_identity(identity, req.kb_ids)

        with trace.stage("query_processing"):
            pq = self._process_query(req, trace)
        mode = pq.mode
        rerank_on = self.reranker is not None and (req.rerank if req.rerank is not None else self.cfg.rerank_enabled)
        trace.info.update({"mode": mode, "rewritten": pq.rewritten, "reranked": False})

        cache_key = None
        if self.cache is not None:
            cache_key = self._cache_key(identity, flt, pq, top_k, rerank_on)
            hit = self._cache_get(cache_key)
            if hit is not None:
                hit.cache_hit = True
                hit.trace = {"cache": "hit", **trace.to_dict()}
                CACHE_TOTAL.inc(result="hit")
                self._audit(identity, req, hit, mode)
                return hit
            CACHE_TOTAL.inc(result="miss")

        vector = None
        if mode in ("dense", "hybrid"):
            try:
                with trace.stage("embedding"):
                    vector = self._run(lambda: self._embed_query(pq.text), self.cfg.embed_timeout_s, "embedding")
            except Exception as exc:
                if mode == "dense":
                    raise UpstreamError(f"Embedding 服务不可用: {exc}") from exc
                log.warning("embedding failed, degrade to sparse: %s", exc)
                trace.degrade("embedding_failed")
                mode = "sparse"
                trace.info["mode"] = mode

        cands = self._recall(mode, vector, pq, flt, trace)
        trace.count("recalled", len(cands))
        docs: dict[str, DocumentRecord] = {}
        if cands:
            with trace.stage("authz_recheck"):
                cands, docs = self._authz_recheck(cands, flt, trace)
            trace.count("after_recheck", len(cands))
        if cands and rerank_on:
            cands = self._rerank(pq, cands, trace)
        if req.debug:
            trace.info["candidates"] = [
                {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "doc_version": c.doc_version, "scores": c.scores} for c in cands[:20]
            ]
            trace.info["query_text"] = pq.text

        with trace.stage("context_build"):
            items, conflicts = self.cb.build(identity.tenant_id, cands[: top_k * 3], docs, top_k)
        RESULTS_COUNT.observe(len(items))
        trace.count("returned", len(items))

        result = RetrievalResult(
            query=pq.original, items=items, conflicts=conflicts, degraded=list(trace.degraded), cache_hit=False, trace=trace.to_dict()
        )
        if cache_key and not trace.degraded:  # 降级结果不缓存，避免把降级固化
            self._cache_set(cache_key, result)
        self._audit(identity, req, result, mode)
        return result

    # ------------------------------------------------------------------
    # stages
    # ------------------------------------------------------------------
    def _run(self, fn: Callable[[], T], timeout_s: float, stage: str) -> T:
        ctx = contextvars.copy_context()
        fut = self._pool.submit(ctx.run, fn)
        try:
            return fut.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError as exc:
            fut.cancel()
            raise StageTimeout(f"阶段 {stage} 超时（{timeout_s}s）") from exc

    def _process_query(self, req: RetrievalRequest, trace: Trace) -> ProcessedQuery:
        try:
            return self._run(
                lambda: self.qp.process(req.query, req.history, req.mode), self.cfg.query_timeout_s, "query_processing"
            )
        except ValidationError:
            raise
        except Exception as exc:
            log.warning("query processing failed, using fallback: %s", exc)
            trace.degrade("query_rewrite_failed")
            return self.qp.process(req.query, req.history, req.mode, use_llm=False)

    def _embed_query(self, text: str) -> np.ndarray:
        key = f"{self.embedder.fingerprint}:{text}"
        with self._emb_lock:
            v = self._emb_cache.get(key)
            if v is not None:
                self._emb_cache.move_to_end(key)
                return v
        v = self.embedder.embed_query(text)
        with self._emb_lock:
            self._emb_cache[key] = v
            while len(self._emb_cache) > 512:
                self._emb_cache.popitem(last=False)
        return v

    def _recall(self, mode: str, vector, pq: ProcessedQuery, flt: SearchFilter, trace: Trace) -> list[Candidate]:
        c = self.cfg
        attempts: list[str] = [mode]
        if mode == "hybrid":
            attempts += ["dense", "sparse"]  # 依次降级
        last: Exception | None = None
        for i, m in enumerate(attempts):
            try:
                with trace.stage("recall" if i == 0 else f"recall_{m}"):
                    return self._run(lambda m=m: self._recall_once(m, vector, pq.text, flt), c.recall_timeout_s, f"recall_{m}")
            except Exception as exc:
                last = exc
                log.warning("recall mode=%s failed: %s", m, exc)
                trace.degrade(f"recall_{m}_failed" if i == 0 else f"fallback_{m}_failed")
        raise UpstreamError(f"检索后端不可用: {last}") from last

    def _recall_once(self, mode: str, vector, text: str, flt: SearchFilter) -> list[Candidate]:
        c = self.cfg
        if mode == "hybrid":
            return self.store.hybrid_search(
                vector, text, flt, limit=c.fused_limit, dense_limit=c.dense_limit, sparse_limit=c.sparse_limit, fusion=self.fusion
            )
        if mode == "dense":
            return self.store.dense_search(vector, flt, c.fused_limit)
        return self.store.sparse_search(text, flt, c.fused_limit)

    def _authz_recheck(self, cands: list[Candidate], flt: SearchFilter, trace: Trace) -> tuple[list[Candidate], dict[str, DocumentRecord]]:
        """以元数据库为准：文档仍存在且 active、候选块属于当前激活版本、调用者仍有权限。查询失败则拒绝（fail closed）。"""
        if not self.cfg.authz_recheck:
            return cands, {}
        docs = self.meta.get_documents(flt.tenant_id, [c.doc_id for c in cands])
        kept: list[Candidate] = []
        dropped = 0
        for c in cands:
            d = docs.get(c.doc_id)
            if (
                d is None
                or d.version != c.doc_version
                or not flt.allows(
                    tenant_id=d.tenant_id, kb_id=d.kb_id, status=d.status, access_level=d.access_level,
                    acl_groups=d.acl_groups, doc_id=d.doc_id, category=d.category, doc_type=d.doc_type,
                )
            ):  # fmt: skip
                dropped += 1
                continue
            kept.append(c)
        if dropped:
            trace.count("recheck_dropped", dropped)
        return kept, docs

    def _rerank(self, pq: ProcessedQuery, cands: list[Candidate], trace: Trace) -> list[Candidate]:
        assert self.reranker is not None
        head = cands[: self.cfg.rerank_candidates]
        tail = cands[self.cfg.rerank_candidates :]
        try:
            with trace.stage("rerank"):
                scores = self._run(lambda: self.reranker.score(pq.text, [c.content for c in head]), self.cfg.rerank_timeout_s, "rerank")
        except Exception as exc:
            log.warning("rerank failed, fallback to fused order: %s", exc)
            trace.degrade("rerank_timeout" if isinstance(exc, StageTimeout) else "rerank_failed")
            return cands
        if len(scores) != len(head):
            trace.degrade("rerank_failed")
            return cands
        for c, s in zip(head, scores):
            c.scores["rerank"] = float(s)
            c.score = float(s)
        head.sort(key=lambda c: (-c.score, c.chunk_id))
        trace.info["reranked"] = True
        min_score = self.cfg.rerank_min_score
        if min_score is not None:
            head = [c for c in head if c.score >= min_score]
            return head
        return head + tail

    # ------------------------------------------------------------------
    # cache / audit
    # ------------------------------------------------------------------
    def _cache_key(self, identity: Identity, flt: SearchFilter, pq: ProcessedQuery, top_k: int, rerank_on: bool) -> str | None:
        try:
            epoch = self.cache.get_epoch(identity.tenant_id)  # type: ignore[union-attr]
        except Exception:
            return None
        return make_key(
            {
                "tenant": identity.tenant_id,
                "acl": identity.acl_fingerprint(),
                "kb": sorted(flt.kb_ids),
                "q": pq.text,
                "mode": pq.mode,
                "top_k": top_k,
                "rerank": rerank_on,
                "reranker": self.reranker.name if self.reranker else "",
                "epoch": epoch,
                "emb": self.embedder.fingerprint,
                "store": self.store_tag,
                "fusion": [self.fusion.type, self.fusion.rrf_k, self.fusion.weights],
                "cfg": [self.cfg.token_budget, self.cfg.per_doc_limit, self.cfg.parent_expansion, self.cfg.max_item_tokens, self.cfg.rerank_min_score],
            }
        )

    def _cache_get(self, key: str | None) -> RetrievalResult | None:
        if not key:
            return None
        try:
            raw = self.cache.get(key)  # type: ignore[union-attr]
            return RetrievalResult.from_dict(json.loads(raw)) if raw else None
        except Exception:
            log.exception("cache get failed")
            return None

    def _cache_set(self, key: str, result: RetrievalResult) -> None:
        try:
            self.cache.set(key, json.dumps(result.to_dict(), ensure_ascii=False), self.cfg.cache_ttl_s)  # type: ignore[union-attr]
        except Exception:
            log.exception("cache set failed")

    def _audit(self, identity: Identity, req: RetrievalRequest, result: RetrievalResult, mode: str) -> None:
        if self.audit is None:
            return
        detail: dict[str, Any] = {
            "query_hash": self.audit.query_hash(req.query),
            "kb_ids": req.kb_ids or [],
            "mode": mode,
            "doc_ids": sorted({i.doc_id for i in result.items}),
            "returned": len(result.items),
            "degraded": result.degraded,
            "cache_hit": result.cache_hit,
        }
        if self.audit.cfg.log_query_text:
            detail["query"] = req.query
        self.audit.record(identity, "retrieve", detail)
