"""组件装配：根据 Settings 构建所有依赖（Embedding / 向量库 / Reranker / 元数据库 / 缓存 / 队列 / 服务）。"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from .config import Settings
from .embedding.base import Embedder, build_embedder
from .generation.answer import AnswerService
from .ingestion.pipeline import IngestionPipeline
from .llm.client import ChatClient
from .metadata import Database, MetadataStore
from .observability.audit import AuditLogger
from .queueing.queue import InlineQueue, JobQueue, build_queue
from .rerank.base import Reranker, build_reranker
from .retrieval.cache import CacheBackend, build_cache
from .retrieval.context_builder import ContextBuilder
from .retrieval.query_processor import QueryProcessor
from .retrieval.service import RetrievalService
from .security.auth import Authenticator
from .storage.blobs import BlobStore, LocalBlobStore
from .vectorstore.base import VectorStore, build_store

log = logging.getLogger("rag.container")


@dataclass
class Components:
    settings: Settings
    embedder: Embedder
    store: VectorStore
    meta: MetadataStore
    reranker: Reranker | None
    cache: CacheBackend
    queue: JobQueue
    blobs: BlobStore
    chat: ChatClient | None
    auth: Authenticator
    audit: AuditLogger
    retrieval: RetrievalService
    pipeline: IngestionPipeline
    answers: AnswerService

    def close(self) -> None:
        for obj in (self.audit, self.store, self.meta.db):
            try:
                obj.close()
            except Exception:  # pragma: no cover
                log.exception("close failed")
        if isinstance(self.queue, InlineQueue):
            self.queue.shutdown()


def _retry(fn, what: str, attempts: int = 30, delay_s: float = 2.0):
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # 依赖服务（Milvus 等）可能还在启动
            last = exc
            log.warning("%s 尚未就绪 (%d/%d): %s", what, i + 1, attempts, exc)
            time.sleep(delay_s)
    raise RuntimeError(f"{what} 在 {attempts * delay_s:.0f}s 内未就绪") from last


def build_components(settings: Settings, *, worker_id: str = "api", wait_for_deps: bool = False, store: VectorStore | None = None) -> Components:
    settings.validate()
    embedder = build_embedder(settings.embedding)
    store = store if store is not None else build_store(settings)
    meta = MetadataStore(Database(settings.database.url))
    meta.init_schema()

    def prepare():
        store.ensure_ready(embedder.dim, create=settings.store.auto_create)

    if wait_for_deps and settings.store.backend == "milvus":
        _retry(prepare, "Milvus")
    else:
        prepare()

    reranker = build_reranker(settings.rerank)
    cache = build_cache(settings.retrieval, settings.redis)
    queue = build_queue(settings.ingest, settings.redis, worker_id=worker_id)
    blobs = LocalBlobStore(settings.ingest.upload_dir)
    chat = ChatClient(settings.llm) if settings.llm.base_url and settings.llm.model else None
    auth = Authenticator(settings.auth, settings.env)
    audit = AuditLogger(settings.audit, meta)

    retrieval = RetrievalService(
        settings.retrieval,
        embedder=embedder,
        store=store,
        meta=meta,
        reranker=reranker,
        cache=cache,
        query_processor=QueryProcessor(settings.retrieval, settings.llm, chat),
        context_builder=ContextBuilder(settings.retrieval, meta),
        audit=audit,
        store_tag=(settings.milvus.alias or settings.milvus.collection) if settings.store.backend == "milvus" else "memory",
    )
    pipeline = IngestionPipeline(settings.ingest, embedder, store, meta, on_change=retrieval.invalidate)
    return Components(
        settings=settings, embedder=embedder, store=store, meta=meta, reranker=reranker, cache=cache, queue=queue,
        blobs=blobs, chat=chat, auth=auth, audit=audit, retrieval=retrieval, pipeline=pipeline,
        answers=AnswerService(settings.llm, chat),
    )  # fmt: skip
