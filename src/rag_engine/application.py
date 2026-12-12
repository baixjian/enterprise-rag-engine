"""应用服务层：把「身份 + 请求」转换为业务操作。HTTP(FastAPI)、CLI、测试共用，保证权限规则只有一份实现。"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any, BinaryIO

from .container import Components
from .errors import (
    IngestionError, NotFoundError, PayloadTooLarge, PermissionDenied, RagError, UnsupportedFormat, ValidationError,
)  # fmt: skip
from .ingestion.pipeline import IngestParams, default_doc_id
from .models import Identity, RetrievalRequest
from .observability.metrics import INGEST_TOTAL
from .security.filters import SearchFilter, validate_id, validate_ids

log = logging.getLogger("rag.app")

NON_RETRYABLE = (ValidationError, UnsupportedFormat, IngestionError, PayloadTooLarge, PermissionDenied, NotFoundError)


@dataclass
class JobOutcome:
    job_id: str
    outcome: str  # succeeded | failed | retry | skipped
    attempts: int = 0


def parse_retrieve_payload(payload: dict[str, Any]) -> RetrievalRequest:
    if not isinstance(payload, dict):
        raise ValidationError("请求体必须是 JSON 对象")
    q = payload.get("query")
    if not isinstance(q, str) or not q.strip():
        raise ValidationError("query 必须是非空字符串")
    kb_ids = payload.get("kb_ids")
    if kb_ids is not None:
        if not isinstance(kb_ids, list) or not all(isinstance(x, str) for x in kb_ids):
            raise ValidationError("kb_ids 必须是字符串数组")
        validate_ids(kb_ids, "kb_id")
    top_k = payload.get("top_k")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int)):
        raise ValidationError("top_k 必须是整数")
    mode = payload.get("mode")
    if mode is not None and not isinstance(mode, str):
        raise ValidationError("mode 必须是字符串")
    rerank = payload.get("rerank")
    if rerank is not None and not isinstance(rerank, bool):
        raise ValidationError("rerank 必须是布尔值")
    history = payload.get("history")
    if history is not None:
        if not isinstance(history, list) or not all(
            isinstance(h, dict) and isinstance(h.get("content", ""), str) and isinstance(h.get("role", "user"), str) for h in history
        ):
            raise ValidationError("history 必须是 [{role, content}] 数组")
    return RetrievalRequest(
        query=q, kb_ids=kb_ids, top_k=top_k, mode=mode, rerank=rerank, history=history, debug=bool(payload.get("debug", False))
    )


class Application:
    def __init__(self, c: Components):
        self.c = c
        if hasattr(c.queue, "bind"):
            c.queue.bind(self._inline_process)  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # 检索 / 问答
    # ------------------------------------------------------------------
    def retrieve(self, identity: Identity, payload: dict[str, Any]) -> dict[str, Any]:
        req = parse_retrieve_payload(payload)
        result = self.c.retrieval.retrieve(req, identity)
        out = result.to_dict()
        if not req.debug:
            out["trace"] = {k: v for k, v in out["trace"].items() if k not in {"candidates", "query_text"}}
        return out

    def chat(self, identity: Identity, payload: dict[str, Any]) -> dict[str, Any]:
        req = parse_retrieve_payload(payload)
        result = self.c.retrieval.retrieve(req, identity)
        answer = self.c.answers.answer(result.query, result, req.history)
        trace = {k: v for k, v in result.trace.items() if k not in {"candidates", "query_text"}}
        return {**answer, "conflicts": result.conflicts, "degraded": result.degraded, "trace": trace}

    # ------------------------------------------------------------------
    # 文档管理
    # ------------------------------------------------------------------
    def submit_document(
        self, identity: Identity, *, fileobj: BinaryIO, filename: str, kb_id: str, doc_id: str | None = None, title: str = "",
        doc_type: str = "", acl_groups: list[str] | None = None, access_level: int = 0, dept_id: str = "", category: str = "",
        wait: bool = False,
    ) -> dict[str, Any]:  # fmt: skip
        self.c.auth.require_writer(identity)
        params = IngestParams(
            tenant_id=identity.tenant_id, kb_id=kb_id, filename=filename, doc_id=doc_id or None, title=title, doc_type=doc_type,
            acl_groups=list(acl_groups or []), access_level=access_level, dept_id=dept_id, category=category, source=filename,
        )  # fmt: skip
        self.c.pipeline.validate_params(params)  # 先校验参数，避免无效文件落盘
        max_bytes = self.c.settings.ingest.max_file_mb * 1024 * 1024
        blob_key = self.c.blobs.save(identity.tenant_id, filename, fileobj, max_bytes)
        job_id = self.c.meta.create_job(
            identity.tenant_id, params.doc_id, kb_id, {"blob_path": blob_key, "params": asdict(params)}  # type: ignore[arg-type]
        )
        self.c.audit.record(identity, "document.submit", {"doc_id": params.doc_id, "kb_id": kb_id, "filename": filename, "job_id": job_id})
        if wait:
            self._run_with_retries(job_id)
        else:
            self.c.queue.enqueue(job_id)
        job = self.c.meta.get_job(job_id) or {}
        return {"job_id": job_id, "doc_id": params.doc_id, "status": job.get("status", "queued"), "result": job.get("result"), "error": job.get("error", "")}

    def get_job(self, identity: Identity, job_id: str) -> dict[str, Any]:
        self.c.auth.require_writer(identity)
        job = self.c.meta.get_job(job_id)
        if job is None or job["tenant_id"] != identity.tenant_id:
            raise NotFoundError("任务不存在")
        job.pop("payload", None)
        return job

    def _visible(self, identity: Identity, doc) -> bool:
        if identity.has_any_role(self.c.settings.auth.writer_roles):
            return True
        flt = SearchFilter.for_identity(identity)
        return flt.allows(
            tenant_id=doc.tenant_id, kb_id=doc.kb_id, status=doc.status, access_level=doc.access_level, acl_groups=doc.acl_groups, doc_id=doc.doc_id,
        )  # fmt: skip

    def get_document(self, identity: Identity, doc_id: str) -> dict[str, Any]:
        validate_id(doc_id, "doc_id")
        doc = self.c.meta.get_document(identity.tenant_id, doc_id)
        if doc is None or not self._visible(identity, doc):
            raise NotFoundError("文档不存在")  # 无权限与不存在返回相同错误，避免探测
        return doc.to_public()

    def list_documents(self, identity: Identity, kb_id: str | None = None, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        if kb_id:
            validate_id(kb_id, "kb_id")
        limit = max(1, min(int(limit), 200))
        docs = self.c.meta.list_documents(identity.tenant_id, kb_id, limit=limit, offset=max(0, int(offset)))
        return {"items": [d.to_public() for d in docs if self._visible(identity, d)], "limit": limit, "offset": offset}

    def delete_document(self, identity: Identity, doc_id: str) -> dict[str, Any]:
        self.c.auth.require_writer(identity)
        validate_id(doc_id, "doc_id")
        doc = self.c.meta.get_document(identity.tenant_id, doc_id)
        if doc is None:
            raise NotFoundError("文档不存在")
        self.c.pipeline.delete_document(identity.tenant_id, doc_id)
        if doc.blob_path:
            try:
                self.c.blobs.delete(doc.blob_path)
            except Exception:
                log.exception("blob delete failed")
        self.c.audit.record(identity, "document.delete", {"doc_id": doc_id})
        return {"doc_id": doc_id, "deleted": True}

    def update_acl(self, identity: Identity, doc_id: str, acl_groups: list[str], access_level: int) -> dict[str, Any]:
        self.c.auth.require_writer(identity)
        validate_id(doc_id, "doc_id")
        if not isinstance(acl_groups, list) or not all(isinstance(g, str) for g in acl_groups):
            raise ValidationError("acl_groups 必须是字符串数组")
        if isinstance(access_level, bool) or not isinstance(access_level, int):
            raise ValidationError("access_level 必须是整数")
        n = self.c.pipeline.update_acl(identity.tenant_id, doc_id, acl_groups, access_level)
        self.c.audit.record(identity, "document.acl", {"doc_id": doc_id, "acl_groups": acl_groups, "access_level": access_level})
        return {"doc_id": doc_id, "chunks_updated": n}

    # ------------------------------------------------------------------
    # 任务执行
    # ------------------------------------------------------------------
    def process_job(self, job_id: str) -> JobOutcome:
        """执行一次任务尝试。返回 retry 时由调用方（Worker / 内联循环）按退避重新投递。"""
        meta = self.c.meta
        job = meta.get_job(job_id)
        if job is None or job["status"] in {"succeeded", "failed"}:
            return JobOutcome(job_id, "skipped", int(job["attempts"]) if job else 0)
        attempts = int(job["attempts"]) + 1
        meta.update_job(job_id, status="running", attempts=attempts)
        payload = job["payload"]
        params = IngestParams(**payload["params"])
        blob_key = payload["blob_path"]
        keep = self.c.settings.ingest.keep_uploads
        try:
            prev = meta.get_document(params.tenant_id, params.doc_id or "")
            data = self.c.blobs.read(blob_key)
            result = self.c.pipeline.ingest_bytes(data, params, blob_path=blob_key if keep else "")
            if result.status == "indexed" and keep and prev and prev.blob_path and prev.blob_path != blob_key:
                self._safe_delete_blob(prev.blob_path)
            if result.status != "indexed" or not keep:
                self._safe_delete_blob(blob_key)
            meta.update_job(job_id, status="succeeded", attempts=attempts, result=result.to_dict())
            return JobOutcome(job_id, "succeeded", attempts)
        except NON_RETRYABLE as exc:
            meta.update_job(job_id, status="failed", attempts=attempts, error=f"{exc.code}: {exc.message}")
            self._safe_delete_blob(blob_key)
            INGEST_TOTAL.inc(result="job_failed")
            return JobOutcome(job_id, "failed", attempts)
        except Exception as exc:
            log.exception("ingest job failed", extra={"job_id": job_id, "attempt": attempts})
            if attempts >= self.c.settings.ingest.max_attempts:
                meta.update_job(job_id, status="failed", attempts=attempts, error=f"重试 {attempts} 次后仍失败: {exc}")
                INGEST_TOTAL.inc(result="job_failed")
                return JobOutcome(job_id, "failed", attempts)
            meta.update_job(job_id, status="retrying", attempts=attempts, error=str(exc))
            return JobOutcome(job_id, "retry", attempts)

    def _safe_delete_blob(self, key: str) -> None:
        try:
            self.c.blobs.delete(key)
        except Exception:
            log.exception("blob delete failed")

    def _run_with_retries(self, job_id: str, backoff_s: float = 1.0) -> JobOutcome:
        while True:
            out = self.process_job(job_id)
            if out.outcome != "retry":
                return out
            time.sleep(min(backoff_s * (2 ** (out.attempts - 1)), 30.0))

    def _inline_process(self, job_id: str) -> None:
        self._run_with_retries(job_id)

    # ------------------------------------------------------------------
    def readiness(self) -> dict[str, Any]:
        checks = {
            "vector_store": self.c.store.ping(),
            "metadata_db": self.c.meta.db.ping(),
            "queue": self.c.queue.ping(),
        }
        return {"status": "ok" if all(checks.values()) else "unavailable", "checks": checks}
