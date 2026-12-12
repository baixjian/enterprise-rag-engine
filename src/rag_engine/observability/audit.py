"""审计日志：结构化日志 + 元数据库表（后台线程，尽力而为，不拖慢请求）。"""
from __future__ import annotations

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..config import AuditConfig
from ..metadata.store import MetadataStore
from ..models import Identity

log = logging.getLogger("rag.audit")


class AuditLogger:
    def __init__(self, cfg: AuditConfig, meta: MetadataStore | None):
        self.cfg = cfg
        self.meta = meta
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audit")

    @staticmethod
    def query_hash(query: str) -> str:
        return hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]

    def record(self, identity: Identity, action: str, detail: dict[str, Any]) -> None:
        if not self.cfg.enabled:
            return
        log.info("audit", extra={"action": action, "tenant_id": identity.tenant_id, "user_id": identity.user_id, "detail": detail})
        if self.meta is not None:
            self._pool.submit(self._write, identity.tenant_id, identity.user_id, action, detail)

    def _write(self, tenant: str, user: str, action: str, detail: dict[str, Any]) -> None:
        try:
            self.meta.add_audit(tenant, user, action, detail)  # type: ignore[union-attr]
        except Exception:
            log.exception("audit write failed")

    def flush(self) -> None:
        self._pool.submit(lambda: None).result(timeout=10)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
