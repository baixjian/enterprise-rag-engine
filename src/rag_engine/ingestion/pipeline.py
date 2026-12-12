"""入库流水线：解析 → 清洗 → 切分 → 向量化 → 写入（pending）→ 校验 → 激活 → 清理旧版本。

版本语义（文档级）：
1. 先向元数据库申请新版本号（原子），新版本块以 status=pending 写入索引；
2. 校验块数一致后，写成 active，再在元数据库中切换 documents.version（原子、仅允许版本号变大）；
3. 切换成功后异步/随后删除旧版本块与旧父块；任一步失败则回滚新版本，旧版本持续对外服务；
4. 检索侧以元数据库中的 version 为准（authz_recheck），因此新旧版本切换对检索是原子的。
"""
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

from ..config import IngestConfig
from ..embedding.base import Embedder
from ..errors import IngestionError, NotFoundError, UpstreamError, ValidationError
from ..metadata.store import MetadataStore
from ..models import PUBLIC_PRINCIPAL, STATUS_ACTIVE, STATUS_PENDING, ChunkRecord, DocumentRecord, ParentChunk, now_ts
from ..observability.metrics import INGEST_TOTAL
from ..security.filters import validate_id
from ..storage.blobs import BlobStore
from ..vectorstore.base import VectorStore
from .chunker import ChunkerConfig, ChunkPlan, chunk_document
from .cleaner import clean_document
from .parsers import parse_bytes

log = logging.getLogger("rag.ingest")

MAX_ID_LEN = 64


@dataclass
class IngestParams:
    tenant_id: str
    kb_id: str
    filename: str
    doc_id: str | None = None
    title: str = ""
    doc_type: str = ""  # "" 自动 | faq | table
    acl_groups: list[str] = field(default_factory=list)
    access_level: int = 0
    dept_id: str = ""
    category: str = ""
    source: str = ""


@dataclass
class IngestResult:
    doc_id: str
    version: int
    status: str  # indexed | unchanged | acl_updated | superseded
    chunk_count: int = 0
    parent_count: int = 0
    took_ms: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def default_doc_id(kb_id: str, filename: str) -> str:
    return "d_" + hashlib.sha1(f"{kb_id}\x00{filename}".encode("utf-8")).hexdigest()[:16]


def normalize_acl(groups: Iterable[str] | None) -> list[str]:
    cleaned = sorted({validate_id(g, "acl_group") for g in (groups or []) if g and g.strip()})
    return cleaned or [PUBLIC_PRINCIPAL]


class IngestionPipeline:
    def __init__(
        self,
        cfg: IngestConfig,
        embedder: Embedder,
        store: VectorStore,
        meta: MetadataStore,
        *,
        on_change: Callable[[str], None] | None = None,
    ):
        self.cfg = cfg
        self.embedder = embedder
        self.store = store
        self.meta = meta
        self.on_change = on_change or (lambda tenant: None)
        self.chunker_cfg = ChunkerConfig(
            child_tokens=cfg.child_tokens,
            child_overlap=cfg.child_overlap,
            parent_tokens=cfg.parent_tokens,
            min_chunk_tokens=cfg.min_chunk_tokens,
            context_prefix=cfg.context_prefix,
        )

    # ------------------------------------------------------------------
    def validate_params(self, p: IngestParams) -> IngestParams:
        for name, val in (("tenant_id", p.tenant_id), ("kb_id", p.kb_id)):
            validate_id(val, name)
            if len(val) > MAX_ID_LEN:
                raise ValidationError(f"{name} 长度不能超过 {MAX_ID_LEN}")
        if not p.doc_id:
            p.doc_id = default_doc_id(p.kb_id, p.filename)
        validate_id(p.doc_id, "doc_id")
        if len(p.doc_id) > MAX_ID_LEN:
            raise ValidationError(f"doc_id 长度不能超过 {MAX_ID_LEN}")
        for name, val in (("category", p.category), ("dept_id", p.dept_id), ("doc_type", p.doc_type)):
            if val:
                validate_id(val, name)
        if p.doc_type not in {"", "faq", "table", "structured"}:
            raise ValidationError("doc_type 只能为 faq / table / structured 或留空")
        if p.access_level < 0 or p.access_level > 100:
            raise ValidationError("access_level 必须在 0~100 之间")
        p.acl_groups = normalize_acl(p.acl_groups)
        p.source = p.source or p.filename
        return p

    def _content_hash(self, data: bytes, p: IngestParams) -> str:
        h = hashlib.sha256(data)
        sig = f"{p.doc_type}|{self.cfg.child_tokens}|{self.cfg.child_overlap}|{self.cfg.parent_tokens}|{self.cfg.context_prefix}|{self.embedder.fingerprint}"
        h.update(sig.encode())
        return h.hexdigest()

    # ------------------------------------------------------------------
    def ingest_bytes(self, data: bytes, params: IngestParams, blob_path: str = "") -> IngestResult:
        t0 = time.perf_counter()
        p = self.validate_params(params)
        chash = self._content_hash(data, p)
        existing = self.meta.get_document(p.tenant_id, p.doc_id)
        if existing and existing.status == STATUS_ACTIVE and existing.content_hash == chash:
            same_meta = (
                existing.kb_id == p.kb_id and existing.category == p.category and existing.dept_id == p.dept_id
                and existing.doc_type == p.doc_type
            )  # fmt: skip
            if same_meta:
                if sorted(existing.acl_groups) == p.acl_groups and existing.access_level == p.access_level:
                    INGEST_TOTAL.inc(result="unchanged")
                    return IngestResult(p.doc_id, existing.version, "unchanged", existing.chunk_count, 0, _ms(t0))
                self.update_acl(p.tenant_id, p.doc_id, p.acl_groups, p.access_level)
                INGEST_TOTAL.inc(result="acl_updated")
                return IngestResult(p.doc_id, existing.version, "acl_updated", existing.chunk_count, 0, _ms(t0))

        parsed = clean_document(parse_bytes(data, p.filename))
        if p.title:
            parsed.title = p.title
        plan = chunk_document(parsed, self.chunker_cfg, p.doc_type or None)
        if not plan.chunks:
            raise IngestionError("文档切分后没有任何内容块")
        title = parsed.title or p.filename

        version = self.meta.reserve_version(
            p.tenant_id, p.doc_id, p.kb_id, title=title, source=p.source, doc_type=p.doc_type, acl_groups=p.acl_groups,
            access_level=p.access_level, dept_id=p.dept_id, category=p.category,
        )  # fmt: skip
        try:
            vectors = self.embedder.embed_documents([c.indexed_text for c in plan.chunks])
            records = self._records(p, title, version, plan, vectors, STATUS_PENDING)
            self.meta.put_parents(self._parents(p, version, plan))
            self.store.upsert(records)
            self._verify(p, version, len(records))
            for r in records:
                r.status = STATUS_ACTIVE
            self.store.upsert(records)
            switched = self.meta.activate_version(
                p.tenant_id, p.doc_id, version, kb_id=p.kb_id, title=title, source=p.source, doc_type=p.doc_type,
                content_hash=chash, acl_groups=p.acl_groups, access_level=p.access_level, dept_id=p.dept_id,
                category=p.category, chunk_count=len(records), blob_path=blob_path,
            )  # fmt: skip
        except Exception as exc:
            self._rollback(p, version, exc)
            INGEST_TOTAL.inc(result="failed")
            raise
        if not switched:  # 已有更新的版本先完成了
            self._rollback(p, version, None)
            INGEST_TOTAL.inc(result="superseded")
            return IngestResult(p.doc_id, version, "superseded", 0, 0, _ms(t0))
        try:
            self.store.delete_doc(p.tenant_id, p.doc_id, below_version=version)
            self.meta.delete_parents(p.tenant_id, p.doc_id, below_version=version)
        except Exception:  # 旧版本残留不影响正确性（检索按元数据库 version 过滤），记录后由后续入库/对账清理
            log.exception("cleanup of old versions failed", extra={"doc_id": p.doc_id, "version": version})
        self.on_change(p.tenant_id)
        INGEST_TOTAL.inc(result="indexed")
        return IngestResult(p.doc_id, version, "indexed", len(records), len(plan.parents), _ms(t0))

    # ------------------------------------------------------------------
    def _records(self, p: IngestParams, title: str, version: int, plan: ChunkPlan, vectors, status: str) -> list[ChunkRecord]:
        ts = now_ts()
        out = []
        for c, vec in zip(plan.chunks, vectors):
            out.append(
                ChunkRecord(
                    chunk_id=f"{p.tenant_id}:{p.doc_id}:{version}:{c.index}", tenant_id=p.tenant_id, kb_id=p.kb_id, doc_id=p.doc_id,
                    doc_version=version, parent_id=f"{p.doc_id}:{version}:p{c.parent_index}", chunk_index=c.index,
                    content=c.indexed_text, dense_vector=vec, acl_groups=list(p.acl_groups), access_level=p.access_level,
                    dept_id=p.dept_id, category=p.category, doc_type=p.doc_type, title_path=c.title_path, source=p.source,
                    status=status, updated_at=ts,
                )
            )  # fmt: skip
        return out

    def _parents(self, p: IngestParams, version: int, plan: ChunkPlan) -> list[ParentChunk]:
        return [
            ParentChunk(
                parent_id=f"{p.doc_id}:{version}:p{pp.index}", tenant_id=p.tenant_id, doc_id=p.doc_id,
                doc_version=version, text=pp.text, title_path=pp.title_path,
            )
            for pp in plan.parents
        ]  # fmt: skip

    def _verify(self, p: IngestParams, version: int, expected: int) -> None:
        for _ in range(max(1, self.cfg.verify_retries)):
            if self.store.count_doc(p.tenant_id, p.doc_id, version=version) >= expected:
                return
            time.sleep(self.cfg.verify_interval_s)
        raise IngestionError(f"索引校验失败：期望 {expected} 个块，写入后不可见")

    def _rollback(self, p: IngestParams, version: int, exc: Exception | None) -> None:
        try:
            self.store.delete_doc(p.tenant_id, p.doc_id, version=version)
            self.meta.delete_parents(p.tenant_id, p.doc_id, version=version)
            if exc is not None:
                self.meta.mark_failed(p.tenant_id, p.doc_id, str(exc))
        except Exception:
            log.exception("rollback failed", extra={"doc_id": p.doc_id, "version": version})

    # ------------------------------------------------------------------
    # 删除 / ACL
    # ------------------------------------------------------------------
    def delete_document(self, tenant_id: str, doc_id: str) -> bool:
        doc = self.meta.get_document(tenant_id, doc_id)
        if doc is None:
            return False
        self.meta.delete_document(tenant_id, doc_id)  # 先删元数据：检索侧立即不可见
        self.on_change(tenant_id)
        self.store.delete_doc(tenant_id, doc_id)
        return True

    def update_acl(self, tenant_id: str, doc_id: str, acl_groups: list[str], access_level: int) -> int:
        acl = normalize_acl(acl_groups)
        if access_level < 0 or access_level > 100:
            raise ValidationError("access_level 必须在 0~100 之间")
        if not self.meta.set_acl(tenant_id, doc_id, acl, access_level, synced=False):
            raise NotFoundError("文档不存在")
        self.on_change(tenant_id)  # 元数据库是 ACL 的事实来源，recheck 立即生效
        try:
            n = self.store.update_acl(tenant_id, doc_id, acl, access_level)
        except Exception as exc:
            raise UpstreamError(
                "ACL 已在元数据库生效，但索引同步失败；请稍后执行 rag-cli reconcile-acl 或等待对账任务", code="acl_sync_pending"
            ) from exc
        self.meta.set_acl_synced(tenant_id, doc_id, True)
        return n

    def reconcile_acl(self, tenant_id: str | None = None, *, full: bool = False) -> dict[str, int]:
        """以元数据库为准，把 ACL 重新写入索引。默认只处理 acl_synced=0 的文档；full=True 校正全部。"""
        docs = self.meta.all_documents(tenant_id, only_unsynced=not full)
        fixed = failed = 0
        for d in docs:
            if d.status != STATUS_ACTIVE:
                continue
            try:
                self.store.update_acl(d.tenant_id, d.doc_id, d.acl_groups, d.access_level)
                self.meta.set_acl_synced(d.tenant_id, d.doc_id, True)
                fixed += 1
            except Exception:
                log.exception("reconcile failed", extra={"doc_id": d.doc_id})
                failed += 1
        return {"checked": len(docs), "fixed": fixed, "failed": failed}

    # ------------------------------------------------------------------
    # 换 Embedding 模型：reindex 到新 collection（蓝绿）
    # ------------------------------------------------------------------
    def reindex_into(self, target: VectorStore, blobs: BlobStore, tenant_id: str | None = None, progress=None) -> dict[str, int]:
        """用「当前 Embedder」把所有文档的原文重新向量化写入 target（版本号与元数据库保持一致，不改动元数据）。

        调用方应先 target.ensure_ready(embedder.dim) 并让 Embedder 指向新模型；完成并抽样验证后再 switch_alias。
        注意：若同时调整了切分参数，父块文本会被覆盖，旧索引在切换前展开的父块会变为新切分，建议此类变更走完整重新入库。
        """
        done = skipped = failed = 0
        for d in self.meta.all_documents(tenant_id):
            if d.status != STATUS_ACTIVE or not d.blob_path:
                skipped += 1
                continue
            try:
                data = blobs.read(d.blob_path)
                parsed = clean_document(parse_bytes(data, d.source or d.title))
                parsed.title = d.title or parsed.title
                plan = chunk_document(parsed, self.chunker_cfg, d.doc_type or None)
                vectors = self.embedder.embed_documents([c.indexed_text for c in plan.chunks])
                p = IngestParams(
                    tenant_id=d.tenant_id, kb_id=d.kb_id, filename=d.source or d.title, doc_id=d.doc_id, title=d.title,
                    doc_type=d.doc_type, acl_groups=d.acl_groups, access_level=d.access_level, dept_id=d.dept_id,
                    category=d.category, source=d.source,
                )  # fmt: skip
                target.upsert(self._records(p, d.title, d.version, plan, vectors, STATUS_ACTIVE))
                self.meta.put_parents(self._parents(p, d.version, plan))
                done += 1
            except Exception:
                log.exception("reindex failed", extra={"doc_id": d.doc_id})
                failed += 1
            if progress:
                progress(done, skipped, failed)
        return {"reindexed": done, "skipped": skipped, "failed": failed}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)
