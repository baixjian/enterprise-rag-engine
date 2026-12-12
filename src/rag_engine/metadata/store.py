"""元数据存储：文档（ACL 的唯一事实来源）、父块、入库任务、审计事件。"""
from __future__ import annotations

import json
import uuid
from typing import Any, Iterable, Sequence

from ..models import DocumentRecord, ParentChunk, now_ts
from .database import Database

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS documents (
        tenant_id TEXT NOT NULL, doc_id TEXT NOT NULL, kb_id TEXT NOT NULL,
        title TEXT, source TEXT, doc_type TEXT,
        version INTEGER NOT NULL DEFAULT 0, reserved_version INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL, content_hash TEXT,
        acl_groups TEXT NOT NULL, access_level INTEGER NOT NULL DEFAULT 0,
        dept_id TEXT, category TEXT, chunk_count INTEGER NOT NULL DEFAULT 0,
        blob_path TEXT, acl_synced INTEGER NOT NULL DEFAULT 1, error TEXT,
        created_at BIGINT, updated_at BIGINT,
        PRIMARY KEY (tenant_id, doc_id))""",
    "CREATE INDEX IF NOT EXISTS idx_documents_kb ON documents (tenant_id, kb_id)",
    """CREATE TABLE IF NOT EXISTS parent_chunks (
        tenant_id TEXT NOT NULL, parent_id TEXT NOT NULL, doc_id TEXT NOT NULL,
        doc_version INTEGER NOT NULL, title_path TEXT, text TEXT NOT NULL,
        PRIMARY KEY (tenant_id, parent_id))""",
    "CREATE INDEX IF NOT EXISTS idx_parents_doc ON parent_chunks (tenant_id, doc_id, doc_version)",
    """CREATE TABLE IF NOT EXISTS ingest_jobs (
        job_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, doc_id TEXT NOT NULL, kb_id TEXT,
        status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, error TEXT, payload TEXT, result TEXT,
        created_at BIGINT, updated_at BIGINT)""",
    """CREATE TABLE IF NOT EXISTS audit_events (
        event_id TEXT PRIMARY KEY, ts BIGINT NOT NULL, tenant_id TEXT, user_id TEXT,
        action TEXT NOT NULL, detail TEXT)""",
    "CREATE INDEX IF NOT EXISTS idx_audit_tenant_ts ON audit_events (tenant_id, ts)",
]


def _doc_from_row(r: dict[str, Any]) -> DocumentRecord:
    return DocumentRecord(
        tenant_id=r["tenant_id"], doc_id=r["doc_id"], kb_id=r["kb_id"], title=r.get("title") or "",
        source=r.get("source") or "", doc_type=r.get("doc_type") or "", version=int(r["version"]),
        reserved_version=int(r["reserved_version"]), status=r["status"], content_hash=r.get("content_hash") or "",
        acl_groups=json.loads(r["acl_groups"]), access_level=int(r["access_level"]),
        dept_id=r.get("dept_id") or "", category=r.get("category") or "", chunk_count=int(r["chunk_count"]),
        blob_path=r.get("blob_path") or "", acl_synced=bool(r["acl_synced"]), error=r.get("error") or "",
        created_at=int(r.get("created_at") or 0), updated_at=int(r.get("updated_at") or 0),
    )  # fmt: skip


class MetadataStore:
    def __init__(self, db: Database):
        self.db = db

    def init_schema(self) -> None:
        for stmt in SCHEMA:
            self.db.execute(stmt)

    # ------------------------------------------------------------------
    # documents
    # ------------------------------------------------------------------
    def get_document(self, tenant_id: str, doc_id: str) -> DocumentRecord | None:
        r = self.db.query_one("SELECT * FROM documents WHERE tenant_id = ? AND doc_id = ?", (tenant_id, doc_id))
        return _doc_from_row(r) if r else None

    def get_documents(self, tenant_id: str, doc_ids: Sequence[str]) -> dict[str, DocumentRecord]:
        ids = list(dict.fromkeys(doc_ids))
        if not ids:
            return {}
        out: dict[str, DocumentRecord] = {}
        for i in range(0, len(ids), 200):
            chunk = ids[i : i + 200]
            ph = ",".join("?" * len(chunk))
            rows = self.db.query(f"SELECT * FROM documents WHERE tenant_id = ? AND doc_id IN ({ph})", [tenant_id, *chunk])
            out.update({r["doc_id"]: _doc_from_row(r) for r in rows})
        return out

    def list_documents(self, tenant_id: str, kb_id: str | None = None, limit: int = 100, offset: int = 0) -> list[DocumentRecord]:
        sql = "SELECT * FROM documents WHERE tenant_id = ?"
        params: list[Any] = [tenant_id]
        if kb_id:
            sql += " AND kb_id = ?"
            params.append(kb_id)
        sql += " ORDER BY updated_at DESC, doc_id LIMIT ? OFFSET ?"
        params += [int(limit), int(offset)]
        return [_doc_from_row(r) for r in self.db.query(sql, params)]

    def all_documents(self, tenant_id: str | None = None, only_unsynced: bool = False) -> list[DocumentRecord]:
        sql, params = "SELECT * FROM documents WHERE 1=1", []
        if tenant_id:
            sql += " AND tenant_id = ?"
            params.append(tenant_id)
        if only_unsynced:
            sql += " AND acl_synced = 0"
        return [_doc_from_row(r) for r in self.db.query(sql + " ORDER BY tenant_id, doc_id", params)]

    def reserve_version(
        self, tenant_id: str, doc_id: str, kb_id: str, *, title: str, source: str, doc_type: str, acl_groups: list[str],
        access_level: int, dept_id: str, category: str,
    ) -> int:  # fmt: skip
        """原子地为文档申请新版本号（并发入库互不冲突）。"""
        ts = now_ts()
        self.db.execute(
            """INSERT INTO documents (tenant_id, doc_id, kb_id, title, source, doc_type, version, reserved_version, status,
                   acl_groups, access_level, dept_id, category, chunk_count, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, 0, 0, 'processing', ?, ?, ?, ?, 0, ?, ?)
               ON CONFLICT (tenant_id, doc_id) DO NOTHING""",
            (tenant_id, doc_id, kb_id, title, source, doc_type, json.dumps(acl_groups, ensure_ascii=False), access_level, dept_id, category, ts, ts),
        )
        row = self.db.query_one(
            "UPDATE documents SET reserved_version = reserved_version + 1 WHERE tenant_id = ? AND doc_id = ? RETURNING reserved_version",
            (tenant_id, doc_id),
        )
        return int(row["reserved_version"])  # type: ignore[index]

    def activate_version(
        self, tenant_id: str, doc_id: str, version: int, *, kb_id: str, title: str, source: str, doc_type: str,
        content_hash: str, acl_groups: list[str], access_level: int, dept_id: str, category: str, chunk_count: int, blob_path: str,
    ) -> bool:  # fmt: skip
        """仅当 version 严格大于当前激活版本时才切换，避免乱序完成的旧任务覆盖新版本。"""
        n = self.db.execute(
            """UPDATE documents SET version = ?, status = 'active', kb_id = ?, title = ?, source = ?, doc_type = ?,
                   content_hash = ?, acl_groups = ?, access_level = ?, dept_id = ?, category = ?, chunk_count = ?,
                   blob_path = ?, acl_synced = 1, error = '', updated_at = ?
               WHERE tenant_id = ? AND doc_id = ? AND version < ?""",
            (version, kb_id, title, source, doc_type, content_hash, json.dumps(acl_groups, ensure_ascii=False), access_level,
             dept_id, category, chunk_count, blob_path, now_ts(), tenant_id, doc_id, version),
        )  # fmt: skip
        return n == 1

    def mark_failed(self, tenant_id: str, doc_id: str, error: str) -> None:
        """首次入库失败才标记 failed；已有激活版本的文档保持不变（旧版本继续服务）。"""
        self.db.execute(
            "UPDATE documents SET status = 'failed', error = ?, updated_at = ? WHERE tenant_id = ? AND doc_id = ? AND version = 0",
            (error[:1000], now_ts(), tenant_id, doc_id),
        )

    def set_acl(self, tenant_id: str, doc_id: str, acl_groups: list[str], access_level: int, synced: bool) -> bool:
        n = self.db.execute(
            "UPDATE documents SET acl_groups = ?, access_level = ?, acl_synced = ?, updated_at = ? WHERE tenant_id = ? AND doc_id = ?",
            (json.dumps(acl_groups, ensure_ascii=False), access_level, 1 if synced else 0, now_ts(), tenant_id, doc_id),
        )
        return n > 0

    def set_acl_synced(self, tenant_id: str, doc_id: str, synced: bool) -> None:
        self.db.execute(
            "UPDATE documents SET acl_synced = ? WHERE tenant_id = ? AND doc_id = ?", (1 if synced else 0, tenant_id, doc_id)
        )

    def update_blob_path(self, tenant_id: str, doc_id: str, blob_path: str) -> None:
        self.db.execute("UPDATE documents SET blob_path = ? WHERE tenant_id = ? AND doc_id = ?", (blob_path, tenant_id, doc_id))

    def delete_document(self, tenant_id: str, doc_id: str) -> None:
        self.db.execute("DELETE FROM documents WHERE tenant_id = ? AND doc_id = ?", (tenant_id, doc_id))
        self.db.execute("DELETE FROM parent_chunks WHERE tenant_id = ? AND doc_id = ?", (tenant_id, doc_id))

    # ------------------------------------------------------------------
    # parents
    # ------------------------------------------------------------------
    def put_parents(self, parents: Iterable[ParentChunk]) -> None:
        rows = [(p.tenant_id, p.parent_id, p.doc_id, p.doc_version, p.title_path, p.text) for p in parents]
        self.db.executemany(
            """INSERT INTO parent_chunks (tenant_id, parent_id, doc_id, doc_version, title_path, text)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT (tenant_id, parent_id) DO UPDATE SET
                   doc_id = excluded.doc_id, doc_version = excluded.doc_version,
                   title_path = excluded.title_path, text = excluded.text""",
            rows,
        )

    def get_parents(self, tenant_id: str, parent_ids: Sequence[str]) -> dict[str, ParentChunk]:
        ids = list(dict.fromkeys(parent_ids))
        out: dict[str, ParentChunk] = {}
        for i in range(0, len(ids), 200):
            chunk = ids[i : i + 200]
            ph = ",".join("?" * len(chunk))
            for r in self.db.query(f"SELECT * FROM parent_chunks WHERE tenant_id = ? AND parent_id IN ({ph})", [tenant_id, *chunk]):
                out[r["parent_id"]] = ParentChunk(
                    parent_id=r["parent_id"], tenant_id=r["tenant_id"], doc_id=r["doc_id"],
                    doc_version=int(r["doc_version"]), text=r["text"], title_path=r.get("title_path") or "",
                )  # fmt: skip
        return out

    def delete_parents(self, tenant_id: str, doc_id: str, *, version: int | None = None, below_version: int | None = None) -> None:
        sql, params = "DELETE FROM parent_chunks WHERE tenant_id = ? AND doc_id = ?", [tenant_id, doc_id]
        if version is not None:
            sql += " AND doc_version = ?"
            params.append(version)
        if below_version is not None:
            sql += " AND doc_version < ?"
            params.append(below_version)
        self.db.execute(sql, params)

    # ------------------------------------------------------------------
    # jobs
    # ------------------------------------------------------------------
    def create_job(self, tenant_id: str, doc_id: str, kb_id: str, payload: dict[str, Any]) -> str:
        job_id = uuid.uuid4().hex
        ts = now_ts()
        self.db.execute(
            "INSERT INTO ingest_jobs (job_id, tenant_id, doc_id, kb_id, status, attempts, payload, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'queued', 0, ?, ?, ?)",
            (job_id, tenant_id, doc_id, kb_id, json.dumps(payload, ensure_ascii=False), ts, ts),
        )
        return job_id

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        r = self.db.query_one("SELECT * FROM ingest_jobs WHERE job_id = ?", (job_id,))
        if not r:
            return None
        r["payload"] = json.loads(r["payload"]) if r.get("payload") else {}
        r["result"] = json.loads(r["result"]) if r.get("result") else None
        return r

    def update_job(self, job_id: str, *, status: str, attempts: int | None = None, error: str = "", result: dict | None = None) -> None:
        sets, params = ["status = ?", "error = ?", "updated_at = ?"], [status, error[:1000], now_ts()]
        if attempts is not None:
            sets.append("attempts = ?")
            params.append(attempts)
        if result is not None:
            sets.append("result = ?")
            params.append(json.dumps(result, ensure_ascii=False))
        params.append(job_id)
        self.db.execute(f"UPDATE ingest_jobs SET {', '.join(sets)} WHERE job_id = ?", params)

    # ------------------------------------------------------------------
    # audit
    # ------------------------------------------------------------------
    def add_audit(self, tenant_id: str, user_id: str, action: str, detail: dict[str, Any]) -> None:
        self.db.execute(
            "INSERT INTO audit_events (event_id, ts, tenant_id, user_id, action, detail) VALUES (?, ?, ?, ?, ?, ?)",
            (uuid.uuid4().hex, now_ts(), tenant_id, user_id, action, json.dumps(detail, ensure_ascii=False, default=str)),
        )

    def list_audit(self, tenant_id: str, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.db.query("SELECT * FROM audit_events WHERE tenant_id = ? ORDER BY ts DESC LIMIT ?", (tenant_id, limit))
        for r in rows:
            r["detail"] = json.loads(r["detail"]) if r.get("detail") else {}
        return rows
