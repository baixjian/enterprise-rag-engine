"""核心数据模型。"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

PUBLIC_PRINCIPAL = "public"
STATUS_ACTIVE = "active"
STATUS_PENDING = "pending"


def now_ts() -> int:
    return int(time.time())


@dataclass(frozen=True)
class Identity:
    """可信身份：只能由认证层（JWT 校验）生成，绝不接受客户端直接传入。"""

    tenant_id: str
    user_id: str
    groups: tuple[str, ...] = ()
    clearance: int = 0
    roles: tuple[str, ...] = ()

    def principals(self) -> tuple[str, ...]:
        """用于匹配文档 acl_groups 的主体集合：公开 + 用户自身 + 所属组。"""
        s = {PUBLIC_PRINCIPAL, f"user:{self.user_id}"}
        s.update(self.groups)
        return tuple(sorted(s))

    def has_any_role(self, roles: Sequence[str]) -> bool:
        return bool(set(self.roles) & set(roles))

    def acl_fingerprint(self) -> str:
        raw = json.dumps([self.tenant_id, self.principals(), self.clearance], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class ChunkRecord:
    """写入向量库的一行（一个子块）。dense_vector 由 Embedding 产生；Milvus 的 sparse_vector 由 BM25 Function 自动生成。"""

    chunk_id: str
    tenant_id: str
    kb_id: str
    doc_id: str
    doc_version: int
    parent_id: str
    chunk_index: int
    content: str
    dense_vector: Any  # numpy.ndarray | list[float]
    acl_groups: list[str]
    access_level: int = 0
    dept_id: str = ""
    category: str = ""
    doc_type: str = ""
    title_path: str = ""
    source: str = ""
    status: str = STATUS_ACTIVE
    updated_at: int = field(default_factory=now_ts)


@dataclass
class Candidate:
    """召回/精排阶段的候选块。"""

    chunk_id: str
    doc_id: str
    doc_version: int
    kb_id: str
    parent_id: str
    content: str
    title_path: str = ""
    source: str = ""
    score: float = 0.0  # 当前阶段的排序分（融合分或精排分）
    scores: dict[str, float] = field(default_factory=dict)
    category: str = ""
    doc_type: str = ""
    access_level: int = 0
    updated_at: int = 0

    @property
    def raw_text(self) -> str:
        """去掉「标题路径」前缀后的正文。"""
        if self.title_path and self.content.startswith(self.title_path + "\n"):
            return self.content[len(self.title_path) + 1 :]
        return self.content


@dataclass
class ParentChunk:
    parent_id: str
    tenant_id: str
    doc_id: str
    doc_version: int
    text: str
    title_path: str = ""


@dataclass
class DocumentRecord:
    tenant_id: str
    doc_id: str
    kb_id: str
    title: str = ""
    source: str = ""
    doc_type: str = ""
    version: int = 0
    reserved_version: int = 0
    status: str = "processing"  # processing | active | failed
    content_hash: str = ""
    acl_groups: list[str] = field(default_factory=lambda: [PUBLIC_PRINCIPAL])
    access_level: int = 0
    dept_id: str = ""
    category: str = ""
    chunk_count: int = 0
    blob_path: str = ""
    acl_synced: bool = True
    error: str = ""
    created_at: int = 0
    updated_at: int = 0

    def to_public(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("blob_path", None)
        d.pop("reserved_version", None)
        return d


@dataclass
class ContextItem:
    rank: int
    chunk_id: str
    doc_id: str
    doc_version: int
    kb_id: str
    title: str
    source: str
    title_path: str
    text: str
    score: float
    rerank_score: float | None
    parent_id: str
    matched_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class RetrievalRequest:
    query: str
    kb_ids: list[str] | None = None
    top_k: int | None = None
    mode: str | None = None  # hybrid | dense | sparse
    rerank: bool | None = None
    history: list[dict[str, str]] | None = None
    debug: bool = False


@dataclass
class RetrievalResult:
    query: str
    items: list[ContextItem]
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    degraded: list[str] = field(default_factory=list)
    cache_hit: bool = False
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RetrievalResult":
        return cls(
            query=d["query"],
            items=[ContextItem(**i) for i in d.get("items", [])],
            conflicts=d.get("conflicts", []),
            degraded=d.get("degraded", []),
            cache_hit=d.get("cache_hit", False),
            trace=d.get("trace", {}),
        )
