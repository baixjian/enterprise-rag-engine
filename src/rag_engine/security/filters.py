"""权限与元数据过滤：同一份 SearchFilter 既能生成 Milvus 表达式，也能在内存后端/元数据库二次校验中直接判定。

安全要点：
1. 所有进入表达式的字符串都先通过白名单正则校验（拒绝引号、反斜杠、括号、空白），再用 json.dumps 转义；
2. 过滤条件只由「可信身份」(Identity) 生成，用户请求里只能进一步收窄 kb_ids，不能放宽权限；
3. 租户条件 tenant_id == "x" 永远存在，无法被省略。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

from ..errors import ValidationError
from ..models import STATUS_ACTIVE, Identity

SAFE_ID = re.compile(r"^[\w\-.:@#+]{1,128}$", re.UNICODE)


def validate_id(value: str, what: str) -> str:
    if not isinstance(value, str) or not SAFE_ID.match(value):
        raise ValidationError(f"{what} 含有非法字符或长度超限（允许：字母数字下划线 - . : @ # +，最长 128）")
    return value


def validate_ids(values: Iterable[str], what: str) -> tuple[str, ...]:
    return tuple(validate_id(v, what) for v in values)


def _q(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _qlist(values: Sequence[str]) -> str:
    return "[" + ", ".join(_q(v) for v in values) + "]"


@dataclass(frozen=True)
class SearchFilter:
    tenant_id: str
    principals: tuple[str, ...]
    max_access_level: int
    kb_ids: tuple[str, ...] = ()
    status: str | None = STATUS_ACTIVE
    doc_ids: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    doc_types: tuple[str, ...] = ()

    # ------------------------------------------------------------------
    @classmethod
    def for_identity(
        cls,
        identity: Identity,
        kb_ids: Sequence[str] | None = None,
        *,
        doc_ids: Sequence[str] | None = None,
        categories: Sequence[str] | None = None,
        doc_types: Sequence[str] | None = None,
        status: str | None = STATUS_ACTIVE,
    ) -> "SearchFilter":
        validate_id(identity.tenant_id, "tenant_id")
        principals = tuple(p for p in identity.principals() if SAFE_ID.match(p))
        return cls(
            tenant_id=identity.tenant_id,
            principals=principals,
            max_access_level=int(identity.clearance),
            kb_ids=validate_ids(kb_ids or (), "kb_id"),
            status=status,
            doc_ids=validate_ids(doc_ids or (), "doc_id"),
            categories=validate_ids(categories or (), "category"),
            doc_types=validate_ids(doc_types or (), "doc_type"),
        )

    # ------------------------------------------------------------------
    def to_milvus_expr(self) -> str:
        parts = [f"tenant_id == {_q(self.tenant_id)}"]
        if self.status:
            parts.append(f"status == {_q(self.status)}")
        parts.append(f"access_level <= {int(self.max_access_level)}")
        if self.principals:
            parts.append(f"array_contains_any(acl_groups, {_qlist(self.principals)})")
        else:  # 没有任何主体 → 不匹配任何文档
            parts.append("access_level < 0")
        if self.kb_ids:
            parts.append(f"kb_id in {_qlist(self.kb_ids)}")
        if self.doc_ids:
            parts.append(f"doc_id in {_qlist(self.doc_ids)}")
        if self.categories:
            parts.append(f"category in {_qlist(self.categories)}")
        if self.doc_types:
            parts.append(f"doc_type in {_qlist(self.doc_types)}")
        return " and ".join(parts)

    def allows(
        self,
        *,
        tenant_id: str,
        kb_id: str,
        status: str,
        access_level: int,
        acl_groups: Iterable[str],
        doc_id: str = "",
        category: str = "",
        doc_type: str = "",
    ) -> bool:
        if tenant_id != self.tenant_id:
            return False
        if self.status and status != self.status:
            return False
        if access_level > self.max_access_level:
            return False
        if not set(acl_groups) & set(self.principals):
            return False
        if self.kb_ids and kb_id not in self.kb_ids:
            return False
        if self.doc_ids and doc_id not in self.doc_ids:
            return False
        if self.categories and category not in self.categories:
            return False
        if self.doc_types and doc_type not in self.doc_types:
            return False
        return True

    def matches(self, rec) -> bool:
        """rec: ChunkRecord（或具有同名属性的对象）。"""
        return self.allows(
            tenant_id=rec.tenant_id,
            kb_id=rec.kb_id,
            status=rec.status,
            access_level=rec.access_level,
            acl_groups=rec.acl_groups,
            doc_id=rec.doc_id,
            category=rec.category,
            doc_type=rec.doc_type,
        )


def doc_scope_expr(
    tenant_id: str, doc_id: str, *, version: int | None = None, below_version: int | None = None, status: str | None = None
) -> str:
    """写/删操作使用的表达式：始终带 tenant_id，避免跨租户误删。"""
    parts = [f"tenant_id == {_q(validate_id(tenant_id, 'tenant_id'))}", f"doc_id == {_q(validate_id(doc_id, 'doc_id'))}"]
    if version is not None:
        parts.append(f"doc_version == {int(version)}")
    if below_version is not None:
        parts.append(f"doc_version < {int(below_version)}")
    if status:
        parts.append(f"status == {_q(validate_id(status, 'status'))}")
    return " and ".join(parts)
