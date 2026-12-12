"""Milvus 后端（pymilvus MilvusClient，Milvus 2.5+）。

设计要点：
- Schema：tenant_id 作为 Partition Key；content 开启 analyzer 并通过 BM25 Function 自动生成 sparse_vector；
  acl_groups 为 ARRAY<VARCHAR>，检索时用 array_contains_any 在服务端过滤（权限前置）。
- 混合检索：dense(ANN) + sparse(BM25) 两路 AnnSearchRequest，使用 RRFRanker / WeightedRanker 融合。
- 蓝绿：配置 milvus.alias 后，服务始终通过 alias 访问；换 Embedding 模型时建新 collection，灌数据后 switch_alias。
"""
from __future__ import annotations

import logging
import time
from typing import Any, Sequence

import numpy as np

from ..config import MilvusConfig
from ..errors import ConfigError
from ..models import Candidate, ChunkRecord
from ..retrieval.fusion import FusionConfig
from ..security.filters import SearchFilter, doc_scope_expr
from .base import VectorStore

log = logging.getLogger("rag.milvus")

OUTPUT_FIELDS = [
    "chunk_id", "doc_id", "doc_version", "kb_id", "parent_id", "content", "title_path", "source",
    "category", "doc_type", "access_level", "updated_at",
]  # fmt: skip


def _pymilvus():
    try:
        import pymilvus
    except ImportError as exc:  # pragma: no cover
        raise ConfigError("需要安装 pymilvus: pip install 'rag-engine[milvus]'") from exc
    return pymilvus


class MilvusVectorStore(VectorStore):
    name = "milvus"

    def __init__(self, cfg: MilvusConfig, client: Any | None = None):
        self.cfg = cfg
        if client is None:
            pm = _pymilvus()
            kwargs: dict[str, Any] = {"uri": cfg.uri}
            if cfg.token:
                kwargs["token"] = cfg.token
            if cfg.db_name and cfg.db_name != "default":
                kwargs["db_name"] = cfg.db_name
            client = pm.MilvusClient(**kwargs)
        self.client = client
        self.target = cfg.alias or cfg.collection  # 读写统一通过它访问

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def ensure_ready(self, dim: int, *, create: bool = True) -> None:
        c, cfg = self.client, self.cfg
        if cfg.alias:
            exists = self._alias_exists(cfg.alias)
            if not exists:
                if not create:
                    raise ConfigError(f"alias {cfg.alias} 不存在，请先执行 rag-cli init")
                if not c.has_collection(cfg.collection):
                    self._create_collection(cfg.collection, dim)
                c.create_alias(collection_name=cfg.collection, alias=cfg.alias)
        else:
            if not c.has_collection(cfg.collection):
                if not create:
                    raise ConfigError(f"collection {cfg.collection} 不存在，请先执行 rag-cli init")
                self._create_collection(cfg.collection, dim)
        self._check_dim(dim)
        c.load_collection(self.target)

    def _alias_exists(self, alias: str) -> bool:
        try:
            desc = self.client.describe_alias(alias)
            return bool(desc and desc.get("collection_name"))
        except Exception as exc:  # 别名不存在时 pymilvus 抛 MilvusException
            log.info("describe_alias(%s) failed: %s", alias, exc)
            return False

    def _check_dim(self, dim: int) -> None:
        try:
            desc = self.client.describe_collection(self.target)
        except Exception as exc:  # pragma: no cover
            log.warning("describe_collection failed, skip dim check: %s", exc)
            return
        for f in desc.get("fields", []):
            if f.get("name") == "dense_vector":
                actual = int((f.get("params") or {}).get("dim", dim))
                if actual != dim:
                    raise ConfigError(
                        f"Embedding 维度 {dim} 与 collection {self.target} 中 dense_vector 维度 {actual} 不一致；"
                        "更换模型请新建 collection 并通过 alias 蓝绿切换"
                    )

    def _create_collection(self, name: str, dim: int) -> None:
        pm = _pymilvus()
        cfg, c = self.cfg, self.client
        schema = c.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("chunk_id", pm.DataType.VARCHAR, max_length=256, is_primary=True)  # {tenant}:{doc}:{ver}:{idx}，必须含租户，否则跨租户同名文档会互相覆盖
        schema.add_field("tenant_id", pm.DataType.VARCHAR, max_length=64, is_partition_key=True)
        schema.add_field("kb_id", pm.DataType.VARCHAR, max_length=64)
        schema.add_field("doc_id", pm.DataType.VARCHAR, max_length=128)
        schema.add_field("doc_version", pm.DataType.INT64)
        schema.add_field("parent_id", pm.DataType.VARCHAR, max_length=160)
        schema.add_field("chunk_index", pm.DataType.INT32)
        schema.add_field(
            "content", pm.DataType.VARCHAR, max_length=65535, enable_analyzer=True, analyzer_params={"type": cfg.analyzer}
        )
        schema.add_field("title_path", pm.DataType.VARCHAR, max_length=1024)
        schema.add_field("source", pm.DataType.VARCHAR, max_length=1024)
        schema.add_field("doc_type", pm.DataType.VARCHAR, max_length=32)
        schema.add_field("category", pm.DataType.VARCHAR, max_length=64)
        schema.add_field("dept_id", pm.DataType.VARCHAR, max_length=64)
        schema.add_field("access_level", pm.DataType.INT32)
        schema.add_field("status", pm.DataType.VARCHAR, max_length=16)
        schema.add_field("updated_at", pm.DataType.INT64)
        schema.add_field(
            "acl_groups", pm.DataType.ARRAY, element_type=pm.DataType.VARCHAR, max_capacity=128, max_length=128
        )
        schema.add_field("dense_vector", pm.DataType.FLOAT_VECTOR, dim=dim)
        schema.add_field("sparse_vector", pm.DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(
            pm.Function(
                name="content_bm25",
                input_field_names=["content"],
                output_field_names=["sparse_vector"],
                function_type=pm.FunctionType.BM25,
            )
        )

        def build_index_params(with_scalar: bool):
            ip = c.prepare_index_params()
            params: dict[str, Any] = {}
            if cfg.index_type.upper() == "HNSW":
                params = {"M": cfg.hnsw_m, "efConstruction": cfg.hnsw_ef_construction}
            ip.add_index(field_name="dense_vector", index_type=cfg.index_type, metric_type=cfg.metric, params=params)
            ip.add_index(
                field_name="sparse_vector",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="BM25",
                params={"inverted_index_algo": cfg.sparse_algo, "bm25_k1": cfg.bm25_k1, "bm25_b": cfg.bm25_b},
            )
            if with_scalar:
                for f in ("doc_id", "kb_id", "status"):
                    ip.add_index(field_name=f, index_type="INVERTED")
                ip.add_index(field_name="acl_groups", index_type="INVERTED")
            return ip

        kwargs = {"num_partitions": cfg.num_partitions, "consistency_level": cfg.consistency_level}
        try:
            c.create_collection(collection_name=name, schema=schema, index_params=build_index_params(cfg.scalar_indexes), **kwargs)
        except Exception as exc:
            if not cfg.scalar_indexes:
                raise
            log.warning("create_collection with scalar indexes failed (%s); retrying with vector indexes only", exc)
            if c.has_collection(name):
                c.drop_collection(name)
            c.create_collection(collection_name=name, schema=schema, index_params=build_index_params(False), **kwargs)
        log.info("created milvus collection %s (dim=%d)", name, dim)

    def switch_alias(self, new_collection: str) -> None:
        """蓝绿切换：把 alias 指向新建并灌好数据的 collection。"""
        if not self.cfg.alias:
            raise ConfigError("未配置 milvus.alias，无法切换")
        self.client.alter_alias(collection_name=new_collection, alias=self.cfg.alias)

    def ping(self) -> bool:
        try:
            self.client.describe_collection(self.target)  # alias 与物理名都可用；连接/权限/不存在都会抛异常
            return True
        except Exception:
            return False

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:  # pragma: no cover
            pass

    # ------------------------------------------------------------------
    # 写入 / 删除
    # ------------------------------------------------------------------
    def _row(self, r: ChunkRecord) -> dict[str, Any]:
        vec = r.dense_vector.tolist() if hasattr(r.dense_vector, "tolist") else list(r.dense_vector)
        return {
            "chunk_id": r.chunk_id, "tenant_id": r.tenant_id, "kb_id": r.kb_id, "doc_id": r.doc_id,
            "doc_version": int(r.doc_version), "parent_id": r.parent_id, "chunk_index": int(r.chunk_index),
            "content": r.content, "title_path": r.title_path[:1000], "source": r.source[:1000],
            "doc_type": r.doc_type, "category": r.category, "dept_id": r.dept_id,
            "access_level": int(r.access_level), "status": r.status, "updated_at": int(r.updated_at),
            "acl_groups": list(r.acl_groups), "dense_vector": vec,
        }  # fmt: skip

    def upsert(self, records: Sequence[ChunkRecord]) -> int:
        n = 0
        bs = max(1, self.cfg.upsert_batch)
        for i in range(0, len(records), bs):
            batch = [self._row(r) for r in records[i : i + bs]]
            self.client.upsert(collection_name=self.target, data=batch, timeout=self.cfg.timeout_s)
            n += len(batch)
        return n

    def delete_doc(self, tenant_id, doc_id, *, version=None, below_version=None) -> None:
        expr = doc_scope_expr(tenant_id, doc_id, version=version, below_version=below_version)
        self.client.delete(collection_name=self.target, filter=expr, timeout=self.cfg.timeout_s)

    def count_doc(self, tenant_id, doc_id, *, version, status=None) -> int:
        expr = doc_scope_expr(tenant_id, doc_id, version=version, status=status)
        rows = self.client.query(
            collection_name=self.target, filter=expr, output_fields=["count(*)"], timeout=self.cfg.timeout_s
        )
        return int(rows[0]["count(*)"]) if rows else 0

    def update_acl(self, tenant_id, doc_id, acl_groups, access_level) -> int:
        """Milvus 2.5 的 upsert 是整行覆盖：先分页取出该文档所有块（含稠密向量），改 ACL 后写回。"""
        expr = doc_scope_expr(tenant_id, doc_id)
        fields = [f for f in self._row_fields() if f != "sparse_vector"]
        total, offset, page = 0, 0, 500
        while True:
            rows = self.client.query(
                collection_name=self.target, filter=expr, output_fields=fields, limit=page, offset=offset,
                timeout=self.cfg.timeout_s,
            )  # fmt: skip
            if not rows:
                break
            for row in rows:
                row["acl_groups"] = list(acl_groups)
                row["access_level"] = int(access_level)
                row.pop("sparse_vector", None)
            self.client.upsert(collection_name=self.target, data=rows, timeout=self.cfg.timeout_s)
            total += len(rows)
            if len(rows) < page:
                break
            offset += page
        return total

    @staticmethod
    def _row_fields() -> list[str]:
        return [
            "chunk_id", "tenant_id", "kb_id", "doc_id", "doc_version", "parent_id", "chunk_index", "content",
            "title_path", "source", "doc_type", "category", "dept_id", "access_level", "status", "updated_at",
            "acl_groups", "dense_vector",
        ]  # fmt: skip

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def _to_candidates(self, hits: Sequence[Any], key: str) -> list[Candidate]:
        out: list[Candidate] = []
        for h in hits:
            ent = h.get("entity", {}) if hasattr(h, "get") else {}
            score = float(h.get("distance", h.get("score", 0.0)))
            cid = h.get("id") or ent.get("chunk_id")
            out.append(
                Candidate(
                    chunk_id=str(cid),
                    doc_id=ent.get("doc_id", ""),
                    doc_version=int(ent.get("doc_version", 0)),
                    kb_id=ent.get("kb_id", ""),
                    parent_id=ent.get("parent_id", ""),
                    content=ent.get("content", ""),
                    title_path=ent.get("title_path", ""),
                    source=ent.get("source", ""),
                    score=score,
                    scores={key: score},
                    category=ent.get("category", ""),
                    doc_type=ent.get("doc_type", ""),
                    access_level=int(ent.get("access_level", 0)),
                    updated_at=int(ent.get("updated_at", 0)),
                )
            )
        return out

    def dense_search(self, vector, flt, limit) -> list[Candidate]:
        res = self.client.search(
            collection_name=self.target,
            data=[self._vec(vector)],
            anns_field="dense_vector",
            search_params=self._dense_params(),
            limit=limit,
            filter=flt.to_milvus_expr(),
            output_fields=OUTPUT_FIELDS,
            timeout=self.cfg.timeout_s,
        )
        return self._to_candidates(res[0] if res else [], "dense")

    def sparse_search(self, text, flt, limit) -> list[Candidate]:
        res = self.client.search(
            collection_name=self.target,
            data=[text],  # BM25 Function：直接传查询文本，由 Milvus 分词并计算
            anns_field="sparse_vector",
            search_params={"metric_type": "BM25", "params": {}},
            limit=limit,
            filter=flt.to_milvus_expr(),
            output_fields=OUTPUT_FIELDS,
            timeout=self.cfg.timeout_s,
        )
        return self._to_candidates(res[0] if res else [], "sparse")

    def hybrid_search(self, vector, text, flt, *, limit, dense_limit, sparse_limit, fusion: FusionConfig) -> list[Candidate]:
        pm = _pymilvus()
        expr = flt.to_milvus_expr()
        dense_req = pm.AnnSearchRequest(
            data=[self._vec(vector)], anns_field="dense_vector", param=self._dense_params(), limit=dense_limit, expr=expr
        )
        sparse_req = pm.AnnSearchRequest(
            data=[text], anns_field="sparse_vector", param={"metric_type": "BM25", "params": {}}, limit=sparse_limit, expr=expr
        )
        if fusion.type == "weighted":
            ranker = pm.WeightedRanker(*fusion.weights)
        else:
            ranker = pm.RRFRanker(fusion.rrf_k)
        res = self.client.hybrid_search(
            collection_name=self.target,
            reqs=[dense_req, sparse_req],
            ranker=ranker,
            limit=limit,
            output_fields=OUTPUT_FIELDS,
            timeout=self.cfg.timeout_s,
        )
        cands = self._to_candidates(res[0] if res else [], "fused")
        for c in cands:
            c.scores["fused"] = c.score
        return cands

    # ------------------------------------------------------------------
    def _dense_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        if self.cfg.index_type.upper() == "HNSW":
            params["ef"] = self.cfg.search_ef
        return {"metric_type": self.cfg.metric, "params": params}

    @staticmethod
    def _vec(v: Any) -> list[float]:
        return v.tolist() if isinstance(v, np.ndarray) else list(v)

    def wait_until_visible(self, tenant_id: str, doc_id: str, version: int, expected: int, retries: int, interval_s: float) -> bool:
        for _ in range(max(1, retries)):
            if self.count_doc(tenant_id, doc_id, version=version) >= expected:
                return True
            time.sleep(interval_s)
        return False
