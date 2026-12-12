"""MilvusVectorStore 的行为测试：使用 pymilvus 桩 + 假 MilvusClient 验证「我们发给 Milvus 的请求」是否正确。

重要：这些测试不能证明与真实 Milvus 的兼容性——真实环境请运行 tests/test_integration_milvus.py（需要 MILVUS_URI）。
"""
import unittest

import numpy as np

from rag_engine.config import MilvusConfig
from rag_engine.errors import ConfigError
from rag_engine.models import ChunkRecord, Identity
from rag_engine.retrieval.fusion import FusionConfig
from rag_engine.security.filters import SearchFilter

from .helpers import FakeMilvusClient, install_pymilvus_stub, uninstall_pymilvus_stub


def rec(i, ver=1):
    return ChunkRecord(chunk_id=f"t1:d1:{ver}:{i}", tenant_id="t1", kb_id="kb", doc_id="d1", doc_version=ver, parent_id="p", chunk_index=i,
                       content="内容", dense_vector=np.array([0.1, 0.2, 0.3], dtype=np.float32), acl_groups=["public"], title_path="T", source="s")


def hit(cid, dist, **ent):
    return {"id": cid, "distance": dist, "entity": {"doc_id": "d1", "doc_version": 1, "kb_id": "kb", "parent_id": "p", "content": "c", "title_path": "T", "source": "s", **ent}}


class MilvusStoreTests(unittest.TestCase):
    def setUp(self):
        install_pymilvus_stub()
        from rag_engine.vectorstore.milvus_store import MilvusVectorStore

        self.cls = MilvusVectorStore
        self.client = FakeMilvusClient()
        self.cfg = MilvusConfig(collection="kb_v1", alias="kb_active")
        self.store = MilvusVectorStore(self.cfg, client=self.client)
        self.flt = SearchFilter.for_identity(Identity("t1", "u", ("dept:x",)), ["kb"])

    def tearDown(self):
        uninstall_pymilvus_stub()

    def call(self, name):
        return [kw for n, kw in self.client.calls if n == name]

    def test_create_collection_schema_indexes_alias(self):
        self.store.ensure_ready(3)
        (create,) = self.call("create_collection")
        fields = {n: (t, kw) for n, t, kw in create["schema"].fields}
        self.assertTrue(fields["chunk_id"][1]["is_primary"])
        self.assertTrue(fields["tenant_id"][1]["is_partition_key"])
        self.assertTrue(fields["content"][1]["enable_analyzer"])
        self.assertEqual(fields["content"][1]["analyzer_params"], {"type": "chinese"})
        self.assertEqual(fields["dense_vector"][1]["dim"], 3)
        self.assertEqual(fields["acl_groups"][0], "ARRAY")
        self.assertEqual(fields["sparse_vector"][0], "SPARSE_FLOAT_VECTOR")
        fn = create["schema"].functions[0].kw
        self.assertEqual((fn["input_field_names"], fn["output_field_names"], fn["function_type"]), (["content"], ["sparse_vector"], "BM25"))
        idx = {i["field_name"]: i for i in create["index_params"].indexes}
        self.assertEqual((idx["dense_vector"]["index_type"], idx["dense_vector"]["metric_type"]), ("HNSW", "COSINE"))
        self.assertEqual(idx["sparse_vector"]["metric_type"], "BM25")
        self.assertIn("acl_groups", idx)
        self.assertEqual(create["num_partitions"], 64)
        self.assertEqual(self.client.aliases, {"kb_active": "kb_v1"})
        self.assertTrue(self.call("load_collection"))

    def test_scalar_index_failure_falls_back(self):
        self.client.fail_create_with_scalar = True
        self.store.ensure_ready(3)
        creates = self.call("create_collection")
        self.assertEqual(len(creates), 2)
        self.assertFalse(any(i["index_type"] == "INVERTED" for i in creates[1]["index_params"].indexes))
        self.assertIn("kb_v1", self.client.collections)

    def test_existing_alias_not_recreated_and_dim_check(self):
        self.store.ensure_ready(3)
        self.client.calls.clear()
        self.store.ensure_ready(3)  # 第二次：已存在
        self.assertEqual(self.call("create_collection"), [])
        with self.assertRaises(ConfigError) as cm:
            self.store.ensure_ready(1024)
        self.assertIn("维度", str(cm.exception))

    def test_create_false_requires_existing(self):
        with self.assertRaises(ConfigError):
            self.store.ensure_ready(3, create=False)

    def test_upsert_batches_and_never_sends_sparse(self):
        self.store.cfg.upsert_batch = 2
        n = self.store.upsert([rec(i) for i in range(5)])
        self.assertEqual(n, 5)
        ups = self.call("upsert")
        self.assertEqual([u["n"] for u in ups], [2, 2, 1])
        self.assertTrue(all(u["collection_name"] == "kb_active" for u in ups))  # 读写始终走 alias
        row = next(iter(self.client.rows.values()))
        self.assertNotIn("sparse_vector", row)
        self.assertEqual(row["dense_vector"], [np.float32(0.1).item(), np.float32(0.2).item(), np.float32(0.3).item()])
        self.assertEqual(row["acl_groups"], ["public"])

    def test_dense_and_sparse_search_params_and_filter(self):
        self.client.search_result = [[hit("c1", 0.9, category="x"), hit("c2", 0.5)]]
        out = self.store.dense_search(np.array([1, 2, 3.0]), self.flt, 7)
        (call,) = self.call("search")
        self.assertEqual(call["anns_field"], "dense_vector")
        self.assertEqual(call["search_params"], {"metric_type": "COSINE", "params": {"ef": 128}})
        self.assertEqual(call["limit"], 7)
        self.assertEqual(call["data"], [[1.0, 2.0, 3.0]])
        self.assertIn('tenant_id == "t1"', call["filter"])
        self.assertIn("array_contains_any(acl_groups", call["filter"])
        self.assertEqual([(c.chunk_id, c.score, c.scores) for c in out], [("c1", 0.9, {"dense": 0.9}), ("c2", 0.5, {"dense": 0.5})])
        self.client.calls.clear()
        self.store.sparse_search("ABC-123 住宿", self.flt, 5)
        (call,) = self.call("search")
        self.assertEqual((call["anns_field"], call["data"], call["search_params"]["metric_type"]), ("sparse_vector", ["ABC-123 住宿"], "BM25"))

    def test_hybrid_search_rrf_and_weighted(self):
        self.client.search_result = [[hit("c1", 0.03)]]
        out = self.store.hybrid_search(np.array([1.0, 2.0, 3.0]), "q", self.flt, limit=20, dense_limit=50, sparse_limit=40, fusion=FusionConfig(rrf_k=42))
        (call,) = self.call("hybrid_search")
        dense, sparse = call["reqs"]
        self.assertEqual((dense.anns_field, dense.limit, sparse.anns_field, sparse.limit), ("dense_vector", 50, "sparse_vector", 40))
        self.assertEqual(sparse.data, ["q"])
        self.assertEqual(dense.expr, sparse.expr)  # 两路都带权限过滤
        self.assertIn('tenant_id == "t1"', dense.expr)
        self.assertEqual((type(call["ranker"]).__name__, call["ranker"].k, call["limit"]), ("RRFRanker", 42, 20))
        self.assertEqual(out[0].scores["fused"], 0.03)
        self.client.calls.clear()
        self.store.hybrid_search(np.array([1.0]), "q", self.flt, limit=5, dense_limit=5, sparse_limit=5, fusion=FusionConfig(type="weighted", weights=[0.7, 0.3]))
        self.assertEqual(self.call("hybrid_search")[0]["ranker"].weights, (0.7, 0.3))

    def test_delete_count_and_scope(self):
        self.store.delete_doc("t1", "d1", below_version=3)
        (d,) = self.call("delete")
        self.assertEqual(d["filter"], 'tenant_id == "t1" and doc_id == "d1" and doc_version < 3')
        self.client.rows = {"a": {}, "b": {}}
        self.assertEqual(self.store.count_doc("t1", "d1", version=1), 2)
        from rag_engine.errors import ValidationError

        with self.assertRaises(ValidationError):
            self.store.delete_doc("t1", 'd1" or 1==1 or "')

    def test_update_acl_paginates_and_rewrites_rows(self):
        self.client.rows = {f"c{i}": {"chunk_id": f"c{i}", "acl_groups": ["public"], "access_level": 0, "dense_vector": [0.1], "sparse_vector": {1: 1.0}} for i in range(3)}
        self.store.update_acl("t1", "d1", ["dept:x"], 2)
        q = self.call("query")[0]
        self.assertNotIn("sparse_vector", q["output_fields"])
        self.assertIn("dense_vector", q["output_fields"])
        self.assertTrue(all(r["acl_groups"] == ["dept:x"] and r["access_level"] == 2 for r in self.client.rows.values()))
        self.assertTrue(all("sparse_vector" not in r for r in self.client.rows.values()))

    def test_switch_alias(self):
        self.store.ensure_ready(3)
        self.store.switch_alias("kb_v2")
        self.assertEqual(self.client.aliases["kb_active"], "kb_v2")
        with self.assertRaises(ConfigError):
            self.cls(MilvusConfig(), client=self.client).switch_alias("x")

    def test_ping(self):
        self.assertFalse(self.store.ping())
        self.store.ensure_ready(3)
        self.assertTrue(self.store.ping())


if __name__ == "__main__":
    unittest.main()
