import io
import unittest

from rag_engine.embedding.hash_embedder import HashEmbedder
from rag_engine.errors import IngestionError, NotFoundError, PermissionDenied, UnsupportedFormat, ValidationError
from rag_engine.ingestion.pipeline import IngestParams
from rag_engine.models import Candidate, Identity
from rag_engine.retrieval.fusion import FusionConfig, rrf_fuse, weighted_fuse
from rag_engine.security.filters import SearchFilter
from rag_engine.vectorstore.memory import MemoryVectorStore

from .helpers import ADMIN, ALICE, FIN, OTHER_TENANT, SALARY_MD, TRAVEL_MD, FlakyStore, ingest_md, make_app, make_settings


def cand(cid, score=0.0):
    return Candidate(chunk_id=cid, doc_id=cid, doc_version=1, kb_id="kb", parent_id="p", content=cid, score=score, scores={"dense": score, "sparse": score})


class FusionTests(unittest.TestCase):
    def test_rrf_math_and_order(self):
        dense = [cand("a"), cand("b"), cand("c")]
        sparse = [cand("b"), cand("d")]
        out = rrf_fuse([dense, sparse], ["dense", "sparse"], k=60, limit=10)
        self.assertEqual(out[0].chunk_id, "b")  # 两路都命中
        self.assertAlmostEqual(out[0].score, 1 / 62 + 1 / 61)
        self.assertEqual({c.chunk_id for c in out}, {"a", "b", "c", "d"})

    def test_rrf_limit_and_empty(self):
        self.assertEqual(rrf_fuse([[], []], ["dense", "sparse"], 60, 5), [])
        self.assertEqual(len(rrf_fuse([[cand(str(i)) for i in range(10)]], ["dense"], 60, 3)), 3)

    def test_weighted_normalizes_scales(self):
        dense = [cand("a", 0.9), cand("b", 0.1)]
        sparse = [cand("b", 100.0), cand("c", 50.0)]
        out = weighted_fuse([dense, sparse], ["dense", "sparse"], [0.5, 0.5], 10)
        by = {c.chunk_id: c.score for c in out}
        self.assertAlmostEqual(by["a"], 0.5)
        self.assertAlmostEqual(by["b"], 0.5)  # dense 归一化 0 + sparse 归一化 1
        self.assertAlmostEqual(by["c"], 0.0)


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        from rag_engine.models import ChunkRecord

        self.e = HashEmbedder(128)
        self.s = MemoryVectorStore()
        docs = {
            "a": ("员工国内出差住宿标准：一线城市每晚600元", ["public"], "t1", 0),
            "b": ("项目编号 ABC-123 的验收报告", ["dept:fin"], "t1", 0),
            "c": ("公司年会安排", ["public"], "t1", 0),
            "d": ("员工国内出差住宿标准（另一租户）", ["public"], "t2", 0),
            "e": ("高密级住宿资料", ["public"], "t1", 5),
        }
        self.s.upsert([
            ChunkRecord(chunk_id=k, tenant_id=t, kb_id="kb", doc_id=k, doc_version=1, parent_id="p" + k, chunk_index=0, content=c,
                        dense_vector=self.e.embed_documents([c])[0], acl_groups=g, access_level=lvl)
            for k, (c, g, t, lvl) in docs.items()
        ])

    def flt(self, ident):
        return SearchFilter.for_identity(ident, ["kb"])

    def test_tenant_acl_and_clearance_isolation(self):
        q = "出差住宿标准"
        ids = lambda cs: {c.doc_id for c in cs}  # noqa: E731
        d = self.s.dense_search(self.e.embed_query(q), self.flt(Identity("t1", "u")), 10)
        self.assertEqual(ids(d), {"a", "c"})  # 无 d(其他租户)、b(无权限)、e(密级)
        self.assertEqual(ids(self.s.sparse_search("ABC-123", self.flt(Identity("t1", "u")), 5)), set())
        self.assertEqual(ids(self.s.sparse_search("ABC-123", self.flt(Identity("t1", "u", ("dept:fin",))), 5)), {"b"})
        self.assertIn("e", ids(self.s.dense_search(self.e.embed_query(q), self.flt(Identity("t1", "u", (), 5)), 10)))

    def test_hybrid_combines_routes(self):
        q = "ABC-123 住宿"
        out = self.s.hybrid_search(self.e.embed_query(q), q, self.flt(Identity("t1", "u", ("dept:fin",))), limit=10, dense_limit=10, sparse_limit=10, fusion=FusionConfig())
        self.assertTrue({"a", "b"} <= {c.doc_id for c in out})
        self.assertIn("fused", out[0].scores)

    def test_delete_versions_and_update_acl(self):
        self.assertEqual(self.s.count_doc("t1", "a", version=1), 1)
        self.assertEqual(self.s.update_acl("t1", "a", ["dept:x"], 0), 1)
        self.assertEqual(self.s.dense_search(self.e.embed_query("住宿"), self.flt(Identity("t1", "u")), 10)[0].doc_id, "c")
        self.s.delete_doc("t1", "a", below_version=1)
        self.assertEqual(self.s.count_doc("t1", "a", version=1), 1)
        self.s.delete_doc("t1", "a", version=1)
        self.assertEqual(self.s.count_doc("t1", "a", version=1), 0)
        self.s.delete_doc("t2", "c")  # 其他租户同名 doc 不受影响
        self.assertEqual(self.s.count_doc("t1", "c", version=1), 1)

    def test_bm25_stats_consistent_after_upsert_replace(self):
        n_before = len(self.s)
        rec = self.s.iter_records()[0]
        self.s.upsert([rec])
        self.assertEqual(len(self.s), n_before)
        self.assertEqual(sum(1 for v in self.s._df.values() if v < 0), 0)


class PipelineTests(unittest.TestCase):
    def test_version_lifecycle(self):
        app, c = make_app()
        r1 = ingest_md(app, TRAVEL_MD, "travel.md")
        self.assertEqual(r1["result"]["status"], "indexed")
        self.assertEqual(r1["result"]["version"], 1)
        r2 = ingest_md(app, TRAVEL_MD, "travel.md")  # 内容不变 → 幂等
        self.assertEqual(r2["result"]["status"], "unchanged")
        self.assertEqual(c.meta.get_document("t1", r1["doc_id"]).version, 1)
        r3 = ingest_md(app, TRAVEL_MD + "\n## 补贴\n每日补贴 100 元。\n", "travel.md")
        self.assertEqual((r3["result"]["status"], r3["result"]["version"]), ("indexed", 2))
        # 旧版本块与旧父块已清理，只剩 v2
        recs = c.store.iter_records()
        self.assertEqual({r.doc_version for r in recs}, {2})
        old_parents = c.meta.db.query("SELECT 1 FROM parent_chunks WHERE doc_version = 1")
        self.assertEqual(old_parents, [])
        self.assertTrue(all(r.status == "active" for r in recs))

    def test_acl_only_change_does_not_reembed(self):
        app, c = make_app()
        r1 = ingest_md(app, TRAVEL_MD, "travel.md")
        r2 = ingest_md(app, TRAVEL_MD, "travel.md", acl_groups=["dept:hr"], access_level=1)
        self.assertEqual((r2["result"]["status"], r2["result"]["version"]), ("acl_updated", 1))
        doc = c.meta.get_document("t1", r1["doc_id"])
        self.assertEqual((doc.acl_groups, doc.access_level, doc.acl_synced), (["dept:hr"], 1, True))
        self.assertTrue(all(r.acl_groups == ["dept:hr"] and r.access_level == 1 for r in c.store.iter_records()))

    def test_embedding_failure_rolls_back_and_keeps_old_version(self):
        app, c = make_app()
        r1 = ingest_md(app, TRAVEL_MD, "travel.md")
        orig = c.embedder.embed_documents

        def boom(texts):
            raise RuntimeError("embedding down")

        c.embedder.embed_documents = boom
        c.pipeline.embedder = c.embedder
        r2 = ingest_md(app, TRAVEL_MD + "\n新增内容。\n", "travel.md")
        self.assertEqual(r2["status"], "retrying" if False else r2["status"])
        self.assertEqual(r2["status"], "failed")  # 重试耗尽
        c.embedder.embed_documents = orig
        doc = c.meta.get_document("t1", r1["doc_id"])
        self.assertEqual((doc.version, doc.status), (1, "active"))  # 旧版本继续服务
        self.assertEqual({r.doc_version for r in c.store.iter_records()}, {1})  # 失败版本已回滚
        self.assertEqual(c.meta.db.query("SELECT 1 FROM parent_chunks WHERE doc_version = 2"), [])

    def test_first_ingest_failure_marks_failed(self):
        app, c = make_app(make_settings(ingest={"max_attempts": 1}))
        c.embedder.embed_documents = lambda t: (_ for _ in ()).throw(RuntimeError("down"))
        r = ingest_md(app, TRAVEL_MD, "travel.md")
        self.assertEqual(r["status"], "failed")
        doc = c.meta.get_document("t1", r["doc_id"])
        self.assertEqual(doc.status, "failed")
        self.assertEqual(len(c.store), 0)

    def test_superseded_by_newer_version(self):
        app, c = make_app()
        p = c.pipeline
        params = lambda: IngestParams("t1", "kb", "x.md", doc_id="d1")  # noqa: E731
        old_activate = c.meta.activate_version
        # 模拟：v1 任务在写入完成后、激活之前，v2 任务抢先完成
        def racing_activate(*a, **kw):
            c.meta.activate_version = old_activate
            c.pipeline.ingest_bytes(b"# T\n\n## S\nnewer content wins.", params())
            return old_activate(*a, **kw)

        c.meta.activate_version = racing_activate
        res = p.ingest_bytes(b"# T\n\n## S\nolder content.", params())
        self.assertEqual(res.status, "superseded")
        doc = c.meta.get_document("t1", "d1")
        self.assertEqual(doc.version, 2)
        self.assertEqual({r.doc_version for r in c.store.iter_records()}, {2})

    def test_delete_document(self):
        app, c = make_app()
        r = ingest_md(app, TRAVEL_MD, "travel.md")
        with self.assertRaises(PermissionDenied):
            app.delete_document(ALICE, r["doc_id"])
        self.assertTrue(app.delete_document(ADMIN, r["doc_id"])["deleted"])
        self.assertEqual(len(c.store), 0)
        self.assertIsNone(c.meta.get_document("t1", r["doc_id"]))
        self.assertEqual(c.meta.db.query("SELECT 1 FROM parent_chunks"), [])
        with self.assertRaises(NotFoundError):
            app.delete_document(ADMIN, r["doc_id"])

    def test_cross_tenant_documents_are_independent(self):
        app, c = make_app()
        a = ingest_md(app, TRAVEL_MD, "travel.md", identity=ADMIN)
        b = ingest_md(app, TRAVEL_MD, "travel.md", identity=OTHER_TENANT)
        self.assertEqual(a["doc_id"], b["doc_id"])  # 默认 doc_id 相同，但租户隔离
        recs = c.store.iter_records()
        n1 = sum(1 for r in recs if r.tenant_id == "t1")
        n2 = sum(1 for r in recs if r.tenant_id == "t2")
        self.assertGreater(n1, 0)
        self.assertEqual(n1, n2)  # 同名文档在不同租户下的块 ID 不会冲突覆盖
        self.assertEqual(len({r.chunk_id for r in recs}), len(recs))
        with self.assertRaises(NotFoundError):
            app.get_document(Identity("t3", "x"), a["doc_id"])
        app.delete_document(OTHER_TENANT, b["doc_id"])
        self.assertIsNotNone(c.meta.get_document("t1", a["doc_id"]))

    def test_validation_errors(self):
        app, c = make_app()
        for kw in ({"kb_id": 'kb"x'}, {"doc_type": "weird"}, {"access_level": 999}, {"doc_id": "x" * 80}, {"acl_groups": ["bad group"]}):
            with self.assertRaises(ValidationError, msg=str(kw)):
                kwargs = {"kb_id": "kb", "wait": True}
                kwargs.update(kw)
                app.submit_document(ADMIN, fileobj=io.BytesIO(b"# a\n\nb"), filename="a.md", **kwargs)

    def test_failed_jobs_are_recorded_not_retried_for_bad_input(self):
        app, c = make_app()
        r = app.submit_document(ADMIN, fileobj=io.BytesIO(b"binary"), filename="a.exe", kb_id="kb", wait=True)
        self.assertEqual(r["status"], "failed")
        self.assertIn("unsupported_format", r["error"])
        self.assertEqual(c.meta.get_job(r["job_id"])["attempts"], 1)
        r = app.submit_document(ADMIN, fileobj=io.BytesIO(b"   "), filename="a.txt", kb_id="kb", wait=True)
        self.assertEqual(r["status"], "failed")

    def test_upload_size_limit(self):
        from rag_engine.errors import PayloadTooLarge

        app, c = make_app(make_settings(ingest={"max_file_mb": 1}))
        with self.assertRaises(PayloadTooLarge):
            app.submit_document(ADMIN, fileobj=io.BytesIO(b"x" * (2 * 1024 * 1024)), filename="big.txt", kb_id="kb", wait=True)
        import os

        self.assertEqual(os.listdir(os.path.join(c.settings.ingest.upload_dir, "t1")), [])  # 超限文件不落盘

    def test_acl_update_and_reconcile(self):
        app, c = make_app()
        r = ingest_md(app, SALARY_MD, "salary.md", acl_groups=["dept:finance"])
        doc_id = r["doc_id"]
        self.assertEqual(app.update_acl(ADMIN, doc_id, ["dept:hr"], 0)["chunks_updated"], len(c.store))
        self.assertTrue(all(x.acl_groups == ["dept:hr"] for x in c.store.iter_records()))
        # 索引同步失败：元数据库先生效，标记未同步；对账后修复
        c.store.update_acl = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("milvus down"))
        from rag_engine.errors import UpstreamError

        with self.assertRaises(UpstreamError) as cm:
            app.update_acl(ADMIN, doc_id, ["dept:legal"], 0)
        self.assertEqual(cm.exception.code, "acl_sync_pending")
        doc = c.meta.get_document("t1", doc_id)
        self.assertEqual((doc.acl_groups, doc.acl_synced), (["dept:legal"], False))
        c.store.update_acl = MemoryVectorStore.update_acl.__get__(c.store)
        self.assertEqual(c.pipeline.reconcile_acl()["fixed"], 1)
        self.assertTrue(all(x.acl_groups == ["dept:legal"] for x in c.store.iter_records()))
        self.assertTrue(c.meta.get_document("t1", doc_id).acl_synced)

    def test_document_visibility_rules(self):
        app, c = make_app()
        pub = ingest_md(app, TRAVEL_MD, "travel.md")
        sec = ingest_md(app, SALARY_MD, "salary.md", acl_groups=["dept:finance"])
        self.assertEqual({d["doc_id"] for d in app.list_documents(ALICE)["items"]}, {pub["doc_id"]})
        self.assertEqual({d["doc_id"] for d in app.list_documents(FIN)["items"]}, {pub["doc_id"], sec["doc_id"]})
        self.assertEqual(len(app.list_documents(ADMIN)["items"]), 2)
        with self.assertRaises(NotFoundError):  # 无权限与不存在同样报 404
            app.get_document(ALICE, sec["doc_id"])
        with self.assertRaises(PermissionDenied):
            app.update_acl(ALICE, pub["doc_id"], ["public"], 0)
        with self.assertRaises(PermissionDenied):
            app.get_job(ALICE, "x")

    def test_reindex_into_new_store(self):
        app, c = make_app()
        ingest_md(app, TRAVEL_MD, "travel.md")
        ingest_md(app, SALARY_MD, "salary.md", acl_groups=["dept:finance"])
        target = MemoryVectorStore()
        target.ensure_ready(c.embedder.dim)
        out = c.pipeline.reindex_into(target, c.blobs)
        self.assertEqual(out, {"reindexed": 2, "skipped": 0, "failed": 0})
        self.assertEqual(len(target), len(c.store))
        self.assertEqual({r.doc_version for r in target.iter_records()}, {1})
        self.assertEqual(sorted(r.chunk_id for r in target.iter_records()), sorted(r.chunk_id for r in c.store.iter_records()))

    def test_keep_uploads_false_removes_blob(self):
        import os

        app, c = make_app(make_settings(ingest={"keep_uploads": False}))
        ingest_md(app, TRAVEL_MD, "travel.md")
        self.assertEqual(os.listdir(os.path.join(c.settings.ingest.upload_dir, "t1")), [])

    def test_new_version_replaces_old_blob(self):
        import os

        app, c = make_app()
        ingest_md(app, TRAVEL_MD, "travel.md")
        ingest_md(app, TRAVEL_MD + "\n补充。", "travel.md")
        self.assertEqual(len(os.listdir(os.path.join(c.settings.ingest.upload_dir, "t1"))), 1)


if __name__ == "__main__":
    unittest.main()
