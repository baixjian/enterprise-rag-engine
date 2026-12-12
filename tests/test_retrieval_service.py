import time
import unittest

from rag_engine.errors import OverloadedError, UpstreamError, ValidationError
from rag_engine.models import Identity, RetrievalRequest

from .helpers import ADMIN, ALICE, FIN, SALARY_MD, TRAVEL_MD, FlakyStore, SlowReranker, ingest_md, make_app, make_settings


def build(store=None, **sections):
    app, c = make_app(make_settings(**sections), store=store)
    ingest_md(app, TRAVEL_MD, "travel.md")
    ingest_md(app, SALARY_MD, "salary.md", acl_groups=["dept:finance"])
    return app, c


def titles(res):
    return [i.title for i in res.items]


class RetrievalBasics(unittest.TestCase):
    def test_hybrid_returns_relevant_with_trace(self):
        app, c = build()
        res = c.retrieval.retrieve(RetrievalRequest(query="国内出差住宿标准是多少", top_k=3), ALICE)
        self.assertEqual(titles(res)[0], "差旅管理制度")
        self.assertIn("住宿", res.items[0].title_path)
        for stage in ("query_processing", "embedding", "recall", "authz_recheck", "rerank", "context_build"):
            self.assertIn(stage, res.trace["stages_ms"])
        self.assertEqual(res.trace["mode"], "hybrid")
        self.assertEqual(res.degraded, [])
        self.assertIsNotNone(res.items[0].rerank_score)

    def test_acl_isolation_end_to_end(self):
        app, c = build()
        q = RetrievalRequest(query="绩效奖金如何核算", top_k=5)
        self.assertNotIn("薪酬管理办法", titles(c.retrieval.retrieve(q, ALICE)))
        self.assertIn("薪酬管理办法", titles(c.retrieval.retrieve(q, FIN)))
        other = Identity("t9", "x", ("dept:finance",))
        self.assertEqual(c.retrieval.retrieve(q, other).items, [])  # 其他租户什么都看不到

    def test_kb_filter(self):
        app, c = make_app()
        ingest_md(app, TRAVEL_MD, "travel.md", kb_id="kb_a")
        ingest_md(app, "# 报销\n\n## 流程\n出差住宿费凭发票报销。", "reimb.md", kb_id="kb_b")
        res = c.retrieval.retrieve(RetrievalRequest(query="住宿", kb_ids=["kb_b"]), ALICE)
        self.assertEqual({i.kb_id for i in res.items}, {"kb_b"})
        with self.assertRaises(ValidationError):
            c.retrieval.retrieve(RetrievalRequest(query="住宿", kb_ids=['x"']), ALICE)

    def test_modes_and_validation(self):
        app, c = build()
        for mode in ("dense", "sparse", "hybrid"):
            res = c.retrieval.retrieve(RetrievalRequest(query="住宿标准", mode=mode, rerank=False), ALICE)
            self.assertEqual(res.trace["mode"], mode)
            self.assertTrue(res.items, mode)
        with self.assertRaises(ValidationError):
            c.retrieval.retrieve(RetrievalRequest(query="x", mode="magic"), ALICE)
        with self.assertRaises(ValidationError):
            c.retrieval.retrieve(RetrievalRequest(query="   "), ALICE)
        with self.assertRaises(ValidationError):
            c.retrieval.retrieve(RetrievalRequest(query="x", top_k=0), ALICE)
        with self.assertRaises(ValidationError):
            c.retrieval.retrieve(RetrievalRequest(query="x", top_k=999), ALICE)

    def test_top_k_respected_and_no_results(self):
        app, c = build()
        self.assertLessEqual(len(c.retrieval.retrieve(RetrievalRequest(query="出差", top_k=1), ALICE).items), 1)
        res = c.retrieval.retrieve(RetrievalRequest(query="zzzzzz qqqqqq", mode="sparse"), ALICE)
        self.assertEqual(res.items, [])

    def test_debug_trace_contains_candidates(self):
        app, c = build()
        res = c.retrieval.retrieve(RetrievalRequest(query="住宿", debug=True), ALICE)
        self.assertTrue(res.trace["candidates"])
        out = app.retrieve(ALICE, {"query": "住宿"})
        self.assertNotIn("candidates", out["trace"])


class Degradation(unittest.TestCase):
    def test_hybrid_failure_falls_back_to_dense_then_sparse(self):
        store = FlakyStore()
        app, c = build(store)
        store.fail = {"hybrid"}
        res = c.retrieval.retrieve(RetrievalRequest(query="出差住宿标准"), ALICE)
        self.assertTrue(res.items)
        self.assertIn("recall_hybrid_failed", res.degraded)
        self.assertIn("dense", store.calls)
        store.fail = {"hybrid", "dense"}
        res = c.retrieval.retrieve(RetrievalRequest(query="出差住宿标准 加一点"), ALICE)
        self.assertTrue(res.items)
        self.assertIn("fallback_dense_failed", res.degraded)
        store.fail = {"hybrid", "dense", "sparse"}
        with self.assertRaises(UpstreamError):
            c.retrieval.retrieve(RetrievalRequest(query="出差住宿标准 再加"), ALICE)

    def test_degraded_path_still_enforces_acl(self):
        store = FlakyStore()
        app, c = build(store)
        store.fail = {"hybrid", "dense"}  # 只剩 sparse
        res = c.retrieval.retrieve(RetrievalRequest(query="绩效奖金"), ALICE)
        self.assertNotIn("薪酬管理办法", titles(res))
        self.assertIn("薪酬管理办法", titles(c.retrieval.retrieve(RetrievalRequest(query="绩效奖金"), FIN)))

    def test_embedding_failure_degrades_to_sparse(self):
        app, c = build()
        c.embedder.embed_query = lambda t: (_ for _ in ()).throw(RuntimeError("emb down"))
        res = c.retrieval.retrieve(RetrievalRequest(query="住宿标准"), ALICE)
        self.assertIn("embedding_failed", res.degraded)
        self.assertEqual(res.trace["mode"], "sparse")
        self.assertTrue(res.items)
        with self.assertRaises(UpstreamError):  # dense 模式没有降级空间
            c.retrieval.retrieve(RetrievalRequest(query="住宿标准2", mode="dense"), ALICE)

    def test_rerank_timeout_and_error_fall_back_to_fused_order(self):
        app, c = build(retrieval={"rerank_timeout_s": 0.05})
        c.retrieval.reranker = SlowReranker(delay=0.5)
        t0 = time.time()
        res = c.retrieval.retrieve(RetrievalRequest(query="住宿标准"), ALICE)
        self.assertLess(time.time() - t0, 0.4)
        self.assertIn("rerank_timeout", res.degraded)
        self.assertTrue(res.items)
        c.retrieval.reranker = SlowReranker(delay=0, fail=True)
        res = c.retrieval.retrieve(RetrievalRequest(query="住宿标准 交通"), ALICE)
        self.assertIn("rerank_failed", res.degraded)

    def test_degraded_results_not_cached(self):
        store = FlakyStore()
        app, c = build(store)
        store.fail = {"hybrid"}
        c.retrieval.retrieve(RetrievalRequest(query="住宿标准"), ALICE)
        store.fail = set()
        res = c.retrieval.retrieve(RetrievalRequest(query="住宿标准"), ALICE)
        self.assertFalse(res.cache_hit)
        self.assertEqual(res.degraded, [])

    def test_overload_rejected(self):
        app, c = build(retrieval={"max_concurrency": 1, "acquire_timeout_s": 0.05})
        c.retrieval._sem.acquire()
        with self.assertRaises(OverloadedError):
            c.retrieval.retrieve(RetrievalRequest(query="住宿"), ALICE)
        c.retrieval._sem.release()
        self.assertTrue(c.retrieval.retrieve(RetrievalRequest(query="住宿"), ALICE).items)


class AuthoritativeRecheck(unittest.TestCase):
    def test_revoked_acl_effective_immediately_even_if_index_stale(self):
        app, c = build()
        q = RetrievalRequest(query="绩效奖金如何核算")
        self.assertIn("薪酬管理办法", titles(c.retrieval.retrieve(q, FIN)))
        doc_id = next(d.doc_id for d in c.meta.all_documents() if d.title == "薪酬管理办法")
        c.store.update_acl = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("index sync down"))  # 索引未同步
        with self.assertRaises(UpstreamError):
            app.update_acl(ADMIN, doc_id, ["dept:legal"], 0)
        res = c.retrieval.retrieve(q, FIN)  # 索引里 ACL 还是旧的，但元数据库已撤销
        self.assertNotIn("薪酬管理办法", titles(res))
        self.assertGreaterEqual(res.trace["counts"].get("recheck_dropped", 0), 1)

    def test_deleted_doc_with_stale_index_not_returned(self):
        app, c = build()
        doc = next(d for d in c.meta.all_documents() if d.title == "差旅管理制度")
        c.meta.delete_document(doc.tenant_id, doc.doc_id)  # 只删元数据，模拟索引清理失败
        res = c.retrieval.retrieve(RetrievalRequest(query="住宿标准", mode="sparse"), ALICE)
        self.assertNotIn("差旅管理制度", titles(res))

    def test_old_version_chunks_filtered_during_switch_window(self):
        app, c = build()
        doc = next(d for d in c.meta.all_documents() if d.title == "差旅管理制度")
        # 模拟新版本块已写入索引但元数据库尚未切换：新块不应被返回
        import copy

        rec = copy.deepcopy(next(r for r in c.store.iter_records() if r.doc_id == doc.doc_id))
        rec.chunk_id, rec.doc_version, rec.content = "t1:ghost:2:0", 2, "住宿标准 幽灵新版本内容"
        c.store.upsert([rec])
        res = c.retrieval.retrieve(RetrievalRequest(query="幽灵新版本内容", mode="sparse"), ALICE)
        self.assertTrue(all(i.doc_version == doc.version for i in res.items))

    def test_fail_closed_when_metadata_db_down(self):
        app, c = build()
        c.meta.get_documents = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("db down"))
        with self.assertRaises(RuntimeError):
            c.retrieval.retrieve(RetrievalRequest(query="住宿标准"), ALICE)


class CacheTests(unittest.TestCase):
    def test_cache_hit_and_isolated_by_acl(self):
        app, c = build()
        q = RetrievalRequest(query="绩效奖金如何核算")
        first_fin = c.retrieval.retrieve(q, FIN)
        self.assertFalse(first_fin.cache_hit)
        self.assertTrue(c.retrieval.retrieve(q, FIN).cache_hit)
        alice = c.retrieval.retrieve(q, ALICE)  # 不同权限不得命中 FIN 的缓存
        self.assertFalse(alice.cache_hit)
        self.assertNotIn("薪酬管理办法", titles(alice))
        self.assertTrue(c.retrieval.retrieve(q, ALICE).cache_hit)

    def test_cache_invalidated_on_ingest_acl_and_delete(self):
        app, c = build()
        q = RetrievalRequest(query="住宿标准")
        c.retrieval.retrieve(q, ALICE)
        self.assertTrue(c.retrieval.retrieve(q, ALICE).cache_hit)
        ingest_md(app, "# 新\n\n## 住宿\n新增住宿补充标准。", "new.md")
        self.assertFalse(c.retrieval.retrieve(q, ALICE).cache_hit)
        c.retrieval.retrieve(q, ALICE)
        doc_id = next(d.doc_id for d in c.meta.all_documents() if d.title == "差旅管理制度")
        app.update_acl(ADMIN, doc_id, ["dept:finance"], 0)
        res = c.retrieval.retrieve(q, ALICE)
        self.assertFalse(res.cache_hit)
        self.assertNotIn("差旅管理制度", titles(res))
        c.retrieval.retrieve(q, ALICE)
        app.delete_document(ADMIN, doc_id)
        self.assertFalse(c.retrieval.retrieve(q, ALICE).cache_hit)

    def test_tenants_do_not_share_cache(self):
        app, c = build()
        q = RetrievalRequest(query="住宿标准")
        c.retrieval.retrieve(q, ALICE)
        self.assertFalse(c.retrieval.retrieve(q, Identity("t2", "alice")).cache_hit)

    def test_cache_disabled(self):
        app, c = build(retrieval={"cache_enabled": False})
        q = RetrievalRequest(query="住宿标准")
        c.retrieval.retrieve(q, ALICE)
        self.assertFalse(c.retrieval.retrieve(q, ALICE).cache_hit)

    def test_param_changes_change_cache_key(self):
        app, c = build()
        c.retrieval.retrieve(RetrievalRequest(query="住宿标准", top_k=3), ALICE)
        self.assertFalse(c.retrieval.retrieve(RetrievalRequest(query="住宿标准", top_k=4), ALICE).cache_hit)
        self.assertFalse(c.retrieval.retrieve(RetrievalRequest(query="住宿标准", top_k=3, rerank=False), ALICE).cache_hit)


class QueryProcessing(unittest.TestCase):
    def test_followup_uses_history_fallback_and_exact_skips_rewrite(self):
        app, c = build()
        qp = c.retrieval.qp
        hist = [{"role": "user", "content": "国内出差住宿标准是多少"}, {"role": "assistant", "content": "一线城市600元"}]
        pq = qp.process("那海外呢？", hist)
        self.assertTrue(pq.rewritten)
        self.assertIn("国内出差住宿标准", pq.text)
        pq2 = qp.process("ERR-4021 它是什么", hist)
        self.assertFalse(pq2.rewritten)
        self.assertTrue(pq2.exact_like)
        self.assertFalse(qp.process("今年的年假有几天", hist).rewritten)

    def test_llm_rewrite_with_fallback_on_failure(self):
        from rag_engine.retrieval.query_processor import QueryProcessor

        class Chat:
            def __init__(self, fail):
                self.fail = fail

            def chat(self, messages, **kw):
                if self.fail:
                    raise RuntimeError("llm down")
                return "海外出差住宿标准是多少"

        app, c = build()
        s = make_settings(llm={"rewrite_enabled": True})
        hist = [{"role": "user", "content": "国内出差住宿标准是多少"}]
        qp = QueryProcessor(s.retrieval, s.llm, Chat(False))
        self.assertEqual(qp.process("那海外呢？", hist).text, "海外出差住宿标准是多少")
        c.retrieval.qp = QueryProcessor(s.retrieval, s.llm, Chat(True))
        res = c.retrieval.retrieve(RetrievalRequest(query="那海外呢？", history=hist), ALICE)
        self.assertIn("query_rewrite_failed", res.degraded)
        self.assertTrue(res.trace["rewritten"])  # 回退到历史拼接


class ContextBuilderTests(unittest.TestCase):
    def test_parent_expansion_per_doc_limit_and_budget(self):
        long_md = "# 手册\n\n## 章节\n" + "\n\n".join(f"第{i}条 内容说明：" + "测试句子内容。" * 20 for i in range(30))
        app, c = make_app(make_settings(ingest={"child_tokens": 150, "child_overlap": 20, "parent_tokens": 1500}, retrieval={"max_item_tokens": 400, "per_doc_limit": 2}))
        ingest_md(app, long_md, "manual.md")
        res = c.retrieval.retrieve(RetrievalRequest(query="第7条 内容说明", top_k=5), ALICE)
        self.assertTrue(res.items)
        from rag_engine.text.tokenizer import estimate_tokens

        self.assertTrue(all(estimate_tokens(i.text) <= 400 for i in res.items))  # 父块窗口化后不超过上限
        self.assertLessEqual(len(res.items), 2)  # 单文档限额
        self.assertIn("第7条", res.items[0].text)

    def test_token_budget(self):
        app, c = make_app(make_settings(retrieval={"token_budget": 60, "per_doc_limit": 10, "parent_expansion": False}))
        for i in range(4):
            ingest_md(app, f"# 文档{i}\n\n## 住宿\n" + "住宿标准说明内容。" * 10, f"d{i}.md")
        res = c.retrieval.retrieve(RetrievalRequest(query="住宿标准说明", top_k=10, rerank=False), ALICE)
        from rag_engine.text.tokenizer import estimate_tokens

        self.assertGreaterEqual(len(res.items), 1)
        self.assertLessEqual(sum(estimate_tokens(i.text) for i in res.items), 60 + estimate_tokens(res.items[0].text))
        self.assertLess(len(res.items), 4)

    def test_conflict_detection(self):
        app, c = make_app()
        ingest_md(app, "# 制度甲\n\n## 住宿\n国内出差住宿标准：一线城市每晚 600 元，经理每晚 800 元。", "a.md")
        ingest_md(app, "# 制度乙\n\n## 住宿\n国内出差住宿标准：一线城市每晚 500 元，经理每晚 700 元。", "b.md")
        res = c.retrieval.retrieve(RetrievalRequest(query="国内出差住宿标准 一线城市"), ALICE)
        self.assertTrue(res.conflicts)
        self.assertEqual(res.conflicts[0]["type"], "numeric_mismatch")
        c.retrieval.cb.cfg.detect_conflicts = False
        res2 = c.retrieval.retrieve(RetrievalRequest(query="国内出差住宿标准 一线城市 乙"), ALICE)
        self.assertEqual(res2.conflicts, [])


if __name__ == "__main__":
    unittest.main()
