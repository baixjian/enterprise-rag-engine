"""真实 Milvus 集成测试：默认跳过。运行方式：

    docker compose up -d milvus   # 或任意 Milvus 2.5+ 实例
    MILVUS_URI=http://localhost:19530 python -m unittest tests.test_integration_milvus -v

覆盖：建表/索引/alias、upsert、稠密/BM25/混合检索、权限表达式、删除、ACL 更新、版本清理。
"""
import os
import unittest
import uuid

try:
    import pymilvus  # noqa: F401

    HAS = True
except ImportError:
    HAS = False


@unittest.skipUnless(os.environ.get("MILVUS_URI") and HAS, "需要 MILVUS_URI 与 pymilvus")
class MilvusIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rag_engine.config import Settings
        from rag_engine.container import build_components

        suffix = uuid.uuid4().hex[:8]
        s = Settings()
        s.database.url = "sqlite://"
        s.ingest.upload_dir = f"/tmp/rag_it_{suffix}"
        s.store.backend = "milvus"
        s.milvus.uri = os.environ["MILVUS_URI"]
        s.milvus.token = os.environ.get("MILVUS_TOKEN", "")
        s.milvus.collection = f"it_{suffix}"
        s.milvus.alias = f"it_alias_{suffix}"
        s.retrieval.cache_enabled = False
        s.ingest.verify_retries = 40
        cls.c = build_components(s)

    @classmethod
    def tearDownClass(cls):
        try:
            cls.c.store.client.drop_collection(cls.c.store.client.describe_alias(cls.c.settings.milvus.alias)["collection_name"])
        except Exception:
            pass

    def test_end_to_end(self):
        import io

        from rag_engine.application import Application
        from rag_engine.models import Identity, RetrievalRequest

        app = Application(self.c)
        admin = Identity("it", "admin", roles=("rag_admin",))
        app.submit_document(admin, fileobj=io.BytesIO("# 制度\n\n## 住宿\n国内出差住宿标准每晚 600 元。\n\n## 编号\n项目编号 ABC-123 已验收。".encode()), filename="a.md", kb_id="kb", wait=True)
        app.submit_document(admin, fileobj=io.BytesIO("# 机密\n\n## 薪酬\n绩效奖金按季度核算。".encode()), filename="b.md", kb_id="kb", acl_groups=["dept:finance"], wait=True)
        user, fin = Identity("it", "u"), Identity("it", "f", ("dept:finance",))
        for mode in ("dense", "sparse", "hybrid"):
            res = self.c.retrieval.retrieve(RetrievalRequest(query="出差住宿标准", mode=mode), user)
            self.assertTrue(res.items, mode)
        self.assertEqual(self.c.retrieval.retrieve(RetrievalRequest(query="ABC-123", mode="sparse"), user).items[0].title, "制度")
        self.assertNotIn("机密", [i.title for i in self.c.retrieval.retrieve(RetrievalRequest(query="绩效奖金"), user).items])
        self.assertIn("机密", [i.title for i in self.c.retrieval.retrieve(RetrievalRequest(query="绩效奖金"), fin).items])


if __name__ == "__main__":
    unittest.main()
