import unittest

from rag_engine.config import EmbeddingConfig, LLMConfig, RerankConfig
from rag_engine.embedding.base import build_embedder
from rag_engine.embedding.hash_embedder import HashEmbedder
from rag_engine.embedding.openai_compat import OpenAICompatEmbedder
from rag_engine.errors import ConfigError, UpstreamError
from rag_engine.llm.client import ChatClient
from rag_engine.rerank.base import HTTPReranker, LexicalReranker, build_reranker

from .helpers import FakeServer


class EmbeddingTests(unittest.TestCase):
    def test_hash_embedder_deterministic_normalized(self):
        e = HashEmbedder(64)
        a, b = e.embed_query("出差住宿"), e.embed_query("出差住宿")
        self.assertTrue((a == b).all())
        self.assertAlmostEqual(float((a * a).sum()), 1.0, places=5)
        self.assertGreater(float(a @ e.embed_query("住宿标准")), float(a @ e.embed_query("apple pie recipe")))
        self.assertEqual(e.embed_documents([]).shape, (0, 64))
        self.assertNotEqual(HashEmbedder(64).fingerprint, HashEmbedder(128).fingerprint)

    def test_openai_compat_batches_order_prefix_and_probe(self):
        def emb(payload):
            data = [{"index": i, "embedding": [float(len(t)), 1.0, 0.0]} for i, t in enumerate(payload["input"])]
            return 200, {"data": list(reversed(data))}  # 故意乱序，客户端须按 index 还原

        with FakeServer({"/v1/embeddings": emb}) as srv:
            cfg = EmbeddingConfig(provider="openai", base_url=srv.url + "/v1", model="m", api_key="k", dim=0, batch_size=2, doc_prefix="passage: ", query_prefix="query: ", normalize=False)
            e = build_embedder(cfg)
            self.assertEqual(e.dim, 3)  # 自动探测维度
            out = e.embed_documents(["a", "bb", "ccc"])
            self.assertEqual(out.shape, (3, 3))
            self.assertEqual(out[:, 0].tolist(), [len("passage: " + t) for t in ("a", "bb", "ccc")])
            self.assertEqual(e.embed_query("xy")[0], len("query: xy"))
            sent = [r for r in srv.requests if r[1]["input"] != ["dimension probe"]]
            self.assertEqual([len(r[1]["input"]) for r in sent], [2, 1, 1])  # 批大小 2
            self.assertEqual(sent[0][2].get("Authorization"), "Bearer k")

    def test_openai_compat_retries_then_succeeds_and_dim_mismatch(self):
        state = {"n": 0}

        def flaky(payload):
            state["n"] += 1
            if state["n"] < 3:
                return 503, {"error": "busy"}
            return 200, {"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(payload["input"]))]}

        with FakeServer({"/embeddings": flaky}) as srv:
            e = OpenAICompatEmbedder(EmbeddingConfig(provider="openai", base_url=srv.url, model="m", dim=2, max_retries=3))
            self.assertEqual(e.embed_query("x").shape, (2,))
            self.assertEqual(state["n"], 3)
        with FakeServer({"/embeddings": lambda p: (200, {"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]})}) as srv:
            e = OpenAICompatEmbedder(EmbeddingConfig(provider="openai", base_url=srv.url, model="m", dim=2, max_retries=0))
            with self.assertRaises(UpstreamError):
                e.embed_query("x")

    def test_non_retryable_and_bad_payload(self):
        with FakeServer({"/embeddings": lambda p: (400, {"error": "bad"})}) as srv:
            e = OpenAICompatEmbedder(EmbeddingConfig(provider="openai", base_url=srv.url, model="m", dim=2, max_retries=3))
            with self.assertRaises(UpstreamError):
                e.embed_query("x")
            self.assertEqual(len(srv.requests), 1)  # 4xx 不重试
        with FakeServer({"/embeddings": lambda p: (200, {"unexpected": 1})}) as srv:
            e = OpenAICompatEmbedder(EmbeddingConfig(provider="openai", base_url=srv.url, model="m", dim=2, max_retries=0))
            with self.assertRaises(UpstreamError):
                e.embed_query("x")

    def test_config_errors(self):
        with self.assertRaises(ConfigError):
            build_embedder(EmbeddingConfig(provider="openai"))
        with self.assertRaises(ConfigError):
            build_embedder(EmbeddingConfig(provider="nope"))
        with self.assertRaises(UpstreamError):  # 连接失败
            OpenAICompatEmbedder(EmbeddingConfig(provider="openai", base_url="http://127.0.0.1:1", model="m", dim=2, max_retries=0, timeout_s=0.5)).embed_query("x")


class RerankTests(unittest.TestCase):
    def test_lexical(self):
        s = LexicalReranker().score("出差住宿标准", ["出差住宿标准每晚600元", "年会安排"])
        self.assertGreater(s[0], s[1])

    def test_tei_format_batches_and_order(self):
        def tei(p):
            return 200, [{"index": i, "score": float(len(t))} for i, t in reversed(list(enumerate(p["texts"])))]

        with FakeServer({"/rerank": tei}) as srv:
            r = HTTPReranker(RerankConfig(provider="http", url=srv.url + "/rerank", format="tei", batch_size=2))
            self.assertEqual(r.score("q", ["a", "bb", "ccc", "dddd", "eeeee"]), [1.0, 2.0, 3.0, 4.0, 5.0])
            self.assertEqual([len(x[1]["texts"]) for x in srv.requests], [2, 2, 1])

    def test_cohere_format(self):
        def cohere(p):
            self.assertEqual(p["model"], "rr")
            self.assertEqual(p["top_n"], len(p["documents"]))
            return 200, {"results": [{"index": i, "relevance_score": 0.1 * (i + 1)} for i in range(len(p["documents"]))]}

        with FakeServer({"/v1/rerank": cohere}) as srv:
            r = HTTPReranker(RerankConfig(provider="http", url=srv.url + "/v1/rerank", format="cohere", model="rr", api_key="k", batch_size=0))
            self.assertEqual([round(x, 2) for x in r.score("q", ["a", "b", "c"])], [0.1, 0.2, 0.3])

    def test_bad_response_and_factory(self):
        with FakeServer({"/rerank": lambda p: (200, [{"index": 0, "score": 1.0}])}) as srv:
            r = HTTPReranker(RerankConfig(provider="http", url=srv.url + "/rerank", max_retries=0))
            with self.assertRaises(UpstreamError):
                r.score("q", ["a", "b"])
        self.assertIsNone(build_reranker(RerankConfig(provider="none")))
        with self.assertRaises(ConfigError):
            build_reranker(RerankConfig(provider="http"))


class LLMTests(unittest.TestCase):
    def test_chat(self):
        def chat(p):
            self.assertEqual(p["model"], "m")
            return 200, {"choices": [{"message": {"content": "你好 [1]"}}]}

        with FakeServer({"/v1/chat/completions": chat}) as srv:
            c = ChatClient(LLMConfig(base_url=srv.url + "/v1", model="m", api_key="k"))
            self.assertEqual(c.chat([{"role": "user", "content": "hi"}]), "你好 [1]")
        with FakeServer({"/chat/completions": lambda p: (200, {"nope": 1})}) as srv:
            with self.assertRaises(UpstreamError):
                ChatClient(LLMConfig(base_url=srv.url, model="m")).chat([])
        with self.assertRaises(ConfigError):
            ChatClient(LLMConfig())


if __name__ == "__main__":
    unittest.main()
