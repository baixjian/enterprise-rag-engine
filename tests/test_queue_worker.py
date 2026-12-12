import io
import threading
import time
import unittest

from rag_engine.application import Application
from rag_engine.config import RedisConfig
from rag_engine.container import build_components
from rag_engine.queueing.queue import InlineQueue, RedisQueue
from rag_engine.retrieval.cache import RedisCache, make_key
from rag_engine.worker import run_worker

from .helpers import ADMIN, ALICE, TRAVEL_MD, FakeRedis, make_settings


class RedisCacheTests(unittest.TestCase):
    def test_get_set_epoch(self):
        r = FakeRedis()
        c = RedisCache(RedisConfig(), client=r)
        self.assertIsNone(c.get("k"))
        c.set("k", "v", 30)
        self.assertEqual(c.get("k"), "v")
        self.assertEqual(r.ttl["rag:cache:k"], 30)
        self.assertEqual(c.get_epoch("t"), 0)
        self.assertEqual(c.bump_epoch("t"), 1)
        self.assertEqual(c.get_epoch("t"), 1)

    def test_make_key_stable_and_sensitive(self):
        self.assertEqual(make_key({"a": 1, "b": 2}), make_key({"b": 2, "a": 1}))
        self.assertNotEqual(make_key({"a": 1}), make_key({"a": 2}))


class RedisQueueTests(unittest.TestCase):
    def setUp(self):
        self.r = FakeRedis()
        self.s = make_settings()  # 先用 inline 队列装配（避免连接真实 Redis），测试内再换成 FakeRedis 队列
        self.q = RedisQueue(self.s.ingest, RedisConfig(), client=self.r, worker_id="w1")

    def test_fifo_ack_and_recover(self):
        self.q.enqueue("j1")
        self.q.enqueue("j2")
        self.assertEqual(self.q.dequeue(), "j1")  # 先进先出
        self.assertEqual(self.r.llen(self.q.processing), 1)
        self.q.ack("j1")
        self.assertEqual(self.r.llen(self.q.processing), 0)
        self.assertEqual(self.q.dequeue(), "j2")  # 模拟 worker 在处理 j2 时崩溃
        self.assertEqual(self.q.recover(), 1)
        self.assertEqual(self.q.dequeue(), "j2")  # 重启后重新拿到
        self.q.dead_letter("j2")
        self.assertEqual(self.r.llen(self.q.dead), 1)
        self.assertEqual(self.r.llen(self.q.processing), 0)
        self.assertIsNone(self.q.dequeue())
        self.assertTrue(self.q.ping())

    def test_worker_end_to_end_with_retry_and_dead_letter(self):
        import rag_engine.worker as worker_mod

        comps = build_components(self.s)
        comps.queue = RedisQueue(self.s.ingest, RedisConfig(), client=self.r, worker_id="w1")
        app = Application(comps)
        ok = app.submit_document(ADMIN, fileobj=io.BytesIO(TRAVEL_MD.encode()), filename="travel.md", kb_id="kb")
        bad = app.submit_document(ADMIN, fileobj=io.BytesIO(b"x"), filename="bad.exe", kb_id="kb")
        self.assertEqual(ok["status"], "queued")
        # 第一次向量化失败（可重试）→ 重新入队 → 第二次成功
        calls = {"n": 0}
        orig = comps.embedder.embed_documents

        def flaky(texts):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("temporary")
            return orig(texts)

        comps.embedder.embed_documents = flaky
        real_sleep = worker_mod.time.sleep
        worker_mod.time.sleep = lambda s: real_sleep(0.001)  # 缩短退避等待（结束后恢复，避免污染其他测试）
        self.addCleanup(setattr, worker_mod.time, "sleep", real_sleep)
        self.s.ingest.queue_backend = "redis"
        stop = threading.Event()
        t = threading.Thread(target=run_worker, args=(self.s, stop), kwargs={"components": comps}, daemon=True)
        t.start()
        deadline = time.time() + 10
        while time.time() < deadline:
            jobs = [comps.meta.get_job(ok["job_id"]), comps.meta.get_job(bad["job_id"])]
            if all(j["status"] in {"succeeded", "failed"} for j in jobs):
                break
            time.sleep(0.05)
        stop.set()
        t.join(timeout=5)
        j_ok, j_bad = comps.meta.get_job(ok["job_id"]), comps.meta.get_job(bad["job_id"])
        self.assertEqual((j_ok["status"], j_ok["attempts"]), ("succeeded", 2))
        self.assertEqual((j_bad["status"], j_bad["attempts"]), ("failed", 1))
        self.assertEqual(self.r.llen(self.q.dead), 1)  # 失败任务进入死信队列
        self.assertEqual(self.r.llen(self.q.processing), 0)
        from rag_engine.models import RetrievalRequest

        self.assertTrue(comps.retrieval.retrieve(RetrievalRequest(query="住宿标准"), ALICE).items)

    def test_redelivered_finished_job_is_skipped(self):
        comps = build_components(self.s)
        app = Application(comps)
        r = app.submit_document(ADMIN, fileobj=io.BytesIO(TRAVEL_MD.encode()), filename="t.md", kb_id="kb", wait=True)
        out = app.process_job(r["job_id"])
        self.assertEqual(out.outcome, "skipped")  # at-least-once 重复投递不会重复入库


class InlineQueueTests(unittest.TestCase):
    def test_async_submission_runs_in_background(self):
        app = Application(build_components(make_settings()))
        res = app.submit_document(ADMIN, fileobj=io.BytesIO(TRAVEL_MD.encode()), filename="t.md", kb_id="kb")
        self.assertIn(res["status"], {"queued", "running", "succeeded"})
        self.assertIsInstance(app.c.queue, InlineQueue)
        app.c.queue.drain(timeout=10)
        job = app.get_job(ADMIN, res["job_id"])
        self.assertEqual(job["status"], "succeeded")
        self.assertEqual(job["result"]["status"], "indexed")
        self.assertEqual(job["tenant_id"], "t1")
        from rag_engine.errors import NotFoundError
        from rag_engine.models import Identity

        with self.assertRaises(NotFoundError):  # 其他租户的管理员看不到该任务
            app.get_job(Identity("t2", "x", roles=("rag_admin",)), res["job_id"])


if __name__ == "__main__":
    unittest.main()
