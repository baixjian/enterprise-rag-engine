"""入库任务队列：inline（进程内线程池，开发）/ redis（可靠队列，生产）。

Redis 实现使用 LPUSH + BLMOVE(RIGHT→LEFT) 到「处理中」列表，处理完成后 LREM 确认；
Worker 重启时会把自己遗留在「处理中」列表里的任务放回队列（at-least-once，入库流程是幂等的）。
"""
from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

from ..config import IngestConfig, RedisConfig
from ..errors import ConfigError

log = logging.getLogger("rag.queue")


class JobQueue(ABC):
    @abstractmethod
    def enqueue(self, job_id: str) -> None: ...

    def ping(self) -> bool:
        return True


class InlineQueue(JobQueue):
    """进程内异步执行（线程池）。仅适合单进程开发；生产请用 RedisQueue + 独立 Worker。"""

    def __init__(self, workers: int = 2):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ingest")
        self._processor: Callable[[str], None] | None = None
        self._futures: list[Future] = []
        self._lock = threading.Lock()

    def bind(self, processor: Callable[[str], None]) -> None:
        self._processor = processor

    def enqueue(self, job_id: str) -> None:
        if self._processor is None:
            raise ConfigError("InlineQueue 未绑定处理函数")
        fut = self._pool.submit(self._processor, job_id)
        with self._lock:
            self._futures = [f for f in self._futures if not f.done()] + [fut]

    def drain(self, timeout: float | None = None) -> None:
        with self._lock:
            futs = list(self._futures)
        for f in futs:
            f.result(timeout=timeout)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)


class RedisQueue(JobQueue):
    def __init__(self, ingest_cfg: IngestConfig, redis_cfg: RedisConfig, client: Any | None = None, worker_id: str = "w0"):
        if client is None:
            try:
                import redis
            except ImportError as exc:  # pragma: no cover
                raise ConfigError("需要安装 redis: pip install 'rag-engine[redis]'") from exc
            client = redis.Redis.from_url(redis_cfg.url, decode_responses=True, socket_connect_timeout=2.0)
        self.r = client
        self.queue = ingest_cfg.queue_name
        self.processing = f"{ingest_cfg.queue_name}:processing:{worker_id}"
        self.dead = f"{ingest_cfg.queue_name}:dead"

    def enqueue(self, job_id: str) -> None:
        self.r.lpush(self.queue, job_id)

    def dequeue(self, timeout_s: int = 5) -> str | None:
        return self.r.blmove(self.queue, self.processing, timeout_s, "RIGHT", "LEFT")

    def ack(self, job_id: str) -> None:
        self.r.lrem(self.processing, 1, job_id)

    def dead_letter(self, job_id: str) -> None:
        self.r.lpush(self.dead, job_id)
        self.r.lrem(self.processing, 1, job_id)

    def recover(self) -> int:
        """把本 Worker 上次异常退出时遗留的任务放回队列。"""
        n = 0
        while True:
            job_id = self.r.lmove(self.processing, self.queue, "RIGHT", "RIGHT")
            if not job_id:
                break
            n += 1
        return n

    def ping(self) -> bool:
        try:
            return bool(self.r.ping())
        except Exception:
            return False


def build_queue(ingest_cfg: IngestConfig, redis_cfg: RedisConfig, worker_id: str = "api") -> JobQueue:
    if ingest_cfg.queue_backend == "redis":
        return RedisQueue(ingest_cfg, redis_cfg, worker_id=worker_id)
    return InlineQueue(ingest_cfg.inline_workers)
