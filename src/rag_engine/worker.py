"""入库 Worker：消费 Redis 队列，执行解析/切分/向量化/写入。可水平扩展。"""
from __future__ import annotations

import logging
import os
import signal
import socket
import threading
import time

from .application import Application
from .config import Settings
from .container import build_components
from .errors import ConfigError
from .queueing.queue import RedisQueue

log = logging.getLogger("rag.worker")


def run_worker(settings: Settings, stop: threading.Event | None = None, *, components=None) -> None:
    if settings.ingest.queue_backend != "redis":
        raise ConfigError("Worker 需要 ingest.queue_backend=redis（inline 模式由 API 进程内执行）")
    stop = stop or threading.Event()
    worker_id = f"{socket.gethostname()}-{os.getpid()}"
    comps = components or build_components(settings, worker_id=worker_id, wait_for_deps=True)
    app = Application(comps)
    queue = comps.queue
    assert isinstance(queue, RedisQueue)
    recovered = queue.recover()
    if recovered:
        log.warning("recovered %d unfinished jobs", recovered)
    log.info("worker started", extra={"worker_id": worker_id})
    while not stop.is_set():
        try:
            job_id = queue.dequeue(timeout_s=2)
        except Exception:
            log.exception("dequeue failed")
            time.sleep(2)
            continue
        if not job_id:
            continue
        out = app.process_job(job_id)
        if out.outcome == "retry":
            time.sleep(min(2 ** (out.attempts - 1), 30))
            queue.enqueue(job_id)  # 先重新入队再确认，保证不丢任务
            queue.ack(job_id)
        elif out.outcome == "failed":
            queue.dead_letter(job_id)
        else:
            queue.ack(job_id)
        log.info("job done", extra={"job_id": job_id, "outcome": out.outcome, "attempts": out.attempts})
    log.info("worker stopped")


def install_signal_handlers(stop: threading.Event) -> None:
    def handler(signum, frame):  # noqa: ARG001
        log.info("signal %s received, stopping after current job", signum)
        stop.set()

    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)
