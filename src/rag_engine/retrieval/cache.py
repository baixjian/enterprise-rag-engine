"""检索缓存：memory（单进程）/ redis（多副本）。

缓存键包含：租户、调用者权限指纹（ACL fingerprint）、知识库 epoch、模型版本、查询与参数。
任何入库/删除/ACL 变更都会递增该租户的 epoch，使旧缓存立即失效，且不同权限的用户永不共享缓存。
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any

from ..config import RedisConfig, RetrievalConfig
from ..errors import ConfigError


class CacheBackend(ABC):
    @abstractmethod
    def get(self, key: str) -> str | None: ...

    @abstractmethod
    def set(self, key: str, value: str, ttl_s: int) -> None: ...

    @abstractmethod
    def get_epoch(self, tenant_id: str) -> int: ...

    @abstractmethod
    def bump_epoch(self, tenant_id: str) -> int: ...


class MemoryCache(CacheBackend):
    def __init__(self, max_items: int = 2000):
        self.max_items = max_items
        self._d: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._epoch: dict[str, int] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            item = self._d.get(key)
            if item is None:
                return None
            exp, val = item
            if exp < time.time():
                del self._d[key]
                return None
            self._d.move_to_end(key)
            return val

    def set(self, key: str, value: str, ttl_s: int) -> None:
        with self._lock:
            self._d[key] = (time.time() + ttl_s, value)
            self._d.move_to_end(key)
            while len(self._d) > self.max_items:
                self._d.popitem(last=False)

    def get_epoch(self, tenant_id: str) -> int:
        return self._epoch.get(tenant_id, 0)

    def bump_epoch(self, tenant_id: str) -> int:
        with self._lock:
            self._epoch[tenant_id] = self._epoch.get(tenant_id, 0) + 1
            return self._epoch[tenant_id]


class RedisCache(CacheBackend):
    def __init__(self, cfg: RedisConfig, client: Any | None = None, prefix: str = "rag"):
        if client is None:
            try:
                import redis
            except ImportError as exc:  # pragma: no cover
                raise ConfigError("需要安装 redis: pip install 'rag-engine[redis]'") from exc
            client = redis.Redis.from_url(cfg.url, decode_responses=True, socket_timeout=1.0, socket_connect_timeout=1.0)
        self.r = client
        self.prefix = prefix

    def get(self, key: str) -> str | None:
        return self.r.get(f"{self.prefix}:cache:{key}")

    def set(self, key: str, value: str, ttl_s: int) -> None:
        self.r.setex(f"{self.prefix}:cache:{key}", ttl_s, value)

    def get_epoch(self, tenant_id: str) -> int:
        v = self.r.get(f"{self.prefix}:epoch:{tenant_id}")
        return int(v) if v else 0

    def bump_epoch(self, tenant_id: str) -> int:
        return int(self.r.incr(f"{self.prefix}:epoch:{tenant_id}"))


def build_cache(cfg: RetrievalConfig, redis_cfg: RedisConfig) -> CacheBackend:
    if cfg.cache_backend == "redis":
        return RedisCache(redis_cfg)
    return MemoryCache(cfg.cache_max_items)


def make_key(parts: dict[str, Any]) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
