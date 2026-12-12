"""测试辅助：配置构造、故障注入、假 HTTP 服务、假 Redis、pymilvus 桩。"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from rag_engine.application import Application
from rag_engine.config import Settings
from rag_engine.container import Components, build_components
from rag_engine.models import Identity
from rag_engine.rerank.base import Reranker
from rag_engine.vectorstore.memory import MemoryVectorStore

ADMIN = Identity("t1", "admin", roles=("rag_admin",))
ALICE = Identity("t1", "alice")
FIN = Identity("t1", "bob", ("dept:finance",))
OTHER_TENANT = Identity("t2", "mallory", ("dept:finance",), roles=("rag_admin",))

TRAVEL_MD = """# 差旅管理制度

## 住宿标准
国内出差住宿标准：一线城市每晚 600 元，其他城市每晚 400 元。

## 交通标准
国内出差优先选择高铁二等座。
"""
SALARY_MD = """# 薪酬管理办法

## 绩效奖金
绩效奖金按季度核算，目标完成率低于 80% 不发放。
"""


def make_settings(**sections) -> Settings:
    s = Settings()
    s.database.url = "sqlite://"
    s.ingest.upload_dir = tempfile.mkdtemp(prefix="rag_test_up_")
    s.ingest.verify_interval_s = 0.01
    s.retrieval.cache_enabled = True
    s.audit.enabled = False
    for name, values in sections.items():
        target = s if name == "root" else getattr(s, name)
        for k, v in values.items():
            setattr(target, k, v)
    return s


def make_app(settings: Settings | None = None, store=None) -> tuple[Application, Components]:
    c = build_components(settings or make_settings(), store=store)
    return Application(c), c


def ingest_md(app: Application, text: str, filename: str, identity: Identity = ADMIN, **kw):
    return app.submit_document(identity, fileobj=io.BytesIO(text.encode("utf-8")), filename=filename, kb_id=kw.pop("kb_id", "kb"), wait=True, **kw)


class FlakyStore(MemoryVectorStore):
    """可注入故障的内存后端。"""

    def __init__(self):
        super().__init__()
        self.fail: set[str] = set()
        self.calls: list[str] = []

    def _maybe(self, name: str) -> None:
        self.calls.append(name)
        if name in self.fail:
            raise RuntimeError(f"injected {name} failure")

    def dense_search(self, *a, **k):
        self._maybe("dense")
        return super().dense_search(*a, **k)

    def sparse_search(self, *a, **k):
        self._maybe("sparse")
        return super().sparse_search(*a, **k)

    def hybrid_search(self, *a, **k):
        self._maybe("hybrid")
        return super().hybrid_search(*a, **k)


class SlowReranker(Reranker):
    name = "slow"

    def __init__(self, delay: float = 0.5, fail: bool = False):
        self.delay, self.fail = delay, fail

    def score(self, query, docs):
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("rerank boom")
        return [1.0] * len(docs)


# ----------------------------------------------------------------------
class FakeServer:
    """本地假 HTTP 服务：routes[path] = fn(payload) -> (status, body)。"""

    def __init__(self, routes: dict[str, Callable[[dict], tuple[int, object]]]):
        self.routes = routes
        self.requests: list[tuple[str, dict, dict]] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(n) or b"{}")
                outer.requests.append((self.path, payload, dict(self.headers)))
                fn = outer.routes.get(self.path)
                status, body = fn(payload) if fn else (404, {"error": "nf"})
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):  # 静音
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


class FakeRedis:
    """只实现本项目用到的 Redis 命令子集（语义与 redis-py decode_responses=True 一致）。"""

    def __init__(self):
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.ttl: dict[str, int] = {}

    def ping(self):
        return True

    def get(self, k):
        return self.kv.get(k)

    def set(self, k, v):
        self.kv[k] = v

    def setex(self, k, ttl, v):
        self.kv[k] = v
        self.ttl[k] = ttl

    def incr(self, k):
        self.kv[k] = str(int(self.kv.get(k, "0")) + 1)
        return int(self.kv[k])

    def lpush(self, k, *vals):
        for v in vals:
            self.lists.setdefault(k, []).insert(0, v)
        return len(self.lists[k])

    def llen(self, k):
        return len(self.lists.get(k, []))

    def lrem(self, k, count, v):
        lst = self.lists.get(k, [])
        if v in lst:
            lst.remove(v)
            return 1
        return 0

    def _pop(self, k, side):
        lst = self.lists.get(k, [])
        if not lst:
            return None
        return lst.pop(-1 if side == "RIGHT" else 0)

    def _push(self, k, side, v):
        lst = self.lists.setdefault(k, [])
        lst.append(v) if side == "RIGHT" else lst.insert(0, v)

    def lmove(self, src, dst, srcside="LEFT", destside="RIGHT"):
        v = self._pop(src, srcside)
        if v is not None:
            self._push(dst, destside, v)
        return v

    def blmove(self, src, dst, timeout, srcside="LEFT", destside="RIGHT"):
        return self.lmove(src, dst, srcside, destside)


# ----------------------------------------------------------------------
class _Rec:
    def __init__(self, kind):
        self.kind = kind
        self.items: list = []


class FakeSchema:
    def __init__(self):
        self.fields, self.functions = [], []

    def add_field(self, name, dtype, **kw):
        self.fields.append((name, dtype, kw))

    def add_function(self, fn):
        self.functions.append(fn)


class FakeIndexParams:
    def __init__(self):
        self.indexes = []

    def add_index(self, **kw):
        self.indexes.append(kw)


class FakeMilvusClient:
    """记录调用参数的假 MilvusClient，并内置一份极简存储用于 upsert/query/delete 往返。"""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.collections: dict[str, dict] = {}
        self.aliases: dict[str, str] = {}
        self.rows: dict[str, dict] = {}
        self.fail_create_with_scalar = False
        self.search_result: list = [[]]

    def _rec(self, _call, **kw):
        self.calls.append((_call, kw))

    def create_schema(self, **kw):
        self._rec("create_schema", **kw)
        return FakeSchema()

    def prepare_index_params(self):
        return FakeIndexParams()

    def has_collection(self, name, **kw):
        return name in self.collections

    def create_collection(self, collection_name, schema=None, index_params=None, **kw):
        self._rec("create_collection", collection_name=collection_name, schema=schema, index_params=index_params, **kw)
        if self.fail_create_with_scalar and any(i["index_type"] == "INVERTED" for i in index_params.indexes):
            raise RuntimeError("scalar index unsupported")
        dim = next(kw2["dim"] for n, _, kw2 in schema.fields if n == "dense_vector")
        self.collections[collection_name] = {"dim": dim}

    def drop_collection(self, name):
        self._rec("drop_collection", name=name)
        self.collections.pop(name, None)

    def describe_collection(self, name):
        dim = self.collections[self.aliases.get(name, name)]["dim"]
        return {"fields": [{"name": "dense_vector", "params": {"dim": dim}}]}

    def describe_alias(self, alias):
        if alias not in self.aliases:
            raise RuntimeError("alias not found")
        return {"alias": alias, "collection_name": self.aliases[alias]}

    def create_alias(self, collection_name, alias):
        self._rec("create_alias", collection_name=collection_name, alias=alias)
        self.aliases[alias] = collection_name

    def alter_alias(self, collection_name, alias):
        self._rec("alter_alias", collection_name=collection_name, alias=alias)
        self.aliases[alias] = collection_name

    def load_collection(self, name, **kw):
        self._rec("load_collection", name=name)

    def upsert(self, collection_name, data, **kw):
        self._rec("upsert", collection_name=collection_name, n=len(data))
        for r in data:
            self.rows[r["chunk_id"]] = dict(r)

    def delete(self, collection_name, filter=None, **kw):
        self._rec("delete", collection_name=collection_name, filter=filter)
        self.rows.clear() if "doc_id" not in (filter or "") else None

    def query(self, collection_name, filter=None, output_fields=None, limit=None, offset=0, **kw):
        self._rec("query", collection_name=collection_name, filter=filter, output_fields=output_fields, limit=limit, offset=offset)
        if output_fields == ["count(*)"]:
            return [{"count(*)": len(self.rows)}]
        rows = list(self.rows.values())[offset : offset + (limit or 1000)]
        return [{k: v for k, v in r.items() if k in (output_fields or r)} for r in rows]

    def search(self, **kw):
        self._rec("search", **kw)
        return self.search_result

    def hybrid_search(self, **kw):
        self._rec("hybrid_search", **kw)
        return self.search_result

    def close(self):
        pass


def install_pymilvus_stub() -> types.ModuleType:
    """向 sys.modules 注入最小 pymilvus 桩（真实环境请用真实 pymilvus 做集成验证）。"""

    class DataType:
        VARCHAR, INT64, INT32, ARRAY, FLOAT_VECTOR, SPARSE_FLOAT_VECTOR = ("VARCHAR", "INT64", "INT32", "ARRAY", "FLOAT_VECTOR", "SPARSE_FLOAT_VECTOR")

    class FunctionType:
        BM25 = "BM25"

    class Function:
        def __init__(self, **kw):
            self.kw = kw

    class AnnSearchRequest:
        def __init__(self, data, anns_field, param, limit, expr=None):
            self.data, self.anns_field, self.param, self.limit, self.expr = data, anns_field, param, limit, expr

    class RRFRanker:
        def __init__(self, k=60):
            self.k = k

    class WeightedRanker:
        def __init__(self, *w):
            self.weights = w

    m = types.ModuleType("pymilvus")
    m.DataType, m.FunctionType, m.Function = DataType, FunctionType, Function
    m.AnnSearchRequest, m.RRFRanker, m.WeightedRanker = AnnSearchRequest, RRFRanker, WeightedRanker
    m.MilvusClient = FakeMilvusClient
    sys.modules["pymilvus"] = m
    return m


def uninstall_pymilvus_stub() -> None:
    sys.modules.pop("pymilvus", None)
