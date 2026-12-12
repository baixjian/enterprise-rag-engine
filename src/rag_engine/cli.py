"""命令行工具 rag-cli：服务启动、初始化、入库、检索、评测、对账、蓝绿重建索引、演示。"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

from . import __version__
from .config import Settings, load_settings
from .container import build_components
from .errors import RagError
from .ingestion.parsers import supported_extensions
from .ingestion.pipeline import IngestParams
from .models import Identity, RetrievalRequest
from .observability.logging import setup_logging

SAMPLE_DIR = Path(__file__).parent / "sample_data"


def _csv(v: str | None) -> list[str]:
    return [x.strip() for x in (v or "").split(",") if x.strip()]


def _identity(a) -> Identity:
    return Identity(a.tenant, a.user, tuple(_csv(getattr(a, "groups", ""))), int(getattr(a, "clearance", 0)), tuple(_csv(getattr(a, "roles", ""))))


def _settings(a) -> Settings:
    s = load_settings(getattr(a, "config", None))
    setup_logging(s.log_level, s.log_json)
    return s


# ----------------------------------------------------------------------
def cmd_serve(a) -> int:
    import uvicorn

    s = _settings(a)
    s.validate()
    uvicorn.run("rag_engine.api.app:create_app", factory=True, host=a.host, port=a.port, workers=a.workers, log_config=None, access_log=False)
    return 0


def cmd_worker(a) -> int:
    from .worker import install_signal_handlers, run_worker

    s = _settings(a)
    stop = threading.Event()
    install_signal_handlers(stop)
    run_worker(s, stop)
    return 0


def cmd_init(a) -> int:
    s = _settings(a)
    s.store.auto_create = True
    c = build_components(s, wait_for_deps=True)
    print(json.dumps({"store": c.store.name, "embedding_dim": c.embedder.dim, "embedding_model": c.embedder.model_id, "database": c.meta.db.dialect, "status": "ready"}, ensure_ascii=False))
    c.close()
    return 0


def _iter_files(paths: list[str]):
    exts = set(supported_extensions())
    for p in paths:
        path = Path(p)
        if path.is_dir():
            for f in sorted(path.rglob("*")):
                if f.is_file() and f.suffix.lower() in exts:
                    yield f
        elif path.is_file():
            yield path
        else:
            print(f"跳过不存在的路径: {p}", file=sys.stderr)


def cmd_ingest(a) -> int:
    s = _settings(a)
    c = build_components(s, wait_for_deps=True)
    failed = 0
    for f in _iter_files(a.paths):
        params = IngestParams(
            tenant_id=a.tenant, kb_id=a.kb, filename=f.name, doc_type=a.doc_type or "", acl_groups=_csv(a.acl), access_level=a.access_level,
            dept_id=a.dept or "", category=a.category or "", source=f.name,
        )  # fmt: skip
        try:
            r = c.pipeline.ingest_bytes(f.read_bytes(), params)
            print(f"{r.status:<12} {f}  doc_id={r.doc_id} v{r.version} chunks={r.chunk_count} {r.took_ms}ms")
        except RagError as exc:
            failed += 1
            print(f"FAILED       {f}  {exc.code}: {exc.message}", file=sys.stderr)
    c.close()
    return 1 if failed else 0


def cmd_search(a) -> int:
    s = _settings(a)
    c = build_components(s, wait_for_deps=True)
    req = RetrievalRequest(query=a.query, kb_ids=_csv(a.kb) or None, top_k=a.top_k, mode=a.mode, rerank=None if a.rerank is None else a.rerank == "on", debug=a.debug)
    res = c.retrieval.retrieve(req, _identity(a))
    if a.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_result(res)
    c.close()
    return 0


def _print_result(res) -> None:
    print(f"query: {res.query}   degraded={res.degraded or '-'}   cache_hit={res.cache_hit}")
    print("stages(ms):", res.trace.get("stages_ms"))
    for it in res.items:
        rr = f" rerank={it.rerank_score:.3f}" if it.rerank_score is not None else ""
        print(f"\n[{it.rank}] {it.title}  ({it.title_path})  score={it.score:.4f}{rr}  doc={it.doc_id} v{it.doc_version}")
        text = it.text.replace("\n", " ")
        print("    " + (text[:200] + "…" if len(text) > 200 else text))
    if res.conflicts:
        print("\n⚠ 可能的冲突:", json.dumps(res.conflicts, ensure_ascii=False))
    if not res.items:
        print("\n（无结果）")


def cmd_delete(a) -> int:
    s = _settings(a)
    c = build_components(s, wait_for_deps=True)
    ok = c.pipeline.delete_document(a.tenant, a.doc_id)
    print("deleted" if ok else "not found")
    c.close()
    return 0 if ok else 1


def cmd_reconcile(a) -> int:
    s = _settings(a)
    c = build_components(s, wait_for_deps=True)
    print(json.dumps(c.pipeline.reconcile_acl(a.tenant, full=a.full), ensure_ascii=False))
    c.close()
    return 0


def cmd_reindex(a) -> int:
    """换 Embedding 模型：用新模型（通过环境变量/配置指定）把原文重新向量化到新 collection，可选切换 alias。"""
    from dataclasses import replace

    from .embedding.base import build_embedder
    from .ingestion.pipeline import IngestionPipeline
    from .metadata import Database, MetadataStore
    from .storage.blobs import LocalBlobStore
    from .vectorstore.milvus_store import MilvusVectorStore

    s = _settings(a)
    s.validate()
    if s.store.backend != "milvus":
        print("reindex 仅适用于 milvus 后端", file=sys.stderr)
        return 2
    embedder = build_embedder(s.embedding)
    meta = MetadataStore(Database(s.database.url))
    meta.init_schema()
    target_cfg = replace(s.milvus, collection=a.collection, alias="")
    target = MilvusVectorStore(target_cfg)
    target.ensure_ready(embedder.dim, create=True)
    pipe = IngestionPipeline(s.ingest, embedder, target, meta)
    out = pipe.reindex_into(target, LocalBlobStore(s.ingest.upload_dir), a.tenant, progress=lambda d, k, f: print(f"\r进度 done={d} skipped={k} failed={f}", end=""))
    print("\n" + json.dumps(out, ensure_ascii=False))
    if a.switch_alias and out["failed"] == 0:
        MilvusVectorStore(s.milvus).switch_alias(a.collection)
        print(f"alias {s.milvus.alias} 已切换到 {a.collection}（旧 collection 请保留一段时间用于回滚）")
    elif a.switch_alias:
        print("存在失败文档，未切换 alias", file=sys.stderr)
        return 1
    return 0


def cmd_switch_alias(a) -> int:
    from .vectorstore.milvus_store import MilvusVectorStore

    s = _settings(a)
    MilvusVectorStore(s.milvus).switch_alias(a.collection)
    print(f"alias {s.milvus.alias} -> {a.collection}")
    return 0


def cmd_eval(a) -> int:
    from .evaluation.runner import evaluate, format_table, load_dataset

    s = _settings(a)
    c = build_components(s, wait_for_deps=True)
    reports = evaluate(c.retrieval, _identity(a), load_dataset(a.dataset), k=a.k, strategies=_csv(a.strategies) or None)
    print(format_table(reports))
    if a.out:
        Path(a.out).write_text(json.dumps([{**r.summary(), "per_query": r.per_query} for r in reports], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n详细报告已写入 {a.out}")
    c.close()
    return 0


def cmd_demo(a) -> int:
    """纯内存演示：导入内置示例文档，展示混合检索、权限隔离与评测，不需要任何外部服务。"""
    from .application import Application
    from .evaluation.runner import evaluate, format_table, load_dataset

    s = Settings()
    s.database.url = "sqlite://"
    s.ingest.upload_dir = "./data/demo_uploads"
    s.log_json = False
    setup_logging("WARNING", False)
    c = build_components(s)
    app = Application(c)
    admin = Identity("demo", "admin", roles=("rag_admin",))
    print("== 1. 导入示例文档（内存向量库 + HashEmbedder，仅演示）==")
    for f in sorted((SAMPLE_DIR / "docs").iterdir()):
        acl = ["dept:finance"] if "财务" in f.name else []
        with open(f, "rb") as fh:
            r = app.submit_document(admin, fileobj=fh, filename=f.name, kb_id="kb_company", acl_groups=acl, wait=True)
        print(f"  {f.name:<24} {r['status']:<10} {r['result'] and r['result']['chunk_count']} chunks  acl={acl or ['public']}")
    user = Identity("demo", "alice")
    finance = Identity("demo", "bob", ("dept:finance",))
    print("\n== 2. 混合检索 ==")
    for q in ("员工国内出差住宿一晚最多报销多少钱", "ERR-4021 是什么错误"):
        _print_result(c.retrieval.retrieve(RetrievalRequest(query=q, top_k=3), user))
        print()
    print("== 3. 权限隔离：同一问题，不同身份 ==")
    q = "绩效奖金怎么核算"
    for who, ident in (("alice(普通员工)", user), ("bob(财务部)", finance)):
        r = c.retrieval.retrieve(RetrievalRequest(query=q, top_k=3), ident)
        print(f"  {who:<16} -> {[i.title for i in r.items]}")
    print("\n== 4. 离线评测（Dense / Sparse / Hybrid / Hybrid+Rerank）==")
    print(format_table(evaluate(c.retrieval, user, load_dataset(SAMPLE_DIR / "eval.jsonl"), k=5)))
    print("\n提示：演示使用 HashEmbedder，只能做词面相似；生产请配置真实 Embedding/Reranker 模型（见 README）。")
    c.close()
    return 0


def cmd_token(a) -> int:
    import jwt

    s = _settings(a)
    if not s.auth.jwt_key:
        print("请先配置 RAG_AUTH__JWT_KEY", file=sys.stderr)
        return 2
    now = int(time.time())
    claims = {
        s.auth.claim_tenant: a.tenant, s.auth.claim_user: a.user, s.auth.claim_groups: _csv(a.groups),
        s.auth.claim_roles: _csv(a.roles), s.auth.claim_clearance: a.clearance, "iat": now, "exp": now + a.ttl,
    }  # fmt: skip
    if s.auth.jwt_audience:
        claims["aud"] = s.auth.jwt_audience
    if s.auth.jwt_issuer:
        claims["iss"] = s.auth.jwt_issuer
    print(jwt.encode(claims, s.auth.jwt_key, algorithm=s.auth.jwt_algorithms[0]))
    return 0


# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag-cli", description="企业级 RAG 检索引擎命令行工具")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-c", "--config", help="YAML 配置文件（也可用环境变量 RAG_CONFIG_FILE）")
    sub = p.add_subparsers(dest="cmd", required=True)

    def ident(sp, groups=True):
        sp.add_argument("--tenant", required=True)
        sp.add_argument("--user", default="cli")
        if groups:
            sp.add_argument("--groups", default="", help="逗号分隔的用户组")
            sp.add_argument("--clearance", type=int, default=0)

    sp = sub.add_parser("serve", help="启动 HTTP 服务")
    sp.add_argument("--host", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=8080)
    sp.add_argument("--workers", type=int, default=1)
    sp.set_defaults(fn=cmd_serve)

    sp = sub.add_parser("worker", help="启动入库 Worker（需要 redis 队列）")
    sp.set_defaults(fn=cmd_worker)

    sp = sub.add_parser("init", help="初始化元数据库与 Milvus collection/索引")
    sp.set_defaults(fn=cmd_init)

    sp = sub.add_parser("ingest", help="入库文件或目录")
    sp.add_argument("paths", nargs="+")
    ident(sp, groups=False)
    sp.add_argument("--kb", required=True)
    sp.add_argument("--acl", default="", help="逗号分隔的可访问组；留空=租户内公开")
    sp.add_argument("--access-level", type=int, default=0)
    sp.add_argument("--doc-type", choices=["", "faq", "table", "structured"], default="")
    sp.add_argument("--dept", default="")
    sp.add_argument("--category", default="")
    sp.set_defaults(fn=cmd_ingest)

    sp = sub.add_parser("search", help="检索")
    sp.add_argument("query")
    ident(sp)
    sp.add_argument("--kb", default="")
    sp.add_argument("--top-k", type=int, default=None)
    sp.add_argument("--mode", choices=["hybrid", "dense", "sparse"], default=None)
    sp.add_argument("--rerank", choices=["on", "off"], default=None)
    sp.add_argument("--debug", action="store_true")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_search)

    sp = sub.add_parser("delete", help="删除文档")
    sp.add_argument("doc_id")
    ident(sp, groups=False)
    sp.set_defaults(fn=cmd_delete)

    sp = sub.add_parser("reconcile-acl", help="以元数据库为准，修复索引中的 ACL")
    sp.add_argument("--tenant", default=None)
    sp.add_argument("--full", action="store_true", help="校正所有文档，而不仅是未同步的")
    sp.set_defaults(fn=cmd_reconcile)

    sp = sub.add_parser("reindex", help="用新 Embedding 模型重建到新 collection（蓝绿）")
    sp.add_argument("--collection", required=True, help="新的物理 collection 名，如 kb_bge_m3_v2")
    sp.add_argument("--tenant", default=None)
    sp.add_argument("--switch-alias", action="store_true", help="完成且无失败后自动切换 alias")
    sp.set_defaults(fn=cmd_reindex)

    sp = sub.add_parser("switch-alias", help="把 alias 指向指定 collection（回滚也用它）")
    sp.add_argument("--collection", required=True)
    sp.set_defaults(fn=cmd_switch_alias)

    sp = sub.add_parser("eval", help="离线评测（Dense/Sparse/Hybrid/Hybrid+Rerank 对照）")
    sp.add_argument("--dataset", required=True)
    ident(sp)
    sp.add_argument("--k", type=int, default=10)
    sp.add_argument("--strategies", default="")
    sp.add_argument("--out", default="")
    sp.set_defaults(fn=cmd_eval)

    sp = sub.add_parser("demo", help="无外部依赖的内存演示")
    sp.set_defaults(fn=cmd_demo)

    sp = sub.add_parser("token", help="签发开发用 JWT（需配置 RAG_AUTH__JWT_KEY）")
    ident(sp)
    sp.add_argument("--roles", default="")
    sp.add_argument("--ttl", type=int, default=3600)
    sp.set_defaults(fn=cmd_token)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except RagError as exc:
        print(f"错误[{exc.code}]: {exc.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
