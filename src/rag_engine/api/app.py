# 注意：本文件刻意不使用 `from __future__ import annotations`，
# 以便 FastAPI / pydantic 在运行时直接解析类型注解。
import logging
import time
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..application import Application
from ..config import Settings, load_settings
from ..container import build_components
from ..errors import NotReady, RagError
from ..models import Identity
from ..observability.logging import new_request_id, request_id_var, setup_logging
from ..observability.metrics import REGISTRY, REQUEST_SECONDS, REQUESTS_TOTAL

log = logging.getLogger("rag.api")


class HistoryTurn(BaseModel):
    role: str = "user"
    content: str = Field(..., max_length=8000)


class RetrieveBody(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, description="用户问题")
    kb_ids: Optional[List[str]] = Field(None, description="限定知识库；留空表示不限（仍受权限约束）")
    top_k: Optional[int] = Field(None, ge=1, le=100)
    mode: Optional[str] = Field(None, description="hybrid | dense | sparse")
    rerank: Optional[bool] = None
    history: Optional[List[HistoryTurn]] = None
    debug: bool = False


class AclBody(BaseModel):
    acl_groups: List[str]
    access_level: int = 0


def get_core(request: Request) -> Application:
    core = getattr(request.app.state, "rag", None)
    if core is None:
        raise NotReady("服务正在启动，请稍后重试")
    return core


def get_identity(request: Request, core: Application = Depends(get_core)) -> Identity:
    return core.c.auth.authenticate(request.headers)


def create_app(settings: Optional[Settings] = None, components=None) -> FastAPI:
    settings = settings or load_settings()
    setup_logging(settings.log_level, settings.log_json)
    owns_components = components is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.rag is None:
            comps = build_components(settings, wait_for_deps=True)
            app.state.rag = Application(comps)
        yield
        if owns_components and app.state.rag is not None:
            app.state.rag.c.close()

    app = FastAPI(
        title="Enterprise RAG Retrieval Engine",
        version=__version__,
        lifespan=lifespan,
        docs_url=None if settings.env == "prod" else "/docs",
        redoc_url=None,
        openapi_url=None if settings.env == "prod" else "/openapi.json",
    )
    app.state.rag = Application(components) if components is not None else None

    # ------------------------------------------------------------------ middleware / errors
    @app.middleware("http")
    async def observe(request: Request, call_next):
        rid = request.headers.get("x-request-id") or new_request_id()
        token = request_id_var.set(rid)
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            route = request.scope.get("route")
            label = getattr(route, "path", None) or "unmatched"
            elapsed = time.perf_counter() - start
            REQUESTS_TOTAL.inc(method=request.method, route=label, status=str(status))
            REQUEST_SECONDS.observe(elapsed, method=request.method, route=label)
            if label not in {"/health/live", "/health/ready", "/metrics"}:
                log.info("request", extra={"method": request.method, "route": label, "status": status, "ms": round(elapsed * 1000, 1)})
            request_id_var.reset(token)

    @app.exception_handler(RagError)
    async def rag_error_handler(request: Request, exc: RagError):
        if exc.status_code >= 500:
            log.error("request failed: %s", exc.message, extra={"code": exc.code})
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message, "details": exc.details, "request_id": request_id_var.get()}},
        )

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error")
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "服务内部错误", "request_id": request_id_var.get()}},
        )

    # ------------------------------------------------------------------ health / metrics
    @app.get("/health/live", tags=["ops"])
    def live():
        return {"status": "ok", "version": __version__}

    @app.get("/health/ready", tags=["ops"])
    def ready(core: Application = Depends(get_core)):
        r = core.readiness()
        return JSONResponse(r, status_code=200 if r["status"] == "ok" else 503)

    @app.get("/metrics", tags=["ops"])
    def metrics():
        if not settings.metrics_enabled:
            return JSONResponse({"error": {"code": "not_found", "message": "metrics disabled"}}, status_code=404)
        return PlainTextResponse(REGISTRY.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    # ------------------------------------------------------------------ retrieval
    @app.get("/v1/whoami", tags=["auth"])
    def whoami(identity: Identity = Depends(get_identity)):
        return {
            "tenant_id": identity.tenant_id, "user_id": identity.user_id, "groups": list(identity.groups),
            "clearance": identity.clearance, "roles": list(identity.roles),
        }  # fmt: skip

    @app.post("/v1/retrieve", tags=["retrieval"])
    def retrieve(body: RetrieveBody, identity: Identity = Depends(get_identity), core: Application = Depends(get_core)):
        return core.retrieve(identity, body.model_dump())

    @app.post("/v1/chat", tags=["retrieval"])
    def chat(body: RetrieveBody, identity: Identity = Depends(get_identity), core: Application = Depends(get_core)):
        return core.chat(identity, body.model_dump())

    # ------------------------------------------------------------------ documents
    @app.post("/v1/documents", tags=["documents"])
    def upload_document(
        file: UploadFile = File(...),
        kb_id: str = Form(...),
        doc_id: Optional[str] = Form(None),
        title: str = Form(""),
        doc_type: str = Form(""),
        acl_groups: str = Form("", description="逗号分隔；留空表示租户内公开"),
        access_level: int = Form(0),
        dept_id: str = Form(""),
        category: str = Form(""),
        wait: bool = Form(False, description="true 时同步等待入库完成"),
        identity: Identity = Depends(get_identity),
        core: Application = Depends(get_core),
    ):
        groups = [g.strip() for g in acl_groups.split(",") if g.strip()]
        res = core.submit_document(
            identity, fileobj=file.file, filename=file.filename or "upload", kb_id=kb_id, doc_id=doc_id or None, title=title,
            doc_type=doc_type, acl_groups=groups, access_level=access_level, dept_id=dept_id, category=category, wait=wait,
        )  # fmt: skip
        return JSONResponse(res, status_code=200 if wait else 202)

    @app.get("/v1/documents", tags=["documents"])
    def list_documents(
        kb_id: Optional[str] = None, limit: int = 50, offset: int = 0,
        identity: Identity = Depends(get_identity), core: Application = Depends(get_core),
    ):  # fmt: skip
        return core.list_documents(identity, kb_id, limit, offset)

    @app.get("/v1/documents/{doc_id}", tags=["documents"])
    def get_document(doc_id: str, identity: Identity = Depends(get_identity), core: Application = Depends(get_core)):
        return core.get_document(identity, doc_id)

    @app.delete("/v1/documents/{doc_id}", tags=["documents"])
    def delete_document(doc_id: str, identity: Identity = Depends(get_identity), core: Application = Depends(get_core)):
        return core.delete_document(identity, doc_id)

    @app.put("/v1/documents/{doc_id}/acl", tags=["documents"])
    def update_acl(doc_id: str, body: AclBody, identity: Identity = Depends(get_identity), core: Application = Depends(get_core)):
        return core.update_acl(identity, doc_id, body.acl_groups, body.access_level)

    @app.get("/v1/jobs/{job_id}", tags=["documents"])
    def get_job(job_id: str, identity: Identity = Depends(get_identity), core: Application = Depends(get_core)):
        return core.get_job(identity, job_id)

    return app
