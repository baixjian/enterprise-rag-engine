"""统一的异常体系。API 层根据 status_code / code 生成响应。"""
from __future__ import annotations

from typing import Any


class RagError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str = "", *, code: str | None = None, details: dict[str, Any] | None = None):
        super().__init__(message or self.code)
        self.message = message or self.code
        if code:
            self.code = code
        self.details = details or {}


class ConfigError(RagError):
    status_code = 500
    code = "config_error"


class ValidationError(RagError):
    status_code = 400
    code = "validation_error"


class AuthenticationError(RagError):
    status_code = 401
    code = "unauthenticated"


class PermissionDenied(RagError):
    status_code = 403
    code = "forbidden"


class NotFoundError(RagError):
    status_code = 404
    code = "not_found"


class PayloadTooLarge(RagError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedFormat(RagError):
    status_code = 415
    code = "unsupported_format"


class IngestionError(RagError):
    status_code = 422
    code = "ingestion_error"


class OverloadedError(RagError):
    status_code = 429
    code = "overloaded"


class UpstreamError(RagError):
    """Embedding / Rerank / LLM / Milvus 等下游依赖失败。"""

    status_code = 502
    code = "upstream_error"


class StageTimeout(UpstreamError):
    status_code = 504
    code = "stage_timeout"


class NotReady(RagError):
    status_code = 503
    code = "not_ready"
