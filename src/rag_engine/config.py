"""配置系统：dataclass + YAML 文件 + 环境变量覆盖（无 pydantic 依赖）。

优先级（低 → 高）：代码默认值 < YAML 文件（RAG_CONFIG_FILE 或 configs/config.yaml）< 环境变量。
环境变量格式：RAG_<SECTION>__<FIELD>，例如 RAG_MILVUS__URI、RAG_AUTH__JWT_KEY；顶层字段为 RAG_ENV。
列表类型使用逗号分隔，例如 RAG_AUTH__JWT_ALGORITHMS=RS256,ES256。
"""
from __future__ import annotations

import os
import re
import types
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from .errors import ConfigError

ENV_PREFIX = "RAG_"


@dataclass
class AuthConfig:
    mode: str = "dev_header"  # jwt | dev_header（dev_header 仅允许非 prod 环境）
    jwt_algorithms: list[str] = field(default_factory=lambda: ["HS256"])
    jwt_key: str = ""  # HS* 的共享密钥，或 RS*/ES* 的公钥(PEM)
    jwt_audience: str = ""
    jwt_issuer: str = ""
    jwt_leeway_s: int = 30
    claim_tenant: str = "tenant_id"
    claim_user: str = "sub"
    claim_groups: str = "groups"
    claim_roles: str = "roles"
    claim_clearance: str = "clearance"
    admin_roles: list[str] = field(default_factory=lambda: ["rag_admin"])
    writer_roles: list[str] = field(default_factory=lambda: ["rag_admin", "kb_writer"])


@dataclass
class StoreConfig:
    backend: str = "memory"  # memory | milvus
    auto_create: bool = True  # 启动时自动创建 collection（生产建议由 rag-cli init 创建，API/Worker 置 false）


@dataclass
class MilvusConfig:
    uri: str = "http://localhost:19530"
    token: str = ""
    db_name: str = "default"
    collection: str = "kb_chunks_v1"  # 物理 collection（建议带模型版本）
    alias: str = ""  # 非空时服务通过 alias 访问，便于蓝绿切换
    consistency_level: str = "Bounded"
    num_partitions: int = 64  # tenant_id 作为 Partition Key 时的分区数
    analyzer: str = "chinese"  # chinese | standard | english ...
    metric: str = "COSINE"
    index_type: str = "HNSW"
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    search_ef: int = 128
    sparse_algo: str = "DAAT_MAXSCORE"
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    scalar_indexes: bool = True
    timeout_s: float = 10.0
    upsert_batch: int = 200


@dataclass
class EmbeddingConfig:
    provider: str = "hash"  # hash(仅开发/测试) | openai(OpenAI 兼容: vLLM/TEI/Ollama/云厂商) | sentence_transformers
    model: str = "hash-v1"
    base_url: str = ""
    api_key: str = ""
    dim: int = 256  # 0 = 启动时探测
    batch_size: int = 32
    timeout_s: float = 30.0
    max_retries: int = 3
    query_prefix: str = ""  # e5/bge 等模型需要的查询前缀
    doc_prefix: str = ""
    normalize: bool = True


@dataclass
class RerankConfig:
    provider: str = "lexical"  # none | lexical(开发/测试) | http | cross_encoder
    url: str = ""  # http: 完整 rerank 端点，例如 http://tei:80/rerank
    format: str = "tei"  # tei | cohere（Jina/Cohere/硅基流动等兼容 cohere 格式）
    model: str = ""
    api_key: str = ""
    batch_size: int = 32  # 0 = 单次发送全部
    timeout_s: float = 3.0
    max_retries: int = 1


@dataclass
class LLMConfig:
    base_url: str = ""  # OpenAI 兼容 /chat/completions；留空则 /v1/chat 不可用
    api_key: str = ""
    model: str = ""
    timeout_s: float = 60.0
    temperature: float = 0.1
    max_tokens: int = 1024
    rewrite_enabled: bool = False  # 多轮问题改写走 LLM（失败自动回退）
    mask_pii: bool = False


@dataclass
class RetrievalConfig:
    mode: str = "hybrid"  # hybrid | dense | sparse
    dense_limit: int = 50
    sparse_limit: int = 50
    fused_limit: int = 50
    default_top_k: int = 8
    max_top_k: int = 30
    fusion: str = "rrf"  # rrf | weighted
    rrf_k: int = 60
    fusion_weights: list[float] = field(default_factory=lambda: [0.6, 0.4])  # [dense, sparse]
    rerank_enabled: bool = True
    rerank_candidates: int = 50
    rerank_min_score: float | None = None  # 未经评测集标定前不要启用
    authz_recheck: bool = True  # 以元数据库为准再次校验 ACL/版本（防索引同步延迟）
    query_timeout_s: float = 2.0
    embed_timeout_s: float = 5.0
    recall_timeout_s: float = 8.0
    rerank_timeout_s: float = 3.0
    max_concurrency: int = 64
    acquire_timeout_s: float = 0.5
    max_query_chars: int = 1000
    # 上下文构建
    token_budget: int = 3000
    per_doc_limit: int = 3
    parent_expansion: bool = True
    max_item_tokens: int = 1200
    detect_conflicts: bool = True
    # 缓存
    cache_enabled: bool = True
    cache_backend: str = "memory"  # memory | redis（多进程/多副本必须用 redis）
    cache_ttl_s: int = 300
    cache_max_items: int = 2000
    history_fallback: bool = True  # 无 LLM 改写时，用上一轮用户问题补全短问题


@dataclass
class IngestConfig:
    child_tokens: int = 400
    child_overlap: int = 60
    parent_tokens: int = 1200
    min_chunk_tokens: int = 20
    context_prefix: bool = True  # 子块前拼接「文档标题 > 章节路径」
    max_file_mb: int = 50
    upload_dir: str = "./data/uploads"
    keep_uploads: bool = True  # 保留原文，便于换 Embedding 模型后 reindex
    queue_backend: str = "inline"  # inline | redis
    queue_name: str = "rag:ingest"
    max_attempts: int = 3
    verify_retries: int = 8
    verify_interval_s: float = 0.5
    inline_workers: int = 2


@dataclass
class DatabaseConfig:
    url: str = "sqlite:///./data/rag.db"  # sqlite:///path | postgresql://user:pw@host:5432/db


@dataclass
class RedisConfig:
    url: str = "redis://localhost:6379/0"


@dataclass
class AuditConfig:
    enabled: bool = True
    log_query_text: bool = False  # 默认只记录 query 的哈希


@dataclass
class Settings:
    env: str = "dev"  # dev | test | prod
    log_level: str = "INFO"
    log_json: bool = True
    metrics_enabled: bool = True
    auth: AuthConfig = field(default_factory=AuthConfig)
    store: StoreConfig = field(default_factory=StoreConfig)
    milvus: MilvusConfig = field(default_factory=MilvusConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    redis: RedisConfig = field(default_factory=RedisConfig)
    audit: AuditConfig = field(default_factory=AuditConfig)

    # ------------------------------------------------------------------
    def validate(self) -> list[str]:
        """校验配置；错误抛 ConfigError，返回警告列表。"""
        errors: list[str] = []
        warnings: list[str] = []
        if self.env not in {"dev", "test", "prod"}:
            errors.append("env 必须为 dev/test/prod")
        if self.auth.mode not in {"jwt", "dev_header"}:
            errors.append("auth.mode 必须为 jwt 或 dev_header")
        if "none" in {a.lower() for a in self.auth.jwt_algorithms}:
            errors.append("auth.jwt_algorithms 不允许 none")
        if self.store.backend not in {"memory", "milvus"}:
            errors.append("store.backend 必须为 memory 或 milvus")
        if self.retrieval.mode not in {"hybrid", "dense", "sparse"}:
            errors.append("retrieval.mode 必须为 hybrid/dense/sparse")
        if self.retrieval.fusion not in {"rrf", "weighted"}:
            errors.append("retrieval.fusion 必须为 rrf 或 weighted")
        if self.retrieval.fusion == "weighted" and len(self.retrieval.fusion_weights) != 2:
            errors.append("retrieval.fusion_weights 必须包含 2 个权重 [dense, sparse]")
        if self.retrieval.cache_backend not in {"memory", "redis"}:
            errors.append("retrieval.cache_backend 必须为 memory 或 redis")
        if self.ingest.queue_backend not in {"inline", "redis"}:
            errors.append("ingest.queue_backend 必须为 inline 或 redis")
        if self.ingest.child_overlap >= self.ingest.child_tokens:
            errors.append("ingest.child_overlap 必须小于 child_tokens")
        if self.ingest.child_tokens > self.ingest.parent_tokens:
            errors.append("ingest.child_tokens 不应大于 parent_tokens")
        if self.embedding.provider == "openai" and not self.embedding.base_url:
            errors.append("embedding.provider=openai 需要配置 embedding.base_url")
        if self.rerank.provider == "http" and not self.rerank.url:
            errors.append("rerank.provider=http 需要配置 rerank.url")
        if self.rerank.provider == "http" and self.rerank.format not in {"tei", "cohere"}:
            errors.append("rerank.format 必须为 tei 或 cohere")
        if self.env == "prod":
            if self.auth.mode != "jwt":
                errors.append("生产环境 auth.mode 必须为 jwt")
            elif not self.auth.jwt_key:
                errors.append("生产环境必须配置 auth.jwt_key")
            if self.store.backend == "memory":
                errors.append("生产环境不能使用 memory 向量后端")
            if self.embedding.provider == "hash":
                errors.append("生产环境不能使用 hash Embedding（仅用于开发/测试）")
            if self.rerank.provider == "lexical":
                warnings.append("rerank.provider=lexical 仅用于开发/测试，生产请使用 http/cross_encoder")
            if self.retrieval.cache_backend == "memory" and self.ingest.queue_backend == "redis":
                warnings.append("多进程部署时 retrieval.cache_backend 建议使用 redis，否则入库后其他进程缓存无法失效")
        if errors:
            raise ConfigError("配置错误: " + "; ".join(errors), details={"errors": errors})
        return warnings

    def redacted(self) -> dict[str, Any]:
        return _redact(_to_dict(self))


# ----------------------------------------------------------------------
# 加载
# ----------------------------------------------------------------------
def load_settings(path: str | os.PathLike[str] | None = None, env: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    data: dict[str, Any] = {}
    cfg_path = path or env.get("RAG_CONFIG_FILE")
    if cfg_path:
        p = Path(cfg_path)
        if not p.is_file():
            raise ConfigError(f"配置文件不存在: {p}")
        loaded = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ConfigError("配置文件顶层必须是映射")
        data = loaded
    _apply_env(data, env)
    settings = _build(Settings, data, "")
    return settings


def _apply_env(data: dict[str, Any], env: Mapping[str, str]) -> None:
    for key, value in env.items():
        if not key.startswith(ENV_PREFIX):
            continue
        name = key[len(ENV_PREFIX) :].lower()
        if name in {"config_file"}:
            continue
        parts = name.split("__")
        cur = data
        for part in parts[:-1]:
            nxt = cur.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cur[part] = nxt
            cur = nxt
        cur[parts[-1]] = value


def _build(cls: type, data: Mapping[str, Any], prefix: str) -> Any:
    hints = typing.get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        where = prefix.rstrip(".") or "<root>"
        raise ConfigError(f"未知配置项 {where}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        tp = hints[f.name]
        raw = data[f.name]
        if is_dataclass(tp):
            if raw is None:
                raw = {}
            if not isinstance(raw, Mapping):
                raise ConfigError(f"配置项 {prefix}{f.name} 必须是映射")
            kwargs[f.name] = _build(tp, raw, f"{prefix}{f.name}.")
        else:
            try:
                kwargs[f.name] = _coerce(raw, tp)
            except (ValueError, TypeError) as exc:
                raise ConfigError(f"配置项 {prefix}{f.name} 的值 {raw!r} 无法转换为 {tp}: {exc}") from exc
    return cls(**kwargs)


def _coerce(value: Any, tp: Any) -> Any:
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if value is None or (isinstance(value, str) and value.strip().lower() in {"", "none", "null"}):
            return None
        return _coerce(value, args[0])
    if origin is list:
        inner = typing.get_args(tp)[0] if typing.get_args(tp) else str
        if isinstance(value, str):
            items = [x.strip() for x in value.split(",") if x.strip()]
        else:
            items = list(value or [])
        return [_coerce(i, inner) for i in items]
    if tp is bool:
        if isinstance(value, bool):
            return value
        s = str(value).strip().lower()
        if s in {"1", "true", "yes", "on"}:
            return True
        if s in {"0", "false", "no", "off", ""}:
            return False
        raise ValueError("无效的布尔值")
    if tp is int:
        if isinstance(value, bool):
            raise ValueError("不是整数")
        return int(value)
    if tp is float:
        return float(value)
    if tp is str:
        return "" if value is None else str(value)
    return value


def _to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, list):
        return [_to_dict(i) for i in obj]
    return obj


_SECRET_KEY = re.compile(r"(key|token|password|secret)", re.I)
_URL_CRED = re.compile(r"(://[^:/@\s]+:)([^@/\s]+)(@)")


def _redact(obj: Any, key: str = "") -> Any:
    if isinstance(obj, dict):
        return {k: _redact(v, k) for k, v in obj.items()}
    if isinstance(obj, str):
        if obj and _SECRET_KEY.search(key) and not key.endswith("_s") and not key.startswith("claim_"):
            return "***"
        return _URL_CRED.sub(r"\1***\3", obj)
    return obj
