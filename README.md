# Enterprise RAG Retrieval Engine（企业级 RAG 检索引擎）

基于 **Milvus 混合检索（稠密向量 + BM25）+ RRF 融合 + Reranker 精排** 的企业级检索服务，内置 **多租户 / 文档级权限（ACL）/ 文档版本治理 / 降级与缓存 / 可观测 / 离线评测**。
检索与编排解耦：本项目把检索做成独立服务（`RetrievalService`），LangChain / LangGraph 只通过一个 `BaseRetriever` 适配器接入。

> **先看这里 → [验证状态（哪些已实际运行，哪些没有）](#验证状态)**

## 目录

- [核心特性](#核心特性) · [架构](#架构) · [项目结构](#项目结构)
- [快速开始](#快速开始)：零依赖演示 / 本地 API / Docker Compose
- [配置](#配置) · [HTTP API](#http-api) · [权限模型](#权限模型)
- [入库、版本与蓝绿切换](#入库版本与蓝绿切换) · [检索流水线与降级](#检索流水线与降级)
- [对接真实模型](#对接真实模型) · [LangChain / LangGraph](#langchain--langgraph) · [评测](#评测)
- [可观测与运维](#可观测与运维) · [测试](#测试) · [扩展点](#扩展点) · [已知限制](#已知限制)
- 进阶文档：[docs/architecture.md](docs/architecture.md)（设计决策与数据模型）、[docs/operations.md](docs/operations.md)（运维手册与排障）

## 核心特性

| 能力 | 说明 |
|---|---|
| 混合召回 | Milvus 原生 `hybrid_search`：Dense(ANN) + Sparse(BM25 Function) 两路，服务端 RRF / Weighted 融合 |
| 精排 | Reranker 抽象：HTTP（HuggingFace TEI / Cohere·Jina 兼容）、本地 CrossEncoder、开发用 lexical；超时自动回退融合排序 |
| 权限前置 | 租户 `tenant_id`（Partition Key）+ 文档 `acl_groups` + 密级 `access_level`，**在 Milvus 过滤表达式内**生效；身份只能来自验签后的 JWT |
| 权威校验 | 召回后再以元数据库为准二次校验（文档仍存在/版本最新/权限仍有效）。ACL 撤销**立即**生效，不受索引同步延迟影响；校验失败时 fail closed |
| 父子块 | 子块检索、父块回填；按文档类型切分（标题层级 / FAQ / 表格），子块拼接「标题路径」上下文前缀 |
| 版本治理 | 文档级：pending → 校验 → 原子切换 → 清理旧版本，失败回滚；索引级：collection + alias 蓝绿切换（换 Embedding 模型） |
| 降级 | Query 改写 / Embedding / 混合召回 / 精排任一环节失败或超时都有降级路径，降级路径同样带权限过滤；降级结果不入缓存 |
| 缓存 | memory / redis；缓存键含租户、**调用者权限指纹**、知识库 epoch、模型版本；入库/删除/ACL 变更立即失效 |
| 异步入库 | inline 线程池（开发）/ Redis 可靠队列 + 独立 Worker（生产，at-least-once + 幂等），失败重试与死信 |
| 生成（可选） | `/v1/chat`：带引用编号、引用校验、无证据拒答、Prompt Injection 隔离、可选 PII 脱敏 |
| 可观测 | 每阶段耗时/候选数/降级原因 Trace；Prometheus 指标；JSON 结构化日志（含 request_id）；审计日志 |
| 评测 | 内置 Dense / Sparse / Hybrid / Hybrid+Rerank 对照评测（Recall / Precision / MRR / NDCG / P50 / P95） |

## 架构

```
                       ┌──────────────────────── 接入层 ────────────────────────┐
  Web / App / IM  ───▶ │ FastAPI：JWT 验签 → Identity(tenant, groups, clearance) │
                       │ 请求 ID · 指标 · 统一错误格式 · 并发上限(429)            │
                       └───────────────┬────────────────────────────────────────┘
                                       ▼
        ┌──────────────────── RetrievalService（独立检索服务）───────────────────┐
        │ ① Query 处理（按需改写；编号/专有名词直接跳过）  ② 缓存(epoch+ACL指纹)    │
        │ ③ Embedding  ④ 混合召回 Dense+BM25 →RRF（权限表达式在 Milvus 内执行）    │
        │ ⑤ 元数据库权威校验  ⑥ Rerank 精排  ⑦ ContextBuilder（去重/父块回填/预算） │
        │ 每一步：独立超时 + 降级 + Trace + 指标                                    │
        └───────┬───────────────┬───────────────┬────────────────┬───────────────┘
                ▼               ▼               ▼                ▼
             Milvus        PostgreSQL         Redis        Embedding / Rerank / LLM
        (向量+BM25+ACL)  (文档·ACL事实来源    (缓存·队列)     (OpenAI 兼容 / TEI)
                          ·父块·任务·审计)
                                ▲
   上传 ──▶ 对象存储(本地卷) ──▶ Redis 队列 ──▶ Worker：解析→清洗→切分→向量化→写入(pending)→校验→激活→清理旧版本
```

关键设计决策与取舍见 [docs/architecture.md](docs/architecture.md)。

## 项目结构

```
├── src/rag_engine/
│   ├── api/app.py            FastAPI 应用（薄适配层，业务在 application.py）
│   ├── application.py        应用服务层：权限规则 + 业务操作（HTTP/CLI/测试共用）
│   ├── container.py          依赖装配
│   ├── config.py             配置（dataclass + YAML + 环境变量）
│   ├── retrieval/            service / query_processor / fusion / context_builder / cache
│   ├── ingestion/            parsers / cleaner / chunker / pipeline（版本、回滚、ACL、reindex）
│   ├── vectorstore/          base / milvus_store / memory（语义一致的内存后端）
│   ├── metadata/             SQLite/PostgreSQL：documents · parent_chunks · ingest_jobs · audit_events
│   ├── embedding/ rerank/ llm/   可替换的模型适配器
│   ├── security/             auth(JWT) / filters(表达式生成与注入防护)
│   ├── queueing/ storage/    任务队列 / 原文存储
│   ├── generation/           答案生成与引用校验
│   ├── evaluation/           指标与评测 runner
│   ├── integrations/langchain.py   EnterpriseRetriever(BaseRetriever)
│   ├── observability/        日志 / 指标 / Trace / 审计
│   ├── worker.py  cli.py     入库 Worker / rag-cli
│   └── sample_data/          示例文档与评测集
├── tests/                    135+ 个测试（unittest 风格，pytest 亦可运行）
├── configs/                  config.yaml · prod.example.yaml
├── deploy: Dockerfile · docker-compose.yml · .env.example
├── examples/                 LangChain / LangGraph / curl 示例
└── docs/                     architecture.md · operations.md
```

## 快速开始

### 0. 环境

Python ≥ 3.10。核心依赖仅 `numpy / PyYAML / requests / PyJWT`；其余按需安装（见 `pyproject.toml` 的 extras）。

### 1. 零依赖演示（不需要 Milvus / Docker / 模型）

```bash
pip install -e .            # 或直接 PYTHONPATH=src python -m rag_engine demo
rag-cli demo
```

演示会导入内置示例文档（内存向量库 + 开发用 HashEmbedder），展示混合检索、**同一问题不同身份的权限隔离**，并跑一遍四种策略的离线评测。
> 演示使用的 HashEmbedder / lexical Reranker 只有词面匹配能力，**仅用于开发测试**；生产必须配置真实模型（`env: prod` 会强制校验）。

### 2. 本地启动 API（内存后端，dev_header 认证）

```bash
pip install -e ".[api,parsers]"
rag-cli serve --port 8080          # 访问 http://localhost:8080/docs
```
```bash
H='-H X-Tenant-ID:demo'
curl -s $H -H 'X-User-ID: admin' -H 'X-Roles: rag_admin' \
  -F file=@src/rag_engine/sample_data/docs/差旅管理制度.md -F kb_id=kb -F wait=true localhost:8080/v1/documents
curl -s $H -H 'X-User-ID: alice' -H 'Content-Type: application/json' \
  -d '{"query":"国内出差住宿标准","top_k":3}' localhost:8080/v1/retrieve | python -m json.tool
```
> 内存后端是进程内的，重启即丢；`dev_header` 认证只允许在 `env != prod` 使用。

### 3. Docker Compose（Milvus + PostgreSQL + Redis + API + Worker）

```bash
cp .env.example .env              # 默认值可直接体验（dev 模式：hash Embedding + dev_header）
docker compose up -d --build
docker compose ps                 # 等 rag-init 退出(0)、rag-api healthy
bash examples/api_quickstart.sh   # 上传公开/受限文档，对比不同身份的检索结果
docker compose up -d --scale rag-worker=3     # 横向扩展入库 Worker
```

组成：`etcd + minio + milvus(standalone)`、`postgres`、`redis`、`rag-init`（一次性：建库建表建 collection/alias）、`rag-api`、`rag-worker`。
`rag-api` / `rag-worker` 的 `STORE__AUTO_CREATE=false`，只校验不建表；建表由 `rag-init`（对应发布流水线里的 `rag-cli init`）完成。

**切到生产**（`.env`）：

```ini
RAG_ENV=prod
RAG_AUTH__MODE=jwt
RAG_AUTH__JWT_KEY=<强随机密钥 或 RS256 公钥 PEM>
RAG_EMBEDDING__PROVIDER=openai
RAG_EMBEDDING__BASE_URL=http://<embedding-service>/v1
RAG_EMBEDDING__MODEL=BAAI/bge-m3
RAG_EMBEDDING__DIM=1024
RAG_RERANK__PROVIDER=http
RAG_RERANK__URL=http://<reranker-service>/rerank
POSTGRES_PASSWORD=<强密码>
```
`RAG_ENV=prod` 时启动校验会拒绝：dev_header 认证、未配置 JWT 密钥、memory 向量库、hash Embedding。
Milvus 默认 standalone 单机版，**生产请换成 Milvus 集群（Helm / Operator）并启用 Milvus 自身的认证与 TLS**，本仓库 compose 不负责 Milvus 高可用。

## 配置

优先级：代码默认值 < YAML（`RAG_CONFIG_FILE`，镜像内默认 `configs/config.yaml`）< 环境变量。
环境变量格式 `RAG_<SECTION>__<FIELD>`，列表用逗号分隔；**未知配置项会报错**（防拼写错误）。

| 配置 | 默认 | 说明 |
|---|---|---|
| `env` | `dev` | `prod` 开启严格校验 |
| `auth.mode` | `dev_header` | `jwt` \| `dev_header`；JWT 支持 HS*/RS*/ES*，拒绝 `none`；可校验 `aud`/`iss`，强制 `exp` |
| `auth.claim_*` | `tenant_id/sub/groups/roles/clearance` | token 声明到 Identity 的映射 |
| `auth.writer_roles` / `admin_roles` | `rag_admin,kb_writer` / `rag_admin` | 写操作所需角色 |
| `store.backend` | `memory` | `memory` \| `milvus` |
| `milvus.collection` / `alias` | `kb_chunks_v1` / `""` | 配置 alias 后服务只访问 alias，用于蓝绿切换 |
| `milvus.analyzer` | `chinese` | BM25 分词器（jieba）；英文库可用 `english` |
| `embedding.provider` | `hash` | `openai`（OpenAI 兼容）\| `sentence_transformers` \| `hash`(仅开发) |
| `embedding.dim` | `256` | 必须与模型一致；`0` = 启动时探测 |
| `rerank.provider` | `lexical` | `http` \| `cross_encoder` \| `none` \| `lexical`(仅开发) |
| `retrieval.mode` | `hybrid` | `hybrid`/`dense`/`sparse`；请求可覆盖 |
| `retrieval.dense_limit` / `sparse_limit` / `fused_limit` | `50` | 每路召回数，应明显大于最终 `top_k` |
| `retrieval.fusion` / `rrf_k` | `rrf` / `60` | 或 `weighted` + `fusion_weights: [dense, sparse]` |
| `retrieval.authz_recheck` | `true` | 元数据库权威校验，**不建议关闭** |
| `retrieval.*_timeout_s` | 2 / 5 / 8 / 3 | query / embed / recall / rerank 各阶段超时 |
| `retrieval.rerank_min_score` | 空 | Reranker 分数不是概率，**未经评测集标定不要设阈值** |
| `retrieval.token_budget` / `per_doc_limit` | `3000` / `3` | 上下文预算 / 单文档最多条数 |
| `retrieval.cache_backend` | `memory` | 多副本部署必须 `redis` |
| `ingest.child_tokens` / `child_overlap` / `parent_tokens` | `400/60/1200` | 切分参数（token 为保守估算） |
| `ingest.queue_backend` | `inline` | 生产用 `redis` + 独立 Worker |
| `ingest.keep_uploads` | `true` | 保留原文，换模型时 `rag-cli reindex` 需要 |
| `audit.log_query_text` | `false` | 默认只记 query 哈希 |

完整字段见 `src/rag_engine/config.py`；生产示例见 `configs/prod.example.yaml`。

## HTTP API

所有 `/v1/*` 需要身份：`Authorization: Bearer <JWT>`（dev 模式用 `X-Tenant-ID / X-User-ID / X-Groups / X-Roles / X-Clearance`）。
交互式文档：`/docs`（`env=prod` 时关闭）。

| 方法 路径 | 权限 | 说明 |
|---|---|---|
| `POST /v1/retrieve` | 登录用户 | 检索，返回上下文条目、冲突提示、降级原因、Trace |
| `POST /v1/chat` | 登录用户 | 检索 + 生成（需配置 `llm.*`），带引用与拒答 |
| `POST /v1/documents` | writer | multipart 上传；`wait=true` 同步等待，否则 202 + `job_id` |
| `GET /v1/documents` · `GET /v1/documents/{id}` | 登录用户 | 仅返回自己有权看到的文档（writer 看租户内全部） |
| `DELETE /v1/documents/{id}` | writer | 删除文档（元数据先删，立即不可检索） |
| `PUT /v1/documents/{id}/acl` | writer | 更新 `acl_groups` / `access_level` |
| `GET /v1/jobs/{job_id}` | writer | 入库任务状态 |
| `GET /v1/whoami` | 登录用户 | 查看服务端解析出的身份 |
| `GET /health/live` · `/health/ready` · `/metrics` | 无 | 存活 / 就绪（Milvus+DB+队列）/ Prometheus |

检索请求：

```json
{ "query": "国内出差住宿标准", "kb_ids": ["kb_company"], "top_k": 8,
  "mode": "hybrid", "rerank": true,
  "history": [{"role": "user", "content": "…上一轮问题"}], "debug": false }
```

响应（节选）：

```json
{ "items": [{ "rank": 1, "doc_id": "d_…", "doc_version": 3, "title": "差旅管理制度",
              "title_path": "差旅管理制度 > 第二章 住宿标准 > 2.1 国内住宿",
              "text": "…父块回填后的上下文…", "score": 0.43, "rerank_score": 0.91,
              "matched_chunk_ids": ["t1:d_…:3:2"] }],
  "conflicts": [], "degraded": [], "cache_hit": false,
  "trace": { "total_ms": 41.2, "mode": "hybrid",
             "stages_ms": {"embedding": 8.1, "recall": 12.3, "authz_recheck": 1.2, "rerank": 15.9, "context_build": 2.0},
             "counts": {"recalled": 50, "after_recheck": 50, "returned": 5} } }
```

错误统一为 `{"error": {"code", "message", "details", "request_id"}}`：400 校验 · 401 未认证 · 403 无权限 · 404 不存在（**无权限与不存在返回相同的 404**，防探测）· 413 文件过大 · 415 不支持的格式 · 429 并发超限 · 502/504 下游失败。

## 权限模型

```
文档可见  ⇔  文档所属租户 == 调用者租户
          ∧  文档.status == active ∧ 块版本 == 文档当前激活版本
          ∧  文档.access_level ≤ 调用者 clearance
          ∧  (文档.acl_groups ∩ 调用者主体) ≠ ∅        主体 = {"public", "user:<id>"} ∪ token.groups
```

- `acl_groups` 留空 → 记为 `["public"]`（租户内公开）。
- 过滤条件由 `Identity` 生成：Milvus 表达式（`array_contains_any(acl_groups, [...])`）与内存/元数据库校验共用同一个 `SearchFilter`，语义一致。
- **表达式注入防护**：所有进入表达式的标识符先过白名单正则（拒绝引号、反斜杠、括号、空白），再转义；租户条件永远存在。
- **元数据库是 ACL 的唯一事实来源**，索引里的 `acl_groups` 只是副本。更新 ACL 时先写元数据库（立即生效），再同步索引；索引同步失败会返回 `acl_sync_pending` 并标记 `acl_synced=0`，由 `rag-cli reconcile-acl` 对账修复。
- 跨租户隔离：块 ID 含租户前缀；同名文档在不同租户下互不覆盖；缓存键含租户与权限指纹。

## 入库、版本与蓝绿切换

```
上传 → 参数校验 → 落盘 → 创建 job → (队列) → Worker:
  解析 → 清洗 → 切分(父子块) → 向量化 → 申请版本号(原子)
  → 写入索引(status=pending) → 校验块数 → 写 active → 元数据库切换 version(仅允许变大)
  → 删除旧版本块/父块 → 递增租户缓存 epoch
任何一步失败：回滚新版本；旧版本继续服务；首次入库失败标记 failed
```

- **幂等**：`content_hash = sha256(文件 + 切分参数 + Embedding 指纹)`；内容与元数据都没变 → `unchanged`；只有 ACL 变了 → 仅更新 ACL（`acl_updated`，不重新向量化）。
- **并发**：版本号由数据库原子分配；乱序完成的旧任务发现已有更新版本时自动回滚（`superseded`）。
- **默认 `doc_id`** = `hash(kb_id + 文件名)`：同名文件再次上传即为同一文档的新版本。也可显式传 `doc_id`。
- **切换窗口**：新旧版本块可能短暂同时存在于索引，检索按元数据库的 `version` 过滤，因此切换对检索是原子的。

**更换 Embedding 模型（索引级蓝绿）**

```bash
# 1) 新模型配置通过环境变量指定；--collection 为新的物理 collection（名字带模型版本）
RAG_EMBEDDING__MODEL=BAAI/bge-m3 RAG_EMBEDDING__DIM=1024 \
  rag-cli reindex --collection kb_bge_m3_v2          # 从保留的原文重新向量化到新 collection，线上继续用旧索引
# 2) 用评测集对新旧索引做对照，确认后切换（秒级，原子）
rag-cli switch-alias --collection kb_bge_m3_v2       # 回滚：switch-alias 指回旧 collection
# 或：reindex 加 --switch-alias 在零失败时自动切换
```
前提：`milvus.alias` 已配置、`ingest.keep_uploads=true`。注意事项见 [docs/operations.md](docs/operations.md)。

## 检索流水线与降级

| 环节 | 失败/超时时 |
|---|---|
| Query 改写（LLM，可选） | 回退规则改写（拼接上一轮用户问题）→ 原始 Query |
| Embedding | `hybrid` 降级为 `sparse`；`dense` 模式直接 502 |
| 混合召回 | 依次降级 `dense` → `sparse`；全部失败 502 |
| 元数据库权威校验 | **fail closed**（不返回任何结果） |
| Rerank | 使用融合排序结果 |
| 缓存 | 读写失败只记日志，不影响请求 |

降级会记录在响应的 `degraded` 字段、Trace 与 `rag_degraded_total{reason}` 指标；**降级结果不写缓存**。

`Query` 的「按需处理」：含编号/专有名词（如 `ERR-4021`、`SUP-1002`）或带引号的短语 → 不改写，直接走混合召回（BM25 负责精确匹配）。

## 对接真实模型

任何 **OpenAI 兼容 `/v1/embeddings`** 服务均可（vLLM、HuggingFace TEI、Ollama、云厂商）；Rerank 支持 **TEI `/rerank`** 与 **Cohere / Jina 兼容** 两种格式。

```yaml
embedding: { provider: openai, base_url: http://embedding:8000/v1, model: BAAI/bge-m3, dim: 1024 }
# e5 等模型需要前缀：query_prefix: "query: "  doc_prefix: "passage: "
rerank:    { provider: http, url: http://reranker:8001/rerank, format: tei }          # 例如 bge-reranker-v2-m3
# Cohere 兼容：{ provider: http, url: https://api.example.com/v1/rerank, format: cohere, model: rerank-v3, api_key: ... }
llm:       { base_url: https://api.example.com/v1, model: <chat-model> }              # 仅 /v1/chat 与 LLM 改写使用
```
本地模型也可用 `provider: sentence_transformers`（`pip install ".[local-models]"`）。模型选择请以**你自己的评测集**为准，不要只看公开榜单。
自部署 TEI / vLLM 的镜像标签与启动参数随版本变化，请以官方文档为准。

## LangChain / LangGraph

```python
from rag_engine.integrations.langchain import EnterpriseRetriever
retriever = EnterpriseRetriever(service=comps.retrieval, identity=identity, top_k=6)   # identity 必须来自验签后的认证上下文
chain = {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()
```
- 可运行示例：`examples/langchain_rag.py`（假 LLM，无需外部服务）；LangGraph 示例：`examples/langgraph_rag.py`。
- 服务化部署时，LangChain 侧也可以不直接依赖本库，而是调用 `POST /v1/retrieve` 自行封装 Retriever。
- 不使用 `langchain_milvus.Milvus` 作为检索入口，是为了保留 Milvus 混合检索、权限表达式、降级与版本治理的完整控制权。

## 评测

```bash
rag-cli demo                                                       # 内置数据集的四策略对照
rag-cli eval --dataset my_eval.jsonl --tenant t1 --groups dept:hr --k 10 --out report.json
```
数据集每行：`{"query": "…", "relevant": ["文档标题 | doc_id | 文件名", …], "kb_ids": ["可选"]}`。
策略：`dense`、`sparse`、`hybrid`、`hybrid_rerank`；输出 Recall@k、Precision@k、MRR@k、NDCG@k、P50/P95 延迟。评测**遵守调用者权限**，并绕过缓存以获得真实延迟。
改切分参数、换模型、调融合权重前后都应跑一遍，并且不要预设 Reranker 一定更好——收益不明显时要权衡延迟与 GPU 成本。内置示例集很小（8 条），仅用于演示流程。

## 可观测与运维

- **指标**（`/metrics`）：`rag_stage_duration_seconds{stage}`、`rag_http_requests_total`、`rag_http_request_duration_seconds`、`rag_degraded_total{reason}`、`rag_cache_total{result}`、`rag_result_items`、`rag_retrieval_inflight`、`rag_ingest_total{result}`。
- **日志**：JSON 结构化，含 `request_id`（回传 `X-Request-ID`）；审计事件（检索/上传/删除/ACL）写日志与 `audit_events` 表，默认只记 query 哈希。
- **Trace**：每次检索的各阶段耗时、候选数、降级原因；`debug=true` 额外返回前 20 个候选的各路得分，用于定位「没召回/排太后/被过滤」。若安装并配置了 OpenTelemetry SDK，各阶段同时产生 span。
- 运维手册（扩缩容、对账、备份、调参、排障）：[docs/operations.md](docs/operations.md)。

## 测试

```bash
pip install -e ".[dev]"
python -m unittest discover -s tests -t . -v        # 或 pytest
MILVUS_URI=http://localhost:19530 python -m unittest tests.test_integration_milvus -v   # 真实 Milvus 集成测试
```

### 验证状态

本项目在一个**无网络、未安装 FastAPI / pymilvus / redis / PostgreSQL / Docker** 的环境里生成并测试，因此：

| 范围 | 状态 |
|---|---|
| 核心逻辑（解析、切分、入库版本/回滚/并发、ACL、检索、降级、缓存、权威校验、上下文构建、生成与引用校验、评测、配置、JWT、指标、CLI、HTTP 客户端、队列/Worker 逻辑） | ✅ **已执行**：135 个测试通过（含对本地假 HTTP 服务的 Embedding/Rerank/LLM 客户端测试、FakeRedis 队列与 Worker 端到端测试） |
| 内存向量后端 | ✅ 已执行；与 Milvus 后端使用同一个 `SearchFilter` 与相同的融合语义 |
| Milvus 适配器 | ⚠️ 只用 **pymilvus 桩 + 假客户端** 验证了「发给 Milvus 的请求」（schema、索引、过滤表达式、hybrid_search 参数、alias、分页、批量）。**未对真实 Milvus 运行**。我是按 pymilvus 2.5/2.6 的公开 API 编写的，请先运行 `tests/test_integration_milvus.py` |
| FastAPI HTTP 层 | ⚠️ `tests/test_api.py` 在缺少 fastapi/httpx 的环境会被跳过；我用最小桩直接调用了全部路由函数验证业务接线，但**框架接线（依赖注入、multipart 解析、中间件）未运行**。安装 `.[dev]` 后请先跑一遍测试 |
| Redis 缓存/队列 | ⚠️ 用实现了所用命令子集的 FakeRedis 测试；真实 Redis（`BLMOVE` 需 Redis ≥ 6.2）未运行 |
| PostgreSQL | ⚠️ 与 SQLite 共用同一套 SQL（占位符自动转换，`ON CONFLICT` / `RETURNING`），仅 SQLite 实际执行 |
| Dockerfile / docker-compose | ⚠️ 未构建、未启动；YAML 语法已校验。Milvus / etcd / MinIO 镜像标签取自官方 2.5 系列，请按需调整 |
| LangChain 适配器 / 示例 | ⚠️ 仅做了语法编译；`langchain-core` 未安装故未运行；LangGraph 示例未运行 |
| 性能 | ❌ **没有做任何压测**，文档中不含吞吐/延迟数字；容量与并发参数请按你的数据量压测后调整 |

## 扩展点

| 想要… | 做法 |
|---|---|
| 接入 MinerU / Docling / OCR 处理扫描件、复杂版面 | `ingestion.parsers.register_parser(".pdf", fn)`，`fn(bytes, filename) -> ParsedDocument` |
| 换向量库 | 实现 `vectorstore.base.VectorStore`（hybrid/dense/sparse 搜索、upsert/delete/update_acl），在 `build_store` 注册 |
| 自定义 Embedding / Reranker | 实现 `Embedder` / `Reranker` 并在各自 `build_*` 工厂注册 |
| 对象存储（S3/MinIO/OSS） | 实现 `storage.blobs.BlobStore`（`save/read/delete`）并替换 `container.py` 中的 `LocalBlobStore` |
| 自定义切分策略 | 在 `ingestion/chunker.py` 增加策略并由 `doc_type` 路由 |
| 流式输出 | 在 `AnswerService` 增加流式生成，接口层返回 SSE |

## 已知限制

- 内置解析器面向「文本型」文档；扫描件/复杂版面/图片表格需要注册 OCR 或版面分析解析器。
- 元数据库为单连接 + 锁的轻量实现（每次检索仅 1~2 次点查）；极高并发请放 PgBouncer 或替换为连接池。
- 父块、文档元数据存于 PostgreSQL；原文默认存本地卷（API 与 Worker 需共享同一存储，生产建议实现 S3 `BlobStore`）。
- 冲突检测是启发式提示（相似文本 + 数值不一致），可能有误报，仅用于提醒生成层/用户核对。
- `reindex` 复用元数据库中的版本号；若同时调整了切分参数，请走完整重新入库而不是 `reindex`。
- 未内置：限流（只有并发上限）、多级缓存、查询纠错、GraphRAG、多模态检索、流式输出。
