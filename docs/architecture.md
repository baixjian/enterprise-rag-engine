# 架构与设计决策

## 1. 分层与职责

| 层 | 模块 | 职责 | 刻意不做 |
|---|---|---|---|
| 接入 | `api/app.py` | JWT 验签 → `Identity`、请求 ID、指标、统一错误、并发上限 | 不含业务规则 |
| 应用服务 | `application.py` | 权限规则（writer/可见性）、参数校验、入库任务编排 | 不关心 HTTP |
| 检索 | `retrieval/service.py` | 过滤 → 召回 → 权威校验 → 精排 → 上下文；阶段超时与降级 | 不依赖 LangChain |
| 数据 | `vectorstore/` `metadata/` | 向量+BM25（Milvus）；ACL/父块/任务/审计（SQL） | — |
| 入库 | `ingestion/` | 解析、清洗、切分、版本化写入 | 不在线上请求路径中执行 |
| 模型适配 | `embedding/` `rerank/` `llm/` | OpenAI 兼容 / TEI / Cohere 兼容 / 本地 | — |

`RetrievalService` 是唯一的检索入口：HTTP、CLI、LangChain、评测全部经过它，因此权限、降级、缓存、审计只有一份实现。

## 2. 关键设计决策

**D1. 为什么直接用 PyMilvus，而不是 `langchain_milvus` 当检索入口？**
需要显式控制 schema（Partition Key、ARRAY ACL、BM25 Function、analyzer）、索引参数、`filter` 表达式、`hybrid_search` 的 ranker 与每路 `limit`、alias 蓝绿、一致性级别、批量与超时。封装层会泄露/遮蔽这些能力，且与 pymilvus 版本耦合。LangChain 仍可使用——通过 `EnterpriseRetriever` 接入。

**D2. 权限为何要「两道」？**
- 第一道（Milvus 过滤表达式）：召回阶段就只看有权限的数据，避免「召回后过滤」导致结果不足或泄露。
- 第二道（元数据库权威校验）：索引里的 `acl_groups` 是副本，更新 ACL / 删除文档 / 切换版本时存在同步窗口。以元数据库为准再校验一次，使撤销权限**立即**生效；校验失败（数据库不可用）时 fail closed。

**D3. 为什么 `chunk_id` 必须包含 `tenant_id`？**
Milvus 主键是全局唯一的，Partition Key 不参与主键。默认 `doc_id = hash(kb_id + 文件名)`，两个租户上传同名文件会得到相同 `doc_id`；若块 ID 不含租户，后写入的租户会**覆盖**前者的数据。（这是测试中发现并修复的真实问题，`test_cross_tenant_documents_are_independent` 覆盖。）

**D4. 为什么用 RRF 作为默认融合？**
Dense 的余弦相似度与 BM25 分数量纲不同，RRF 只用名次，免去归一化与调权；`weighted` 可选（内存后端做 min-max 归一化；Milvus 后端使用服务端 `WeightedRanker`）。是否需要加权应由评测集决定。

**D5. 父子块与上下文前缀**
子块（≈400 token）保证检索精度；命中后回填父块（章节级，≈1200 token）保证 LLM 上下文完整；父块过长时围绕命中块按段落窗口化。子块文本前拼接「文档标题 > 章节路径」，同时进入向量与 BM25，减少「块脱离上下文」。Token 数为保守估算（CJK 字符按 1 token）。

**D6. 版本治理的两层**
- 文档级：新版本 pending 写入 → 校验 → 写 active → 元数据库原子切换（仅允许版本变大）→ 清理旧版本。检索按元数据库 `version` 过滤，所以切换窗口内新旧块同时存在也不会混入结果。
- 索引级：Embedding 模型一旦更换，向量不可比，必须全量重建；collection 名带模型版本，服务通过 alias 访问，建好新索引后 `alter_alias` 原子切换，旧 collection 保留以便回滚。

**D7. 缓存失效用 epoch，而不是逐键删除**
缓存键包含租户当前 epoch；任何入库/删除/ACL 变更递增 epoch，旧键自然失配。缓存键还包含调用者的**权限指纹**，不同权限的用户永不共享缓存；降级结果不缓存。多副本部署必须使用 Redis 缓存，否则其他进程的 epoch 不会变化。

**D8. 为什么入库走队列 + 独立 Worker？**
解析/向量化耗时且不稳定，不应占用在线检索资源；Redis 可靠队列（`BLMOVE` 到处理中列表，完成后 `LREM`）提供 at-least-once，入库流程幂等（`content_hash`、版本号原子分配、乱序回滚），因此重复投递是安全的。

## 3. Milvus Collection Schema

| 字段 | 类型 | 说明 |
|---|---|---|
| `chunk_id` | VARCHAR(256) PK | `{tenant}:{doc}:{version}:{index}` |
| `tenant_id` | VARCHAR(64) **Partition Key** | 租户隔离与分区裁剪 |
| `kb_id` `doc_id` `doc_version` `parent_id` `chunk_index` | — | 知识库、文档、版本、父块、序号 |
| `content` | VARCHAR(65535) + analyzer | 子块文本（含标题路径前缀），BM25 的输入 |
| `title_path` `source` `doc_type` `category` `dept_id` | VARCHAR | 展示与过滤 |
| `acl_groups` | ARRAY\<VARCHAR\>(128) | 文档级 ACL 副本 |
| `access_level` | INT32 | 密级 |
| `status` | VARCHAR(16) | `pending` / `active` |
| `updated_at` | INT64 | 时间 |
| `dense_vector` | FLOAT_VECTOR(dim) | HNSW，COSINE |
| `sparse_vector` | SPARSE_FLOAT_VECTOR | 由 **BM25 Function** 从 `content` 自动生成（写入时不传） |

标量倒排索引（`doc_id` `kb_id` `status` `acl_groups`）为尽力创建：若所用 Milvus 版本不支持，会自动回退到只建向量索引并记录告警。

## 4. 元数据库表

| 表 | 作用 |
|---|---|
| `documents` | **ACL 事实来源**；`version`（当前激活）、`reserved_version`（版本号分配器）、`content_hash`、`acl_synced`、`blob_path` |
| `parent_chunks` | 父块全文（按 `{doc}:{version}:p{n}`） |
| `ingest_jobs` | 入库任务：状态、尝试次数、错误、结果 |
| `audit_events` | 审计事件（检索/上传/删除/ACL） |

## 5. 一次检索的时序

```
authenticate → SearchFilter(identity) → QueryProcessor(timeout 2s, 失败回退)
→ cache.get(key[tenant, acl指纹, kb, query, mode, top_k, rerank, epoch, 模型, 融合参数])
→ embed_query(timeout 5s；失败: hybrid→sparse)
→ store.hybrid_search(filter 在 Milvus 内；timeout 8s；失败: dense→sparse)
→ meta.get_documents(...) 权威校验（存在 ∧ active ∧ 版本一致 ∧ ACL）  ← 失败即拒绝
→ rerank(timeout 3s；失败: 保持融合序)
→ ContextBuilder(去重/版本择优/单文档限额/父块回填+窗口/token 预算/冲突提示)
→ cache.set(无降级时) → audit
```
