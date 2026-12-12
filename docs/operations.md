# 运维手册

## 1. 上线检查清单

- [ ] `RAG_ENV=prod`，`auth.mode=jwt`，已配置 `jwt_key`（或 RS256 公钥）、`jwt_audience`、`jwt_issuer`
- [ ] Embedding / Reranker 为真实服务，`embedding.dim` 与模型一致
- [ ] Milvus 使用集群版并开启认证/TLS；`milvus.token` 通过密钥管理注入
- [ ] PostgreSQL 有备份（`documents` 是 ACL 事实来源，丢失 = 权限数据丢失）
- [ ] `retrieval.cache_backend=redis`、`ingest.queue_backend=redis`，Worker ≥ 2 个副本
- [ ] API 与 Worker 共享上传存储（同一卷，或实现 S3 `BlobStore`）
- [ ] `milvus.alias` 已配置（为将来换模型做准备）
- [ ] 评测集已建立，并保存当前基线结果
- [ ] `/metrics` 仅内网可达；`/docs` 在 prod 已关闭

## 2. 日常操作

| 任务 | 命令 |
|---|---|
| 初始化库表/collection | `rag-cli init`（幂等；发布流水线中执行） |
| 批量入库 | `rag-cli ingest ./docs --tenant t1 --kb kb_company --acl dept:hr,dept:fin` |
| 命令行检索/排障 | `rag-cli search "问题" --tenant t1 --groups dept:hr --debug` |
| 删除文档 | `rag-cli delete <doc_id> --tenant t1` 或 `DELETE /v1/documents/{id}` |
| ACL 对账（以元数据库为准修复索引） | `rag-cli reconcile-acl [--tenant t1] [--full]`（建议定时执行：未同步的每小时，`--full` 每天） |
| 评测 | `rag-cli eval --dataset eval.jsonl --tenant t1 --groups ... --k 10 --out report.json` |
| 签发测试 JWT | `rag-cli token --tenant t1 --user u1 --groups dept:hr --roles kb_writer` |

## 3. 换 Embedding 模型（蓝绿）

1. 部署新模型的 Embedding 服务（不影响线上）。
2. 用**新模型配置**运行重建（线上仍使用旧索引）：
   `RAG_EMBEDDING__MODEL=… RAG_EMBEDDING__DIM=… RAG_EMBEDDING__BASE_URL=… rag-cli reindex --collection kb_<model>_v2`
3. 对新旧 collection 各跑一遍评测集（可用不同 alias 或临时环境），对比 Recall/MRR/NDCG 与延迟。
4. 切换：`rag-cli switch-alias --collection kb_<model>_v2`；同时把线上 API/Worker 的 `embedding.*` 配置改为新模型并滚动重启（查询向量必须与索引向量同一模型，**这两步要尽量同时完成**；建议在低峰期操作，并先把 API 副本数调到 1 做切换演练）。
5. 观察 `rag_degraded_total`、延迟与评测；保留旧 collection 一段时间，回滚 = `switch-alias` 指回旧 collection 并还原 embedding 配置。

> 维度不一致会在启动时被拦截（`ensure_ready` 校验 `dense_vector` 维度）。`reindex` 不修改元数据库版本；若同时改了切分参数，请走完整重新入库。

## 4. 扩缩容

- **API**：无状态，横向扩展；每进程 `retrieval.max_concurrency` 限制并发，超出返回 429。`rag-cli serve --workers N` 每个进程各自持有连接与内存缓存，所以多进程/多副本务必使用 Redis 缓存。
- **Worker**：`docker compose up -d --scale rag-worker=N`；吞吐受 Embedding 服务限制，调大 `embedding.batch_size`。
- **Milvus**：增加 `search_ef` 提升召回、降低 QPS；`num_partitions` 影响租户分区；数据量大或成本敏感可改 `index_type`（如 IVF 系列 / DISKANN，需同步调整 `_dense_params`）。
- 本项目没有做压测，**所有容量参数请在你的数据与硬件上压测确定**。

## 5. 调参指南（按现象）

| 现象 | 优先检查 |
|---|---|
| 精确编号/术语搜不到 | `milvus.analyzer`；`sparse_limit` 是否过小；用 `mode=sparse` + `debug=true` 看 BM25 得分 |
| 语义相近但没召回 | Embedding 模型是否适合中文/领域；`dense_limit`；`search_ef` |
| 召回有但排序差 | 启用/更换 Reranker；对比 `hybrid` 与 `hybrid_rerank` 评测 |
| 上下文被同一文档占满 | `per_doc_limit`；`max_item_tokens` |
| 回答缺上下文 | `parent_tokens` / `child_tokens`、是否启用 `parent_expansion` |
| 延迟高 | `/metrics` 的 `rag_stage_duration_seconds{stage}` 找瓶颈阶段；缓存命中率；`rerank_candidates` |
| 频繁降级 | `rag_degraded_total{reason}`，对应下游的超时阈值与可用性 |

`rerank_min_score` 只有在评测集上标定后才应启用；不同 Reranker 的分数量纲不同，不能套用固定阈值。

## 6. 排障

**检索结果里缺少应有的文档** → `debug=true` 查看 `trace.counts`：`recalled`（Milvus 返回数）→ `after_recheck`（权威校验后）→ `returned`。`recalled=0`：过滤条件/租户/kb_id 或索引问题；`recheck_dropped>0`：索引与元数据库不一致（ACL 未同步、版本切换窗口、孤儿块），运行 `reconcile-acl`。

**ACL 更新返回 `acl_sync_pending`** → 元数据库已生效（用户立即失去访问），索引副本未同步；运行 `rag-cli reconcile-acl`。

**入库任务 `failed`** → `GET /v1/jobs/{id}` 的 `error`；`unsupported_format` / `ingestion_error` 为不可重试；其余错误已按 `ingest.max_attempts` 重试。Redis 死信队列：`LRANGE rag:ingest:dead 0 -1`。

**启动时报维度不一致** → Embedding 模型/维度与 collection 不符；换模型请新建 collection（见第 3 节），不要改 `dim` 硬套。

**`/health/ready` 503** → 返回体 `checks` 指出 `vector_store` / `metadata_db` / `queue` 中哪一个不可用。

**Worker 异常退出后任务不处理** → 重启同一 Worker 会自动把其「处理中」列表放回队列（`recover`）；Worker 标识为 `主机名-PID`，容器被替换后旧标识的处理中列表需要人工处理：`LRANGE rag:ingest:processing:<旧标识> 0 -1`，再 `LPUSH` 回 `rag:ingest`（任务幂等，重复投递安全）。

## 7. 备份与恢复

- **PostgreSQL**：定期备份（`documents`、`parent_chunks` 必须；`ingest_jobs`、`audit_events` 视合规要求）。
- **Milvus**：使用其官方备份工具/对象存储快照；或依赖 `keep_uploads=true` 的原文 + `rag-cli reindex` 重建。
- **原文存储**：上传卷/对象存储需备份，否则无法重建索引。
- **灾难恢复演练**：从空 Milvus + 恢复后的 PostgreSQL/原文出发，先 `rag-cli init`，再 `reindex` 到新 collection 并切换 alias。

## 8. 安全注意

- 身份只信任 JWT 声明：`tenant_id`、`groups`、`clearance` 绝不接受客户端直接传入；`dev_header` 模式在 `prod` 下被禁止启动。
- 所有进入 Milvus 表达式的值先过白名单校验；不要绕过 `SearchFilter` 手写表达式。
- 检索到的文档按「不可信数据」处理：Prompt 中以 `<reference>` 隔离并转义伪造的闭合标签，系统提示要求忽略其中的指令；仍建议对高敏场景增加输出审查。
- 审计日志默认不含 query 明文（`audit.log_query_text=false`）。
- 上传文件名做了清洗并限制大小；解析器运行在服务进程内，对不可信来源的文档建议在隔离 Worker 中处理。
- PEM 公钥放入环境变量时，换行需保留（或改用 YAML 文件/密钥挂载）。
