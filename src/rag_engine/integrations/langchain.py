# 不使用 `from __future__ import annotations`：langchain-core 的 BaseRetriever 是 pydantic 模型，需要运行时类型。
"""LangChain / LangGraph 适配器：把 RetrievalService 包装成标准 BaseRetriever。

LangChain 只负责编排；检索策略、权限、降级、缓存全部留在 RetrievalService 内。
注意：identity 必须来自已验签的认证上下文（Authenticator.authenticate），不要让终端用户直接传入。
"""
from typing import Any, List, Optional

try:
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
except ImportError as exc:  # pragma: no cover
    raise ImportError("需要安装 langchain-core: pip install 'rag-engine[langchain]'") from exc

from ..models import Identity, RetrievalRequest


class EnterpriseRetriever(BaseRetriever):
    service: Any  # rag_engine.retrieval.service.RetrievalService
    identity: Any  # rag_engine.models.Identity
    kb_ids: Optional[List[str]] = None
    top_k: int = 8
    mode: Optional[str] = None
    rerank: Optional[bool] = None

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        ident: Identity = self.identity
        result = self.service.retrieve(
            RetrievalRequest(query=query, kb_ids=self.kb_ids, top_k=self.top_k, mode=self.mode, rerank=self.rerank), ident
        )
        docs: List[Document] = []
        for it in result.items:
            docs.append(
                Document(
                    page_content=it.text,
                    metadata={
                        "source": it.source, "title": it.title, "title_path": it.title_path, "doc_id": it.doc_id,
                        "doc_version": it.doc_version, "chunk_id": it.chunk_id, "score": it.score, "rerank_score": it.rerank_score,
                        "degraded": result.degraded, "conflicts": result.conflicts,
                    },
                )
            )
        return docs
