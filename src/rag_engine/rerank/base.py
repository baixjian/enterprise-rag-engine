"""Reranker 抽象与实现：lexical（开发/测试）、http（TEI / Cohere 兼容）、cross_encoder（本地）。

注意：Reranker 分数不是概率，不同模型量纲不同。不要在没有评测集标定的情况下设置固定阈值。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from ..config import RerankConfig
from ..errors import ConfigError, UpstreamError
from ..http import JsonClient
from ..text.tokenizer import tokenize


class Reranker(ABC):
    name = "reranker"

    @abstractmethod
    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        """返回与 docs 等长、顺序一致的相关性分数（越大越相关）。"""


class LexicalReranker(Reranker):
    """基于查询词覆盖率的简易重排（仅开发/测试）。"""

    name = "lexical"

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        q = set(tokenize(query))
        if not q:
            return [0.0] * len(docs)
        out = []
        for d in docs:
            dt = set(tokenize(d))
            out.append(len(q & dt) / len(q))
        return out


class HTTPReranker(Reranker):
    name = "http"

    def __init__(self, cfg: RerankConfig):
        if not cfg.url:
            raise ConfigError("rerank.url 未配置")
        self.cfg = cfg
        self._client = JsonClient(api_key=cfg.api_key, timeout_s=cfg.timeout_s, max_retries=cfg.max_retries, name="rerank")

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        if not docs:
            return []
        bs = self.cfg.batch_size or len(docs)
        scores: list[float] = []
        for i in range(0, len(docs), bs):
            scores.extend(self._score_batch(query, list(docs[i : i + bs])))
        return scores

    def _score_batch(self, query: str, docs: list[str]) -> list[float]:
        if self.cfg.format == "tei":
            payload = {"query": query, "texts": docs, "truncate": True}
        else:
            payload = {"query": query, "documents": docs, "top_n": len(docs)}
            if self.cfg.model:
                payload["model"] = self.cfg.model
        data = self._client.post(self.cfg.url, payload)
        try:
            items = data if self.cfg.format == "tei" else data["results"]
            out = [0.0] * len(docs)
            seen = 0
            for it in items:
                out[int(it["index"])] = float(it["score"] if self.cfg.format == "tei" else it["relevance_score"])
                seen += 1
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise UpstreamError("Rerank 响应格式不符合预期") from exc
        if seen != len(docs):
            raise UpstreamError(f"Rerank 返回数量不匹配: 期望 {len(docs)}，得到 {seen}")
        return out


class CrossEncoderReranker(Reranker):
    name = "cross_encoder"

    def __init__(self, cfg: RerankConfig):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ConfigError("需要安装 sentence-transformers: pip install 'rag-engine[local-models]'") from exc
        if not cfg.model:
            raise ConfigError("rerank.provider=cross_encoder 需要配置 rerank.model（如 BAAI/bge-reranker-v2-m3）")
        self._model = CrossEncoder(cfg.model)

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        if not docs:
            return []
        return [float(x) for x in self._model.predict([(query, d) for d in docs])]


def build_reranker(cfg: RerankConfig) -> Reranker | None:
    p = cfg.provider.lower()
    if p == "none":
        return None
    if p == "lexical":
        return LexicalReranker()
    if p == "http":
        return HTTPReranker(cfg)
    if p == "cross_encoder":
        return CrossEncoderReranker(cfg)
    raise ConfigError(f"未知 rerank.provider: {cfg.provider}")
