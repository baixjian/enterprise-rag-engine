"""上下文构建：去重、版本择优、单文档限额、父块回填、Token 预算、冲突提示、来源追踪。

独立于 LangChain，可单独测试与优化。
"""
from __future__ import annotations

import hashlib
import re
from collections import OrderedDict

from ..config import RetrievalConfig
from ..metadata.store import MetadataStore
from ..models import Candidate, ContextItem, DocumentRecord
from ..text.tokenizer import estimate_tokens, tokenize

_NUM = re.compile(r"\d+(?:\.\d+)?")


class ContextBuilder:
    def __init__(self, cfg: RetrievalConfig, meta: MetadataStore):
        self.cfg = cfg
        self.meta = meta

    def build(
        self, tenant_id: str, ranked: list[Candidate], docs: dict[str, DocumentRecord], top_k: int
    ) -> tuple[list[ContextItem], list[dict]]:
        cands = self._dedupe(ranked)
        cands = self._latest_versions(cands)
        cands = self._per_doc_limit(cands)

        parents = {}
        if self.cfg.parent_expansion and cands:
            parents = self.meta.get_parents(tenant_id, [c.parent_id for c in cands if c.parent_id])

        groups: "OrderedDict[str, list[Candidate]]" = OrderedDict()
        for c in cands:
            groups.setdefault(c.parent_id or c.chunk_id, []).append(c)

        items: list[ContextItem] = []
        used = 0
        for key, members in groups.items():
            best = members[0]
            parent = parents.get(best.parent_id)
            text = self._compose_text(members, parent.text if parent else None)
            tokens = estimate_tokens(text)
            remaining = self.cfg.token_budget - used
            if items and tokens > remaining:
                continue  # 预算不足，尝试后面更短的条目
            if not items and tokens > self.cfg.token_budget:
                text = self._window(text, [m.raw_text for m in members], self.cfg.token_budget)
                tokens = estimate_tokens(text)
            doc = docs.get(best.doc_id)
            items.append(
                ContextItem(
                    rank=len(items) + 1,
                    chunk_id=best.chunk_id,
                    doc_id=best.doc_id,
                    doc_version=best.doc_version,
                    kb_id=best.kb_id,
                    title=(doc.title if doc else "") or best.source,
                    source=best.source or (doc.source if doc else ""),
                    title_path=best.title_path,
                    text=text,
                    score=max(m.score for m in members),
                    rerank_score=max((m.scores["rerank"] for m in members if "rerank" in m.scores), default=None),
                    parent_id=best.parent_id,
                    matched_chunk_ids=[m.chunk_id for m in members],
                )
            )
            used += tokens
            if len(items) >= top_k:
                break
        conflicts = self._detect_conflicts(items) if self.cfg.detect_conflicts else []
        return items, conflicts

    # ------------------------------------------------------------------
    @staticmethod
    def _dedupe(cands: list[Candidate]) -> list[Candidate]:
        seen_ids: set[str] = set()
        seen_text: set[str] = set()
        out = []
        for c in cands:
            if c.chunk_id in seen_ids:
                continue
            sig = hashlib.sha1(re.sub(r"\s+", "", c.raw_text).encode("utf-8")).hexdigest()
            if sig in seen_text:
                continue
            seen_ids.add(c.chunk_id)
            seen_text.add(sig)
            out.append(c)
        return out

    @staticmethod
    def _latest_versions(cands: list[Candidate]) -> list[Candidate]:
        latest: dict[str, int] = {}
        for c in cands:
            latest[c.doc_id] = max(latest.get(c.doc_id, 0), c.doc_version)
        return [c for c in cands if c.doc_version == latest[c.doc_id]]

    def _per_doc_limit(self, cands: list[Candidate]) -> list[Candidate]:
        if self.cfg.per_doc_limit <= 0:
            return cands
        counts: dict[str, int] = {}
        out = []
        for c in cands:
            counts[c.doc_id] = counts.get(c.doc_id, 0) + 1
            if counts[c.doc_id] <= self.cfg.per_doc_limit:
                out.append(c)
        return out

    def _compose_text(self, members: list[Candidate], parent_text: str | None) -> str:
        raws = [m.raw_text for m in members]
        if parent_text:
            return self._window(parent_text, raws, self.cfg.max_item_tokens)
        texts: list[str] = []
        for r in raws:  # 无父块：合并未被包含的命中块
            if not any(r in t for t in texts):
                texts.append(r)
        return "\n\n".join(texts)

    @staticmethod
    def _window(text: str, anchors: list[str], max_tokens: int) -> str:
        """文本过长时，围绕命中块按段落扩展，直到达到 token 上限。"""
        if estimate_tokens(text) <= max_tokens:
            return text
        paras = text.split("\n\n")
        offsets, pos = [], 0
        for p in paras:
            offsets.append(pos)
            pos += len(p) + 2
        start = -1
        for a in anchors:
            start = text.find(a[:80]) if a else -1
            if start >= 0:
                break
        idx = 0
        if start >= 0:
            for i, off in enumerate(offsets):
                if off <= start:
                    idx = i
        lo = hi = idx
        total = estimate_tokens(paras[idx])
        if total > max_tokens:  # 单段过长：按字符截断
            return paras[idx][: max(50, max_tokens)]
        while True:
            grew = False
            if hi + 1 < len(paras) and total + estimate_tokens(paras[hi + 1]) <= max_tokens:
                hi += 1
                total += estimate_tokens(paras[hi])
                grew = True
            if lo - 1 >= 0 and total + estimate_tokens(paras[lo - 1]) <= max_tokens:
                lo -= 1
                total += estimate_tokens(paras[lo])
                grew = True
            if not grew:
                break
        return "\n\n".join(paras[lo : hi + 1])

    @staticmethod
    def _detect_conflicts(items: list[ContextItem]) -> list[dict]:
        """启发式提示：不同文档中「措辞高度相似但数值不同」的片段，提醒生成层核对来源与版本。"""
        out: list[dict] = []
        prepared = []
        for it in items:
            nums = set(_NUM.findall(it.text))
            words = {t for t in tokenize(it.text) if not _NUM.fullmatch(t)}
            prepared.append((it, nums, words))
        for i in range(len(prepared)):
            for j in range(i + 1, len(prepared)):
                a, na, wa = prepared[i]
                b, nb, wb = prepared[j]
                if a.doc_id == b.doc_id or not na or not nb or na == nb:
                    continue
                union = wa | wb
                if union and len(wa & wb) / len(union) >= 0.4:
                    out.append(
                        {
                            "type": "numeric_mismatch",
                            "doc_ids": [a.doc_id, b.doc_id],
                            "chunk_ids": [a.chunk_id, b.chunk_id],
                            "note": "不同文档中相似内容的数值不一致，请核对文档版本与适用范围（启发式提示，可能存在误报）",
                        }
                    )
                    if len(out) >= 5:
                        return out
        return out
