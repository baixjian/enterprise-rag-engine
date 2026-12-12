"""查询预处理：规范化、关键词抽取、模式选择、多轮补全。改写是「按需」的，精确查询（编号、专有名词）直接跳过。"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from ..config import LLMConfig, RetrievalConfig
from ..errors import ValidationError
from ..llm.client import ChatClient
from ..text.tokenizer import keywords

VALID_MODES = {"hybrid", "dense", "sparse"}
_EXACT = re.compile(r"[A-Za-z]{1,8}[-_]?\d{2,}|\d{5,}|\"[^\"]{2,}\"|“[^”]{2,}”")
_FOLLOWUP = re.compile(r"(它|他们|她们|这个|那个|这些|那些|该|其|上述|上面|刚才|前面|那呢|呢[？?]?$|^(那|那么|还有|另外|然后|如果))")

REWRITE_SYSTEM = (
    "你是检索查询改写助手。根据对话历史，把用户最后一个问题改写成不依赖上下文、可独立用于知识库检索的完整问题。"
    "只输出改写后的问题本身，不要解释，不要回答问题。"
)


@dataclass
class ProcessedQuery:
    original: str
    text: str
    keywords: list[str] = field(default_factory=list)
    mode: str = "hybrid"
    rewritten: bool = False
    exact_like: bool = False


class QueryProcessor:
    def __init__(self, cfg: RetrievalConfig, llm_cfg: LLMConfig, chat: ChatClient | None = None):
        self.cfg = cfg
        self.llm_cfg = llm_cfg
        self.chat = chat

    def normalize(self, query: str) -> str:
        q = unicodedata.normalize("NFKC", query or "")
        q = re.sub(r"\s+", " ", q).strip()
        if not q:
            raise ValidationError("query 不能为空")
        return q[: self.cfg.max_query_chars]

    def process(self, query: str, history: list[dict[str, str]] | None = None, mode: str | None = None, *, use_llm: bool = True) -> ProcessedQuery:
        q = self.normalize(query)
        mode = (mode or self.cfg.mode).lower()
        if mode not in VALID_MODES:
            raise ValidationError(f"mode 必须为 {sorted(VALID_MODES)}")
        exact = bool(_EXACT.search(q))
        text, rewritten = q, False
        if history and not exact and _FOLLOWUP.search(q):
            hist = [h for h in history if h.get("content")][-6:]
            if use_llm and self.chat is not None and self.llm_cfg.rewrite_enabled:
                convo = "\n".join(f"{h.get('role', 'user')}: {h['content']}" for h in hist)
                out = self.chat.chat(
                    [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": f"对话历史：\n{convo}\n\n最后的问题：{q}"}],
                    temperature=0.0,
                    max_tokens=200,
                ).strip()
                if out:
                    text, rewritten = self.normalize(out), True
            elif self.cfg.history_fallback:
                prev = next((h["content"] for h in reversed(hist) if h.get("role", "user") == "user"), "")
                if prev:
                    text, rewritten = self.normalize(f"{prev} {q}"), True
        return ProcessedQuery(original=q, text=text, keywords=keywords(text), mode=mode, rewritten=rewritten, exact_like=exact)
