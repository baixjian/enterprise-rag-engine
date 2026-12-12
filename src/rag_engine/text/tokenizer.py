"""轻量级中英文分词与 token 估算（无第三方依赖）。

- 英文/数字：按单词切分并小写；带连字符/点号的标识符（ABC-123、v1.2.3）整体保留，同时拆出各部分。
- 中日韩：按相邻二元组（bigram）切分，单字成词时保留单字。
- 该分词仅用于：内存后端的 BM25、HashEmbedder、查询关键词抽取、重排兜底。
  Milvus 后端的 BM25 使用 Milvus 自带 analyzer（默认 chinese/jieba）。
"""
from __future__ import annotations

import re

_CJK_RANGES = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af"
_TOKEN_RE = re.compile(rf"[A-Za-z0-9_]+(?:[-.][A-Za-z0-9_]+)*|[{_CJK_RANGES}]+")
_CJK_ONLY = re.compile(rf"^[{_CJK_RANGES}]+$")
_CJK_CHAR = re.compile(rf"[{_CJK_RANGES}]")
_WORD = re.compile(r"[A-Za-z0-9_]+")
_SPLIT_ID = re.compile(r"[-.]")


def tokenize(text: str, *, unigrams: bool = False) -> list[str]:
    out: list[str] = []
    for m in _TOKEN_RE.finditer(text or ""):
        tok = m.group(0)
        if _CJK_ONLY.match(tok):
            n = len(tok)
            if n == 1:
                out.append(tok)
            else:
                out.extend(tok[i : i + 2] for i in range(n - 1))
                if unigrams:
                    out.extend(tok)
        else:
            low = tok.lower()
            out.append(low)
            if "-" in low or "." in low:
                out.extend(p for p in _SPLIT_ID.split(low) if len(p) >= 2)
    return out


def estimate_tokens(text: str) -> int:
    """粗略估算 LLM token 数：中日韩字符按 1 token，英文单词按 1.3 token（偏保守）。"""
    if not text:
        return 0
    cjk = len(_CJK_CHAR.findall(text))
    rest = _CJK_CHAR.sub(" ", text)
    words = len(_WORD.findall(rest))
    punct = len(re.findall(r"[^\w\s]", rest))
    return cjk + int(words * 1.3 + 0.999) + punct // 2


_STOPWORDS = frozenset(
    """的 了 是 在 和 与 或 及 我 我们 你 你们 他 她 它 们 这 那 这个 那个 有 吗 呢 吧 啊 什么 怎么 如何 请问 请 一下
    a an the of to in on for and or is are was were be been it this that what how when where which who why do does did
    can could should would please""".split()
)


def keywords(text: str, limit: int = 12) -> list[str]:
    """抽取查询关键词：英文词与中文连续片段（去停用词、去重、保序）。"""
    seen: set[str] = set()
    out: list[str] = []
    for m in _TOKEN_RE.finditer(text or ""):
        tok = m.group(0).lower()
        if tok in _STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
        if len(out) >= limit:
            break
    return out
