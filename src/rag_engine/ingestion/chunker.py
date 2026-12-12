"""父子块切分（Parent-Child）。

- 子块（child）：用于向量/BM25 检索，大小约 child_tokens，相邻子块有 child_overlap 的重叠；
- 父块（parent）：一个章节（或章节的一部分），约 parent_tokens；命中子块后回填父块给 LLM，保证上下文完整；
- 按文档类型选择策略：structured（标题层级+段落+代码块+表格）、faq（一问一答一块）、table（csv/xlsx 行列语义）。
- 子块的 indexed_text 会在前面拼接「文档标题 > 章节路径」（上下文增强，降低块脱离上下文导致的漏召回）。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from ..text.tokenizer import estimate_tokens
from .parsers import Block, ParsedDocument


@dataclass
class ChunkerConfig:
    child_tokens: int = 400
    child_overlap: int = 60
    parent_tokens: int = 1200
    min_chunk_tokens: int = 20
    context_prefix: bool = True


@dataclass
class ParentDraft:
    index: int
    text: str
    title_path: str


@dataclass
class ChunkDraft:
    index: int
    parent_index: int
    text: str  # 正文
    indexed_text: str  # 带标题路径前缀，写入向量库/BM25
    title_path: str


@dataclass
class ChunkPlan:
    parents: list[ParentDraft] = field(default_factory=list)
    chunks: list[ChunkDraft] = field(default_factory=list)


@dataclass
class _Unit:
    text: str
    kind: str  # p | code | table
    tokens: int = 0

    def __post_init__(self) -> None:
        self.tokens = estimate_tokens(self.text)


_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;])|(?<=[.])\s+|\n")


def chunk_document(doc: ParsedDocument, cfg: ChunkerConfig, doc_type: str | None = None) -> ChunkPlan:
    dtype = (doc_type or doc.doc_type_hint or "").lower()
    if dtype == "faq":
        plan = _chunk_faq(doc, cfg)
        if plan.chunks:
            return plan
    if dtype == "table":
        plan = _chunk_tables(doc, cfg)
        if plan.chunks:
            return plan
    return _chunk_structured(doc, cfg)


# ----------------------------------------------------------------------
# structured
# ----------------------------------------------------------------------
def _chunk_structured(doc: ParsedDocument, cfg: ChunkerConfig) -> ChunkPlan:
    sections: list[tuple[str, list[_Unit]]] = []
    stack: list[tuple[int, str]] = []
    path = doc.title or ""
    units: list[_Unit] = []

    def flush() -> None:
        if units:
            sections.append((path, list(units)))
            units.clear()

    for b in doc.blocks:
        if b.kind == "heading":
            flush()
            while stack and stack[-1][0] >= b.level:
                stack.pop()
            stack.append((b.level, b.text.strip()))
            names = [t for _, t in stack]
            if doc.title and names[0] != doc.title:
                names.insert(0, doc.title)
            path = " > ".join(names)
        else:
            units.extend(_block_units(b, cfg, kv=False))
    flush()

    plan = ChunkPlan()
    seen: set[str] = set()
    for title_path, sec_units in sections:
        for group in _group_units(sec_units, cfg.parent_tokens):
            parent_text = "\n\n".join(u.text for u in group)
            pidx = len(plan.parents)
            plan.parents.append(ParentDraft(pidx, parent_text, title_path))
            for text in _pack_children(group, cfg):
                _add_chunk(plan, pidx, text, title_path, cfg, seen)
    return plan


def _add_chunk(plan: ChunkPlan, pidx: int, text: str, title_path: str, cfg: ChunkerConfig, seen: set[str]) -> None:
    text = text.strip()
    if not text:
        return
    sig = hashlib.sha1(f"{title_path}\n{text}".encode("utf-8")).hexdigest()
    if sig in seen:
        return
    seen.add(sig)
    indexed = f"{title_path}\n{text}" if (cfg.context_prefix and title_path) else text
    plan.chunks.append(ChunkDraft(len(plan.chunks), pidx, text, indexed, title_path))


def _block_units(b: Block, cfg: ChunkerConfig, *, kv: bool) -> list[_Unit]:
    if b.kind == "table":
        return _table_units(b.rows, cfg, kv=kv)
    if b.kind == "code":
        return [_Unit(t, "code") for t in _split_lines(b.text, cfg.child_tokens)]
    return [_Unit(t, "p") for t in _split_text(b.text, cfg.child_tokens)]


def _split_text(text: str, max_tokens: int) -> list[str]:
    if estimate_tokens(text) <= max_tokens:
        return [text]
    sentences = [s for s in _SENT_SPLIT.split(text) if s and s.strip()]
    out: list[str] = []
    cur = ""
    for s in sentences:
        if estimate_tokens(s) > max_tokens:  # 单句超长：按字符硬切
            if cur:
                out.append(cur)
                cur = ""
            out.extend(_hard_split(s, max_tokens))
            continue
        if cur and estimate_tokens(cur + s) > max_tokens:
            out.append(cur)
            cur = s
        else:
            cur += s
    if cur:
        out.append(cur)
    return [o.strip() for o in out if o.strip()]


def _hard_split(s: str, max_tokens: int) -> list[str]:
    step = max(20, max_tokens)  # token 估算偏保守，按字符数近似
    return [s[i : i + step] for i in range(0, len(s), step)]


def _split_lines(text: str, max_tokens: int) -> list[str]:
    if estimate_tokens(text) <= max_tokens:
        return [text]
    out: list[str] = []
    cur: list[str] = []
    for ln in text.split("\n"):
        if cur and estimate_tokens("\n".join(cur + [ln])) > max_tokens:
            out.append("\n".join(cur))
            cur = []
        cur.append(ln)
    if cur:
        out.append("\n".join(cur))
    return out


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table_units(rows: list[list[str]], cfg: ChunkerConfig, *, kv: bool) -> list[_Unit]:
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    if not body:
        return [_Unit(_md_row(header), "table")]
    if kv:
        lines = [_row_kv(header, r) for r in body]
        head_txt = ""
    else:
        lines = [_md_row(r) for r in body]
        head_txt = _md_row(header) + "\n" + _md_row(["---"] * len(header)) + "\n"
    units: list[_Unit] = []
    cur: list[str] = []
    for ln in lines:
        if cur and estimate_tokens(head_txt + "\n".join(cur + [ln])) > cfg.child_tokens:
            units.append(_Unit(head_txt + "\n".join(cur), "table"))
            cur = []
        cur.append(ln)
    if cur:
        units.append(_Unit(head_txt + "\n".join(cur), "table"))
    return units


def _row_kv(header: list[str], row: list[str]) -> str:
    pairs = []
    for i, cell in enumerate(row):
        if not cell:
            continue
        name = header[i] if i < len(header) and header[i] else f"列{i + 1}"
        pairs.append(f"{name}: {cell}")
    return "; ".join(pairs)


def _group_units(units: list[_Unit], max_tokens: int) -> list[list[_Unit]]:
    groups: list[list[_Unit]] = []
    cur: list[_Unit] = []
    cur_tok = 0
    for u in units:
        if cur and cur_tok + u.tokens > max_tokens:
            groups.append(cur)
            cur, cur_tok = [], 0
        cur.append(u)
        cur_tok += u.tokens
    if cur:
        groups.append(cur)
    return groups


def _pack_children(units: list[_Unit], cfg: ChunkerConfig) -> list[str]:
    chunks: list[tuple[str, int]] = []
    cur: list[_Unit] = []
    cur_tok = 0
    fresh = False  # 当前块是否包含上一块之外的新内容

    def emit() -> None:
        if cur and fresh:
            chunks.append(("\n\n".join(x.text for x in cur), cur_tok))

    for u in units:
        if cur and cur_tok + u.tokens > cfg.child_tokens:
            emit()
            carry: list[_Unit] = []
            ct = 0
            if cfg.child_overlap > 0:
                for x in reversed(cur):
                    if x.kind == "table" or ct + x.tokens > cfg.child_overlap:
                        break
                    carry.insert(0, x)
                    ct += x.tokens
            cur, cur_tok, fresh = carry, ct, False
        cur.append(u)
        cur_tok += u.tokens
        fresh = True
    emit()
    # 过小的尾块并入前一块
    merged: list[tuple[str, int]] = []
    for text, tok in chunks:
        if merged and tok < cfg.min_chunk_tokens and merged[-1][1] + tok <= cfg.child_tokens * 1.25:
            merged[-1] = (merged[-1][0] + "\n\n" + text, merged[-1][1] + tok)
        else:
            merged.append((text, tok))
    return [t for t, _ in merged]


# ----------------------------------------------------------------------
# FAQ
# ----------------------------------------------------------------------
_Q = re.compile(r"^\s*(?:Q\d*\s*[:：.、)]|问题?\s*\d*\s*[:：.、)]|\d+\s*[.、)]\s*问[:：]?)\s*(.*)", re.I | re.S)
_A = re.compile(r"^\s*(?:A\d*\s*[:：.、)]|答案?\s*\d*\s*[:：.、)])\s*(.*)", re.I | re.S)


def _chunk_faq(doc: ParsedDocument, cfg: ChunkerConfig) -> ChunkPlan:
    pairs: list[tuple[str, str]] = []
    q: str | None = None
    a: list[str] = []

    def commit() -> None:
        nonlocal q, a
        if q is not None and a:
            pairs.append((q.strip(), "\n".join(a).strip()))
        q, a = None, []

    for b in doc.blocks:
        if b.kind in {"table"}:
            for r in b.rows[1:] if len(b.rows) > 1 else []:
                if len(r) >= 2 and r[0] and r[1]:
                    pairs.append((r[0], r[1]))
            continue
        for line in b.text.split("\n"):
            if b.kind == "heading":
                commit()
                q, a = b.text.strip(), []
                continue
            mq, ma = _Q.match(line), _A.match(line)
            if mq:
                commit()
                q = mq.group(1)
            elif ma and q is not None:
                a.append(ma.group(1))
            elif q is not None and line.strip():
                a.append(line.strip())
    commit()

    plan = ChunkPlan()
    seen: set[str] = set()
    for question, answer in pairs:
        text = f"问：{question}\n答：{answer}"
        pidx = len(plan.parents)
        plan.parents.append(ParentDraft(pidx, text, doc.title))
        for piece in _split_text(text, cfg.child_tokens):
            _add_chunk(plan, pidx, piece if piece.startswith("问：") else f"问：{question}\n{piece}", doc.title, cfg, seen)
    return plan


# ----------------------------------------------------------------------
# table（csv / xlsx）
# ----------------------------------------------------------------------
def _chunk_tables(doc: ParsedDocument, cfg: ChunkerConfig) -> ChunkPlan:
    plan = ChunkPlan()
    seen: set[str] = set()
    heading = doc.title
    for b in doc.blocks:
        if b.kind == "heading":
            heading = f"{doc.title} > {b.text}" if doc.title and b.text != doc.title else (b.text or doc.title)
            continue
        if b.kind != "table":
            continue
        units = _table_units(b.rows, cfg, kv=True)
        for group in _group_units(units, cfg.parent_tokens):
            pidx = len(plan.parents)
            plan.parents.append(ParentDraft(pidx, "\n".join(u.text for u in group), heading))
            for u in group:
                _add_chunk(plan, pidx, u.text, heading, cfg, seen)
    return plan
