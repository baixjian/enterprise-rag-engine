"""清洗与标准化：控制字符、空白、重复块。"""
from __future__ import annotations

import re

from .parsers import Block, ParsedDocument

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\ufeff]")
_SPACES = re.compile(r"[ \t\u00a0\u3000]+")
_PAGE_NO = re.compile(r"^\s*(第?\s*\d+\s*页?(\s*/\s*共?\s*\d+\s*页?)?|-\s*\d+\s*-|\d+\s*/\s*\d+|page\s*\d+(\s*of\s*\d+)?)\s*$", re.I)


def clean_text(text: str, *, keep_layout: bool = False) -> str:
    text = _CTRL.sub("", text)
    if keep_layout:
        return "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")
    lines = [_SPACES.sub(" ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_document(doc: ParsedDocument) -> ParsedDocument:
    out: list[Block] = []
    prev_sig: tuple | None = None
    for b in doc.blocks:
        if b.kind == "table":
            rows = [[clean_text(c) for c in r] for r in b.rows]
            rows = [r for r in rows if any(r)]
            if not rows:
                continue
            nb = Block("table", rows=rows, page=b.page)
        else:
            text = clean_text(b.text, keep_layout=b.kind == "code")
            if not text or _PAGE_NO.match(text):
                continue
            nb = Block(b.kind, text, level=b.level, page=b.page)
        sig = (nb.kind, nb.text, tuple(map(tuple, nb.rows)))
        if sig == prev_sig:  # 连续重复块
            continue
        prev_sig = sig
        out.append(nb)
    doc.blocks = out
    doc.title = clean_text(doc.title)
    return doc
