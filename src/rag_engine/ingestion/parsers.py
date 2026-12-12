"""文档解析：把各种格式统一成 ParsedDocument（有序 Block 列表）。

内置：txt / md / html / csv / xlsx / docx / pdf（文本型）。
扩展：register_parser(".ext", fn) 注册自定义解析器（如接入 MinerU / Docling / 云 OCR 处理扫描件与复杂版面）。
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable

from ..errors import IngestionError, UnsupportedFormat


@dataclass
class Block:
    kind: str  # heading | paragraph | table | code
    text: str = ""
    level: int = 0
    page: int | None = None
    rows: list[list[str]] = field(default_factory=list)


@dataclass
class ParsedDocument:
    title: str = ""
    blocks: list[Block] = field(default_factory=list)
    doc_type_hint: str = ""  # "" | faq | table
    metadata: dict = field(default_factory=dict)


ParserFn = Callable[[bytes, str], ParsedDocument]
_REGISTRY: dict[str, ParserFn] = {}


def register_parser(ext: str, fn: ParserFn) -> None:
    _REGISTRY[ext.lower()] = fn


def supported_extensions() -> list[str]:
    return sorted(_REGISTRY)


def parse_bytes(data: bytes, filename: str) -> ParsedDocument:
    ext = Path(filename).suffix.lower()
    fn = _REGISTRY.get(ext)
    if fn is None:
        raise UnsupportedFormat(f"不支持的文件类型: {ext or '(无扩展名)'}；支持: {', '.join(supported_extensions())}")
    doc = fn(data, filename)
    if not doc.title:
        doc.title = Path(filename).stem
    if not any(b.text.strip() or b.rows for b in doc.blocks):
        raise IngestionError("文档中没有可提取的文本（扫描件请先 OCR，或注册 OCR 解析器）")
    return doc


def parse_file(path: str | Path, filename: str | None = None) -> ParsedDocument:
    p = Path(path)
    return parse_bytes(p.read_bytes(), filename or p.name)


# ----------------------------------------------------------------------
def decode_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


# ---------------------------- txt / md ---------------------------------
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_MD_FENCE = re.compile(r"^\s*(```|~~~)")
_MD_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def parse_text(data: bytes, filename: str) -> ParsedDocument:
    text = decode_text(data).replace("\r\n", "\n").replace("\r", "\n")
    blocks = [Block("paragraph", p.strip()) for p in re.split(r"\n\s*\n", text) if p.strip()]
    faq_like = sum(1 for b in blocks if re.match(r"^\s*(Q\d*\s*[:：.、)]|问题?\s*\d*\s*[:：])", b.text, re.I))
    return ParsedDocument(blocks=blocks, doc_type_hint="faq" if faq_like >= 2 else "")


def parse_markdown(data: bytes, filename: str) -> ParsedDocument:
    lines = decode_text(data).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[Block] = []
    title = ""
    para: list[str] = []
    i = 0

    def flush() -> None:
        if para:
            blocks.append(Block("paragraph", "\n".join(para).strip()))
            para.clear()

    while i < len(lines):
        line = lines[i]
        if _MD_FENCE.match(line):
            flush()
            fence = _MD_FENCE.match(line).group(1)
            code: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(fence):
                code.append(lines[i])
                i += 1
            blocks.append(Block("code", "\n".join(code)))
            i += 1
            continue
        m = _MD_HEADING.match(line)
        if m:
            flush()
            level, text = len(m.group(1)), m.group(2).strip()
            if level == 1 and not title:
                title = text
            blocks.append(Block("heading", text, level=level))
            i += 1
            continue
        if line.strip().startswith("|") and i + 1 < len(lines) and _MD_TABLE_SEP.match(lines[i + 1]):
            flush()
            rows = [_split_md_row(line)]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_split_md_row(lines[i]))
                i += 1
            blocks.append(Block("table", rows=rows))
            continue
        if not line.strip():
            flush()
        else:
            para.append(line)
        i += 1
    flush()
    return ParsedDocument(title=title, blocks=blocks)


def _split_md_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


# ------------------------------- html ----------------------------------
class _HTMLBlocks(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "noscript", "head", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self.title = ""
        self._skip = 0
        self._buf: list[str] = []
        self._tag: str | None = None
        self._in_title = False
        self._rows: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._pre = False

    def _flush(self) -> None:
        text = "".join(self._buf)
        self._buf = []
        tag, self._tag = self._tag, None
        if not text.strip():
            return
        if tag and tag[0] == "h" and tag[1:].isdigit():
            self.blocks.append(Block("heading", " ".join(text.split()), level=int(tag[1:])))
        elif tag == "pre":
            self.blocks.append(Block("code", text.strip("\n")))
        else:
            self.blocks.append(Block("paragraph", " ".join(text.split())))

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
            return
        if self._skip:
            return
        if tag == "title":
            self._in_title = True
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote"}:
            self._flush()
            self._tag = tag
            self._pre = tag == "pre"
        elif tag == "br":
            self._buf.append("\n" if self._pre else " ")
        elif tag == "table":
            self._flush()
            self._rows = []
        elif tag == "tr" and self._rows is not None:
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag == "title":
            self._in_title = False
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "blockquote"}:
            self._flush()
            self._pre = False
        elif tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None and self._rows is not None:
            if any(c for c in self._row):
                self._rows.append(self._row)
            self._row = None
        elif tag == "table" and self._rows is not None:
            if self._rows:
                self.blocks.append(Block("table", rows=self._rows))
            self._rows = None

    def handle_data(self, data):
        if self._skip:
            return
        if self._in_title:
            self.title += data
        elif self._cell is not None:
            self._cell.append(data)
        else:
            if self._tag is None and data.strip():
                self._tag = "p"
            self._buf.append(data)

    def close(self):
        super().close()
        self._flush()


def parse_html(data: bytes, filename: str) -> ParsedDocument:
    p = _HTMLBlocks()
    p.feed(decode_text(data))
    p.close()
    title = " ".join(p.title.split())
    first_h1 = next((b.text for b in p.blocks if b.kind == "heading" and b.level == 1), "")
    return ParsedDocument(title=first_h1 or title, blocks=p.blocks)


# ------------------------------ csv / xlsx ------------------------------
def parse_csv(data: bytes, filename: str) -> ParsedDocument:
    text = decode_text(data)
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(text), dialect) if any(c.strip() for c in r)]
    title = Path(filename).stem
    return ParsedDocument(
        title=title, doc_type_hint="table", blocks=[Block("heading", title, level=1), Block("table", rows=rows)]
    )


def parse_xlsx(data: bytes, filename: str) -> ParsedDocument:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:  # pragma: no cover
        raise UnsupportedFormat("解析 xlsx 需要安装 openpyxl（pip install 'rag-engine[parsers]'）") from exc
    wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    blocks: list[Block] = []
    for ws in wb.worksheets:
        rows = []
        for r in ws.iter_rows(values_only=True):
            cells = ["" if c is None else str(c).strip() for c in r]
            if any(cells):
                rows.append(cells)
        if rows:
            blocks.append(Block("heading", ws.title, level=1))
            blocks.append(Block("table", rows=rows))
    wb.close()
    return ParsedDocument(title=Path(filename).stem, doc_type_hint="table", blocks=blocks)


# -------------------------------- docx ----------------------------------
def parse_docx(data: bytes, filename: str) -> ParsedDocument:
    try:
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover
        raise UnsupportedFormat("解析 docx 需要安装 python-docx（pip install 'rag-engine[parsers]'）") from exc
    d = docx.Document(io.BytesIO(data))
    blocks: list[Block] = []
    title = ""
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, d)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            m = re.search(r"(\d+)$", style)
            if style.lower() == "title":
                title = title or text
                blocks.append(Block("heading", text, level=1))
            elif style.lower().startswith("heading") or style.startswith("标题"):
                blocks.append(Block("heading", text, level=int(m.group(1)) if m else 1))
            else:
                blocks.append(Block("paragraph", text))
        elif tag == "tbl":
            table = Table(child, d)
            rows: list[list[str]] = []
            for r in table.rows:
                cells: list[str] = []
                prev = None
                for c in r.cells:
                    if c._tc is prev:  # 合并单元格会重复返回同一个单元格
                        continue
                    prev = c._tc
                    cells.append(" ".join(c.text.split()))
                if any(cells):
                    rows.append(cells)
            if rows:
                blocks.append(Block("table", rows=rows))
    return ParsedDocument(title=title, blocks=blocks)


# --------------------------------- pdf ----------------------------------
_PARA_END = re.compile(r"[。！？；.!?;:：]\s*$")


def parse_pdf(data: bytes, filename: str) -> ParsedDocument:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise UnsupportedFormat("解析 pdf 需要安装 pypdf（pip install 'rag-engine[parsers]'）") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "") for p in reader.pages]
    except Exception as exc:
        raise IngestionError(f"PDF 解析失败: {exc}") from exc
    page_lines = [[ln.rstrip() for ln in t.replace("\r", "").split("\n")] for t in pages]
    _strip_repeated_edges(page_lines)
    blocks: list[Block] = []
    for pno, lines in enumerate(page_lines, start=1):
        cur: list[str] = []
        lens = [len(x) for x in lines if x.strip()]
        median = sorted(lens)[len(lens) // 2] if lens else 0

        def flush() -> None:
            if cur:
                joined = _join_lines(cur)
                if joined.strip():
                    blocks.append(Block("paragraph", joined, page=pno))
                cur.clear()

        for ln in lines:
            if not ln.strip():
                flush()
                continue
            cur.append(ln.strip())
            if _PARA_END.search(ln) and len(ln.strip()) < 0.6 * median:
                flush()
        flush()
    return ParsedDocument(blocks=blocks, metadata={"pages": len(pages)})


def _join_lines(lines: list[str]) -> str:
    out = lines[0]
    for ln in lines[1:]:
        if re.search(r"[\u3400-\u9fff]$", out) or re.match(r"^[\u3400-\u9fff]", ln):
            out += ln
        else:
            out += " " + ln
    return out


def _strip_repeated_edges(page_lines: list[list[str]], edge: int = 2) -> None:
    """删除在多数页首/页尾重复出现的页眉页脚、纯页码行。"""
    n = len(page_lines)
    if n < 3:
        return
    counts: dict[str, int] = {}
    for lines in page_lines:
        nonblank = [x.strip() for x in lines if x.strip()]
        if len(nonblank) <= 2 * edge + 1:  # 页面行数太少时无法区分页眉页脚与正文，保守不处理
            continue
        seen = set(nonblank[:edge] + nonblank[-edge:])
        for s in seen:
            norm = re.sub(r"\d+", "#", s)
            counts[norm] = counts.get(norm, 0) + 1
    threshold = max(3, int(n * 0.5))
    repeated = {k for k, v in counts.items() if v >= threshold}
    for lines in page_lines:
        nonblank_idx = [i for i, x in enumerate(lines) if x.strip()]
        if len(nonblank_idx) <= 2 * edge + 1:
            continue
        edges = set(nonblank_idx[:edge] + nonblank_idx[-edge:])
        for i in sorted(edges, reverse=True):
            if re.sub(r"\d+", "#", lines[i].strip()) in repeated:
                lines.pop(i)


register_parser(".txt", parse_text)
register_parser(".md", parse_markdown)
register_parser(".markdown", parse_markdown)
register_parser(".html", parse_html)
register_parser(".htm", parse_html)
register_parser(".csv", parse_csv)
register_parser(".tsv", parse_csv)
register_parser(".xlsx", parse_xlsx)
register_parser(".docx", parse_docx)
register_parser(".pdf", parse_pdf)
