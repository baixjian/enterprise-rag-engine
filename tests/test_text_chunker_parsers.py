import io
import unittest

from rag_engine.ingestion.chunker import ChunkerConfig, chunk_document
from rag_engine.ingestion.cleaner import clean_document, clean_text
from rag_engine.ingestion.parsers import parse_bytes
from rag_engine.errors import IngestionError, UnsupportedFormat
from rag_engine.text.tokenizer import estimate_tokens, keywords, tokenize

LONG = "\n\n".join(f"补充说明{i}：" + "这是一段用于测试切分的较长文本，" * 30 for i in range(6))
DOC = f"""# 差旅管理制度

## 第二章 住宿标准
### 2.1 国内住宿
| 职级 | 一线城市 | 其他城市 |
|---|---|---|
| 员工 | 600 | 400 |
| 经理 | 800 | 500 |

### 2.2 海外住宿
海外出差住宿标准按目的地城市分级。

{LONG}
"""


class TokenizerTests(unittest.TestCase):
    def test_cjk_bigrams_and_identifiers(self):
        self.assertEqual(tokenize("出差住宿"), ["出差", "差住", "住宿"])
        toks = tokenize("错误 ERR-4021 v1.2")
        self.assertIn("err-4021", toks)
        self.assertIn("err", toks)
        self.assertIn("4021", toks)

    def test_estimate_tokens_and_keywords(self):
        self.assertEqual(estimate_tokens("你好世界"), 4)
        self.assertGreater(estimate_tokens("hello world foo"), 3)
        self.assertEqual(estimate_tokens(""), 0)
        self.assertNotIn("the", keywords("the travel policy"))


class ParserTests(unittest.TestCase):
    def test_markdown_structure(self):
        doc = parse_bytes(DOC.encode(), "a.md")
        kinds = [b.kind for b in doc.blocks]
        self.assertEqual(doc.title, "差旅管理制度")
        self.assertIn("table", kinds)
        self.assertEqual(sum(1 for k in kinds if k == "heading"), 4)
        table = next(b for b in doc.blocks if b.kind == "table")
        self.assertEqual(table.rows[0], ["职级", "一线城市", "其他城市"])
        self.assertEqual(len(table.rows), 3)

    def test_html(self):
        html = b"<html><head><title>T</title><style>x{}</style></head><body><nav>menu</nav><h1>Guide</h1><p>Hello <b>world</b></p><table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table><script>bad()</script></body></html>"
        doc = parse_bytes(html, "g.html")
        self.assertEqual(doc.title, "Guide")
        texts = " ".join(b.text for b in doc.blocks)
        self.assertNotIn("menu", texts)
        self.assertNotIn("bad()", texts)
        self.assertIn("Hello world", texts)
        self.assertEqual(next(b for b in doc.blocks if b.kind == "table").rows, [["a", "b"], ["1", "2"]])

    def test_csv_gb18030_and_faq_detection(self):
        doc = parse_bytes("姓名,部门\n张三,财务\n".encode("gb18030"), "s.csv")
        self.assertEqual(doc.doc_type_hint, "table")
        self.assertEqual(doc.blocks[1].rows[1], ["张三", "财务"])
        faq = parse_bytes("Q: 甲？\nA: 乙。\n\nQ: 丙？\nA: 丁。".encode(), "f.txt")
        self.assertEqual(faq.doc_type_hint, "faq")

    def test_unsupported_and_empty(self):
        with self.assertRaises(UnsupportedFormat):
            parse_bytes(b"x", "a.exe")
        with self.assertRaises(IngestionError):
            parse_bytes(b"   \n  ", "a.txt")

    def test_docx_roundtrip(self):
        import docx

        d = docx.Document()
        d.add_heading("制度", level=1)
        d.add_heading("第一章", level=2)
        d.add_paragraph("正文内容在这里。")
        t = d.add_table(rows=2, cols=2)
        t.cell(0, 0).text, t.cell(0, 1).text, t.cell(1, 0).text, t.cell(1, 1).text = "职级", "标准", "员工", "600"
        buf = io.BytesIO()
        d.save(buf)
        parsed = parse_bytes(buf.getvalue(), "x.docx")
        self.assertEqual([b.kind for b in parsed.blocks], ["heading", "heading", "paragraph", "table"])
        self.assertEqual(parsed.blocks[1].level, 2)
        self.assertEqual(parsed.blocks[3].rows, [["职级", "标准"], ["员工", "600"]])

    def test_xlsx(self):
        from openpyxl import Workbook

        wb = Workbook()
        ws = wb.active
        ws.title = "价格表"
        ws.append(["商品", "价格"])
        ws.append(["苹果", 5])
        buf = io.BytesIO()
        wb.save(buf)
        doc = parse_bytes(buf.getvalue(), "p.xlsx")
        self.assertEqual(doc.doc_type_hint, "table")
        self.assertEqual(doc.blocks[1].rows, [["商品", "价格"], ["苹果", "5"]])

    def test_pdf_text_extraction_and_header_footer_removal(self):
        def pdf_with_pages(pages):
            objs = []
            n_pages = len(pages)
            kids = " ".join(f"{3 + i * 2} 0 R" for i in range(n_pages))
            objs.append("<< /Type /Catalog /Pages 2 0 R >>")
            objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>")
            font_id = 3 + n_pages * 2
            for i, lines in enumerate(pages):
                content = "BT /F1 12 Tf 14 TL 50 750 Td " + " T* ".join(f"({ln}) Tj" for ln in lines) + " ET"
                objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + i * 2} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>")
                objs.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
            objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
            out, offsets = "%PDF-1.4\n", []
            for i, o in enumerate(objs, start=1):
                offsets.append(len(out))
                out += f"{i} 0 obj\n{o}\nendobj\n"
            xref = len(out)
            out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offsets)
            out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
            return out.encode("latin-1")

        pages = [["ACME Confidential"] + [f"Section {i}.{j} describes travel policy item {i * 10 + j}." for j in range(1, 7)] + [f"Page {i}"] for i in range(1, 5)]
        doc = parse_bytes(pdf_with_pages(pages), "r.pdf")
        text = " ".join(b.text for b in doc.blocks)
        self.assertIn("travel policy", text)
        self.assertNotIn("ACME Confidential", text)
        self.assertTrue(all(b.page for b in doc.blocks))


class CleanerTests(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean_text("a\x00b  \t c\n\n\n\nd"), "ab c\n\nd")
        doc = parse_bytes("第一段\n\n- 3 -\n\n第一段\n\n第一段".encode(), "a.txt")
        doc = clean_document(doc)
        self.assertEqual([b.text for b in doc.blocks], ["第一段"])  # 页码行删除、连续重复合并


class ChunkerTests(unittest.TestCase):
    def setUp(self):
        self.cfg = ChunkerConfig(child_tokens=200, child_overlap=30, parent_tokens=600)
        self.plan = chunk_document(clean_document(parse_bytes(DOC.encode(), "a.md")), self.cfg)

    def test_children_bounded_and_have_parents(self):
        self.assertGreater(len(self.plan.chunks), 3)
        for c in self.plan.chunks:
            self.assertLessEqual(estimate_tokens(c.text), int(self.cfg.child_tokens * 1.3))
            self.assertLess(c.parent_index, len(self.plan.parents))
            self.assertTrue(c.indexed_text.startswith(c.title_path))
        self.assertEqual([c.index for c in self.plan.chunks], list(range(len(self.plan.chunks))))

    def test_title_path_and_table_kept(self):
        paths = {c.title_path for c in self.plan.chunks}
        self.assertIn("差旅管理制度 > 第二章 住宿标准 > 2.1 国内住宿", paths)
        table_chunk = next(c for c in self.plan.chunks if "600" in c.text)
        self.assertIn("| 职级 |", table_chunk.text)

    def test_overlap_between_adjacent_children(self):
        long_sec = [c for c in self.plan.chunks if c.title_path.endswith("2.2 海外住宿")]
        self.assertGreater(len(long_sec), 2)
        shared = sum(1 for a, b in zip(long_sec, long_sec[1:]) if set(a.text.split("\n\n")) & set(b.text.split("\n\n")))
        self.assertGreater(shared, 0)

    def test_no_prefix_option(self):
        cfg = ChunkerConfig(context_prefix=False)
        plan = chunk_document(parse_bytes(DOC.encode(), "a.md"), cfg)
        self.assertTrue(all(c.indexed_text == c.text for c in plan.chunks))

    def test_faq_and_table_strategies(self):
        faq = chunk_document(parse_bytes("Q: 如何报销？\nA: 登录系统提交。\n\nQ: 多久到账？\nA: 5个工作日。".encode(), "f.txt"), ChunkerConfig())
        self.assertEqual([c.text for c in faq.chunks], ["问：如何报销？\n答：登录系统提交。", "问：多久到账？\n答：5个工作日。"])
        tbl = chunk_document(parse_bytes("姓名,部门\n张三,财务\n李四,人事".encode(), "s.csv"), ChunkerConfig())
        self.assertIn("姓名: 张三; 部门: 财务", tbl.chunks[0].text)

    def test_oversize_table_splits_with_header(self):
        rows = "\n".join(f"| 员工{i} | {i * 100} |" for i in range(80))
        md = f"# T\n\n| 姓名 | 金额 |\n|---|---|\n{rows}\n"
        plan = chunk_document(parse_bytes(md.encode(), "t.md"), ChunkerConfig(child_tokens=120, child_overlap=10, parent_tokens=400))
        self.assertGreater(len(plan.chunks), 2)
        self.assertTrue(all("| 姓名 | 金额 |" in c.text for c in plan.chunks))

    def test_dedupes_identical_chunks(self):
        md = "# T\n\n## A\n相同内容。\n\n## A\n相同内容。\n"
        plan = chunk_document(parse_bytes(md.encode(), "t.md"), ChunkerConfig())
        self.assertEqual(len(plan.chunks), 1)


if __name__ == "__main__":
    unittest.main()
