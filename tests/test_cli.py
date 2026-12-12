import contextlib
import io
import os
import tempfile
import time
import unittest
from unittest import mock

import jwt

from rag_engine.cli import SAMPLE_DIR, build_parser, main


def run(argv, env=None):
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.dict(os.environ, env or {}, clear=False), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def test_demo_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd()
            os.chdir(d)
            try:
                code, out, err = run(["demo"])
            finally:
                os.chdir(cwd)
        self.assertEqual(code, 0, err)
        self.assertIn("权限隔离", out)
        self.assertIn("hybrid_rerank", out)
        self.assertIn("差旅管理制度", out)
        line = next(x for x in out.splitlines() if x.strip().startswith("alice"))
        self.assertNotIn("薪酬", line)
        line = next(x for x in out.splitlines() if x.strip().startswith("bob"))
        self.assertIn("薪酬", line)

    def test_ingest_directory_and_unknown_file(self):
        with tempfile.TemporaryDirectory() as d:
            env = {"RAG_DATABASE__URL": "sqlite://", "RAG_INGEST__UPLOAD_DIR": d}
            code, out, err = run(["ingest", str(SAMPLE_DIR / "docs"), "--tenant", "t", "--kb", "kb"], env)
            self.assertEqual(code, 0, err)
            self.assertEqual(sum(1 for x in out.splitlines() if x.startswith("indexed")), 6)
            bad = os.path.join(d, "x.exe")
            open(bad, "wb").write(b"zz")
            code, out, err = run(["ingest", bad, "--tenant", "t", "--kb", "kb"], env)
            self.assertEqual(code, 1)
            self.assertIn("unsupported_format", err)

    def test_token_command_roundtrip(self):
        env = {"RAG_AUTH__JWT_KEY": "k" * 40}
        code, out, err = run(["token", "--tenant", "t1", "--user", "u1", "--groups", "a,b", "--roles", "rag_admin", "--clearance", "2", "--ttl", "60"], env)
        self.assertEqual(code, 0, err)
        claims = jwt.decode(out.strip(), "k" * 40, algorithms=["HS256"])
        self.assertEqual((claims["tenant_id"], claims["sub"], claims["groups"], claims["roles"], claims["clearance"]), ("t1", "u1", ["a", "b"], ["rag_admin"], 2))
        self.assertGreater(claims["exp"], time.time())
        with mock.patch.dict(os.environ, {"RAG_AUTH__JWT_KEY": ""}):
            self.assertEqual(run(["token", "--tenant", "t", "--user", "u"], {"RAG_AUTH__JWT_KEY": ""})[0], 2)

    def test_parser_and_errors(self):
        p = build_parser()
        self.assertEqual(p.parse_args(["search", "q", "--tenant", "t", "--mode", "dense"]).mode, "dense")
        with self.assertRaises(SystemExit):
            p.parse_args(["search", "q"])  # 缺少 --tenant
        code, _, err = run(["init"], {"RAG_ENV": "prod", "RAG_DATABASE__URL": "sqlite://"})
        self.assertEqual(code, 1)
        self.assertIn("config_error", err)

    def test_reindex_requires_milvus(self):
        code, _, err = run(["reindex", "--collection", "c2"], {"RAG_DATABASE__URL": "sqlite://"})
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
