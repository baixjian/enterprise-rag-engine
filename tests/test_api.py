"""HTTP 层测试（FastAPI TestClient）。依赖 fastapi + httpx；未安装时自动跳过。

安装：pip install -e ".[dev]"
"""
import json
import unittest

try:
    from fastapi.testclient import TestClient

    from rag_engine.api.app import create_app

    HAS_FASTAPI = True
except Exception:  # pragma: no cover
    HAS_FASTAPI = False

from .helpers import TRAVEL_MD, SALARY_MD, make_settings
from rag_engine.container import build_components

ADMIN = {"X-Tenant-ID": "t1", "X-User-ID": "admin", "X-Roles": "rag_admin"}
ALICE = {"X-Tenant-ID": "t1", "X-User-ID": "alice"}
FIN = {"X-Tenant-ID": "t1", "X-User-ID": "bob", "X-Groups": "dept:finance"}


@unittest.skipUnless(HAS_FASTAPI, "需要 fastapi 与 httpx")
class ApiTests(unittest.TestCase):
    def setUp(self):
        s = make_settings()
        self.client = TestClient(create_app(s, build_components(s)))

    def upload(self, text, name, headers=ADMIN, **form):
        data = {"kb_id": "kb", "wait": "true", **form}
        return self.client.post("/v1/documents", headers=headers, data=data, files={"file": (name, text.encode(), "text/markdown")})

    def test_health_and_metrics(self):
        self.assertEqual(self.client.get("/health/live").json()["status"], "ok")
        self.assertEqual(self.client.get("/health/ready").status_code, 200)
        self.client.post("/v1/retrieve", headers=ALICE, json={"query": "x"})
        body = self.client.get("/metrics").text
        self.assertIn("rag_http_requests_total", body)
        self.assertIn('route="/v1/retrieve"', body)

    def test_auth_required_and_request_id(self):
        r = self.client.post("/v1/retrieve", json={"query": "x"})
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.json()["error"]["code"], "unauthenticated")
        r = self.client.get("/v1/whoami", headers={**ALICE, "X-Request-ID": "abc123"})
        self.assertEqual(r.headers["X-Request-ID"], "abc123")
        self.assertEqual(r.json()["tenant_id"], "t1")

    def test_upload_retrieve_and_acl(self):
        r = self.upload(TRAVEL_MD, "travel.md")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["result"]["status"], "indexed")
        self.assertEqual(self.upload(SALARY_MD, "salary.md", acl_groups="dept:finance").status_code, 200)
        q = {"query": "绩效奖金如何核算", "top_k": 3}
        alice = self.client.post("/v1/retrieve", headers=ALICE, json=q).json()
        fin = self.client.post("/v1/retrieve", headers=FIN, json=q).json()
        self.assertNotIn("薪酬管理办法", [i["title"] for i in alice["items"]])
        self.assertIn("薪酬管理办法", [i["title"] for i in fin["items"]])
        self.assertIn("stages_ms", fin["trace"])

    def test_validation_and_permission_errors(self):
        self.assertEqual(self.client.post("/v1/retrieve", headers=ALICE, json={"query": ""}).status_code, 422)
        self.assertEqual(self.client.post("/v1/retrieve", headers=ALICE, json={"query": "x", "kb_ids": ['a"b']}).status_code, 400)
        self.assertEqual(self.upload(TRAVEL_MD, "t.md", headers=ALICE).status_code, 403)
        self.assertEqual(self.client.post("/v1/chat", headers=ALICE, json={"query": "x"}).status_code, 500)  # 未配置 LLM → config_error

    def test_document_endpoints(self):
        doc_id = self.upload(TRAVEL_MD, "travel.md").json()["doc_id"]
        self.assertEqual(self.client.get(f"/v1/documents/{doc_id}", headers=ALICE).json()["version"], 1)
        self.assertEqual(len(self.client.get("/v1/documents", headers=ALICE).json()["items"]), 1)
        r = self.client.put(f"/v1/documents/{doc_id}/acl", headers=ADMIN, json={"acl_groups": ["dept:finance"], "access_level": 0})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.client.get(f"/v1/documents/{doc_id}", headers=ALICE).status_code, 404)
        self.assertEqual(self.client.delete(f"/v1/documents/{doc_id}", headers=ADMIN).json()["deleted"], True)
        self.assertEqual(self.client.delete(f"/v1/documents/{doc_id}", headers=ADMIN).status_code, 404)

    def test_async_upload_and_job_status(self):
        r = self.upload(TRAVEL_MD, "travel.md", wait="false")
        self.assertEqual(r.status_code, 202)
        job_id = r.json()["job_id"]
        self.client.app.state.rag.c.queue.drain(timeout=10)
        job = self.client.get(f"/v1/jobs/{job_id}", headers=ADMIN).json()
        self.assertEqual(job["status"], "succeeded")
        self.assertNotIn("payload", job)

    def test_error_body_shape(self):
        r = self.client.get("/v1/documents/nope", headers=ALICE)
        body = json.loads(r.text)["error"]
        self.assertEqual(r.status_code, 404)
        self.assertEqual(set(body), {"code", "message", "details", "request_id"})


if __name__ == "__main__":
    unittest.main()
