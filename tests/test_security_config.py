import time
import unittest

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from rag_engine.config import AuthConfig, Settings, load_settings
from rag_engine.errors import AuthenticationError, ConfigError, PermissionDenied, ValidationError
from rag_engine.models import Identity
from rag_engine.security.auth import Authenticator
from rag_engine.security.filters import SearchFilter, doc_scope_expr, validate_id


class FilterTests(unittest.TestCase):
    def test_expr_contains_tenant_acl_and_status(self):
        f = SearchFilter.for_identity(Identity("t1", "u1", ("dept:hr",), 2), ["kb1", "kb2"])
        e = f.to_milvus_expr()
        self.assertIn('tenant_id == "t1"', e)
        self.assertIn('status == "active"', e)
        self.assertIn("access_level <= 2", e)
        self.assertIn('array_contains_any(acl_groups, ["dept:hr", "public", "user:u1"])', e)
        self.assertIn('kb_id in ["kb1", "kb2"]', e)

    def test_injection_rejected(self):
        for bad in ['kb" or tenant_id != "x', "kb'1", "a b", "kb\\", "kb)", "", "x" * 200]:
            with self.assertRaises(ValidationError, msg=bad):
                SearchFilter.for_identity(Identity("t1", "u1"), [bad])
        with self.assertRaises(ValidationError):
            doc_scope_expr("t1", 'd" or 1==1 or "')
        with self.assertRaises(ValidationError):
            SearchFilter.for_identity(Identity('t1" or "1"=="1', "u"))

    def test_unicode_ids_allowed(self):
        self.assertEqual(validate_id("财务部", "g"), "财务部")

    def test_allows_semantics(self):
        f = SearchFilter.for_identity(Identity("t1", "u1", ("dept:hr",), 1))
        base = dict(tenant_id="t1", kb_id="kb", status="active", access_level=0, acl_groups=["public"])
        self.assertTrue(f.allows(**base))
        self.assertFalse(f.allows(**{**base, "tenant_id": "t2"}))
        self.assertFalse(f.allows(**{**base, "status": "pending"}))
        self.assertFalse(f.allows(**{**base, "access_level": 2}))
        self.assertFalse(f.allows(**{**base, "acl_groups": ["dept:fin"]}))
        self.assertTrue(f.allows(**{**base, "acl_groups": ["dept:hr"]}))
        self.assertTrue(f.allows(**{**base, "acl_groups": ["user:u1"]}))

    def test_no_principals_matches_nothing(self):
        f = SearchFilter(tenant_id="t", principals=(), max_access_level=0)
        self.assertIn("access_level < 0", f.to_milvus_expr())
        self.assertFalse(f.allows(tenant_id="t", kb_id="k", status="active", access_level=0, acl_groups=["public"]))


class AuthTests(unittest.TestCase):
    def test_dev_header(self):
        a = Authenticator(AuthConfig(mode="dev_header"), "dev")
        i = a.authenticate({"X-Tenant-ID": "t", "X-User-ID": "u", "X-Groups": "a, b", "X-Roles": "rag_admin", "X-Clearance": "3"})
        self.assertEqual((i.tenant_id, i.groups, i.clearance, i.roles), ("t", ("a", "b"), 3, ("rag_admin",)))
        with self.assertRaises(AuthenticationError):
            a.authenticate({"X-User-ID": "u"})
        with self.assertRaises(AuthenticationError):
            a.authenticate({"X-Tenant-ID": 't"x', "X-User-ID": "u"})

    def test_dev_header_forbidden_in_prod(self):
        with self.assertRaises(ConfigError):
            Authenticator(AuthConfig(mode="dev_header"), "prod")

    def test_invalid_group_dropped_and_bad_clearance(self):
        a = Authenticator(AuthConfig(mode="dev_header"), "dev")
        i = a.authenticate({"X-Tenant-ID": "t", "X-User-ID": "u", "X-Groups": 'ok,bad"group', "X-Clearance": "abc"})
        self.assertEqual(i.groups, ("ok",))
        self.assertEqual(i.clearance, 0)

    def _tok(self, key, alg="HS256", **over):
        claims = {"sub": "u1", "tenant_id": "t1", "groups": ["dept:x"], "roles": ["kb_writer"], "clearance": 2, "exp": int(time.time()) + 60}
        claims.update(over)
        return jwt.encode({k: v for k, v in claims.items() if v is not None}, key, algorithm=alg)

    def test_jwt_hs256(self):
        a = Authenticator(AuthConfig(mode="jwt", jwt_key="s3cret-s3cret-s3cret-s3cret-0000"), "prod")
        i = a.authenticate({"Authorization": "Bearer " + self._tok("s3cret-s3cret-s3cret-s3cret-0000")})
        self.assertEqual((i.tenant_id, i.user_id, i.groups, i.clearance, i.roles), ("t1", "u1", ("dept:x",), 2, ("kb_writer",)))
        a.require_writer(i)
        with self.assertRaises(PermissionDenied):
            a.require_admin(i)

    def test_jwt_rejections(self):
        key = "s3cret-s3cret-s3cret-s3cret-0000"
        a = Authenticator(AuthConfig(mode="jwt", jwt_key=key, jwt_audience="rag", jwt_issuer="sso"), "prod")
        good = self._tok(key, aud="rag", iss="sso")
        self.assertEqual(a.authenticate({"authorization": "Bearer " + good}).tenant_id, "t1")
        for name, hdr in {
            "missing": {},
            "not bearer": {"Authorization": "Basic abc"},
            "wrong key": {"Authorization": "Bearer " + self._tok("x" * 40, aud="rag", iss="sso")},
            "expired": {"Authorization": "Bearer " + self._tok(key, aud="rag", iss="sso", exp=int(time.time()) - 600)},
            "wrong aud": {"Authorization": "Bearer " + self._tok(key, aud="other", iss="sso")},
            "wrong iss": {"Authorization": "Bearer " + self._tok(key, aud="rag", iss="evil")},
            "no tenant": {"Authorization": "Bearer " + self._tok(key, aud="rag", iss="sso", tenant_id=None)},
            "no exp": {"Authorization": "Bearer " + jwt.encode({"sub": "u", "tenant_id": "t", "aud": "rag", "iss": "sso"}, key, algorithm="HS256")},
        }.items():
            with self.assertRaises(AuthenticationError, msg=name):
                a.authenticate(hdr)

    def test_jwt_alg_none_and_confusion_rejected(self):
        key = "s3cret-s3cret-s3cret-s3cret-0000"
        a = Authenticator(AuthConfig(mode="jwt", jwt_key=key, jwt_algorithms=["HS256"]), "prod")
        unsigned = jwt.encode({"sub": "u", "tenant_id": "t", "exp": int(time.time()) + 60}, None, algorithm="none")
        with self.assertRaises(AuthenticationError):
            a.authenticate({"Authorization": "Bearer " + unsigned})

    def test_jwt_rs256(self):
        priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pem_priv = priv.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        pem_pub = priv.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
        a = Authenticator(AuthConfig(mode="jwt", jwt_key=pem_pub, jwt_algorithms=["RS256"]), "prod")
        i = a.authenticate({"Authorization": "Bearer " + self._tok(pem_priv, "RS256")})
        self.assertEqual(i.user_id, "u1")


class IdentityTests(unittest.TestCase):
    def test_principals_and_fingerprint(self):
        i = Identity("t", "u", ("b", "a"))
        self.assertEqual(i.principals(), ("a", "b", "public", "user:u"))
        self.assertNotEqual(i.acl_fingerprint(), Identity("t", "u", ("a",)).acl_fingerprint())
        self.assertNotEqual(i.acl_fingerprint(), Identity("t2", "u", ("b", "a")).acl_fingerprint())
        self.assertNotEqual(i.acl_fingerprint(), Identity("t", "u", ("b", "a"), 1).acl_fingerprint())


class ConfigTests(unittest.TestCase):
    def test_env_overrides_and_types(self):
        s = load_settings(env={
            "RAG_ENV": "dev", "RAG_MILVUS__URI": "http://m:1", "RAG_AUTH__JWT_ALGORITHMS": "RS256, ES256",
            "RAG_RETRIEVAL__RERANK_MIN_SCORE": "0.25", "RAG_RETRIEVAL__CACHE_ENABLED": "false", "RAG_RETRIEVAL__FUSION_WEIGHTS": "0.7,0.3",
            "RAG_INGEST__MAX_FILE_MB": "7",
        })
        self.assertEqual(s.milvus.uri, "http://m:1")
        self.assertEqual(s.auth.jwt_algorithms, ["RS256", "ES256"])
        self.assertEqual(s.retrieval.rerank_min_score, 0.25)
        self.assertFalse(s.retrieval.cache_enabled)
        self.assertEqual(s.retrieval.fusion_weights, [0.7, 0.3])
        self.assertEqual(s.ingest.max_file_mb, 7)

    def test_yaml_then_env_precedence(self):
        import os
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as f:
            f.write("retrieval:\n  default_top_k: 5\n  rrf_k: 30\n")
        s = load_settings(f.name, env={"RAG_RETRIEVAL__RRF_K": "99"})
        os.unlink(f.name)
        self.assertEqual((s.retrieval.default_top_k, s.retrieval.rrf_k), (5, 99))

    def test_unknown_key_and_bad_value(self):
        with self.assertRaises(ConfigError):
            load_settings(env={"RAG_MILVUS__URL": "typo"})
        with self.assertRaises(ConfigError):
            load_settings(env={"RAG_INGEST__MAX_FILE_MB": "abc"})
        with self.assertRaises(ConfigError):
            load_settings("/nonexistent.yaml", env={})

    def test_validation_rules(self):
        s = Settings()
        self.assertEqual(s.validate(), [])
        s.env = "prod"
        with self.assertRaises(ConfigError) as cm:
            s.validate()
        msg = str(cm.exception)
        for part in ("auth.mode", "memory", "hash"):
            self.assertIn(part, msg)
        bad = Settings()
        bad.auth.jwt_algorithms = ["none"]
        with self.assertRaises(ConfigError):
            bad.validate()
        bad = Settings()
        bad.ingest.child_overlap = 999
        with self.assertRaises(ConfigError):
            bad.validate()

    def test_redaction(self):
        s = Settings()
        s.auth.jwt_key = "topsecret"
        s.embedding.api_key = "sk-xxx"
        s.database.url = "postgresql://rag:pw123@db:5432/rag"
        s.milvus.token = "root:Milvus"
        r = s.redacted()
        self.assertEqual(r["auth"]["jwt_key"], "***")
        self.assertEqual(r["embedding"]["api_key"], "***")
        self.assertEqual(r["milvus"]["token"], "***")
        self.assertNotIn("pw123", r["database"]["url"])
        self.assertEqual(r["retrieval"]["cache_ttl_s"], 300)  # *_s 不应被误脱敏


if __name__ == "__main__":
    unittest.main()
