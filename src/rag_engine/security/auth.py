"""身份认证：JWT（生产）与 dev_header（仅开发）。

生成的 Identity 是整个系统唯一可信的身份来源：tenant_id / groups / clearance 只能来自已验签的 token。
"""
from __future__ import annotations

import logging
from typing import Any, Mapping

from ..config import AuthConfig
from ..errors import AuthenticationError, ConfigError, PermissionDenied
from ..models import Identity
from .filters import SAFE_ID

log = logging.getLogger("rag.auth")


def _as_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(x).strip() for x in value if str(x).strip()]
    return [str(value)]


def _lower_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {k.lower(): v for k, v in headers.items()}


class Authenticator:
    def __init__(self, cfg: AuthConfig, env: str = "dev"):
        self.cfg = cfg
        if cfg.mode == "dev_header" and env == "prod":
            raise ConfigError("生产环境禁止 auth.mode=dev_header")
        if cfg.mode == "jwt":
            if not cfg.jwt_key:
                raise ConfigError("auth.mode=jwt 需要配置 auth.jwt_key")
            try:
                import jwt  # noqa: F401
            except ImportError as exc:  # pragma: no cover
                raise ConfigError("auth.mode=jwt 需要安装 PyJWT（pip install 'PyJWT[crypto]'）") from exc

    # ------------------------------------------------------------------
    def authenticate(self, headers: Mapping[str, str]) -> Identity:
        h = _lower_headers(headers)
        if self.cfg.mode == "dev_header":
            return self._from_dev_headers(h)
        return self._from_jwt(h)

    def require_writer(self, identity: Identity) -> None:
        if not identity.has_any_role(self.cfg.writer_roles):
            raise PermissionDenied("需要文档写入权限（writer/admin 角色）")

    def require_admin(self, identity: Identity) -> None:
        if not identity.has_any_role(self.cfg.admin_roles):
            raise PermissionDenied("需要管理员权限")

    # ------------------------------------------------------------------
    def _from_dev_headers(self, h: dict[str, str]) -> Identity:
        tenant = h.get("x-tenant-id", "")
        user = h.get("x-user-id", "")
        if not tenant or not user:
            raise AuthenticationError("dev_header 模式需要 X-Tenant-ID 与 X-User-ID")
        return self._make_identity(
            tenant, user, _as_list(h.get("x-groups")), h.get("x-clearance", "0"), _as_list(h.get("x-roles"))
        )

    def _from_jwt(self, h: dict[str, str]) -> Identity:
        import jwt

        auth = h.get("authorization", "")
        if not auth.lower().startswith("bearer "):
            raise AuthenticationError("缺少 Bearer Token")
        token = auth[7:].strip()
        options = {"require": ["exp"]}
        kwargs: dict[str, Any] = {
            "key": self.cfg.jwt_key,
            "algorithms": list(self.cfg.jwt_algorithms),
            "leeway": self.cfg.jwt_leeway_s,
            "options": options,
        }
        if self.cfg.jwt_audience:
            kwargs["audience"] = self.cfg.jwt_audience
        else:
            options["verify_aud"] = False
        if self.cfg.jwt_issuer:
            kwargs["issuer"] = self.cfg.jwt_issuer
        try:
            claims = jwt.decode(token, **kwargs)
        except jwt.PyJWTError as exc:
            raise AuthenticationError(f"Token 无效: {exc.__class__.__name__}") from exc
        c = self.cfg
        tenant = claims.get(c.claim_tenant)
        user = claims.get(c.claim_user)
        if not tenant or not user:
            raise AuthenticationError(f"Token 缺少 {c.claim_tenant}/{c.claim_user} 声明")
        return self._make_identity(
            str(tenant),
            str(user),
            _as_list(claims.get(c.claim_groups)),
            claims.get(c.claim_clearance, 0),
            _as_list(claims.get(c.claim_roles)),
        )

    def _make_identity(self, tenant: str, user: str, groups: list[str], clearance: Any, roles: list[str]) -> Identity:
        if not SAFE_ID.match(tenant) or not SAFE_ID.match(user):
            raise AuthenticationError("tenant_id/user_id 含有非法字符")
        safe_groups = []
        for g in groups:
            if SAFE_ID.match(g):
                safe_groups.append(g)
            else:  # 丢弃非法组名只会缩小权限，是安全方向
                log.warning("dropping invalid group claim", extra={"group": g[:64]})
        try:
            level = int(clearance)
        except (TypeError, ValueError):
            level = 0
        return Identity(
            tenant_id=tenant,
            user_id=user,
            groups=tuple(sorted(set(safe_groups))),
            clearance=max(level, 0),
            roles=tuple(sorted(set(roles))),
        )
