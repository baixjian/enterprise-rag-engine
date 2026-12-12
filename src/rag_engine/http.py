"""带重试的 JSON HTTP 调用（Embedding / Rerank / LLM 共用）。"""
from __future__ import annotations

import logging
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter

from .errors import UpstreamError

log = logging.getLogger("rag.http")

_RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class JsonClient:
    def __init__(self, *, api_key: str = "", timeout_s: float = 30.0, max_retries: int = 2, pool_size: int = 32, name: str = "upstream"):
        self.timeout_s = timeout_s
        self.max_retries = max(0, max_retries)
        self.name = name
        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"

    def post(self, url: str, payload: dict[str, Any]) -> Any:
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._session.post(url, json=payload, headers=self._headers, timeout=self.timeout_s)
            except requests.RequestException as exc:
                last = exc
                log.warning("%s request failed (attempt %d): %s", self.name, attempt + 1, exc)
            else:
                if resp.status_code < 300:
                    try:
                        return resp.json()
                    except ValueError as exc:
                        raise UpstreamError(f"{self.name} 返回了非 JSON 响应") from exc
                if resp.status_code not in _RETRY_STATUS:
                    raise UpstreamError(f"{self.name} 返回 HTTP {resp.status_code}: {resp.text[:300]}")
                last = UpstreamError(f"{self.name} 返回 HTTP {resp.status_code}")
                log.warning("%s HTTP %d (attempt %d)", self.name, resp.status_code, attempt + 1)
            if attempt < self.max_retries:
                time.sleep(min(0.2 * (2**attempt), 2.0))
        raise UpstreamError(f"{self.name} 调用失败: {last}") from last

    def close(self) -> None:
        self._session.close()
