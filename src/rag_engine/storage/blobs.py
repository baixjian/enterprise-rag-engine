"""原始文件存储。本地目录实现（Docker 中 API 与 Worker 共享同一个 volume）。

扩展：实现 BlobStore 接口即可接入 S3 / MinIO / OSS（save 返回可被 open 读取的 key）。
"""
from __future__ import annotations

import os
import re
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO

from ..errors import PayloadTooLarge


def safe_filename(name: str) -> str:
    name = os.path.basename(name or "file").replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "_", name, flags=re.UNICODE).strip("._") or "file"
    return name[:120]


class BlobStore(ABC):
    @abstractmethod
    def save(self, tenant_id: str, filename: str, fileobj: BinaryIO, max_bytes: int) -> str: ...

    @abstractmethod
    def read(self, key: str) -> bytes: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...


class LocalBlobStore(BlobStore):
    def __init__(self, root: str):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if self.root not in p.parents and p != self.root:
            raise ValueError("非法的 blob key")
        return p

    def save(self, tenant_id: str, filename: str, fileobj: BinaryIO, max_bytes: int) -> str:
        key = f"{tenant_id}/{uuid.uuid4().hex}_{safe_filename(filename)}"
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        try:
            with open(path, "wb") as out:
                while True:
                    buf = fileobj.read(1024 * 1024)
                    if not buf:
                        break
                    written += len(buf)
                    if written > max_bytes:
                        raise PayloadTooLarge(f"文件超过大小上限 {max_bytes // (1024 * 1024)} MB")
                    out.write(buf)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return key

    def read(self, key: str) -> bytes:
        return self._resolve(key).read_bytes()

    def delete(self, key: str) -> None:
        if key:
            self._resolve(key).unlink(missing_ok=True)
