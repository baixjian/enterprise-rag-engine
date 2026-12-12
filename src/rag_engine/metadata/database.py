"""极薄的 DB-API 封装：同一套 SQL 同时支持 SQLite（开发/小规模）与 PostgreSQL（生产，psycopg3）。

约定：SQL 使用 `?` 占位符（PostgreSQL 下自动换成 %s）；JSON/列表以 TEXT 存储；时间戳为整数秒。
单连接 + 锁：元数据访问量小（每次检索 1~2 次点查）。高并发请在前面放 PgBouncer 或自行替换为连接池。
"""
from __future__ import annotations

import logging
import re
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from ..errors import ConfigError

log = logging.getLogger("rag.db")


class Database:
    def __init__(self, url: str):
        self.url = url
        self._lock = threading.RLock()
        self._conn: Any = None
        self._pg = False
        if url.startswith("sqlite:"):
            path = re.sub(r"^sqlite:/{2,3}", "", url) if url != "sqlite://" else ":memory:"
            if path in {"", ":memory:"}:
                path = ":memory:"
            else:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._path = path
        elif url.startswith(("postgresql:", "postgres:")):
            self._pg = True
        else:
            raise ConfigError(f"不支持的 database.url: {url.split('://')[0]}://...")
        self._connect()

    # ------------------------------------------------------------------
    @property
    def dialect(self) -> str:
        return "postgresql" if self._pg else "sqlite"

    def _connect(self) -> None:
        if self._pg:
            try:
                import psycopg
                from psycopg.rows import dict_row
            except ImportError as exc:  # pragma: no cover
                raise ConfigError("PostgreSQL 需要 psycopg: pip install 'rag-engine[postgres]'") from exc
            self._conn = psycopg.connect(self.url, autocommit=True, row_factory=dict_row)
        else:
            self._conn = sqlite3.connect(self._path, check_same_thread=False, isolation_level=None)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys=ON")
            if self._path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA busy_timeout=5000")

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self._pg else sql

    def _run(self, fn):
        with self._lock:
            try:
                return fn()
            except Exception as exc:
                if self._pg and exc.__class__.__name__ in {"OperationalError", "InterfaceError"}:
                    log.warning("postgres connection lost, reconnecting: %s", exc)
                    self._connect()
                    return fn()
                raise

    # ------------------------------------------------------------------
    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        def go():
            cur = self._conn.execute(self._sql(sql), tuple(params))
            return cur.rowcount

        return self._run(go)

    def executemany(self, sql: str, rows: Sequence[Sequence[Any]]) -> None:
        if not rows:
            return

        def go():
            if self._pg:
                with self._conn.cursor() as cur:
                    cur.executemany(self._sql(sql), [tuple(r) for r in rows])
            else:
                self._conn.executemany(sql, [tuple(r) for r in rows])

        self._run(go)

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        def go():
            cur = self._conn.execute(self._sql(sql), tuple(params))
            return [dict(r) for r in cur.fetchall()]

        return self._run(go)

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """串行化的事务块（进程内加锁；PG 使用显式 BEGIN/COMMIT）。"""
        with self._lock:
            self.execute("BEGIN")
            try:
                yield
            except BaseException:
                self.execute("ROLLBACK")
                raise
            else:
                self.execute("COMMIT")

    def ping(self) -> bool:
        try:
            self.query("SELECT 1")
            return True
        except Exception:
            return False

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
