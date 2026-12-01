"""LLM response cache.

Responses are keyed on (model tier, system prompt, prompt, schema). Re-running the
pipeline or the evaluation on the same contracts then costs no API quota.
MongoDB is used when MONGODB_URI is set; otherwise a local SQLite file.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Protocol


def cache_key(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


class Cache(Protocol):
    def get(self, key: str) -> dict[str, Any] | None: ...
    def set(self, key: str, value: dict[str, Any]) -> None: ...


class NullCache:
    def get(self, key: str) -> dict[str, Any] | None:
        return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        pass


class MemoryCache:
    def __init__(self) -> None:
        self._d: dict[str, dict[str, Any]] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        return self._d.get(key)

    def set(self, key: str, value: dict[str, Any]) -> None:
        self._d[key] = value


class SQLiteCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS llm_cache (k TEXT PRIMARY KEY, v TEXT)")
        self._conn.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT v FROM llm_cache WHERE k = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache (k, v) VALUES (?, ?)", (key, json.dumps(value))
            )
            self._conn.commit()


class MongoCache:
    def __init__(self, database) -> None:
        self._col = database["llm_cache"]

    def get(self, key: str) -> dict[str, Any] | None:
        doc = self._col.find_one({"_id": key})
        return doc["v"] if doc else None

    def set(self, key: str, value: dict[str, Any]) -> None:
        self._col.replace_one({"_id": key}, {"_id": key, "v": value}, upsert=True)


def build_cache(settings) -> Cache:
    if not settings.cache_enabled:
        return NullCache()
    if settings.mongodb_uri:
        from core.mongo import connect

        database = connect(settings.mongodb_uri, settings.mongodb_db)
        if database is not None:
            return MongoCache(database)
    return SQLiteCache(settings.cache_path)
