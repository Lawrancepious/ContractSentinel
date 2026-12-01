"""Where processed contracts are kept.

MongoDB when MONGODB_URI is set and reachable; otherwise a local SQLite file, so
contracts survive restarts and stay in sync with the on-disk Qdrant index.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Protocol

from core.config import Settings
from core.schemas import ContractResult


class ContractStore(Protocol):
    def save(self, result: ContractResult, text: str) -> None: ...
    def get(self, contract_id: str) -> ContractResult | None: ...
    def get_text(self, contract_id: str) -> str | None: ...
    def list(self, limit: int = 50) -> list[ContractResult]: ...


class MemoryStore:
    def __init__(self) -> None:
        self._results: dict[str, ContractResult] = {}
        self._texts: dict[str, str] = {}
        self._lock = threading.Lock()

    def save(self, result: ContractResult, text: str) -> None:
        with self._lock:
            self._results[result.contract_id] = result
            self._texts[result.contract_id] = text

    def get(self, contract_id: str) -> ContractResult | None:
        return self._results.get(contract_id)

    def get_text(self, contract_id: str) -> str | None:
        return self._texts.get(contract_id)

    def list(self, limit: int = 50) -> list[ContractResult]:
        items = sorted(self._results.values(), key=lambda r: r.created_at, reverse=True)
        return items[:limit]


class SQLiteStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS contracts "
            "(id TEXT PRIMARY KEY, created_at TEXT, result TEXT, text TEXT)"
        )
        self._conn.commit()

    def save(self, result: ContractResult, text: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO contracts (id, created_at, result, text) VALUES (?,?,?,?)",
                (result.contract_id, result.created_at.isoformat(), result.model_dump_json(), text),
            )
            self._conn.commit()

    def _one(self, col: str, contract_id: str):
        with self._lock:
            row = self._conn.execute(
                f"SELECT {col} FROM contracts WHERE id = ?", (contract_id,)
            ).fetchone()
        return row[0] if row else None

    def get(self, contract_id: str) -> ContractResult | None:
        raw = self._one("result", contract_id)
        return ContractResult.model_validate_json(raw) if raw else None

    def get_text(self, contract_id: str) -> str | None:
        return self._one("text", contract_id)

    def list(self, limit: int = 50) -> list[ContractResult]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT result FROM contracts ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [ContractResult.model_validate_json(r[0]) for r in rows]


class MongoStore:
    def __init__(self, database) -> None:
        self._results = database["contracts"]
        self._texts = database["contract_texts"]

    def save(self, result: ContractResult, text: str) -> None:
        doc = result.model_dump(mode="json")
        doc["_id"] = result.contract_id
        self._results.replace_one({"_id": result.contract_id}, doc, upsert=True)
        self._texts.replace_one(
            {"_id": result.contract_id}, {"_id": result.contract_id, "text": text}, upsert=True
        )

    def get(self, contract_id: str) -> ContractResult | None:
        doc = self._results.find_one({"_id": contract_id})
        return ContractResult.model_validate(doc) if doc else None

    def get_text(self, contract_id: str) -> str | None:
        doc = self._texts.find_one({"_id": contract_id})
        return doc["text"] if doc else None

    def list(self, limit: int = 50) -> list[ContractResult]:
        cur = self._results.find().sort("created_at", -1).limit(limit)
        return [ContractResult.model_validate(d) for d in cur]


def build_store(settings: Settings) -> ContractStore:
    if settings.mongodb_uri:
        from core.mongo import connect

        database = connect(settings.mongodb_uri, settings.mongodb_db)
        if database is not None:
            return MongoStore(database)
    return SQLiteStore(settings.store_path)
