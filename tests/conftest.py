from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable

import pytest
from pydantic import BaseModel

from core.cache import MemoryCache
from core.config import Settings, get_settings
from core.llm import LLMRouter, RawResponse
from core.service import ContractService
from core.store import MemoryStore
from core.vectorstore import PassageIndex

SAMPLE_CONTRACT = """MASTER SUPPLY AGREEMENT

This Master Supply Agreement (the "Agreement") is entered into as of January 5, 2021
by and between Acme Components Ltd. ("Supplier") and Globex Retail Inc. ("Buyer").

1. TERM. The initial term of this Agreement is three (3) years. This Agreement shall
automatically renew for successive one (1) year periods unless either party gives
written notice of non-renewal at least thirty (30) days before the end of the then-current term.

2. EXCLUSIVITY. Buyer shall purchase all of its requirements for the Products exclusively
from Supplier during the Term.

3. LIABILITY. Supplier's liability for breach of its confidentiality obligations shall be
unlimited. Except as set forth above, neither party's aggregate liability shall exceed the
fees paid in the twelve (12) months preceding the claim.

4. GOVERNING LAW. This Agreement shall be governed by the laws of the State of New York.
"""


@pytest.fixture(autouse=True)
def _test_settings(monkeypatch):
    """Deterministic settings: no throttling, no disk cache, no API key needed."""
    monkeypatch.setenv("CG_RPM_LITE", "0")
    monkeypatch.setenv("CG_RPM_STANDARD", "0")
    monkeypatch.setenv("CG_CACHE_ENABLED", "false")
    monkeypatch.setenv("CG_MAX_RETRIES", "2")
    monkeypatch.setenv("CG_PASSAGE_CHARS", "400")  # several passages per sample contract
    monkeypatch.setenv("CG_PASSAGE_OVERLAP", "80")
    monkeypatch.setenv("MONGODB_URI", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class FakeBackend:
    """Stands in for Gemini. ``responder(model, prompt, schema)`` returns a dict or raises."""

    def __init__(self, responder: Callable[[str, str, type[BaseModel]], dict]):
        self.responder = responder
        self.calls: list[tuple[str, str]] = []  # (model, schema name)

    def generate(self, *, model, system, prompt, schema):
        self.calls.append((model, schema.__name__))
        out = self.responder(model, prompt, schema)
        return RawResponse(text=json.dumps(out), prompt_tokens=100, output_tokens=20)


def contract_responder(model: str, prompt: str, schema: type[BaseModel]) -> dict:
    name = schema.__name__
    if name == "LLMClassification":
        return {"contract_type": "Supply Agreement", "complexity": "simple", "rationale": "x"}
    if name == "LLMExtraction":
        return {
            "clauses": [
                {"clause_type": "Document Name", "quote": "MASTER SUPPLY AGREEMENT"},
                {"clause_type": "Parties", "quote": "Acme Components Ltd."},
                {"clause_type": "Parties", "quote": "Globex Retail Inc."},
                {
                    "clause_type": "renewal term",  # wrong case on purpose
                    "quote": "This Agreement shall automatically renew for successive "
                    "one (1) year periods",
                },
                {
                    "clause_type": "Exclusivity",
                    "quote": "Buyer shall purchase all of its requirements for the Products "
                    "exclusively from Supplier during the Term.",
                },
                {
                    "clause_type": "Uncapped Liability",
                    "quote": "Supplier's liability for breach of its confidentiality "
                    "obligations shall be unlimited.",
                },
                {
                    "clause_type": "Governing Law",
                    "quote": "governed by the laws of the State of New York",
                },
                {"clause_type": "Audit Rights", "quote": "Buyer may audit Supplier at any time."},
                {"clause_type": "Not A Real Type", "quote": "MASTER SUPPLY AGREEMENT"},
            ]
        }
    if name == "LLMCopilotAnswer":
        return copilot_responder(prompt)
    if name == "LLMRiskAssessment":
        clauses = json.loads(prompt[prompt.index("[") :])
        sev = {"Uncapped Liability": "high", "Exclusivity": "medium"}
        return {
            "assessments": [
                {"index": c["index"], "severity": sev.get(c["clause_type"], "low"), "reason": "r"}
                for c in clauses
            ]
        }
    raise AssertionError(f"unexpected schema {name}")


@pytest.fixture
def settings() -> Settings:
    return get_settings()


@pytest.fixture
def make_router(settings):
    def _make(responder=contract_responder, cache=None):
        backend = FakeBackend(responder)
        router = LLMRouter(
            settings, backend=backend, cache=cache or MemoryCache(), sleep=lambda s: None
        )
        return router, backend

    return _make


def copilot_responder(prompt: str) -> dict:
    """Answers governing-law questions from whichever source mentions it."""
    question = re.search(r"Question: (.*)", prompt).group(1).lower()
    blocks = re.split(r"\n\n(?=\[\d+\] \(contract:)", prompt.split("Sources:\n", 1)[1])
    sources = {}
    for block in blocks:
        m = re.match(r"\[(\d+)\] \(contract: [^)]*\)\n", block)
        if m:
            sources[int(m.group(1))] = block[m.end() :]
    if "law" not in question:
        return {"answerable": False, "answer": "The sources do not say.", "citations": []}
    n = next(k for k, v in sources.items() if "governed by the laws" in v)
    return {
        "answerable": True,
        "answer": f"New York law governs the agreement [{n}].",
        "citations": [
            {"source": n, "quote": "governed by the laws of the State of New York"},
            {"source": 99, "quote": "governed by the laws"},  # source never shown
            {"source": n, "quote": "Delaware law shall apply to all disputes."},  # invented
        ],
    }


class FakeEmbedder:
    """Hashed bag-of-words vectors: deterministic and good enough for lexical retrieval."""

    dim = 256

    def embed(self, texts, task):
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in re.findall(r"[a-z]{3,}", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


@pytest.fixture
def make_index(settings):
    def _make():
        from qdrant_client import QdrantClient

        return PassageIndex(FakeEmbedder(), client=QdrantClient(":memory:"), settings=settings)

    return _make


@pytest.fixture
def make_service(make_router, make_index, settings):
    def _make(responder=contract_responder):
        router, backend = make_router(responder)
        return ContractService(router, MemoryStore(), make_index(), settings), backend

    return _make
