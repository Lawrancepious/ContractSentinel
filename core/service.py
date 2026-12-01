"""Application service shared by the FastAPI gateway and the Streamlit UI.

process()  run the agent pipeline, store the result, index passages for RAG
ask()      answer a question about one contract (or all) with citations
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable

from agents.copilot import answer_question
from agents.graph import run_pipeline
from core.config import Settings, get_settings
from core.embeddings import GeminiEmbedder
from core.llm import LLMError, LLMRouter
from core.schemas import ContractResult, CopilotAnswer
from core.store import ContractStore, build_store
from core.vectorstore import PassageIndex

log = logging.getLogger(__name__)


class ContractService:
    def __init__(
        self,
        router: LLMRouter,
        store: ContractStore,
        index: PassageIndex,
        settings: Settings | None = None,
    ) -> None:
        self.s = settings or get_settings()
        self.router = router
        self.store = store
        self.index = index

    def process(
        self,
        text: str,
        filename: str | None = None,
        contract_id: str | None = None,
        on_step: Callable[[str], None] | None = None,
    ) -> ContractResult:
        """``on_step`` receives each finished step: classify, extract, assess_risk,
        finalize, index."""
        # Same text -> same id, so re-analysing a contract replaces it instead of
        # duplicating it (and the LLM cache makes the re-run free).
        contract_id = contract_id or hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        result = run_pipeline(
            text, router=self.router, filename=filename, contract_id=contract_id, on_step=on_step
        )
        try:
            result.indexed_passages = self.index.index_contract(
                result.contract_id, text, result.clauses, filename
            )
        except LLMError as e:
            # The review is still useful without the copilot; record why.
            result.errors.append(f"indexing: {e}")
        if on_step is not None:
            on_step("index")
        self.store.save(result, text)
        return result

    def ask(
        self,
        question: str,
        contract_id: str | None = None,
        history: list[tuple[str, str]] | None = None,
    ) -> CopilotAnswer:
        return answer_question(
            self.router,
            self.index,
            question,
            get_text=self.store.get_text,
            contract_id=contract_id,
            history=history,
            k=self.s.copilot_top_k,
            tier=self.s.copilot_tier,
        )

    def reindex_all(self) -> int:
        """Re-embed every stored contract (embeddings are cached, so this is cheap)."""
        n = 0
        for r in self.store.list(limit=10_000):
            text = self.store.get_text(r.contract_id)
            if text is None:
                continue
            try:
                r.indexed_passages = self.index.index_contract(
                    r.contract_id, text, r.clauses, r.filename
                )
                self.store.save(r, text)
                n += 1
            except LLMError as e:
                log.warning("re-indexing %s failed: %s", r.contract_id, e)
        return n

    def get(self, contract_id: str) -> ContractResult | None:
        return self.store.get(contract_id)

    def get_text(self, contract_id: str) -> str | None:
        return self.store.get_text(contract_id)

    def list(self, limit: int = 50) -> list[ContractResult]:
        return self.store.list(limit=limit)


def build_service(settings: Settings | None = None) -> ContractService:
    s = settings or get_settings()
    router = LLMRouter(s)
    embedder = GeminiEmbedder(s, cache=router.cache)
    service = ContractService(router, build_store(s), PassageIndex(embedder, settings=s), s)
    # A fresh index next to existing contracts (e.g. Streamlit Cloud wiped its disk but
    # MongoDB kept the contracts): rebuild it. Embeddings are cached, so this is cheap.
    if service.index.recreated:
        n = service.reindex_all()
        if n:
            log.info("Re-indexed %d stored contracts into a fresh Qdrant collection", n)
    return service
