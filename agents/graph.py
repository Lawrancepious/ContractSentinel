"""LangGraph pipeline: classify -> extract -> assess risk -> finalize.

    START -> classify -> extract --(grounded clauses?)--> assess_risk -> finalize -> END
                                 \\--(none)----------------------------/

Each node returns only the state keys it changes. ``llm_calls`` and ``errors`` use
an append reducer so every node can add to them.
"""

from __future__ import annotations

import operator
import time
import uuid
from collections.abc import Callable
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.classifier import classify
from agents.extractor import extract_clauses
from agents.risk_scorer import assess_risk, score
from core.config import get_settings
from core.llm import LLMError, LLMRouter
from core.schemas import (
    Clause,
    Complexity,
    ContractResult,
    ContractStatus,
    LLMCall,
    RiskFlag,
    Severity,
    Tier,
)


class PipelineState(TypedDict, total=False):
    contract_id: str
    filename: str | None
    text: str
    clause_names: list[str] | None
    contract_type: str | None
    complexity: Complexity | None
    tier: Tier
    clauses: list[Clause]
    risks: list[RiskFlag]
    risk_score: int
    status: ContractStatus
    llm_calls: Annotated[list[LLMCall], operator.add]
    errors: Annotated[list[str], operator.add]


def build_graph(router: LLMRouter):
    settings = get_settings()

    def classify_node(state: PipelineState) -> dict:
        text = state["text"]
        try:
            cls, call = classify(router, text)
        except LLMError as e:
            # Not fatal: fall back to routing on length alone.
            tier = router.choose_tier(n_chars=len(text), complexity=None)
            return {"tier": tier, "errors": [f"classifier: {e}"]}
        tier = router.choose_tier(n_chars=len(text), complexity=cls.complexity)
        return {
            "contract_type": cls.contract_type,
            "complexity": cls.complexity,
            "tier": tier,
            "llm_calls": [call],
        }

    def extract_node(state: PipelineState) -> dict:
        clauses, calls, errors = extract_clauses(
            router, state["text"], state["tier"], state.get("clause_names")
        )
        return {"clauses": clauses, "llm_calls": calls, "errors": errors}

    def risk_node(state: PipelineState) -> dict:
        try:
            flags, call = assess_risk(
                router, state["clauses"], state.get("contract_type"), state["tier"]
            )
        except LLMError as e:
            return {"risks": [], "errors": [f"risk_scorer: {e}"]}
        return {"risks": flags, "llm_calls": [call] if call else []}

    def finalize_node(state: PipelineState) -> dict:
        clauses = state.get("clauses", [])
        risks = state.get("risks", [])
        total = score(risks)
        extraction_failed = not clauses and any(
            e.startswith("extractor") for e in state.get("errors", [])
        )
        if extraction_failed:
            status = ContractStatus.failed
        elif total >= settings.review_threshold or any(r.severity == Severity.high for r in risks):
            status = ContractStatus.needs_review
        else:
            status = ContractStatus.processed
        return {"risk_score": total, "status": status}

    def after_extract(state: PipelineState) -> str:
        return "assess_risk" if any(c.grounded for c in state.get("clauses", [])) else "finalize"

    g = StateGraph(PipelineState)
    g.add_node("classify", classify_node)
    g.add_node("extract", extract_node)
    g.add_node("assess_risk", risk_node)
    g.add_node("finalize", finalize_node)
    g.add_edge(START, "classify")
    g.add_edge("classify", "extract")
    g.add_conditional_edges("extract", after_extract, ["assess_risk", "finalize"])
    g.add_edge("assess_risk", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


def run_pipeline(
    text: str,
    *,
    router: LLMRouter | None = None,
    contract_id: str | None = None,
    filename: str | None = None,
    clause_names: list[str] | None = None,
    on_step: Callable[[str], None] | None = None,
) -> ContractResult:
    """Run the graph. ``on_step(node_name)`` is called as each node finishes,
    which the UI uses to show live progress."""
    router = router or LLMRouter()
    graph = build_graph(router)
    started = time.perf_counter()
    inputs: PipelineState = {
        "contract_id": contract_id or uuid.uuid4().hex[:12],
        "filename": filename,
        "text": text,
        "clause_names": clause_names,
        "llm_calls": [],
        "errors": [],
    }
    final: PipelineState = inputs
    for mode, chunk in graph.stream(inputs, stream_mode=["updates", "values"]):
        if mode == "values":
            final = chunk
        elif on_step is not None:
            for node in chunk:
                on_step(node)
    return ContractResult(
        contract_id=final["contract_id"],
        filename=final.get("filename"),
        status=final["status"],
        contract_type=final.get("contract_type"),
        complexity=final.get("complexity"),
        extraction_tier=final.get("tier"),
        clauses=final.get("clauses", []),
        risks=final.get("risks", []),
        risk_score=final.get("risk_score", 0),
        llm_calls=final.get("llm_calls", []),
        errors=final.get("errors", []),
        processing_s=round(time.perf_counter() - started, 2),
    )
