from agents.graph import run_pipeline
from core.llm import RateLimitError
from core.schemas import ContractStatus
from tests.conftest import SAMPLE_CONTRACT, contract_responder


def test_pipeline_extracts_grounded_clauses_and_flags_risk(make_router):
    router, backend = make_router()
    r = run_pipeline(SAMPLE_CONTRACT, router=router, filename="msa.txt")

    assert r.contract_type == "Supply Agreement"
    assert r.extraction_tier == "lite"
    types = [c.clause_type for c in r.clauses]
    assert "Renewal Term" in types  # case-insensitive type mapping
    assert "Not A Real Type" not in types
    assert types.count("Parties") == 2

    for c in r.clauses:
        if c.grounded:
            assert SAMPLE_CONTRACT[c.start : c.end] == c.quote
    audit = next(c for c in r.clauses if c.clause_type == "Audit Rights")
    assert not audit.grounded and audit.start is None  # invented quote

    assert r.risks[0].severity == "high" and r.risks[0].clause_type == "Uncapped Liability"
    # informational and ungrounded clauses are not risk-scored
    assert {f.clause_type for f in r.risks}.isdisjoint({"Parties", "Document Name", "Audit Rights"})
    assert r.status == ContractStatus.needs_review
    assert r.risk_score == 35 + 12 + 2 + 2  # high + medium + two lows
    assert [c.agent for c in r.llm_calls] == ["classifier", "extractor", "risk_scorer"]


def test_classifier_failure_falls_back_to_length_routing(make_router):
    def responder(model, prompt, schema):
        if schema.__name__ == "LLMClassification":
            raise RateLimitError("429")
        return contract_responder(model, prompt, schema)

    router, _ = make_router(responder)
    r = run_pipeline(SAMPLE_CONTRACT, router=router)
    assert r.extraction_tier == "lite"
    assert any(e.startswith("classifier") for e in r.errors)
    assert r.clauses


def test_extraction_failure_marks_contract_failed(make_router):
    def responder(model, prompt, schema):
        if schema.__name__ == "LLMExtraction":
            raise RateLimitError("429")
        return contract_responder(model, prompt, schema)

    router, backend = make_router(responder)
    r = run_pipeline(SAMPLE_CONTRACT, router=router)
    assert r.status == ContractStatus.failed and not r.clauses
    assert "LLMRiskAssessment" not in {s for _, s in backend.calls}  # risk step skipped


def test_no_clauses_skips_risk_scoring(make_router):
    def responder(model, prompt, schema):
        if schema.__name__ == "LLMExtraction":
            return {"clauses": []}
        return contract_responder(model, prompt, schema)

    router, backend = make_router(responder)
    r = run_pipeline(SAMPLE_CONTRACT, router=router)
    assert r.status == ContractStatus.processed and r.risk_score == 0
    assert "LLMRiskAssessment" not in {s for _, s in backend.calls}


def test_long_contract_is_chunked_and_deduplicated(make_router, monkeypatch):
    monkeypatch.setenv("CG_CHUNK_CHARS", "700")
    monkeypatch.setenv("CG_CHUNK_OVERLAP", "300")
    from core.config import get_settings

    get_settings.cache_clear()
    router, backend = make_router()
    r = run_pipeline(SAMPLE_CONTRACT, router=router)
    n_extract_calls = sum(s == "LLMExtraction" for _, s in backend.calls)
    assert n_extract_calls > 1
    # Every chunk "returns" the same quotes; each grounded passage must appear once.
    spans = [(c.clause_type, c.start) for c in r.clauses if c.grounded]
    assert len(spans) == len(set(spans))


def test_on_step_reports_progress_in_order(make_service):
    service, _ = make_service()
    steps = []
    service.process(SAMPLE_CONTRACT, "msa.txt", on_step=steps.append)
    assert steps == ["classify", "extract", "assess_risk", "finalize", "index"]
