from core.llm import LLMError
from core.schemas import Clause
from core.store import SQLiteStore
from tests.conftest import SAMPLE_CONTRACT

OTHER_CONTRACT = """SERVICES AGREEMENT

This Services Agreement is made between Initech LLC and Hooli Corp.
Hooli Corp may terminate this agreement for convenience on sixty (60) days notice.
Each party shall maintain commercial general liability insurance of two million dollars.
"""


def test_index_and_search_with_contract_filter(make_index):
    index = make_index()
    clauses = [
        Clause(
            clause_type="Governing Law",
            quote="x",
            start=SAMPLE_CONTRACT.index("governed by"),
            end=SAMPLE_CONTRACT.index("New York.") + 8,
            grounded=True,
        )
    ]
    n = index.index_contract("msa", SAMPLE_CONTRACT, clauses, "msa.txt")
    index.index_contract("svc", OTHER_CONTRACT, [], "svc.txt")
    assert n > 1

    hits = index.search("governed by the laws of New York", k=3)
    assert hits[0].contract_id == "msa" and "New York" in hits[0].text
    assert "Governing Law" in hits[0].clause_types
    assert SAMPLE_CONTRACT[hits[0].start : hits[0].end] == hits[0].text

    only_svc = index.search("governed by the laws of New York", contract_id="svc", k=3)
    assert only_svc and {h.contract_id for h in only_svc} == {"svc"}


def test_reindexing_replaces_old_passages(make_index):
    index = make_index()
    index.index_contract("msa", SAMPLE_CONTRACT)
    first = index.client.count(index.collection).count
    index.index_contract("msa", SAMPLE_CONTRACT)
    assert index.client.count(index.collection).count == first


def test_copilot_keeps_only_valid_citations(make_service):
    service, _ = make_service()
    result = service.process(SAMPLE_CONTRACT, "msa.txt")
    ans = service.ask("Which law governs this agreement?", contract_id=result.contract_id)

    assert ans.answerable and ans.sources
    # source 99 was never shown to the model -> dropped
    assert all(c.source in {s.n for s in ans.sources} for c in ans.citations)
    grounded = [c for c in ans.citations if c.grounded]
    invented = [c for c in ans.citations if not c.grounded]
    assert len(grounded) == 1 and len(invented) == 1
    c = grounded[0]
    assert (
        SAMPLE_CONTRACT[c.start : c.end]
        == c.quote
        == "governed by the laws of the State of New York"
    )
    src = next(s for s in ans.sources if s.n == c.source)
    assert src.start <= c.start and c.end <= src.end
    assert ans.llm_call.agent == "copilot"


def test_copilot_unanswerable_has_no_citations(make_service):
    service, _ = make_service()
    service.process(SAMPLE_CONTRACT, "msa.txt")
    ans = service.ask("What is the pizza delivery schedule?")
    assert not ans.answerable and ans.citations == []


def test_follow_up_uses_history(make_service):
    service, backend = make_service()
    result = service.process(SAMPLE_CONTRACT, "msa.txt")
    ans = service.ask(
        "And which law applies?",
        contract_id=result.contract_id,
        history=[("What is the term?", "Three years [1].")],
    )
    assert ans.answerable


def test_indexing_failure_does_not_lose_the_review(make_service, monkeypatch):
    service, _ = make_service()

    def boom(*a, **k):
        raise LLMError("embedding quota exceeded")

    monkeypatch.setattr(service.index, "index_contract", boom)
    result = service.process(SAMPLE_CONTRACT, "msa.txt")
    assert result.clauses and result.indexed_passages == 0
    assert any(e.startswith("indexing") for e in result.errors)
    assert service.get(result.contract_id) is not None


def test_sqlite_store_round_trip(tmp_path, make_service):
    service, _ = make_service()
    result = service.process(SAMPLE_CONTRACT, "msa.txt")
    store = SQLiteStore(tmp_path / "c.sqlite")
    store.save(result, SAMPLE_CONTRACT)
    again = SQLiteStore(tmp_path / "c.sqlite")  # new connection, same file
    assert again.get(result.contract_id) == result
    assert again.get_text(result.contract_id) == SAMPLE_CONTRACT
    assert [r.contract_id for r in again.list()] == [result.contract_id]
    assert again.get("missing") is None


def test_stemming_matches_legal_word_forms():
    from core.sparse import sparse_vector, terms

    assert terms("Renewal renewed renews")[0] == terms("renew")[0] == "renew"
    assert terms("termination")[0] == terms("terminate")[0]
    assert terms("the party shall") == []  # stopwords only
    assert sparse_vector("renew renewal")[1] == [2.0]


def test_hybrid_search_finds_exact_wording(make_index):
    index = make_index()
    index.index_contract("msa", SAMPLE_CONTRACT)
    hits = index.search("automatic renewal", contract_id="msa", k=1)
    assert "renew for successive" in hits[0].text


def test_passages_start_on_word_boundaries(make_index):
    index = make_index()
    index.index_contract("msa", SAMPLE_CONTRACT)
    points, _ = index.client.scroll(index.collection, limit=100, with_payload=True)
    for p in points:
        s = p.payload["start"]
        assert s == 0 or SAMPLE_CONTRACT[s - 1].isspace(), repr(p.payload["text"][:20])


def test_old_collection_schema_is_recreated(settings):
    from qdrant_client import QdrantClient, models

    from core.vectorstore import PassageIndex
    from tests.conftest import FakeEmbedder

    client = QdrantClient(":memory:")
    client.create_collection(  # Phase 2 alpha layout: one unnamed vector
        settings.qdrant_collection,
        vectors_config=models.VectorParams(size=256, distance=models.Distance.COSINE),
    )
    index = PassageIndex(FakeEmbedder(), client=client, settings=settings)
    assert index.recreated
    assert index.index_contract("msa", SAMPLE_CONTRACT) > 0


def test_reindex_all(make_service):
    service, _ = make_service()
    r = service.process(SAMPLE_CONTRACT, "msa.txt")
    service.index.delete_contract(r.contract_id)
    assert service.reindex_all() == 1
    assert service.index.search("New York", contract_id=r.contract_id)


def test_reanalysing_same_text_replaces_instead_of_duplicating(make_service):
    service, _ = make_service()
    a = service.process(SAMPLE_CONTRACT, "msa.txt")
    b = service.process(SAMPLE_CONTRACT, "msa-copy.txt")
    assert a.contract_id == b.contract_id
    assert len(service.list()) == 1 and service.get(a.contract_id).filename == "msa-copy.txt"


def test_fresh_index_is_rebuilt_from_stored_contracts(make_service, settings, monkeypatch):
    """Simulates Streamlit Cloud: the disk (Qdrant) is wiped but MongoDB kept the contracts."""
    from qdrant_client import QdrantClient

    import core.service as service_mod
    from core.vectorstore import PassageIndex
    from tests.conftest import FakeEmbedder

    old, _ = make_service()
    r = old.process(SAMPLE_CONTRACT, "msa.txt")

    fresh = PassageIndex(FakeEmbedder(), client=QdrantClient(":memory:"), settings=settings)
    assert fresh.recreated  # brand-new collection
    monkeypatch.setattr(service_mod, "build_store", lambda s: old.store)
    monkeypatch.setattr(service_mod, "PassageIndex", lambda *a, **k: fresh)
    monkeypatch.setattr(service_mod, "GeminiEmbedder", lambda *a, **k: FakeEmbedder())
    monkeypatch.setattr(service_mod, "LLMRouter", lambda s: old.router)

    rebuilt = service_mod.build_service(settings)
    assert rebuilt.index.search("New York", contract_id=r.contract_id)
