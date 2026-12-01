"""Qdrant passage index used by the copilot.

Each contract is split into overlapping passages (~1,200 chars) that keep their
character offsets, so any retrieved passage can be cited and highlighted in the
original text. Each passage's payload also lists the clause types the extractor
found inside it, which the UI shows next to search results.

Qdrant Cloud is used when QDRANT_URL is set; otherwise an embedded on-disk
Qdrant (``.cache/qdrant``) or, in tests, an in-memory one.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

from core.config import Settings, get_settings
from core.documents import chunk_spans
from core.embeddings import Embedder
from core.schemas import Clause
from core.sparse import sparse_vector

log = logging.getLogger(__name__)

DENSE, SPARSE = "dense", "sparse"


@dataclass
class Passage:
    contract_id: str
    start: int
    end: int
    text: str
    filename: str | None = None
    clause_types: list[str] = field(default_factory=list)
    score: float = 0.0


def build_qdrant_client(settings: Settings):
    from qdrant_client import QdrantClient

    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


def _point_id(contract_id: str, start: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"contractsentinel:{contract_id}:{start}"))


class PassageIndex:
    def __init__(self, embedder: Embedder, client=None, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.embedder = embedder
        self.client = client if client is not None else build_qdrant_client(self.s)
        self.collection = self.s.qdrant_collection
        # True when the collection had to be created (first run, a wiped disk such as
        # Streamlit Cloud after a restart, or an incompatible old schema). Callers then
        # re-index stored contracts.
        self.recreated = False
        self._ensure_collection()

    def _compatible(self) -> bool:
        params = self.client.get_collection(self.collection).config.params
        vectors = params.vectors if isinstance(params.vectors, dict) else {}
        return (
            DENSE in vectors
            and vectors[DENSE].size == self.embedder.dim
            and SPARSE in (params.sparse_vectors or {})
        )

    def _ensure_collection(self) -> None:
        from qdrant_client import models

        if self.client.collection_exists(self.collection) and not self._compatible():
            log.warning("Recreating Qdrant collection %r with the current schema", self.collection)
            self.client.delete_collection(self.collection)
            self.recreated = True
        if not self.client.collection_exists(self.collection):
            self.recreated = True
            self.client.create_collection(
                self.collection,
                vectors_config={
                    DENSE: models.VectorParams(
                        size=self.embedder.dim, distance=models.Distance.COSINE
                    )
                },
                # Keyword vectors; Qdrant applies IDF so the scoring is BM25-like.
                sparse_vectors_config={
                    SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            # Qdrant server/Cloud needs a payload index to filter by contract
            # efficiently; the embedded local mode has no payload indexes.
            if self.s.qdrant_url:
                self.client.create_payload_index(
                    self.collection, "contract_id", field_schema=models.PayloadSchemaType.KEYWORD
                )

    def _contract_filter(self, contract_id: str):
        from qdrant_client import models

        return models.Filter(
            must=[
                models.FieldCondition(key="contract_id", match=models.MatchValue(value=contract_id))
            ]
        )

    def delete_contract(self, contract_id: str) -> None:
        from qdrant_client import models

        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=self._contract_filter(contract_id)),
        )

    def index_contract(
        self,
        contract_id: str,
        text: str,
        clauses: list[Clause] | None = None,
        filename: str | None = None,
    ) -> int:
        """(Re-)index a contract. Returns the number of passages stored."""
        from qdrant_client import models

        spans = chunk_spans(text, self.s.passage_chars, self.s.passage_overlap)
        spans = [(s, e) for s, e in spans if text[s:e].strip()]
        if not spans:
            return 0
        located = [c for c in (clauses or []) if c.grounded and c.start is not None]
        vectors = self.embedder.embed([text[s:e] for s, e in spans], "document")

        points = []
        for (s, e), vec in zip(spans, vectors, strict=True):
            types = sorted({c.clause_type for c in located if c.start < e and c.end > s})
            indices, values = sparse_vector(text[s:e])
            points.append(
                models.PointStruct(
                    id=_point_id(contract_id, s),
                    vector={
                        DENSE: vec,
                        SPARSE: models.SparseVector(indices=indices, values=values),
                    },
                    payload={
                        "contract_id": contract_id,
                        "filename": filename,
                        "start": s,
                        "end": e,
                        "text": text[s:e],
                        "clause_types": types,
                    },
                )
            )
        self.delete_contract(contract_id)
        self.client.upsert(self.collection, points=points)
        return len(points)

    def search(self, query: str, contract_id: str | None = None, k: int = 6) -> list[Passage]:
        """Hybrid search: dense and keyword results fused with Reciprocal Rank Fusion.

        RRF only looks at ranks, so the two very different score scales never need
        calibrating. ``CG_RETRIEVAL=dense`` turns the keyword side off (for evaluation).
        """
        from qdrant_client import models

        [vec] = self.embedder.embed([query], "query")
        flt = self._contract_filter(contract_id) if contract_id else None
        indices, values = sparse_vector(query)
        if self.s.retrieval_mode == "hybrid" and indices:
            depth = max(k * 4, 20)
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=vec, using=DENSE, limit=depth, filter=flt),
                    models.Prefetch(
                        query=models.SparseVector(indices=indices, values=values),
                        using=SPARSE,
                        limit=depth,
                        filter=flt,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=k,
                with_payload=True,
            )
        else:
            res = self.client.query_points(
                self.collection,
                query=vec,
                using=DENSE,
                query_filter=flt,
                limit=k,
                with_payload=True,
            )
        return [
            Passage(
                contract_id=p.payload["contract_id"],
                start=p.payload["start"],
                end=p.payload["end"],
                text=p.payload["text"],
                filename=p.payload.get("filename"),
                clause_types=p.payload.get("clause_types", []),
                score=round(p.score, 4),
            )
            for p in res.points
        ]
