"""Clause extraction agent.

For each chunk of the contract the model returns verbatim quotes tagged with a
CUAD clause type. Every quote is then grounded (located in the source text) so
that each clause carries character offsets that the UI and copilot can cite.
"""

from __future__ import annotations

import logging

from core.clause_types import CLAUSE_NAMES, clause_catalog
from core.config import get_settings
from core.documents import chunk_spans
from core.grounding import Grounder
from core.llm import LLMError, LLMRouter
from core.schemas import Clause, LLMCall, LLMExtraction, Tier

log = logging.getLogger(__name__)

SYSTEM = (
    "You are a meticulous contract review assistant. You extract clauses by copying "
    "text verbatim from the contract. You never paraphrase, summarise or invent text."
)

PROMPT = """Find every passage in the contract excerpt below that belongs to one of
these clause types:

{catalog}

Rules:
- clause_type must be exactly one of the names above.
- quote must be copied character-for-character from the excerpt, including
  numbering and punctuation. Do not fix typos. Do not join separate passages.
- Keep each quote as short as possible while still containing the full term:
  usually one sentence, at most a short paragraph.
- For Document Name, Parties and the dates, quote only the name or the date phrase.
  Return one item per party name.
- A clause type may appear several times; return each relevant passage separately.
- Omit clause types that do not appear. Return an empty list if none appear.
{chunk_note}
<contract_excerpt>
{chunk}
</contract_excerpt>"""

_CANONICAL = {n.lower(): n for n in CLAUSE_NAMES}


def _canonical_type(name: str) -> str | None:
    return _CANONICAL.get(name.strip().strip('"').lower())


def _overlaps(a: Clause, b: Clause) -> bool:
    return (
        a.start is not None
        and b.start is not None
        and a.start < b.end  # type: ignore[operator]
        and b.start < a.end  # type: ignore[operator]
    )


def extract_clauses(
    router: LLMRouter,
    text: str,
    tier: Tier,
    clause_names: list[str] | None = None,
) -> tuple[list[Clause], list[LLMCall], list[str]]:
    s = get_settings()
    names = clause_names or CLAUSE_NAMES
    catalog = clause_catalog(names)
    grounder = Grounder(text)
    spans = chunk_spans(text, s.chunk_chars, s.chunk_overlap)

    clauses: list[Clause] = []
    calls: list[LLMCall] = []
    errors: list[str] = []

    for i, (start, end) in enumerate(spans):
        chunk_note = (
            f"\nThis is part {i + 1} of {len(spans)} of a longer contract.\n"
            if len(spans) > 1
            else ""
        )
        prompt = PROMPT.format(catalog=catalog, chunk_note=chunk_note, chunk=text[start:end])
        try:
            result, call = router.structured(
                agent="extractor", tier=tier, system=SYSTEM, prompt=prompt, schema=LLMExtraction
            )
        except LLMError as e:
            errors.append(f"extractor chunk {i + 1}/{len(spans)}: {e}")
            continue
        calls.append(call)

        for item in result.clauses:
            ctype = _canonical_type(item.clause_type)
            if ctype is None or ctype not in names or not item.quote.strip():
                log.debug("dropping clause with unknown type %r", item.clause_type)
                continue
            m = grounder.locate(item.quote, window=(start, end))
            clause = Clause(
                clause_type=ctype,
                quote=text[m.start : m.end] if m else item.quote,
                start=m.start if m else None,
                end=m.end if m else None,
                grounded=m is not None,
                match_score=m.score if m else 0.0,
            )
            # Overlapping chunks can yield the same passage twice.
            if any(c.clause_type == ctype and _overlaps(c, clause) for c in clauses):
                continue
            if not clause.grounded and any(
                c.clause_type == ctype and c.quote == clause.quote for c in clauses
            ):
                continue
            clauses.append(clause)

    clauses.sort(key=lambda c: (c.start is None, c.start or 0))
    return clauses, calls, errors
