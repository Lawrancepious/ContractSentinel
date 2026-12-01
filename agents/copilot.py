"""RAG copilot: answer questions about contracts with verified citations.

1. Retrieve the top-k passages from Qdrant (one contract, or all of them).
2. Ask the model to answer only from those numbered passages, citing [n] and
   copying a supporting quote from each source it cites.
3. Verify every citation: the source number must exist and the quote must be
   found inside that passage (grounding). Citations that fail are kept with
   ``grounded=False`` so the UI can flag them; offsets let the UI highlight the
   exact text in the contract.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from core.grounding import Grounder
from core.llm import LLMRouter
from core.schemas import Citation, CopilotAnswer, LLMCopilotAnswer, SourcePassage, Tier
from core.vectorstore import PassageIndex

SYSTEM = (
    "You are a contract review copilot. You answer strictly from the numbered source "
    "passages you are given. You never use outside knowledge about the contract and "
    "you say so plainly when the sources do not contain the answer. Respond only "
    "with the requested JSON."
)

PROMPT = """Answer the question using only the sources below.

Rules:
- Cite every factual statement with the source number in brackets, e.g. [2].
- For each source you cite, add a citation whose quote is copied verbatim from that
  source: the shortest passage that supports the statement.
- If the sources do not answer the question, set answerable to false, say what is
  missing in one sentence, and return no citations.
- Be concise: at most a short paragraph or a few bullet points. Name the contract
  when sources come from more than one contract.
{history}
Question: {question}

Sources:
{sources}"""

HISTORY_TURNS = 3


def _format_sources(sources: list[SourcePassage]) -> str:
    blocks = []
    for s in sources:
        label = s.filename or s.contract_id
        blocks.append(f"[{s.n}] (contract: {label})\n{s.text.strip()}")
    return "\n\n".join(blocks)


def _format_history(history: list[tuple[str, str]] | None) -> str:
    if not history:
        return ""
    turns = history[-HISTORY_TURNS:]
    lines = ["", "Earlier in this conversation (for context only; cite the sources, not this):"]
    for q, a in turns:
        lines += [f"Q: {q}", f"A: {a}"]
    return "\n".join(lines) + "\n"


def answer_question(
    router: LLMRouter,
    index: PassageIndex,
    question: str,
    *,
    get_text: Callable[[str], str | None],
    contract_id: str | None = None,
    history: list[tuple[str, str]] | None = None,
    k: int = 6,
    tier: Tier = "lite",
) -> CopilotAnswer:
    started = time.perf_counter()
    # Include the previous question so follow-ups like "and for the buyer?" retrieve well.
    query = f"{history[-1][0]}\n{question}" if history else question
    passages = index.search(query, contract_id=contract_id, k=k)
    sources = [
        SourcePassage(
            n=i,
            contract_id=p.contract_id,
            filename=p.filename,
            start=p.start,
            end=p.end,
            text=p.text,
            clause_types=p.clause_types,
            score=p.score,
        )
        for i, p in enumerate(passages, 1)
    ]
    if not sources:
        return CopilotAnswer(
            question=question,
            answer="No indexed contract text matches this question yet.",
            answerable=False,
            latency_s=round(time.perf_counter() - started, 2),
        )

    prompt = PROMPT.format(
        history=_format_history(history), question=question, sources=_format_sources(sources)
    )
    result, call = router.structured(
        agent="copilot", tier=tier, system=SYSTEM, prompt=prompt, schema=LLMCopilotAnswer
    )

    by_n = {s.n: s for s in sources}
    grounders: dict[str, Grounder] = {}
    citations: list[Citation] = []
    for c in result.citations if result.answerable else []:
        src = by_n.get(c.source)
        if src is None or not c.quote.strip():
            continue  # cites a source that was never shown
        full = get_text(src.contract_id)
        if full is not None:
            g = grounders.setdefault(src.contract_id, Grounder(full))
            m = g.locate(c.quote, window=(src.start, src.end))
            # A quote found elsewhere in the contract is not support from *this* source.
            if m is not None and not (src.start <= m.start and m.end <= src.end):
                m = None
            quote = full[m.start : m.end] if m else c.quote
            start, end = (m.start, m.end) if m else (None, None)
        else:
            m = Grounder(src.text).locate(c.quote)
            quote = src.text[m.start : m.end] if m else c.quote
            start, end = (src.start + m.start, src.start + m.end) if m else (None, None)
        citations.append(
            Citation(
                source=src.n,
                contract_id=src.contract_id,
                filename=src.filename,
                quote=quote,
                start=start,
                end=end,
                grounded=m is not None,
            )
        )

    return CopilotAnswer(
        question=question,
        answer=result.answer,
        answerable=result.answerable,
        citations=citations,
        sources=sources,
        llm_call=call,
        latency_s=round(time.perf_counter() - started, 2),
    )
