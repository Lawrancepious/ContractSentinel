"""Evaluate the RAG copilot on CUAD.

    python -m eval.run_copilot_eval --n 10

For each sampled contract, CUAD's clause questions become copilot questions:
- positive questions: clause types the experts found in the contract;
- negative questions: clause types the experts did not find (the copilot should
  say the contract does not answer them).

Metrics
- retrieval recall@k: a retrieved passage overlaps a gold span (>= 50% of the
  shorter span), i.e. the evidence reached the model;
- citation accuracy: the answer is marked answerable and at least one grounded
  citation matches a gold span (by position or by text, as in eval/metrics.py);
- grounded citation rate: share of all citations whose quote was verified;
- abstention accuracy: negative questions answered "not in the sources".

Uses a separate Qdrant collection (``cuad_eval``) so it never touches app data.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

from agents.copilot import answer_question
from core.clause_types import CLAUSE_TYPES
from core.config import get_settings
from core.embeddings import GeminiEmbedder
from core.llm import LLMError, LLMRouter
from core.vectorstore import PassageIndex
from eval.cuad import GoldSpan, load_cuad
from eval.metrics import MIN_JACCARD, spans_match, text_jaccard

RESULTS_DIR = Path(__file__).parent / "results"
# Descriptive categories whose CUAD "description" is not phrased as a question.
SKIP = {"Document Name", "Parties", "Agreement Date", "Effective Date"}
QUESTION_TYPES = [t for t, d in CLAUSE_TYPES.items() if t not in SKIP and d.endswith("?")]


def question_for(clause_type: str) -> str:
    return f"{CLAUSE_TYPES[clause_type]} Quote the relevant clause."


def citation_hits_gold(start, end, quote, gold: list[GoldSpan]) -> bool:
    return any(
        spans_match(start, end, g.start, g.end) or text_jaccard(quote, g.text) >= MIN_JACCARD
        for g in gold
    )


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n", type=int, default=10, help="number of contracts")
    ap.add_argument("--positives", type=int, default=4, help="positive questions per contract")
    ap.add_argument("--negatives", type=int, default=1, help="negative questions per contract")
    ap.add_argument("--max-chars", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    base = get_settings()
    if not base.gemini_api_key:
        print("GEMINI_API_KEY is not set. Add it to .env (see .env.example).", file=sys.stderr)
        return 2
    settings = base.model_copy(
        update={
            "qdrant_collection": "cuad_eval",
            "qdrant_path": base.qdrant_path.parent / "qdrant-eval",
        }
    )

    rng = random.Random(args.seed)
    contracts = [c for c in load_cuad(settings.data_dir, "test") if len(c.text) <= args.max_chars]
    contracts = rng.sample(contracts, min(args.n, len(contracts)))

    router = LLMRouter(settings)
    index = PassageIndex(GeminiEmbedder(settings, cache=router.cache), settings=settings)
    texts = {c.title: c.text for c in contracts}

    rows = []
    for i, c in enumerate(contracts, 1):
        try:
            n_passages = index.index_contract(c.title, c.text, filename=c.title[:60])
        except LLMError as e:
            print(f"[{i}] indexing failed: {e}", file=sys.stderr)
            continue
        pos = [t for t in QUESTION_TYPES if c.gold.get(t)]
        neg = [t for t in QUESTION_TYPES if not c.gold.get(t)]
        picks = [(t, True) for t in rng.sample(pos, min(args.positives, len(pos)))]
        picks += [(t, False) for t in rng.sample(neg, min(args.negatives, len(neg)))]
        print(
            f"[{i}/{len(contracts)}] {c.title[:60]}  passages={n_passages}  questions={len(picks)}"
        )

        for clause_type, positive in picks:
            gold = c.gold.get(clause_type, [])
            try:
                ans = answer_question(
                    router,
                    index,
                    question_for(clause_type),
                    get_text=texts.get,
                    contract_id=c.title,
                    k=settings.copilot_top_k,
                    tier=settings.copilot_tier,
                )
            except LLMError as e:
                print(f"    ! {clause_type}: {e}", file=sys.stderr)
                continue
            retrieved = any(
                spans_match(s.start, s.end, g.start, g.end) for s in ans.sources for g in gold
            )
            correct = ans.answerable and any(
                c_.grounded and citation_hits_gold(c_.start, c_.end, c_.quote, gold)
                for c_ in ans.citations
            )
            rows.append(
                {
                    "contract": c.title,
                    "clause_type": clause_type,
                    "positive": positive,
                    "answerable": ans.answerable,
                    "retrieved_gold": retrieved,
                    "correct_citation": correct,
                    "citations": len(ans.citations),
                    "grounded_citations": sum(x.grounded for x in ans.citations),
                    "latency_s": ans.latency_s,
                    "model": ans.llm_call.model if ans.llm_call else None,
                    "cached": bool(ans.llm_call and ans.llm_call.cached),
                    "answer": ans.answer,
                }
            )
            mark = "ok " if (correct if positive else not ans.answerable) else "MISS"
            print(f"    {mark} {'+' if positive else '-'} {clause_type}")

    pos_rows = [r for r in rows if r["positive"]]
    neg_rows = [r for r in rows if not r["positive"]]
    n_cit = sum(r["citations"] for r in rows)

    def share(items, key):
        return sum(r[key] for r in items) / len(items) if items else 0.0

    summary = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "contracts": len({r["contract"] for r in rows}),
        "questions": len(rows),
        "positives": len(pos_rows),
        "negatives": len(neg_rows),
        "top_k": settings.copilot_top_k,
        "model": settings.model_lite
        if settings.copilot_tier == "lite"
        else settings.model_standard,
        "embed_model": settings.embed_model,
        "retrieval_recall_at_k": share(pos_rows, "retrieved_gold"),
        "citation_accuracy": share(pos_rows, "correct_citation"),
        "false_abstention_rate": sum(not r["answerable"] for r in pos_rows) / len(pos_rows)
        if pos_rows
        else 0.0,
        "abstention_accuracy": sum(not r["answerable"] for r in neg_rows) / len(neg_rows)
        if neg_rows
        else 0.0,
        "grounded_citation_rate": sum(r["grounded_citations"] for r in rows) / n_cit
        if n_cit
        else 0.0,
        "avg_latency_s": statistics.mean(r["latency_s"] for r in rows) if rows else 0.0,
    }
    if not rows:
        print("No questions were answered; not writing a report.", file=sys.stderr)
        return 1

    md = "\n".join(
        [
            f"# Copilot evaluation ({summary['run_at']})",
            "",
            f"CUAD test split: {summary['contracts']} contracts, {summary['positives']} positive and "
            f"{summary['negatives']} negative questions. Model `{summary['model']}`, embeddings "
            f"`{summary['embed_model']}`, top-k = {summary['top_k']}.",
            "",
            "| Metric | Result |",
            "|---|---|",
            f"| Retrieval recall@{summary['top_k']} | {pct(summary['retrieval_recall_at_k'])} |",
            f"| Answers with a correct citation | {pct(summary['citation_accuracy'])} |",
            f"| Citations verified in source text | {pct(summary['grounded_citation_rate'])} |",
            f'| Correct "not in contract" on negatives | {pct(summary["abstention_accuracy"])} |',
            f'| Wrongly said "not in contract" on positives | {pct(summary["false_abstention_rate"])} |',
            f"| Avg. answer latency | {summary['avg_latency_s']:.1f} s |",
            "",
        ]
    )
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (RESULTS_DIR / f"copilot_{stamp}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8"
    )
    (RESULTS_DIR / "copilot_summary.md").write_text(md, encoding="utf-8")
    print()
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
