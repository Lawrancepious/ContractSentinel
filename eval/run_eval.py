"""Run the pipeline on CUAD contracts and report extraction metrics.

    python -m eval.run_eval --split test --n 25

Writes a full JSON report to eval/results/ and a Markdown summary to
eval/results/summary.md. LLM responses are cached, so re-running is free.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from agents.graph import run_pipeline
from core.clause_types import CLAUSE_NAMES
from core.config import get_settings
from core.llm import LLMRouter
from core.schemas import ContractResult
from eval.cuad import load_cuad
from eval.metrics import Report, evaluate

RESULTS_DIR = Path(__file__).parent / "results"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def summarise(results: list[ContractResult], report: Report, args) -> dict:
    calls = [c for r in results for c in r.llm_calls]
    live = [c for c in calls if not c.cached]
    clauses = [c for r in results for c in r.clauses]
    return {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": args.split,
        "contracts": len(results),
        "clause_types": len(args.types),
        "models": {"lite": get_settings().model_lite, "standard": get_settings().model_standard},
        "span": {
            "precision": report.span.precision,
            "recall": report.span.recall,
            "f1": report.span.f1,
            "macro_f1": report.macro_f1,
        },
        "presence": {
            "precision": report.presence.precision,
            "recall": report.presence.recall,
            "f1": report.presence.f1,
        },
        "grounded_quote_rate": (
            sum(c.grounded for c in clauses) / len(clauses) if clauses else 0.0
        ),
        "contracts_extracted_on_lite": (
            sum(r.extraction_tier == "lite" for r in results) / len(results) if results else 0.0
        ),
        "llm_calls_total": len(calls),
        "llm_calls_live": len(live),
        "llm_calls_on_lite": sum(c.model == get_settings().model_lite for c in calls),
        "llm_fallbacks": sum(c.fallback for c in live),
        "prompt_tokens": sum(c.prompt_tokens for c in live),
        "output_tokens": sum(c.output_tokens for c in live),
        "avg_processing_s": statistics.mean(r.processing_s for r in results) if results else 0.0,
        "failed_contracts": sum(r.status == "failed" for r in results),
        "per_type": {
            t: {
                "precision": c.precision,
                "recall": c.recall,
                "f1": c.f1,
                "support": c.support,
                "false_positives": c.fp,
            }
            for t, c in sorted(report.per_type.items())
        },
    }


def markdown(summary: dict) -> str:
    s, p = summary["span"], summary["presence"]
    calls = summary["llm_calls_total"] or 1
    lines = [
        f"# CUAD evaluation ({summary['run_at']})",
        "",
        f"Split `{summary['split']}`, {summary['contracts']} contracts, "
        f"{summary['clause_types']} clause types. Models: lite=`{summary['models']['lite']}`, "
        f"standard=`{summary['models']['standard']}`.",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Contracts evaluated | {summary['contracts']} |",
        f"| Clause extraction F1 (span, micro) | {pct(s['f1'])} "
        f"(P {pct(s['precision'])}, R {pct(s['recall'])}) |",
        f"| Clause extraction F1 (span, macro over types) | {pct(s['macro_f1'])} |",
        f"| Clause detection F1 (presence only) | {pct(p['f1'])} |",
        f"| Quotes grounded in source text | {pct(summary['grounded_quote_rate'])} |",
        f"| Contracts extracted on Flash-Lite | {pct(summary['contracts_extracted_on_lite'])} |",
        f"| LLM calls served by Flash-Lite | {pct(summary['llm_calls_on_lite'] / calls)} |",
        f"| Rate-limit fallbacks | {summary['llm_fallbacks']} |",
        f"| Avg. processing time per contract | {summary['avg_processing_s']:.1f} s |",
        f"| Failed contracts | {summary['failed_contracts']} |",
        "",
        "## Per clause type (span level)",
        "",
        "Clause types with no gold spans and no predictions are omitted.",
        "",
        "| Clause type | Support | False pos. | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for t, m in summary["per_type"].items():
        if m["support"] == 0 and not m.get("false_positives"):
            continue  # no gold spans and no predictions: nothing to report
        lines.append(
            f"| {t} | {m['support']} | {m.get('false_positives', 0)} | {pct(m['precision'])} "
            f"| {pct(m['recall'])} | {pct(m['f1'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", choices=["test", "all"], default="test")
    ap.add_argument("--n", type=int, default=25, help="number of contracts (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-chars", type=int, default=0, help="skip contracts longer than this")
    ap.add_argument("--types", default="", help="comma-separated clause types (default: all 41)")
    ap.add_argument(
        "--cache-only",
        action="store_true",
        help="re-score from cached LLM responses without an API key",
    )
    args = ap.parse_args(argv)
    args.types = [t.strip() for t in args.types.split(",") if t.strip()] or CLAUSE_NAMES
    unknown = set(args.types) - set(CLAUSE_NAMES)
    if unknown:
        ap.error(f"unknown clause types: {sorted(unknown)}")

    settings = get_settings()
    if not settings.gemini_api_key and not args.cache_only:
        print(
            "GEMINI_API_KEY is not set. Add it to .env (see .env.example), or pass "
            "--cache-only to re-score from cached responses.",
            file=sys.stderr,
        )
        return 2

    contracts = load_cuad(settings.data_dir, args.split)
    if args.max_chars:
        contracts = [c for c in contracts if len(c.text) <= args.max_chars]
    if args.n and args.n < len(contracts):
        contracts = random.Random(args.seed).sample(contracts, args.n)

    router = LLMRouter(settings)
    results: list[ContractResult] = []
    for i, c in enumerate(contracts, 1):
        t0 = time.perf_counter()
        r = run_pipeline(c.text, router=router, contract_id=c.title, clause_names=args.types)
        results.append(r)
        print(
            f"[{i}/{len(contracts)}] {c.title[:60]:<60} {len(c.text):>7} chars  "
            f"tier={r.extraction_tier}  clauses={len(r.clauses)}  status={r.status.value}  "
            f"{time.perf_counter() - t0:.1f}s"
        )
        for e in r.errors:
            print(f"    ! {e}", file=sys.stderr)

    if results and all(r.status == "failed" for r in results):
        print("\nEvery contract failed; not writing a report. See errors above.", file=sys.stderr)
        return 1

    report = evaluate([r.clauses for r in results], [c.gold for c in contracts], args.types)
    summary = summarise(results, report, args)

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    full = {"summary": summary, "results": [r.model_dump(mode="json") for r in results]}
    (RESULTS_DIR / f"run_{stamp}.json").write_text(json.dumps(full, indent=1), encoding="utf-8")
    md = markdown(summary)
    (RESULTS_DIR / "summary.md").write_text(md, encoding="utf-8")
    print()
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
