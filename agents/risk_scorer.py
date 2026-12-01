"""Risk scoring agent.

The model rates each substantive extracted clause low / medium / high with a
one-line reason. The overall score is then computed deterministically from those
ratings, so it is reproducible and easy to explain:

    score = min(100, 35 * high + 12 * medium + 2 * low)

A contract needs human review when any clause is high risk or the score reaches
the configured threshold. Company-specific rules (OPA) are added in Phase 3.
"""

from __future__ import annotations

import json

from core.llm import LLMRouter
from core.schemas import Clause, LLMCall, LLMRiskAssessment, RiskFlag, Severity, Tier

# Descriptive fields carry no risk on their own.
INFORMATIONAL = {"Document Name", "Parties", "Agreement Date", "Effective Date"}
MAX_QUOTE_CHARS = 1_500
WEIGHTS = {Severity.high: 35, Severity.medium: 12, Severity.low: 2}

SYSTEM = (
    "You are a senior commercial lawyer doing a first-pass risk review. You are "
    "precise and do not exaggerate. Respond only with the requested JSON."
)

PROMPT = """Rate the legal and commercial risk of each clause below for a company that is
a party to this {contract_type}.

- high: material exposure that a lawyer must look at, e.g. uncapped or very broad
  liability, one-sided termination, long lock-in or auto-renewal with short notice
  windows, broad non-competes, IP assigned away, large liquidated damages.
- medium: worth noting or negotiating but common in this kind of contract.
- low: standard, balanced or protective wording.

Return exactly one assessment per clause, using its index. The reason must be one
sentence and refer to the actual wording.

Clauses (JSON):
{clauses}"""


def score(flags: list[RiskFlag]) -> int:
    return min(100, sum(WEIGHTS[f.severity] for f in flags))


def assess_risk(
    router: LLMRouter, clauses: list[Clause], contract_type: str | None, tier: Tier
) -> tuple[list[RiskFlag], LLMCall | None]:
    candidates = [c for c in clauses if c.grounded and c.clause_type not in INFORMATIONAL]
    if not candidates:
        return [], None

    payload = [
        {"index": i, "clause_type": c.clause_type, "text": c.quote[:MAX_QUOTE_CHARS]}
        for i, c in enumerate(candidates)
    ]
    prompt = PROMPT.format(
        contract_type=contract_type or "contract", clauses=json.dumps(payload, indent=1)
    )
    result, call = router.structured(
        agent="risk_scorer", tier=tier, system=SYSTEM, prompt=prompt, schema=LLMRiskAssessment
    )

    flags: list[RiskFlag] = []
    seen: set[int] = set()
    for a in result.assessments:
        if not 0 <= a.index < len(candidates) or a.index in seen:
            continue
        seen.add(a.index)
        c = candidates[a.index]
        flags.append(
            RiskFlag(
                clause_type=c.clause_type,
                severity=a.severity,
                reason=a.reason,
                quote=c.quote,
                start=c.start,
                end=c.end,
            )
        )
    order = {Severity.high: 0, Severity.medium: 1, Severity.low: 2}
    flags.sort(key=lambda f: (order[f.severity], f.start or 0))
    return flags, call
