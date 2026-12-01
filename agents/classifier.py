"""Classifier agent: identifies the contract type and how complex it is.

Runs on Flash-Lite over the opening of the contract only (title, parties, recitals
and definitions are almost always there), so it is cheap. Its complexity verdict
decides which model the much more expensive extraction step uses.
"""

from core.llm import LLMRouter
from core.schemas import LLMCall, LLMClassification

EXCERPT_CHARS = 8_000

SYSTEM = (
    "You are a contracts analyst. You classify commercial contracts quickly and "
    "conservatively. Respond only with the requested JSON."
)

PROMPT = """Classify the contract below from its opening section.

contract_type: a short label such as "Supply Agreement", "License Agreement",
"Distributor Agreement", "Services Agreement", "Joint Venture Agreement".

complexity: most commercial contracts are "simple", even when they contain
licences, liability caps or insurance terms. Answer "complex" only if at least two
of these hold:
- more than two parties, or parties acting in several roles;
- layered IP terms (sublicensing chains, joint ownership, assignment of future IP);
- heavy cross-referencing to schedules, exhibits or other agreements that define
  key obligations;
- unusual structure such as a joint venture, merger-related or multi-jurisdiction deal.

Total length of the full contract: {n_chars} characters.

<contract_opening>
{excerpt}
</contract_opening>"""


def classify(router: LLMRouter, text: str) -> tuple[LLMClassification, LLMCall]:
    prompt = PROMPT.format(n_chars=len(text), excerpt=text[:EXCERPT_CHARS])
    return router.structured(
        agent="classifier", tier="lite", system=SYSTEM, prompt=prompt, schema=LLMClassification
    )
