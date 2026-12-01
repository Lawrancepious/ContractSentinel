"""Pydantic models.

Two kinds of models live here:
- ``LLM*`` models are the structured-output schemas sent to Gemini. They are kept
  small and flat because the model fills them in.
- The other models are the validated domain objects that the pipeline, API and
  evaluation work with.
"""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from core.clause_types import CLAUSE_NAMES

Tier = Literal["lite", "standard"]


class Complexity(StrEnum):
    simple = "simple"
    complex = "complex"


class Severity(StrEnum):
    low = "low"
    medium = "medium"
    high = "high"


# --------------------------------------------------------------------------- LLM output


class LLMClassification(BaseModel):
    contract_type: str = Field(
        description="Short contract type, e.g. 'Supply Agreement', 'License Agreement'."
    )
    complexity: Complexity = Field(
        description="'complex' for multi-party, heavily cross-referenced, IP/licensing-heavy "
        "or unusually long contracts; otherwise 'simple'."
    )
    rationale: str = Field(description="One sentence explaining the classification.")


class LLMClause(BaseModel):
    clause_type: str = Field(description="Exactly one of the clause type names provided.")
    quote: str = Field(
        description="Verbatim excerpt copied character-for-character from the contract. "
        "Keep it as short as possible while still containing the relevant term."
    )


class LLMExtraction(BaseModel):
    clauses: list[LLMClause] = Field(default_factory=list)


class LLMClauseRisk(BaseModel):
    index: int = Field(description="Index of the clause in the list provided.")
    severity: Severity
    reason: str = Field(description="One sentence on why this clause is or is not risky.")


class LLMRiskAssessment(BaseModel):
    assessments: list[LLMClauseRisk] = Field(default_factory=list)


class LLMCitation(BaseModel):
    source: int = Field(description="Number of the source passage, e.g. 2 for [2].")
    quote: str = Field(description="Verbatim excerpt from that source supporting the answer.")


class LLMCopilotAnswer(BaseModel):
    answerable: bool = Field(description="False if the sources do not contain the answer.")
    answer: str = Field(description="Concise answer with inline markers like [1], [2].")
    citations: list[LLMCitation] = Field(default_factory=list)


# --------------------------------------------------------------------------- domain


class Clause(BaseModel):
    clause_type: str
    quote: str
    start: int | None = Field(default=None, description="Char offset in the source text.")
    end: int | None = None
    grounded: bool = Field(
        default=False, description="True when the quote was located in the source text."
    )
    match_score: float = 0.0

    @field_validator("clause_type")
    @classmethod
    def _known_type(cls, v: str) -> str:
        if v not in CLAUSE_NAMES:
            raise ValueError(f"unknown clause type: {v!r}")
        return v


class RiskFlag(BaseModel):
    clause_type: str
    severity: Severity
    reason: str
    quote: str
    start: int | None = None
    end: int | None = None


class LLMCall(BaseModel):
    """One model call, recorded for cost/routing analysis."""

    agent: str
    tier: Tier
    model: str
    fallback: bool = False
    cached: bool = False
    prompt_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    latency_s: float = 0.0


class SourcePassage(BaseModel):
    """A retrieved passage shown to the model as [n]."""

    n: int
    contract_id: str
    filename: str | None = None
    start: int
    end: int
    text: str
    clause_types: list[str] = Field(default_factory=list)
    score: float = 0.0


class Citation(BaseModel):
    source: int
    contract_id: str
    filename: str | None = None
    quote: str
    start: int | None = None
    end: int | None = None
    grounded: bool = False


class CopilotAnswer(BaseModel):
    question: str
    answer: str
    answerable: bool
    citations: list[Citation] = Field(default_factory=list)
    sources: list[SourcePassage] = Field(default_factory=list)
    llm_call: LLMCall | None = None
    latency_s: float = 0.0


class ContractStatus(StrEnum):
    processed = "processed"
    needs_review = "needs_review"
    failed = "failed"


class ContractResult(BaseModel):
    contract_id: str
    filename: str | None = None
    status: ContractStatus
    contract_type: str | None = None
    complexity: Complexity | None = None
    extraction_tier: Tier | None = None
    clauses: list[Clause] = Field(default_factory=list)
    risks: list[RiskFlag] = Field(default_factory=list)
    risk_score: int = 0
    llm_calls: list[LLMCall] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    processing_s: float = 0.0
    indexed_passages: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
