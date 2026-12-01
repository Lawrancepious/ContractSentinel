"""Clause extraction metrics against CUAD gold labels.

Scored per (contract, clause type) pair:

- TP: the contract has a gold span for the type and at least one grounded
  prediction matches a gold span. A match is either
    * position: the spans overlap by >= 50% of the shorter of the two, or
    * text: token Jaccard similarity >= 0.5 (CUAD's own criterion). This covers
      text that repeats, e.g. a title in the header and again in the recital,
      where CUAD labels only one occurrence.
- FN: a gold span exists but no prediction matches it.
- FP: the type was predicted but there is no gold span, or none of the
  predictions match (so a wrong citation counts as both FP and FN).
- TN: neither gold nor prediction.

Ungrounded predictions (quotes not found in the text) count as predictions that
cannot match, so hallucinated citations are penalised.

``presence_*`` metrics ignore spans and only ask "did it detect the clause type?".
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from core.schemas import Clause
from eval.cuad import GoldSpan

MIN_OVERLAP = 0.5
MIN_JACCARD = 0.5
_TOKEN = re.compile(r"\w+")


def spans_match(ps: int, pe: int, gs: int, ge: int, min_overlap: float = MIN_OVERLAP) -> bool:
    inter = min(pe, ge) - max(ps, gs)
    if inter <= 0:
        return False
    shorter = min(pe - ps, ge - gs)
    return shorter > 0 and inter / shorter >= min_overlap


def text_jaccard(a: str, b: str) -> float:
    ta, tb = set(_TOKEN.findall(a.lower())), set(_TOKEN.findall(b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def clause_matches(p: Clause, g: GoldSpan) -> bool:
    if not p.grounded or p.start is None or p.end is None:
        return False
    return spans_match(p.start, p.end, g.start, g.end) or (
        text_jaccard(p.quote, g.text) >= MIN_JACCARD
    )


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def add(self, other: Counts) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.tn += other.tn

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def support(self) -> int:
        return self.tp + self.fn


def score_pair(preds: list[Clause], gold: list[GoldSpan]) -> tuple[Counts, Counts]:
    """Return (span-level counts, presence-level counts) for one contract/type pair."""
    span, presence = Counts(), Counts()
    has_pred, has_gold = bool(preds), bool(gold)

    if has_gold and has_pred:
        presence.tp = 1
    elif has_gold:
        presence.fn = 1
    elif has_pred:
        presence.fp = 1
    else:
        presence.tn = 1

    if not has_gold and not has_pred:
        span.tn = 1
    elif not has_gold:
        span.fp = 1
    elif not has_pred:
        span.fn = 1
    else:
        matched = any(clause_matches(p, g) for p in preds for g in gold)
        if matched:
            span.tp = 1
        else:
            span.fp, span.fn = 1, 1
    return span, presence


@dataclass
class Report:
    span: Counts = field(default_factory=Counts)
    presence: Counts = field(default_factory=Counts)
    per_type: dict[str, Counts] = field(default_factory=lambda: defaultdict(Counts))

    @property
    def macro_f1(self) -> float:
        scored = [c.f1 for c in self.per_type.values() if c.support > 0]
        return sum(scored) / len(scored) if scored else 0.0


def evaluate(
    predictions: list[list[Clause]],
    golds: list[dict[str, list[GoldSpan]]],
    clause_types: list[str],
) -> Report:
    report = Report()
    for preds, gold in zip(predictions, golds, strict=True):
        by_type: dict[str, list[Clause]] = defaultdict(list)
        for c in preds:
            by_type[c.clause_type].append(c)
        for t in clause_types:
            span, presence = score_pair(by_type.get(t, []), gold.get(t, []))
            report.span.add(span)
            report.presence.add(presence)
            report.per_type[t].add(span)
    return report
