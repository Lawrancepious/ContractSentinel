"""Keyword (sparse) vectors for hybrid search.

Text becomes a bag of lightly stemmed terms, each hashed to a stable integer id.
Qdrant applies IDF weighting server-side (``Modifier.IDF``), so together with
term frequency this behaves like BM25. It catches exact legal wording ("renew",
"indemnify", "escrow") that dense embeddings can rank too low.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")
# Applied in order; the first suffix that leaves a stem of >= 4 chars is removed.
_SUFFIXES = (
    "ingly", "ings", "ing", "ions", "ion", "ments", "ment", "ally", "ly",
    "ies", "es", "ed", "al", "s", "e",
)  # fmt: skip
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "either",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "other",
        "shall",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "under",
        "upon",
        "was",
        "were",
        "what",
        "when",
        "where",
        "whether",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "any",
        "all",
        "each",
        "party",
        "parties",
        "agreement",
        "contract",
        "hereunder",
        "herein",
        "thereof",
    ]
)


def stem(word: str) -> str:
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)]
    return word


def terms(text: str) -> list[str]:
    return [stem(w) for w in _TOKEN.findall(text.lower()) if w not in STOPWORDS and len(w) > 1]


def term_id(term: str) -> int:
    return int.from_bytes(hashlib.blake2b(term.encode(), digest_size=4).digest(), "big")


def sparse_vector(text: str) -> tuple[list[int], list[float]]:
    """(indices, values) with term frequencies; empty if the text has no terms."""
    counts: Counter[int] = Counter(term_id(t) for t in terms(text))
    indices = sorted(counts)
    return indices, [float(counts[i]) for i in indices]
