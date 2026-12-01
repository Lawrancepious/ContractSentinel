"""Citation grounding: find each model-quoted excerpt in the source contract.

LLMs paraphrase, fix typos, change quote characters and skip text with "...".
A quote is only accepted as a citation if it can be located in the source:
exact match first, then a whitespace/case/punctuation-normalised match, then a
fuzzy match. Quotes that cannot be found are kept but marked ``grounded=False``,
which lets the UI hide them and the evaluation measure hallucinated citations.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass

from rapidfuzz import fuzz

_TRANSLATE = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
)
_ELLIPSIS = re.compile(r"\s*(?:\.\s?\.\s?\.|\u2026)\s*")
FUZZY_CUTOFF = 88.0


@dataclass(frozen=True)
class Match:
    start: int
    end: int
    score: float  # 100 = exact


def _normalise(s: str) -> tuple[str, list[int]]:
    """Lowercase, unify quotes/dashes and collapse whitespace.

    Returns the normalised string and, for each of its characters, the index of the
    character in ``s`` it came from.
    """
    out: list[str] = []
    idx: list[int] = []
    prev_space = True  # also strips leading whitespace
    for i, ch in enumerate(s.translate(_TRANSLATE)):
        if ch.isspace():
            if prev_space:
                continue
            out.append(" ")
            idx.append(i)
            prev_space = True
        else:
            out.append(ch.lower())
            idx.append(i)
            prev_space = False
    if out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


class Grounder:
    def __init__(self, text: str) -> None:
        self.text = text
        self._norm, self._map = _normalise(text)

    def _span(self, ns: int, ne: int) -> tuple[int, int]:
        """Map a normalised [ns, ne) span back to the original text."""
        return self._map[ns], self._map[ne - 1] + 1

    def _locate_piece(
        self, piece: str, lo: int = 0, window: tuple[int, int] | None = None
    ) -> Match | None:
        if not piece.strip():
            return None
        # Search inside the window first (text can repeat elsewhere), then everywhere.
        w0, w1 = 0, len(self._norm)
        if window is not None:
            w0, w1 = bisect_left(self._map, window[0]), bisect_left(self._map, window[1])
        lo = max(lo, window[0]) if window else lo
        hi = window[1] if window else len(self.text)

        for a, b in ((lo, hi), (lo, len(self.text)), (0, len(self.text))):
            pos = self.text.find(piece, a, b)
            if pos != -1:
                return Match(pos, pos + len(piece), 100.0)

        npiece, _ = _normalise(piece)
        if not npiece:
            return None
        for a, b in ((w0, w1), (0, len(self._norm))):
            npos = self._norm.find(npiece, a, b)
            if npos != -1:
                s, e = self._span(npos, npos + len(npiece))
                return Match(s, e, 99.0)

        # Fuzzy match, restricted to the window: fuzzy search is O(len(text)).
        # Very short pieces match almost anything, so skip them.
        if len(npiece) < 20:
            return None
        res = fuzz.partial_ratio_alignment(npiece, self._norm[w0:w1], score_cutoff=FUZZY_CUTOFF)
        if res is None or res.dest_end <= res.dest_start:
            return None
        s, e = self._span(w0 + res.dest_start, w0 + res.dest_end)
        return Match(s, e, round(res.score, 1))

    def locate(self, quote: str, window: tuple[int, int] | None = None) -> Match | None:
        """Find ``quote`` in the text; ``window`` limits the (slow) fuzzy search."""
        pieces = [p for p in _ELLIPSIS.split(quote.strip()) if p.strip()]
        if not pieces:
            return None
        if len(pieces) == 1:
            return self._locate_piece(pieces[0], window=window)
        # "first part ... last part": cite from the start of the first to the end of the last.
        first = self._locate_piece(pieces[0], window=window)
        if first is None:
            return None
        last = self._locate_piece(pieces[-1], lo=first.end, window=window)
        if last is None or last.end <= first.start:
            return first
        return Match(first.start, last.end, min(first.score, last.score))
