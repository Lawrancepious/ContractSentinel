import pytest

from core.documents import UnsupportedDocument, chunk_spans, load_text
from core.grounding import Grounder

TEXT = (
    "This Agreement shall be governed by the laws of the State of New York.\n\n"
    "Either party may terminate   this Agreement upon ninety (90) days’ written notice."
)


@pytest.fixture
def g():
    return Grounder(TEXT)


def test_exact_match(g):
    m = g.locate("the laws of the State of New York")
    assert m and m.score == 100 and TEXT[m.start : m.end] == "the laws of the State of New York"


def test_normalised_match_handles_case_whitespace_and_quotes(g):
    m = g.locate("EITHER PARTY MAY TERMINATE this agreement upon ninety (90) days' written notice")
    assert m is not None and m.score == 99
    assert TEXT[m.start : m.end].startswith("Either party may terminate")
    assert TEXT[m.start : m.end].endswith("written notice")


def test_ellipsis_spans_first_to_last_piece(g):
    m = g.locate("This Agreement shall be governed ... State of New York")
    assert m and TEXT[m.start : m.end] == TEXT[: TEXT.index(".")]


def test_fuzzy_match_for_paraphrase(g):
    m = g.locate("Either party can terminate this Agreement upon ninety days written notice")
    assert m is not None and 88 <= m.score < 99


def test_invented_text_is_rejected(g):
    assert g.locate("The supplier shall deliver pizzas every Friday afternoon.") is None
    assert g.locate("   ") is None


def test_fuzzy_search_respects_window(g):
    paraphrase = "Either party can terminate this Agreement upon ninety days written notice"
    assert g.locate(paraphrase, window=(0, 70)) is None
    assert g.locate(paraphrase, window=(70, len(TEXT))) is not None


def test_chunk_spans_cover_text_with_overlap():
    text = ("Lorem ipsum dolor sit amet. " * 40 + "\n\n") * 30
    spans = chunk_spans(text, size=5_000, overlap=200)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    for (s1, e1), (s2, _) in zip(spans, spans[1:], strict=False):
        assert s2 < e1  # overlap
        assert e1 - s1 <= 5_000
    # breaks prefer paragraph boundaries
    assert all(text[e - 2 : e] == "\n\n" for _, e in spans[:-1])


def test_short_text_is_one_chunk():
    assert chunk_spans("abc", 100, 10) == [(0, 3)]


def test_load_text():
    assert load_text("a.txt", "café".encode()) == "café"
    with pytest.raises(UnsupportedDocument):
        load_text("a.docx", b"x")
