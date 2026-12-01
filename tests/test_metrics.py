from core.schemas import Clause
from eval.cuad import GoldSpan
from eval.metrics import evaluate, score_pair, spans_match


def clause(t, s, e, grounded=True):
    return Clause(clause_type=t, quote="q", start=s, end=e, grounded=grounded)


def test_spans_match_uses_shorter_span():
    assert spans_match(0, 100, 10, 20)  # gold contained in prediction
    assert spans_match(10, 20, 0, 100)
    assert not spans_match(0, 10, 10, 20)  # touching, no overlap
    assert not spans_match(0, 10, 8, 30)  # 2 of 10 chars


def test_score_pair_cases():
    g = [GoldSpan(10, 20, "x")]
    span, pres = score_pair([clause("Parties", 12, 18)], g)
    assert (span.tp, span.fp, span.fn) == (1, 0, 0) and pres.tp == 1

    span, pres = score_pair([clause("Parties", 50, 60)], g)  # wrong place
    assert (span.tp, span.fp, span.fn) == (0, 1, 1) and pres.tp == 1

    span, _ = score_pair([clause("Parties", None, None, grounded=False)], g)  # hallucinated
    assert (span.fp, span.fn) == (1, 1)

    span, _ = score_pair([], g)
    assert span.fn == 1
    span, _ = score_pair([clause("Parties", 1, 2)], [])
    assert span.fp == 1
    span, pres = score_pair([], [])
    assert span.tn == 1 and pres.tn == 1


def test_evaluate_aggregates():
    preds = [[clause("Parties", 0, 5), clause("Governing Law", 100, 120)]]
    golds = [{"Parties": [GoldSpan(0, 5, "x")], "Governing Law": [], "Audit Rights": []}]
    r = evaluate(preds, golds, ["Parties", "Governing Law", "Audit Rights"])
    assert (r.span.tp, r.span.fp, r.span.fn, r.span.tn) == (1, 1, 0, 1)
    assert r.span.precision == 0.5 and r.span.recall == 1.0
    assert r.per_type["Parties"].f1 == 1.0
    assert r.macro_f1 == 1.0  # only Parties has gold support


def test_repeated_text_matches_by_content():
    # A title quoted from the header while CUAD labelled the copy in the recital.
    g = [GoldSpan(500, 522, "CO-PROMOTION AGREEMENT")]
    p = Clause(
        clause_type="Document Name", quote="CO-PROMOTION AGREEMENT", start=0, end=22, grounded=True
    )
    span, _ = score_pair([p], g)
    assert span.tp == 1
    # ...but different text at a different place is still a miss
    q = Clause(clause_type="Document Name", quote="SUPPLY CONTRACT", start=0, end=15, grounded=True)
    span, _ = score_pair([q], g)
    assert (span.fp, span.fn) == (1, 1)
