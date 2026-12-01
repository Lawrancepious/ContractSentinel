"""Headless tests of the Streamlit app with a fake service (no API key needed)."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import core.service
from tests.conftest import SAMPLE_CONTRACT
from ui.render import Highlight, context_window, esc, highlight

APP = str(Path(__file__).resolve().parent.parent / "ui" / "app.py")


@pytest.fixture
def fake_service(make_service, monkeypatch):
    service, _ = make_service()
    monkeypatch.setattr(core.service, "build_service", lambda settings=None: service)
    st.cache_resource.clear()
    yield service
    st.cache_resource.clear()


def html_of(at: AppTest) -> str:
    return " ".join(e.value for e in at.get("html"))


def run(at: AppTest) -> AppTest:
    at.run(timeout=30)
    assert not at.exception, at.exception
    return at


def test_welcome_page_without_contracts(fake_service):
    at = run(AppTest.from_file(APP))
    page = html_of(at)
    assert "Review contracts in seconds" in page and "@keyframes" in page
    assert any("GEMINI_API_KEY" in e.value for e in at.sidebar.error)


def test_every_view_renders_for_a_reviewed_contract(fake_service):
    result = fake_service.process(SAMPLE_CONTRACT, "msa.txt")
    at = run(AppTest.from_file(APP))
    assert at.session_state.selected == result.contract_id
    page = html_of(at)
    assert "Msa" in page and "RISK / 100" in page and "Needs review" in page
    for view in ["Risks", "Clauses", "Copilot", "Contract", "Run details"]:
        at.session_state.view = view
        run(at)
        if view == "Risks":
            assert "Uncapped Liability" in html_of(at)
        if view == "Clauses":
            assert "Clause coverage" in html_of(at)


def test_copilot_chat_shows_cited_answer(fake_service):
    fake_service.process(SAMPLE_CONTRACT, "msa.txt")
    at = run(AppTest.from_file(APP))
    at.session_state.view = "Copilot"
    run(at)
    at.chat_input[0].set_value("Which law governs this agreement?")
    run(at)
    assert at.session_state.questions == 1
    rendered = " ".join(m.value for m in at.markdown)
    assert "New York law governs" in rendered
    assert any(e.label.startswith("[") for e in at.expander)  # citation expander


def test_highlight_escapes_and_does_not_overlap():
    text = "Fee is $100 <b>now</b>. Liability is unlimited."
    out = highlight(
        text,
        [
            Highlight(24, 47, "high", "Uncapped Liability"),
            Highlight(30, 40, "clause"),  # overlaps the first -> dropped
        ],
    )
    assert "&lt;b&gt;" in out and "&#36;100" in out
    assert out.count("<mark") == 1 and 'title="Uncapped Liability"' in out
    assert esc("a\nb") == "a<br>b"


def test_context_window_snaps_to_words():
    text = "alpha beta gamma delta epsilon zeta eta theta"
    s, e = context_window(text, 17, 22, pad=8)  # "delta"
    assert text[s:e].startswith("beta") or text[s:e].startswith("gamma")
    assert not text[s:e].startswith(" ") and "delta" in text[s:e]


def test_style_blocks_survive_the_html_sanitizer():
    """st.html (DOMPurify) deletes a style block whose text has '<' + letter."""
    import re

    from ui import theme

    blocks = [
        theme.GLOBAL_CSS,
        theme.hero(),
        theme.risk_gauge(40),
        theme.stepper({"classify"}, "x"),
    ]
    blocks.append(theme.risk_summary({"high": 1, "medium": 0, "low": 2}))
    for html_ in blocks:
        for m in re.finditer(r"<style>(.*?)</style>", html_, re.S):
            assert not re.search(r"<[/\w]", m.group(1))
        assert "<svg" not in html_  # SVG is stripped by st.html as well
