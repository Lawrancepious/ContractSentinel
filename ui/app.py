"""ContractSentinel: Streamlit UI (dashboard + copilot).

Run locally:   streamlit run ui/app.py
Streamlit Community Cloud: main file ``ui/app.py``; put GEMINI_API_KEY (and
optionally QDRANT_URL, QDRANT_API_KEY, MONGODB_URI) in the app's Secrets.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="ContractSentinel", page_icon="⚖️", layout="wide")


def _load_secrets() -> None:
    """Expose Streamlit Cloud secrets as environment variables for core.config."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, str | int | float | bool):
                os.environ.setdefault(key, str(value))
    except Exception:  # no secrets file locally
        pass


_load_secrets()

from core.clause_types import CLAUSE_NAMES, CLAUSE_TYPES  # noqa: E402
from core.config import get_settings  # noqa: E402
from core.documents import UnsupportedDocument, load_text  # noqa: E402
from core.llm import LLMError  # noqa: E402
from core.mongo import MONGO_ERROR  # noqa: E402
from core.schemas import ContractResult, CopilotAnswer  # noqa: E402
from core.service import ContractService, build_service  # noqa: E402
from ui import theme  # noqa: E402
from ui.render import Highlight, context_window, esc, highlight, quote_block, scroll_box  # noqa: E402

SAMPLES_DIR = ROOT / "samples"
# Guard rails for a public demo that spends the owner's free-tier quota.
MAX_ANALYSES = int(os.environ.get("CG_UI_MAX_ANALYSES", "6"))
MAX_QUESTIONS = int(os.environ.get("CG_UI_MAX_QUESTIONS", "40"))
MAX_CHARS = int(os.environ.get("CG_UI_MAX_CHARS", "150000"))

STATUS_DOT = {"needs_review": ":red[●]", "processed": ":green[●]", "failed": ":gray[●]"}


def display_name(r: ContractResult) -> str:
    """'co_branding_agreement.txt' -> 'Co Branding Agreement'."""
    if not r.filename:
        return r.contract_id
    stem = r.filename.rsplit(".", 1)[0] if "." in r.filename else r.filename
    pretty = stem.replace("_", " ").replace("-", " ").strip()
    return pretty.title() if pretty.islower() else pretty


SUGGESTED = [
    "Can either party terminate for convenience? With how much notice?",
    "Is liability capped? What is the cap and what is excluded?",
    "Does the contract renew automatically?",
    "Who owns intellectual property created under this agreement?",
]
RISK_RELEVANT_MISSING = ["Cap On Liability", "Governing Law", "Insurance", "Warranty Duration"]
VIEWS = ["Risks", "Clauses", "Copilot", "Contract", "Run details"]
VIEW_ICONS = {
    "Risks": ":material/warning:",
    "Clauses": ":material/list_alt:",
    "Copilot": ":material/forum:",
    "Contract": ":material/description:",
    "Run details": ":material/monitoring:",
}


@st.cache_resource(show_spinner=False)
def get_service() -> ContractService:
    return build_service()


def ss_default(key: str, value):
    if key not in st.session_state:
        st.session_state[key] = value
    return st.session_state[key]


# ----------------------------------------------------------------------------- actions


def analyze(service: ContractService, text: str, filename: str) -> None:
    if st.session_state.analyses >= MAX_ANALYSES:
        st.sidebar.error(f"Demo limit reached ({MAX_ANALYSES} analyses per session).")
        return
    if len(text) > MAX_CHARS:
        st.sidebar.error(f"This demo accepts contracts up to {MAX_CHARS:,} characters.")
        return

    # Live progress driven by the LangGraph node events.
    placeholder = st.empty()
    done: set[str] = set()
    title = f"Reviewing {filename}"
    placeholder.html(theme.stepper(done, title))

    def on_step(node: str) -> None:
        if node == "finalize":
            done.add("assess_risk")  # finalize also covers the "no clauses" branch
        done.add(node)
        placeholder.html(theme.stepper(done, title))

    result = service.process(text, filename, on_step=on_step)
    placeholder.empty()
    st.session_state.analyses += 1
    st.session_state.selected = result.contract_id
    st.session_state.view = "Risks"
    st.rerun()


def ask(service: ContractService, question: str, contract_id: str | None, chat_key: str) -> None:
    if st.session_state.questions >= MAX_QUESTIONS:
        st.error(f"Demo limit reached ({MAX_QUESTIONS} questions per session).")
        return
    chat = st.session_state.chats.setdefault(chat_key, [])
    history = [(t.question, t.answer) for t in chat]
    with st.chat_message("user"):
        st.markdown(esc(question), unsafe_allow_html=True)
    thinking = st.empty()
    thinking.html(theme.typing_indicator())
    try:
        answer = service.ask(question, contract_id=contract_id, history=history)
    except LLMError as e:
        thinking.empty()
        st.error(f"The language model is unavailable right now: {e}")
        return
    thinking.empty()
    st.session_state.questions += 1
    chat.append(answer)


# ----------------------------------------------------------------------------- sidebar


def sidebar(service: ContractService, settings) -> None:
    sb = st.sidebar
    with sb:
        st.html(theme.brand())

    has_key = bool(settings.gemini_api_key)
    if not has_key:
        sb.error("GEMINI_API_KEY is not set. Add it to .env or the app's Secrets.")

    sb.markdown("##### Analyze a contract")
    up = sb.file_uploader("PDF or TXT", type=["pdf", "txt"], label_visibility="collapsed")
    if sb.button(
        "Analyze upload",
        icon=":material/bolt:",
        type="primary",
        disabled=not (has_key and up),
        width="stretch",
    ):
        try:
            analyze(service, load_text(up.name, up.getvalue()), up.name)
        except UnsupportedDocument as e:
            sb.error(str(e))

    samples = sorted(p.name for p in SAMPLES_DIR.glob("*.txt"))
    if samples:
        pick = sb.selectbox(
            "Or try a sample (CUAD)",
            samples,
            format_func=lambda n: n.removesuffix(".txt").replace("_", " ").title(),
        )
        if sb.button(
            "Analyze sample", icon=":material/science:", disabled=not has_key, width="stretch"
        ):
            analyze(service, (SAMPLES_DIR / pick).read_text(encoding="utf-8"), pick)

    contracts = service.list(limit=100)
    if contracts:
        sb.markdown("##### Reviewed contracts")
        ids = [c.contract_id for c in contracts]
        labels = {
            c.contract_id: f"{STATUS_DOT[c.status.value]} **{c.risk_score}** · {display_name(c)}"
            for c in contracts
        }
        if st.session_state.get("selected") not in ids:
            st.session_state.selected = ids[0]
        sb.radio(
            "Contracts",
            ids,
            format_func=labels.get,
            key="selected",
            label_visibility="collapsed",
        )

    with sb.expander("Configuration", icon=":material/tune:"):
        st.write(f"Models: `{settings.model_lite}` / `{settings.model_standard}`")
        st.write(f"Embeddings: `{settings.embed_model}` ({settings.embed_dim}d)")
        st.write("Vector DB: " + ("Qdrant Cloud" if settings.qdrant_url else "embedded Qdrant"))
        st.write(
            "Storage: " + ("MongoDB" if settings.mongodb_uri and not MONGO_ERROR else "SQLite")
        )
        if MONGO_ERROR:
            st.warning(f"MongoDB unreachable, using local storage: {MONGO_ERROR['error']}")
        st.caption(
            f"Session usage: {st.session_state.analyses}/{MAX_ANALYSES} analyses, "
            f"{st.session_state.questions}/{MAX_QUESTIONS} questions."
        )


# ----------------------------------------------------------------------------- views


def header(r: ContractResult) -> None:
    grounded = sum(c.grounded for c in r.clauses)
    high = sum(f.severity == "high" for f in r.risks)
    tier = {"lite": "Flash-Lite", "standard": "Flash"}.get(r.extraction_tier or "", "-")
    stats = [
        ("Clauses found", str(grounded), f"{len({c.clause_type for c in r.clauses})} clause types"),
        ("High-risk", str(high), f"{len(r.risks)} clauses rated"),
        ("Model", tier, f"{r.complexity or 'unknown'} contract"),
        ("Processing", f"{r.processing_s:.0f}s", f"{len(r.llm_calls)} LLM calls"),
    ]
    st.html(
        theme.contract_header(display_name(r), r.contract_type, r.status.value, r.risk_score, stats)
    )
    if r.errors:
        with st.expander(f"{len(r.errors)} warning(s) during processing", icon=":material/info:"):
            for e in r.errors:
                st.write(f"- {e}")


def risks_view(r: ContractResult) -> None:
    if not r.risks:
        st.info("No risk flags. Either no substantive clauses were found or all were rated safe.")
        return
    counts = {s: sum(f.severity == s for f in r.risks) for s in ("high", "medium", "low")}
    st.html(
        theme.section_title("Risk flags", "Each clause rated by the risk agent, with its reason.")
    )
    st.html(theme.risk_summary(counts))
    show_low = st.toggle("Show low-risk clauses", value=False)
    shown = [f for f in r.risks if show_low or f.severity != "low"]
    if shown:
        st.html(theme.risk_cards(shown))
    else:
        st.caption("Only low-risk clauses. Turn on the toggle to see them.")


def clauses_view(r: ContractResult) -> None:
    by_type: dict[str, list] = {}
    for c in r.clauses:
        by_type.setdefault(c.clause_type, []).append(c)
    if not by_type:
        st.info("No clauses extracted.")
        return
    st.html(
        theme.section_title(
            "Clause coverage",
            f"{len(by_type)} of {len(CLAUSE_NAMES)} CUAD clause types found. Hover a tile for its definition.",
        )
    )
    st.html(
        theme.coverage_grid({k: len(v) for k, v in by_type.items()}, CLAUSE_NAMES, CLAUSE_TYPES)
    )
    missing = [t for t in RISK_RELEVANT_MISSING if t not in by_type]
    if missing:
        st.warning("Not found in this contract: " + ", ".join(missing), icon=":material/search:")
    st.html(theme.section_title("Extracted clauses"))
    for name in CLAUSE_NAMES:
        items = by_type.get(name)
        if not items:
            continue
        with st.expander(f"{name} ({len(items)})"):
            st.caption(CLAUSE_TYPES[name])
            for c in items:
                if not c.grounded:
                    st.warning("Model quote could not be found in the contract text.", icon="⚠️")
                st.markdown(quote_block(c.quote), unsafe_allow_html=True)


def render_answer(service: ContractService, a: CopilotAnswer) -> None:
    st.markdown(esc(a.answer), unsafe_allow_html=True)
    if not a.answerable:
        st.caption("The retrieved passages did not contain an answer.")
    for c in a.citations:
        where = c.filename or c.contract_id
        title = f"[{c.source}] {where}" + (f" · chars {c.start:,}–{c.end:,}" if c.grounded else "")
        icon = ":material/verified:" if c.grounded else ":material/report:"
        with st.expander(title, icon=icon):
            if not c.grounded:
                st.warning("This quote could not be verified in the contract.", icon="⚠️")
                st.markdown(quote_block(c.quote), unsafe_allow_html=True)
                continue
            text = service.get_text(c.contract_id)
            if text is None:
                st.markdown(quote_block(c.quote), unsafe_allow_html=True)
                continue
            s, e = context_window(text, c.start, c.end)
            body = highlight(text, [Highlight(c.start, c.end, "cite")], s, e)
            st.markdown(scroll_box(f"…{body}…", 260), unsafe_allow_html=True)
    if a.llm_call:
        st.caption(
            f"{a.llm_call.model}{' (fallback)' if a.llm_call.fallback else ''} · "
            f"{len(a.sources)} passages retrieved · {a.latency_s:.1f}s"
        )


def copilot_view(service: ContractService, r: ContractResult) -> None:
    if not r.indexed_passages:
        st.warning("This contract has not been indexed for search, so the copilot can't use it.")
        return
    st.html(
        theme.section_title(
            "Copilot", "Answers come only from the contract, and every claim cites its clause."
        )
    )
    across = st.toggle("Search across all reviewed contracts", value=False)
    contract_id = None if across else r.contract_id
    chat_key = "__all__" if across else r.contract_id
    chat = st.session_state.chats.setdefault(chat_key, [])

    for turn in chat:
        with st.chat_message("user"):
            st.markdown(esc(turn.question), unsafe_allow_html=True)
        with st.chat_message("assistant"):
            render_answer(service, turn)

    if not chat:
        st.caption("Try one of these:")
        cols = st.columns(2)
        for i, q in enumerate(SUGGESTED):
            if cols[i % 2].button(
                q, key=f"suggest-{chat_key}-{i}", icon=":material/arrow_outward:", width="stretch"
            ):
                ask(service, q, contract_id, chat_key)
                st.rerun()

    question = st.chat_input("Ask about this contract…", key=f"chat-{chat_key}")
    if question:
        ask(service, question, contract_id, chat_key)
        st.rerun()


def contract_view(service: ContractService, r: ContractResult) -> None:
    text = service.get_text(r.contract_id)
    if text is None:
        st.info("The contract text is not available.")
        return
    st.html(theme.section_title("Contract text", "Hover over a highlight to see its clause type."))
    mode = st.segmented_control(
        "Highlight", ["Risk flags", "All clauses", "None"], default="Risk flags"
    )
    spans: list[Highlight] = []
    if mode == "Risk flags":
        order = {"high": 0, "medium": 1, "low": 2}
        for f in sorted(r.risks, key=lambda f: order[f.severity.value]):
            if f.start is not None:
                spans.append(Highlight(f.start, f.end, f.severity.value, f.clause_type))
    elif mode == "All clauses":
        spans = [
            Highlight(c.start, c.end, "clause", c.clause_type)
            for c in r.clauses
            if c.grounded and c.start is not None
        ]
    st.markdown(scroll_box(highlight(text, spans), 640), unsafe_allow_html=True)


def details_view(r: ContractResult) -> None:
    st.html(theme.section_title("Run details", "Every model call, for cost and routing analysis."))
    rows = [
        {
            "agent": c.agent,
            "model": c.model,
            "fallback": c.fallback,
            "cached": c.cached,
            "prompt tokens": c.prompt_tokens,
            "output tokens": c.output_tokens,
            "thinking tokens": c.thinking_tokens,
            "latency (s)": c.latency_s,
        }
        for c in r.llm_calls
    ]
    st.dataframe(rows, width="stretch", hide_index=True)
    st.write(
        f"Complexity: **{r.complexity or '-'}** · extraction tier: **{r.extraction_tier or '-'}** · "
        f"passages indexed: **{r.indexed_passages}**"
    )
    st.download_button(
        "Download result (JSON)",
        r.model_dump_json(indent=2),
        file_name=f"{r.contract_id}.json",
        mime="application/json",
        icon=":material/download:",
    )


# ----------------------------------------------------------------------------- main


def main() -> None:
    st.html(theme.GLOBAL_CSS)
    settings = get_settings()
    ss_default("analyses", 0)
    ss_default("questions", 0)
    ss_default("chats", {})
    ss_default("view", "Risks")

    try:
        service = get_service()
    except RuntimeError as e:
        if "already accessed by another instance" in str(e):
            st.error(
                "The embedded Qdrant database is open in another process (probably the "
                "API). Stop it, or set QDRANT_URL to use Qdrant Cloud."
            )
            st.stop()
        raise

    sidebar(service, settings)

    selected = st.session_state.get("selected")
    result = service.get(selected) if selected else None
    if result is None:
        st.html(theme.hero())
        return

    header(result)
    view = st.segmented_control(
        "View",
        VIEWS,
        format_func=lambda v: f"{VIEW_ICONS[v]} {v}",
        key="view",
        label_visibility="collapsed",
        required=True,
    )
    if view == "Risks":
        risks_view(result)
    elif view == "Clauses":
        clauses_view(result)
    elif view == "Copilot":
        copilot_view(service, result)
    elif view == "Contract":
        contract_view(service, result)
    else:
        details_view(result)


main()
