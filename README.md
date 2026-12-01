<div align="center">

<img src="docs/assets/banner.svg" alt="ContractSentinel: AI contract review with cited answers" width="100%">

<p>
  <a href="https://contractsentinel-1.streamlit.app/"><img alt="Open the live app" src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" height="22"></a>
  <a href="https://github.com/Lawrancepious/ContractSentinel/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Lawrancepious/ContractSentinel/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-agents-1C3C3C?logo=langchain&logoColor=white">
  <img alt="Gemini" src="https://img.shields.io/badge/Gemini-Flash%20%2F%20Flash--Lite-8E75B2?logo=googlegemini&logoColor=white">
  <img alt="Qdrant" src="https://img.shields.io/badge/Qdrant-hybrid%20search-DC244C">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-51%20passing-34D399">
</p>

**A multi-agent AI copilot that reviews contracts, flags risky clauses and answers questions, citing the exact source text.**

**[Live app](https://contractsentinel-1.streamlit.app/)** · [Demo](#demo) · [Architecture](#architecture) · [How it works](#how-it-works) · [Evaluation](#evaluation) · [Run it](#getting-started) · [Roadmap](#roadmap)

</div>

Built with LangGraph, Google Gemini and Qdrant, and evaluated on the expert-labelled [CUAD](https://www.atticusprojectai.org/cuad) dataset. Later phases add Kafka events, Airflow batch jobs, OPA policy-as-code and Kubernetes + Terraform deployment, all on free tiers.

> **Status:** Phases 1 and 2 are done: extraction pipeline, risk scoring, hybrid-search RAG copilot, FastAPI and the Streamlit app. Try it live: **[contractsentinel-1.streamlit.app](https://contractsentinel-1.streamlit.app/)** (pick a sample contract in the sidebar).

---

## Demo

<div align="center">
  <img src="docs/demo/demo.gif" alt="Analyzing a contract: live pipeline progress, risk gauge, clause coverage, then the copilot answering with a highlighted citation" width="100%">
  <br>
  <sub>Real recording, not a mock-up: a CUAD contract goes through the live pipeline (≈10 s on Flash-Lite), then the copilot answers <i>"Does the contract renew automatically?"</i> and highlights the clause it relied on.</sub>
</div>

---

## Why ContractSentinel

Legal and procurement teams read long contracts line by line to find risky terms such as unlimited liability, auto-renewal or one-sided termination. ContractSentinel automates the first pass:

1. **Classifies** the contract and routes it to the cheapest Gemini model that can handle it.
2. **Extracts** the 41 CUAD clause types as verbatim quotes, each tied to a character offset in the source.
3. **Scores risk** per clause with a one-line reason and flags contracts that need a lawyer.
4. **Answers questions** in a copilot that retrieves passages with hybrid search and cites the exact clause behind every claim, or says plainly that the contract doesn't say.

---

## Screenshots

| Welcome | Risk review |
|---|---|
| ![Welcome](docs/screenshots/welcome.png) | ![Risk flags](docs/screenshots/risks.png) |
| **Clause coverage (41 CUAD types)** | **Copilot with verified citations** |
| ![Clauses](docs/screenshots/clauses.png) | ![Copilot](docs/screenshots/copilot.png) |

<details>
<summary>More: highlighted contract text</summary>

![Contract](docs/screenshots/contract.png)

</details>

The UI is a custom-themed Streamlit app. It has an animated risk gauge, a live pipeline stepper driven by LangGraph events, staggered card animations and a clause-coverage grid. Motion is disabled for users who prefer reduced motion.

---

## Architecture

<img src="docs/assets/architecture.svg" alt="Architecture: review pipeline (upload, classify, extract, score risk, store), copilot (question, hybrid search, answer, citation check, cited answer) and the LLM router with Flash-Lite / Flash fallback" width="100%">

<details>
<summary>Detailed component diagram (Mermaid)</summary>

```mermaid
flowchart LR
    U[Streamlit UI] --> S[ContractService]
    A[FastAPI] --> S
    S --> C
    subgraph PIPE[LangGraph pipeline]
        C[Classifier<br/>Flash-Lite] --> E[Clause extractor<br/>chunked + grounded]
        E -->|grounded clauses| R[Risk scorer]
        E -->|none| F[Finalize]
        R --> F
    end
    F --> IDX[Passage indexer]
    IDX -->|dense + sparse vectors| Q[(Qdrant)]
    S --> CP[RAG copilot]
    CP -->|hybrid search, RRF| Q
    C & E & R & CP --> LLM[LLM router<br/>tiering · fallback · retries · cache]
    LLM --> GM[Gemini Flash / Flash-Lite]
    S --> DB[(MongoDB Atlas<br/>or SQLite)]
```

</details>

The Streamlit app and the FastAPI gateway share one service layer ([core/service.py](core/service.py)), so both run exactly the same pipeline.

Target architecture (Phases 3 to 5) adds a Kafka `contract.uploaded` event between the API and the pipeline, an OPA policy-check agent with human-in-the-loop review, and an Airflow DAG for batch re-processing.

---

## How it works

**Cost-aware routing** ([core/llm.py](core/llm.py)). Agents request a *tier*, not a model. Contracts under 20k characters go to Flash-Lite and contracts over 60k go to Flash. In between, a cheap classifier (Flash-Lite, first 8k characters) decides. Every call is logged with its model, tokens and latency.

**Resilience.** A rate limit or overload (HTTP 429/503/504) switches to the other model immediately instead of waiting. Other server errors, timeouts and malformed JSON are retried with exponential backoff and jitter. Each request has a timeout, and a client-side throttle keeps each model under its free-tier requests per minute. Responses and embeddings are cached by content hash, so re-runs cost no quota. MongoDB is optional: if it's unreachable, the app falls back to SQLite and shows why.

**Grounded citations** ([core/grounding.py](core/grounding.py)). LLMs paraphrase, "fix" typos and skip text with "...". Every quote, whether from extraction or from the copilot, is located in the source: exact match, then a case/whitespace/quote-normalised match, then a fuzzy match limited to the passage it came from. Quotes that can't be found are marked `grounded=false`; the UI flags them and the evaluation counts them as errors.

**Hybrid retrieval** ([core/vectorstore.py](core/vectorstore.py), [core/sparse.py](core/sparse.py)). Contracts are split into ~1,200-character passages that keep their character offsets. Each passage is stored in Qdrant with a dense Gemini embedding and a sparse keyword vector (stemmed terms, IDF applied by Qdrant, so it behaves like BM25). Queries run both searches and merge them with Reciprocal Rank Fusion. Dense search alone missed exact legal wording: "Does it renew automatically?" didn't retrieve *"mPhase shall have the right to annually renew…"*. Hybrid search finds it.

**Copilot** ([agents/copilot.py](agents/copilot.py)). The model answers only from numbered passages, cites `[n]` for each claim and copies a supporting quote. Citations to passages it was never shown are dropped, and each quote must be found inside the cited passage. When the sources don't contain the answer, it says so.

**Explainable risk score** ([agents/risk_scorer.py](agents/risk_scorer.py)). The model rates each substantive clause low, medium or high with a reason. The overall score is a fixed formula (`35·high + 12·medium + 2·low`, capped at 100). Any high-risk clause, or a score ≥ 60, sets the status to `needs_review`.

---

## Evaluation

All numbers below come from real runs on the CUAD v1 test split with the default models. Full reports are in [eval/results/](eval/results/).

### Clause extraction (`python -m eval.run_eval --n 25`)

25 randomly sampled contracts (seed 0), all 41 clause types, run on 2026-11-30.

| Metric | Result |
|---|---|
| Clause extraction F1 (span, micro) | **73.5%** (precision 83.8%, recall 65.4%) |
| Clause extraction F1 (span, macro over types) | 51.5% |
| Clause detection F1 (presence only) | 79.1% |
| Quotes grounded in source text | 99.4% |
| Contracts routed to Flash-Lite by the router | 72% |
| LLM calls actually served by Flash-Lite | 97.4% (Flash was overloaded; 17 automatic fallbacks) |
| Avg. processing time per contract | 33.6 s (≈11 s on Flash-Lite, 60–200 s for long contracts on Flash) |
| Failed contracts | 0 of 25 |

Strong on well-defined fields (Parties 100%, Anti-Assignment 100%, Governing Law 97.6%, Document Name 96%). Weakest on nuanced types such as Cap On Liability (20% F1), Covenant Not To Sue and Volume Restriction (0%), mostly from missed clauses rather than wrong ones. Per-type results are in [eval/results/summary.md](eval/results/summary.md); improving recall on these types is next.

Scoring ([eval/metrics.py](eval/metrics.py)) is per (contract, clause type). A true positive needs a grounded prediction that matches a gold span, either by position (≥ 50% overlap of the shorter span) or by text (token Jaccard ≥ 0.5, CUAD's own criterion). A prediction in the wrong place counts as both a false positive and a false negative, and so does a hallucinated quote. As a check of the scorer itself, feeding CUAD's gold spans back through grounding (with case, whitespace and word-drop distortions) gives 100% F1 on all 2,643 test spans.

### Copilot (`python -m eval.run_copilot_eval --n 10`)

9 contracts, 27 positive and 9 negative questions, `gemini-3.5-flash-lite` + `gemini-embedding-2`, hybrid retrieval, top-6 passages. (The run planned 10 contracts; one could not be indexed after the free-tier daily quota ran out.)

| Metric | Result |
|---|---|
| Retrieval recall@6 (gold clause among retrieved passages) | **96.3%** |
| Answers with a correct citation | **81.5%** |
| Citations verified in the source text | 100% |
| Correctly said "not in the contract" on negatives | 88.9% |
| Wrongly said "not in the contract" on positives | 7.4% |
| Avg. answer latency | 3.4 s |

Full report: [eval/results/copilot_summary.md](eval/results/copilot_summary.md).

CUAD's clause questions become copilot questions. *Positive* questions ask about clause types the experts found in that contract; a correct answer must cite a passage that matches a gold span. *Negative* questions ask about clause types the experts did not find, and the copilot should say the contract doesn't answer them.

---

## Tech stack

| Layer | Technology | Phase |
|---|---|---|
| Language | Python 3.11+ | 1 |
| Agents & orchestration | LangGraph | 1 |
| LLM & embeddings | Gemini Flash / Flash-Lite, `gemini-embedding-2` via `google-genai` | 1–2 |
| API & validation | FastAPI, Pydantic | 1 |
| Database / cache | MongoDB Atlas (SQLite fallback) | 1 |
| Vector search | Qdrant (dense + sparse, RRF fusion; Cloud or embedded) | 2 |
| UI | Streamlit with a custom theme and CSS animations | 2 |
| CI | GitHub Actions (ruff, pytest, headless UI tests) | 1–2 |
| Events, policy | Kafka (Redpanda), Open Policy Agent (Rego) | 3 |
| Workflows | Apache Airflow | 4 |
| Platform | Docker, Kubernetes (kind), Terraform, LangSmith | 5 |

---

## Project structure

```
├── agents/
│   ├── classifier.py       # contract type + complexity (Flash-Lite)
│   ├── extractor.py        # chunked clause extraction + grounding + dedup
│   ├── risk_scorer.py      # per-clause severity, deterministic overall score
│   ├── copilot.py          # RAG answers with verified citations
│   └── graph.py            # LangGraph state machine (streams progress)
├── api/main.py             # FastAPI: upload, list, get, ask
├── core/
│   ├── service.py          # shared by API and UI: process, index, ask
│   ├── llm.py              # routing, fallback, retries, throttle, cache
│   ├── embeddings.py       # Gemini embeddings, batched + cached
│   ├── vectorstore.py      # Qdrant passages, hybrid search
│   ├── sparse.py           # keyword vectors for hybrid search
│   ├── grounding.py        # locate quotes in the source text
│   ├── store.py            # MongoDB or SQLite contract store
│   ├── clause_types.py     # the 41 CUAD categories and definitions
│   └── config.py, cache.py, mongo.py, documents.py, schemas.py
├── ui/
│   ├── app.py              # Streamlit app
│   ├── theme.py            # design system: CSS + animated components
│   └── render.py           # safe HTML highlighting helpers
├── eval/                   # CUAD loader, metrics, extraction + copilot evals
├── docs/                   # animated SVG banner + architecture, demo GIF, screenshots
├── samples/                # 3 CUAD contracts for one-click demos
├── tests/                  # 51 offline tests (fake Gemini, in-memory Qdrant, AppTest)
└── .streamlit/config.toml  # theme
```

---

## Getting started

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # then add GEMINI_API_KEY (free at aistudio.google.com)

pytest                          # 51 offline tests, no key needed
streamlit run ui/app.py         # the app: pick a sample contract in the sidebar
uvicorn api.main:app --reload   # API docs at http://localhost:8000/docs
python -m eval.run_eval --n 25  # extraction evaluation (downloads CUAD, ~18 MB)
python -m eval.run_copilot_eval --n 10
```

The embedded Qdrant (used when `QDRANT_URL` is empty) can only be opened by one process, so run either the app or the API locally, or point both at Qdrant Cloud.

Try the API:

```bash
curl -F "file=@contract.pdf" http://localhost:8000/contracts
curl -X POST http://localhost:8000/contracts/<id>/ask \
     -H "Content-Type: application/json" -d '{"question": "Is liability capped?"}'
```

### Deploy on Streamlit Community Cloud (free)

1. Push the repo to GitHub and create an app with main file `ui/app.py`.
2. In **App settings → Secrets**, paste the contents of [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example) with your values. Use Qdrant Cloud and MongoDB Atlas (free tiers), because Streamlit Cloud's disk is wiped on restart.
3. Per-session limits (`CG_UI_MAX_ANALYSES`, `CG_UI_MAX_QUESTIONS`) stop a public demo from spending your whole free-tier quota.

Model names are configurable (`CG_MODEL_LITE`, `CG_MODEL_STANDARD`, `CG_EMBED_MODEL`) because Google renames models often.

### Free-tier limits and troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `429 RESOURCE_EXHAUSTED … PerDay` on Flash | The Gemini free tier allows only **20 Flash requests per day** per project (Flash-Lite allows far more). The quota resets daily at midnight Pacific time. | Nothing breaks: the router falls back to Flash-Lite. For a public demo, set `CG_MODEL_STANDARD=gemini-3.5-flash-lite` to keep everything on Flash-Lite. |
| `MongoDB unreachable … DNS query name does not exist` | Atlas **pauses free M0 clusters** after inactivity, and their DNS records go offline. | Atlas → Database → Clusters → **Resume**. The app uses local SQLite until then. |
| MongoDB connection times out | Your IP isn't on the Atlas allow-list. | Atlas → Network Access → add your IP (or `0.0.0.0/0` for Streamlit Cloud). |
| `Storage folder … already accessed by another instance` | The embedded Qdrant is open in another process (app and API running together). | Run one at a time locally, or set `QDRANT_URL` to use Qdrant Cloud. |

---

## Roadmap

- [x] **Phase 1:** CUAD ingestion, LangGraph agents (classify, extract, risk), model routing with fallback, grounded citations, FastAPI, F1 evaluation, CI
- [x] **Phase 2:** Qdrant hybrid search, RAG copilot with verified citations, copilot evaluation, animated Streamlit UI
- [x] **Phase 2 deploy:** [live on Streamlit Community Cloud](https://contractsentinel-1.streamlit.app/) with MongoDB Atlas
- [ ] **Phase 3:** Kafka event pipeline, OPA policy checks, human-in-the-loop review
- [ ] **Phase 4:** Airflow DAG with compensation steps
- [ ] **Phase 5:** Docker, Kubernetes (kind), Terraform, auto-generated demo GIF
- [ ] **Stretch:** multilingual contracts (Tamil, Hindi)

---

## Data & disclaimer

- Uses only public data from the CUAD dataset (CC BY 4.0, The Atticus Project). The three files in `samples/` are CUAD contracts.
- This is a personal portfolio project and is not legal advice.

---

## Author

**Lawrance Pious A**, AI Engineer
[LinkedIn](https://www.linkedin.com/in/lawrance-pious/) · [GitHub](https://github.com/Lawrancepious)
