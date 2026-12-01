PY ?= python

.PHONY: install lint test api ui eval eval-smoke eval-copilot

install:
	$(PY) -m pip install -r requirements-dev.txt

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

test:
	$(PY) -m pytest

api:
	$(PY) -m uvicorn api.main:app --reload --port 8000

ui:
	$(PY) -m streamlit run ui/app.py

# Clause extraction on the CUAD test split (needs GEMINI_API_KEY)
eval:
	$(PY) -m eval.run_eval --split test --n 25

# Two contracts, quick sanity check of the whole pipeline
eval-smoke:
	$(PY) -m eval.run_eval --split test --n 2

# RAG copilot: retrieval recall, citation accuracy, abstention
eval-copilot:
	$(PY) -m eval.run_copilot_eval --n 10
