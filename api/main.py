"""FastAPI gateway.

The agent pipeline runs synchronously inside the request for now. Phase 3 changes
POST /contracts to publish a ``contract.uploaded`` Kafka event and return 202.

Run:  uvicorn api.main:app --reload
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from core.documents import UnsupportedDocument, load_text
from core.llm import LLMError
from core.mongo import MONGO_ERROR
from core.schemas import ContractResult, ContractStatus, CopilotAnswer
from core.service import ContractService, build_service

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(
    title="ContractSentinel API",
    version="0.2.0",
    description="Upload contracts to extract clauses and score risk, then ask questions "
    "and get answers that cite the exact contract text.",
)


@lru_cache
def get_service() -> ContractService:
    return build_service()


class TextContract(BaseModel):
    text: str = Field(min_length=50, max_length=2_000_000)
    filename: str | None = None


class Turn(BaseModel):
    question: str
    answer: str


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=2_000)
    history: list[Turn] = Field(default_factory=list, max_length=20)


class ContractSummary(BaseModel):
    contract_id: str
    filename: str | None
    status: ContractStatus
    contract_type: str | None
    risk_score: int
    n_clauses: int
    n_high_risk: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mongodb_error": MONGO_ERROR.get("error")}


@app.post("/contracts", response_model=ContractResult, status_code=201)
def upload_contract(
    file: UploadFile = File(...), service: ContractService = Depends(get_service)
) -> ContractResult:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 10 MB.")
    try:
        text = load_text(file.filename or "upload.txt", data)
    except UnsupportedDocument as e:
        raise HTTPException(415, str(e)) from e
    return service.process(text, file.filename)


@app.post("/contracts/text", response_model=ContractResult, status_code=201)
def submit_text(
    body: TextContract, service: ContractService = Depends(get_service)
) -> ContractResult:
    return service.process(body.text, body.filename)


@app.get("/contracts", response_model=list[ContractSummary])
def list_contracts(limit: int = 50, service: ContractService = Depends(get_service)):
    return [
        ContractSummary(
            contract_id=r.contract_id,
            filename=r.filename,
            status=r.status,
            contract_type=r.contract_type,
            risk_score=r.risk_score,
            n_clauses=len(r.clauses),
            n_high_risk=sum(f.severity == "high" for f in r.risks),
        )
        for r in service.list(limit=min(limit, 200))
    ]


@app.get("/contracts/{contract_id}", response_model=ContractResult)
def get_contract(
    contract_id: str, service: ContractService = Depends(get_service)
) -> ContractResult:
    result = service.get(contract_id)
    if result is None:
        raise HTTPException(404, "Contract not found.")
    return result


def _ask(service: ContractService, body: Question, contract_id: str | None) -> CopilotAnswer:
    history = [(t.question, t.answer) for t in body.history]
    try:
        return service.ask(body.question, contract_id=contract_id, history=history)
    except LLMError as e:
        raise HTTPException(503, f"The language model is unavailable: {e}") from e


@app.post("/contracts/{contract_id}/ask", response_model=CopilotAnswer)
def ask_contract(
    contract_id: str, body: Question, service: ContractService = Depends(get_service)
) -> CopilotAnswer:
    if service.get(contract_id) is None:
        raise HTTPException(404, "Contract not found.")
    return _ask(service, body, contract_id)


@app.post("/ask", response_model=CopilotAnswer)
def ask_all(body: Question, service: ContractService = Depends(get_service)) -> CopilotAnswer:
    """Ask across every indexed contract."""
    return _ask(service, body, None)
