import pytest
from fastapi.testclient import TestClient

from api.main import app, get_service
from tests.conftest import SAMPLE_CONTRACT


@pytest.fixture
def client(make_service):
    service, _ = make_service()
    app.dependency_overrides[get_service] = lambda: service
    yield TestClient(app)
    app.dependency_overrides.clear()


def upload(client):
    resp = client.post(
        "/contracts", files={"file": ("msa.txt", SAMPLE_CONTRACT.encode(), "text/plain")}
    )
    assert resp.status_code == 201
    return resp.json()


def test_upload_get_and_list(client):
    body = upload(client)
    assert body["status"] == "needs_review" and body["filename"] == "msa.txt"
    assert body["indexed_passages"] > 1
    cid = body["contract_id"]

    got = client.get(f"/contracts/{cid}")
    assert got.status_code == 200 and got.json()["contract_id"] == cid

    listing = client.get("/contracts").json()
    assert listing[0]["contract_id"] == cid and listing[0]["n_high_risk"] == 1


def test_submit_text(client):
    resp = client.post("/contracts/text", json={"text": SAMPLE_CONTRACT})
    assert resp.status_code == 201 and resp.json()["clauses"]


def test_ask_contract_returns_grounded_citation(client):
    cid = upload(client)["contract_id"]
    resp = client.post(f"/contracts/{cid}/ask", json={"question": "Which law governs this?"})
    assert resp.status_code == 200
    ans = resp.json()
    assert ans["answerable"]
    good = [c for c in ans["citations"] if c["grounded"]]
    assert good and SAMPLE_CONTRACT[good[0]["start"] : good[0]["end"]] == good[0]["quote"]

    across = client.post("/ask", json={"question": "Which law governs?"})
    assert across.status_code == 200 and across.json()["answerable"]


def test_errors(client):
    assert client.get("/contracts/nope").status_code == 404
    assert client.post("/contracts/nope/ask", json={"question": "Which law?"}).status_code == 404
    bad = client.post("/contracts", files={"file": ("a.docx", b"x", "application/octet-stream")})
    assert bad.status_code == 415
    assert client.post("/contracts/text", json={"text": "too short"}).status_code == 422
