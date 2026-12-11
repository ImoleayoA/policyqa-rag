import csv
from pathlib import Path

from fastapi.testclient import TestClient

import app

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app.app)


def test_health_contract():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["content-type"].startswith("application/json")


def test_question_validation_contract():
    for payload in ({}, {"question": ""}, {"question": "x" * 1001}, {"question": 45}, {"question": "   "}, {"question": "\n\t"}):
        response = client.post("/ask", json=payload)
        assert response.status_code == 422
        assert set(response.json()) == {"error"}
        assert response.headers["content-type"].startswith("application/json")


def test_ask_response_contract(monkeypatch):
    question = "Question exactly as sent? "
    monkeypatch.setattr(app, "answer_question", lambda received: {
        "question": received, "answered": True, "answer": "Supported answer.",
        "citations": [{"doc_id": "01_annual_leave_policy", "section": "3", "quote": "source quote"}],
    })
    response = client.post("/ask", json={"question": question})
    assert response.status_code == 200
    result = response.json()
    assert result["question"] == question
    assert result["answered"] is True
    assert result["citations"][0]["doc_id"] == "01_annual_leave_policy"
    assert response.headers["content-type"].startswith("application/json")


def test_internal_failure_is_a_json_error(monkeypatch):
    monkeypatch.setattr(app, "answer_question", lambda _question: (_ for _ in ()).throw(RuntimeError("private detail")))
    safe_client = TestClient(app.app, raise_server_exceptions=False)
    response = safe_client.post("/ask", json={"question": "hello"})
    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"error": "internal server error"}


def test_evaluation_input_has_all_fifteen_rows():
    with (ROOT / "test_questions.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 15
    assert list(rows[0]) == ["id", "question"]
