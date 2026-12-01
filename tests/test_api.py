
from fastapi.testclient import TestClient
from unittest.mock import patch

from app import app, get_answer
from config import API_KEY

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_invalid_api_key():
    response = client.post(
        "/ask",
        json={"question": "Leave policy"},
        headers={"x-api-key": "wrong"}
    )

    assert response.status_code == 401

def test_empty_question():
    response = client.post(
        "/ask",
        json={"question": ""},
        headers={"x-api-key": API_KEY}
    )

    assert response.status_code in [200, 500]

def test_get_answer():
    documents = [{
        "text": "Employees get annual leave.",
        "file": "leave_policy.pdf",
        "page": 4
    }]

    answer = get_answer("Leave policy", documents)

    assert "leave_policy.pdf" in answer

def test_mocked_llm():
    documents = [{
        "text": "Employees get annual leave.",
        "file": "leave_policy.pdf",
        "page": 4
    }]

    with patch(
        "app.get_answer",
        return_value="Employees get annual leave. [leave_policy.pdf, p.4]"
    ):
        answer = get_answer("Leave policy", documents)

    assert "leave_policy.pdf" in answer

def test_citation_validation():
    from app import validate_citation

    documents = [{
        "file": "leave_policy.pdf",
        "page": 4,
        "text": "Annual leave policy"
    }]

    assert validate_citation(
        "Annual leave is available [leave_policy.pdf, p.4]",
        documents
    )
