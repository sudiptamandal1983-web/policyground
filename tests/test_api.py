from fastapi.testclient import TestClient

from policyground.api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_ask_returns_cited_answer():
    r = client.post("/ask", json={"question": "What is the maximum loan-to-value for new equipment?",
                                  "as_of": "2025-06-30"})
    body = r.json()["answer"]
    assert r.status_code == 200 and not body["abstained"] and body["citations"]
    assert body["retrieved"] == []  # internal retrieval details are not exposed


def test_rejects_bad_access_level():
    assert client.post("/ask", json={"question": "abc def", "user_access": "admin"}).status_code == 422
