"""Offline tests for the FastAPI service: no request here reaches the model."""

from fastapi.testclient import TestClient

from quizmate.api.routes import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_unknown_learner_and_sessions_return_404():
    assert client.post("/sessions", json={"learner_id": "nobody"}).status_code == 404
    assert client.get("/sessions/nobody-x/history").status_code == 404
    assert client.get("/sessions/riya/history").status_code == 404


def test_new_session_has_empty_history():
    assert client.get("/sessions/riya-zzz999/history").json() == {
        "session_id": "riya-zzz999",
        "summary": "",
        "messages": [],
    }


def test_resume_without_a_pending_question_returns_409():
    assert client.post("/sessions/riya-zzz999/resume", json={"answer": "A"}).status_code == 409
