"""RAG regression tests.

These guard the failure modes found in audit: relative KNOWLEDGE_DIR broke
under the documented `cd backend` launch, the whole markdown file was one
unrankable chunk, numeric training-subject dumps crowded out real text,
zero-similarity docs were always returned, and mock mode never answered.
"""
from __future__ import annotations

import os

import pytest

from app.core.config import settings
from app.core.rag import RagStore


@pytest.fixture()
def store(tmp_path, monkeypatch):
    # Retrieval must work identically from an unrelated working directory.
    monkeypatch.chdir(tmp_path)
    return RagStore()


def test_settings_paths_are_absolute_and_exist():
    for attr in (
        "data_dir", "models_dir", "results_dir", "logs_dir",
        "memory_dir", "reports_dir", "knowledge_dir", "llm_cache_dir",
    ):
        value = getattr(settings, attr)
        assert os.path.isabs(value), f"{attr}={value!r} is not resolved"
    assert os.path.isdir(settings.knowledge_dir)
    assert os.path.isfile(os.path.join(settings.data_dir, "uci_470_pd_speech.csv"))
    assert os.path.isfile(os.path.join(settings.models_dir, "rf_best.pkl"))


def test_corpus_is_chunked_knowledge_notes(store):
    docs = store.ensure_index()
    assert docs, "RAG corpus is empty"
    assert all(len(d["text"]) <= 1000 for d in docs), "chunks must stay passage-sized"
    sources = [d["source_id"] for d in docs]
    assert any(s.startswith("knowledge/voice_biomarkers.md") for s in sources)
    assert any(s.startswith("knowledge/system_architecture.md") for s in sources)
    # No numeric training-subject dumps in the Q&A corpus anymore.
    assert not any(s.startswith("training/") for s in sources)
    # Chunking means more chunks than source files.
    assert len(docs) > 4


def test_jitter_question_retrieves_knowledge_passage(store):
    items = store.retrieve_context("What is jitter and why does it matter?", k=4)
    assert items
    assert items[0]["source_id"].startswith("knowledge/voice_biomarkers.md")
    combined = " ".join(i["text"] for i in items).lower()
    assert "jitter" in combined
    assert "frequency variability" in combined or "perturbation" in combined


@pytest.mark.parametrize("question", [
    "How does the Tree-of-Thought loop decide when to stop?",
    "What does the critic check before approving an answer?",
    "What is the difference between episodic and short-term memory?",
])
def test_suggested_architecture_questions_are_answerable(store, question):
    items = store.retrieve_context(question, k=4)
    assert items, f"no passage retrieved for: {question}"
    assert any("system_architecture" in i["source_id"] for i in items)


def test_unrelated_question_returns_no_context(store):
    assert store.retrieve_context("What is the capital of France?", k=4) == []
    assert store.retrieve_context("   ", k=4) == []


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.api import app

    with TestClient(app) as tc:
        yield tc


def test_ask_mock_answers_from_retrieval(client):
    r = client.post("/api/ask", json={"question": "What is jitter and why does it matter?"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "mock"
    assert body["fallback_used"] is False
    assert body["sources"], "expected retrieved sources"
    assert any("voice_biomarkers" in s for s in body["sources"])
    answer = body["answer"].lower()
    assert "jitter" in answer
    # The old behaviour: a disclaimer claiming no model answered at all.
    assert "no model generated this answer" not in answer


def test_ask_no_match_is_honest(client):
    r = client.post("/api/ask", json={"question": "What is the capital of France?"})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"] == []
    assert "no relevant passages" in body["answer"].lower()
