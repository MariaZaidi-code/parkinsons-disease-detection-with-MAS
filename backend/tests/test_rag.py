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


def test_how_system_decides_question_retrieves_decide_section(store):
    items = store.retrieve_context("How does the system decide if someone has Parkinson's?", k=4)
    assert items
    top_text = items[0]["text"].lower()
    assert "system_architecture" in items[0]["source_id"]
    assert "decides" in top_text or "decide" in top_text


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


def test_ask_greeting_is_friendly(client):
    r = client.post("/api/ask", json={"question": "hello"})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"] == []
    assert "jitter" in body["answer"].lower()


def test_ask_no_match_is_honest(client):
    r = client.post("/api/ask", json={"question": "What is the capital of France?"})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"] == []
    assert "no relevant passages" in body["answer"].lower()


def test_ask_answers_contain_no_numbers_or_jargon(client):
    import re

    for q in [
        "What is jitter and why does it matter?",
        "How does the Tree-of-Thought loop decide when to stop?",
        "What does the critic check before approving an answer?",
        "What is the difference between episodic and short-term memory?",
    ]:
        r = client.post("/api/ask", json={"question": q})
        assert r.status_code == 200, q
        answer = r.json()["answer"]
        assert not re.search(r"\d", answer), f"numeric leak in answer to {q!r}: {answer!r}"
        for jargon in ("TF-IDF", "cosine", "feasibility", "threshold", "knowledge/"):
            assert jargon.lower() not in answer.lower(), f"{jargon} leaked for {q!r}"


def test_case_context_answers_have_no_raw_values(client):
    import re

    from app.ml.ml_agent import ml_agent

    ml_agent._ensure_loaded()
    cid = list(ml_agent._cases.keys())[0]
    r = client.post("/api/ask", json={"question": "Which features matter most?", "case_id": cid})
    assert r.status_code == 200
    answer = r.json()["answer"]
    assert answer.strip()
    assert not re.search(r"\d", answer), f"raw case values leaked: {answer!r}"
    assert "locPctJitter" not in answer and "MDVP" not in answer
    # Jitter/shimmer column variants must not repeat the same phrase five times.
    assert answer.lower().count("jitter is in a range shared by both groups") <= 1, answer


def test_real_mode_prompt_is_plain_and_output_is_scrubbed(client, monkeypatch):
    """Groq/real path: prompt demands plain English, output is scrubbed."""
    import re
    from types import SimpleNamespace

    # Patch the settings object app.api actually uses: test_app reloads the
    # config module (test_eval_runs_mock_small), after which
    # app.core.config.settings and app.api.settings are different objects.
    from app import api as api_mod
    from app.ml.ml_agent import ml_agent

    captured: dict = {}

    def fake_chat(messages, temperature=0.0, tag="", **kwargs):
        captured["messages"] = messages
        return SimpleNamespace(
            text=(
                "Jitter locPctJitter=0.00218 was about 91% higher with a "
                "TF-IDF cosine score of 0.42 and a feasibility threshold "
                "of 0.15 in knowledge/voice_biomarkers.md#3."
            )
        )

    monkeypatch.setattr(api_mod.settings, "llm_mode", "real")
    monkeypatch.setattr(api_mod.llm, "chat", fake_chat)
    ml_agent._ensure_loaded()
    cid = list(ml_agent._cases.keys())[0]
    r = client.post("/api/ask", json={"question": "What is jitter?", "case_id": cid})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "real"
    answer = body["answer"]
    assert not re.search(r"\d", answer), f"numbers survived scrubbing: {answer!r}"
    assert "locPctJitter" not in answer
    assert "tf-idf" not in answer.lower() and "cosine" not in answer.lower()
    system_prompt = captured["messages"][0]["content"].lower()
    assert "plain" in system_prompt and "never include numbers" in system_prompt
    user_prompt = captured["messages"][1]["content"]
    case_section = user_prompt.split("About the selected case")[-1]
    assert not re.search(r"\d", case_section), "raw case values entered the prompt"


def _patch_chain(monkeypatch, outcomes):
    """Fake the provider chain: outcomes maps provider name -> text or exc."""
    from types import SimpleNamespace

    from app import api as api_mod
    from app.core.llm import LLMAuthError

    tried: list[str] = []

    def fake_providers():
        return [
            {"name": name, "base_url": "https://example.invalid/v1", "api_key": "k", "model": "m"}
            for name in outcomes
        ]

    def fake_real_chat(messages, temperature, json_schema, provider=None):
        name = (provider or {}).get("name", "primary")
        tried.append(name)
        outcome = outcomes[name]
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=outcome, parsed=None, tokens_in=1, tokens_out=1,
                               latency_s=0.01, cached=False), 1

    monkeypatch.setattr(api_mod.settings, "llm_mode", "real")
    monkeypatch.setattr(api_mod.llm, "_providers", fake_providers)
    monkeypatch.setattr(api_mod.llm, "_real_chat", fake_real_chat)
    # The disk cache persists across runs; never let a stale entry from a
    # previous run short-circuit the provider chain under test.
    monkeypatch.setattr(api_mod.llm, "_cache_read", lambda key: None)
    monkeypatch.setattr(api_mod.llm, "_cache_write", lambda key, payload: None)
    return tried, LLMAuthError


def test_provider_chain_falls_through_to_openrouter(client, monkeypatch):
    from app.core.llm import LLMAuthError

    tried, _ = _patch_chain(monkeypatch, {
        "groq": LLMAuthError("HTTP 403: network denied"),
        "openrouter": "Jitter is the wobble in pitch from one cycle to the next.",
    })
    r = client.post("/api/ask", json={"question": "What is jitter?"})
    assert r.status_code == 200
    body = r.json()
    assert body["fallback_used"] is False
    assert "wobble in pitch" in body["answer"]
    assert tried == ["groq", "openrouter"]


def test_provider_chain_all_fail_falls_back_to_library(client, monkeypatch):
    from app.core.llm import LLMAuthError

    _patch_chain(monkeypatch, {
        "groq": LLMAuthError("HTTP 403: network denied"),
        "openrouter": LLMAuthError("HTTP 401: bad key"),
        "omniroute": LLMAuthError("connection refused"),
    })
    r = client.post("/api/ask", json={"question": "What is jitter and why does it matter?"})
    assert r.status_code == 200
    body = r.json()
    assert body["fallback_used"] is True
    assert "From the project library" in body["answer"]
    assert "jitter" in body["answer"].lower()
