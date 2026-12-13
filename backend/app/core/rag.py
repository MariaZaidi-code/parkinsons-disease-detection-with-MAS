"""RAG: index training-subject summaries + knowledge/voice_biomarkers.md.

retrieve_context(query, k) -> [{source_id, text}]. Falls back to TF-IDF if
chromadb/embeddings cannot download.
"""
from __future__ import annotations

import os
from typing import Any

from .config import settings


class RagStore:
    def __init__(self, knowledge_dir: str | None = None) -> None:
        self.knowledge_dir = knowledge_dir or os.environ.get("KNOWLEDGE_DIR", settings.knowledge_dir)
        self._docs: list[dict[str, str]] = []  # {source_id, text}
        self._use_chroma = False
        self._chroma_collection = None
        self._tfidf = None
        self._tfidf_docs: list[str] = []

    def _load_knowledge_file(self, path: str, source_id: str) -> None:
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()
        except Exception:
            return
        if text:
            self._docs.append({"source_id": source_id, "text": text})

    def index_texts(self, texts: list[dict[str, str]]) -> None:
        """texts: list of {source_id, text}"""
        self._docs = list(texts)
        self._tfidf_docs = [d["text"] for d in self._docs]
        self._try_chroma()
        if not self._use_chroma:
            self._build_tfidf()

    def ensure_index(self) -> list[dict[str, str]]:
        """Build the default corpus once: knowledge notes + training summaries.

        Training summaries contain feature means only, never the label, so the
        retrieval context cannot leak a held-out target. Chroma is optional and
        off by default; the deterministic TF-IDF index is used offline.
        """
        if self._docs:
            return self._docs
        docs: list[dict[str, str]] = []
        try:
            names = sorted(os.listdir(self.knowledge_dir))
        except Exception:
            names = []
        for name in names:
            if not name.lower().endswith((".md", ".txt")):
                continue
            path = os.path.join(self.knowledge_dir, name)
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    text = handle.read().strip()
            except Exception:
                continue
            if text:
                docs.append({"source_id": f"knowledge/{name}", "text": text})
        try:
            from ..ml.ml_agent import ml_agent

            ml_agent._ensure_loaded()  # noqa: SLF001
            test_subjects = set(getattr(ml_agent, "test_subjects", set()) or set())
            groups: dict[str, dict[str, list[float]]] = {}
            for record in ml_agent._cases.values():  # noqa: SLF001
                subject = str(record["subject_id"])
                # Held-out test subjects stay out of the retrieval corpus so a
                # query can never pull an evaluation case into the prompt.
                if subject in test_subjects:
                    continue
                bucket = groups.setdefault(subject, {})
                for feature, value in (record.get("llm_features") or {}).items():
                    bucket.setdefault(str(feature), []).append(float(value))
            for subject, features in sorted(groups.items()):
                parts = []
                for feature, values in sorted(features.items()):
                    if values:
                        parts.append(f"{feature} mean {sum(values) / len(values):.4f}")
                if parts:
                    docs.append({
                        "source_id": f"training/{subject}",
                        "text": (
                            f"Training subject {subject} voice-profile summary (no label): "
                            + "; ".join(parts)
                        ),
                    })
        except Exception:
            pass
        if not docs:
            docs.append({
                "source_id": "knowledge/fallback",
                "text": (
                    "Voice biomarkers: jitter, shimmer, NHR, HNR, RPDE, DFA and PPE "
                    "are interpretable Parkinson's screening measures."
                ),
            })
        self.index_texts(docs)
        return self._docs

    def _try_chroma(self) -> None:
        if os.environ.get("RAG_USE_CHROMA", "0") != "1":
            self._use_chroma = False
            self._chroma_collection = None
            return
        try:
            import chromadb  # type: ignore

            client = chromadb.Client()
            name = "voice_biomarkers"
            try:
                col = client.get_collection(name)
            except Exception:
                col = client.create_collection(name)
            for i, d in enumerate(self._docs):
                col.add(documents=[d["text"]], ids=[d["source_id"] + ":" + str(i)])
            self._chroma_collection = col
            self._use_chroma = True
        except Exception:
            self._use_chroma = False
            self._chroma_collection = None

    def _build_tfidf(self) -> None:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore

            if self._tfidf_docs:
                self._tfidf = TfidfVectorizer().fit(self._tfidf_docs)
        except Exception:
            self._tfidf = None

    def retrieve_context(self, query: str, k: int = 3) -> list[dict[str, str]]:
        if not self._docs:
            self.ensure_index()
        if not self._docs:
            return []
        if self._use_chroma and self._chroma_collection is not None:
            try:
                res = self._chroma_collection.query(query_texts=[query], n_results=min(k, len(self._docs)))
                out: list[dict[str, str]] = []
                ids = res.get("ids", [[]])[0] if res.get("ids") else []
                docs = res.get("documents", [[]])[0] if res.get("documents") else []
                for src_id, text in zip(ids, docs):
                    out.append({"source_id": src_id, "text": text})
                return out[:k]
            except Exception:
                pass
        # TF-IDF fallback
        if self._tfidf is not None and self._tfidf_docs:
            try:
                from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

                qv = self._tfidf.transform([query])
                dv = self._tfidf.transform(self._tfidf_docs)
                sims = cosine_similarity(qv, dv)[0]
                order = sims.argsort()[::-1][:k]
                return [{"source_id": self._docs[i]["source_id"], "text": self._docs[i]["text"]} for i in order]
            except Exception:
                pass
        # last resort: first k
        return self._docs[:k]


rag = RagStore()
