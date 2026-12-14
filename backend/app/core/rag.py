"""RAG over the knowledge notes in ``knowledge/``.

Corpus: every ``*.md``/``*.txt`` file in the knowledge directory, split into
heading-aware chunks (~900 chars). Training-subject feature-mean dumps are
deliberately NOT part of the Q&A corpus: they contain no explanatory text,
they outnumbered the knowledge notes ~176:1, and they crowded the actual
answer-bearing passages out of the top-k.

``retrieve_context(query, k)`` -> ``[{source_id, text}]`` ranked by TF-IDF
cosine similarity. Chunks scoring below ``rag_min_similarity``
(``RAG_MIN_SIMILARITY``, default 0.05) are treated as "no relevant passage"
and excluded, so unrelated questions return ``[]`` instead of random docs.
Chroma/embeddings remain opt-in (``RAG_USE_CHROMA=1``).

All filesystem paths are resolved through ``config.resolve_dir`` (anchored
to the repo layout), so retrieval works identically from any launch CWD.
"""
from __future__ import annotations

import os
import re

from .config import resolve_dir, settings

CHUNK_MAX_CHARS = 900
_HEADING_RE = re.compile(r"^#{1,6}\s+.*$", re.M)


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _hard_split(paragraph: str, max_chars: int) -> list[str]:
    pieces: list[str] = []
    rest = paragraph.strip()
    while len(rest) > max_chars:
        cut = rest.rfind(" ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        pieces.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        pieces.append(rest)
    return pieces


def _balanced_split(text: str, cap: int) -> list[str]:
    """Split a long paragraph into roughly equal pieces (no sliver tail
    chunk that TF-IDF cosine would over-rank purely for being short)."""
    if len(text) <= cap:
        return [text]
    import math

    n = math.ceil(len(text) / cap)
    target = math.ceil(len(text) / n)
    return _hard_split(text, target)


def chunk_markdown(text: str, max_chars: int = CHUNK_MAX_CHARS) -> list[str]:
    """Split markdown into chunks that never mix two headings.

    The first chunk of a section carries its heading (self-describing and
    findable by heading keywords); following paragraphs are packed until
    ``max_chars``. Long paragraphs are split into balanced pieces sized to
    fit alongside the heading, so a heading is never flushed on its own
    and no tiny tail chunk is left for TF-IDF length bias to over-rank.
    Continuation chunks do not repeat the heading (repeating it made
    short tail pieces outrank the substantive first chunk).
    """
    chunks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            joined = "\n\n".join(current).strip()
            if joined:
                chunks.append(joined)
            current.clear()

    def cur_len() -> int:
        return len("\n\n".join(current)) if current else 0

    text = text.strip()
    matches = list(_HEADING_RE.finditer(text))
    starts = sorted({0} | {m.start() for m in matches if m.start() > 0})
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(text)
        section = text[start:end].strip()
        if not section:
            continue
        flush()
        heading_match = _HEADING_RE.match(section)
        heading = heading_match.group(0).strip() if heading_match else ""
        body = section[heading_match.end():].strip() if heading_match else section
        body_cap = max_chars - (len(heading) + 2 if heading else 0)
        body_cap = max(body_cap, 200)
        units: list[str] = []
        for paragraph in _split_paragraphs(body):
            units.extend(_balanced_split(paragraph, body_cap))
        if not units:
            # Heading with no body (e.g. a file title): a heading-only
            # chunk is a tiny doc TF-IDF would over-rank for its keywords.
            continue
        if heading:
            current.append(heading)
        for unit in units:
            if current and cur_len() + 2 + len(unit) > max_chars:
                flush()
            current.append(unit)
        flush()
    flush()
    return [c for c in chunks if c.strip()]


class RagStore:
    def __init__(self, knowledge_dir: str | None = None) -> None:
        self.knowledge_dir = resolve_dir(
            "knowledge_dir",
            knowledge_dir or os.environ.get("KNOWLEDGE_DIR", settings.knowledge_dir),
        )
        try:
            self.min_similarity = float(
                os.environ.get("RAG_MIN_SIMILARITY", settings.rag_min_similarity)
            )
        except (TypeError, ValueError):
            self.min_similarity = 0.05
        self._docs: list[dict[str, str]] = []  # chunked {source_id, text}
        self._indexed = False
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
            for i, chunk in enumerate(chunk_markdown(text)):
                self._docs.append({"source_id": f"{source_id}#{i + 1}", "text": chunk})

    def index_texts(self, texts: list[dict[str, str]]) -> None:
        """texts: list of {source_id, text}; each text is chunked."""
        self._docs = []
        for doc in texts:
            text = (doc.get("text") or "").strip()
            if not text:
                continue
            source_id = doc.get("source_id", "knowledge")
            chunks = chunk_markdown(text)
            if len(chunks) == 1:
                self._docs.append({"source_id": source_id, "text": chunks[0]})
            else:
                for i, chunk in enumerate(chunks):
                    self._docs.append({"source_id": f"{source_id}#{i + 1}", "text": chunk})
        self._tfidf_docs = [d["text"] for d in self._docs]
        self._indexed = True
        self._try_chroma()
        if not self._use_chroma:
            self._build_tfidf()

    def ensure_index(self) -> list[dict[str, str]]:
        """Build the corpus once: chunked knowledge notes (``knowledge/*.md``).

        Paths come from ``resolve_dir`` so this works from any CWD.
        Training-subject summaries are excluded on purpose (see module
        docstring) — they carried no answer text and swamped retrieval.
        """
        if self._indexed:
            return self._docs
        raw_docs: list[dict[str, str]] = []
        try:
            names = sorted(os.listdir(self.knowledge_dir))
        except Exception:
            names = []
        for name in names:
            if not name.lower().endswith((".md", ".txt")):
                continue
            path = os.path.join(self.knowledge_dir, name)
            if not os.path.isfile(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    text = handle.read().strip()
            except Exception:
                continue
            if text:
                raw_docs.append({"source_id": f"knowledge/{name}", "text": text})
        self.index_texts(raw_docs)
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
                self._tfidf = TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ).fit(self._tfidf_docs)
            else:
                self._tfidf = None
        except Exception:
            self._tfidf = None

    def retrieve_context(self, query: str, k: int = 3) -> list[dict[str, str]]:
        query = (query or "").strip()
        if not query:
            return []
        if not self._indexed:
            self.ensure_index()
        if not self._docs:
            return []
        k = max(1, int(k))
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
        # TF-IDF path: relevance-filtered, never an arbitrary first-k.
        if self._tfidf is not None and self._tfidf_docs:
            try:
                from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

                qv = self._tfidf.transform([query])
                dv = self._tfidf.transform(self._tfidf_docs)
                sims = cosine_similarity(qv, dv)[0]
                order = sims.argsort()[::-1]
                return [
                    {"source_id": self._docs[i]["source_id"], "text": self._docs[i]["text"]}
                    for i in order
                    if sims[i] >= self.min_similarity
                ][:k]
            except Exception:
                pass
        return []


rag = RagStore()
