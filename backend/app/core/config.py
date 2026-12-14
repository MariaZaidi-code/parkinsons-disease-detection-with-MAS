"""Configuration for parkinsons-mas. Reads .env via python-dotenv if available."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field, ConfigDict

# Anchor every data/knowledge path to the repository layout, never to the
# process working directory. The documented launch (`cd backend && uvicorn`)
# previously broke KNOWLEDGE_DIR=knowledge because knowledge/ lives at the
# repo root while data/ and models/ live under backend/.
REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = Path(__file__).resolve().parents[2]

_DIR_BASES: dict[str, Path] = {
    "data_dir": BACKEND_DIR,
    "models_dir": BACKEND_DIR,
    "results_dir": BACKEND_DIR,
    "knowledge_dir": REPO_ROOT,
    "logs_dir": REPO_ROOT,
    "memory_dir": REPO_ROOT,
    "reports_dir": REPO_ROOT,
    "llm_cache_dir": REPO_ROOT,
}


def resolve_dir(field_name: str, raw: str | os.PathLike[str] | None) -> str:
    """Resolve a directory setting to an absolute path.

    Absolute values pass through; relative values are anchored to the base
    directory for that field (backend/ for data/models/results, repo root
    for knowledge/logs/memory/reports), so behaviour is identical no matter
    which directory the server happens to be launched from.
    """
    if raw is None or str(raw) == "":
        raw = ""
    path = Path(raw).expanduser()
    if path.is_absolute():
        return str(path)
    base = _DIR_BASES.get(field_name, REPO_ROOT)
    return str((base / path) if str(path) else base)


class Settings(BaseModel):
    # LLM
    llm_base_url: str = Field(default="http://localhost:11434/v1", alias="LLM_BASE_URL")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_model: str = Field(default="llama3", alias="LLM_MODEL")
    # mock | real. Mock stays the offline default for the reasoning
    # pipeline (deterministic, no key); /api/ask answers in mock mode with
    # grounded excerpts from retrieval instead of a generated reply.
    llm_mode: str = Field(default="mock", alias="LLM_MODE")
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=512, alias="LLM_MAX_TOKENS")
    llm_cache_dir: str = Field(default=str(REPO_ROOT / ".llm_cache"), alias="LLM_CACHE_DIR")

    # Data / ML (absolute defaults anchored to the repo layout; relative
    # env overrides such as DATA_DIR=data are re-anchored by resolve_dir)
    data_dir: str = Field(default=str(BACKEND_DIR / "data"), alias="DATA_DIR")
    models_dir: str = Field(default=str(BACKEND_DIR / "models"), alias="MODELS_DIR")
    results_dir: str = Field(default=str(BACKEND_DIR / "results"), alias="RESULTS_DIR")
    logs_dir: str = Field(default=str(REPO_ROOT / "logs"), alias="LOGS_DIR")
    memory_dir: str = Field(default=str(REPO_ROOT / "memory"), alias="MEMORY_DIR")
    reports_dir: str = Field(default=str(REPO_ROOT / "reports"), alias="REPORTS_DIR")
    knowledge_dir: str = Field(default=str(REPO_ROOT / "knowledge"), alias="KNOWLEDGE_DIR")

    # RAG retrieval: chunks scoring below this TF-IDF cosine similarity are
    # treated as "no relevant passage" instead of being stuffed into context.
    rag_min_similarity: float = Field(default=0.05, alias="RAG_MIN_SIMILARITY")

    # UCI datasets
    # DATASET selects the active source: "470" (primary, Sakar et al. 2018)
    # or "174" (Little et al. 2007, offline fallback). One-line switch.
    dataset: str = Field(default="470", alias="DATASET")
    uci_parkinsons_id: int = Field(default=470, alias="UCI_PARKINSONS_ID")
    uci_secondary_id: int = Field(default=174, alias="UCI_SECONDARY_ID")

    # LLM transport
    llm_timeout_s: float = Field(default=60.0, alias="LLM_TIMEOUT_S")
    llm_max_retries: int = Field(default=3, alias="LLM_MAX_RETRIES")
    llm_json_mode: bool = Field(default=False, alias="LLM_JSON_MODE")

    # ML thresholds
    default_threshold: float = Field(default=0.5, alias="DEFAULT_THRESHOLD")
    abstain_margin: float = Field(default=0.05, alias="ABSTAIN_MARGIN")
    correlation_drop: float = Field(default=0.95, alias="CORRELATION_DROP")

    # App
    app_name: str = Field(default="parkinsons-mas", alias="APP_NAME")
    debug: bool = Field(default=False, alias="DEBUG")

    model_config = ConfigDict(populate_by_name=True, extra="ignore")


@lru_cache
def get_settings() -> Settings:
    try:  # pragma: no cover - optional dependency
        from dotenv import load_dotenv  # type: ignore

        # Prefer the repo-root .env regardless of the launch directory.
        root_env = REPO_ROOT / ".env"
        if root_env.exists():
            load_dotenv(root_env, override=False)
        else:
            load_dotenv(override=False)
    except Exception:
        pass
    # A plain pydantic BaseModel does NOT read os.environ by itself: bind
    # every field alias that is present in the environment explicitly.
    # Without this, LLM_MODE=real (etc.) would silently stay at the default.
    import os

    kwargs: dict[str, object] = {}
    for name, field in Settings.model_fields.items():
        alias = field.alias or name
        if alias in os.environ:
            kwargs[name] = os.environ[alias]
    # Groq is the recommended hosted provider: if a GROQ_API_KEY is present
    # in the environment (or .env) and nothing more specific was configured,
    # use Groq in real mode. Explicit LLM_* settings always win. Tests set
    # LLM_MODE=mock explicitly, so they stay offline and deterministic.
    groq_key = os.environ.get("GROQ_API_KEY", "")
    if groq_key:
        kwargs.setdefault("llm_api_key", groq_key)
        kwargs.setdefault("llm_base_url", "https://api.groq.com/openai/v1")
        kwargs.setdefault("llm_model", "llama-3.3-70b-versatile")
        kwargs.setdefault("llm_mode", "real")
    try:
        resolved = Settings(**kwargs)  # type: ignore[arg-type]
    except Exception:
        # Fall back to defaults rather than crash on a malformed value;
        # a bad env var should not take the whole app down.
        resolved = Settings()
    # Anchor any relative directory overrides (KNOWLEDGE_DIR=knowledge,
    # DATA_DIR=data, ...) to the repo layout so the launch CWD cannot
    # silently change which corpus/data files are loaded.
    for field_name in _DIR_BASES:
        setattr(resolved, field_name, resolve_dir(field_name, getattr(resolved, field_name)))
    return resolved


def reset_settings() -> None:
    get_settings.cache_clear()  # type: ignore[attr-defined]


settings = get_settings()
