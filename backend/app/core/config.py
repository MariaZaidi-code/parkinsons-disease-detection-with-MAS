"""Configuration for parkinsons-mas. Reads .env via python-dotenv if available."""
from __future__ import annotations

import os
from functools import lru_cache
from pydantic import BaseModel, Field, ConfigDict


class Settings(BaseModel):
    # LLM
    llm_base_url: str = Field(default="http://localhost:11434/v1", alias="LLM_BASE_URL")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")
    llm_model: str = Field(default="llama3", alias="LLM_MODEL")
    llm_mode: str = Field(default="mock", alias="LLM_MODE")  # mock | real
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=512, alias="LLM_MAX_TOKENS")
    llm_cache_dir: str = Field(default=".llm_cache", alias="LLM_CACHE_DIR")

    # Provider chain: e.g. "gemini,groq,mock". "mock" is always the final safety net.
    llm_provider_chain: str = Field(default="gemini,groq,mock", alias="LLM_PROVIDER_CHAIN")

    # Groq provider (OpenAI-compatible)
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1", alias="GROQ_BASE_URL")
    groq_model: str = Field(default="llama-3.3-70b-versatile", alias="GROQ_MODEL")

    # In-memory response cache (on|off). Never caches mock/fallback as real.
    llm_cache: str = Field(default="on", alias="LLM_CACHE")

    # Circuit breaker cooldown seconds after 429/repeated failures.
    llm_cooldown_seconds: float = Field(default=60.0, alias="LLM_COOLDOWN_SECONDS")

    # Data / ML
    data_dir: str = Field(default="data", alias="DATA_DIR")
    models_dir: str = Field(default="models", alias="MODELS_DIR")
    results_dir: str = Field(default="results", alias="RESULTS_DIR")
    logs_dir: str = Field(default="logs", alias="LOGS_DIR")
    memory_dir: str = Field(default="memory", alias="MEMORY_DIR")
    reports_dir: str = Field(default="reports", alias="REPORTS_DIR")
    knowledge_dir: str = Field(default="knowledge", alias="KNOWLEDGE_DIR")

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
    try:
        return Settings(**kwargs)  # type: ignore[arg-type]
    except Exception:
        # Fall back to defaults rather than crash on a malformed value;
        # a bad env var should not take the whole app down.
        return Settings()  # type: ignore[arg-type]


def reset_settings() -> None:
    get_settings.cache_clear()  # type: ignore[attr-defined]


settings = get_settings()
