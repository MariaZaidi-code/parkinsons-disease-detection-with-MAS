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

    # Data / ML
    data_dir: str = Field(default="data", alias="DATA_DIR")
    models_dir: str = Field(default="models", alias="MODELS_DIR")
    results_dir: str = Field(default="results", alias="RESULTS_DIR")
    logs_dir: str = Field(default="logs", alias="LOGS_DIR")
    memory_dir: str = Field(default="memory", alias="MEMORY_DIR")
    reports_dir: str = Field(default="reports", alias="REPORTS_DIR")
    knowledge_dir: str = Field(default="knowledge", alias="KNOWLEDGE_DIR")

    # UCI
    uci_parkinsons_id: int = Field(default=470, alias="UCI_PARKINSONS_ID")
    uci_secondary_id: int = Field(default=174, alias="UCI_SECONDARY_ID")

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
    return Settings()  # type: ignore[arg-type]


def reset_settings() -> None:
    get_settings.cache_clear()  # type: ignore[attr-defined]


settings = get_settings()
