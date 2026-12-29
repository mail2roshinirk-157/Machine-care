"""Environment-driven configuration for MachineCare API (no hardcoded secrets)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _parse_origins(raw: str) -> list[str]:
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or ["http://localhost:8501"]


@dataclass(frozen=True)
class Settings:
    api_key: str = field(default_factory=lambda: os.getenv("API_KEY", ""))
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_chat_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
    )
    gemini_thinking_level: str = field(
        default_factory=lambda: os.getenv("GEMINI_THINKING_LEVEL", "MINIMAL").upper()
    )
    gemini_embed_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    )
    embedding_dim: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "768"))
    )
    model_version: str = field(default_factory=lambda: os.getenv("MODEL_VERSION", "v2"))
    model_dir: Path = field(default_factory=lambda: Path(os.getenv("MODEL_DIR", "models")))
    daily_predict_limit: int = field(
        default_factory=lambda: int(os.getenv("DAILY_PREDICT_LIMIT", "300"))
    )
    daily_ask_limit: int = field(
        default_factory=lambda: int(os.getenv("DAILY_ASK_LIMIT", "50"))
    )
    db_connect_timeout_sec: int = field(
        default_factory=lambda: int(os.getenv("DB_CONNECT_TIMEOUT_SEC", "5"))
    )
    db_statement_timeout_ms: int = field(
        default_factory=lambda: int(os.getenv("DB_STATEMENT_TIMEOUT_MS", "5000"))
    )
    gemini_timeout_sec: int = field(
        default_factory=lambda: int(os.getenv("GEMINI_TIMEOUT_SEC", "15"))
    )
    rag_top_k: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "4")))
    rag_similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.45"))
    )
    allowed_origins: list[str] = field(
        default_factory=lambda: _parse_origins(
            os.getenv("ALLOWED_ORIGINS", "http://localhost:8501")
        )
    )
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())


def get_settings() -> Settings:
    """Load fresh Settings from current environment variables."""
    return Settings()
