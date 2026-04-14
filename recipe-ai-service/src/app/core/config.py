"""
core/config.py
──────────────
Centralized configuration management using pydantic-settings.
All values are loaded from environment variables / .env file.
"""

from functools import lru_cache
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings loaded from environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── Gemini ──────────────────────────────────────────────────
    gemini_api_key: str = Field(..., description="Google Gemini API key")
    gemini_model: str = Field("gemini-1.5-flash", description="Gemini model name")

    # ── Embeddings ──────────────────────────────────────────────
    embedding_model: str = Field(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        description="HuggingFace multilingual sentence-transformer model",
    )
    embedding_dim: int = Field(384, description="Embedding vector dimension")

    # ── FAISS ───────────────────────────────────────────────────
    faiss_index_path: str = Field("data/faiss_index.bin")
    recipe_data_path: str = Field("data/recipes.json")

    # ── Intent Classifier ───────────────────────────────────────
    intent_model_path: str = Field("data/intent_classifier.pkl")
    intent_vectorizer_path: str = Field("data/intent_vectorizer.pkl")

    # ── API ─────────────────────────────────────────────────────
    api_host: str = Field("0.0.0.0")
    api_port: int = Field(8000)
    api_prefix: str = Field("/ai-service")
    cors_origins: List[str] = Field(default=["*"])

    # ── Search ──────────────────────────────────────────────────
    top_k_results: int = Field(10)
    similarity_threshold: float = Field(0.3)

    # ── Logging ─────────────────────────────────────────────────
    log_level: str = Field("INFO")


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings singleton."""
    return Settings()
