"""
services/embedding_service.py
──────────────────────────────
Multilingual embedding service using a sentence-transformer model.

Supports Arabic + English + mixed-language input with semantic alignment.
The model `paraphrase-multilingual-MiniLM-L12-v2` maps 50+ languages into
a shared vector space — Arabic and English queries will naturally align with
recipe embeddings regardless of the original language.

Usage:
    service = EmbeddingService()
    vector = service.embed("كيف أصنع البيتزا")          # Arabic
    vectors = service.embed_batch(["pizza", "بيتزا"])  # batch
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Union

import numpy as np
from sentence_transformers import SentenceTransformer

from src.app.core.config import get_settings
from src.app.core.logging import logger


class EmbeddingService:
    """Wraps a multilingual sentence-transformer for single and batch encoding."""

    def __init__(self) -> None:
        settings = get_settings()
        self._model_name = settings.embedding_model
        self._dim = settings.embedding_dim
        self._model: SentenceTransformer | None = None

    # ── Lifecycle ────────────────────────────────────────────────

    def load(self) -> None:
        """Load the model into memory (called once at startup)."""
        logger.info(f"Loading embedding model: {self._model_name}")
        self._model = SentenceTransformer(self._model_name)
        logger.info("Embedding model loaded ✓")

    def _assert_loaded(self) -> None:
        if self._model is None:
            raise RuntimeError("EmbeddingService not initialised — call load() first.")

    # ── Public API ───────────────────────────────────────────────

    def embed(self, text: str) -> np.ndarray:
        """
        Encode a single text string into a normalised float32 vector.

        Args:
            text: Input text (Arabic, English, or mixed).

        Returns:
            1-D numpy array of shape (embedding_dim,).
        """
        self._assert_loaded()
        text = self._preprocess(text)
        vector: np.ndarray = self._model.encode(  # type: ignore[union-attr]
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.astype(np.float32)

    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 64,
    ) -> np.ndarray:
        """
        Encode a list of texts efficiently in batches.

        Args:
            texts:      List of input strings.
            batch_size: Number of texts per encoding batch.

        Returns:
            2-D numpy array of shape (len(texts), embedding_dim).
        """
        self._assert_loaded()
        texts = [self._preprocess(t) for t in texts]
        vectors: np.ndarray = self._model.encode(  # type: ignore[union-attr]
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
        )
        return vectors.astype(np.float32)

    @property
    def dim(self) -> int:
        """Return embedding dimension."""
        return self._dim

    # ── Private helpers ──────────────────────────────────────────

    @staticmethod
    def _preprocess(text: str) -> str:
        """
        Lightweight text normalisation before encoding.
        Strips excessive whitespace; preserves Arabic script.
        """
        return " ".join(text.strip().split())


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return singleton EmbeddingService (loads model on first call)."""
    service = EmbeddingService()
    service.load()
    return service
