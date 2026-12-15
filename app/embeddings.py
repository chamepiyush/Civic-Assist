"""Sentence Transformers embedding service with L2 normalization for FAISS."""

from __future__ import annotations

import hashlib
import logging
import re
from threading import Lock
from typing import Protocol

import numpy as np

from app.config import EMBEDDING_MODEL_NAME

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    dimension: int

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return float32 L2-normalized vectors of shape (len(texts), dimension)."""


class HashingFallbackEmbedder:
    """Deterministic lightweight fallback embedder used only if SentenceTransformer cannot load."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            for token in tokens:
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "big") % self.dimension
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                matrix[row_idx, bucket] += sign
            norm = float(np.linalg.norm(matrix[row_idx]))
            if norm > 0:
                matrix[row_idx] /= norm
        return matrix


class SentenceTransformerEmbedder:
    """Wrapper around sentence-transformers producing normalized float32 vectors."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self._lock = Lock()
        self._model = None
        self._fallback: HashingFallbackEmbedder | None = None
        self.dimension = 384

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._fallback is not None:
            return
        with self._lock:
            if self._model is not None or self._fallback is not None:
                return
            try:
                from sentence_transformers import SentenceTransformer

                try:
                    self._model = SentenceTransformer(
                        self.model_name, local_files_only=True
                    )
                except Exception:
                    self._model = SentenceTransformer(self.model_name)
                get_dim = getattr(
                    self._model, "get_embedding_dimension", None
                ) or getattr(self._model, "get_sentence_embedding_dimension", None)
                dim = get_dim() if callable(get_dim) else None
                if dim:
                    self.dimension = int(dim)
            except Exception as exc:
                logger.warning(
                    "Falling back to HashingFallbackEmbedder because SentenceTransformer('%s') failed: %s",
                    self.model_name,
                    exc,
                )
                self._fallback = HashingFallbackEmbedder(dimension=self.dimension)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a list of strings into normalized float32 numpy vectors."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)

        self._ensure_loaded()
        if self._fallback is not None:
            return self._fallback.encode(texts)

        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)
