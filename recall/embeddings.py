"""Local text embeddings using fastembed.

Embeddings turn text into a vector of numbers that captures *meaning*, so two
passages about the same idea sit close together even if they share no words.
This is what powers semantic search.

We use fastembed because it runs entirely on your machine (no API key, no data
leaves the device) and is lightweight (ONNX runtime, not the multi-gigabyte
PyTorch stack).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Make HTTPS use the operating system's trust store. On corporate networks that
# inspect TLS traffic (presenting their own certificate), Python's bundled CA
# list rejects the connection; the OS store trusts the corporate certificate.
# Best-effort and harmless on normal networks.
try:
    import truststore

    truststore.inject_into_ssl()
except Exception as exc:  # pragma: no cover - depends on environment
    logger.debug("truststore unavailable, using default CA bundle: %s", exc)

# Cosmetic: silence a Windows-only symlink warning from huggingface_hub.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# A small, fast, well-regarded English embedding model. Downloaded once on first
# use and cached locally afterwards.
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

# Stable on-disk cache for the model, so it is downloaded only once (and not
# into the system temp folder, which can be cleared).
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "fastembed"


class Embedder:
    """Wraps a local embedding model and returns normalised vectors."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: str | Path | None = None,
    ) -> None:
        # Imported lazily so the rest of the app still works if fastembed is not
        # installed (the store then falls back to keyword search).
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(
            model_name=model_name,
            cache_dir=str(cache_dir or DEFAULT_CACHE_DIR),
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts into a 2D array (one normalised row each)."""
        vectors = list(self._model.embed(texts))
        matrix = np.asarray(vectors, dtype=np.float32)
        return self._normalize(matrix)

    def embed_one(self, text: str) -> np.ndarray:
        """Embed a single text into one normalised vector."""
        return self.embed([text])[0]

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        """Scale each row to length 1 so dot product == cosine similarity."""
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # avoid divide-by-zero for empty text
        return matrix / norms
