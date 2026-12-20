"""Embedding backends behind one callable: text -> vector.

`hashing` counts character trigrams. It measures spelling overlap, not meaning, and is
for unit tests and machines without PyTorch. `semantic` is the real backend.
"""

from __future__ import annotations

import hashlib
from typing import Any, Protocol

import numpy as np


class EmbeddingFn(Protocol):
    def __call__(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    """Deterministic bag of character trigrams. No download, no meaning."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def __call__(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        normalized = "".join(c.lower() if c.isalnum() else " " for c in text)
        for i in range(len(normalized) - 2):
            trigram = normalized[i : i + 3]
            idx = int.from_bytes(hashlib.md5(trigram.encode()).digest()[:4], "big") % self.dim
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


def load_embedder(config: dict[str, Any]) -> EmbeddingFn:
    """Build the embedder named in the config's `embeddings:` block."""
    backend = config.get("backend", "hashing")
    if backend == "hashing":
        return HashingEmbedder(dim=int(config.get("dim", 256)))
    if backend == "semantic":
        from core.models import SemanticEmbedder

        return SemanticEmbedder(str(config.get("model", "BAAI/bge-small-en-v1.5")))
    raise ValueError(f"unknown embeddings backend {backend!r} (hashing | semantic)")
