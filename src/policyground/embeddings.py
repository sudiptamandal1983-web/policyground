"""Embedding clients: Azure OpenAI for real runs, a deterministic hashing embedder for offline/CI."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

from policyground.config import Settings
from policyground.resilience import with_retry

TOKEN = re.compile(r"[a-z0-9äöüßéèàç]+")


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Deterministic bag-of-words + character-trigram hashing. Not semantic; good enough to
    exercise the pipeline and keep CI reproducible."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        words = TOKEN.findall(text.lower())
        grams = [w[i : i + 3] for w in words if len(w) > 3 for i in range(len(w) - 2)]
        return words + grams

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for f in self._features(text):
                h = int(hashlib.md5(f.encode()).hexdigest(), 16)
                out[row, h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class AzureEmbedder:
    def __init__(self, settings: Settings, batch_size: int = 64):
        from policyground.llm import azure_client

        self.client = azure_client(settings)
        self.deployment = settings.embedding_deployment
        self.batch_size = batch_size
        self.dim = 1536

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = with_retry(lambda b=batch: self.client.embeddings.create(model=self.deployment, input=b))
            vectors.extend(d.embedding for d in resp.data)
        arr = np.asarray(vectors, dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def get_embedder(settings: Settings) -> Embedder:
    return AzureEmbedder(settings) if settings.mode == "azure" else HashingEmbedder()
