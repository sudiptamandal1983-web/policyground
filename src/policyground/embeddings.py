"""Embedding clients: Azure OpenAI for real runs, a deterministic hashing embedder for offline/CI."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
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


class EmbeddingCache:
    """On-disk cache keyed by (deployment, sha256(text)). The corpus only changes when the
    documents or chunking change, so re-embedding it on every eval run wastes quota and time."""

    def __init__(self, root: Path, deployment: str):
        self.dir = root / deployment
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, text: str) -> Path:
        return self.dir / f"{hashlib.sha256(text.encode()).hexdigest()}.npy"

    def get(self, text: str) -> np.ndarray | None:
        p = self._path(text)
        return np.load(p) if p.exists() else None

    def put(self, text: str, vec: np.ndarray) -> None:
        np.save(self._path(text), vec.astype(np.float32))


class AzureEmbedder:
    def __init__(self, settings: Settings, batch_size: int = 64, cache: EmbeddingCache | None = None):
        from policyground.llm import azure_client

        self.client = azure_client(settings)
        self.deployment = settings.embedding_deployment
        self.batch_size = batch_size
        self.dim = 1536
        self.cache = cache

    def _call(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = with_retry(lambda b=batch: self.client.embeddings.create(model=self.deployment, input=b))
            vectors.extend(d.embedding for d in resp.data)
        return vectors

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.cache is None:
            arr = np.asarray(self._call(texts), dtype=np.float32)
        else:
            found = {i: v for i, t in enumerate(texts) if (v := self.cache.get(t)) is not None}
            missing = [i for i in range(len(texts)) if i not in found]
            if missing:
                for i, v in zip(missing, self._call([texts[i] for i in missing]), strict=True):
                    found[i] = np.asarray(v, dtype=np.float32)
                    self.cache.put(texts[i], found[i])
            arr = np.stack([found[i] for i in range(len(texts))])
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def get_embedder(settings: Settings) -> Embedder:
    if settings.mode != "azure":
        return HashingEmbedder()
    cache = EmbeddingCache(settings.cache_dir, settings.embedding_deployment) if settings.cache_dir else None
    return AzureEmbedder(settings, cache=cache)
