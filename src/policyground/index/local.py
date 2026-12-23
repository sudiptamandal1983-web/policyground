"""In-memory hybrid index (BM25 + dense vectors). Used offline, in tests and in CI."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable

import numpy as np

from policyground.embeddings import Embedder
from policyground.models import Chunk

TOKEN = re.compile(r"[a-z0-9äöüßéèàç%€]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf), dtype=np.float32)
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in query:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            out[i] = s
        return out


class LocalHybridIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None
        self.bm25: BM25 | None = None

    def build(self, chunks: list[Chunk]) -> LocalHybridIndex:
        self.chunks = chunks
        self.vectors = self.embedder.embed([c.text for c in chunks])
        self.bm25 = BM25([tokenize(c.text) for c in chunks])
        return self

    def search(self, query: str, keep: Callable[[Chunk], bool], k: int = 20
               ) -> dict[str, list[tuple[int, float]]]:
        """Return top-k (chunk_index, score) per method, only over chunks where keep(chunk)."""
        mask = np.array([keep(c) for c in self.chunks], dtype=bool)
        if not mask.any():
            return {"bm25": [], "dense": []}
        bm = self.bm25.scores(tokenize(query))
        dense = self.vectors @ self.embedder.embed([query])[0]
        results = {}
        for name, s in (("bm25", bm), ("dense", dense)):
            s = np.where(mask, s, -np.inf)
            order = np.argsort(-s)[:k]
            results[name] = [(int(i), float(s[i])) for i in order if np.isfinite(s[i])]
        return results
