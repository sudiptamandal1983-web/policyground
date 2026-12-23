"""Version- and access-aware hybrid retrieval with reciprocal rank fusion and conflict detection."""

from __future__ import annotations

from datetime import date

from policyground.index.local import LocalHybridIndex, tokenize
from policyground.models import Authority, Chunk, RetrievedChunk

ACCESS_ORDER = ["public", "internal", "restricted"]


def allowed_access(user_access: str) -> list[str]:
    return ACCESS_ORDER[: ACCESS_ORDER.index(user_access) + 1]


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


class Retriever:
    """mode: 'hybrid' (default), 'bm25' or 'dense'. use_as_of=False exists only as an
    experiment baseline to measure what version filtering buys."""

    def __init__(self, index: LocalHybridIndex, mode: str = "hybrid", use_as_of: bool = True):
        self.index, self.mode, self.use_as_of = index, mode, use_as_of

    def retrieve(self, query: str, as_of: date, user_access: str = "internal",
                 k: int = 8) -> list[RetrievedChunk]:
        levels = set(allowed_access(user_access))

        def keep(c: Chunk) -> bool:
            return c.meta.access_level in levels and (not self.use_as_of or c.meta.in_force(as_of))

        hits = self.index.search(query, keep, k=max(20, k))
        rankings = []
        if self.mode in ("hybrid", "bm25"):
            rankings.append([i for i, s in hits["bm25"] if s > 0])
        if self.mode in ("hybrid", "dense"):
            rankings.append([i for i, _ in hits["dense"]])
        fused = rrf(rankings)
        if not fused:
            return []
        dense = dict(hits["dense"])
        order = sorted(fused, key=fused.get, reverse=True)[:k]
        # Confidence = dense similarity of each hit (calibrated against the abstention threshold).
        return [RetrievedChunk(chunk=self.index.chunks[i], score=max(0.0, dense.get(i, 0.0)),
                               rank=r + 1) for r, i in enumerate(order)]


def detect_conflicts(hits: list[RetrievedChunk], top_n: int = 5) -> list[str]:
    """Flag when sources at different authority levels cover the same section topic."""
    notes: list[str] = []
    top = hits[:top_n]
    for i, a in enumerate(top):
        for b in top[i + 1 :]:
            ma, mb = a.chunk.meta, b.chunk.meta
            if ma.family_id == mb.family_id or ma.authority == mb.authority:
                continue
            shared = set(tokenize(a.chunk.section)) & set(tokenize(b.chunk.section))
            if len(shared) >= 1 and not shared <= {"and", "of", "the", "for"}:
                hi, lo = (ma, mb) if ma.authority < mb.authority else (mb, ma)
                note = (f"'{hi.title}' ({Authority(hi.authority).name}) and '{lo.title}' "
                        f"({Authority(lo.authority).name}) both address "
                        f"'{a.chunk.section}'; the {Authority(hi.authority).name} source "
                        f"takes precedence.")
                if note not in notes:
                    notes.append(note)
    return notes
