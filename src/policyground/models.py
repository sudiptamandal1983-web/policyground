"""Core data types shared by ingestion, retrieval, answering and evaluation."""

from __future__ import annotations

from datetime import date
from enum import IntEnum

from pydantic import BaseModel, Field


class Authority(IntEnum):
    """Source precedence: lower number wins when sources conflict."""

    EU_REGULATION = 1
    NATIONAL_GUIDANCE = 2
    INTERNAL_POLICY = 3


class DocumentMeta(BaseModel):
    doc_id: str                      # unique per version, e.g. "nw-credit-policy@v2"
    family_id: str                   # same across versions, e.g. "nw-credit-policy"
    title: str
    version: str
    effective_from: date
    effective_to: date | None = None  # None = still in force
    authority: Authority
    jurisdiction: str = "EU"
    language: str = "en"
    access_level: str = "internal"   # public | internal | restricted
    synthetic: bool = False
    source_url: str | None = None

    def in_force(self, on: date) -> bool:
        return self.effective_from <= on and (self.effective_to is None or on <= self.effective_to)


class Chunk(BaseModel):
    chunk_id: str                    # "<doc_id>#<section-slug>[-n]"
    text: str
    section: str
    meta: DocumentMeta
    normative: bool = True           # False for explanatory text: recitals, background, consultation feedback

    @property
    def ref(self) -> str:
        """Golden-set reference: doc_id#section-slug (without split suffix)."""
        return self.chunk_id.split("~")[0]


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float                     # fused score, normalised to [0, 1]
    rank: int


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    version: str
    effective_from: date
    effective_to: date | None
    section: str


class Answer(BaseModel):
    question: str
    as_of: date
    text: str
    abstained: bool
    abstain_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    redactions: int = 0
    latency_ms: float = 0.0
