"""Golden-set schema and loader."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["factual", "version", "multi_hop", "conflict", "unanswerable",
                   "adversarial", "access", "cross_version"]
# cross_version: questions that compare an old and a new version of the same rule. Strict
# as-of filtering can only see the version in force, so these measure a known limitation.


class GoldenItem(BaseModel):
    id: str
    question: str
    as_of: date
    answerable: bool
    category: Category
    language: str = "en"
    user_access: str = "internal"
    gold_refs: list[str] = Field(default_factory=list)
    expected_versions: list[str] = Field(default_factory=list)
    must_include: list[str] = Field(default_factory=list)   # short strings checked offline
    rubric: list[str] = Field(default_factory=list)         # points a full answer covers (for the LLM judge)
    difficulty: str | None = None                           # basic | intermediate | advanced
    segment: str | None = None                              # consumer | sme | enterprise | governance


def load_golden(path: Path) -> list[GoldenItem]:
    items = [GoldenItem(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in golden set")
    for it in items:
        if it.answerable and not it.gold_refs:
            raise ValueError(f"{it.id}: answerable items need gold_refs")
    return items


def fingerprint(path: Path) -> str:
    """Short hash recorded with every run, so results are tied to an exact golden-set version."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
