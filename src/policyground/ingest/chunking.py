"""Chunking strategies. Section-aware is the default; fixed-size exists as an experiment baseline."""

from __future__ import annotations

import re

from policyground.ingest.parse import RawDocument
from policyground.models import Chunk

HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*$", re.MULTILINE)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _split_long(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max_words - overlap
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), step)
            if words[i : i + max_words]]


def section_chunks(doc: RawDocument, max_words: int = 220, overlap: int = 30) -> list[Chunk]:
    """One chunk per heading section; long sections are split with overlap.

    Chunk ids: '<doc_id>#<section-slug>' or '<doc_id>#<section-slug>~<n>' for splits,
    so golden-set references ('doc_id#section-slug') stay stable when splitting changes.
    """
    matches = list(HEADING.finditer(doc.text))
    sections: list[tuple[str, str]] = []
    if not matches:
        sections.append(("document", doc.text))
    else:
        if matches[0].start() > 0 and doc.text[: matches[0].start()].strip():
            sections.append(("preamble", doc.text[: matches[0].start()]))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(doc.text)
            body = doc.text[m.end() : end].strip()
            if body:
                sections.append((m.group(2), body))

    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for title, body in sections:
        slug = slugify(title)
        seen[slug] = seen.get(slug, 0) + 1
        if seen[slug] > 1:
            slug = f"{slug}-{seen[slug]}"
        normative = not any(re.fullmatch(p, slug) for p in doc.explanatory)
        parts = _split_long(body, max_words, overlap)
        for n, part in enumerate(parts):
            cid = f"{doc.meta.doc_id}#{slug}" + (f"~{n}" if len(parts) > 1 else "")
            chunks.append(Chunk(chunk_id=cid, text=f"{title}\n{part}", section=title, meta=doc.meta,
                                normative=normative))
    return chunks


def fixed_chunks(doc: RawDocument, size: int = 120, overlap: int = 20) -> list[Chunk]:
    """Baseline: fixed word windows that ignore structure. Section = heading at the window start."""
    words: list[tuple[str, str]] = []  # (word, heading in force)
    heading = "document"
    for line in doc.text.splitlines():
        m = HEADING.match(line)
        if m:
            heading = m.group(2)
            continue
        words.extend((w, heading) for w in line.split())
    chunks: list[Chunk] = []
    step = size - overlap
    for n, i in enumerate(range(0, len(words), step)):
        window = words[i : i + size]
        if not window:
            continue
        section = window[0][1]
        chunks.append(Chunk(chunk_id=f"{doc.meta.doc_id}#{slugify(section)}~f{n}",
                            text=" ".join(w for w, _ in window), section=section, meta=doc.meta))
    return chunks


STRATEGIES = {"section": section_chunks, "fixed": fixed_chunks}


def chunk_corpus(docs: list[RawDocument], strategy: str = "section") -> list[Chunk]:
    fn = STRATEGIES[strategy]
    return [c for d in docs for c in fn(d)]
