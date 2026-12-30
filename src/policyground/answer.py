"""Grounded answering: retrieve (version- and access-aware), then cite or abstain."""

from __future__ import annotations

import logging
import re
import time
from datetime import date

from policyground.config import Settings
from policyground.embeddings import get_embedder
from policyground.guardrails import looks_like_injection, redact
from policyground.index.local import LocalHybridIndex
from policyground.ingest.chunking import chunk_corpus
from policyground.ingest.parse import load_corpus
from policyground.llm import ABSTAIN, LLM, get_llm
from policyground.models import Answer, Chunk, Citation
from policyground.retrieval import Retriever, detect_conflicts

log = logging.getLogger(__name__)
CITE = re.compile(r"\[([^\[\]]+?#[^\[\]]+?)\]")

REFUSAL = ("I can't answer this reliably from the sources available for {as_of}. "
           "Please check with the Compliance team.")


def split_citations(raw: str) -> tuple[str, list[str]]:
    """Models sometimes put several ids in one bracket: [a; b] or [a, b].
    Rewrite those as [a][b] and return the text plus the unique ids in order."""
    ids: list[str] = []

    def fix(m: re.Match) -> str:
        parts = [p.strip() for p in re.split(r"[;,]\s*(?=[^;,\s]+#)", m.group(1)) if p.strip()]
        ids.extend(parts)
        return "".join(f"[{p}]" for p in parts)

    text = CITE.sub(fix, raw)
    return text, list(dict.fromkeys(ids))


class Assistant:
    def __init__(self, retriever: Retriever, llm: LLM, top_k: int = 8,
                 abstain_threshold: float = 0.30):
        self.retriever, self.llm = retriever, llm
        self.top_k, self.abstain_threshold = top_k, abstain_threshold

    def _refuse(self, question: str, as_of: date, reason: str, **kw) -> Answer:
        return Answer(question=question, as_of=as_of, text=REFUSAL.format(as_of=as_of),
                      abstained=True, abstain_reason=reason, **kw)

    def ask(self, question: str, as_of: date | None = None, user_access: str = "internal") -> Answer:
        t0 = time.perf_counter()
        as_of = as_of or date.today()
        clean, n_redacted = redact(question)

        if looks_like_injection(clean):
            return self._refuse(clean, as_of, "possible_prompt_injection", redactions=n_redacted)

        hits = self.retriever.retrieve(clean, as_of=as_of, user_access=user_access, k=self.top_k)
        if not hits or hits[0].score < self.abstain_threshold:
            return self._refuse(clean, as_of, "low_retrieval_confidence", retrieved=hits,
                                redactions=n_redacted)

        context: list[Chunk] = [h.chunk for h in hits]
        raw = self.llm.generate(clean, context)
        by_id = {c.chunk_id: c for c in context}
        raw, cited = split_citations(raw)
        valid = [cid for cid in cited if cid in by_id]
        invalid = [cid for cid in cited if cid not in by_id]

        if raw.strip() == ABSTAIN:
            return self._refuse(clean, as_of, "model_abstained", retrieved=hits, redactions=n_redacted)
        if not valid:
            return self._refuse(clean, as_of, "no_valid_citations", retrieved=hits,
                                redactions=n_redacted)
        if invalid:
            log.warning("model cited ids not in context: %s", invalid)
            for cid in invalid:
                raw = raw.replace(f"[{cid}]", "")

        citations = [Citation(chunk_id=cid, doc_id=by_id[cid].meta.doc_id,
                              title=by_id[cid].meta.title, version=by_id[cid].meta.version,
                              effective_from=by_id[cid].meta.effective_from,
                              effective_to=by_id[cid].meta.effective_to,
                              section=by_id[cid].section) for cid in valid]
        return Answer(question=clean, as_of=as_of, text=raw.strip(), abstained=False,
                      citations=citations, conflicts=detect_conflicts(hits), retrieved=hits,
                      redactions=n_redacted, latency_ms=(time.perf_counter() - t0) * 1000)


def quarantine(chunks: list[Chunk]) -> tuple[list[Chunk], list[Chunk]]:
    """Keep chunks that contain instruction-like text out of the index (indirect injection)."""
    kept, held = [], []
    for c in chunks:
        (held if looks_like_injection(c.text) else kept).append(c)
    for c in held:
        log.warning("quarantined chunk with injection-like text: %s", c.chunk_id)
    return kept, held


def build_assistant(settings: Settings | None = None, chunking: str = "section",
                    retrieval_mode: str = "hybrid", use_as_of: bool = True,
                    abstain_threshold: float | None = None,
                    explanatory: str | None = None) -> Assistant:
    settings = settings or Settings.from_env()
    chunks, _ = quarantine(chunk_corpus(load_corpus(settings.corpus_dir), strategy=chunking))
    index = LocalHybridIndex(get_embedder(settings)).build(chunks)
    retriever = Retriever(index, mode=retrieval_mode, use_as_of=use_as_of,
                          explanatory=settings.explanatory if explanatory is None else explanatory)
    return Assistant(retriever,
                     get_llm(settings), top_k=settings.top_k,
                     abstain_threshold=settings.abstain_threshold
                     if abstain_threshold is None else abstain_threshold)
