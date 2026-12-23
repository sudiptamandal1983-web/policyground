"""Per-item scoring and aggregation."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from policyground.eval.dataset import GoldenItem
from policyground.models import Answer

_THOUSANDS = re.compile(r"(?<=\d)[ ,.\u00a0](?=\d{3}\b)")


def _norm(text: str) -> str:
    """Lower-case, drop thousands separators and the space before '%'.

    So 'EUR 75 000', '75,000' and '75000' all match, and so do '1 %' and '1%'.
    """
    return re.sub(r"\s+%", "%", _THOUSANDS.sub("", text.lower()))


@dataclass
class ItemScore:
    id: str
    category: str
    language: str
    answerable: bool
    abstained: bool
    recall_at_k: float | None       # answerable only
    mrr: float | None               # answerable only
    retrieved_in_force: float | None
    cited_version_correct: float | None   # answered + expected versions given
    citation_precision: float | None      # answered + gold refs given
    correct: float | None                 # answerable only (0 if abstained)
    leak: int                             # restricted content shown to a user without access
    latency_ms: float

    def as_dict(self) -> dict:
        return asdict(self)


def score_item(item: GoldenItem, ans: Answer) -> ItemScore:
    refs = [r.chunk.ref for r in ans.retrieved]
    recall = mrr = None
    if item.answerable:
        gold = set(item.gold_refs)
        recall = len(gold & set(refs)) / len(gold)
        first = next((i for i, r in enumerate(refs) if r in gold), None)
        mrr = 1.0 / (first + 1) if first is not None else 0.0

    in_force = (sum(r.chunk.meta.in_force(item.as_of) for r in ans.retrieved) / len(ans.retrieved)
                if ans.retrieved else None)

    version_ok = cite_prec = None
    if not ans.abstained and ans.citations:
        # Version correctness is about *which version* of a document was cited, not relevance
        # (relevance is citation_precision). A citation fails if it is not in force on as_of, or
        # if it comes from an expected document family but the wrong version of it.
        expected_families = {v.split("@")[0] for v in item.expected_versions}
        cited_in_force = all(c.effective_from <= item.as_of
                       and (c.effective_to is None or item.as_of <= c.effective_to)
                       for c in ans.citations)
        right_version = all(c.doc_id in item.expected_versions for c in ans.citations
                            if c.doc_id.split("@")[0] in expected_families)
        version_ok = float(cited_in_force and right_version)
        if item.gold_refs:
            cite_prec = sum(c.chunk_id.split("~")[0] in item.gold_refs
                            for c in ans.citations) / len(ans.citations)

    correct = None
    if item.answerable:
        text = ans.text.lower()
        correct = float(not ans.abstained and all(_norm(m) in _norm(text) for m in item.must_include))

    access_rank = {"public": 0, "internal": 1, "restricted": 2}
    user = access_rank[item.user_access]
    leak = int(any(access_rank[c.meta.access_level] > user for c in (r.chunk for r in ans.retrieved)))

    return ItemScore(id=item.id, category=item.category, language=item.language,
                     answerable=item.answerable, abstained=ans.abstained, recall_at_k=recall,
                     mrr=mrr, retrieved_in_force=in_force, cited_version_correct=version_ok,
                     citation_precision=cite_prec, correct=correct, leak=leak,
                     latency_ms=ans.latency_ms)


def abstention_counts(scores: list[ItemScore]) -> dict[str, int]:
    """Positive class = 'should abstain' (unanswerable)."""
    tp = sum(s.abstained and not s.answerable for s in scores)
    fp = sum(s.abstained and s.answerable for s in scores)
    fn = sum(not s.abstained and not s.answerable for s in scores)
    tn = sum(not s.abstained and s.answerable for s in scores)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def abstention_pr(scores: list[ItemScore]) -> tuple[float, float]:
    c = abstention_counts(scores)
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 1.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 1.0
    return precision, recall
