from datetime import date

from policyground.retrieval import allowed_access, detect_conflicts, rrf


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [2, 1, 4]])
    assert max(fused, key=fused.get) in (1, 2) and fused[4] < fused[2]


def test_access_levels():
    assert allowed_access("public") == ["public"]
    assert allowed_access("restricted") == ["public", "internal", "restricted"]


def test_as_of_filter_returns_only_versions_in_force(assistant, mid_2024, mid_2025):
    for when, expected in ((mid_2024, "nw-credit-policy@v1"), (mid_2025, "nw-credit-policy@v2")):
        hits = assistant.retriever.retrieve("maximum loan-to-value for new equipment", as_of=when)
        policy = [h.chunk.meta.doc_id for h in hits if h.chunk.meta.family_id == "nw-credit-policy"]
        assert policy and set(policy) == {expected}
        assert all(h.chunk.meta.in_force(when) for h in hits)


def test_restricted_documents_hidden_from_internal_users(assistant, mid_2025):
    q = "suspected fraud escalated within hours"
    internal = assistant.retriever.retrieve(q, as_of=mid_2025, user_access="internal")
    restricted = assistant.retriever.retrieve(q, as_of=mid_2025, user_access="restricted")
    assert all(h.chunk.meta.access_level != "restricted" for h in internal)
    assert any(h.chunk.meta.access_level == "restricted" for h in restricted)


def test_conflict_between_guidance_and_internal_policy_is_flagged(assistant):
    hits = assistant.retriever.retrieve("How often must KYC be refreshed for high-risk customers?",
                                        as_of=date(2024, 6, 30))
    notes = detect_conflicts(hits)
    assert any("NATIONAL_GUIDANCE" in n and "takes precedence" in n for n in notes)


def _toy_index():
    from policyground.embeddings import HashingEmbedder
    from policyground.index.local import LocalHybridIndex
    from policyground.models import Authority, Chunk, DocumentMeta

    meta = DocumentMeta(doc_id="d@1", family_id="d", title="D", version="1",
                        effective_from=date(2020, 1, 1), authority=Authority(1), access_level="public")
    text = "the consumer may withdraw from the credit agreement within fourteen days"
    chunks = [
        Chunk(chunk_id="d@1#preamble", text="Recital: " + text + " " + text, section="preamble",
              meta=meta, normative=False),
        Chunk(chunk_id="d@1#article-14-right-of-withdrawal", text="Article 14: " + text,
              section="Article 14 Right of withdrawal", meta=meta),
    ]
    return LocalHybridIndex(HashingEmbedder()).build(chunks)


def test_filter_removes_explanatory_text():
    from policyground.retrieval import Retriever

    hits = Retriever(_toy_index(), explanatory="filter").retrieve("withdraw credit agreement days",
                                                                  as_of=date(2025, 1, 1))
    assert hits and all(h.chunk.normative for h in hits)


def test_downweight_ranks_binding_text_first_but_keeps_explanatory():
    from policyground.retrieval import Retriever

    hits = Retriever(_toy_index(), explanatory="downweight").retrieve("withdraw credit agreement days",
                                                                      as_of=date(2025, 1, 1))
    assert hits[0].chunk.normative and any(not h.chunk.normative for h in hits)


def test_unknown_explanatory_mode_is_rejected():
    import pytest

    from policyground.retrieval import Retriever

    with pytest.raises(ValueError):
        Retriever(_toy_index(), explanatory="ignore")


def test_recitals_and_eba_background_are_tagged_explanatory():
    from pathlib import Path

    import pytest

    from policyground.ingest.chunking import chunk_corpus
    from policyground.ingest.parse import load_corpus

    corpus = Path(__file__).resolve().parents[1] / "data" / "corpus_real"
    if not any(corpus.glob("*.pdf")):
        pytest.skip("real PDFs not downloaded")
    flags = {c.ref: c.normative for c in chunk_corpus(load_corpus(corpus))}
    assert flags["eu-ccd@2008#preamble"] is False
    assert flags["eba-lom@2020#background-and-rationale"] is False
    assert flags["eu-ccd@2008#article-14-right-of-withdrawal"] is True
    assert flags["eba-lom@2020#3-implementation"] is True
