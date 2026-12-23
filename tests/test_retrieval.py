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
