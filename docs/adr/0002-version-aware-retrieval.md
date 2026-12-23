# ADR 0002: Version-aware retrieval with as-of filtering

**Status:** accepted

**Context.** Regulations and policies are replaced over time. Embedding similarity cannot tell an outdated version from the current one; the text is often almost identical.

**Decision.** Every document carries `family_id`, `version`, `effective_from` and `effective_to`. Retrieval filters to versions in force on the request's `as_of` date *before* ranking. Answers show the version and effective dates of every citation.

**Alternatives considered.** Delete old versions on update (loses the ability to answer historical questions, which auditors ask); rely on the model to notice dates (unreliable and untestable).

**Consequences.** Metadata quality becomes critical; ingestion rejects documents without effective dates. Version correctness becomes a first-class metric.
