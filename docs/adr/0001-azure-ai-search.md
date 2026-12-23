# ADR 0001: Azure AI Search as the production index

**Status:** accepted

**Context.** We need hybrid retrieval (keyword + vector), metadata filters for document versions and access levels, and managed operations. Options: Azure AI Search, pgvector on Azure Database for PostgreSQL, Databricks Vector Search.

**Decision.** Azure AI Search in production; an in-memory hybrid index for offline tests and CI.

**Why.** Hybrid search and semantic ranking are built in; filters support version and security trimming; it is the most common choice in Azure-based enterprises. pgvector would need hand-built BM25 and ranking. Databricks Vector Search is covered separately in a Phase 2 notebook.

**Consequences.** Monthly cost even when idle (check current tier pricing; tear down when not in use). Index schema changes need a re-index; handled with blue/green index aliases in Phase 2.
