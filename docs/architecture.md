# Architecture

```mermaid
flowchart LR
  subgraph Ingestion
    B[Blob Storage<br/>documents + metadata] -->|Event Grid| J[Ingestion job<br/>Container Apps Job]
    J --> P[Parse<br/>Document Intelligence]
    P --> C[Chunk + version metadata]
    C --> E[Embed<br/>Azure OpenAI]
    E --> S[(Azure AI Search<br/>hybrid index)]
  end

  subgraph Serving
    U[User] -->|Entra ID| A[FastAPI<br/>Container Apps]
    A --> G1[Guardrails in<br/>PII redaction, Prompt Shields]
    G1 --> R[Retrieve<br/>as-of filter, hybrid, rerank]
    R --> S
    R --> L[Answer<br/>Azure OpenAI, cite or abstain]
    L --> G2[Guardrails out<br/>grounding check]
    G2 --> U
  end

  A -. traces .-> AI[Application Insights]
  KV[Key Vault] -. secrets via Managed Identity .-> A
  CI[GitHub Actions<br/>tests + eval gate] --> A
  EV[Scheduled Azure eval] --> ML[MLflow]
```

## Request flow

1. Question arrives with the user's identity and an optional `as_of` date (default: today).
2. PII is redacted from the question before it reaches the model or the logs.
3. Retrieval keeps only chunks whose document version is in force on `as_of`, runs BM25 and vector search, and fuses them with reciprocal rank fusion.
4. Results are ordered with source precedence in mind (EU regulation > national guidance > internal policy) and conflicting sources on the same topic are flagged.
5. If the best retrieval score is below the abstention threshold, the assistant refuses.
6. Otherwise the model answers using only the retrieved passages and must cite chunk ids. Answers that cite nothing, or cite passages that were not retrieved, are turned into refusals.
7. The response returns the answer, citations with document version and effective dates, any conflict notes, and a trace id.

## Offline mode

`PG_MODE=offline` swaps Azure OpenAI and Azure AI Search for a deterministic hashing embedder, an extractive fake LLM and an in-memory hybrid index. The pipeline code is identical. This keeps CI free, fast and reproducible.
