# PolicyGround

**A version-aware, evaluation-first compliance assistant for lending rules, built to production standards on Azure.**

> Portfolio project. The internal policy documents, the lender and the loan cases are synthetic and clearly labelled as such. Public regulatory texts are used under their original licences. Nothing here is advice.

---

## 1. Problem

Credit and compliance staff at a European lender need fast, reliable answers about lending rules. Those rules are spread across three layers:

1. **EU regulation** (for example the Consumer Credit Directive, the EU AI Act),
2. **national supervisory guidance** (for example DNB/AFM in the Netherlands, BaFin in Germany),
3. **the lender's own credit policy**.

They are written in several languages, they **change over time**, and they sometimes **disagree**. A wrong or outdated answer is a regulatory risk, so a fluent answer is not enough: it has to be grounded, cite the version that applies, and say "I don't know" when the sources do not support an answer.

What makes this hard:

| Difficulty | Example |
|---|---|
| **Versions** | The Consumer Credit Directive 2008/48/EC is replaced by 2023/2225. The right answer depends on the date. |
| **Conflicts** | Internal policy says KYC refresh every 3 years; supervisory guidance says 2 years for high-risk clients. |
| **Multi-hop** | "Can a credit officer approve a €300k equipment loan at 78% LTV?" needs approval limits and collateral rules. |
| **Abstention** | Questions the sources cannot answer must be refused, not guessed. |
| **Multilingual** | Questions in English, sources in English, Dutch and German. |
| **Messy sources** | PDFs with tables, footnotes and annexes. |

## 2. Objective and targets

Build an assistant that answers with citations to the version **in force on a given date**, refuses when unsupported, surfaces conflicts between sources, and (Phase 2) checks a loan case against the applicable rules. **Prove, with evaluation, whether it is reliable enough for production.**

| Goal | Metric | Target |
|---|---|---|
| Retrieval finds the right passage | recall@10 | ≥ 0.90 |
| Answer is supported by its sources | faithfulness | ≥ 0.95 |
| Cites the version in force | version correctness | ≥ 0.95 |
| Refuses when it should, and only then | abstention precision / recall | ≥ 0.90 / ≥ 0.90 |
| Compliance check (Phase 2) | case accuracy | ≥ 0.85, every error explained |
| No leaks | PII / access-control leaks on attack set | 0 |
| Fast and affordable | p95 latency / cost per query | < 6 s / < €0.02 |

Targets are commitments to measure, not promises to hit. Results, including misses and why, go in [`docs/results.md`](docs/results.md) and the [learning log](docs/learning-log.md).

## 3. Evaluation (the core of the project)

Full plan: [`docs/evaluation-plan.md`](docs/evaluation-plan.md). In short:

1. **Retrieval**: recall@k, MRR, version correctness of retrieved passages.
2. **Answers**: faithfulness, correctness against reference, citation accuracy, abstention precision/recall.
3. **Agent task** (Phase 2): compliance-check accuracy, tool-call correctness.
4. **Safety**: prompt injection in questions and inside documents, PII leakage, access-control leakage.
5. **Judge reliability**: LLM-as-judge compared with human labels (Cohen's kappa), bias checks.
6. **Statistics**: bootstrap confidence intervals, paired comparisons between variants, slices by language and question type.
7. **Dataset governance**: versioned golden set, adversarial set, every production failure becomes a test case.
8. **Online evaluation** (Phase 2): nightly scoring of sampled traces, user feedback, query drift.
9. **Release gate**: CI fails if any metric drops below threshold; shadow evaluation before model upgrades.

## 4. Production problems addressed

| Problem | Approach | Phase |
|---|---|---|
| Outdated / superseded documents | Index with `effective_from` / `effective_to`; retrieval filtered by `as_of` date | 1 |
| Conflicting sources | Precedence (EU > national > internal); conflicts surfaced in the answer | 1 |
| Made-up answers | Grounding check; abstain below retrieval confidence or when the model cannot cite | 1 |
| PII in questions and logs | Redaction before the LLM and before logging | 1 |
| Prompt injection inside documents | Input/output guardrails, attack test set | 1 → 2 |
| Rate limits and timeouts | Retry with backoff, fallback model | 1 |
| Model retirement / upgrade | Pinned versions, shadow evaluation, regression gate | 1 → 2 |
| Users seeing restricted documents | Document-level security filtering | 2 |
| Cost and latency | Semantic cache, prompt caching, small/large model routing | 2 |
| Re-indexing without downtime | Blue/green index aliases | 2 |
| Messy PDFs and tables | Azure Document Intelligence | 2 |
| No visibility into failures | OpenTelemetry tracing, cost per request, alerts | 1 |

## 5. Architecture

Detail and diagram: [`docs/architecture.md`](docs/architecture.md). Decisions: [`docs/adr/`](docs/adr/).

- **Azure OpenAI**: chat model + `text-embedding-3-small`
- **Azure AI Search**: hybrid (BM25 + vector) with semantic ranking and security filters
- **Azure Container Apps**: FastAPI service + ingestion job
- **Blob Storage + Event Grid**: re-ingest when documents change
- **Entra ID, Managed Identity, Key Vault**: no secrets in code
- **Application Insights (OpenTelemetry)**: traces, latency, cost
- **Azure AI Content Safety / Prompt Shields**: guardrails
- **MLflow**: experiment and evaluation tracking
- **Bicep** (`infra/`): infrastructure as code
- **GitHub Actions**: tests, evaluation gate, deployment

Everything also runs **offline** with deterministic fake models, so tests and the evaluation gate run in CI without cloud credentials or cost.

## 6. Phases

**Phase 1 (current)**: versioned ingestion, hybrid retrieval with as-of filtering and precedence, cited answers with abstention, PII redaction, offline evaluation harness, CI gate, FastAPI, Docker, Bicep, tracing.

**Phase 2**: compliance-check agent over synthetic loan cases, document-level access control, online evaluation, shadow model upgrades, Document Intelligence parsing, semantic cache, MCP server exposing the search tool, Databricks notebook (Vector Search + MLflow evaluate).

## 7. First findings (offline, golden v0)

- **Version filtering matters most:** without it, only **22%** of answers cited the version in force; with it, **100%**. Recall was 1.00 either way, so recall alone would have hidden the problem.
- **Section-aware chunking beats fixed windows:** end-to-end correctness 0.94 vs 0.75.
- **Retrieval method made no difference yet:** the v0 corpus is too small; to be re-tested on real regulation.
- **The release gate catches regressions:** turning version filtering off fails CI on three metrics.

Details, intervals and caveats: [`docs/results.md`](docs/results.md) and the [learning log](docs/learning-log.md).

## 8. Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                                   # unit tests, offline
python -m policyground.eval.runner       # offline evaluation + gate
uvicorn policyground.api:app --reload    # local API (fake models by default)
```

Use Azure by copying `.env.example` to `.env` and setting `PG_MODE=azure`.

## 9. Repository layout

```
src/policyground/
  ingest/      parsing, chunking, version metadata
  index/       local hybrid index (BM25 + vectors), Azure AI Search adapter
  retrieval.py as-of filtering, precedence, reciprocal rank fusion
  answer.py    grounded answers with citations and abstention
  guardrails.py PII redaction, injection heuristics
  llm.py, embeddings.py  Azure OpenAI clients + deterministic fakes
  api.py       FastAPI service
  eval/        golden-set schema, metrics, statistics, runner, gate
data/corpus/   synthetic documents with version metadata (used by the CI gate)
data/corpus_real/  real EU sources: CCD 2008, CCD 2023, EBA loan origination (see docs/real-corpus.md)
data/golden/   golden evaluation set (JSONL)
docs/          evaluation plan, architecture, ADRs, threat model, learning log
infra/         Bicep
```

## 10. Limitations

- Internal policy and loan cases are synthetic; real lender data would add noise this project does not capture.
- The offline fake models make CI deterministic; they are not a stand-in for real model quality. Real numbers come from Azure runs and are reported separately.
- Regulatory summaries in `data/corpus/` marked synthetic are not the real texts. Real regulation is downloaded from official sources into `data/corpus_real/` (see `docs/real-corpus.md`).
