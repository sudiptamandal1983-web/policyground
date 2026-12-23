# Results

Filled in from `python -m policyground.eval.runner` (offline) and scheduled Azure runs.
Always report intervals, not just point estimates. n is small in v0, so intervals are wide.

## Offline baseline (fake models, golden_v0, n = 23)

Mode `offline` uses a deterministic extractive fake model and a hashing embedder. These numbers
test the **pipeline logic** (retrieval, versions, abstention, citations), not model quality.

| Metric | Value [95% CI] |
|---|---|
| recall@8 | 1.00 [1.00, 1.00] |
| MRR | 1.00 [1.00, 1.00] |
| retrieved chunks in force | 1.00 |
| cited version correct | 1.00 [1.00, 1.00] |
| citation precision | 0.81 [0.69, 0.94] |
| correct (must-include facts) | 0.94 [0.81, 1.00] |
| abstention precision / recall | 1.00 / 1.00 |
| access leaks | 0 |

Known failure: `m01` (multi-hop): right passages retrieved, wrong sentence extracted by the fake model.

## Experiments (offline)

| Experiment | Result | Takeaway |
|---|---|---|
| Version filter (as-of) on vs off | cited version correct **0.22 → 1.00**; MRR 0.75 → 1.00 | Similar text across versions makes old versions compete; filtering before ranking is essential |
| Chunking: fixed vs section-aware | correct **0.75 → 0.94**; recall 0.41 → 1.00 (recall understated for fixed, see learning log) | Structure-aware chunks keep rules intact |
| Retrieval: BM25 vs dense vs hybrid | no measurable difference | Corpus v0 is too small and easy; re-test on real regulation |
| Abstention threshold sweep | F1 = 1.00 on 0.35–0.50 | Chose 0.40 (middle of the plateau, not the edge) to limit overfitting to 23 questions |

## Azure runs

| Run | Date | Golden set | recall@8 | version correct | abstention P / R | faithfulness | p95 latency |
|---|---|---|---|---|---|---|---|
