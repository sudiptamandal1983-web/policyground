# Learning log

One entry per experiment. Keep it short and honest.

## Template

**Date / experiment:**
**Hypothesis:** what I expected and why
**Setup:** variants, data, model versions
**Result:** metrics with 95% intervals, slices that moved
**What surprised me:**
**Decision:** what changes in the design
**Follow-up:**

---

## 2026-12-23 · Version filtering
**Hypothesis:** without filtering by effective date, outdated policy versions will be retrieved and cited, because v1 and v2 text is nearly identical.
**Setup:** golden_v0 (n = 23), offline mode, hybrid retrieval, `--compare as_of`.
**Result:** cited version correctness 0.22 without the filter vs 1.00 with it; MRR 0.75 vs 1.00.
**What surprised me:** recall@8 was identical (1.00) in both cases. The right passage *was* retrieved without the filter; the wrong version simply ranked alongside it and got cited. Recall alone would have hidden the problem; version correctness is the metric that catches it.
**Decision:** filter by `as_of` before ranking (ADR 0002); keep version correctness in the release gate.

## 2026-12-23 · Chunking
**Hypothesis:** section-aware chunks beat fixed windows because each rule sits under its own heading.
**Result:** correct 0.94 vs 0.75. Recall 1.00 vs 0.41, but recall is understated for fixed chunks: their reference is the heading at the window start, so a window that contains the rule but starts in the previous section is scored as a miss.
**Lesson:** the metric's definition can favour one variant. Use the end-to-end `correct` metric as the fairer signal here, and fix the reference mapping for fixed chunks (map by character offsets) in Phase 1.

## 2026-12-23 · Abstention threshold
**Result:** abstention F1 is 1.00 for thresholds 0.35–0.50; correctness drops above 0.50.
**Decision:** 0.40, the middle of the plateau. With 23 questions, picking the edge would overfit. Re-tune on the larger golden set and per mode (Azure embeddings have a different similarity scale).
