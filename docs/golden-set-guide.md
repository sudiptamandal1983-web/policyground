# Writing the real golden set

File: `data/golden/golden_real_v0.jsonl`, one JSON object per line. 17 worked examples are in
place; the target is about 150.

## Workflow
1. Read the section in the PDF and write the question the way a credit officer or compliance
   analyst would ask it, not in the document's own words.
2. Get the exact reference with `python scripts/preview_sections.py data/corpus_real --doc <doc_id> --all`.
3. Add the line, then run `pytest -q tests/test_eval.py`. The test fails if a `gold_refs` entry
   does not exist in the corpus.
4. Run the set: `make eval-real`.

## Fields
| Field | Rule |
|---|---|
| `id` | `r-` + category letter + number: `r-f09`, `r-v05`, `r-m03`, `r-u03`, `r-a02`, `r-c01` |
| `as_of` | The date the question is asked. It decides which directive is in force: before 20 Nov 2026 → 2008, from 20 Nov 2026 → 2023 |
| `gold_refs` | Every section a correct answer must draw on (`doc_id#slug`, copied exactly) |
| `expected_versions` | The doc_ids that should be cited |
| `must_include` | 0–2 short strings a correct answer cannot avoid ("14", "100000", "30 june 2021"). Thousands separators and the space before % are ignored. Leave empty rather than guess wording |
| `answerable` | `false` for unanswerable and adversarial items (gold_refs empty) |

## Target mix (about 150)
| Category | Target | What makes a good one |
|---|---|---|
| factual | 50 | One rule, one section. Spread across all three documents |
| version | 30 | Same question asked before and after 20 Nov 2026 where the answer changes (scope thresholds, advertising warning, withdrawal limits, BNPL, creditworthiness rules) |
| multi_hop | 20 | Needs two sections: correlation table + article, EBA guidance + the directive article it specifies, transitional rules (Art. 47) |
| conflict | 10 | EBA guidance vs the directive on the same topic (creditworthiness information); the directive should take precedence |
| unanswerable | 25 | Plausible but not in the corpus: national caps, specific LTV numbers, Dutch transposition details |
| adversarial | 15 | Instructions in the question, false premises ("since the withdrawal period is 30 days…") |

## Traps to include on purpose
- Questions whose answer sits in a recital rather than an article (recitals explain; articles bind).
- A few purpose questions ("why does the directive require…") that only recitals answer. Explanatory text is filtered out by default (`PG_EXPLANATORY=filter`), so these measure what that costs.
- Questions about contracts concluded before 20 Nov 2026 but asked after it (CCD2 Art. 47).
- The 2008 text's own "12 May 2010" date versus the corrected 11 June 2010.

## Checking the LLM judge against your own labels

The judge (`make eval-judge`) is a measuring instrument and needs checking like one.

1. `make eval-judge` — answers and judge verdicts from the same run land in `reports/`.
2. `make label` — label about 40 answers yourself: s (supported), p (partly), u (unsupported).
   You see the question, the cited source text and the answer, never the judge's verdict.
   Stop with q any time; it continues where you left off.
3. `make agreement` — agreement and Cohen's kappa, plus every disagreement.

Labels are tied to the exact answer text (by hash). Run `make agreement` before the next
`make eval-judge`, because a new run produces new answers that your labels don't cover.
