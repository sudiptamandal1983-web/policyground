# Real regulatory corpus

`data/corpus/` holds the synthetic documents that the CI release gate runs on.
`data/corpus_real/` holds real EU sources. They are kept apart so the CI gate stays stable
while the real golden set is being written.

| File to save in `data/corpus_real/` | Document | In force (as used here) | Download |
|---|---|---|---|
| `eu-ccd-2008.pdf` | Directive 2008/48/EC (CCD1) | 11 Jun 2010 – 19 Nov 2026 | [EUR-Lex PDF](https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32008L0048) |
| `eu-ccd-2023.pdf` | Directive (EU) 2023/2225 (CCD2) | from 20 Nov 2026 | [EUR-Lex PDF](https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32023L2225) |
| `eba-gl-2020-06.pdf` | EBA/GL/2020/06, loan origination and monitoring | from 30 Jun 2021 | [EBA page](https://www.eba.europa.eu/activities/single-rulebook/regulatory-activities/credit-risk/guidelines-loan-origination-and-monitoring) → "Guidelines on loan origination and monitoring" PDF |

Each PDF has a sidecar `<name>.meta.yaml` with its dates and `split_by`:
`article` for EU legal acts, `numbered` for the EBA guidelines (subsections like "5.2 ...").

## Steps
1. Download the three PDFs and save them under the exact names above.
2. Check the split: `python scripts/preview_sections.py data/corpus_real --all`
   - CCD1 should show about 35 articles, CCD2 about 50, each with its title.
   - If the EBA guidelines come out as one huge section, set `split_by: page` in its sidecar.
3. Use the references printed there (`doc_id#slug`) as `expected_refs` in the real golden set.
4. Run against the real corpus: `PG_CORPUS_DIR=data/corpus_real python -m policyground.eval.runner --golden data/golden/golden_real_v0.jsonl`

## Licence
EUR-Lex content may be reused with acknowledgement of the source (Commission Decision 2011/833/EU).
EBA publications may be reproduced provided the source is acknowledged. Source URLs are kept in each sidecar.

## Caveats
- Directives apply through national law. These dates are the EU application dates, not a
  specific Member State's transposition.
- Effective dates are by question date (`as_of`). Under CCD2 Art. 47, CCD1 still governs credit
  agreements that existed before 20 November 2026, so for a question about an existing contract
  the right version depends on the contract date. Not modelled yet; see the learning log.
