"""Show how each document in a corpus folder is split into sections, before writing golden questions.

Usage:
    python scripts/preview_sections.py data/corpus_real
    python scripts/preview_sections.py data/corpus_real --doc eu-ccd@2023 --all

Check that: article/section titles look right, no section is a page header, and the reference
(doc_id#slug) is what you will put in the golden set's expected_refs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from policyground.ingest.chunking import chunk_corpus
from policyground.ingest.parse import load_corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--doc", help="only this doc_id")
    ap.add_argument("--all", action="store_true", help="list every section, not the first 15")
    args = ap.parse_args()

    chunks = chunk_corpus(load_corpus(args.corpus))
    by_doc: dict[str, dict[str, int]] = {}
    for c in chunks:
        if args.doc and c.meta.doc_id != args.doc:
            continue
        sections = by_doc.setdefault(c.meta.doc_id, {})
        sections[c.ref] = sections.get(c.ref, 0) + len(c.text.split())

    for doc_id, sections in by_doc.items():
        print(f"\n{doc_id}: {len(sections)} sections, {sum(sections.values())} words")
        items = list(sections.items())
        for ref, words in items if args.all else items[:15]:
            print(f"  {words:>6} words  {ref}")
        if not args.all and len(items) > 15:
            print(f"  ... {len(items) - 15} more (use --all)")


if __name__ == "__main__":
    main()
