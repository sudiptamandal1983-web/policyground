from pathlib import Path

import pytest

from policyground.ingest.chunking import chunk_corpus, fixed_chunks, section_chunks
from policyground.ingest.parse import IngestError, load_corpus, load_markdown


def test_corpus_loads_with_versions(settings):
    docs = load_corpus(settings.corpus_dir)
    v1 = next(d for d in docs if d.meta.doc_id == "nw-credit-policy@v1")
    assert v1.meta.effective_to is not None and v1.meta.synthetic


def test_missing_effective_date_is_rejected(tmp_path: Path):
    f = tmp_path / "bad.md"
    f.write_text("---\ndoc_id: x@1\nfamily_id: x\ntitle: X\nversion: '1'\nauthority: 3\n---\n# A\ntext")
    with pytest.raises(IngestError, match="effective_from"):
        load_markdown(f)


def test_section_chunk_ids_are_stable_refs(settings):
    chunks = chunk_corpus(load_corpus(settings.corpus_dir))
    refs = {c.ref for c in chunks}
    assert "nw-credit-policy@v2#collateral-and-loan-to-value" in refs
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_long_sections_are_split_with_suffix(settings):
    doc = load_corpus(settings.corpus_dir)[0]
    doc.text = "## Long\n" + " ".join(f"w{i}" for i in range(600))
    chunks = section_chunks(doc, max_words=200, overlap=20)
    assert len(chunks) > 1 and all("~" in c.chunk_id for c in chunks)
    assert {c.ref for c in chunks} == {f"{doc.meta.doc_id}#long"}


def test_fixed_chunks_track_heading(settings):
    doc = next(d for d in load_corpus(settings.corpus_dir) if d.meta.doc_id == "nw-credit-policy@v2")
    chunks = fixed_chunks(doc, size=30, overlap=5)
    assert any(c.section == "Affordability" for c in chunks)
