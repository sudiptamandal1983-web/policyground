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


# --- Real-document parsing (EU legal acts and EBA guidelines) -----------------------------

from policyground.ingest.parse import clean_lines, load_pdf, split_articles, split_numbered  # noqa: E402

OJ_PAGE = """22.5.2008 EN Official Journal of the European Union L 133/67
(10) Whereas recital text that mentions
Article 14
(11) and continues.
Article 1
Subject matter
The purpose of this Directive is to harmonise certain aspects.
Article 2
Scope
1. This Directive shall apply to credit agreements.
2. It shall not apply to agreements involving a total amount of credit
of less than EUR 200 or more than EUR 75 000.
L 133/68 EN Official Journal of the European Union 22.5.2008
as referred to in
Article 1
which is a cross-reference, not a heading.
Article 3
Right of withdrawal
1. The consumer shall have a period of 14 calendar days.
ELI: http://data.europa.eu/eli/dir/2008/48/oj 3/77
"""


def test_clean_lines_drops_oj_furniture():
    lines = clean_lines(OJ_PAGE)
    assert not any("Official Journal" in ln or ln.startswith("ELI:") for ln in lines)


def test_split_articles_makes_headings_and_ignores_cross_references():
    text = split_articles(clean_lines(OJ_PAGE))
    heads = [ln for ln in text.splitlines() if ln.startswith("## ")]
    assert heads == ["## Article 1 Subject matter", "## Article 2 Scope", "## Article 3 Right of withdrawal"]


def test_article_refs_are_stable(tmp_path: Path):
    from policyground.ingest.parse import RawDocument, _build_meta

    meta = _build_meta({"doc_id": "eu-ccd@2008", "family_id": "eu-ccd", "title": "CCD", "version": "1",
                        "effective_from": "2010-06-11", "authority": 1}, tmp_path / "x.pdf")
    doc = RawDocument(meta=meta, text=split_articles(clean_lines(OJ_PAGE)), path=tmp_path / "x.pdf")
    refs = {c.ref for c in section_chunks(doc)}
    assert "eu-ccd@2008#article-3-right-of-withdrawal" in refs
    assert "eu-ccd@2008#preamble" in refs


def test_split_numbered_skips_table_of_contents():
    lines = clean_lines("""Contents
5.1 Information and documentation 25
5.2 Assessment of borrower's creditworthiness .......
5.1 Information and documentation
85. Institutions should collect information.
5.2 Assessment of borrower's creditworthiness
86. Institutions should assess the ability to repay.
""")
    heads = [ln for ln in split_numbered(lines).splitlines() if ln.startswith("## ")]
    assert heads == ["## 5.1 Information and documentation", "## 5.2 Assessment of borrower's creditworthiness"]


def test_pdf_with_unknown_split_by_is_rejected(tmp_path: Path):
    from pypdf import PdfWriter

    pdf = tmp_path / "doc.pdf"
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    with pdf.open("wb") as fh:
        w.write(fh)
    (tmp_path / "doc.meta.yaml").write_text(
        "doc_id: d@1\nfamily_id: d\ntitle: D\nversion: '1'\n"
        "effective_from: 2020-01-01\nauthority: 1\nsplit_by: chapter\n")
    with pytest.raises(IngestError, match="split_by"):
        load_pdf(pdf)


def test_real_corpus_sidecars_are_valid():
    import yaml

    from policyground.ingest.parse import _build_meta

    folder = Path(__file__).resolve().parents[1] / "data" / "corpus_real"
    metas = {}
    for f in sorted(folder.glob("*.meta.yaml")):
        data = yaml.safe_load(f.read_text())
        assert data.pop("split_by") in {"article", "numbered", "page"}
        data.pop("explanatory_sections", None)
        metas[data["doc_id"]] = _build_meta(data, f)
    old, new = metas["eu-ccd@2008"], metas["eu-ccd@2023"]
    assert old.family_id == new.family_id
    assert old.effective_to < new.effective_from          # no overlap, no gap of more than a day
    assert (new.effective_from - old.effective_to).days == 1


def test_annexes_get_their_own_sections():
    legal = clean_lines("""Article 1
Subject matter
Text with a reference to Annex I in running text.
ANNEX I
STANDARD EUROPEAN CONSUMER CREDIT INFORMATION
1. Identity of the creditor.
""")
    heads = [ln for ln in split_articles(legal).splitlines() if ln.startswith("## ")]
    assert heads == ["## Article 1 Subject matter", "## Annex I STANDARD EUROPEAN CONSUMER CREDIT INFORMATION"]

    guide = clean_lines("""Contents
8.5.1 Follow-up and escalation process on triggered EWIs 40
Annex 1 – Information and data for creditworthiness assessment 44
8.5.1 Follow-up and escalation process on triggered EWIs
120. Institutions should escalate. See Annex 2 for metrics.
Annex 1 – Information and data for creditworthiness assessment
1. Purpose of the loan.
Annex 2 – Metrics for monitoring
1. Days past due.
""")
    heads = [ln for ln in split_numbered(guide).splitlines() if ln.startswith("## ")]
    assert heads == ["## 8.5.1 Follow-up and escalation process on triggered EWIs",
                     "## Annex 1 – Information and data for creditworthiness assessment",
                     "## Annex 2 – Metrics for monitoring"]
