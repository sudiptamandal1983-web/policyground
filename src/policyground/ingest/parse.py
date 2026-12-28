"""Load documents and their version metadata from the corpus folder.

Supported inputs:
- Markdown with a YAML front-matter block (metadata) and '#'/'##' headings.
- PDF with a sidecar '<name>.meta.yaml' file holding the same metadata.
  The optional sidecar key `split_by` sets how the PDF text is turned into sections:
    article  - EU legal acts: one section per "Article N" heading (recitals become the preamble)
    numbered - guidelines with numbered subsections such as "5.2 Assessment of ..."
    page     - default: one section per page
  (Phase 2: swap pypdf for Azure Document Intelligence for tables and layout.)

Documents without effective dates are rejected: version-aware retrieval depends on them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from policyground.models import DocumentMeta


@dataclass
class RawDocument:
    meta: DocumentMeta
    text: str          # markdown-like text with headings
    path: Path
    explanatory: tuple[str, ...] = ()  # regexes on section slugs that explain rather than bind


class IngestError(ValueError):
    pass


def _parse_front_matter(text: str, path: Path) -> tuple[dict, str]:
    if not text.startswith("---"):
        raise IngestError(f"{path.name}: missing YAML front matter")
    _, fm, body = text.split("---", 2)
    return yaml.safe_load(fm) or {}, body.strip()


def _build_meta(data: dict, path: Path) -> DocumentMeta:
    if "effective_from" not in data:
        raise IngestError(f"{path.name}: 'effective_from' is required")
    try:
        return DocumentMeta(**data)
    except Exception as exc:  # pydantic validation error, re-raised with file context
        raise IngestError(f"{path.name}: invalid metadata: {exc}") from exc


def load_markdown(path: Path) -> RawDocument:
    data, body = _parse_front_matter(path.read_text(encoding="utf-8"), path)
    return RawDocument(meta=_build_meta(data, path), text=body, path=path)


# Running headers and footers that pypdf returns as text on every page of an EU Official Journal PDF.
_NOISE = [
    re.compile(r"^.{0,40}Official Journal of the European Union.{0,40}$", re.IGNORECASE),
    re.compile(r"^ELI:\s*http\S+(\s+\d+/\d+)?$"),
    re.compile(r"^OJ L,\s*\d{1,2}\.\d{1,2}\.\d{4}(\s+EN)?$"),
    re.compile(r"^(EN|\d+/\d+)$"),
]
_ARTICLE = re.compile(r"^Article\s+(\d+)([a-z]?)$")
_NUMBERED = re.compile(r"^(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\.?\s+([A-Z][^\n]{2,150})$")
# Annex headings. Legal acts print "ANNEX I" in capitals on its own line (cross-references are
# "Annex I" in running text). EBA guidelines print "Annex 1 – Title" with a dash and a title.
_ANNEX_LEGAL = re.compile(r"^ANNEX\s+([IVX]+)$")
_ANNEX_GUIDE = re.compile(r"^Annex\s+(\d+)\s*[–—-]\s*(\S.{2,150})$")
_TOC_LINE = re.compile(r"(\.{4,}|\s\d{1,3})$")  # dot leaders or a trailing page number


def clean_lines(text: str) -> list[str]:
    """Strip page furniture (OJ headers, ELI footers, page counters) and blank lines."""
    lines = [ln.strip() for ln in text.splitlines()]
    return [ln for ln in lines if ln and not any(p.match(ln) for p in _NOISE)]


def _is_title(line: str) -> bool:
    """Article titles are short, capitalised and do not start like a paragraph ('1.', '(a)')."""
    return 0 < len(line) <= 120 and line[0].isupper() and not _ARTICLE.match(line)


def split_articles(lines: list[str]) -> str:
    """'Article N' on its own line, followed by its title, becomes '## Article N Title'.

    'ANNEX I' (capitals, on its own line) after the articles starts an annex section.
    Two checks keep cross-references out ("... as referred to in" / "Article 5" / "(1) ..."
    wrapped onto their own line, or recitals that mention an article):
    - numbering must run in sequence from Article 1 (or repeat the number with a letter, e.g. 8a);
    - the next line must look like a title.
    """
    out: list[str] = []
    last = 0
    i = 0
    while i < len(lines):
        m = _ARTICLE.match(lines[i])
        if m:
            num, suffix = int(m.group(1)), m.group(2)
            in_sequence = num == last + 1 if not suffix else num == last
            title = lines[i + 1] if i + 1 < len(lines) else ""
            if in_sequence and _is_title(title):
                last = num
                out.append(f"\n## Article {num}{suffix} {title}")
                i += 2
                continue
        a = _ANNEX_LEGAL.match(lines[i])
        if a and last > 0:
            title = lines[i + 1] if i + 1 < len(lines) and _is_title(lines[i + 1]) else ""
            out.append(f"\n## Annex {a.group(1)} {title}".rstrip())
            i += 2 if title else 1
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


_TOC_ENTRY = re.compile(r"^(.{3,150}?)\s+\d{1,3}$")


def _toc_titles(lines: list[str]) -> set[str]:
    """Heading titles taken from a table of contents ('3. Implementation 18' -> '3. Implementation')."""
    titles = set()
    for ln in lines[:400]:  # the contents page sits near the start
        m = _TOC_ENTRY.match(ln)
        if m and not ln[0].islower():
            titles.add(m.group(1).strip())
    return titles


def split_numbered(lines: list[str]) -> str:
    """Turn guideline headings into '## ...' sections.

    Three sources of headings:
    - numbered subsections such as '5.2 Assessment of ...';
    - annexes such as 'Annex 1 – Title';
    - any other title listed in the table of contents ('3. Implementation', 'Accompanying
      documents'), matched exactly or as the first line of a title that wraps.
    The table of contents repeats every heading, so only the last occurrence of each is kept,
    and lines with dot leaders or a trailing page number are skipped.
    """
    toc = _toc_titles(lines)
    last_pos: dict[str, int] = {}
    for i, ln in enumerate(lines):
        if _TOC_LINE.search(ln):
            continue
        m = _NUMBERED.match(ln)
        if m:
            last_pos[m.group(1)] = i
            continue
        a = _ANNEX_GUIDE.match(ln)
        if a:
            last_pos[f"annex-{a.group(1)}"] = i
            continue
        hit = ln if ln in toc else next((t for t in toc if len(ln) >= 12 and t.startswith(ln)), None)
        if hit:
            last_pos[f"toc:{hit}"] = i
    heads = set(last_pos.values())
    return "\n".join(f"\n## {ln}" if i in heads else ln for i, ln in enumerate(lines))


def load_pdf(path: Path) -> RawDocument:
    from pypdf import PdfReader

    meta_path = path.with_suffix(".meta.yaml")
    if not meta_path.exists():
        raise IngestError(f"{path.name}: missing sidecar {meta_path.name}")
    data = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
    split_by = data.pop("split_by", "page")
    # Recitals of a legal act explain the articles; they do not bind. Sidecars can list more
    # explanatory sections (background, impact assessment, consultation feedback) as slug regexes.
    explanatory = tuple(data.pop("explanatory_sections", ["preamble"] if split_by == "article" else []))
    pages = [p.extract_text() or "" for p in PdfReader(str(path)).pages]
    if split_by == "article":
        text = split_articles(clean_lines("\n".join(pages)))
    elif split_by == "numbered":
        text = split_numbered(clean_lines("\n".join(pages)))
    elif split_by == "page":
        text = "\n\n".join(f"## Page {i + 1}\n{t}" for i, t in enumerate(pages))
    else:
        raise IngestError(f"{meta_path.name}: unknown split_by '{split_by}'")
    return RawDocument(meta=_build_meta(data, path), text=text, path=path, explanatory=explanatory)


def load_corpus(corpus_dir: Path) -> list[RawDocument]:
    docs: list[RawDocument] = []
    for path in sorted(corpus_dir.rglob("*")):
        if path.suffix == ".md":
            docs.append(load_markdown(path))
        elif path.suffix == ".pdf":
            docs.append(load_pdf(path))
    ids = [d.meta.doc_id for d in docs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise IngestError(f"duplicate doc_id(s): {sorted(dupes)}")
    return docs
