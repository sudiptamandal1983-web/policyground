"""Load documents and their version metadata from the corpus folder.

Supported inputs:
- Markdown with a YAML front-matter block (metadata) and '#'/'##' headings.
- PDF with a sidecar '<name>.meta.yaml' file holding the same metadata.
  (Phase 2: swap pypdf for Azure Document Intelligence for tables and layout.)

Documents without effective dates are rejected: version-aware retrieval depends on them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from policyground.models import DocumentMeta


@dataclass
class RawDocument:
    meta: DocumentMeta
    text: str          # markdown-like text with headings
    path: Path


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


def load_pdf(path: Path) -> RawDocument:
    from pypdf import PdfReader

    meta_path = path.with_suffix(".meta.yaml")
    if not meta_path.exists():
        raise IngestError(f"{path.name}: missing sidecar {meta_path.name}")
    data = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
    pages = [p.extract_text() or "" for p in PdfReader(str(path)).pages]
    text = "\n\n".join(f"## Page {i + 1}\n{t}" for i, t in enumerate(pages))
    return RawDocument(meta=_build_meta(data, path), text=text, path=path)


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
