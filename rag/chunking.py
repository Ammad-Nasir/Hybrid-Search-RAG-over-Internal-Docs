"""Two chunking strategies, both producing LangChain Documents with metadata and char offsets.

* fixed    - LangChain RecursiveCharacterTextSplitter, 1,000 chars with 150 overlap. Ignores structure.
* section  - Markdown-header-aware: split at ##/### headings, prepend the heading breadcrumb to each
             chunk ("Pods > Pod lifecycle > Container probes"), and only sub-split sections longer than
             1,500 chars (recursive, 200 overlap). Tiny sections are merged into the following one.

Offsets (`start`, `end`) index into the cleaned document text, so evaluation evidence spans can be
matched to chunks independent of the strategy.
"""
from __future__ import annotations

import hashlib
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .ingest import Doc

STRATEGIES = ("fixed", "section")


def _meta(doc: Doc, strategy: str, i: int, start: int, end: int, heading: str) -> dict:
    cid = hashlib.sha1(f"{strategy}:{doc.doc_id}:{start}".encode()).hexdigest()[:16]
    return {"chunk_id": cid, "doc_id": doc.doc_id, "title": doc.title, "section": doc.section,
            "url": doc.url, "heading": heading, "strategy": strategy, "chunk_index": i,
            "start": start, "end": end}


def chunk_fixed(doc: Doc, size: int = 1000, overlap: int = 150) -> list[Document]:
    sp = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, add_start_index=True)
    out = []
    for i, d in enumerate(sp.create_documents([doc.text])):
        st = d.metadata["start_index"]
        out.append(Document(page_content=d.page_content,
                            metadata=_meta(doc, "fixed", i, st, st + len(d.page_content), doc.title)))
    return out


_HEAD = re.compile(r"^(#{1,3})\s+(.+?)\s*$", re.M)


def _sections(text: str) -> list[tuple[int, int, str]]:
    """(start, end, breadcrumb) for every heading-delimited section, skipping code fences."""
    fences = [m.span() for m in re.finditer(r"```.*?```", text, re.S)]
    in_fence = lambda pos: any(a <= pos < b for a, b in fences)
    heads = [m for m in _HEAD.finditer(text) if not in_fence(m.start())]
    crumbs: dict[int, str] = {}
    bounds = []
    for j, m in enumerate(heads):
        level, name = len(m.group(1)), m.group(2).strip("# ")
        crumbs[level] = name
        for deeper in [k for k in crumbs if k > level]:
            del crumbs[deeper]
        end = heads[j + 1].start() if j + 1 < len(heads) else len(text)
        bounds.append((m.start(), end, " > ".join(crumbs[k] for k in sorted(crumbs))))
    if not heads or heads[0].start() > 0:
        bounds.insert(0, (0, heads[0].start() if heads else len(text), ""))
    return bounds


def chunk_section(doc: Doc, max_size: int = 1500, min_size: int = 200, overlap: int = 200) -> list[Document]:
    secs = _sections(doc.text)
    merged: list[list] = []
    for st, en, crumb in secs:  # merge tiny sections (e.g. a bare heading) forward
        if merged and (merged[-1][1] - merged[-1][0]) < min_size:
            # breadcrumb follows whichever part carries more text
            if (en - st) > (merged[-1][1] - merged[-1][0]) or not merged[-1][2]:
                merged[-1][2] = crumb
            merged[-1][1] = en
        else:
            merged.append([st, en, crumb])
    sp = RecursiveCharacterTextSplitter(chunk_size=max_size, chunk_overlap=overlap, add_start_index=True)
    out: list[Document] = []
    for st, en, crumb in merged:
        body = doc.text[st:en]
        if not body.strip():
            continue
        crumb = crumb or doc.title
        crumb = crumb if crumb.startswith(doc.title) else f"{doc.title} > {crumb}"
        pieces = [(0, body)] if len(body) <= max_size else [
            (d.metadata["start_index"], d.page_content) for d in sp.create_documents([body])]
        for off, piece in pieces:
            a = st + off
            out.append(Document(page_content=f"[{crumb}]\n{piece.strip()}",
                                metadata=_meta(doc, "section", len(out), a, a + len(piece), crumb)))
    return out


def chunk_corpus(docs: list[Doc], strategy: str) -> list[Document]:
    fn = {"fixed": chunk_fixed, "section": chunk_section}[strategy]
    return [c for d in docs for c in fn(d)]
