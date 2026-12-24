"""Load and clean the Kubernetes "Concepts" docs (Hugo Markdown) into plain-Markdown documents.

Each document keeps: doc_id (path relative to the corpus root), title, section (top-level folder),
url (kubernetes.io URL), and the cleaned text. Character offsets used by chunkers refer to this
cleaned text, so evaluation evidence spans are matched against the same string.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

CORPUS_ROOT = Path(__file__).resolve().parent.parent / "data" / "raw_concepts"
DOCS_JSONL = Path(__file__).resolve().parent.parent / "data" / "docs.jsonl"
WORDS_PER_PAGE = 500  # conventional printed-page estimate


@dataclass
class Doc:
    doc_id: str
    title: str
    section: str
    url: str
    text: str


_FRONT = re.compile(r"^---\n(.*?)\n---\n", re.S)
_TITLE = re.compile(r"^title:\s*[\"']?(.*?)[\"']?\s*$", re.M)


def _clean(body: str) -> str:
    s = body
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    # "What's next" sections are lists of links to other pages: drop them (always the last section)
    s = re.sub(r"\n#+\s*\{\{%\s*heading \"whatsnext\"\s*%\}\}.*\Z", "\n", s, flags=re.S)
    # glossary tooltips -> their visible text
    s = re.sub(r"\{\{<\s*glossary_tooltip[^>]*?text=\"([^\"]*)\"[^>]*>\}\}", r"\1", s)
    s = re.sub(r"\{\{<\s*glossary_tooltip[^>]*?term_id=\"([^\"]*)\"[^>]*>\}\}", lambda m: m.group(1).replace("-", " "), s)
    s = re.sub(r"\{\{%\s*heading \"whatsnext\"\s*%\}\}", "What's next", s)
    s = re.sub(r"\{\{%\s*heading \"([^\"]*)\"\s*%\}\}", r"\1", s)
    s = re.sub(r"\{\{<\s*skew [^>]*>\}\}", "", s)
    s = re.sub(r"\{\{<\s*param [^>]*>\}\}", "", s)
    s = re.sub(r"\{\{<\s*feature-state\s+for_k8s_version=\"([^\"]*)\"\s+state=\"([^\"]*)\"\s*>\}\}",
               r"(Feature state: Kubernetes \1 [\2])", s)
    s = re.sub(r"\{\{<\s*feature-state\s+feature_gate_name=\"([^\"]*)\"\s*>\}\}", r"(Feature gate: \1)", s)
    s = re.sub(r"\{\{%\s*code_sample[^%]*file=\"([^\"]*)\"[^%]*%\}\}", r"(code sample: \1)", s)
    s = re.sub(r"\{\{<\s*figure[^>]*caption=\"([^\"]*)\"[^>]*>\}\}", r"(Figure: \1)", s)
    # every other shortcode open/close tag is dropped, content kept
    s = re.sub(r"\{\{[<%].*?[>%]\}\}", "", s, flags=re.S)
    # links / images -> text
    s = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"<[^>\n]+>", "", s)  # stray inline HTML
    s = re.sub(r"[ \t]*\{#[^}\n]*\}", "", s)  # heading anchors
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def load_docs(root: Path = CORPUS_ROOT) -> list[Doc]:
    docs = []
    for p in sorted(root.rglob("*.md")):
        raw = p.read_text(encoding="utf-8")
        m = _FRONT.match(raw)
        front, body = (m.group(1), raw[m.end():]) if m else ("", raw)
        t = _TITLE.search(front)
        title = t.group(1).strip() if t else p.stem
        rel = p.relative_to(root).as_posix()
        text = _clean(body)
        if len(text.split()) < 40:  # index pages that only list children
            continue
        slug = rel[:-3].replace("/_index", "")
        section = rel.split("/")[0] if "/" in rel else "concepts"
        docs.append(Doc(rel, title, section, f"https://kubernetes.io/docs/concepts/{slug}/", f"# {title}\n\n{text}"))
    return docs


def write_docs(path: Path = DOCS_JSONL) -> list[Doc]:
    docs = load_docs()
    with path.open("w") as f:
        for d in docs:
            f.write(json.dumps(asdict(d)) + "\n")
    return docs


def read_docs(path: Path = DOCS_JSONL) -> list[Doc]:
    return [Doc(**json.loads(l)) for l in path.open()]


if __name__ == "__main__":
    docs = write_docs()
    words = sum(len(d.text.split()) for d in docs)
    print(f"{len(docs)} documents, {words:,} words ~ {words // WORDS_PER_PAGE} pages")
