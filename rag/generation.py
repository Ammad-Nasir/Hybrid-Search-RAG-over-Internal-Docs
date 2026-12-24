"""Answer generation with inline citations.

ClaudeGenerator     - Claude through LangChain (langchain-anthropic). Sources are numbered [1]..[k];
                      every sentence must end with the source numbers that support it.
ExtractiveGenerator - offline stand-in: picks the sentences from the retrieved chunks that best match
                      the question and cites the chunk each came from. Abstains when nothing matches
                      well. It cannot synthesise or paraphrase, so it is a floor, not a substitute.
"""
from __future__ import annotations

import re

import numpy as np

from .retrieval import Hit, tokenize

IDK = "I don't know"

SYSTEM = """You answer questions about Kubernetes using ONLY the numbered sources provided.
Rules:
- Write 1-5 short sentences. End EVERY sentence with the source numbers that support it, like [2] or [1][3].
- Only state what a cited source explicitly says. Do not add background knowledge, even if you are sure.
- If the sources do not contain the answer, reply with exactly: I don't know
- No preamble, no headings, no bullet points."""


def format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] ({h.meta['title']} — {h.meta['heading']})\n{h.text}" for i, h in enumerate(hits, 1))


class ClaudeGenerator:
    name = "claude"

    def __init__(self, model: str):
        from langchain_anthropic import ChatAnthropic
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM),
            ("human", "Sources:\n\n{sources}\n\nQuestion: {question}"),
        ])
        self.chain = prompt | ChatAnthropic(model=model, temperature=0, max_tokens=600) | StrOutputParser()
        self.model = model

    def generate(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return IDK
        return self.chain.invoke({"sources": format_sources(hits), "question": question}).strip()


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z`(\"'])")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)  # code blocks are not claims
    text = re.sub(r"^\[[^\]\n]*\]\n", "", text)          # section breadcrumb line
    text = re.sub(r"^#+ .*$", "", text, flags=re.M)      # headings
    text = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "\x00\x01", text, flags=re.M)  # list items start new sentences
    text = re.sub(r"\n\s*\n", "\x00", text)                                    # so do paragraphs
    text = re.sub(r"\s*\n\s*", " ", text)
    out: list[str] = []
    intro = False  # previous sentence ended with ":" -> fold the following list items into it
    for block in text.split("\x00"):
        is_item = block.startswith("\x01")
        block = block.lstrip("\x01").strip()
        if not block:
            continue
        if intro and is_item and out:
            prev = out[-1].rstrip(";")
            out[-1] = f"{prev}{' ' if prev.endswith(':') else '; '}{block.rstrip('.')};"
            continue
        sents = [x.strip() for x in _SENT.split(block) if x.strip()]
        out += sents
        intro = bool(sents) and sents[-1].endswith(":")
    return [x.rstrip(";") + ("." if x.endswith(";") else "") for x in out if len(x.split()) >= 4]


class ExtractiveGenerator:
    name = "extractive"

    def __init__(self, embedder, idf: dict, max_sentences: int = 3, min_score: float = 0.45):
        self.emb, self.idf = embedder, idf
        self.max_sentences, self.min_score = max_sentences, min_score

    def _score(self, q_terms: list[str], dense: float, sent: str) -> float:
        st = set(tokenize(sent))
        w = {t: max(self.idf.get(t, 0.0), 0.1) for t in set(q_terms)}
        cov = sum(v for t, v in w.items() if t in st) / (sum(w.values()) or 1)
        return 0.7 * cov + 0.3 * max(dense, 0.0)

    def generate(self, question: str, hits: list[Hit]) -> str:
        q_terms = tokenize(question)
        qv = self.emb.embed_query(question)
        sents = [(ci, si, s) for ci, h in enumerate(hits, 1) for si, s in enumerate(split_sentences(h.text))]
        if not sents:
            return IDK
        dense = self.emb.embed_documents([s for _, _, s in sents]) @ qv
        # earlier (higher-ranked) chunks get a small prior
        cands = [(self._score(q_terms, float(d), s) - 0.01 * ci, ci, si, s) for (ci, si, s), d in zip(sents, dense)]
        cands.sort(key=lambda c: -c[0])
        if not cands or cands[0][0] < self.min_score:
            return IDK
        picked, seen = [], set()
        for sc, ci, si, s in cands:
            if sc < max(self.min_score, cands[0][0] - 0.25) or len(picked) == self.max_sentences:
                break
            key = s.lower()[:80]
            if key in seen:
                continue
            seen.add(key)
            picked.append((ci, si, s))
        picked.sort(key=lambda p: (p[0], p[1]))  # keep document order for readability
        return " ".join(f"{s.rstrip()} [{ci}]" for ci, si, s in picked)
