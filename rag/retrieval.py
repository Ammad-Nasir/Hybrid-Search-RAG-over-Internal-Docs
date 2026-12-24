"""Retrievers (vector, BM25), reciprocal rank fusion, and rerankers.

Every retriever returns ranked lists of `Hit`s; `HybridRetriever` exposes the four evaluated setups:
    vector | bm25 | hybrid (RRF) | hybrid_rerank (RRF -> reranker -> top k)
`RAGRetriever` wraps it as a LangChain BaseRetriever so it can drop into LCEL chains.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

SETUPS = ("vector", "bm25", "hybrid", "hybrid_rerank")

STOP = set("""a an and are as at be by can do does for from how i if in into is it its of on or that the
their then there these this to was what when where which who why will with you your should would could
about after all also any been before being both but each than them they those through under until up
use used using via we were while within without""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; identifiers such as `kube-proxy` or `maxSurge` also emit their parts."""
    out = []
    for raw in re.findall(r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*", text):
        low = raw.lower()
        if low in STOP:
            continue
        out.append(low)
        parts = re.split(r"[._/-]|(?<=[a-z])(?=[A-Z])", raw)
        if len(parts) > 1:
            out += [p.lower() for p in parts if p and p.lower() not in STOP]
    return out


@dataclass
class Hit:
    meta: dict
    score: float
    ranks: dict = field(default_factory=dict)  # per-stage ranks, for debugging/analysis

    @property
    def id(self) -> str:
        return self.meta["chunk_id"]

    @property
    def text(self) -> str:
        return self.meta["text"]


class BM25Index:
    def __init__(self, metas: list[dict]):
        self.metas = metas
        self.bm25 = BM25Okapi([tokenize(m["text"]) for m in metas], k1=1.2, b=0.75)

    def search(self, query: str, k: int) -> list[Hit]:
        s = self.bm25.get_scores(tokenize(query))
        idx = np.argsort(-s)[:k]
        return [Hit(self.metas[i], float(s[i])) for i in idx if s[i] > 0]


class VectorRetriever:
    def __init__(self, embedder, store, namespace: str):
        self.embedder, self.store, self.namespace = embedder, store, namespace

    def search(self, query: str, k: int, qvec=None) -> list[Hit]:
        qv = self.embedder.embed_query(query) if qvec is None else qvec
        return [Hit(m, s) for m, s in self.store.query(qv, top_k=k, namespace=self.namespace)]


def rrf(lists: list[list[Hit]], k: int = 60, names=("vector", "bm25")) -> list[Hit]:
    """Reciprocal rank fusion: score(d) = sum_r 1 / (k + rank_r(d)), ranks starting at 1."""
    fused: dict[str, Hit] = {}
    for name, lst in zip(names, lists):
        for r, h in enumerate(lst, 1):
            cur = fused.setdefault(h.id, Hit(h.meta, 0.0))
            cur.score += 1.0 / (k + r)
            cur.ranks[name] = r
    out = sorted(fused.values(), key=lambda h: -h.score)
    for r, h in enumerate(out, 1):
        h.ranks["rrf"] = r
    return out


class CohereReranker:
    name = "cohere"

    def __init__(self, model: str = "rerank-v3.5"):
        import os

        import cohere
        self.co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY") or os.getenv("CO_API_KEY"))
        self.model = model

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        res = self.co.rerank(model=self.model, query=query, top_n=top_n,
                             documents=[f"{h.meta['heading']}\n{h.text}" for h in hits])
        out = []
        for r, item in enumerate(res.results, 1):
            h = hits[item.index]
            out.append(Hit(h.meta, float(item.relevance_score), {**h.ranks, "rerank": r}))
        return out


class LocalReranker:
    """Offline stand-in for a cross-encoder. Scores each (query, chunk) pair on features that a
    first-stage retriever does not combine: query-term coverage, term proximity, heading/title match,
    dense similarity and BM25. Weights were fixed a priori (not fitted on the evaluation set)."""
    name = "local-features"
    W = {"coverage": 2.0, "proximity": 1.0, "heading": 1.0, "dense": 1.5, "bm25": 1.0}

    def __init__(self, embedder, bm25: BM25Index, chunk_vectors: dict | None = None):
        self.embedder, self.bm25 = embedder, bm25
        self.idf = bm25.bm25.idf
        self.vecs = chunk_vectors or {}
        self._row = {m["chunk_id"]: i for i, m in enumerate(bm25.metas)}

    def _features(self, q_terms: list[str], qv, h: Hit, bm25_max: float, bm25_s: float) -> dict:
        toks = tokenize(h.text)
        tset = set(toks)
        uq = list(dict.fromkeys(q_terms))
        w = {t: max(self.idf.get(t, 0.0), 0.1) for t in uq}
        tot = sum(w.values()) or 1.0
        coverage = sum(w[t] for t in uq if t in tset) / tot
        # proximity: smallest window (in tokens) covering the matched query terms
        pos = [i for i, t in enumerate(toks) if t in w]
        prox = 0.0
        matched = {toks[i] for i in pos}
        if len(matched) >= 2:
            need, best, cnt, left = len(matched), 10 ** 9, {}, 0
            for right in range(len(pos)):
                cnt[toks[pos[right]]] = cnt.get(toks[pos[right]], 0) + 1
                while len(cnt) == need:
                    best = min(best, pos[right] - pos[left] + 1)
                    t = toks[pos[left]]
                    cnt[t] -= 1
                    if not cnt[t]:
                        del cnt[t]
                    left += 1
            prox = need / best
        htoks = set(tokenize(h.meta.get("heading", "") + " " + h.meta.get("title", "")))
        heading = sum(w[t] for t in uq if t in htoks) / tot
        dv = self.vecs[h.id] if h.id in self.vecs else self.embedder.embed_query(h.text)
        dense = float(np.dot(qv, dv)) if qv is not None else 0.0
        return {"coverage": coverage, "proximity": prox, "heading": heading, "dense": dense,
                "bm25": bm25_s / bm25_max if bm25_max else 0.0}

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        q_terms = tokenize(query)
        qv = self.embedder.embed_query(query)
        rows = [self._row.get(h.id) for h in hits]
        sc = self.bm25.bm25.get_batch_scores(q_terms, [r for r in rows if r is not None])
        it = iter(sc)
        bm = [float(next(it)) if r is not None else 0.0 for r in rows]
        mx = max(bm) if bm else 0.0
        scored = []
        for h, b in zip(hits, bm):
            f = self._features(q_terms, qv, h, mx, b)
            scored.append(Hit(h.meta, sum(self.W[k] * v for k, v in f.items()), dict(h.ranks)))
        scored.sort(key=lambda h: -h.score)
        for r, h in enumerate(scored, 1):
            h.ranks["rerank"] = r
        return scored[:top_n]


class HybridRetriever:
    def __init__(self, vector: VectorRetriever, bm25: BM25Index, reranker, settings):
        self.vector, self.bm25, self.reranker, self.s = vector, bm25, reranker, settings

    def retrieve(self, query: str, setup: str = "hybrid_rerank", k: int | None = None, qvec=None) -> list[Hit]:
        k = k or self.s.top_k
        n = self.s.candidates_per_retriever
        if setup == "vector":
            return self.vector.search(query, k, qvec)
        if setup == "bm25":
            return self.bm25.search(query, k)
        fused = rrf([self.vector.search(query, n, qvec), self.bm25.search(query, n)], k=self.s.rrf_k)
        if setup == "hybrid":
            return fused[:k]
        if setup == "hybrid_rerank":
            return self.reranker.rerank(query, fused[: self.s.rerank_pool], top_n=k)
        raise ValueError(setup)


class RAGRetriever(BaseRetriever):
    """LangChain adapter: `RAGRetriever(hybrid=..., setup="hybrid_rerank").invoke("question")`."""
    hybrid: object
    setup: str = "hybrid_rerank"
    k: int = 5

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [Document(page_content=h.text, metadata={**{k: v for k, v in h.meta.items() if k != "text"},
                                                        "score": h.score, "ranks": h.ranks})
                for h in self.hybrid.retrieve(query, self.setup, self.k)]
