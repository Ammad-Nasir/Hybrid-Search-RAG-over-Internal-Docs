"""End-to-end RAG pipeline: retrieve -> generate with citations -> verify -> cache."""
from __future__ import annotations

import time

from .cache import Cache, CachedEmbedder, make_key, normalize
from .config import Settings
from .generation import ClaudeGenerator, ExtractiveGenerator, IDK
from .indexing import load_retriever
from .retrieval import SETUPS, Hit
from .verify import ClaudeJudge, LexicalJudge, verify


def _snippet(t: str, n: int = 280) -> str:
    if t.startswith("["):  # drop the section breadcrumb line; the heading is returned separately
        t = t.split("\n", 1)[-1]
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "…"


class RAGPipeline:
    def __init__(self, settings: Settings | None = None, cache: Cache | None = None):
        self.s = settings or Settings()
        self.cache = cache if cache is not None else Cache(self.s.cache_path, self.s.cache_ttl_s)
        self.retrievers = {}
        self._gen = self._judge = None

    def retriever(self, strategy: str):
        if strategy not in self.retrievers:
            r = load_retriever(strategy, self.s)
            r.vector.embedder = CachedEmbedder(r.vector.embedder, self.cache)
            self.retrievers[strategy] = r
        return self.retrievers[strategy]

    @property
    def generator(self):
        if self._gen is None:
            if self.s.llm_backend == "claude":
                self._gen = ClaudeGenerator(self.s.claude_model)
            else:
                r = self.retriever(self.s.strategy)
                self._gen = ExtractiveGenerator(r.reranker.embedder if hasattr(r.reranker, "embedder") else r.vector.embedder,
                                                r.bm25.bm25.idf)
        return self._gen

    @property
    def judge(self):
        if self._judge is None:
            self._judge = ClaudeJudge(self.s.claude_judge_model) if self.s.llm_backend == "claude" else LexicalJudge()
        return self._judge

    def retrieve(self, question: str, setup: str = "hybrid_rerank", strategy: str | None = None, k: int | None = None) -> list[Hit]:
        return self.retriever(strategy or self.s.strategy).retrieve(question, setup, k or self.s.top_k)

    def answer(self, question: str, setup: str = "hybrid_rerank", strategy: str | None = None,
               k: int | None = None, verify_claims: bool = True, use_cache: bool = True,
               hits: list[Hit] | None = None) -> dict:
        assert setup in SETUPS, setup
        strategy, k = strategy or self.s.strategy, k or self.s.top_k
        key = make_key("answer", normalize(question), setup, strategy, k, verify_claims, self.s.describe())
        if use_cache and (hit := self.cache.get(key)) is not None:
            return {**hit, "cached": True}
        t0 = time.perf_counter()
        hits = hits[:k] if hits is not None else self.retrieve(question, setup, strategy, k)
        t1 = time.perf_counter()
        raw = self.generator.generate(question, hits)
        t2 = time.perf_counter()
        ver = verify(raw, hits, self.judge, self.s.min_supported_fraction) if verify_claims else \
            {"answer": raw, "abstained": raw.strip().rstrip(".").lower() == IDK.lower(), "claims": [], "reason": "not verified"}
        t3 = time.perf_counter()
        out = {
            "question": question, "answer": ver["answer"], "abstained": ver["abstained"],
            "raw_answer": raw, "verification": {k_: ver.get(k_) for k_ in ("reason", "supported_fraction", "claims")},
            "sources": [{"n": i, "chunk_id": h.id, "title": h.meta["title"], "heading": h.meta["heading"],
                         "url": h.meta["url"], "doc_id": h.meta["doc_id"], "score": round(h.score, 4),
                         "ranks": h.ranks, "snippet": _snippet(h.text)} for i, h in enumerate(hits, 1)],
            "config": {**self.s.describe(), "setup": setup, "strategy": strategy, "k": k},
            "timings_ms": {"retrieve": round((t1 - t0) * 1e3, 1), "generate": round((t2 - t1) * 1e3, 1),
                           "verify": round((t3 - t2) * 1e3, 1)},
            "cached": False,
        }
        if use_cache:
            self.cache.set(key, out)
        return out
