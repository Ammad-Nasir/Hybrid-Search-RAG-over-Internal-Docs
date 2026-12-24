"""Build and load indexes for one chunking strategy.

    python -m rag.indexing --strategy section   # or fixed, or all

Writes data/index/<strategy>.chunks.jsonl (text + metadata, also the BM25 corpus), the local
embedder/vector store, and, with PINECONE_API_KEY set, upserts the same chunks into Pinecone under
namespace=<strategy>.
"""
from __future__ import annotations

import argparse
import json
import time

from .chunking import STRATEGIES, chunk_corpus
from .config import INDEX_DIR, Settings
from .embeddings import LSAEmbedder, PineconeEmbedder
from .ingest import DOCS_JSONL, read_docs, write_docs
from .retrieval import BM25Index, HybridRetriever, LocalReranker, VectorRetriever
from .vectorstore import LocalVectorStore, PineconeVectorStore


def _paths(strategy: str):
    return (INDEX_DIR / f"{strategy}.chunks.jsonl", INDEX_DIR / f"{strategy}.lsa.pkl", INDEX_DIR / f"{strategy}.vectors")


def build(strategy: str, s: Settings) -> dict:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    docs = read_docs() if DOCS_JSONL.exists() else write_docs()
    chunks = chunk_corpus(docs, strategy)
    metas = [{**c.metadata, "text": c.page_content} for c in chunks]
    chunks_p, lsa_p, vec_p = _paths(strategy)
    with chunks_p.open("w") as f:
        for m in metas:
            f.write(json.dumps(m) + "\n")
    t = time.time()
    texts = [m["text"] for m in metas]
    lsa = LSAEmbedder().fit(texts)
    lsa.save(lsa_p)
    store = LocalVectorStore()
    store.upsert([m["chunk_id"] for m in metas], lsa.embed_documents(texts), metas)
    store.save(vec_p)
    info = {"strategy": strategy, "docs": len(docs), "chunks": len(metas), "local_index_s": round(time.time() - t, 1)}
    if s.vector_backend == "pinecone":
        emb = PineconeEmbedder(s.pinecone_embed_model, s.pinecone_embed_dim)
        pstore = PineconeVectorStore(s.pinecone_index, emb.dim, s.pinecone_cloud, s.pinecone_region)
        t = time.time()
        for i in range(0, len(metas), 500):
            part = metas[i:i + 500]
            pstore.upsert([m["chunk_id"] for m in part], emb.embed_documents([m["text"] for m in part]),
                          part, namespace=strategy)
        info["pinecone_upsert_s"] = round(time.time() - t, 1)
    return info


def load_retriever(strategy: str, s: Settings | None = None) -> HybridRetriever:
    s = s or Settings()
    chunks_p, lsa_p, vec_p = _paths(strategy)
    if not chunks_p.exists():
        build(strategy, s)
    metas = [json.loads(l) for l in chunks_p.open()]
    bm25 = BM25Index(metas)
    lsa = LSAEmbedder.load(lsa_p)
    lsa.name = f"lsa-256:{strategy}:{int(lsa_p.stat().st_mtime)}"  # each strategy has its own LSA space
    if s.vector_backend == "pinecone":
        emb = PineconeEmbedder(s.pinecone_embed_model, s.pinecone_embed_dim) if s.embed_backend == "pinecone" else lsa
        store = PineconeVectorStore(s.pinecone_index, emb.dim, s.pinecone_cloud, s.pinecone_region)
    else:
        emb, store = lsa, LocalVectorStore.load(vec_p)
    vector = VectorRetriever(emb, store, namespace=strategy)
    if s.rerank_backend == "cohere":
        from .retrieval import CohereReranker
        reranker = CohereReranker(s.cohere_model)
    else:
        local = LocalVectorStore.load(vec_p)
        reranker = LocalReranker(lsa, bm25, dict(zip(local.ids, local.M)))
    return HybridRetriever(vector, bm25, reranker, s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="all", choices=[*STRATEGIES, "all"])
    a = ap.parse_args()
    st = Settings()
    for name in (STRATEGIES if a.strategy == "all" else [a.strategy]):
        print(build(name, st))
