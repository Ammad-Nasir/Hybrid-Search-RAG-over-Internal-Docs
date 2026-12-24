# k8s-rag: hybrid retrieval, reranking and verified citations

A RAG service over the Kubernetes *Concepts* documentation (185 pages, ~558 printed pages). It combines:
- vector search (Pinecone) and BM25, fused with reciprocal rank fusion;
- reranking (Cohere), keeping the top k;
- answers from Claude with inline `[n]` citations;
- a verifier that checks every claim against the chunk it cites, and answers **"I don't know"** when the claims are not supported.

FastAPI endpoints, a chat UI, and a two-tier cache are included.

**Results and failure analysis: [RESULTS.md](RESULTS.md).** The numbers there were produced with local stand-ins, because Pinecone, Cohere and Claude were unreachable from the build environment. Read the backend table at the top of that file.

```
                ┌──────────── vector: Pinecone (llama-text-embed-v2) ─┐
question ──────►│                                                    ├─► RRF (k=60) ─► top 30 ─► Cohere rerank ─► top 5
                └──────────── BM25: rank_bm25 over the same chunks ──┘
top 5 ─► Claude (cite every sentence) ─► claim splitter ─► judge each claim vs. ITS cited chunks
      ─► drop unsupported claims ─► nothing / <50% supported?  ─► "I don't know"
```

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env            # add ANTHROPIC_API_KEY, PINECONE_API_KEY, COHERE_API_KEY (or leave blank for local mode)
set -a; . ./.env; set +a
make index                      # clean docs, build both chunkings, upsert to Pinecone if keyed
make serve                      # http://localhost:8000  (chat UI)
make eval                       # 61-question evaluation, 4 setups x 2 chunkings -> results/
make test
```

Each component chooses its backend independently. In `auto` mode (the default), a component uses the real service when that service's key is set, and the local stand-in otherwise. You can force a backend with `EMBED_BACKEND`, `VECTOR_BACKEND`, `RERANK_BACKEND` and `LLM_BACKEND` (see `rag/config.py`). The response from `/config` and the header of the UI show which backends are live.

## API

| Method | Path | Body / notes |
|---|---|---|
| POST | `/ask` | `{"question", "setup": "vector\|bm25\|hybrid\|hybrid_rerank", "strategy": "fixed\|section", "k": 5, "verify": true, "use_cache": true}`. Returns the verified answer, the raw answer, per-claim verdicts, the sources (title, heading, URL, snippet, rank at each stage), timings, and the `cached` flag. |
| POST | `/retrieve` | Ranked chunks for any setup, for debugging retrieval. |
| GET | `/config`, `/health`, `/stats` | `/stats` returns cache hits, misses and hit rate. |
| DELETE | `/cache` | Clears both cache tiers. |
| GET | `/` | Chat UI. Citations are clickable chips that jump to the source, and per-claim checks can be expanded. |

**Caching.** An in-process LRU with a TTL sits in front of a SQLite table that survives restarts (`rag/cache.py`).
- Answers are keyed on the normalised question plus the full pipeline config.
- Query embeddings are cached separately, keyed per embedding model and index.
- A repeated question costs no Pinecone, Cohere or Claude calls.

## Layout

```
rag/ingest.py       Hugo Markdown → clean text (shortcodes, links, anchors, link-only sections)
rag/chunking.py     fixed (RecursiveCharacterTextSplitter) and section-aware chunkers, with char offsets
rag/embeddings.py   PineconeEmbedder (Pinecone Inference) | LSAEmbedder (local)
rag/vectorstore.py  PineconeVectorStore | LocalVectorStore
rag/retrieval.py    BM25, vector retriever, RRF, CohereReranker | LocalReranker, LangChain BaseRetriever adapter
rag/generation.py   ClaudeGenerator (LangChain LCEL) | ExtractiveGenerator
rag/verify.py       claim parsing; ClaudeJudge | LexicalJudge; drop-or-abstain policy
rag/pipeline.py     retrieve → generate → verify → cache
rag/api.py          FastAPI app;  static/index.html  chat UI
eval/build_eval_set.py  55 answerable + 6 unanswerable questions, verbatim evidence validated against the corpus
eval/run_eval.py        recall@5, hit@1, MRR@10, correctness, false IDK, abstention, faithfulness
eval/verifier_test.py   corrupted-claim stress test for the verifier
eval/report.py          tables + paired-bootstrap deltas + failure categories
```

## Data and licence

The corpus is `kubernetes/website` at commit `8a1d8004bb13cdff2193739d6fe8fb1eab850c71`, path `content/en/docs/concepts`. It is © The Kubernetes Authors and licensed CC BY 4.0. A copy is in `data/raw_concepts/`.
