"""FastAPI service.

    uvicorn rag.api:app --port 8000      then open http://localhost:8000

POST /ask        question -> verified, cited answer (cached)
POST /retrieve   question -> ranked chunks for any of the four setups
GET  /health, /config, /stats      DELETE /cache
GET  /           chat UI
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .pipeline import RAGPipeline

STATIC = Path(__file__).resolve().parent.parent / "static"
Setup = Literal["vector", "bm25", "hybrid", "hybrid_rerank"]
Strategy = Literal["fixed", "section"]

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    p = RAGPipeline()
    for st in ("fixed", "section"):  # load both indexes up front so the first request is fast
        p.retriever(st)
    state["pipe"] = p
    yield


app = FastAPI(title="Kubernetes Docs RAG", version="1.0", lifespan=lifespan)


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    setup: Setup = "hybrid_rerank"
    strategy: Strategy | None = None
    k: int = Field(5, ge=1, le=20)
    verify: bool = True
    use_cache: bool = True


class RetrieveIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    setup: Setup = "hybrid_rerank"
    strategy: Strategy | None = None
    k: int = Field(10, ge=1, le=50)


@app.get("/health")
def health():
    return {"status": "ok" if "pipe" in state else "loading"}


@app.get("/config")
def config():
    p: RAGPipeline = state["pipe"]
    return {**p.s.describe(), "top_k": p.s.top_k, "rrf_k": p.s.rrf_k, "rerank_pool": p.s.rerank_pool,
            "candidates_per_retriever": p.s.candidates_per_retriever}


@app.post("/ask")
async def ask(body: AskIn):
    p: RAGPipeline = state["pipe"]
    try:
        return await run_in_threadpool(p.answer, body.question, body.setup, body.strategy, body.k,
                                       body.verify, body.use_cache)
    except Exception as e:  # upstream API failures surface as 502, not a stack trace
        raise HTTPException(502, f"{type(e).__name__}: {e}")


@app.post("/retrieve")
async def retrieve(body: RetrieveIn):
    p: RAGPipeline = state["pipe"]
    hits = await run_in_threadpool(p.retrieve, body.question, body.setup, body.strategy, body.k)
    return {"question": body.question, "setup": body.setup,
            "hits": [{"rank": i, "chunk_id": h.id, "score": round(h.score, 4), "ranks": h.ranks,
                      "title": h.meta["title"], "heading": h.meta["heading"], "url": h.meta["url"],
                      "text": h.text} for i, h in enumerate(hits, 1)]}


@app.get("/stats")
def stats():
    return {"cache": state["pipe"].cache.stats()}


@app.delete("/cache")
def clear_cache():
    state["pipe"].cache.clear()
    return {"cleared": True}


@app.get("/")
def ui():
    return FileResponse(STATIC / "index.html")
