"""Runtime configuration. Every external service has a local stand-in behind the same interface.

Backends are picked per component from environment variables; "auto" uses the real service when its
API key is present and the local stand-in otherwise.

    EMBED_BACKEND   auto | pinecone | local      (Pinecone Inference llama-text-embed-v2  vs. LSA)
    VECTOR_BACKEND  auto | pinecone | local      (Pinecone serverless index vs. NumPy matrix)
    RERANK_BACKEND  auto | cohere   | local      (Cohere rerank-v3.5 vs. feature reranker)
    LLM_BACKEND     auto | claude   | extractive (Claude via LangChain vs. extractive cited answers)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
INDEX_DIR = DATA / "index"


def _pick(var: str, real: str, local: str, *keys: str) -> str:
    v = os.getenv(var, "auto").lower()
    if v == "auto":
        return real if any(os.getenv(k) for k in keys) else local
    return v


@dataclass
class Settings:
    strategy: str = field(default_factory=lambda: os.getenv("CHUNK_STRATEGY", "section"))
    embed_backend: str = field(default_factory=lambda: _pick("EMBED_BACKEND", "pinecone", "local", "PINECONE_API_KEY"))
    vector_backend: str = field(default_factory=lambda: _pick("VECTOR_BACKEND", "pinecone", "local", "PINECONE_API_KEY"))
    rerank_backend: str = field(default_factory=lambda: _pick("RERANK_BACKEND", "cohere", "local", "COHERE_API_KEY", "CO_API_KEY"))
    llm_backend: str = field(default_factory=lambda: _pick("LLM_BACKEND", "claude", "extractive", "ANTHROPIC_API_KEY"))

    pinecone_index: str = field(default_factory=lambda: os.getenv("PINECONE_INDEX", "k8s-concepts-rag"))
    pinecone_cloud: str = field(default_factory=lambda: os.getenv("PINECONE_CLOUD", "aws"))
    pinecone_region: str = field(default_factory=lambda: os.getenv("PINECONE_REGION", "us-east-1"))
    pinecone_embed_model: str = "llama-text-embed-v2"
    pinecone_embed_dim: int = 1024
    cohere_model: str = field(default_factory=lambda: os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5"))
    claude_model: str = field(default_factory=lambda: os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"))
    claude_judge_model: str = field(default_factory=lambda: os.getenv("CLAUDE_JUDGE_MODEL", "claude-haiku-5-5"))

    # retrieval
    candidates_per_retriever: int = 50   # depth pulled from each retriever before fusion
    rrf_k: int = 60
    rerank_pool: int = 30                # fused candidates sent to the reranker
    top_k: int = 5                       # chunks given to the generator

    # verification
    min_supported_fraction: float = 0.5  # below this the whole answer becomes "I don't know"

    cache_ttl_s: int = 3600
    cache_path: Path = DATA / "cache.sqlite"

    def describe(self) -> dict:
        return {"strategy": self.strategy, "embed": self.embed_backend, "vector_store": self.vector_backend,
                "rerank": self.rerank_backend, "llm": self.llm_backend}
