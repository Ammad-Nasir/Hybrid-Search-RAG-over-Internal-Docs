"""Embedding backends.

PineconeEmbedder - Pinecone Inference (llama-text-embed-v2, 1024-d), asymmetric passage/query inputs.
LSAEmbedder      - local stand-in: TF-IDF (uni+bigrams) -> TruncatedSVD(256) -> L2 norm, fitted on the
                   corpus chunks. It captures co-occurrence semantics (synonyms, related terms) without
                   any network access, but it is far weaker than a neural embedding model.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np


class LSAEmbedder:
    name = "lsa-256"

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.vec = None
        self.svd = None

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_df=0.5,
                                   stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9]+\b")
        X = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(self.dim, random_state=0).fit(X)
        return self

    def _embed(self, texts: list[str]) -> np.ndarray:
        Z = self.svd.transform(self.vec.transform(texts))
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]

    def save(self, path: Path):
        path.write_bytes(pickle.dumps((self.dim, self.vec, self.svd)))

    @classmethod
    def load(cls, path: Path) -> "LSAEmbedder":
        e = cls()
        e.dim, e.vec, e.svd = pickle.loads(path.read_bytes())
        return e


class PineconeEmbedder:
    def __init__(self, model: str = "llama-text-embed-v2", dim: int = 1024, batch: int = 96):
        from pinecone import Pinecone
        self.pc = Pinecone()  # reads PINECONE_API_KEY
        self.model, self.dim, self.batch = model, dim, batch
        self.name = model

    def _embed(self, texts: list[str], input_type: str) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch):
            for attempt in range(5):
                try:
                    res = self.pc.inference.embed(model=self.model, inputs=texts[i:i + self.batch],
                                                  parameters={"input_type": input_type, "truncate": "END",
                                                              "dimension": self.dim})
                    out.extend(r["values"] for r in res.data)
                    break
                except Exception:  # rate limits on the free tier
                    if attempt == 4:
                        raise
                    time.sleep(2 ** attempt)
        return np.asarray(out, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "passage")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "query")[0]
