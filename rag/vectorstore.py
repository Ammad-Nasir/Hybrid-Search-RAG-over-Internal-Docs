"""Vector stores: Pinecone serverless (one namespace per chunking strategy) and a local NumPy stand-in.

Both store the chunk text and metadata alongside the vector, so a query returns everything needed
to build the prompt and the citations.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

META_KEYS = ("chunk_id", "doc_id", "title", "section", "url", "heading", "strategy", "chunk_index", "start", "end")


def _match(meta: dict, flt: dict | None) -> bool:
    if not flt:
        return True
    for k, cond in flt.items():
        v = meta.get(k)
        if isinstance(cond, dict):
            if "$eq" in cond and v != cond["$eq"]:
                return False
            if "$in" in cond and v not in cond["$in"]:
                return False
        elif v != cond:
            return False
    return True


class LocalVectorStore:
    """Exact cosine search over an in-memory matrix. Mirrors the Pinecone upsert/query calls."""

    def __init__(self):
        self.ids: list[str] = []
        self.meta: list[dict] = []
        self.M: np.ndarray | None = None

    def upsert(self, ids, vectors, metadata, namespace: str = ""):
        self.ids += list(ids)
        self.meta += list(metadata)
        V = np.asarray(vectors, dtype=np.float32)
        self.M = V if self.M is None else np.vstack([self.M, V])

    def query(self, vector, top_k: int = 10, filter: dict | None = None, namespace: str = "") -> list[tuple[dict, float]]:
        s = self.M @ np.asarray(vector, dtype=np.float32)
        order = np.argsort(-s)
        out = []
        for i in order:
            if _match(self.meta[i], filter):
                out.append((self.meta[i], float(s[i])))
                if len(out) == top_k:
                    break
        return out

    def save(self, path: Path):
        np.save(path.with_suffix(".npy"), self.M)
        path.with_suffix(".json").write_text(json.dumps({"ids": self.ids, "meta": self.meta}))

    @classmethod
    def load(cls, path: Path) -> "LocalVectorStore":
        s = cls()
        s.M = np.load(path.with_suffix(".npy"))
        d = json.loads(path.with_suffix(".json").read_text())
        s.ids, s.meta = d["ids"], d["meta"]
        return s


class PineconeVectorStore:
    def __init__(self, index_name: str, dim: int, cloud: str = "aws", region: str = "us-east-1"):
        from pinecone import Pinecone, ServerlessSpec
        pc = Pinecone()
        if not pc.has_index(index_name):
            pc.create_index(name=index_name, dimension=dim, metric="cosine",
                            spec=ServerlessSpec(cloud=cloud, region=region))
            while True:
                st = pc.describe_index(index_name).status
                if (st.get("ready") if isinstance(st, dict) else getattr(st, "ready", False)):
                    break
                time.sleep(1)
        self.index = pc.Index(index_name)

    def upsert(self, ids, vectors, metadata, namespace: str = "", batch: int = 100):
        recs = [{"id": i, "values": np.asarray(v).tolist(), "metadata": m} for i, v, m in zip(ids, vectors, metadata)]
        for k in range(0, len(recs), batch):
            self.index.upsert(vectors=recs[k:k + batch], namespace=namespace)

    def query(self, vector, top_k: int = 10, filter: dict | None = None, namespace: str = "") -> list[tuple[dict, float]]:
        res = self.index.query(vector=np.asarray(vector).tolist(), top_k=top_k, filter=filter,
                               include_metadata=True, namespace=namespace)
        return [(dict(m.metadata), float(m.score)) for m in res.matches]
