"""Two-tier cache: in-process LRU with TTL in front of a SQLite table that survives restarts.

Used for (a) full answers keyed by normalised question + pipeline config and (b) query embeddings,
which is where the paid API calls are (Pinecone Inference, Cohere, Claude).
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path


def normalize(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", "", q.lower())).strip()


def make_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


class Cache:
    def __init__(self, path: Path | None, ttl_s: int = 3600, max_items: int = 2048):
        self.ttl, self.max = ttl_s, max_items
        self.mem: OrderedDict[str, tuple[float, object]] = OrderedDict()
        self.lock = threading.Lock()
        self.hits = self.misses = 0
        self.db = None
        if path:
            self.db = sqlite3.connect(str(path), check_same_thread=False)
            self.db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, t REAL, v TEXT)")

    def get(self, key: str):
        now = time.time()
        with self.lock:
            if key in self.mem:
                t, v = self.mem[key]
                if now - t < self.ttl:
                    self.mem.move_to_end(key)
                    self.hits += 1
                    return v
                del self.mem[key]
            if self.db:
                row = self.db.execute("SELECT t, v FROM cache WHERE k=?", (key,)).fetchone()
                if row and now - row[0] < self.ttl:
                    v = json.loads(row[1])
                    self._put_mem(key, row[0], v)
                    self.hits += 1
                    return v
            self.misses += 1
            return None

    def _put_mem(self, key, t, v):
        self.mem[key] = (t, v)
        self.mem.move_to_end(key)
        while len(self.mem) > self.max:
            self.mem.popitem(last=False)

    def set(self, key: str, value) -> None:
        now = time.time()
        with self.lock:
            self._put_mem(key, now, value)
            if self.db:
                self.db.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)", (key, now, json.dumps(value)))
                self.db.commit()

    def clear(self):
        with self.lock:
            self.mem.clear()
            if self.db:
                self.db.execute("DELETE FROM cache")
                self.db.commit()

    def stats(self) -> dict:
        n = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses, "hit_rate": round(self.hits / n, 3) if n else 0.0,
                "memory_items": len(self.mem), "ttl_s": self.ttl}


class CachedEmbedder:
    """Wraps any embedder so repeated queries skip the embedding call."""

    def __init__(self, inner, cache: Cache):
        self.inner, self.cache = inner, cache
        self.name, self.dim = getattr(inner, "name", "embedder"), getattr(inner, "dim", None)

    def embed_query(self, text: str):
        import numpy as np
        k = make_key("emb", self.name, text)
        v = self.cache.get(k)
        if v is None:
            v = self.inner.embed_query(text).tolist()
            self.cache.set(k, v)
        return np.asarray(v, dtype=np.float32)

    def embed_documents(self, texts):
        return self.inner.embed_documents(texts)
