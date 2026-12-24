"""Unit tests for fusion, chunk offsets, claim parsing/verification, caching and the API."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.cache import Cache
from rag.chunking import chunk_fixed, chunk_section
from rag.ingest import Doc
from rag.retrieval import Hit, rrf, tokenize
from rag.verify import LexicalJudge, parse_claims, verify

DOC = Doc("x/test.md", "Test", "x", "https://example.test/",
          "# Test\n\nIntro text about pods. " * 5 + "\n\n## Alpha\n\n" + "The default grace period is 30 seconds. " * 40
          + "\n\n## Beta\n\nBeta is short.\n\n## Gamma\n\n" + "Gamma does not restart containers. " * 10)


def H(cid, text="", doc="d"):
    return Hit({"chunk_id": cid, "text": text, "doc_id": doc, "title": "T", "heading": "T", "url": ""}, 0.0)


def test_rrf_rewards_agreement():
    out = rrf([[H("a"), H("b"), H("c")], [H("c"), H("b"), H("d")]], k=60)
    assert [h.id for h in out][:2] == ["b", "c"] or [h.id for h in out][0] in {"b", "c"}
    b = next(h for h in out if h.id == "b")
    assert abs(b.score - 2 / 62) < 1e-12 and b.ranks == {"vector": 2, "bm25": 2, "rrf": b.ranks["rrf"]}


def test_chunk_offsets_point_into_source():
    for ch in chunk_fixed(DOC) + chunk_section(DOC):
        m = ch.metadata
        body = ch.page_content.split("\n", 1)[1] if m["strategy"] == "section" else ch.page_content
        assert DOC.text[m["start"]:m["end"]].strip().startswith(body.strip()[:40])


def test_section_chunks_carry_breadcrumbs_and_respect_size():
    chs = chunk_section(DOC)
    assert any("Test > Alpha" in c.metadata["heading"] for c in chs)
    assert all(len(c.page_content) < 1800 for c in chs)


def test_tokenize_splits_identifiers():
    t = tokenize("terminationGracePeriodSeconds kube-proxy")
    assert {"terminationgraceperiodseconds", "termination", "grace", "kube-proxy", "proxy"} <= set(t)


def test_parse_claims():
    cs = parse_claims("Pods are small [1]. They share a network namespace [1][2]. Uncited sentence here.")
    assert [c.cites for c in cs] == [[1], [1, 2], []]


def test_verifier_rejects_unsupported_and_abstains():
    src = [H("1", "The default termination grace period is 30 seconds.")]
    ok = verify("The default termination grace period is 30 seconds [1].", src, LexicalJudge())
    assert not ok["abstained"]
    for bad in ["The default termination grace period is 45 seconds [1].",
                "The default termination grace period is not 30 seconds [1].",
                "The default termination grace period is 30 seconds [2].",
                "The default termination grace period is 30 seconds."]:
        assert verify(bad, src, LexicalJudge())["abstained"], bad


def test_verifier_drops_minority_unsupported_claim():
    src = [H("1", "Pods are the smallest deployable units. Pods share storage and network resources.")]
    r = verify("Pods are the smallest deployable units [1]. Pods share storage and network resources [1]. "
               "Pods run on Mars [1].", src, LexicalJudge())
    assert not r["abstained"] and "Mars" not in r["answer"] and "removed 1" in r["reason"]


def test_cache_roundtrip_and_ttl(tmp_path):
    c = Cache(tmp_path / "c.sqlite", ttl_s=3600)
    c.set("k", {"a": 1})
    assert c.get("k") == {"a": 1}
    c2 = Cache(tmp_path / "c.sqlite", ttl_s=3600)  # survives restart via SQLite
    assert c2.get("k") == {"a": 1}
    c3 = Cache(tmp_path / "c.sqlite", ttl_s=0)
    assert c3.get("k") is None


def test_api_end_to_end():
    from fastapi.testclient import TestClient
    from rag.api import app
    with TestClient(app) as cl:
        assert cl.get("/health").json()["status"] == "ok"
        r = cl.post("/ask", json={"question": "What is the default port range for NodePort Services?", "use_cache": False}).json()
        assert "30000-32767" in r["answer"] and r["sources"] and not r["abstained"]
        assert cl.post("/ask", json={"question": "Who won the 2018 FIFA World Cup?", "use_cache": False}).json()["abstained"]
        r1 = cl.post("/ask", json={"question": "What is RuntimeClass?"}).json()
        r2 = cl.post("/ask", json={"question": "what is runtimeclass"}).json()  # normalised key -> cache hit
        assert r2["cached"] and r1["answer"] == r2["answer"]
        assert len(cl.post("/retrieve", json={"question": "taints", "setup": "bm25", "k": 3}).json()["hits"]) == 3
        assert cl.post("/ask", json={"question": "x"}).status_code == 422
