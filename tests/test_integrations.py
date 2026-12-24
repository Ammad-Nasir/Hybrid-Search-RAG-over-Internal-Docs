"""Wiring tests for the real-service code paths (Claude, Cohere, Pinecone) using fakes, so the
integration code is exercised even where the services are unreachable."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from langchain_core.language_models.fake_chat_models import FakeListChatModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import generation, verify as V
from rag.retrieval import CohereReranker, Hit
from rag.vectorstore import PineconeVectorStore


def H(cid, text):
    return Hit({"chunk_id": cid, "text": text, "doc_id": "d", "title": "T", "heading": "T > h", "url": "u"}, 0.0)


HITS = [H("a", "The default termination grace period is 30 seconds."), H("b", "Pods are the smallest deployable units.")]


def test_claude_generator_chain_with_fake_llm():
    g = generation.ClaudeGenerator.__new__(generation.ClaudeGenerator)
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    prompt = ChatPromptTemplate.from_messages([("system", generation.SYSTEM), ("human", "Sources:\n\n{sources}\n\nQuestion: {question}")])
    g.chain = prompt | FakeListChatModel(responses=["The default grace period is 30 seconds [1]."]) | StrOutputParser()
    out = g.generate("default grace period?", HITS)
    assert out.endswith("[1].")
    assert "[1] (T — T > h)" in generation.format_sources(HITS)


def test_claude_judge_parses_verdicts():
    j = V.ClaudeJudge.__new__(V.ClaudeJudge)
    j.llm = FakeListChatModel(responses=['Here you go: [{"claim": 1, "supported": true, "reason": "stated"},'
                                         ' {"claim": 2, "supported": false, "reason": "not in source"}]'])
    r = V.verify("The default grace period is 30 seconds [1]. Pods run on Mars [2].", HITS, j)
    assert not r["abstained"] and "Mars" not in r["answer"] and r["supported_fraction"] == 0.5


def test_cohere_reranker_maps_results():
    rr = CohereReranker.__new__(CohereReranker)
    rr.model = "rerank-v3.5"
    calls = {}

    def fake_rerank(model, query, top_n, documents):
        calls.update(model=model, n=len(documents))
        return SimpleNamespace(results=[SimpleNamespace(index=1, relevance_score=0.9), SimpleNamespace(index=0, relevance_score=0.2)])
    rr.co = SimpleNamespace(rerank=fake_rerank)
    out = rr.rerank("q", HITS, top_n=2)
    assert [h.id for h in out] == ["b", "a"] and out[0].ranks["rerank"] == 1 and calls == {"model": "rerank-v3.5", "n": 2}


def test_pinecone_store_query_and_upsert_batches():
    st = PineconeVectorStore.__new__(PineconeVectorStore)
    upserts = []
    st.index = SimpleNamespace(
        upsert=lambda vectors, namespace: upserts.append((len(vectors), namespace)),
        query=lambda **kw: SimpleNamespace(matches=[SimpleNamespace(metadata={"chunk_id": "a", "text": "t"}, score=0.8)]))
    st.upsert([f"id{i}" for i in range(250)], np.zeros((250, 4)), [{"chunk_id": f"id{i}"} for i in range(250)], namespace="section")
    assert upserts == [(100, "section"), (100, "section"), (50, "section")]
    assert st.query(np.zeros(4), top_k=1, namespace="section") == [({"chunk_id": "a", "text": "t"}, 0.8)]
