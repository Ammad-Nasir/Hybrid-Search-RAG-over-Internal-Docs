"""Evaluate vector-only, BM25-only, hybrid (RRF) and hybrid + rerank, for both chunking strategies.

    python eval/run_eval.py                     # all setups x both strategies, writes results/
    python eval/run_eval.py --strategies section --no-generation

Retrieval (answerable questions, k=5 unless noted):
  recall@5   fraction of ground-truth evidence spans covered by the top 5 chunks
             (a chunk covers a span if it is from the same page and contains >=50% of the span)
  hit@1      the top chunk covers an evidence span
  MRR@10     1 / rank of the first covering chunk in the top 10
Generation (top-5 chunks -> generator -> verifier):
  correctness   answerable: fraction of key facts present in the final answer (all-facts accuracy also kept)
  abstain_ok    unanswerable: answered "I don't know"
  false_idk     answerable questions that came back "I don't know"
  faithfulness  fraction of claims in the final answer supported by the chunk they cite, judged by an
                independent judge (Claude when available, else a stricter lexical judge, threshold 0.8)
  raw_faithful  the same, on the generator output before the verification step
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.config import Settings
from rag.generation import IDK
from rag.pipeline import RAGPipeline
from rag.retrieval import SETUPS
from rag.verify import ClaudeJudge, LexicalJudge, parse_claims

RESULTS = ROOT / "results"


def covers(meta: dict, span: dict, min_frac: float = 0.5) -> bool:
    if meta["doc_id"] != span["doc_id"]:
        return False
    ov = min(meta["end"], span["end"]) - max(meta["start"], span["start"])
    return ov >= min_frac * (span["end"] - span["start"])


def retrieval_metrics(hits: list, spans: list[dict]) -> dict:
    rel = [any(covers(h.meta, s) for s in spans) for h in hits]
    first = next((i for i, r in enumerate(rel[:10], 1) if r), None)
    covered5 = sum(any(covers(h.meta, s) for h in hits[:5]) for s in spans)
    return {"recall@5": covered5 / len(spans), "hit@1": float(bool(rel[:1] and rel[0])),
            "mrr@10": 1.0 / first if first else 0.0, "first_rel_rank": first}


def _norm(s: str) -> str:
    s = re.sub(r"[`*_]", "", s.lower()).replace("’", "'")  # drop markdown emphasis/code marks
    return re.sub(r"\s+", " ", s)


def fact_score(answer: str, facts: list[str]) -> float:
    a = _norm(answer)
    ok = 0
    for f in facts:
        alts = [x.strip() for x in f.lower().split("|")]
        ok += any(re.search(alt, a) if any(c in alt for c in ".*") else alt in a for alt in alts)
    return ok / len(facts)


def faithfulness(answer: str, hits: list, judge) -> float | None:
    if answer.strip().rstrip(".").lower() == IDK.lower():
        return None
    claims = parse_claims(answer)
    if not claims:
        return 0.0
    if isinstance(judge, ClaudeJudge):
        claims = judge.judge_all(claims, hits)
    else:
        for c in claims:
            judge.judge(c, [hits[n - 1] for n in c.cites if 1 <= n <= len(hits)])
    return sum(c.supported for c in claims) / len(claims)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def run(strategies, setups, generation: bool):
    qa = [json.loads(l) for l in (ROOT / "eval" / "qa.jsonl").open()]
    s = Settings()
    pipe = RAGPipeline(s)
    eval_judge = ClaudeJudge(s.claude_judge_model) if s.llm_backend == "claude" else LexicalJudge(threshold=0.8)
    RESULTS.mkdir(exist_ok=True)
    summary, details = [], []
    for strategy in strategies:
        r = pipe.retriever(strategy)
        for setup in setups:
            t0 = time.time()
            rows = []
            for q in qa:
                hits = r.retrieve(q["question"], setup, k=10)
                row = {"id": q["id"], "style": q["style"], "answerable": q["answerable"],
                       "top": [{"doc_id": h.meta["doc_id"], "heading": h.meta["heading"], "ranks": h.ranks} for h in hits[:5]]}
                if q["answerable"]:
                    row.update(retrieval_metrics(hits, q["evidence"]))
                if generation:
                    top5 = hits[:5]
                    res = pipe.answer(q["question"], setup=setup, strategy=strategy, k=5, use_cache=False, hits=top5)
                    final, raw = res["answer"], res["raw_answer"]
                    idk = res["abstained"]
                    row.update({"answer": final, "raw_answer": raw, "abstained": idk,
                                "verify_reason": res["verification"]["reason"],
                                "faithfulness": faithfulness(final, top5, eval_judge),
                                "raw_faithfulness": faithfulness(raw, top5, eval_judge)})
                    if q["answerable"]:
                        row["correctness"] = 0.0 if idk else fact_score(final, q["key_facts"])
                        row["raw_correctness"] = fact_score(raw, q["key_facts"])
                    else:
                        row["abstain_ok"] = float(idk)
                rows.append(row)
            ans = [x for x in rows if x["answerable"]]
            agg = {"strategy": strategy, "setup": setup, "n_answerable": len(ans),
                   "recall@5": mean(x["recall@5"] for x in ans), "hit@1": mean(x["hit@1"] for x in ans),
                   "mrr@10": mean(x["mrr@10"] for x in ans)}
            for style in ("lexical", "semantic"):
                agg[f"recall@5_{style}"] = mean(x["recall@5"] for x in ans if x["style"] == style)
            if generation:
                un = [x for x in rows if not x["answerable"]]
                agg.update({
                    "correctness": mean(x["correctness"] for x in ans),
                    "accuracy_all_facts": mean(float(x["correctness"] == 1.0) for x in ans),
                    "raw_correctness": mean(x["raw_correctness"] for x in ans),
                    "false_idk": mean(float(x["abstained"]) for x in ans),
                    "abstain_ok": mean(x["abstain_ok"] for x in un),
                    "faithfulness": mean(x["faithfulness"] for x in rows),
                    "raw_faithfulness": mean(x["raw_faithfulness"] for x in rows),
                })
            agg["seconds"] = round(time.time() - t0, 1)
            summary.append(agg)
            details += [{"strategy": strategy, "setup": setup, **x} for x in rows]
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in agg.items()}))
    meta = {"backends": s.describe(), "eval_judge": eval_judge.name, "n_questions": len(qa),
            "source_commit": (ROOT / "data" / "SOURCE_COMMIT").read_text().strip()}
    (RESULTS / "summary.json").write_text(json.dumps({"meta": meta, "rows": summary}, indent=1))
    (RESULTS / "details.jsonl").write_text("".join(json.dumps(d) + "\n" for d in details))
    return meta, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["fixed", "section"])
    ap.add_argument("--setups", nargs="+", default=list(SETUPS))
    ap.add_argument("--no-generation", action="store_true")
    a = ap.parse_args()
    run(a.strategies, a.setups, not a.no_generation)
