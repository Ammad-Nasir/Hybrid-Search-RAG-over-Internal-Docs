"""Turn results/summary.json + details.jsonl into results/tables.md: the main table, per-component
deltas with paired-bootstrap 95% intervals, and automatic failure categorisation.

    python eval/report.py
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
NAMES = {"vector": "Vector only", "bm25": "BM25 only", "hybrid": "Hybrid (RRF)", "hybrid_rerank": "Hybrid + rerank"}


def boot(a: list[float], b: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of b - a and its 95% paired-bootstrap interval."""
    rng = random.Random(seed)
    d = [y - x for x, y in zip(a, b)]
    m = sum(d) / len(d)
    sims = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return m, sims[int(0.025 * n)], sims[int(0.975 * n)]


def f(x):
    return "–" if x != x else f"{x:.3f}"


def main():
    S = json.loads((R / "summary.json").read_text())
    D = [json.loads(l) for l in (R / "details.jsonl").open()]
    meta, rows = S["meta"], S["rows"]
    out = [f"Backends: `{json.dumps(meta['backends'])}` · eval judge: `{meta['eval_judge']}` · "
           f"{meta['n_questions']} questions · corpus commit `{meta['source_commit'][:10]}`\n"]
    for st in ("fixed", "section"):
        rs = [r for r in rows if r["strategy"] == st]
        if not rs:
            continue
        out.append(f"\n### Chunking: {st}\n")
        out.append("| Setup | Recall@5 | Hit@1 | MRR@10 | Recall@5 lexical Qs | Recall@5 semantic Qs | Correctness | All-facts acc. | False IDK | Abstain on unanswerable | Faithfulness |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rs:
            out.append(f"| {NAMES[r['setup']]} | {f(r['recall@5'])} | {f(r['hit@1'])} | {f(r['mrr@10'])} | {f(r['recall@5_lexical'])} | "
                       f"{f(r['recall@5_semantic'])} | {f(r.get('correctness', float('nan')))} | {f(r.get('accuracy_all_facts', float('nan')))} | "
                       f"{f(r.get('false_idk', float('nan')))} | {f(r.get('abstain_ok', float('nan')))} | {f(r.get('faithfulness', float('nan')))} |")

    def per_q(st, setup, key):
        return {d["id"]: d[key] for d in D if d["strategy"] == st and d["setup"] == setup and d["answerable"]}

    out.append("\n### Component deltas (paired bootstrap, 95% interval, answerable questions)\n")
    out.append("| Chunking | Step | ΔRecall@5 | ΔMRR@10 | ΔCorrectness |")
    out.append("|---|---|---|---|---|")
    steps = [("vector", "hybrid", "add BM25 to vector (RRF)"), ("bm25", "hybrid", "add vector to BM25 (RRF)"),
             ("hybrid", "hybrid_rerank", "add reranker")]
    for st in ("fixed", "section"):
        for a, b, label in steps:
            cells = []
            for key in ("recall@5", "mrr@10", "correctness"):
                pa, pb = per_q(st, a, key), per_q(st, b, key)
                if not pa:
                    cells.append("–")
                    continue
                ids = sorted(pa)
                m, lo, hi = boot([pa[i] for i in ids], [pb[i] for i in ids])
                cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            out.append(f"| {st} | {label} | " + " | ".join(cells) + " |")
    for setup in NAMES:
        pa, pb = per_q("fixed", setup, "recall@5"), per_q("section", setup, "recall@5")
        ids = sorted(pa)
        m, lo, hi = boot([pa[i] for i in ids], [pb[i] for i in ids])
        out.append(f"| fixed → section | {NAMES[setup]} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | | |")

    out.append("\n### Failure categories (hybrid + rerank)\n")
    out.append("| Chunking | Correct | Retrieval miss (no evidence in top 5) | Evidence retrieved, generator missed it | False \"I don't know\" (of which evidence was retrieved) | Unanswerable answered |")
    out.append("|---|---|---|---|---|---|")
    for st in ("fixed", "section"):
        ds = [d for d in D if d["strategy"] == st and d["setup"] == "hybrid_rerank"]
        if not ds or "correctness" not in next(d for d in ds if d["answerable"]):
            continue
        c = Counter()
        for d in ds:
            if not d["answerable"]:
                c["unans_answered"] += not d["abstained"]
                continue
            got = d["recall@5"] > 0
            if d["correctness"] == 1.0:
                c["correct"] += 1
            elif not got:
                c["retrieval_miss"] += 1
            elif d["abstained"]:
                c["false_idk_with_evidence"] += 1
            else:
                c["gen_miss"] += 1
            if d["abstained"]:
                c["false_idk"] += 1
        n_ans = sum(d["answerable"] for d in ds)
        out.append(f"| {st} | {c['correct']}/{n_ans} | {c['retrieval_miss']} | {c['gen_miss']} | {c['false_idk']} ({c['false_idk_with_evidence']}) | {c['unans_answered']}/{len(ds) - n_ans} |")
    vt = R / "verifier_test.json"
    if vt.exists():
        V = json.loads(vt.read_text())
        out.append(f"\n### Verifier stress test (judge: {V['_summary']['judge']})\n")
        out.append("| Claim type | n | Accepted | Expected |")
        out.append("|---|---|---|---|")
        for k, v in V.items():
            if not k.startswith("_"):
                out.append(f"| {k} | {v['n']} | {v['accepted']} ({v['rate']:.0%}) | {v['expected']} |")
    (R / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
