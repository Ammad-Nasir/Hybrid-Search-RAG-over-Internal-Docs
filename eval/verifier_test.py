"""Stress test for the citation verifier: does it accept supported claims and reject unsupported ones?

For every answerable eval question we take the chunk containing its evidence and build claims:
  supported_verbatim  the evidence sentence itself, citing that chunk           -> should be ACCEPTED
  supported_paraphrase the hand-written ground-truth answer, citing that chunk   -> should be ACCEPTED
  number_swap         evidence with one number changed                          -> should be REJECTED
  negation            evidence with a negation inserted                         -> should be REJECTED
  identifier_swap     evidence with one `identifier` replaced by another one     -> should be REJECTED
  wrong_citation      the true evidence sentence citing an unrelated chunk      -> should be REJECTED

    python eval/verifier_test.py     -> results/verifier_test.json
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run_eval import covers
from rag.config import Settings
from rag.retrieval import Hit
from rag.verify import Claim, ClaudeJudge, LexicalJudge

rng = random.Random(7)


def corruptions(ev: str, all_codes: list[str]) -> dict[str, str]:
    out = {}
    nums = re.findall(r"\b\d+\b", ev)
    if nums:
        n = nums[0]
        out["number_swap"] = re.sub(rf"\b{n}\b", str(int(n) * 2 + 3), ev, count=1)
    m = re.search(r"\b(is|are|can|will|must|does|do)\b", ev)
    if m:
        out["negation"] = ev[:m.end()] + " not" + ev[m.end():]
    codes = re.findall(r"`([^`]+)`", ev)
    if codes:
        repl = rng.choice([c for c in all_codes if c not in codes])
        out["identifier_swap"] = ev.replace(f"`{codes[0]}`", f"`{repl}`", 1)
    return out


def main():
    s = Settings()
    judge = ClaudeJudge(s.claude_judge_model) if s.llm_backend == "claude" else LexicalJudge()
    metas = [json.loads(l) for l in (ROOT / "data" / "index" / "section.chunks.jsonl").open()]
    all_codes = sorted({c for m in metas for c in re.findall(r"`([A-Za-z][\w.-]{3,30})`", m["text"])})
    qa = [json.loads(l) for l in (ROOT / "eval" / "qa.jsonl").open() if json.loads(l)["answerable"]]
    results: dict[str, list[int]] = {}

    def check(kind, text, chunk):
        c = Claim(text.strip().rstrip(":"), [1])
        h = [Hit(chunk, 1.0)]
        c = judge.judge_all([c], h)[0] if isinstance(judge, ClaudeJudge) else judge.judge(c, h)
        results.setdefault(kind, []).append(int(c.supported))

    for q in qa:
        span = q["evidence"][0]
        chunk = next((m for m in metas if covers(m, span, 0.99)), None) or next(m for m in metas if covers(m, span))
        ev = " ".join(span["text"].split())
        check("supported_verbatim", ev, chunk)
        check("supported_paraphrase", q["answer"], chunk)
        for kind, text in corruptions(ev, all_codes).items():
            check(kind, text, chunk)
        other = rng.choice([m for m in metas if m["doc_id"] != span["doc_id"]])
        check("wrong_citation", ev, other)

    table = {k: {"n": len(v), "accepted": sum(v), "rate": round(sum(v) / len(v), 3),
                 "expected": "accept" if k.startswith("supported") else "reject"} for k, v in results.items()}
    bad = [k for k in table if not k.startswith("supported")]
    table["_summary"] = {
        "judge": judge.name,
        "true_claim_acceptance": table["supported_verbatim"]["rate"],
        "paraphrase_acceptance": table["supported_paraphrase"]["rate"],
        "unsupported_rejection": round(1 - sum(results[k][i] for k in bad for i in range(len(results[k])))
                                       / sum(len(results[k]) for k in bad), 3),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "verifier_test.json").write_text(json.dumps(table, indent=1))
    for k, v in table.items():
        print(k, v)


if __name__ == "__main__":
    main()
