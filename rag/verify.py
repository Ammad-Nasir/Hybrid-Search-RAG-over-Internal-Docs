"""Citation verification: every claim must be supported by a chunk it cites.

1. Split the answer into claims, each with the source numbers cited at its end.
2. Judge each claim against ONLY the chunks it cites (citing an unrelated chunk counts as unsupported).
3. Drop unsupported claims. If nothing survives, or fewer than `min_supported_fraction` of the claims
   were supported, the answer is replaced with "I don't know".

Judges:
  ClaudeJudge   - Claude (Haiku by default) returns a JSON verdict per claim.
  LexicalJudge  - offline: content-word recall of the claim against the best-matching cited sentence,
                  plus hard checks that every number, `code` identifier and negation in the claim also
                  appears in the cited text. Strict by design: it rejects paraphrases it cannot match.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from .generation import IDK, split_sentences
from .retrieval import Hit, tokenize

_CITE_GROUP = re.compile(r"((?:\s*\[\d+(?:\s*,\s*\d+)*\])+)\s*([.;!?]?)")
NEG = {"not", "no", "never", "cannot", "can't", "don't", "doesn't", "isn't", "aren't", "won't", "without"}


@dataclass
class Claim:
    text: str
    cites: list[int]
    supported: bool = False
    score: float = 0.0
    reason: str = ""


def parse_claims(answer: str) -> list[Claim]:
    claims, pos = [], 0
    for m in _CITE_GROUP.finditer(answer):
        body = answer[pos:m.start()].strip()
        nums = [int(n) for n in re.findall(r"\d+", m.group(1))]
        if body:
            # a citation group may follow several sentences; the group covers the last one,
            # earlier uncited sentences become claims with no citations
            parts = [p for p in re.split(r"(?<=[.!?])\s+(?=[A-Z`])", body) if p.strip()]
            for p in parts[:-1]:
                claims.append(Claim(p.strip(), []))
            claims.append(Claim(parts[-1].strip().rstrip(".;"), nums))
        elif claims:
            claims[-1].cites += nums
        pos = m.end()
    tail = answer[pos:].strip()
    if tail:
        claims += [Claim(p.strip(), []) for p in re.split(r"(?<=[.!?])\s+", tail) if len(p.split()) >= 3]
    return claims


def _numbers(s: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", s))


def _codes(s: str) -> set[str]:
    return {c.lower() for c in re.findall(r"`([^`]+)`", s)}


def _neg(s: str) -> int:
    """Number of negations; a claim may not carry more negations than the sentence it relies on."""
    return sum(w in NEG for w in re.findall(r"[a-z']+", s.lower().replace("can not", "cannot")))


class LexicalJudge:
    name = "lexical"

    def __init__(self, threshold: float = 0.7):
        self.threshold = threshold

    def judge(self, claim: Claim, cited: list[Hit]) -> Claim:
        if not cited:
            claim.reason = "no valid citation"
            return claim
        ctoks = set(tokenize(claim.text))
        if not ctoks:
            claim.supported, claim.reason = True, "no content words"
            return claim
        best, singles = 0.0, []
        for h in cited:
            sents = split_sentences(h.text)
            for a, b in zip(sents, sents[1:] + [""]):  # single sentences and adjacent pairs
                ra = len(ctoks & set(tokenize(a))) / len(ctoks)
                singles.append((ra, a))
                best = max(best, ra, len(ctoks & set(tokenize(f"{a} {b}"))) / len(ctoks))
        # negations are checked against the closest single sentences, not a pair that may contain an
        # unrelated "not" in its other half
        near = [x for r, x in singles if r >= best - 0.15] or [""]
        neg_ok = any(_neg(x) >= _neg(claim.text) for x in near)
        src = " ".join(h.text for h in cited)
        missing_nums = _numbers(claim.text) - _numbers(src)
        src_low = src.lower()
        missing_codes = {c for c in _codes(claim.text) if c not in src_low}
        claim.score = round(best, 3)
        if missing_nums:
            claim.reason = f"numbers not in source: {sorted(missing_nums)}"
        elif missing_codes:
            claim.reason = f"identifiers not in source: {sorted(missing_codes)}"
        elif not neg_ok:
            claim.reason = "claim adds a negation not present in the cited sentence"
        elif best < self.threshold:
            claim.reason = f"low overlap with cited text ({best:.2f})"
        else:
            claim.supported, claim.reason = True, "matched cited sentence"
        return claim


class ClaudeJudge:
    name = "claude"
    PROMPT = """You are a strict fact checker. For each claim, decide whether the CITED SOURCES explicitly
support it. Paraphrase is fine; anything not stated in the cited sources (extra details, different
numbers, stronger wording) is NOT supported.

{items}

Reply with only a JSON list: [{{"claim": <number>, "supported": true|false, "reason": "<short>"}}]"""

    def __init__(self, model: str):
        from langchain_anthropic import ChatAnthropic
        self.llm = ChatAnthropic(model=model, temperature=0, max_tokens=1500)

    def judge_all(self, claims: list[Claim], hits: list[Hit]) -> list[Claim]:
        items = []
        for i, c in enumerate(claims, 1):
            srcs = "\n".join(f"  [{n}] {hits[n - 1].text}" for n in c.cites if 1 <= n <= len(hits)) or "  (none)"
            items.append(f"CLAIM {i}: {c.text}\nCITED SOURCES:\n{srcs}")
        raw = self.llm.invoke(self.PROMPT.format(items="\n\n".join(items))).content
        raw = raw if isinstance(raw, str) else "".join(b.get("text", "") for b in raw)
        m = re.search(r"\[.*\]", raw, re.S)
        verdicts = {v["claim"]: v for v in json.loads(m.group(0))} if m else {}
        for i, c in enumerate(claims, 1):
            v = verdicts.get(i, {})
            c.supported = bool(v.get("supported")) and bool(c.cites)
            c.reason = v.get("reason", "no verdict")
            c.score = 1.0 if c.supported else 0.0
        return claims


def verify(answer: str, hits: list[Hit], judge, min_supported_fraction: float = 0.5) -> dict:
    if answer.strip().rstrip(".").lower() == IDK.lower():
        return {"answer": IDK, "abstained": True, "reason": "generator abstained", "claims": []}
    claims = parse_claims(answer)
    if not claims:
        return {"answer": IDK, "abstained": True, "reason": "no claims", "claims": []}
    if isinstance(judge, ClaudeJudge):
        claims = judge.judge_all(claims, hits)
    else:
        for c in claims:
            judge.judge(c, [hits[n - 1] for n in c.cites if 1 <= n <= len(hits)])
    ok = [c for c in claims if c.supported]
    frac = len(ok) / len(claims)
    out = {"claims": [asdict(c) for c in claims], "supported_fraction": round(frac, 3)}
    if not ok or frac < min_supported_fraction:
        return {**out, "answer": IDK, "abstained": True,
                "reason": f"only {len(ok)}/{len(claims)} claims supported by their citations"}
    def _end(t: str) -> str:
        t = t.rstrip(" .")
        return t if t.endswith((":", "?", "!")) else t + "."
    text = " ".join(f"{_end(c.text)} " + "".join(f"[{n}]" for n in dict.fromkeys(c.cites)) for c in ok)
    return {**out, "answer": text.strip(), "abstained": False,
            "reason": "all claims supported" if len(ok) == len(claims) else f"removed {len(claims) - len(ok)} unsupported claim(s)"}
