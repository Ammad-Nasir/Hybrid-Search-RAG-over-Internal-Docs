# Results: hybrid retrieval, reranking and verified citations on the Kubernetes Concepts docs

> **Read this first: which backends produced these numbers.** The run environment could not reach Pinecone, Cohere or the Claude API (network policy, no keys). Every number below therefore comes from the **local stand-ins** that sit behind the same interfaces:
>
> | Component | Production backend (implemented) | Stand-in used for these numbers |
> |---|---|---|
> | Embeddings | Pinecone Inference `llama-text-embed-v2` (1024-d) | LSA: TF-IDF uni+bigrams → SVD 256-d, fitted on the corpus |
> | Vector store | Pinecone serverless, namespace per chunking strategy | Exact cosine over a NumPy matrix |
> | Reranker | Cohere `rerank-v3.5` | Feature reranker (term coverage, proximity, heading match, dense, BM25), weights fixed a priori |
> | Generator | Claude (`claude-sonnet-5-5`) via LangChain | Extractive: picks the best-matching sentences and cites their chunk |
> | Verifier judge | Claude (`claude-haiku-5-5`) | Lexical judge (content-word recall + number / identifier / negation checks) |
>
> BM25 (`rank_bm25`), RRF, chunking, the evaluation set and the metrics are the same in both modes. With keys in `.env`, `make index eval` reruns this exact evaluation on the real stack and rewrites `results/`. **Expect the vector, rerank and generation rows to change a lot**: LSA is far weaker than a neural embedding model, and the extractive generator cannot paraphrase or combine facts. The BM25 rows will not change.

## Setup

**Corpus.** The Kubernetes documentation *Concepts* section (`kubernetes/website`, `content/en/docs/concepts`, commit `8a1d8004bb`, CC BY 4.0). After cleaning Hugo shortcodes and dropping link-only "What's next" sections and stub index pages, it has **185 pages and 279k words, about 558 printed pages** at 500 words a page.

**Chunking strategies.**
- `fixed`: LangChain `RecursiveCharacterTextSplitter`, 1,000 characters with 150 overlap, giving **2,600 chunks**. It ignores document structure.
- `section`: Markdown-header-aware splitting at `#`/`##`/`###`. Sections under 200 characters are merged forward. Sections over 1,500 characters are sub-split with 200 overlap. Each chunk is prefixed with its breadcrumb (`Pods > Pod lifecycle > Container restarts`), giving **2,481 chunks**.

Both strategies store `doc_id, title, section, url, heading, chunk_index, start, end` as metadata. The character offsets let evidence be matched to chunks the same way under both strategies.

**Retrieval.** Each retriever returns its top 50 candidates. They are fused with reciprocal rank fusion (k = 60), the top 30 fused candidates are reranked, and the top 5 are kept.

**Generation and verification.** Sources are numbered `[1]…[5]`, and the generator must end every sentence with the numbers of its supporting sources. The verifier splits the answer into claims and judges each claim only against the chunks that claim cites. It drops unsupported claims. If nothing survives, or fewer than half of the claims were supported, it returns **"I don't know"**.

**Evaluation set** (`eval/qa.jsonl`). I wrote **61 questions** by hand:
- **55 answerable** questions, each with a ground-truth answer, required key facts, and verbatim evidence passages (validated against the corpus).
  - 29 *lexical* questions reuse the exact identifier, flag or number.
  - 26 *semantic* questions paraphrase the docs and avoid their key terms, for example "everyday device used to explain a controller" for *thermostat*.
- **6 unanswerable** questions that are close to the topic but not covered by the corpus.

**Metrics.**
- **Recall@5** is the share of evidence passages covered by the top 5 chunks. A chunk covers a passage if it comes from the same page and contains at least 50% of the passage.
- **Hit@1** is whether the top-ranked chunk covers an evidence passage.
- **MRR@10** is 1 / rank of the first covering chunk in the top 10.
- **Correctness** is the share of key facts present in the final, verified answer; a wrong "I don't know" scores 0. **All-facts accuracy** requires every key fact to be present.
- **Faithfulness** is the share of final claims supported by the chunk they cite, scored by an independent judge (Claude when available, otherwise a stricter lexical judge at 0.8).

## Results table

### Chunking: fixed (1,000 chars)

| Setup | Recall@5 | Hit@1 | MRR@10 | R@5 lexical Qs | R@5 semantic Qs | Correctness | All-facts acc. | False IDK | Abstains on unanswerable | Faithfulness |
|---|---|---|---|---|---|---|---|---|---|---|
| Vector only | 0.636 | 0.309 | 0.444 | 0.828 | 0.423 | 0.342 | 0.327 | 0.345 | 4/6 | 1.000* |
| BM25 only | **0.745** | **0.418** | **0.552** | **0.931** | 0.538 | 0.397 | 0.382 | 0.291 | 1/6 | 1.000* |
| Hybrid (RRF) | 0.727 | 0.382 | 0.533 | 0.862 | **0.577** | 0.370 | 0.345 | 0.309 | 1/6 | 1.000* |
| Hybrid + rerank | 0.727 | 0.400 | 0.524 | 0.897 | 0.538 | **0.415** | **0.400** | 0.327 | 1/6 | 1.000* |

### Chunking: section-aware

| Setup | Recall@5 | Hit@1 | MRR@10 | R@5 lexical Qs | R@5 semantic Qs | Correctness | All-facts acc. | False IDK | Abstains on unanswerable | Faithfulness |
|---|---|---|---|---|---|---|---|---|---|---|
| Vector only | 0.673 | 0.273 | 0.431 | 0.793 | 0.538 | 0.379 | 0.364 | 0.364 | 5/6 | 1.000* |
| BM25 only | 0.673 | 0.400 | 0.522 | 0.897 | 0.423 | **0.391** | **0.382** | 0.309 | 2/6 | 1.000* |
| Hybrid (RRF) | **0.727** | 0.364 | 0.514 | **0.897** | **0.538** | 0.379 | 0.364 | 0.309 | 3/6 | 1.000* |
| Hybrid + rerank | 0.691 | **0.436** | **0.535** | 0.897 | 0.462 | 0.355 | 0.345 | 0.327 | 3/6 | 1.000* |

\* Faithfulness is 1.000 by construction here: the extractive generator copies sentences verbatim from the chunk it cites, so every claim is supported. The metric only becomes informative with Claude generating free text. Faithfulness of the raw generator output before verification was also 1.000, for the same reason.

### Improvement from each component (paired bootstrap over the 55 answerable questions, 95% intervals)

| Chunking | Step | ΔRecall@5 | ΔMRR@10 | ΔCorrectness |
|---|---|---|---|---|
| fixed | vector → hybrid (add BM25) | **+0.091** [+0.018, +0.182] | **+0.089** [+0.034, +0.143] | +0.027 [+0.000, +0.073] |
| fixed | BM25 → hybrid (add vector) | −0.018 [−0.109, +0.073] | −0.019 [−0.093, +0.057] | −0.027 [−0.073, +0.000] |
| fixed | hybrid → hybrid + rerank | +0.000 [−0.091, +0.091] | −0.008 [−0.091, +0.072] | +0.045 [+0.000, +0.109] |
| section | vector → hybrid (add BM25) | +0.055 [−0.055, +0.164] | **+0.082** [+0.019, +0.150] | +0.000 [−0.055, +0.055] |
| section | BM25 → hybrid (add vector) | +0.055 [−0.018, +0.145] | −0.008 [−0.084, +0.072] | −0.012 [−0.067, +0.042] |
| section | hybrid → hybrid + rerank | −0.036 [−0.127, +0.055] | +0.021 [−0.050, +0.095] | −0.024 [−0.091, +0.024] |
| fixed → section | vector only | +0.036 [−0.073, +0.145] | | |
| fixed → section | BM25 only | −0.073 [−0.164, +0.000] | | |
| fixed → section | hybrid | +0.000 [−0.109, +0.109] | | |

Bold marks intervals that exclude zero. With 55 questions, one question is worth 1.8 points of recall, so most differences here are within noise.

### Verifier stress test (`eval/verifier_test.py`, lexical judge)

For each answerable question I built claims from the chunk that holds its evidence. Each claim should be accepted or rejected:

| Claim type | n | Accepted | Should be |
|---|---|---|---|
| Evidence sentence, citing its chunk | 55 | 52 (94.5%) | accepted |
| Hand-written paraphrase of the answer | 55 | 40 (72.7%) | accepted |
| Number changed (30 → 63) | 15 | 0 (0%) | rejected |
| Negation inserted | 38 | 2 (5.3%) | rejected |
| `identifier` swapped for another one | 23 | 0 (0%) | rejected |
| True sentence citing an unrelated chunk | 55 | 0 (0%) | rejected |

Overall, **98.5% of unsupported claims are rejected**. One caveat is that the negation check was revised twice while developing against this same test: the first version accepted 32% of negated claims. These rates are therefore somewhat optimistic for the negation row.

## What the numbers say

1. **Hybrid fusion is the most robust setup, not the best single number.** Adding BM25 to vector search is the one clearly significant gain (MRR +0.08 to +0.09 under both chunkings, Recall@5 +0.09 with fixed chunks). Compared with BM25 alone, hybrid is not significantly better here, because the LSA "dense" retriever is weak: with fixed chunks it is worse than BM25 even on the paraphrased questions (0.423 vs 0.538). Hybrid is the only setup that is best or tied-best on both question styles under section chunking. RRF protects against whichever retriever is having a bad day, which is the reason to ship it. Expect neural embeddings to raise the vector and hybrid rows; BM25's will not move.
2. **BM25 does the work on identifier-heavy questions.** Recall@5 is 0.93 on lexical questions (`terminationGracePeriodSeconds`, `--service-node-port-range`, `TooManyMissedTimes`) against 0.83 for vector. For technical docs, dropping BM25 would be a mistake even with a strong embedding model.
3. **The stand-in reranker does not earn its place.** Its effect on recall, MRR and correctness is −0.04 to +0.05, and every interval spans zero. It also caused real harm on two questions (below). This is the row where the stand-in is least representative: a cross-encoder like Cohere Rerank reads the query and passage together, which a weighted sum of features cannot do. Judge this component on the real run.
4. **Chunking strategy made no significant difference overall,** but the two retrievers moved in opposite directions:
   - Section-aware chunks help vector search (+0.036) and hurt BM25 (−0.073, interval touches zero). A likely cause is longer section chunks (up to 1,500 characters vs 1,000), which BM25's length normalisation penalises, and breadcrumb prefixes repeating page titles across every chunk of a page.
   - Section chunks still have better citations: each source shows a meaningful breadcrumb, and chunks don't cut code blocks in half (see failure D).
5. **Most retrieval misses are near-misses.** Page-level recall@5 is about 0.91 to 0.93 for hybrid setups, against 0.69 to 0.73 at chunk level. In about 70% of misses, the right page was in the top 5 but the wrong section of it.
6. **Generation is the bottleneck in this run,** which is expected with an extractive stand-in. For hybrid + rerank with fixed chunks, the 55 answerable questions break down as:
   - 22 correct;
   - 15 retrieval misses;
   - 9 where the evidence was retrieved but the wrong sentences were picked;
   - 9 where the evidence was retrieved but the generator abstained.

## Failure analysis

**A. Right page, wrong section (granularity). This is the largest group: 11 to 12 of the 15 to 17 retrieval misses.**
- *q13 "how is the delay before recreating failed batch pods bounded?"*: the results were three other sections of `job.md` (*Delayed creation of replacement pods*, *Pod failure policy*, *Job tracking with finalizers*). The answer ("capped at ten minutes") sits in *Handling Pod and container failures > Pod backoff failure policy*.
- *q17 (StatefulSet hostnames)*: returned *Replicas* and *Using StatefulSets*, not *Stable Network ID*.
- *q44 (preemption grace period)*: returned *Preemption* and *Limitations of preemption*, not the troubleshooting section that holds "by default 30 seconds".
- *Fixes:*
  - parent-document retrieval: rank chunks, then return the whole section or its neighbours;
  - a page-level first stage followed by in-page reranking;
  - smaller chunks for retrieval with larger windows for generation.

**B. Vocabulary mismatch on paraphrased questions. Neither BM25 nor LSA bridges these.**
- *q49* "everyday device used to explain how a controller works" vs the docs' word *thermostat*.
- *q50* "how do nodes tell the API server they are still alive" vs *heartbeats / Lease*.
- *q10* "health check that detects deadlocks" vs *liveness probe*.
- *q33* "single piece of confidential data" vs *Secret … 1MiB*.

In all four, every setup failed under both chunkings. These are the questions a neural embedding model should fix, so check them first in the real run. If they still fail, add query rewriting (HyDE or LLM query expansion) before retrieval.

**C. Reranker demotes the right chunk.**
- *q02 (crash back-off cap)*: vector search had the evidence at rank 1, hybrid at rank 3, and the reranker pushed it to rank 6, just outside the context window.
- *q08 (the three QoS classes)*: BM25 rank 1 became rank 9. Neighbouring *Memory QoS with cgroup v2* chunks repeat "QoS class" more often.

The feature reranker rewards term density, not answer-bearingness. The real-run comparison of hybrid vs hybrid + rerank will show whether Cohere fixes this.

**D. Evidence retrieved, generator missed it.** These are mostly stand-in limits:
- *q51 (initial namespaces)* picked "Start using namespaces when you need the features they provide."
- *q37* picked the problem statement ("one team could use more than its fair share") instead of the ResourceQuota sentence after it.
- *q42* picked "The allowed values for the `effect` field are:". The values that follow are a Markdown definition list, which the list folding does not handle.
- *q46*: with fixed chunks, a code fence split across two chunks leaked YAML into a "sentence". Section-aware chunks avoid this.

A generative model fixes the first three. The fourth argues for structure-aware chunking.

**E. False "I don't know" (18 of 55).** The extractive generator abstains when no single sentence covers enough of the question's terms, which happens for paraphrased questions even with the right chunk at rank 1 (q24, q26, q30, q40). This is an abstention-threshold problem in the stand-in, not mainly in the verifier: across all 8 runs, 138 of 142 wrong "I don't know"s came from the generator and only 4 from the verifier ("only 3/7 claims supported").

**F. Unanswerable questions answered (3 to 5 of 6). The verifier cannot catch these by design.**
- *u03* asked about a JVM heap size for Kafka. The answer was a true, correctly cited sentence about a heap-size flag from a different context.
- *u01* asked about control-plane cost per hour. The answer was a multi-tenancy sentence about "the cost of running … a virtual control plane".

Citation verification proves that each claim is supported by its source, but not that the answer addresses the question. **Recommended addition:** an answer-relevance gate ("does this answer the question that was asked?"), run by the Claude judge, plus a minimum rerank-score threshold before generation. Cohere relevance scores are calibrated enough to threshold, and the local feature scores are not.

## Reproduce

```bash
pip install -r requirements.txt
make index          # ingest + both chunkings (+ Pinecone upsert when PINECONE_API_KEY is set)
make eval           # eval set -> 4 setups x 2 chunkings -> verifier stress test -> results/tables.md
make test           # 13 tests: fusion, offsets, verifier, cache, API, fake-backed Claude/Cohere/Pinecone wiring
```
Raw outputs:
- `results/summary.json`: per-setup metrics;
- `results/details.jsonl`: every question × setup, with retrieved chunks, ranks at each stage, raw and verified answers;
- `results/verifier_test.json`;
- `results/tables.md`: generated tables.
