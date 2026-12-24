Backends: `{"strategy": "section", "embed": "local", "vector_store": "local", "rerank": "local", "llm": "extractive"}` · eval judge: `lexical` · 61 questions · corpus commit `8a1d8004bb`


### Chunking: fixed

| Setup | Recall@5 | Hit@1 | MRR@10 | Recall@5 lexical Qs | Recall@5 semantic Qs | Correctness | All-facts acc. | False IDK | Abstain on unanswerable | Faithfulness |
|---|---|---|---|---|---|---|---|---|---|---|
| Vector only | 0.636 | 0.309 | 0.444 | 0.828 | 0.423 | 0.342 | 0.327 | 0.345 | 0.667 | 1.000 |
| BM25 only | 0.745 | 0.418 | 0.552 | 0.931 | 0.538 | 0.397 | 0.382 | 0.291 | 0.167 | 1.000 |
| Hybrid (RRF) | 0.727 | 0.382 | 0.533 | 0.862 | 0.577 | 0.370 | 0.345 | 0.309 | 0.167 | 1.000 |
| Hybrid + rerank | 0.727 | 0.400 | 0.524 | 0.897 | 0.538 | 0.415 | 0.400 | 0.327 | 0.167 | 1.000 |

### Chunking: section

| Setup | Recall@5 | Hit@1 | MRR@10 | Recall@5 lexical Qs | Recall@5 semantic Qs | Correctness | All-facts acc. | False IDK | Abstain on unanswerable | Faithfulness |
|---|---|---|---|---|---|---|---|---|---|---|
| Vector only | 0.673 | 0.273 | 0.431 | 0.793 | 0.538 | 0.379 | 0.364 | 0.364 | 0.833 | 1.000 |
| BM25 only | 0.673 | 0.400 | 0.522 | 0.897 | 0.423 | 0.391 | 0.382 | 0.309 | 0.333 | 1.000 |
| Hybrid (RRF) | 0.727 | 0.364 | 0.514 | 0.897 | 0.538 | 0.379 | 0.364 | 0.309 | 0.500 | 1.000 |
| Hybrid + rerank | 0.691 | 0.436 | 0.535 | 0.897 | 0.462 | 0.355 | 0.345 | 0.327 | 0.500 | 1.000 |

### Component deltas (paired bootstrap, 95% interval, answerable questions)

| Chunking | Step | ΔRecall@5 | ΔMRR@10 | ΔCorrectness |
|---|---|---|---|---|
| fixed | add BM25 to vector (RRF) | +0.091 [+0.018, +0.182] | +0.089 [+0.034, +0.143] | +0.027 [+0.000, +0.073] |
| fixed | add vector to BM25 (RRF) | -0.018 [-0.109, +0.073] | -0.019 [-0.093, +0.057] | -0.027 [-0.073, +0.000] |
| fixed | add reranker | +0.000 [-0.091, +0.091] | -0.008 [-0.091, +0.072] | +0.045 [+0.000, +0.109] |
| section | add BM25 to vector (RRF) | +0.055 [-0.055, +0.164] | +0.082 [+0.019, +0.150] | +0.000 [-0.055, +0.055] |
| section | add vector to BM25 (RRF) | +0.055 [-0.018, +0.145] | -0.008 [-0.084, +0.072] | -0.012 [-0.067, +0.042] |
| section | add reranker | -0.036 [-0.127, +0.055] | +0.021 [-0.050, +0.095] | -0.024 [-0.091, +0.024] |
| fixed → section | Vector only | +0.036 [-0.073, +0.145] | | |
| fixed → section | BM25 only | -0.073 [-0.164, +0.000] | | |
| fixed → section | Hybrid (RRF) | +0.000 [-0.109, +0.109] | | |
| fixed → section | Hybrid + rerank | -0.036 [-0.145, +0.073] | | |

### Failure categories (hybrid + rerank)

| Chunking | Correct | Retrieval miss (no evidence in top 5) | Evidence retrieved, generator missed it | False "I don't know" (of which evidence was retrieved) | Unanswerable answered |
|---|---|---|---|---|---|
| fixed | 22/55 | 15 | 9 | 18 (9) | 5/6 |
| section | 19/55 | 16 | 10 | 18 (10) | 3/6 |

### Verifier stress test (judge: lexical)

| Claim type | n | Accepted | Expected |
|---|---|---|---|
| supported_verbatim | 55 | 52 (94%) | accept |
| supported_paraphrase | 55 | 40 (73%) | accept |
| number_swap | 15 | 0 (0%) | reject |
| negation | 38 | 2 (5%) | reject |
| identifier_swap | 23 | 0 (0%) | reject |
| wrong_citation | 55 | 0 (0%) | reject |
