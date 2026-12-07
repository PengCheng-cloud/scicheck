# SciCheck — Evidence-Grounded Scientific Claim Verification

Give it a scientific claim; it searches a corpus of paper abstracts and returns one of
**SUPPORT / CONTRADICT / NOT_ENOUGH_INFO** — and every verdict must point to a specific
sentence in a specific paper. If no sentence backs the verdict, the system abstains
instead of guessing.

```
claim ──► BM25 ─────────────┐
     └──► dense (bge + FAISS)┴─► score fusion ─► top-5 abstracts ─► sentence-level evidence
                                                                          │
                     ┌────────────────────────────────────────────────────┘
                     ▼
        LLM agent (plan → optional query rewrite → judge)
                     │ cites doc_id + sentence ids
                     ▼
        citation whitelist check ──fail──► feedback + 1 retry ──fail──► rule-based fallback
                     │ pass
                     ▼
        verdict + paper + sentence + context + step-by-step trace
```

## What is in here

| Component | File | Notes |
|---|---|---|
| Lexical retrieval | `src/scicheck/bm25.py` | BM25 implemented from scratch, inverted index |
| Dense retrieval | `src/scicheck/dense.py` | sentence-transformers (`BAAI/bge-small-en-v1.5`) + FAISS, on-disk embedding cache |
| Hybrid fusion | `src/scicheck/hybrid.py` | min-max normalisation, weighted sum, agreement bonus |
| Evidence selection | `src/scicheck/locate.py` | picks the 1–2 sentences that carry the claim |
| Rule-based verifier | `src/scicheck/judge.py`, `polarity.py` | direction/negation matching + abstention thresholds; runs fully offline |
| LLM agent | `src/scicheck/orchestrator.py`, `tools.py` | plan / rewrite / judge, JSON output, citation whitelist, retry, fallback, step limit |
| LLM client | `src/scicheck/llm_client.py` | any OpenAI-compatible endpoint (DeepSeek, OpenAI, Qwen, Ollama) |
| HTTP API | `src/scicheck/api.py` | FastAPI: `/verify`, `/health`, `/documents/{id}` |
| Evaluation | `src/scicheck/evaluate.py` | retrieval, verdict, evidence and abstention metrics + ablations |

## Quick start (macOS / Linux)

```bash
make install      # venv + dependencies (downloads torch on first run)
make test         # 43 offline tests
make data         # downloads SciFact and builds the 5,183-abstract corpus
make demo         # three example claims with retrieval scores
make serve        # API at http://127.0.0.1:8000/docs
```

```bash
curl -X POST localhost:8000/verify -H 'content-type: application/json' \
  -d '{"claim": "ALDH1 expression is associated with poorer prognosis in breast cancer.", "include_trace": true}'
```

### LLM mode

Without an API key everything runs with the rule-based verifier. To use the agent:

```bash
export SCICHECK_PROVIDER=deepseek      # or openai / qwen / ollama
export SCICHECK_API_KEY=sk-...         # never commit this
make demo
make eval-llm
```

## Results

Benchmark: [SciFact](https://github.com/allenai/scifact) in the open-retrieval setting —
all 5,183 abstracts as the corpus, the 300 dev claims as the held-out test set.
Fusion weights and thresholds were chosen on the train split only.

**Retrieval** (188 dev claims that have a gold abstract)

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.729 | 0.840 | 0.878 | 0.800 |
| Hashed bag-of-words vector | 0.484 | 0.654 | 0.723 | 0.577 |
| BM25 + hashed vector (starting point) | 0.718 | 0.830 | 0.878 | 0.787 |
| Dense (bge-small-en-v1.5) | 0.766 | 0.872 | 0.910 | 0.832 |
| **BM25 + dense (this project)** | **0.793** | **0.910** | **0.947** | **0.856** |

**Verdict** (300 dev claims, 3 classes)

| Verifier | Accuracy | Macro-F1 |
|---|---|---|
| Rules, BM25 + hashed vector | 0.537 | 0.481 |
| Rules, BM25 + dense | 0.553 | 0.505 |
| **LLM agent (DeepSeek), BM25 + dense** | **0.663** | **0.665** |

When the right paper is selected, the chosen sentence overlaps the annotated evidence
in 72.8% of cases. Raw outputs are in `results/`.

The LLM agent is deliberately conservative: when it does commit to SUPPORT or CONTRADICT it
is right 86% of the time (98 of 114 verdicts), and it abstains correctly on 90% of the
claims that have no evidence in the corpus. The price is recall — it abstains on 45% of the
claims that do have evidence, mostly because it only sees the 1–2 selected sentences per
paper. 299 of 300 runs passed citation validation; one fell back to the rule-based verifier.
Cost: 598 model calls, about 1.5k tokens per claim.

**Reading these numbers honestly:** dense retrieval fixes most retrieval misses
(Recall@5 0.878 → 0.947). The rule-based verifier only matches surface direction words
(55% accuracy); the LLM agent lifts accuracy to 66% and macro-F1 from 0.505 to 0.665 while
keeping every verdict tied to a validated citation. Showing the model more sentences per
paper is the obvious next step for recall.

## Limitations

- Abstracts only; no full-text or PDF parsing.
- The rule-based verifier cannot handle paraphrase or multi-sentence reasoning.
- `data/corpus.jsonl` is a small 330-abstract demo subset; 30 of those abstracts are
  self-written Chinese examples (marked `selfbuilt-zh-demo`), not real papers.
- The default embedding model is English-only; set `SCICHECK_EMBED_MODEL=BAAI/bge-m3`
  for multilingual retrieval.

## Data and acknowledgements

SciFact (Wadden et al., 2020) is released under CC BY-NC 2.0 and is downloaded by
`make data`, not redistributed in this repository. This project started from the
`paper-claim-checker` teaching project and extends it with dense retrieval, the full
SciFact benchmark, the FastAPI service and the LLM-agent evaluation path.
