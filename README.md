# SciCheck — Evidence-Grounded Scientific Claim Verification

[![CI](https://github.com/PengCheng-cloud/scicheck/actions/workflows/ci.yml/badge.svg)](https://github.com/PengCheng-cloud/scicheck/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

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
        evidence pool = every sentence shown to the model (the citation whitelist)
                     │
                     ▼
   ┌─► multi-round agent: each round the model picks ONE action ───────────────┐
   │      search  — re-query with a new wording, add sentences to the pool     │
   │      expand  — reveal the sentences around one sentence of one paper      │
   │      answer  — SUPPORT / CONTRADICT + doc_id + sentence ids               │
   │      abstain — NOT_ENOUGH_INFO                                            │
   └── search / expand (max 4 rounds, repeated actions blocked) ◄──────────────┘
                     │ answer
                     ▼
        citation check: cited sentences must be in the pool
                     │ fail → feedback, retry once → rule-based fallback
                     ▼
        verdict + paper + sentence + step-by-step trace
```

**The one idea behind the design:** an LLM asked about science will happily invent a
citation. Here the model is never trusted to remember sources — it can only point at
sentence ids the system itself showed it, the code checks every id, and when nothing in
the corpus backs a verdict the answer is "not enough evidence". The agent decides *how to
look* (search again, read more context); it does not get to decide *what counts as a source*.

Three verifiers share the same retrieval and can be compared on the same test set:

| `judge` | What it does | Needs a key |
|---|---|---|
| `rules` | direction/negation rules on the selected sentences | no |
| `llm` | fixed flow: retrieve → optional rewrite → judge once | yes |
| `agent` | multi-round loop above: model chooses search / expand / answer / abstain | yes |

## Run it with Docker

The image contains the API, a demo web page, the full SciFact corpus, the embedding model
and the pre-computed index, so it starts in seconds and needs no network at runtime.

```bash
docker run -p 8000:8000 ghcr.io/pengcheng-cloud/scicheck:latest
# open http://localhost:8000  (demo page)  ·  http://localhost:8000/docs  (API)
```

With the LLM agent (the key stays in an environment variable and is never baked into the image):

```bash
docker run -p 8000:8000 \
  -e SCICHECK_PROVIDER=deepseek -e SCICHECK_API_KEY=sk-... \
  ghcr.io/pengcheng-cloud/scicheck:latest
```

Or build from source: `docker compose up --build` (copy `env.example` to `.env` for LLM mode).

### Use your own papers

SciCheck is not tied to SciFact. Point it at any collection of abstracts or notes:

```bash
# a folder of .txt/.md files (first line = title), or a .csv/.jsonl with title + abstract
python scripts/build_corpus.py my_papers/ -o my_corpus.jsonl

docker run -p 8000:8000 \
  -v $PWD/my_corpus.jsonl:/data/corpus.jsonl:ro -e SCICHECK_CORPUS=/data/corpus.jsonl \
  -e HF_HUB_OFFLINE=0 ghcr.io/pengcheng-cloud/scicheck:latest
```

The new corpus is embedded once at start-up. For non-English text also set
`SCICHECK_EMBED_MODEL=BAAI/bge-m3` (`HF_HUB_OFFLINE=0` lets the container download it).

## Production notes

| Concern | What is implemented | Where |
|---|---|---|
| **Evaluation** | Retrieval (Recall@k, MRR), verdict (accuracy, macro-F1), evidence overlap and abstention metrics on the held-out SciFact dev set; thresholds tuned on train only; raw runs kept in `results/` | `src/scicheck/evaluate.py`, `make eval`, `make eval-llm` |
| **Tracing** | Every request gets an `X-Request-ID`, a one-line JSON log, and (on request) a step-by-step trace with tool inputs/outputs and token usage; Prometheus metrics at `/metrics` (requests, verdict mix, latency histogram, LLM calls and tokens) | `trace.py`, `guard.py`, `api.py` |
| **Deployment** | Multi-stage Docker image with the model and index baked in, health check, `docker compose`; GitHub Actions runs the tests, builds the image, smoke-tests the running container and publishes it to GHCR; version tags create a release | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` |
| **Security** | Model output is never trusted: citations are checked against a whitelist, with retry and rule-based fallback. Per-client rate limit, daily LLM call budget (falls back to the offline verifier instead of failing), optional bearer token, input length limits, non-root read-only container, secrets only via environment variables | `tools.py`, `orchestrator.py`, `guard.py` |

Runtime settings (all optional): `SCICHECK_RATE_LIMIT` (requests per client per minute, default 30),
`SCICHECK_LLM_DAILY_BUDGET` (default 500 calls per day), `SCICHECK_API_TOKEN`,
`SCICHECK_TRUST_PROXY=1` when behind a reverse proxy.

## What is in here

| Component | File | Notes |
|---|---|---|
| Lexical retrieval | `src/scicheck/bm25.py` | BM25 implemented from scratch, inverted index |
| Dense retrieval | `src/scicheck/dense.py` | sentence-transformers (`BAAI/bge-small-en-v1.5`) + FAISS, on-disk embedding cache |
| Hybrid fusion | `src/scicheck/hybrid.py` | min-max normalisation, weighted sum, agreement bonus |
| Evidence selection | `src/scicheck/locate.py` | picks the 1–2 sentences that carry the claim |
| Rule-based verifier | `src/scicheck/judge.py`, `polarity.py` | direction/negation matching + abstention thresholds; runs fully offline |
| Multi-round agent | `src/scicheck/agent.py` | action loop (search / expand / answer / abstain), evidence pool as citation whitelist, repeated-action guard, round limit, rule fallback |
| Fixed-flow LLM judge | `src/scicheck/orchestrator.py`, `tools.py` | plan / rewrite / judge, JSON output, citation whitelist, retry, fallback, step limit |
| LLM client | `src/scicheck/llm_client.py` | any OpenAI-compatible endpoint (DeepSeek, OpenAI, Qwen, Ollama) |
| HTTP API | `src/scicheck/api.py` | FastAPI: `/verify`, `/health`, `/metrics`, `/documents/{id}`, demo page at `/` |
| Guards | `src/scicheck/guard.py` | rate limiter, daily LLM budget, Prometheus metrics, bearer token |
| Own corpus | `scripts/build_corpus.py` | turns a folder of text files or a CSV into a corpus |
| Evaluation | `src/scicheck/evaluate.py` | retrieval, verdict, evidence and abstention metrics + ablations |

## Quick start (macOS / Linux)

```bash
make install      # venv + dependencies (downloads torch on first run)
make test         # 70 offline tests
make data         # downloads SciFact and builds the 5,183-abstract corpus
make demo         # three example claims with retrieval scores
make serve        # demo page at http://127.0.0.1:8000, API docs at /docs
make docker       # build the image locally; make docker-run starts it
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
make eval-llm      # fixed-flow LLM judge
make eval-agent    # multi-round agent (same 300 claims; prints rounds, tokens, citation pass rate)
```

`POST /verify` takes `"judge": "auto" | "agent" | "llm" | "rules"`. The default `auto` runs the
multi-round agent when a key is configured and the offline rules otherwise. `SCICHECK_AGENT_ROUNDS` sets the
round limit (default 4, hard cap 8).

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
| Fixed-flow LLM judge (deepseek-chat), BM25 + dense | 0.663 | 0.665 |
| Fixed-flow LLM judge (deepseek-v4.1-flash), BM25 + dense | 0.653 | 0.657 |
| **Multi-round agent (deepseek-v4.1-flash), BM25 + dense** | **0.800** | **0.798** |

Same model, same 300 claims, fixed flow vs. multi-round agent:

| | Fixed flow | Multi-round agent |
|---|---|---|
| Accuracy / macro-F1 | 0.653 / 0.657 | **0.800 / 0.798** |
| Abstains on claims that do have evidence | 42.6% | **14.9%** |
| Abstains correctly on no-evidence claims | 85.7% | 79.5% |
| Correct when committing to SUPPORT/CONTRADICT | 80.6% (100/124) | 82.5% (151/183) |
| Chosen sentence overlaps annotated evidence | 75.0% | 85.4% |
| Citation checks passed | — | 171/171 |
| Fell back to the rule verifier | 16/300 | 16/300 |
| Tokens per claim | ~1.5k | ~2.7k |

The agent used 2.35 rounds per claim on average (273 extra searches, 104 context expansions).

When the right paper is selected, the chosen sentence overlaps the annotated evidence
in 72.8% of cases. Raw outputs are in `results/`.

The fixed-flow LLM judge is deliberately conservative: when it does commit to SUPPORT or CONTRADICT it
is right 86% of the time (98 of 114 verdicts), and it abstains correctly on 90% of the
claims that have no evidence in the corpus. The price is recall — it abstains on 45% of the
claims that do have evidence, mostly because it only sees the 1–2 selected sentences per
paper. 299 of 300 runs passed citation validation; one fell back to the rule-based verifier.
Cost: 598 model calls, about 1.5k tokens per claim.

**Reading these numbers honestly:** dense retrieval fixes most retrieval misses
(Recall@5 0.878 → 0.947). The rule-based verifier only matches surface direction words
(55% accuracy); the LLM agent lifts accuracy to 66% and macro-F1 from 0.505 to 0.665 while
keeping every verdict tied to a validated citation. The fixed flow's weak spot is over-abstention,
because it only sees 1–2 sentences per paper. The multi-round agent can expand the context
around a sentence or search again before deciding: with the same model it cuts wrong
abstentions from 43% to 15% and lifts accuracy from 0.653 to 0.800, at about 1.8× the tokens.

## Limitations

- Abstracts only; no full-text or PDF parsing.
- The rule-based verifier cannot handle paraphrase or multi-sentence reasoning.
- `data/corpus.jsonl` is a small 330-abstract demo subset; 30 of those abstracts are
  self-written Chinese examples (marked `selfbuilt-zh-demo`), not real papers.
- The default embedding model is English-only; set `SCICHECK_EMBED_MODEL=BAAI/bge-m3`
  for multilingual retrieval.

## Data and acknowledgements

The code is MIT-licensed. SciFact (Wadden et al., 2020) is released under CC BY-NC 2.0; it is
downloaded by `make data` and during the Docker build, and is not stored in this repository.
The published image includes the corpus for non-commercial demonstration use under that licence. This project started from the
`paper-claim-checker` teaching project and extends it with dense retrieval, the full
SciFact benchmark, the FastAPI service and the LLM-agent evaluation path.
