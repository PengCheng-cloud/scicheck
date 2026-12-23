# SciCheck: does a paper really say this?

[![CI](https://github.com/PengCheng-cloud/scicheck/actions/workflows/ci.yml/badge.svg)](https://github.com/PengCheng-cloud/scicheck/actions/workflows/ci.yml)

You write a claim. SciCheck reads papers and answers with one of three results:

- **Supported** or **contradicted**, always together with the exact sentence from the paper.
- **No proof found**: the papers it read do not decide the claim.
- **Not checked**: the language model could not be used. SciCheck says so and never guesses.

The papers come from a library of 5,183 scientific abstracts, or you bring your own.

![The page: a claim, the verdict, and the marked sentence inside the abstract](assets/page.png)

## The idea

A language model can invent a source, and an invented source looks exactly like a real one. So here the model never writes the source. It only points: "paper P2, sentence 4". The code looks up that sentence and copies it from the stored paper.

Three rules follow from this. Each one has tests.

1. **A verdict needs a sentence that the model was really shown.** If the model names a paper or sentence that was not in its prompt, the reply is rejected. It gets one second try, then the result is "not checked".
2. **A failure is never a finding.** No key, a timeout, a full service, a broken reply or a question that got lost on the way: all end as "not checked", with the reason.
3. **The reader can check it in seconds.** The page shows the whole abstract with the cited sentence marked, and every step that led to it.

What this does **not** promise: that the sentence really proves the claim. That is a judgement of the model, and it is wrong in some cases. The numbers below say how often. The model's short explanation is also not checked, and the page says so.

## How it works

```mermaid
flowchart TD
    A[Claim] --> B[Word search: BM25]
    A --> C[Meaning search: embeddings + FAISS]
    B --> D[Merge both lists, take 5 abstracts]
    C --> D
    D --> E{The model picks one action}
    E -->|search with other words| D
    E -->|abstain| F[No proof found]
    E -->|answer: label, paper, sentence numbers| G{Was this sentence in the prompt?}
    G -->|yes| H[Verdict + sentence copied from the paper]
    G -->|no: one second try| E
    G -->|no, twice| I[Not checked]
```

The model decides **how to look**: search again with other words, answer, or give up. The code decides **what counts**: which papers are shown, which sentences may be cited, and when to stop (4 rounds, 90 seconds).

## Results

Data: [SciFact](https://github.com/allenai/scifact), scientific claims written and labelled by experts. Model: `deepseek-v4.1-flash`, the name reported by the gateway that was used. The rules for all tests were written down before the runs: [results/PROTOCOL.md](results/PROTOCOL.md). Every answer is saved in [results/v1.0.0](results/v1.0.0).

"Source-correct" is the strict number: the label, the paper **and** the sentence match the annotation of the experts.

### Final test: 300 claims, one run
<!-- test -->
| Version | Source-correct verdicts | Verdict although nothing is annotated | Source-correct claims | Accuracy / macro-F1 | Not checked | Calls, tokens per claim |
|---|---|---|---|---|---|---|
| **Agent** (5 abstracts, may search again) | 136 of 192 = 71% (64% to 77%) | 26 of 112 | 74% | 0.813 / 0.817 | 1 | 1.98, 5,053 |
| One call, 5 abstracts | 129 of 170 = 76% (69% to 82%) | 19 of 112 | 74% | 0.793 / 0.792 | 0 | 1.06, 2,348 |
<!-- end -->

In this run, the gateway lost the claim and the papers of 15 requests, and the model invented some of its own. These 15 claims were found by their token count and asked again. **Without this repair the agent has 131 of 199 = 66% and an accuracy of 0.797.** The whole story is in [results/PROTOCOL.md](results/PROTOCOL.md). SciCheck now notices such a loss.

What this says:
- **The source is always real, the judgement is not always right.** Three of ten verdicts do not match the experts. That is why the page shows the marked sentence inside the whole abstract.
- **The loop did not beat one single call.** Each of them is right on 222 claims: 208 are the same, 14 only the loop gets right, 14 only the single call. The loop misses less evidence (21 against 37 of 188), but it gives more verdicts where nothing is annotated, and it costs twice the tokens. It stays because that was decided before the test. If cost matters most, use one call (`max_rounds=1`).
- **The rewrite did not clearly raise the score.** Version 0.4 had an accuracy of 0.800 and 123 of 183 = 67% source-correct verdicts. What changed: no more answers by keyword rules when the model fails (16 of 300 before), no citation of papers the model did not see, and a third of the code.

### Which design? 200 training claims
<!-- tuning -->
| Version | Source-correct verdicts | Verdict although nothing is annotated | Source-correct claims | Accuracy / macro-F1 | Not checked | Calls, tokens per claim |
|---|---|---|---|---|---|---|
| **Agent** (5 abstracts, may search again) | 98 of 132 = 74% (67% to 81%) | 19 of 75 | 77% | 0.830 / 0.827 | 0 | 1.72, 4,785 |
| One call, 5 abstracts | 89 of 115 = 77% (70% to 85%) | 13 of 75 | 76% | 0.815 / 0.818 | 0 | 1.0, 2,315 |
| One call, 10 abstracts | 90 of 122 = 74% (66% to 82%) | 17 of 75 | 74% | 0.810 / 0.815 | 0 | 1.0, 4,089 |
| Agent as in v0.4 (1-2 selected sentences per paper) | 82 of 110 = 74% (66% to 82%) | 11 of 75 | 73% | 0.810 / 0.811 | 0 | 2.28, 2,708 |
<!-- end -->

The rule before the runs: a difference counts from 12 claims on. So all four are a tie, and the version with the simplest code for reading papers was taken. The last version sees less of each paper, but it can also ask for the sentences around a sentence.

### Does a second search help? The claims whose paper the first search missed
<!-- missed -->
| Version | Annotated paper read | Source-correct |
|---|---|---|
| **Agent** (5 abstracts, may search again) | 7 of 19 | 4 of 19 |
| One call, 10 abstracts | 9 of 19 | 3 of 19 |
<!-- end -->

The second search repairs some misses. Showing ten papers at once repairs about as many.

### Does it read, or does it remember? 50 claims with the right paper hidden
<!-- removal -->
| "Not enough evidence" | Same verdict from another paper | Opposite verdict | Not checked |
|---|---|---|---|
| 42 | 7 | 1 | 0 |
<!-- end -->

The claims were ones the agent had answered correctly. With the annotated paper hidden, it mostly says that it found no proof, so it mostly reads. In the 7 cases with the same verdict it cited another paper on the same question.

### Search alone
<!-- search -->
| Search | hit@5 on 505 training claims | hit@5 on 188 test claims | MRR@10 training / test |
|---|---|---|---|
| Words only (BM25) | 0.891 | 0.899 | 0.829 / 0.808 |
| Meaning only (bge-small + FAISS) | 0.954 | 0.910 | 0.870 / 0.832 |
| **Both, merged 0.3 / 0.7** | 0.962 | 0.941 | 0.893 / 0.850 |
<!-- end -->

hit@5 means: at least one annotated paper is among the first five.

### Read these numbers with care
- The runs were made with commit `473dd8f`, the 15 repeated claims with `22ae3f0`. After that, only checks and error messages were changed: lost questions are noticed, the key never follows a redirect, wrong input is refused. The prompts are identical.
- **Not a blind test.** Search weights and the design were chosen on training claims. But three earlier ideas came from looking at results on these same 300 test claims: an agent instead of a fixed flow, no keyword rules as a fallback, and showing whole abstracts.
- "Nothing is annotated" does not always mean that the verdict is wrong. Another of the 5,183 abstracts may support the claim.
- The model may have seen SciFact during its training. The test with hidden papers looks at this.
- The numbers are for English biomedical abstracts. They say nothing about other texts.

## Try it

With Docker (the image contains the papers, the search index and the embedding model):

```bash
docker run -p 8000:8000 -e SCICHECK_API_KEY=... ghcr.io/pengcheng-cloud/scicheck:1.0.0
```

Then open http://localhost:8000. Without a key you can still read the recorded checks.

From source (Python 3.14):

```bash
make install
make data      # downloads SciFact and builds the library
make test      # offline, no key needed
make serve
```

The default model service is DeepSeek. Any service with the OpenAI chat format works: set `SCICHECK_BASE_URL` and `SCICHECK_MODEL` ([env.example](env.example)).

### Your own papers
- **On the page:** choose "My papers" and paste a text or open `.txt` files. The papers stay in your browser. With each check they go to the server and from there to the model service. The server does not store or log them. Do not use confidential texts.
- **In the terminal:** `.venv/bin/scicheck "a claim" --paper paper.txt`
- **A whole library:** put text files into a folder, then
  ```bash
  python scripts/build_corpus.py my_papers/ -o my_library.jsonl
  .venv/bin/scicheck "a claim" --library my_library.jsonl
  ```

### On AWS
[infra/](infra/README.md) puts the same image on AWS Lambda with one template, a cost alarm and the steps to remove everything.

## What is where

| File in `src/scicheck/` | Job |
|---|---|
| `corpus.py`, `tokenize.py` | read papers, cut text into sentences and search words |
| `bm25.py`, `dense.py`, `hybrid.py`, `pipeline.py` | word search (written from scratch), meaning search, merging, the library |
| `agent.py` | the loop: prompt, actions, rounds |
| `answer.py` | the gate: a verdict only with a sentence that was shown |
| `llm_client.py` | the call to the model: time limit, retries, clear errors |
| `api.py`, `guard.py`, `ui.py`, `cli.py` | web service, limits, page, command line |
| `evaluate.py` | all numbers in this file |

## Decisions

| Decision | Why | What it costs |
|---|---|---|
| The model gives sentence numbers, not quotes | a number can be checked, and the text comes from the paper | the model cannot join half sentences |
| Two searches | names like IL-6 need exact words, paraphrases need meaning | a second index and an embedding model |
| 0.3 for words, 0.7 for meaning | best values on 505 training claims | one more thing to choose again for another field |
| No keyword rules as a fallback | on 809 training claims the rules were right in only 56% of their verdicts | without a model there is no answer |
| Whole abstracts instead of 1-2 selected sentences per paper | no worse on 200 training claims (154 against 146 right), and it needs one action and two files less | almost twice the tokens |
| No second model call that checks the verdict | tested on 132 verdicts: it stopped 12 wrong ones but also 19 right ones | wrong verdicts stay visible as they are, the reader has to look |
| Own papers stay in the browser | nothing private to protect on the server, no accounts | no PDF, 12 papers at most |
| No vector database | FAISS compares all 5,183 vectors in milliseconds | the time grows with the number of papers; for millions an approximate index would be needed |

## Limits
- Abstracts and short texts only. No PDF, no full papers.
- One claim at a time, and one paper per verdict. It does not weigh several studies against each other.
- Limits per visitor and per day are counted in the memory of one server. Several copies would need a shared store.
- It is a reading help, not medical advice.

## How it was built
The project started from the teaching project `paper-claim-checker`. The code was written with the help of AI coding tools. The version before the rewrite, with its results, is in [results/v0.4.0](results/v0.4.0).

## Licence
Code: MIT. SciFact (Wadden et al., 2020) is published under CC BY-NC 2.0. It is downloaded by `make data` and while the image is built. The published image contains it for non-commercial demonstration. The recorded examples on the page show a few of its abstracts.
