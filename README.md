# SciCheck: from 5,183 papers to one sentence

[![CI](https://github.com/PengCheng-cloud/scicheck/actions/workflows/ci.yml/badge.svg)](https://github.com/PengCheng-cloud/scicheck/actions/workflows/ci.yml)

You write a claim. SciCheck finds the one sentence that supports or contradicts it, copies it word for word from the paper, and shows why it chose this sentence. If no sentence decides the claim, it says so.

**Search finds the core sentence. The language model judges it. Code decides.**

![The page: the funnel from 5,183 papers down to one sentence, the sentence in large type and marked, and below it the points that show why this sentence won](assets/page.png)

## The core: finding the sentence

A paper does not prove a claim. One sentence in it does. The rest of an abstract is mostly background and method. So SciCheck ranks sentences, not only papers.

![The funnel for a real claim: 5,183 papers, 37 candidates, 5 papers, 49 sentences, 8 core sentences, 1 sentence](assets/flow.svg)

1. **5,183 papers to about 33 candidates:** two searches, 20 papers each, by same words (BM25) and by similar meaning (embeddings).
2. **To 5 papers:** both lists are merged, 0.3 for words and 0.7 for meaning.
3. **To about 48 sentences:** code gives every sentence of these papers 13 signals and one score.
4. **To 8 sentences:** the sentences of all papers compete for 8 places.
5. **To 1 sentence:** the model judges the 8, code checks the answer and copies the sentence.

### 13 signals that a person can read

Each signal is a number from 0 to about 1, times a learned weight (in brackets). The sum, scaled to 0 to 1, is the core score. So the page can explain every point.

| Question | Signals |
|---|---|
| Is the sentence about the claim? | same words (1.0), rare words covered (5.4), similar meaning (5.2), meaning with title (6.9), closeness (2.5), same numbers (1.4) |
| Does it state a result? | result words (0.5), method words (-3.3), length (5.2) |
| Where does it stand? | late in the abstract (7.5), last sentence (-2.8), paper found early (5.0), close neighbour (1.6) |

The weights come from 505 training claims for which experts marked the proof sentence ([core.py](src/scicheck/core.py), [train_core.py](scripts/train_core.py)). Below, every training claim is scored with weights that have not seen it.

### The competition

There are 8 places for all papers together. Every paper keeps one, so a second opinion is not lost. The others go to the best sentences, from any paper, but to at most half of an abstract (rounded up).

This repairs the first idea. Version 0.4 took one or two sentences **per paper**. That threw away good sentences of a good paper and kept weak sentences of a weak one. Is a sentence that experts marked still there after the cut?

| | 505 training claims | 188 dev claims |
|---|---|---|
| Old way, close to version 0.4: same words, 2 sentences per paper | 72.5% | 69.7% |
| **Now: 13 signals, 8 places for all papers together** | **91.5%** | **85.6%** |
| Same 13 signals, 2 per paper | 86.3% | 82.4% |
| Same 13 signals, 10 places together | 93.3% | 87.2% |
| Upper limit: a marked paper is among the five | 96.2% | 94.1% |

- **New against old:** 34 dev claims are kept only by the new way, 4 only by the old way (p = 6e-07). The 8 sentences are 22% of the text of the five papers.
- **The solid finding: let all sentences compete.** With the same score, 10 places together beat 2 per paper, also on the dev claims (p = 0.012).
- **Not confirmed: that learned weights rank better.** They put the marked sentence first in 61.6% of the training claims (fixed weights: 46.9%), but on dev in 54.3% against 48.4%. This can be chance (p = 0.099). On the 76 dev claims whose marked papers are not marked for any training claim, meaning alone is just as good (52.6% each).

## Then judge it

```mermaid
flowchart TD
    A["Claim"] --> B["Code: from 5,183 papers to 8 core sentences"]
    B --> F{"Code: is any sentence close to the claim?"}
    F -->|"no, the model is not asked"| N["No deciding sentence"]
    F -->|yes| M{"Model: grade the sentences, pick one step"}
    M -->|look around| L["Code: open the sentence before and after"]
    L --> M
    M -->|search again| S["Code: search with other words, at most 4 new sentences"]
    S --> M
    M -->|stop| N
    M -->|answer| G{"Code: was the sentence shown? Do label and grade agree?"}
    G -->|"no, one second try"| M
    G -->|"no, twice"| X["Not checked"]
    G -->|yes| C["Code searches other papers for the opposite, model grades what is new"]
    C -->|nothing against it| V["Supported or contradicted, with the copied sentence"]
    C -->|another paper says the opposite| K["Conflict, with both sentences"]
    classDef model fill:#fff3d6,stroke:#b7791f,color:#1a202c
    classDef result fill:#e3f4ee,stroke:#0f766e,color:#1a202c
    class M model
    class N,X,V,K result
```

- **The floor.** If no sentence is close to the claim, code stops before any model call. The first version compared the sentences only with each other and never stopped anything: the best sentence of five wrong papers always looks good. Now the limit is an absolute closeness. It stops 11 of 12 off-topic claims written by hand (the moon and cheese, the Eiffel Tower, bitcoin), but not "Vitamin C cures the common cold". On SciFact it stops 19 of 304 training and 11 of 112 dev claims without a marked sentence, and wrongly 3 of 505 and 0 of 188 with one.
- **The hunt.** Each round the model grades the sentences (supports, contradicts, or decides nothing) and picks one step: answer, look around, search again, or stop and say what kind of sentence is missing. At most 4 rounds and 90 seconds.
- **No progress, no repeat.** A search that brings no new sentence closes the search. The same search twice is refused.
- **The counter-check.** With its answer the model writes the opposite of the claim. Code searches the other papers for it. The model grades what is new and is not told its first verdict. If another paper says the opposite, the result is a **conflict**, with both sentences.

## Checked by code

The model never writes a quote. It names a sentence, for example S3, and code copies the text from the paper. So a source sentence cannot be invented. If something fails (no key, a timeout, a lost question, two unusable replies), the result is "not checked", with the reason, and never a guess.

Six gates look at every answer. **A gate must be measured before it may block:** it has to stop at least 5 wrong verdicts, and at least 2 for each right one. This must also hold for verdicts whose paper was among the first five (added after the first count). Measured on 253 old verdicts, 175 right and 78 wrong:

| Gate | Question | Would stop | Effect |
|---|---|---|---|
| shown | Was the sentence shown to the model? | not counted: without it there is no basis | **blocks** |
| arrived | Did the whole question reach the model? | not counted: without it there is no basis | **blocks** |
| strength | Is the core score of the sentence at least 0.5? | 17 wrong, 4 right (first five papers: 7 and 4) | warns |
| numbers | Are the numbers of the claim in or next to the sentence? | 2 wrong, 5 right | warns |
| key words | Is one of the 3 rarest words of the claim in the sentence or title? | 14 wrong, 9 right | warns |
| direction | Does the claim say "increases" and the sentence "reduced"? | 0 wrong, 0 right | warns |

Counted again on the 451 verdicts of v2 (136 wrong, 315 right): strength 8 wrong and 5 right, numbers 4 and 8, key words 22 and 15, direction 1 and 4. No gate reaches the rule, so they still only warn.

**Not promised:** that the sentence really proves the claim. This is a judgement of the model, and it can be wrong. Its short explanation on the page is not checked either.

## Results

Data: [SciFact](https://github.com/allenai/scifact), claims written and labelled by experts. Model: `deepseek-v4.1-flash`, the name that the gateway reported. All rules were written down before the runs: [results/v2/PROTOCOL.md](results/v2/PROTOCOL.md). Every answer is saved in [results/](results/README.md).

**Source-correct** is the strict number: label, paper **and** sentence match the experts. For claims, a right "no deciding sentence" counts too.

**Are the verdicts of v2 better than those of v1, which showed the model five whole abstracts? No.**

| Right claims | v2: core sentences | v1: agent, whole abstracts | v1: one call, whole abstracts |
|---|---|---|---|
| 200 tuning claims | 148 | 154 | 151 |
| **200 fresh claims** | **154** | not run | 150 |
| 300 dev claims | 206 | 222 | 222 |

- **Tuning and fresh claims: a tie.** The rule from before the runs: a difference counts from 12 of 200 claims on.
- **Dev claims: 16 fewer.** 7 of them were not checked, 6 because the gateway was busy or slow, and count as wrong. On the claims that both answered it is 206 against 216 (p = 0.12 and 0.16).
- **Taken together, v2 is probably a little worse than the v1 agent:** on the tuning and dev claims that both answered 354 against 370 (p = 0.036, counted after the runs).

**What the core sentences do give:** each verdict rests on a few sentences, and for each one the page shows why it was chosen. For each wrong answer it is known which step failed. v2 needs 23% to 32% fewer tokens than the v1 agent, and one look at 8 sentences needs a third fewer than one call with five abstracts, also a tie.

### Is the sentence found? Offline, no model
<details>
<summary>All rankings and cuts</summary>

<!-- core -->
| Claims | Ranking of all sentences | Marked sentence first | in the top 3 | in the top 5 | kept: 8 places for all papers together | kept: 10 places together | kept: 2 per paper (close to v0.4) |
|---|---|---|---|---|---|---|---|
| 505 training claims | same words (BM25) | 40.6% | 63.0% | 73.1% | 78.4% with 18% of the text | 82.6% with 22% of the text | 72.5% with 23% of the text |
| 505 training claims | similar meaning (embedding) | 42.2% | 71.7% | 81.0% | 80.8% with 18% of the text | 85.9% with 22% of the text | 74.9% with 23% of the text |
| 505 training claims | both, fixed weights | 46.9% | 77.0% | 86.1% | 87.1% with 19% of the text | 91.3% with 24% of the text | 78.8% with 24% of the text |
| 505 training claims | **13 signals, learned weights** | 61.6% | 82.4% | 89.7% | 91.5% with 22% of the text | 93.3% with 27% of the text | 86.3% with 27% of the text |
| 505 training claims | upper limit (paper found) | 96.2% | 96.2% | 96.2% | 96.2% | 96.2% | 96.2% |
| 188 dev claims | same words (BM25) | 38.8% | 60.1% | 68.6% | 75.5% with 18% of the text | 78.2% with 23% of the text | 69.7% with 23% of the text |
| 188 dev claims | similar meaning (embedding) | 51.6% | 72.9% | 80.3% | 81.9% with 19% of the text | 84.0% with 23% of the text | 75.0% with 23% of the text |
| 188 dev claims | both, fixed weights | 48.4% | 75.5% | 84.6% | 85.1% with 19% of the text | 87.2% with 24% of the text | 75.5% with 24% of the text |
| 188 dev claims | **13 signals, learned weights** | 54.3% | 77.7% | 83.0% | 85.6% with 22% of the text | 87.2% with 27% of the text | 82.4% with 28% of the text |
| 188 dev claims | upper limit (paper found) | 94.1% | 94.1% | 94.1% | 94.1% | 94.1% | 94.1% |
<!-- end -->

</details>

### Which version? 200 training claims
A difference counts from 12 claims on. Below that it is a tie.

<!-- design -->
| Version | Source-correct verdicts | Verdict although nothing is annotated | Source-correct claims | Accuracy / macro-F1 | Not checked | Calls, tokens per claim | Shown as conflict |
|---|---|---|---|---|---|---|---|
| **v2**: hunt on 8 core sentences + counter-check | 91 of 125 = 73% (65% to 80%) | 18 of 75 | 148 of 200 | 0.815 / 0.813 | 0 | 2.35, 3,696 | 6 |
| v2 without the counter-check | 93 of 128 = 73% (65% to 80%) | 18 of 75 | 150 of 200 | 0.830 / 0.826 | 0 | 1.82, 3,116 | 5 |
| One look at 8 core sentences | 87 of 113 = 77% (69% to 85%) | 12 of 75 | 150 of 200 | 0.810 / 0.813 | 0 | 1.03, 1,566 | 3 |
| One look at 20 sentences | 89 of 114 = 78% (70% to 85%) | 12 of 75 | 152 of 200 | 0.825 / 0.828 | 0 | 1.01, 2,033 | 1 |
| v1: agent, 5 whole abstracts | 98 of 132 = 74% (67% to 81%) | 19 of 75 | 154 of 200 | 0.830 / 0.827 | 0 | 1.72, 4,785 | - |
| v1: one call, 5 whole abstracts | 89 of 115 = 77% (70% to 85%) | 13 of 75 | 151 of 200 | 0.815 / 0.818 | 0 | 1.0, 2,315 | - |
<!-- end -->

### Does the hunt bring the marked sentence into view?
<!-- hunt -->
| Version | Marked sentence seen in the first look | seen at the end of the hunt | Claims with look around | Claims with a second search | Sentences seen per claim | Calls per claim |
|---|---|---|---|---|---|---|
| **v2**: hunt on 8 core sentences + counter-check | 113 of 125 | 117 of 125 | 8 | 85 | 11.8 | 2.35 |
| v2 without the counter-check | 113 of 125 | 115 of 125 | 8 | 83 | 10.1 | 1.82 |
| One look at 8 core sentences | 113 of 125 | 113 of 125 | 0 | 0 | 8.0 | 1.03 |
| One look at 20 sentences | 117 of 125 | 117 of 125 | 0 | 0 | 19.4 | 1.01 |
<!-- end -->

**The hunt did not pay off in verdicts:** 150 right claims with it, 150 with one look. It costs 0.8 calls more. v2 keeps it because one look can neither repair a missed sentence nor look for the other side. That was decided before the runs. On the dev claims the hunt and the counter-check brought the marked sentence into view for 4 more claims (165 instead of 161 of 188).

**The counter-check** showed 19 conflicts in 700 claims. 8 of the 315 right verdicts became a conflict (3%).

### 200 fresh claims, never used with a model before
<!-- fresh -->
| Version | Source-correct verdicts | Verdict although nothing is annotated | Source-correct claims | Accuracy / macro-F1 | Not checked | Calls, tokens per claim | Shown as conflict |
|---|---|---|---|---|---|---|---|
| **v2**: hunt on 8 core sentences + counter-check | 97 of 130 = 75% (67% to 82%) | 18 of 75 | 154 of 200 | 0.830 / 0.827 | 0 | 2.23, 3,334 | 4 |
| v1: one call, 5 whole abstracts | 89 of 121 = 74% (66% to 82%) | 14 of 75 | 150 of 200 | 0.825 / 0.818 | 0 | 1.0, 2,401 | - |
<!-- end -->

### 300 dev claims, next to the older versions
<!-- dev -->
| Version | Source-correct verdicts | Verdict although nothing is annotated | Source-correct claims | Accuracy / macro-F1 | Not checked | Calls, tokens per claim | Shown as conflict |
|---|---|---|---|---|---|---|---|
| **v2**: hunt on 8 core sentences + counter-check | 127 of 196 = 65% (58% to 71%) | 29 of 112 | 206 of 300 | 0.787 / 0.797 | 7 | 2.63, 3,439 | 9 |
| v1: agent, 5 whole abstracts | 136 of 192 = 71% (64% to 77%) | 26 of 112 | 222 of 300 | 0.813 / 0.817 | 1 | 1.98, 5,053 | - |
| v1: one call, 5 whole abstracts | 129 of 170 = 76% (69% to 82%) | 19 of 112 | 222 of 300 | 0.793 / 0.792 | 0 | 1.06, 2,348 | - |
| v0.4: agent (16 of 300 answered by its keyword rules) | 123 of 183 = 67% (60% to 74%) | 23 of 112 | 212 of 300 | 0.800 / 0.798 | 0 | not saved | - |
<!-- end -->

The v1 agent has 222 right claims after 15 lost questions were asked again, 213 before. One single call also has 222, with half the tokens. More about v1: [results/v1.0.0](results/v1.0.0) and the README of the tag [v1.0.0](https://github.com/PengCheng-cloud/scicheck/tree/v1.0.0).

### Which step fails first?
<!-- errors -->
| First step that failed | 200 tuning claims | 200 fresh claims | 300 dev claims |
|---|---|---|---|
| paper not found | 2 | 0 | 7 |
| stopped by the floor | 1 | 0 | 0 |
| sentence not on the board | 6 | 5 | 16 |
| other sentence or paper than marked | 10 | 9 | 13 |
| stopped by a gate | 0 | 0 | 0 |
| judged wrong | 33 | 32 | 51 |
| not checked | 0 | 0 | 7 |
| all wrong claims | 52 | 46 | 94 |
<!-- end -->

Most wrong claims are lost in the judgement, not in the search: the marked sentence was there, and the model judged it differently, or it gave a verdict where the experts marked nothing. The second loss on dev is the cut to 8 sentences (16 claims). Whole abstracts do not have this loss.

### Does it read, or does it remember? 50 right claims, checked again with the source hidden
<!-- removal-v2 -->
| Hidden | "Not enough evidence" | Same verdict from another sentence | Opposite verdict | Conflict | Not checked |
|---|---|---|---|---|---|
| the marked papers | 41 | 9 | 0 | 0 | 0 |
| only the marked sentences | 20 | 28 | 1 | 0 | 1 |
<!-- end -->

- **Without the paper** it mostly says that nothing decides the claim. So most verdicts need the text on the board and do not come from memory. In 9 cases another paper gave the same verdict.
- **Without only the marked sentence** it found the same answer in another sentence of the same paper for 24 claims, and in another paper for 4. An abstract often says its result more than once. The sentence that experts marked is a proof, but often not the only one.

### Read these numbers with care
- **The dev claims are not a blind test.** Ideas for v1 and v2 came from results on them. The fresh claims are the fairer number, but the idea for the signals and the limit of the floor came from training claims, and the fresh claims are training claims too.
- Experts marked the sentences they saw. A verdict where nothing is annotated, or with another sentence, is not always wrong.
- The model may have seen SciFact during its training. The test with hidden sources looks at this.
- The numbers are for English biomedical abstracts. They say nothing about other texts.

## Try it

The image contains the papers, the search index and the embedding model:

```bash
docker run -p 8000:8000 -e SCICHECK_API_KEY=... ghcr.io/pengcheng-cloud/scicheck:latest
```

Open http://localhost:8000. **Without a key** the page still finds and explains the core sentences and shows recorded checks. Only the judgement is missing. The same search as an API:

```bash
curl -s localhost:8000/find -H "content-type: application/json" \
  -d '{"claim": "ALDH1 expression is associated with better prognosis in breast cancer."}'
```

From source (Python 3.14):

```bash
make install
make data      # downloads SciFact and builds the library
make test      # more than 270 tests, offline, no key needed
make serve
```

The default model service is DeepSeek. Any service with the OpenAI chat format works: set `SCICHECK_BASE_URL` and `SCICHECK_MODEL` ([env.example](env.example)).

**Your own papers**
- **On the page:** choose "My papers". The texts are kept in your browser. For a check they go to the server, and the picked sentences and titles go to the model service. The server does not store or log them. Do not use confidential texts.
- **In the terminal:** `.venv/bin/scicheck "a claim" --paper paper.txt --steps`
- **A whole library:** put text files into a folder, then
  ```bash
  .venv/bin/python scripts/build_corpus.py my_papers/ -o my_library.jsonl
  .venv/bin/scicheck "a claim" --library my_library.jsonl
  ```

**On AWS:** [infra/](infra/README.md) puts the same image on AWS Lambda, with a cost alarm and the steps to remove everything.

## What is where

![Map of the project: find papers, find the sentence, judge it, check it, prove it, use it](assets/mindmap.svg)

| Files in `src/scicheck/` | Job |
|---|---|
| **`core.py`**, `core_weights.json` | **the heart: 13 signals, the score, the competition for 8 places** |
| `pipeline.py`, `bm25.py`, `dense.py`, `hybrid.py` | the library and the search for papers (BM25 is written from scratch) |
| `board.py`, `agent.py`, `llm_client.py` | what the model can see, the hunt with its prompts, the model call |
| `gates.py`, `answer.py` | the six gates, the result with the copied sentence |
| `api.py`, `ui.py`, `cli.py`, `evaluate.py` | service, page, command line, the numbers in the result tables |

## Decisions

| Options | Choice | Reason | Price |
|---|---|---|---|
| The model sees whole abstracts, or 2 sentences per paper, or the 8 best | the 8 best | a marked sentence is there for 91.5% / 85.6% of the claims (training / dev), with 22% of the text | for 14% of the dev claims it is not in the first look |
| Cut per paper, or let all compete | compete | 87.2% against 82.4% on dev, with the same score | one strong paper can take 4 of the 8 places |
| Fixed or learned weights | learned | marked sentence first: 61.6% against 46.9% in training, on dev not confirmed | "late in the abstract" may not help for other texts |
| The model gives quotes or sentence ids | ids | code can check an id, the text comes from the paper | it cannot join half sentences |
| One look or a hunt | hunt | it can repair a missed sentence and show a conflict. It did **not** give more right claims: 150 of 200 with it and without it (v1: 222 of 300 both) | 1.82 calls per claim against 1.03, with the counter-check 2.35 |
| Judge the same sentence twice, or look for the other side | other side | in v1 a second look would have stopped 12 wrong and 19 right verdicts | one more call |
| Checks of the content block or warn | warn | the key words gate would stop 14 wrong and 9 right | a wrong verdict can pass with a warning |
| Keyword rules when the model fails, or no answer | no answer | the rules were right in only 56% of their verdicts (809 training claims) | no model, no verdict |
| Vector database or FAISS in memory | FAISS | compares all 5,183 vectors in less than one millisecond | millions of papers need another index |

## Limits
- Abstracts and short texts only. No PDF, no full papers. Own papers: 12 at most, 6,000 characters each.
- If the right paper is not among the first five, only a second search can still find it.
- Conflict means one sentence against another. SciCheck does not weigh many studies against each other.
- The limits per visitor and per day are counted in the memory of one server. Several copies would need a shared store.
- It is a reading help, not medical advice.

## How it was built
The project started from the teaching project `paper-claim-checker`. The code was written with the help of AI coding tools. Version 0.4 showed the model selected sentences, version 1.0.0 whole abstracts. Version 2 goes back to sentences and repairs how they are chosen.

## Licence
Code: MIT. SciFact (Wadden et al., 2020) is published under CC BY-NC 2.0. It is downloaded by `make data` and while the image is built. The published image contains it for non-commercial demonstration. The recorded examples and the pictures show a few of its sentences.
