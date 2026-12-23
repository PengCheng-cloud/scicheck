# Test protocol for v2

Written on 2026-12-23, before any run of v2 with a language model. Later additions get their own commit before the run they apply to. What happened is added below the line at the end; nothing above it is changed afterwards.

## The question
v1 showed whole abstracts to the model. v2 first finds the core sentences and shows only these.
1. Are the verdicts better, the same or worse?
2. Which part of v2 does the work: the sentences, the hunt (look around, search again) or the counter-check?

## Data
| Set | Claims | Used for |
|---|---|---|
| Core set | the 505 training claims with marked sentences | learning and testing the sentence scorer, offline |
| Tuning set | the 200 training claims of `v1.0.0/tuning_ids.txt` | choosing between the versions |
| Fresh set | 200 training claims in `v2/fresh_ids.txt` | one run of the chosen version |
| Dev set | the 300 SciFact dev claims | one run of the chosen version, next to v0.4 and v1.0.0 |

**Fresh set.** Drawn by `scripts/pick_fresh_claims.py` with a fixed seed. No run with a language model has used these claims: not the tuning runs, not the 100 claims of the old round test, not the 19 "missed" claims of v1. They share no marked paper with a used claim and are not almost the same sentence as one (less than half of the words in common). At most one claim per group of related claims. Same mix as the dev set: 75 no evidence, 83 support, 42 contradict.

**The dev set is not blind.** Results on these 300 claims were read in v0.4 and v1, and ideas for v2 came from there. It is only used to stand next to the older versions. The fresh set is the fairer number for v2.

**Weights.** The scorer has learned from the 505 training claims. A training claim is therefore always scored with the weights of the fold it was left out of (`v2/core_folds.json`). Training claims without marked sentences and all dev claims use the final weights. The weights used are saved in every row.

## Known before the model runs (offline, `v2/core.json`)
How often is a marked sentence still there after the cut? 505 training claims / 188 dev claims:

| | Training | Dev |
|---|---|---|
| Upper limit: the paper is among the five | 96.2% | 94.1% |
| v2: learned weights, 8 places for all papers together | 91.3% | 85.6% |
| Fixed weights, 8 places together | 87.1% | 85.1% |
| Fixed weights, 2 per paper (10 sentences) | 78.8% | 75.5% |
| Same words only, 2 per paper, close to v0.4 | 72.5% | 69.7% |

- Letting all sentences compete is better than 2 per paper, on both sets and for every ranking.
- The learned weights are clearly better on the training claims (kept: only they 29, only the fixed weights 8). On the dev claims this advantage is **not** confirmed (6 against 5). The marked sentence is first more often (54% against 48%), but this can be chance (p = 0.10).
- The floor stops none of these 809 training and 300 dev claims. So it cannot change any number here.
- No gate except "shown" and "arrived" may block. This was measured on the old verdicts of v1 (`v2/gates.json`).

## Versions
Same model, same search for papers, same rules in the prompt, same gates. Only this differs:

| Name | Sentences at first | Rounds | Counter-check |
|---|---|---|---|
| `v2` | 8 | up to 4 | yes |
| `v2-hunt` | 8 | up to 4 | no |
| `v2-one` | 8 | 1 | no |
| `v2-more` | 20 | 1 | no |

`W-loop` and `W-one` of v1.0.0 are not run again. Their saved answers for the tuning set and the dev set are used.

## Numbers, in this order
a. **Source-correct claims:** label, paper and at least one cited sentence match the annotation; a right "not enough evidence" counts too. **This number decides.**
b. Source-correct verdicts, out of all verdicts given.
c. Verdicts on claims where nothing is marked, and marked evidence that was missed.
d. Accuracy and macro-F1, to compare with older versions.
e. Not checked. Its own number; counts as wrong in (a) and (d).
f. Calls, tokens and seconds per claim.
g. For the hunt: was a marked sentence on the board after the first look, and at the end?

**CONFLICT** ("one paper supports, another contradicts") has no label in SciFact. We do not invent one. In all numbers above a CONFLICT counts by its first verdict, the one before the counter-check. All conflicts are listed separately with both sentences, without a "percent right".

95% intervals come from resampling the claims with a fixed seed. Two versions are compared claim by claim on the claims both answered, with a sign test.

## Step 1: choose the version (tuning set)
- **A difference counts from 12 claims on** (of 200), the same rule as in v1. Below that it is called a tie. A tie means "no difference found", not "equally good".
- **The product is `v2`,** because the hunt and the counter-check do things one look cannot do: repair a missed sentence, and look for the other side. A simpler version replaces it only if it has at least 12 more source-correct claims than `v2`. If there are several, the one with the most.
- **Is it only more text?** `v2-more` against `v2-one`. If 20 sentences are at least 12 claims better, 8 were too few and the README says so.
- **Does the hunt help?** `v2-hunt` against `v2-one`, and number (g). If it is a tie, the README says that the loop did not pay off in verdicts, and what it costs.
- **How large is chance?** `v2` and `v2-hunt` have the same prompt until the first verdict. So their numbers under (a) differ only by chance. If they are 12 or more apart, the rule of 12 is too weak, and no difference of this step is called real.
- **Counter-check:** it is judged by what it does to right answers. If more than 10% of the source-correct verdicts of `v2` become a CONFLICT, the label stays the first verdict and the other sentence is only shown below it.
- **Against v1:** `v2` is called better than whole abstracts only with at least 12 more claims than `W-loop` **and** `W-one`. With at least 12 fewer than one of them it is called worse.
- **Prompt:** it may be changed at most twice, before the first run on the tuning set. For trying out, only the 100 claims of `v0.4.0/rounds_train100_20261223.jsonl` are used. The four versions are then run with one and the same prompt (its hash is in every row).

## Step 2: final runs (one frozen commit)
1. The chosen version once on the 200 fresh claims.
2. The chosen version once on the 300 dev claims, next to v0.4, `W-loop` and `W-one`.
3. **Removal test,** 50 claims with a source-correct verdict from the dev run (fixed seed): once with the marked papers hidden, once with only the marked sentences hidden. How often does it say that nothing decides the claim?
4. **Errors:** for every wrong claim the first step that failed: paper not found, stopped by the floor, sentence not on the board, other sentence or paper than marked, stopped by a gate, judged wrong, not checked.

A comparison on the fresh set is possible with `W-one` from the tag `v1.0.0`. If it is done, it is run before anybody looks at the answers of v2 on these claims, and it is published.

No prompt, weight, limit or gate is changed after the first fresh claim was asked. If something must be repaired, it is written down here first, and both numbers are published.

## Repeats and lost questions
- At most 3 calls at the same time. Claims that end as "not checked" are asked again in at most two more passes, in every version. The headline number is the one after the repeats; the number before is printed next to it.
- **Lost questions** (the service passes on only a part of the text): the client notices most of them at once by the token count and asks again. After each run `scripts/find_lost_questions.py` checks all saved answers once more. An answer to a lost question is marked "not checked" and asked again under the same rule. Such answers are found only by length, never by right or wrong. The first answer stays in the file and both numbers are published.
- An answered claim is never asked again for any other reason.

## What is published either way
- All answers of all runs, with board, grades, gates and steps, also of versions that lost.
- If v2 is a tie with whole abstracts or worse, the README says so next to the first number. Then "the source sentence is found and shown with reasons" is still true, "better verdicts" is not.
- If the dev numbers are below those of v1.0.0 (222 of 300) or v0.4 (212 of 300), they are published anyway: no new run, no prompt change.

## What must stand next to the numbers
- The fresh set is a little easier than real use: the 19 claims whose paper the first search misses had to be left out, because v1 used them. So a marked paper is among the first five for all 125 fresh claims that have one (tuning set: 121 of 125). A marked sentence is among the 8 shown for 120 of them (tuning set: 112 of 125).
- 57 of the 200 fresh claims are related to a dev claim (same marked paper or at least half of the words in common).
- The idea for the 13 signals, the score range and the floor came from looking at all 505 training claims, so also at the fresh ones. The folds protect only the learned weights.
- "Marked" is not everything: experts marked the sentences they saw. Another sentence can be right too. "Other sentence or paper than marked" is therefore not always an error.
- The saved runs of v1 are older than the runs of v2. The model behind the same name can have changed.
- The model may have seen SciFact in training; the removal test looks at this.
- English biomedical abstracts only. Signals like "late in the abstract" may not hold for other texts.
- The model name is what the gateway reported.

## Commands
```
python -m scicheck.evaluate core
for s in v2 v2-hunt v2-one v2-more; do
  python -m scicheck.evaluate run --setup $s --claims results/v1.0.0/tuning_ids.txt --out results/v2/tuning_$s.jsonl; done
python scripts/find_lost_questions.py                    # with --mark, then the same run command again
python -m scicheck.evaluate compare results/v2/tuning_v2.jsonl results/v1.0.0/tuning_W-loop.jsonl
python -m scicheck.evaluate run --setup v2 --claims results/v2/fresh_ids.txt --out results/v2/fresh_v2.jsonl
python -m scicheck.evaluate run --setup v2 --claims test --out results/v2/test_v2.jsonl
python scripts/removal_test.py results/v2/test_v2.jsonl v2 papers
python scripts/removal_test.py results/v2/test_v2.jsonl v2 sentences
python -m scicheck.evaluate errors results/v2/fresh_v2.jsonl
```

---

# What happened

**2026-12-23, 13:45, before the first model run.** The table above is a little older than the code that was tested. Two repairs came first:
- The floor compared a relative score, so it never stopped anything: among five wrong papers there is always a best sentence. It now uses the absolute signal "closeness" (limit 0.692). It stops 3 of 505 training and 0 of 188 dev claims with a marked sentence, and 16 of 304 and 10 of 112 without one. So it **can** change a few numbers. `core.json` counts all sentences of the five papers. The agent looks at the 8 on the board and stops 19 and 11 of the claims without a marked sentence.
- The signal "numbers" no longer counts digits in names (IL-6, ALDH1). The weights were learned again: 91.5% kept on training claims, 85.6% on dev claims, learned against fixed 28 to 6 and 6 to 5. All current numbers are in `core.json`.

The gates were measured again after that (`gates.json`): strength stops 17 wrong and 4 right verdicts (first five papers: 7 and 4). The comment in `gates.py` still has the counts from before. It stays until the runs are over, because the file is part of the version hash.

**No prompt change was used.** Six of the 100 old claims were tried once with the real model. The prompt stayed as it was.

**Commit names.** The runs started at commit 5372e7d. Page, documents and packaging were changed while they ran, so some rows say "5372e7d-dirty" or have a later commit. The version hash in every row is the same in all runs of this page. It covers `pipeline.py`, `core.py`, `core_weights.json`, `board.py`, `agent.py`, `gates.py` and `answer.py`. It does not cover the search files, the model client, `config.py` and `evaluate.py`. Git shows no change to the search files, the model client and `evaluate.py` between 5372e7d and 0c197d4, the commit of the last runs (`evaluate.py` was changed after the runs, see the last paragraph); in `config.py` only the rule for a provider named in the environment changed, which the runs do not use.

**W-one of v1.0.0 on the fresh claims** is run directly after the tuning runs, before any answer of v2 on these claims exists.

**15:10, step 1 is finished.** Source-correct claims of 200: `v2` 148, `v2-hunt` 150, `v2-one` 150, `v2-more` 152, against `W-loop` 154 and `W-one` 151 of v1. No pair is 12 or more apart, so by the rules above:
- **The product is `v2`.** No simpler version is at least 12 claims better.
- **Against v1 it is a tie:** not better, not worse.
- **Only more text?** 20 sentences against 8: 152 and 150, a tie.
- **The hunt did not pay off in verdicts:** 150 with it, 150 without. It brings the marked sentence onto the board for 2 more claims (115 instead of 113 of 125; `v2` 117) and costs 1.82 instead of 1.03 calls. The counter-check costs another 0.5 calls.
- **Chance:** `v2` and `v2-hunt` are 2 claims apart.
- **Counter-check:** 4 of the 91 source-correct verdicts of `v2` became a CONFLICT (4%), below the limit of 10%. So CONFLICT stays a result of its own.
- No lost questions were found in the four runs.

**17:00, step 2.** The frozen version `v2` was run once on each set. Source-correct claims, all numbers after the repeats:

| | `v2` | `W-loop` (v1) | `W-one` (v1) |
|---|---|---|---|
| 200 fresh claims | **154** | not run | 150 |
| 300 dev claims | **206** | 222 | 222 |

- **Fresh claims: a tie.** Only `v2` right 15, only `W-one` right 11 (p = 0.56).
- **Dev claims: 16 fewer than v1.** On the claims both answered: 206 against 216 for `W-loop` (12 and 22, p = 0.12) and 206 against 216 for `W-one` (16 and 26, p = 0.16). Against v0.4: 206 and 206 (212 of 300 in the old table). As written above, these numbers are published, with no new run and no prompt change.
- **Not checked.** Dev: 26 claims after the first pass, 7 after the repeats. In 4 of the 7 the 90 seconds were over, in 2 the gateway was busy, in 1 the model gave two unusable replies. In v1 it was 1. `v2` asks more often per claim, so a slow gateway hurts it more. Before the repeats 197 dev claims were right. Fresh: 3 after the first pass (153 right), 0 after the repeats.
- **Not planned, counted after the runs:** tuning and dev claims together, on the claims both answered: `v2` 354, `W-loop` 370, only one of them right 18 and 34 (p = 0.036). So `v2` is probably a little worse than the agent of v1. Against `W-one` on all 700 claims: 508 and 517 (p = 0.41).
- **Hunt.** On dev it brought a marked sentence onto the board for 4 more claims (161, then 165 of 188). Sentences that only the counter-check found are not in this count; with them it is 170. Verdicts after the first search were right in 116 of 166 cases, after a later search in 11 of 30.
- **Conflicts.** 9 on dev and 4 on the fresh claims. 2 of 127 and 2 of 97 source-correct verdicts became a conflict. Only 1 of these 13 comes from the counter-check. In the others the model had already graded the opposite sentence before it. On the tuning claims 4 of the 6 conflicts come from the counter-check.
- **Gates**, on the 451 verdicts of the three runs (136 wrong, 315 right): strength would stop 8 wrong and 5 right, numbers 4 and 8, key words 22 and 15, direction 1 and 4. None may block.
- No lost questions were found, also not in the removal test.
- **Removal test, 17:30.** 50 claims with a source-correct verdict on dev. Marked papers hidden: 41 "not enough evidence", 9 the same verdict from another paper, 0 opposite (v1: 42, 7, 1). Only the marked sentences hidden: 20 "not enough evidence", 24 the same verdict from another sentence of the marked paper, 4 from another paper, 1 opposite, 1 not checked. Before the repeats 4 and 7 claims were not checked.

**Repaired after the runs,** with no effect on what the model saw in them (checked: the first board and the first question of all 700 claims are the same before and after): a crash in a warning for a rare wording of a fraction ("two third" without the s); a reply of the counter-check without grades now counts as unusable; two own papers with the same sentences count as one; own papers are no longer ranked by the order they were given; the floor in `core.json` now counts the 8 shown sentences. One count changed: a paper that only the counter-check brought no longer counts as found. In the error table for dev this moves 3 claims from "sentence not on the board" (19, now 16) to "paper not found" (4, now 7).
