# Test protocol for v1.0.0

Written before the runs it describes. Later additions get their own commit before the run they apply to.

## Data
- **Test set:** the 300 SciFact dev claims. No model run on them before the final run, which happens once on one frozen commit. (The search numbers on the 188 test claims with a paper were printed once after search was frozen; no decision used them.)
- **Search set:** the 505 SciFact training claims that have an annotated paper. Offline, no model calls.
- **Tuning set:** 200 training claims, drawn with a fixed seed. They have no similar test claim (word overlap below 0.7), share no annotated paper with the test set, and were not used in the earlier 100-claim test. At most one claim per group of related claims. Label mix like the test set: 75 no evidence, 83 support, 42 contradict.
- **Missed set:** all training claims whose annotated paper is not in the first top 5 after search is frozen.

## Search decisions (search set only)
1. New word cutter (keeps single letters and digits, so IL-6 and IL-4 differ): keep it if Recall@5 is at least 0.950 and MRR@10 falls by at most 0.01. Today: 0.960 and 0.893.
2. The +0.08 bonus for papers found by both searches: remove it if this loses fewer than 3 of the 505 claims in Recall@5 and MRR@10 falls by at most 0.01.
3. Weights stay at 0.3 (words) and 0.7 (meaning); see `v0.4.0/fusion_weights_train_20261223.json`.
Search is frozen after this. "Recall@5" here means: at least one annotated paper is among the first 5. The code and later texts call it hit@5.

## Numbers, in this order
a. **Source-correct verdicts:** label, paper and at least one cited sentence match the annotation.
b. **Verdicts on claims without annotated evidence** (lower is better).
c. **Source-correct claims:** like (a), and a right "not enough evidence" counts as correct.
d. Accuracy and macro-F1, to compare with v0.4.
e. **Not checked** (the model could not be reached or gave unusable output). Its own number; counts as wrong in (c) and (d).
f. Model calls, tokens and seconds per claim.
95% intervals come from resampling the claims with a fixed seed. For two versions we also show how many claims only one of them got right.

## Design decisions (tuning set only)
Four versions with the same rules, model and search. Only the text shown and the possible actions differ:
- `S-loop`: 1-2 selected sentences per paper, up to 4 rounds (search again / expand / answer / abstain).
- `W-one`: 5 whole abstracts, one call.
- `W-ten`: 10 whole abstracts, one call.
- `W-loop`: 5 whole abstracts, up to 4 rounds (search again / answer / abstain).

"Really better" means at least 12 more source-correct claims out of 200. With about 40 claims where two versions differ, chance alone can give about 12.
- **View:** whole abstracts win unless S-loop is really better than W-loop. A tie goes to whole abstracts, because the expand action and the sentence choice by word overlap can then be removed.
- **Loop:** it stays in the product either way, because its job is to find a paper the first search missed. Whether it pays off is reported openly: W-one and W-ten are printed next to it, and the missed set shows how often a second search brings the annotated paper into view. If there is no gain, the README says so.
- **Second check** (does the cited sentence alone prove the claim?): adopt it only if it stops at least 5 wrong verdicts and at least 2 wrong ones for each right one.
- The prompt text may be changed at most twice, only on the tuning set and before the four versions are compared.
- Runs use at most 3 parallel calls. Claims that end as "not checked", for whatever reason, are asked again in at most two more passes, in every version. Two versions are compared on the claims both answered. The headline number is the one after the repeats; the number before is printed next to it.

## Final runs (one frozen commit)
- The final version once on the 300 test claims, and `W-one` once for comparison.
- **Removal test:** 50 claims with a source-correct verdict, their annotated papers hidden from search. How often does the system abstain?
- If the accuracy is lower than the 0.800 of v0.4, it is published anyway: no new run, no prompt change.

- **Hand check:** 60 random verdicts from the final run (fixed seed). The author sees the claim, the title and the cited sentences, but not the verdict, and writes support, contradict, neither or "do not understand". Agreement is reported in three groups: matches the annotation; right label from another paper or sentence; wrong label.

## What must stand next to the numbers
- 166 of the 505 search claims share a paper with a test claim. On the other 339 the weights 0.3/0.7 also give the best hit@5.
- Five tuning claims (sf-301, sf-391, sf-509, sf-545, sf-876) are close to a test claim, with word overlap between 0.5 and 0.67. The limit of 0.7 was too loose for short claims. They stay in, because removing them after a run would be a choice made with the result in hand.
- 4 of the 19 missed claims are also tuning claims.
- Search weights, view and second check were chosen on training claims. Three earlier ideas came from reading results on these 300 test claims: agent instead of fixed flow, no rule fallback, and trying whole abstracts. So this is not a blind test.
- The model may have seen SciFact in training; the removal test looks at this.
- "Not annotated" does not always mean "wrong": another of the 5,183 abstracts may support the claim.
- English biomedical abstracts only. The number does not apply to other texts.
- The model name is what the gateway reported.

---

# What happened (added after the tuning runs, before the final run)

200 tuning claims, one pass, no claim ended as "not checked", so no repeats were needed. Files: `v1.0.0/tuning_*.jsonl`. The prompt was not changed.

| Compared with `W-loop` (154 right) | Right | Only W-loop right | Only the other right |
|---|---|---|---|
| `W-one` | 151 | 9 | 6 |
| `W-ten` | 148 | 11 | 5 |
| `S-loop` | 146 | 19 | 11 |

- **View:** whole abstracts. By the rule above this is a tie (S-loop would have needed 12 more, it had 8 fewer), and a tie goes to whole abstracts. We do not claim that whole abstracts are better.
- **Loop:** stays, as decided before. It is **not** really better than one call: 154 against 151. It gives more verdicts (132 against 115), so it misses less annotated evidence (12 against 23 of 125) but also gives more verdicts where nothing is annotated (19 against 13 of 75), and it needs about twice the tokens.
- **Missed set (19 claims):** the second search brought the annotated paper into view for 7, showing 10 papers at once for 9. Source-correct: 4 against 3. So a second search repairs some misses, and ten papers at once repair as many.
- **Second check:** not adopted. A second call that saw only the claim, the title and the cited sentences was run on the 132 verdicts of `W-loop` (`v1.0.0/second_check.jsonl`). It would have stopped 12 wrong verdicts (7 without annotated evidence, 2 reversed, 3 with another source) but also 19 right ones. The rule asked for at least 2 wrong per right one. Its code is in commit c73bf08.

# Final runs (commit 473dd8f)

| | `W-loop` (the product) | `W-one` |
|---|---|---|
| Source-correct verdicts | 131 of 199 (66%) | 129 of 170 (76%) |
| Verdict although nothing is annotated | 30 of 112 | 19 of 112 |
| Annotated evidence missed | 18 of 188 | 37 of 188 |
| Source-correct claims | 213 of 300 | 222 of 300 |
| Accuracy / macro-F1 | 0.797 / 0.799 | 0.793 / 0.792 |
| Not checked, before and after the repeats | 11 and 1 | 1 and 0 |

- On the 299 claims both answered, only `W-loop` is right on 14 and only `W-one` on 23. A sign test gives p = 0.19, so this can be chance.
- The loop did not pay off on this test set. It stays in v1.0.0, because the rule was written before. A later version should decide this on new claims, not on these.
- The accuracy is not above the 0.800 of v0.4. It is published as it is.
- **Removal test:** 50 claims, annotated papers hidden: 42 no evidence, 7 the same verdict from another paper, 1 the opposite verdict.
- **Recorded examples:** seven claims, each recorded once. For two of them the answer was different from an earlier run with the same prompt and model. The page says so.
- **Hand check:** not done yet.

# A fault in the final run, found afterwards (written before the affected claims were asked again)

While reading the wrong answers of the final run, some explanations did not fit their claims at all: a claim about breast cancer was "supported" with a text about a virus outbreak. The cause: for 15 of the 300 claims the gateway passed on only the rules, without the claim and the papers. The model then invented both. Two proofs:
- The service reports how many tokens it received. For these 15 claims it is 9% to 54% of what the prompt needs. For every other answer the script can check it is 84% or more (`scripts/find_lost_questions.py`; not checked: `S-loop`, whose code is gone, and answers with a rejected reply).
- Sending only the rules on purpose gives the same behaviour: in 2 of 4 tries the model invented a paper and "supported" a claim about it.

The gate did not notice, because it checks which sentences were **sent**, not which ones **arrived**. New: `llm_client.py` compares the reported prompt length with the length of the text it sent and treats a lost question as a failed call. The prompts are unchanged.

What happens now:
- The first answers stay in the file. The 15 claims are marked "not checked" and asked again under the rule for repeats above. The other 285 answers are not touched.
- They were chosen only by the token count, not by right or wrong. But 14 of the 15 lost answers were wrong, so the numbers will go up. Therefore both numbers are published: as measured first, and after the repeats.
- `W-one`, the tuning runs and the removal test have no lost question.

## After the repair

| 300 test claims | `W-loop` as measured first | `W-loop` after the 15 claims were asked again | `W-one` |
|---|---|---|---|
| Source-correct verdicts | 131 of 199 (66%) | 136 of 192 (71%) | 129 of 170 (76%) |
| Verdict although nothing is annotated | 30 of 112 | 26 of 112 | 19 of 112 |
| Annotated evidence missed | 18 of 188 | 21 of 188 | 37 of 188 |
| Source-correct claims | 213 | 222 | 222 |
| Accuracy / macro-F1 | 0.797 / 0.799 | 0.813 / 0.817 | 0.793 / 0.792 |
| Not checked | 1 | 1 | 0 |

On the 299 claims both answered, each version is the only one that is right on 14. The conclusion does not change: the loop is not better than one call. The removal test used 50 claims that were right in the first measurement; none of them was affected. The v0.4 runs did not save the tokens per claim, so the same fault cannot be ruled out there.
