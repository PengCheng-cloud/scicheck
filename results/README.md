# Result files

One folder per version. The rules were written before the runs: [v2/PROTOCOL.md](v2/PROTOCOL.md) for version 2, [PROTOCOL.md](PROTOCOL.md) for version 1.0.0. Old folders are not changed any more.

## `v2/`: core sentences, then the judgement

| File | What it is | Made by |
|---|---|---|
| `PROTOCOL.md` | the test rules and, at the end, what happened | by hand |
| `core.json` | offline, no model: is the marked sentence found, and is it still there after the cut? 505 training claims and 188 dev claims, four rankings, three cuts, the floor | `python -m scicheck.evaluate core` |
| `off_topic.json` | 12 claims written by hand about other topics: does the floor stop them before the model is asked? | `scripts/off_topic.py` |
| `core_folds.json` | the weights of each fold, so that no training claim is scored with weights that have seen it | `scripts/train_core.py` |
| `gates.json` | how many right and wrong old verdicts each gate would stop | `scripts/measure_gates.py` |
| `fresh_ids.txt` | 200 training claims that no run with a model has used before | `scripts/pick_fresh_claims.py` |
| `tuning_<version>.jsonl` | 200 tuning claims, one file per version (`v2`, `v2-hunt`, `v2-one`, `v2-more`) | `python -m scicheck.evaluate run` |
| `fresh_v2.jsonl` | the chosen version on the 200 fresh claims | the same |
| `fresh_W-one.jsonl` | v1 on the same claims: one call, 5 whole abstracts | the same command with the code of the tag `v1.0.0` |
| `test_<version>.jsonl` | the chosen version on the 300 dev claims | the same |
| `removal_papers_50.jsonl`, `removal_sentences_50.jsonl` | 50 right claims again, with the marked papers or only the marked sentences hidden | `scripts/removal_test.py` |

The README shows a run only when all its claims are there. What came out, also where v2 is below v1, is at the end of [v2/PROTOCOL.md](v2/PROTOCOL.md).

Each line of a `.jsonl` file is one answer: all sentences the model could see (as paper and sentence number, not as text), their grades, the gates, the steps, and the hash of the prompt. A claim can have several lines, because failed calls are asked again. The last line counts.

## `v1.0.0/`: whole abstracts

Code: tag `v1.0.0`. The numbers and what they mean are in [PROTOCOL.md](PROTOCOL.md).

| File | What it is |
|---|---|
| `test_W-loop.jsonl`, `test_W-one.jsonl` | final run on the 300 dev claims: the agent and one single call. Both are right on 222 claims, accuracy 0.813 and 0.793. Before 15 lost questions were asked again, the agent was right on 213, accuracy 0.797 |
| `tuning_ids.txt`, `tuning_*.jsonl` | the 200 tuning claims and the four designs: agent (`W-loop`), one call (`W-one`), ten abstracts (`W-ten`), selected sentences as in v0.4 (`S-loop`) |
| `missed_ids.txt`, `missed_*.jsonl` | the 19 training claims whose paper the first search missed |
| `removal_50.jsonl` | 50 right claims with the marked papers hidden |
| `second_check.jsonl` | a second call that judged the same sentence again: it would have stopped 12 wrong and 19 right verdicts, so it was not used |
| `search.json` | the search for papers, offline. It did not change in v2 |

## `v0.4.0/`: before the rewrite

Code: tag `archive-v0.4.0`, commit e610c16. Test set: the 300 SciFact dev claims, all 5,183 abstracts as the library.

| File | What it is | Accuracy |
|---|---|---|
| `eval_full_all_dense_agent_20261209_1835.json` | multi-round agent, 16 of 300 claims answered by the keyword rules after a failed model call | 0.800 |
| `eval_full_all_dense_llm_20261209_1919.json` | fixed flow, same model, 16 of 300 answered by the rules | 0.653 |
| `eval_full_all_dense_llm_20261206_2031.json` | first fixed-flow run, 1 of 300 answered by the rules (the old README called this model deepseek-chat; the file says deepseek-v4.1-flash) | 0.663 |
| `eval_full_all_dense_rules_20261206_1934.json` | keyword rules, BM25 + embeddings | 0.553 |
| `eval_full_all_hash_rules_20261206_1935.json` | keyword rules, BM25 + hashed word vectors | 0.537 |
| `fusion_weights_train_20261223.json` | search weights on 505 training claims with an annotated paper | - |
| `rules_train809_20261223.json` | keyword rules on all 809 training claims: 266 of 472 verdicts right (56%) | 0.571 |
| `rounds_train100_20261223.jsonl` | agent with at most 2, 4, 5 or 6 rounds on 100 training claims: 72, 76, 72, 72 correct. In 12 runs (all with 4 or more rounds) the relay refused the call and the rules answered. On the 89 claims without such a failure: 66, 68, 68, 66 correct. Conclusion: no real difference between 2 and 6 rounds | - |
| `failed/*` | 0 successful model calls. All 300 claims were answered by the keyword rules, so these files only measure the rules | 0.553 |
