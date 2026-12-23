# Result files

`v0.4.0/` holds the raw runs of the version before the rewrite (code: tag `archive-v0.4.0`, commit e610c16).
Test set in these files: the 300 SciFact dev claims, all 5,183 abstracts as the library.

| File in `v0.4.0/` | What it is | Accuracy |
|---|---|---|
| `eval_full_all_dense_agent_20261209_1835.json` | multi-round agent, 16 of 300 claims answered by the keyword rules after a failed model call | 0.800 |
| `eval_full_all_dense_llm_20261209_1919.json` | fixed flow, same model, 16 of 300 answered by the rules | 0.653 |
| `eval_full_all_dense_llm_20261206_2031.json` | first fixed-flow run, 1 of 300 answered by the rules (the old README called this model deepseek-chat; the file says deepseek-v4.1-flash) | 0.663 |
| `eval_full_all_dense_rules_20261206_1934.json` | keyword rules, BM25 + embeddings | 0.553 |
| `eval_full_all_hash_rules_20261206_1935.json` | keyword rules, BM25 + hashed word vectors | 0.537 |
| `fusion_weights_train_20261223.json` | search weights on 505 training claims with an annotated paper | - |
| `rules_train809_20261223.json` | keyword rules on all 809 training claims | see file |
| `rounds_train100_20261223.jsonl` | agent with at most 2, 4, 5 or 6 rounds on 100 training claims: 72, 76, 72, 72 correct. In 12 runs (all with 4 or more rounds) the relay refused the call and the rules answered. On the 89 claims without such a failure: 66, 68, 68, 66 correct. Conclusion: no real difference between 2 and 6 rounds | - |
| `failed/*` | 0 successful model calls. All 300 claims were answered by the keyword rules, so these files only measure the rules | 0.553 |
