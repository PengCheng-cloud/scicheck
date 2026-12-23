"""Find answers to questions that never reached the model, and mark them as "not checked".

    python scripts/find_lost_questions.py            only show them
    python scripts/find_lost_questions.py --mark     add a "not checked" row for each, so that the next run asks again

In one run the gateway passed on only the rules, without the claim and the papers. The model then
invented both. The proof is the number of tokens: this script builds every prompt again, offline,
and compares its length with the tokens the service reported. It does not look at right or wrong.
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.agent import check_claim  # noqa: E402
from scicheck.evaluate import RESULTS, SETUPS, load_claims, read_jsonl  # noqa: E402
from scicheck.pipeline import Pipeline  # noqa: E402

ANSWER_TOKENS = 90         # a typical answer; its size hardly matters here
LIMIT = 0.6                # less than 60% of the expected tokens = the question was lost


class Replay:
    """Stands in for the model: repeats the recorded searches and measures the prompts."""

    def __init__(self, queries):
        self.queries, self.chars = list(queries), []
        self.calls, self.tokens, self.model = 0, 0, ""

    def ask(self, messages, deadline):
        self.chars.append(sum(len(m["content"]) for m in messages))
        return {"action": "search", "query": self.queries.pop(0)} if self.queries else {"action": "abstain"}


def main() -> None:
    library = Pipeline.load()
    claims = {c["id"]: c for split in ("train", "test") for c in load_claims(split)}
    for path in sorted(RESULTS.glob("*.jsonl")):
        rows = read_jsonl(path)
        if rows[0].get("setup") not in SETUPS:
            continue
        top_k, rounds = SETUPS[rows[0]["setup"]]
        marked = {r["id"] for r in rows if r.get("lost")}
        checked = []
        for row in rows:
            if row["status"] != "checked" or row["rejected"]:
                continue
            claim, model = claims[row["id"]], Replay(row["queries"])
            hidden = claim["evidence"] if path.name.startswith("removal") else ()
            check_claim(claim["claim"], library, model, rounds, top_k, list(hidden))
            checked.append((row, sum(model.chars), row["tokens"] - ANSWER_TOKENS * len(model.chars)))
        per_token = statistics.median(chars / tokens for _, chars, tokens in checked)
        shares = [(tokens * per_token / chars, row) for row, chars, tokens in checked]
        lost = sorted(((s, r) for s, r in shares if s < LIMIT), key=lambda x: x[0])
        print(f"{path.name}: {len(checked)} answers, {len(lost)} lost questions, "
              f"all others have at least {min(s for s, _ in shares if s >= LIMIT):.0%} of the expected tokens")
        for share, row in lost:
            print(f"  {row['id']}: {share:.0%}, {row['label']}, \"{row['reason'][:90]}\"")
            if "--mark" in sys.argv and row["id"] not in marked:
                note = {**row, "status": "not_checked", "label": None, "doc_id": None, "sentences": [], "lost": True,
                        "reason": "Not checked: the model service did not pass on the whole question."}
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(note, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
