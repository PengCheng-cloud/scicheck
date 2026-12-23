"""Find answers to questions that did not completely reach the model, and mark them as "not checked".

    python scripts/find_lost_questions.py            only show them
    python scripts/find_lost_questions.py --mark     add a "not checked" row for each, so that the next run asks again

In a run of v1 the gateway passed on only the rules, without the claim and the papers. The model then
invented both. Since then llm_client.py notices this at once and asks again. This script checks the
saved runs a second time and more strictly: every row holds the length of every question (prompt_chars)
and the number of tokens the service counted for it (prompt_tokens). In one run the two always have
about the same relation, so a question that arrived only in part stands out. It does not look at right or wrong.
(The files of v1.0.0 did not save the lengths. For them use this script as it is in the tag v1.0.0.)
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.evaluate import RESULTS, load_run, read_jsonl  # noqa: E402
from scicheck.llm_client import MAX_CHARS_PER_TOKEN  # noqa: E402

LIMIT = 0.75               # less than 75% of the usual tokens for this length = a part of the question was lost


def accepted(row: dict) -> list:
    """The questions whose answers were used. The client itself threw away the others and asked again."""
    return [s for s in row.get("sent", []) if s["prompt_tokens"] and s["prompt_tokens"] >= s["prompt_chars"] / MAX_CHARS_PER_TOKEN]


def arrived(rows: list) -> list:
    """[(share of the expected tokens, row)] for every answer, by its worst question."""
    usual = statistics.median(s["prompt_chars"] / s["prompt_tokens"] for r in rows for s in accepted(r))
    return [(min(s["prompt_tokens"] * usual / s["prompt_chars"] for s in accepted(r)), r) for r in rows if accepted(r)]


def main(folder: Path = RESULTS, mark: bool = False) -> None:
    for path in sorted(folder.glob("*.jsonl")):
        if not any("sent" in r for r in read_jsonl(path)):
            continue
        rows = [r for r in load_run(path)[1].values() if r["status"] == "checked" and r["calls"]]
        no_count = [r for r in rows if not accepted(r)]
        if len(no_count) == len(rows):
            print(f"{path.name}: the service did not report token numbers, nothing can be checked")
            continue
        shares = arrived(rows)
        lost = sorted((x for x in shares if x[0] < LIMIT), key=lambda x: x[0])
        good = [s for s, _ in shares if s >= LIMIT]
        print(f"{path.name}: {len(shares)} answers, {len(lost)} with a lost question, {len(no_count)} without token numbers"
              + (f"; all others have at least {min(good):.0%} of the expected tokens" if good else ""))
        for share, row in lost:
            print(f"  {row['id']}: {share:.0%}, {row['label']}, \"{row['reason'][:90]}\"")
            if mark:
                note = {**row, "status": "not_checked", "label": None, "first_label": None, "doc_id": None, "sentences": [],
                        "lost": True, "reason": "Not checked: the model service did not pass on the whole question."}
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(note, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(mark="--mark" in sys.argv)
