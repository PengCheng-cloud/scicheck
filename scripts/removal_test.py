"""Removal test: take the proof away from 50 claims that were answered correctly. What does the system say now?

    python scripts/removal_test.py results/v2/test_v2.jsonl v2 papers         hide the marked papers from the search
    python scripts/removal_test.py results/v2/test_v2.jsonl v2 sentences      hide only the marked sentences

"papers": if it often gives the same verdict without the source, it may remember the dataset instead of
reading. "sentences": the paper is still there, only its proof is not. Then it must find another sentence
that says the same, or say that nothing decides the claim. Rules: results/v2/PROTOCOL.md.
"""

import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.answer import CONFLICT, NOT_ENOUGH  # noqa: E402
from scicheck.evaluate import RESULTS, load_claims, load_run, marked_sentences, run, source_correct  # noqa: E402


def group(claim: dict, row: dict) -> str:
    if row["label"] is None:
        return "not checked"
    if row["label"] == NOT_ENOUGH:
        return "no evidence"
    if row["label"] == CONFLICT:
        return "conflict"
    if row["label"] != claim["label"]:
        return "opposite verdict"
    return "same verdict, other sentence of the marked paper" if row["doc_id"] in claim["evidence"] else "same verdict from another paper"


def main(finished: str, setup: str, what: str, count: int = 50) -> Counter:
    final = load_run(finished)[1]
    good = [c for c in load_claims("test") if c["id"] in final and source_correct(c, final[c["id"]])]
    claims = random.Random(0).sample(good, count)
    out = RESULTS / f"removal_{what}_{count}.jsonl"
    if what == "papers":
        run(setup, claims, out, exclude={c["id"]: list(c["evidence"]) for c in claims})
    else:
        run(setup, claims, out, hide={c["id"]: sorted(marked_sentences(c)) for c in claims})
    rows = load_run(out)[1]
    for c in claims:                                 # the test is worthless if something hidden was shown
        row = rows[c["id"]]
        assert not {(x["doc_id"], x["number"]) for x in row["board"]} & marked_sentences(c), "a hidden sentence was shown"
        assert what == "sentences" or not set(row["papers"]) & set(c["evidence"]), "a hidden paper was read"
    return Counter(group(c, rows[c["id"]]) for c in claims)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] not in ("papers", "sentences"):
        sys.exit(__doc__)
    print(f"50 claims without their marked {sys.argv[3]}:", dict(main(*sys.argv[1:])))
