"""Removal test: hide the annotated papers of 50 claims from search. Does the system still answer?

If it often gives the same verdict without the source, it may remember the dataset
instead of reading. Rules: results/PROTOCOL.md.

    python scripts/removal_test.py results/v1.0.0/test_final.jsonl W-loop
"""

import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.answer import NOT_ENOUGH  # noqa: E402
from scicheck.evaluate import RESULTS, load_claims, load_run, run, source_correct  # noqa: E402

final = load_run(sys.argv[1])[1]
good = [c for c in load_claims("test") if source_correct(c, final[c["id"]])]
claims = random.Random(0).sample(good, 50)
out = RESULTS / "removal_50.jsonl"
run(sys.argv[2], claims, out, exclude={c["id"]: list(c["evidence"]) for c in claims})
rows = load_run(out)[1]
assert not any(set(rows[c["id"]]["papers"]) & set(c["evidence"]) for c in claims), "a hidden paper was shown"


def group(claim: dict, row: dict) -> str:
    if row["label"] is None:
        return "not checked"
    if row["label"] == NOT_ENOUGH:
        return "no evidence"
    return "same verdict from another paper" if row["label"] == claim["label"] else "opposite verdict"


print("50 claims without their annotated papers:", dict(Counter(group(c, rows[c["id"]]) for c in claims)))
