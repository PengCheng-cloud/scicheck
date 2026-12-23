"""Judge 60 random verdicts by hand, without seeing the system's answer.

    python scripts/hand_check.py make  results/v1.0.0/test_W-loop.jsonl
    (fill in the column "my_label" in results/v1.0.0/hand_check.csv: S, C, N, or ? if you do not understand it)
    python scripts/hand_check.py score results/v1.0.0/test_W-loop.jsonl
"""

import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.corpus import load_corpus  # noqa: E402
from scicheck.evaluate import DATA, RESULTS, load_claims, load_run, source_correct  # noqa: E402

FILE = RESULTS / "hand_check.csv"
NAMES = {"S": "SUPPORT", "C": "CONTRADICT", "N": "NOT_ENOUGH_INFO"}
claims = {c["id"]: c for c in load_claims("test")}
final = load_run(sys.argv[2])[1]

if sys.argv[1] == "make":
    if FILE.exists():
        sys.exit(f"{FILE} already exists")
    papers = {d.doc_id: d for d in load_corpus(DATA / "corpus.jsonl")}
    picked = random.Random(0).sample(sorted(i for i, r in final.items() if r["doc_id"]), 60)
    with open(FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "claim", "paper", "cited sentence", "my_label"])
        for i in picked:
            d = papers[final[i]["doc_id"]]
            w.writerow([i, claims[i]["claim"], d.title, " ".join(d.sentences[n - 1] for n in final[i]["sentences"]), ""])
    print(f"wrote {FILE}")
else:
    groups = {"matches the annotation": [0, 0], "right label, other paper or sentence": [0, 0], "wrong label": [0, 0]}
    unsure = 0
    for row in csv.DictReader(open(FILE, encoding="utf-8")):
        if not row["my_label"].strip():
            sys.exit(f"claim {row['id']} has no label yet")
        mine = NAMES.get(row["my_label"].strip().upper())
        if not mine:
            unsure += 1
            continue
        c, r = claims[row["id"]], final[row["id"]]
        g = ("matches the annotation" if source_correct(c, r) else
             "right label, other paper or sentence" if c["label"] == r["label"] else "wrong label")
        groups[g][0] += mine == r["label"]
        groups[g][1] += 1
    agree, n = (sum(x[k] for x in groups.values()) for k in (0, 1))
    print(f"I agree with the system in {agree} of {n} cases; {unsure} not understood")
    for g, (a, b) in groups.items():
        print(f"  {g}: {a} of {b}")
