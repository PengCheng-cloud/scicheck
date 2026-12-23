"""Draw the 200 tuning claims described in results/PROTOCOL.md. Offline, fixed seed."""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.evaluate import OLD_RESULTS as RESULTS, load_claims, read_jsonl  # noqa: E402
from scicheck.tokenize import tokenize  # noqa: E402

WANTED = {"NOT_ENOUGH_INFO": 75, "SUPPORT": 83, "CONTRADICT": 42}


def similar(a: set, b: set) -> bool:
    return len(a & b) / max(1, len(a | b)) >= 0.7


train, test = load_claims("train"), load_claims("test")
words = {c["id"]: set(tokenize(c["claim"])) for c in train}
test_words = [set(tokenize(c["claim"])) for c in test]
test_papers = {d for c in test for d in c["evidence"]}
used = {r["id"] for r in read_jsonl(ROOT / "results/v0.4.0/rounds_train100_20261223.jsonl")}
free = [c for c in train if c["id"] not in used and not set(c["evidence"]) & test_papers
        and not any(similar(words[c["id"]], t) for t in test_words)]

group = {c["id"]: c["id"] for c in free}          # claims that share a paper or are similar -> one group


def root(x: str) -> str:
    while group[x] != x:
        x = group[x]
    return x


for i, a in enumerate(free):
    for b in free[:i]:
        if set(a["evidence"]) & set(b["evidence"]) or similar(words[a["id"]], words[b["id"]]):
            group[root(a["id"])] = root(b["id"])

random.Random(0).shuffle(free)
taken, left, ids = set(), dict(WANTED), []
for label in ("CONTRADICT", "SUPPORT", "NOT_ENOUGH_INFO"):      # rarest label first
    for c in free:
        if c["label"] == label and left[label] and root(c["id"]) not in taken:
            taken.add(root(c["id"]))
            left[label] -= 1
            ids.append(c["id"])
print(json.dumps({"free": len(free), "groups": len({root(x) for x in group}), "picked": len(ids), "missing": left}))
RESULTS.mkdir(parents=True, exist_ok=True)
(RESULTS / "tuning_ids.txt").write_text("\n".join(sorted(ids)) + "\n")
