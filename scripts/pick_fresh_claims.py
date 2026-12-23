"""Draw 200 fresh training claims for the test of v2. Offline, fixed seed. Rules: results/v2/PROTOCOL.md.

    python scripts/pick_fresh_claims.py          writes results/v2/fresh_ids.txt

Fresh means: no run with a language model has ever used the claim, it shares no marked paper with a
claim that was used, and it is not almost the same sentence as one. The file is never drawn twice.
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.evaluate import load_claims, read_jsonl  # noqa: E402
from scicheck.tokenize import tokenize  # noqa: E402

OUT = ROOT / "results" / "v2" / "fresh_ids.txt"
WANTED = {"CONTRADICT": 42, "SUPPORT": 83, "NOT_ENOUGH_INFO": 75}     # the mix of the 300 dev claims, rarest label first
TOO_CLOSE = 0.5              # share of common words. v1 used 0.7, which was too loose for short claims


def used_claims() -> set:
    """Every training claim that was ever sent to a language model."""
    old = ROOT / "results"
    ids = set((old / "v1.0.0" / "tuning_ids.txt").read_text().split())
    ids |= set((old / "v1.0.0" / "missed_ids.txt").read_text().split())
    ids |= {r["id"] for r in read_jsonl(old / "v0.4.0" / "rounds_train100_20261223.jsonl")}
    return ids


def draw(train: list, dev: list, used: set, wanted: dict, seed: int = 0) -> list:
    """Return the drawn claims. Related claims (same paper or almost the same words) count as one."""
    words = {c["id"]: set(tokenize(c["claim"])) for c in train + dev}

    def related(a: dict, b: dict) -> bool:
        x, y = words[a["id"]], words[b["id"]]
        return bool(set(a["evidence"]) & set(b["evidence"])) or len(x & y) >= TOO_CLOSE * len(x | y)

    old = [c for c in train if c["id"] in used]
    free = [c for c in train if c["id"] not in used and not any(related(c, u) for u in old)]
    random.Random(seed).shuffle(free)
    # Claims that are also far from the dev set come first; sorting keeps the random order inside both groups.
    near_dev = {c["id"] for c in free if any(related(c, d) for d in dev)}
    free.sort(key=lambda c: c["id"] in near_dev)
    chosen: list = []
    for label, count in wanted.items():
        for c in free:
            if count and c["label"] == label and not any(related(c, x) for x in chosen):
                chosen.append(c)
                count -= 1
        if count:
            raise SystemExit(f"{count} claims with the label {label} are missing")
    print(json.dumps({"free": len(free), "picked": Counter(c["label"] for c in chosen),
                      "related to a dev claim": sum(c["id"] in near_dev for c in chosen)}))
    return chosen


if __name__ == "__main__":
    ids = sorted(c["id"] for c in draw(load_claims("train"), load_claims("test"), used_claims(), WANTED))
    if OUT.exists() and OUT.read_text().split() != ids:
        sys.exit(f"{OUT} already holds another draw")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(ids) + "\n")
