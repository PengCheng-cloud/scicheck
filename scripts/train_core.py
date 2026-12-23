"""Learn the weights of core.py from training claims whose proof sentences were marked by experts.

    python scripts/train_core.py

Learning: for every claim the marked sentence is compared with other sentences of the same
five papers; the weights move until the marked one wins as often as possible (logistic
regression on differences). Testing: five folds. Claims that share a paper are always in the
same fold, so the scorer is never tested on a paper it has learned from.
Writes src/scicheck/core_weights.json and results/v2/core_folds.json (for fair tests later).
"""

import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck import core  # noqa: E402
from scicheck.evaluate import load_claims  # noqa: E402
from scicheck.pipeline import Pipeline  # noqa: E402

FOLDS = 5
OUT = ROOT / "results" / "v2"


def make_folds(claims):
    """Claims that share a marked paper stay together."""
    parent = {c["id"]: c["id"] for c in claims}

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    by_paper = {}
    for c in claims:
        for d in c["evidence"]:
            by_paper.setdefault(d, []).append(c["id"])
    for ids in by_paper.values():
        for other in ids[1:]:
            parent[root(other)] = root(ids[0])
    groups = {}
    for c in claims:
        groups.setdefault(root(c["id"]), []).append(c["id"])
    order = sorted(groups.values(), key=lambda g: g[0])
    random.Random(0).shuffle(order)
    folds = [[] for _ in range(FOLDS)]
    for g in sorted(order, key=len, reverse=True):
        min(folds, key=len).extend(g)
    return folds


def learn(rows):
    """rows: [(signal table, marked?)]. Returns one weight per signal."""
    from sklearn.linear_model import LogisticRegression

    rng, x = np.random.default_rng(0), []
    for table, marked in rows:
        good, other = np.where(marked)[0], np.where(~marked)[0]
        for g in good:
            for o in rng.choice(other, min(15, len(other)), replace=False):
                x.append((table[g] - table[o]) / len(good))
    x = np.array(x)
    model = LogisticRegression(C=1.0, fit_intercept=False, max_iter=1000)
    model.fit(np.vstack([x, -x]), np.r_[np.ones(len(x)), np.zeros(len(x))])
    return model.coef_[0]


def main():
    library = Pipeline.load()
    if not library._vector_file().exists():
        library.prepare_sentences()
    # A neutral start file: learning needs only the signals, not the old weights.
    core.WEIGHTS_FILE.write_text(json.dumps(
        {"weights": core.FIXED["both"], "raw_low": 0, "raw_high": 1, "floor": 0, "weakest": 0}))
    finder = core.CoreFinder(library)
    claims = [c for c in load_claims("train") if c["evidence"]]
    rows = {}
    for c in claims:
        pool, table = finder.signals(c["claim"], library.retrieve(c["claim"], 5))
        rows[c["id"]] = (table, np.array([n in c["evidence"].get(d.doc_id, []) for d, n in pool]))
    folds = make_folds(claims)
    first, by_fold = [], []
    for k, fold in enumerate(folds):
        w = learn([rows[i] for j, f in enumerate(folds) if j != k for i in f])
        by_fold.append({"ids": fold, "weights": dict(zip(core.KEYS, (round(float(x), 4) for x in w)))})
        for i in fold:
            table, marked = rows[i]
            ranked = np.argsort(-(table @ w), kind="stable")
            first.append(next((r + 1 for r, j in enumerate(ranked) if marked[j]), 999))
    first = np.array(first)
    w = learn(list(rows.values()))
    raw_best = np.array([(t @ w).max() for t, _ in rows.values()])
    raw_all = np.concatenate([t @ w for t, _ in rows.values()])
    low, high = float(np.percentile(raw_all, 1)), float(np.percentile(raw_best, 99))
    marked_best = np.array([((t @ w)[m].max() - low) / (high - low) for t, m in rows.values() if m.any()])
    core.WEIGHTS_FILE.write_text(json.dumps({
        "about": "learned by scripts/train_core.py from 505 SciFact training claims",
        "weights": dict(zip(core.KEYS, (round(float(x), 4) for x in w))),
        "raw_low": round(low, 4), "raw_high": round(high, 4),
        # Set so that at most 1 in 200 claims with a marked sentence is stopped before the model is asked.
        "floor": round(float(np.percentile([t[:, core.KEYS.index("closeness")].max() for t, _ in rows.values()], 0.5)), 3),
        "weakest": round(max(0.0, float(np.percentile(marked_best, 1))), 3)}, indent=1) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "core_folds.json").write_text(json.dumps(by_fold) + "\n")
    print({f"hit@{k}": round(float((first <= k).mean()), 3) for k in (1, 3, 5, 8, 10)})


if __name__ == "__main__":
    main()
