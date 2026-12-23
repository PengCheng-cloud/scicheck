"""Which gates may block? Count it on old verdicts, before the new version runs.

    python scripts/measure_gates.py          offline, under a minute, writes results/v2/gates.json

The model answered 200 tuning claims in four versions of v1. We know which of these verdicts
are right. For every gate we count: how many wrong verdicts would it stop, how many right ones?
The rule was written down before counting: a gate may block only if, on the tuning runs, it stops
at least 2 wrong verdicts for each right one, and at least 5 wrong ones in total (the same
rule as for the second check in results/PROTOCOL.md). Otherwise it is a warning.

Added after the first count, and it only makes the rule stricter: the rule must also hold for the
verdicts whose paper was among the first five. Only there v1 and v2 score a sentence the same way.
A paper from a later search gets no point for "found early" in this replay, so its sentences look
weaker here than they will in v2.

The test runs are counted too, but nothing is decided with them. The third table uses the
sentences that experts marked for the training claims: with the true label (right) and with
the opposite label (wrong). It shows what a gate can do when only the label is wrong.
"""

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck import gates  # noqa: E402
from scicheck.answer import CONTRADICT, SUPPORT  # noqa: E402
from scicheck.board import Item  # noqa: E402
from scicheck.core import CoreFinder, pick  # noqa: E402
from scicheck.evaluate import load_claims, load_run, source_correct  # noqa: E402
from scicheck.pipeline import Pipeline  # noqa: E402

OLD, OUT = ROOT / "results" / "v1.0.0", ROOT / "results" / "v2"
TUNING = ("tuning_S-loop", "tuning_W-loop", "tuning_W-one", "tuning_W-ten")
TEST = ("test_W-loop", "test_W-one")
MEASURED = ("strength", "numbers", "key words", "direction")
OPPOSITE = {SUPPORT: CONTRADICT, CONTRADICT: SUPPORT}


@dataclass
class OldBoard:
    """Stands in for board.Board: what v2 would have shown first, plus the sentences the old run cited."""
    items: list

    @property
    def shown(self):
        return {i.core.key for i in self.items}


class Replay:
    """Runs the gates on a verdict of an old run."""

    def __init__(self):
        self.library = Pipeline.load()
        self.papers = {d.doc_id: d for d in self.library.docs}
        self.gold = {c["id"]: c for split in ("train", "test") for c in load_claims(split)}
        self.usual = CoreFinder(self.library)
        # A training claim gets weights that were learned without it. Otherwise its score would be too good.
        self.fair = {}
        for fold in json.loads((OUT / "core_folds.json").read_text()):
            finder = CoreFinder(self.library, fold["weights"])
            self.fair.update(dict.fromkeys(fold["ids"], finder))
        self.first_five = {}

    def rank(self, claim_id, doc_id):
        """All sentences of the first five papers and of the cited paper, scored."""
        claim = self.gold[claim_id]["claim"]
        if claim_id not in self.first_five:
            self.first_five[claim_id] = self.library.retrieve(claim, 5)
        docs = self.first_five[claim_id]
        if self.papers[doc_id] not in docs:
            docs = docs + [self.papers[doc_id]]
        return self.fair.get(claim_id, self.usual).rank(claim, docs)

    def verdict(self, claim_id, label, doc_id, sentences):
        """What happened with this verdict, as one row."""
        gold = self.gold[claim_id]
        ranked = self.rank(claim_id, doc_id)
        keys = {(doc_id, n) for n in sentences}
        cited = [Item(f"S{c.n}", c, "old run") for c in ranked if c.key in keys]
        board = OldBoard(cited + [Item("", c, "found") for c in pick(ranked) if c.key not in keys])
        result = {g.name: g for g in gates.check(gold["claim"], label, cited, board, self.library)}
        if source_correct(gold, {"label": label, "doc_id": doc_id, "sentences": sentences}):
            kind = "right"
        else:
            kind = "other source" if label == gold["label"] else "wrong label"
        words = set(gates.tokenize(" ".join(i.core.text + " " + i.core.doc.title for i in cited)))
        directions = [gates.compare_direction(gold["claim"], i.core.text)[0] for i in cited]
        return {"id": claim_id, "kind": kind, "stopped": [n for n in MEASURED if not result[n].passed],
                "first five": self.papers[doc_id] in self.first_five[claim_id],
                "nothing to check": [n for n in MEASURED if result[n].value in ("none", "not clear")],
                "score": max(i.core.score for i in cited),
                "keys": sum(w in words for w in gates.key_words(gold["claim"], self.library.bm25.idf)),
                "same direction, but CONTRADICT": label == CONTRADICT and "same" in directions and "opposite" not in directions}


def count(rows, is_stopped):
    """How many right and wrong verdicts does this check stop?"""
    n = {kind: sum(r["kind"] == kind and is_stopped(r) for r in rows) for kind in ("right", "wrong label", "other source")}
    wrong = n["wrong label"] + n["other source"]
    return {"wrong stopped": wrong, "right stopped": n["right"], "of the wrong: wrong label": n["wrong label"],
            "of the wrong: right label, other sentence": n["other source"],
            "2 wrong for each right, at least 5": wrong >= max(5, 2 * n["right"])}


def table(rows):
    kinds = [r["kind"] for r in rows]
    return {"verdicts": len(rows), "right": kinds.count("right"), "wrong": len(rows) - kinds.count("right"),
            "gates": {name: count(rows, lambda r: name in r["stopped"]) for name in MEASURED}}


def main():
    replay = Replay()

    def old_run(name):
        """{verdict: row}; "not enough evidence" is no verdict, there is nothing to stop."""
        keys = [(r["id"], r["label"], r["doc_id"], tuple(r["sentences"]))
                for r in load_run(OLD / f"{name}.jsonl")[1].values() if r["label"] in (SUPPORT, CONTRADICT)]
        return {k: replay.verdict(*k) for k in keys}

    runs = {name: old_run(name) for name in TUNING + TEST}
    # The four tuning runs often give the same verdict: same claim, label and sentences. It counts only once.
    tuning = list({k: r for name in TUNING for k, r in runs[name].items()}.values())
    marked = [(c["id"], c["label"], d, tuple(s)) for c in load_claims("train") for d, s in c["evidence"].items()]
    true = [replay.verdict(*k) for k in marked]
    turned = [replay.verdict(i, OPPOSITE[label], d, s) for i, label, d, s in marked]

    decision, first_five = table(tuning), table([r for r in tuning if r["first five"]])
    rule = "2 wrong for each right, at least 5"
    may_block = [n for n in MEASURED if decision["gates"][n][rule] and first_five["gates"][n][rule]]
    out = {
        "about": "How many old verdicts would each gate stop? Written by scripts/measure_gates.py.",
        "rule": "A gate may block only if it stops at least 2 wrong verdicts for each right one, and at least 5 wrong ones, "
                "on the tuning runs. Otherwise it is a warning. Added after the first count, stricter: the rule must also hold "
                "for the verdicts whose paper was among the first five, because only there v1 and v2 score a sentence the same way.",
        "right": "label, paper and at least one sentence match the expert annotation. Everything else counts as wrong, "
                 "also a right label from a sentence nobody marked.",
        "limits": {"strength": gates.STRENGTH, "key words": f"{gates.KEY_WORDS_FOUND} of {gates.KEY_WORDS}"},
        "may block": may_block,
        "tuning runs, each different verdict once (this decides)": decision,
        "only those whose paper was among the first five (this decides too)": first_five,
        "each tuning run alone": {name: table(list(runs[name].values())) for name in TUNING},
        "test runs (only to look at, nothing was decided with them)": {name: table(list(runs[name].values())) for name in TEST},
        "sentences marked by experts": {
            "verdicts": len(marked),
            "meaning": "true label: right verdicts that would be stopped; opposite label: the same sentences with the wrong "
                       "label, so they should be stopped (strength and key words do not look at the label)",
            "gates": {n: {"had something to check": sum(n not in r["nothing to check"] for r in true),
                          "stopped with the true label": sum(n in r["stopped"] for r in true),
                          "stopped with the opposite label": sum(n in r["stopped"] for r in turned)
                          if n in ("numbers", "direction") else None} for n in MEASURED}},
        "other limits, tuning runs": {
            "strength": {f"{x:.2f}": count(tuning, lambda r: r["score"] < x) for x in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)},
            "key words": {f"{n} of {gates.KEY_WORDS}": count(tuning, lambda r: r["keys"] < n) for n in (1, 2, 3)}},
        "share of marked sentences below this strength": {
            f"{x:.2f}": round(sum(r["score"] < x for r in true) / len(true), 3) for x in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)},
        "tried and left out": {"same direction, but CONTRADICT": {
            "tuning runs": count(tuning, lambda r: r["same direction, but CONTRADICT"]),
            "marked sentences": {"true label": sum(r["same direction, but CONTRADICT"] for r in true),
                                 "opposite label": sum(r["same direction, but CONTRADICT"] for r in turned)}}},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gates.json").write_text(json.dumps(out, indent=1) + "\n")

    print(f"tuning runs: {decision['right']} right and {decision['wrong']} wrong verdicts")
    print(f"{'gate':<12}{'wrong stopped':>15}{'right stopped':>15}{'same, first five papers':>26}   may block")
    for name, n in decision["gates"].items():
        five = first_five["gates"][name]
        print(f"{name:<12}{n['wrong stopped']:>15}{n['right stopped']:>15}{five['wrong stopped']:>20} and {five['right stopped']}"
              f"   {'yes' if name in may_block else 'no'}")
    if set(may_block) != gates.BLOCKING - {"shown", "arrived"}:
        sys.exit("BLOCKING in gates.py does not fit these numbers")


if __name__ == "__main__":
    main()
