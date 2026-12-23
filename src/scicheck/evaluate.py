"""Measure SciCheck on SciFact claims with known answers. Rules: results/v2/PROTOCOL.md.

    python -m scicheck.evaluate search                          are the right papers found? offline
    python -m scicheck.evaluate core                            is the core sentence found? offline
    python -m scicheck.evaluate run --setup v2 --claims ids.txt --out run.jsonl
    python -m scicheck.evaluate report run.jsonl                the numbers of one run
    python -m scicheck.evaluate compare a.jsonl b.jsonl         two runs, claim by claim
    python -m scicheck.evaluate errors run.jsonl                which step failed first, for every wrong claim
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from . import core
from .answer import CHECKED, CONFLICT, CONTRADICT, NOT_CHECKED, NOT_ENOUGH, SUPPORT
from .board import COUNTER, FOUND, NEIGHBOUR, SECOND
from .config import PROJECT_ROOT, load_settings
from .llm_client import LLMClient

DATA = PROJECT_ROOT / "data" / "full"
RESULTS = PROJECT_ROOT / "results" / "v2"
OLD_RESULTS = PROJECT_ROOT / "results" / "v1.0.0"       # its runs are compared with, never changed
FOLDS_FILE = RESULTS / "core_folds.json"
LABELS = (SUPPORT, CONTRADICT, NOT_ENOUGH)
PAPERS = 5                   # papers read after the first search

# What the four versions may do. Search, rules and model are the same in all of them.
SETUPS = {
    "v2": {"max_rounds": 4, "show": 8, "counter": True},           # the hunt, then look for the other side
    "v2-hunt": {"max_rounds": 4, "show": 8, "counter": False},     # the hunt alone
    "v2-one": {"max_rounds": 1, "show": 8, "counter": False},      # one look at 8 sentences
    "v2-more": {"max_rounds": 1, "show": 20, "counter": False},    # one look at 20: is it only more text?
}


def read_jsonl(path: str | Path) -> List[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def load_claims(split: str) -> List[dict]:
    """split: "train" or "test". SciFact numbers sentences from 0, SciCheck from 1."""
    rows = read_jsonl(DATA / ("dev_claims.jsonl" if split == "test" else "train_claims.jsonl"))
    return [{"id": r["claim_id"], "claim": r["claim"], "label": r["gold_label"], "split": split,
             "evidence": {d: [s + 1 for s in sents] for d, sents in r["gold_evidence"].items()}} for r in rows]


def marked_sentences(gold: dict) -> Set[Tuple[str, int]]:
    """The sentences that experts marked as the proof."""
    return {(d, n) for d, numbers in gold["evidence"].items() for n in numbers}


# ---------------------------------------------------------------- numbers

def verdict(row: dict) -> Optional[str]:
    """The label that is compared with the annotation.

    SciFact has no label for "one paper supports it, another contradicts it". So a CONFLICT
    counts by its first verdict, the one before the search for the other side.
    """
    return row.get("first_label") or row["label"]


def source_correct(gold: dict, row: dict) -> bool:
    """Right label, right paper, and at least one annotated sentence among the cited ones."""
    return (verdict(row) == gold["label"] != NOT_ENOUGH
            and bool(set(row["sentences"]) & set(gold["evidence"].get(row["doc_id"], []))))


def claim_correct(gold: dict, row: dict) -> bool:
    """Source-correct verdict, or a right "not enough evidence"."""
    return source_correct(gold, row) or gold["label"] == NOT_ENOUGH == verdict(row)


def sign_test(only_a: int, only_b: int) -> float:
    """How often would a fair coin give a difference this large or larger? Small = hardly chance."""
    n, k = only_a + only_b, min(only_a, only_b)
    return float(f"{min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n):.2g}")


def compare(gold: Dict[str, dict], a: Dict[str, dict], b: Dict[str, dict]) -> dict:
    """Two runs on the claims both answered: how many does only one of them get right?"""
    ids = [i for i in a if i in b and a[i]["status"] == b[i]["status"] == CHECKED]
    ok_a = [int(claim_correct(gold[i], a[i])) for i in ids]
    ok_b = [int(claim_correct(gold[i], b[i])) for i in ids]
    only_a, only_b = (sum(x > y for x, y in zip(*p)) for p in ((ok_a, ok_b), (ok_b, ok_a)))
    return {"claims both answered": len(ids), "right in A": sum(ok_a), "right in B": sum(ok_b),
            "only A right": only_a, "only B right": only_b, "sign test p": sign_test(only_a, only_b),
            "A minus B, share of claims, 95%": _interval([x - y for x, y in zip(ok_a, ok_b)], [1] * len(ids)) if ids else None}


def _interval(values: List[int], total: List[int]) -> List[float]:
    """95% interval for sum(values) / sum(total), from 2,000 random redraws of the claims."""
    rng, n, out = random.Random(0), len(values), []
    for _ in range(2000):
        pick = [rng.randrange(n) for _ in range(n)]
        t = sum(total[i] for i in pick)
        out.append(sum(values[i] for i in pick) / t if t else 0.0)
    out.sort()
    return [round(out[50], 3), round(out[1949], 3)]


def metrics(gold: List[dict], rows: Dict[str, dict]) -> dict:
    """gold: claims with annotations. rows: claim id -> {status, label, doc_id, sentences, ...}."""
    pairs = [(g, rows[g["id"]]) for g in gold]
    given = [int(verdict(r) in (SUPPORT, CONTRADICT)) for _, r in pairs]
    src = [int(source_correct(g, r)) for g, r in pairs]
    claim_ok = [int(claim_correct(g, r)) for g, r in pairs]
    right = [int(g["label"] == verdict(r)) for g, r in pairs]
    one = [1] * len(pairs)
    f1 = []
    for label in LABELS:
        tp = sum(g["label"] == label == verdict(r) for g, r in pairs)
        n = sum(g["label"] == label for g, _ in pairs) + sum(verdict(r) == label for _, r in pairs)
        f1.append(2 * tp / n if n else 0.0)
    none = [(g, r) for g, r in pairs if g["label"] == NOT_ENOUGH]
    some = [(g, r) for g, r in pairs if g["label"] != NOT_ENOUGH]
    n = len(pairs)
    return {
        "claims": n,
        "verdicts": sum(given),
        "source_correct_verdicts": sum(src),
        "source_correct_per_verdict": round(sum(src) / max(1, sum(given)), 3),
        "source_correct_per_verdict_95": _interval(src, given),
        "verdicts_without_evidence": f"{sum(verdict(r) in (SUPPORT, CONTRADICT) for _, r in none)}/{len(none)}",
        "missed_evidence": f"{sum(verdict(r) == NOT_ENOUGH for _, r in some)}/{len(some)}",
        "source_correct_claims": sum(claim_ok),
        "source_correct_per_claim": round(sum(claim_ok) / n, 3),
        "source_correct_per_claim_95": _interval(claim_ok, one),
        "accuracy": round(sum(right) / n, 3),
        "accuracy_95": _interval(right, one),
        "macro_f1": round(sum(f1) / 3, 3),
        "not_checked": sum(r.get("status") == NOT_CHECKED for _, r in pairs),
        "calls_per_claim": round(sum(r.get("calls", 0) for _, r in pairs) / n, 2),
        "tokens_per_claim": round(sum(r.get("tokens", 0) for _, r in pairs) / n),
        "seconds_per_claim": round(sum(r.get("seconds", 0) for _, r in pairs) / n, 1),
        "second_search": sum(r.get("searches", 1) > 1 for _, r in pairs),
        "annotated_paper_read": f"{sum(bool(set(_papers(r)) & set(g['evidence'])) for g, r in some)}/{len(some)}"
        if any(r["papers"] for _, r in pairs) else "not saved",
        **(_board_numbers(some, [r for _, r in pairs]) if any(r.get("board") for _, r in pairs) else {}),
    }


def _papers(row: dict) -> List[str]:
    """The papers the model could choose from. Those of the counter-check came after its choice, so they do not count."""
    steps = row.get("steps") or []                   # v1 saved no steps, and it had no counter-check
    names = [s["did"] for s in steps]
    if "counter-check" not in names:
        return row["papers"]
    # Papers are saved in the order they were read: the first five, then the new ones of every second search.
    new = [re.search(r" from (\d+) new papers", s["text"]) for s in steps[:names.index("counter-check")] if s["did"] == "core sentences"]
    return row["papers"][:PAPERS + sum(int(m[1]) for m in new if m)]


def _board(row: dict, how: Sequence[str] = (FOUND, NEIGHBOUR, SECOND)) -> Set[Tuple[str, int]]:
    """The sentences the model could choose from. Those of the counter-check came after its choice, so they do not count."""
    return {(x["doc_id"], x["number"]) for x in row.get("board", []) if x["how"] in how}


def _board_numbers(some: List[Tuple[dict, dict]], rows: List[dict]) -> dict:
    """Did the hunt bring the marked sentence into view? And what did the counter-check find?"""
    first = [bool(marked_sentences(g) & _board(r, (FOUND,))) for g, r in some]
    end = [bool(marked_sentences(g) & _board(r)) for g, r in some]
    conflicts = [r for r in rows if r["label"] == CONFLICT]
    return {
        "marked_sentence_on_board_first_look": f"{sum(first)}/{len(some)}",
        "marked_sentence_on_board_at_the_end": f"{sum(end)}/{len(some)}",
        "looked_around": sum(any(x["how"] == NEIGHBOUR for x in r.get("board", [])) for r in rows),
        "sentences_seen_per_claim": round(sum(len(r.get("board", [])) for r in rows) / len(rows), 1),
        "counter_checks_with_new_sentences": sum(any(x["how"] == COUNTER for x in r.get("board", [])) for r in rows),
        "conflicts": len(conflicts),
        "conflict_ids": sorted(r["id"] for r in conflicts),
        "right_verdicts_that_became_a_conflict": sum(source_correct(g, r) and r["label"] == CONFLICT for g, r in some),
    }


def load_run(path: str | Path):
    """Return (first answers, final answers) of a run; final = after the repeat passes."""
    if str(path).endswith(".json"):                  # v0.4 wrote one file per run and counted sentences from 0
        old = json.loads(Path(path).read_text(encoding="utf-8"))["details"]
        rows = {r["claim_id"]: {"id": r["claim_id"], "status": CHECKED, "label": r["pred"], "doc_id": str(r["doc_id"]),
                                "sentences": [s + 1 for s in r["sentences"]], "papers": []} for r in old}
        return rows, rows
    first, final = {}, {}
    for row in read_jsonl(path):
        first.setdefault(row["id"], row)
        final[row["id"]] = row
    return first, final


# ---------------------------------------------------------------- errors: which step failed first?

FAILURES = ("paper not found", "stopped by the floor", "sentence not on the board", "other sentence or paper than marked",
            "stopped by a gate", "judged wrong", "not checked")


def first_failure(gold: dict, row: dict) -> Optional[str]:
    """The first step of the chain that went wrong, None for a right answer. Later steps cannot repair it."""
    if claim_correct(gold, row):
        return None
    if row["status"] == NOT_CHECKED:
        return "not checked"
    if gold["label"] != NOT_ENOUGH:
        if not set(_papers(row)) & set(gold["evidence"]):
            return "paper not found"
        if not row["calls"]:                        # the code stopped before it asked the model
            return "stopped by the floor"
        if not marked_sentences(gold) & _board(row):
            return "sentence not on the board"
        if verdict(row) == gold["label"]:
            return "other sentence or paper than marked"
        if verdict(row) == NOT_ENOUGH and any(g["blocks"] and not g["passed"] for g in row["gates"]):
            return "stopped by a gate"
    return "judged wrong"


def outcome(gold: dict, row: dict) -> str:
    """What the reader saw in a wrong answer. Not every kind is equally bad."""
    if row["status"] == NOT_CHECKED:
        return "no result"
    if verdict(row) == NOT_ENOUGH:
        return "said: no evidence"
    if gold["label"] == NOT_ENOUGH:
        return "verdict, but nothing is marked"
    return "right label, other source" if verdict(row) == gold["label"] else "opposite label"


def errors(gold: List[dict], rows: Dict[str, dict]) -> dict:
    """Count the first failures, and how often each gate failed on right and on wrong verdicts."""
    table: Dict[str, Counter] = {name: Counter() for name in FAILURES}
    wrong, gates = [], {}
    if not all("board" in r for r in rows.values()):
        sys.exit("only runs of v2 have saved the steps that this command needs")
    for g in gold:
        r = rows[g["id"]]
        step = first_failure(g, r)
        if step:
            table[step][outcome(g, r)] += 1
            wrong.append({"id": g["id"], "step": step, "marked": g["label"], "said": r["label"],
                          "claim": g["claim"], "reason": r["reason"]})
        if verdict(r) in (SUPPORT, CONTRADICT):
            for gate in r["gates"]:
                count = gates.setdefault(gate["name"], {"failed on right verdicts": 0, "failed on wrong verdicts": 0})
                if not gate["passed"]:
                    count["failed on right verdicts" if source_correct(g, r) else "failed on wrong verdicts"] += 1
    return {"claims": len(gold), "wrong": len(wrong),
            "first step that failed": {name: {"claims": sum(c.values()), **c} for name, c in table.items()},
            "gates": gates, "list": sorted(wrong, key=lambda w: (FAILURES.index(w["step"]), w["id"]))}


# ---------------------------------------------------------------- run

class Finders:
    """Give every claim a sentence scorer that has not learned from it.

    The weights come from training claims. A training claim is therefore scored with the weights
    of the fold it was left out of. All other claims use the final weights.
    """

    def __init__(self, library):
        self.final = core.CoreFinder(library)
        self.of: Dict[str, Tuple[core.CoreFinder, str]] = {}
        for k, fold in enumerate(json.loads(FOLDS_FILE.read_text()) if FOLDS_FILE.exists() else [], 1):
            finder = core.CoreFinder(library, fold["weights"])
            self.of.update({i: (finder, f"without fold {k}") for i in fold["ids"]})

    def get(self, claim: dict) -> Tuple[core.CoreFinder, str]:
        if claim["id"] not in self.of and claim.get("split") == "train" and claim["evidence"]:
            sys.exit(f"claim {claim['id']} was used to learn the weights and is in no fold: run scripts/train_core.py")
        return self.of.get(claim["id"], (self.final, "final"))


class NotingClient(LLMClient):
    """The normal client, but it writes down how long every question was and how much of it arrived.

    scripts/find_lost_questions.py compares the two numbers after a run.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sent: List[dict] = []

    def _read(self, raw: bytes, sent: int) -> dict:
        try:
            usage = json.loads(raw).get("usage") or {}
        except (ValueError, AttributeError):         # half an answer; the normal client deals with it
            usage = {}
        self.sent.append({"prompt_chars": sent, "prompt_tokens": usage.get("prompt_tokens"),
                          "total_tokens": usage.get("total_tokens")})
        return super()._read(raw, sent)


def version() -> str:
    """Short name of the code that decides what the model sees and what counts. Changes with every edit."""
    here = Path(__file__).parent
    names = ("pipeline.py", "core.py", "core_weights.json", "board.py", "agent.py", "gates.py", "answer.py")
    return hashlib.sha1(b"\0".join((here / n).read_bytes() for n in names if (here / n).exists())).hexdigest()[:10]


def to_row(claim: dict, answer, sent: List[dict], extra: dict) -> dict:
    """One line of a result file: enough to find out later why an answer was wrong, without asking again."""
    source, against = answer.source, answer.against
    # The verdict before the search for the other side. It differs from the label only for a CONFLICT.
    first_label = source["says"] if answer.label == CONFLICT else answer.label
    searches = [s["text"] for s in answer.steps if s["by"] == "code" and s["did"] == "search"]
    return {"id": claim["id"], "status": answer.status, "label": answer.label, "first_label": first_label,
            "reason": answer.reason, "missing": answer.missing,
            "doc_id": source["doc_id"] if source else None,
            "sentences": [s["number"] for s in source["sentences"]] if source else [],
            "against": {"doc_id": against["doc_id"], "sentences": [s["number"] for s in against["sentences"]]} if against else None,
            "papers": [p["doc_id"] for p in answer.papers_read],
            "board": [{k: x.get(k) for k in ("id", "doc_id", "number", "how", "score", "grade", "why")} for x in answer.board],
            "gates": [{k: g.get(k) for k in ("name", "value", "limit", "passed", "blocks")} for g in answer.gates],
            "steps": answer.steps, "funnel": answer.funnel, "sent": sent,
            "searches": len(searches), "queries": searches[1:],
            "rejected": sum(s["did"] == "reject" for s in answer.steps),
            "calls": answer.calls, "tokens": answer.tokens, "seconds": answer.seconds, "model": answer.model, **extra}


def run(setup: str, claims: List[dict], out: Path, workers: int = 3, passes: int = 3,
        exclude: Dict[str, List[str]] | None = None, hide: Dict[str, Sequence[Tuple[str, int]]] | None = None) -> None:
    """Ask every claim once and write each answer to disk as soon as it is there.

    After a stop (Ctrl-C or an error) no new claim is asked, the answers on their way are still saved, and
    the same command continues. Claims that end as "not checked" are asked again in at most two later
    passes; answered claims are never asked again.
    exclude: claim id -> papers that must not be found. hide: claim id -> sentences that must not be used.
    """
    from . import agent
    from .pipeline import Pipeline

    library = Pipeline.load()
    library.dense.load_model()
    finders = Finders(library)
    settings, code = load_settings(), version()
    prompt = hashlib.sha1(agent.PROMPT.encode()).hexdigest()[:10]
    commit = subprocess.run(["git", "describe", "--always", "--dirty", "--exclude", "*"], capture_output=True, text=True,
                            cwd=PROJECT_ROOT).stdout.strip()          # "-dirty" = the files differ from the commit
    if out.exists() and any((r["setup"], r.get("version")) != (setup, code) for r in read_jsonl(out)):
        sys.exit(f"{out} belongs to another setup or another version of the code")
    out.parent.mkdir(parents=True, exist_ok=True)
    scorer = {c["id"]: finders.get(c) for c in claims}                # stops here if weights are missing, not halfway

    def one(claim: dict) -> dict:
        client, (finder, weights) = NotingClient(settings, retries=4), scorer[claim["id"]]
        papers = list((exclude or {}).get(claim["id"], ()))
        sentences = list((hide or {}).get(claim["id"], ()))
        answer = agent.check_claim(claim["claim"], library, client, exclude=papers, hide=sentences, finder=finder, **SETUPS[setup])
        return to_row(claim, answer, client.sent, {
            "hidden_papers": papers, "hidden_sentences": sentences, "weights": weights,
            "setup": setup, "version": code, "prompt": prompt, "commit": commit})

    writing = threading.Lock()

    def save(claim: dict, f) -> None:
        line = json.dumps(one(claim)) + "\n"         # plain ASCII, so a broken character in a reply cannot stop the run
        with writing:
            f.write(line)
            f.flush()

    for attempt in range(1, passes + 1):
        rows = read_jsonl(out) if out.exists() else []
        tried = Counter(r["id"] for r in rows if not r.get("lost"))   # the note about a lost question was no try
        final = {r["id"]: r for r in rows}
        todo = [c for c in claims if c["id"] not in final
                or (final[c["id"]]["status"] == NOT_CHECKED and tried[c["id"]] < passes)]
        if not todo:
            break
        with open(out, "a", encoding="utf-8") as f:
            pool = ThreadPoolExecutor(workers)
            try:
                for i, saved in enumerate(as_completed([pool.submit(save, c, f) for c in todo]), 1):
                    saved.result()                                    # an error of the worker stops the run here
                    if i % 20 == 0:
                        print(f"{setup} pass {attempt}: {i}/{len(todo)}", flush=True)
            finally:
                pool.shutdown(cancel_futures=True)                    # waits for the claims already asked, drops the others


# ---------------------------------------------------------------- search numbers, offline

def search_numbers() -> dict:
    """hit@5: share of claims with at least one annotated paper among the first 5."""
    from .pipeline import CANDIDATES, Pipeline
    from .tokenize import tokenize

    library = Pipeline.load()
    out = {}
    for split in ("train", "test"):
        claims = [c for c in load_claims(split) if c["evidence"]]
        ranks: Dict[str, List[int]] = {"BM25": [], "vector": [], "both": []}
        for c in claims:
            lists = {"BM25": library.bm25.search(tokenize(c["claim"]), CANDIDATES),
                     "vector": library.dense.search(c["claim"], CANDIDATES),
                     "both": library.rank(c["claim"], CANDIDATES)}
            for name, hits in lists.items():
                ids = [library.docs[i].doc_id for i, _ in hits]
                ranks[name].append(next((n for n, d in enumerate(ids, 1) if d in c["evidence"]), 10 ** 6))
        out[split] = {"claims": len(claims), **{name: {
            "hit@5": round(sum(x <= 5 for x in r) / len(r), 3),
            "hit@10": round(sum(x <= 10 for x in r) / len(r), 3),
            "mrr@10": round(sum(1 / x for x in r if x <= 10) / len(r), 3)} for name, r in ranks.items()}}
        if split == "train":
            out["missed_ids"] = [c["id"] for c, x in zip(claims, ranks["both"]) if x > 5]
    return out


# ---------------------------------------------------------------- core sentence numbers, offline

MODES = ("words", "meaning", "both", "learned")
PLACES = (1, 3, 5, 8, 10)


def per_paper(ranked: Sequence[core.Core], keep: int = 2) -> List[core.Core]:
    """The old cut of v0.4: the best sentences of every paper, however weak the paper is."""
    count: Counter = Counter()
    out = []
    for c in ranked:
        count[c.doc.doc_id] += 1
        if count[c.doc.doc_id] <= keep:
            out.append(c)
    return out


# Three ways to choose from the same ranking. The last two show the same number of sentences.
CUTS = {
    "8 together": lambda ranked: core.pick(ranked, 8),            # what the product shows
    "10 together": lambda ranked: core.pick(ranked, 10),
    "2 per paper": lambda ranked: per_paper(ranked, 2),
}


def core_table(claims: List[dict], library, finders: Finders) -> dict:
    """How often is a marked sentence near the top, and is it still there after the cut?"""
    paper_found, words_read = [], []
    place: Dict[str, List[int]] = {m: [] for m in MODES}
    kept = {(m, cut): [] for m in MODES for cut in CUTS}          # 1 = a marked sentence is still there
    words_shown = {(m, cut): [] for m in MODES for cut in CUTS}
    for c in claims:
        docs, marked = library.retrieve(c["claim"], PAPERS), marked_sentences(c)
        paper_found.append(int(any(d.doc_id in c["evidence"] for d in docs)))
        words_read.append(sum(len(s.split()) for d in docs for s in d.sentences))
        for mode in MODES:
            ranked = finders.get(c)[0].rank(c["claim"], docs, mode)
            place[mode].append(next((i for i, x in enumerate(ranked, 1) if x.key in marked), 10 ** 6))
            for cut, choose in CUTS.items():
                shown = choose(ranked)
                kept[mode, cut].append(int(any(x.key in marked for x in shown)))
                words_shown[mode, cut].append(sum(len(x.text.split()) for x in shown))

    n, one = len(claims), [1] * len(claims)
    first = {m: [int(x == 1) for x in place[m]] for m in MODES}

    def against(name: str, a: List[int], b: List[int]) -> dict:
        only_a, only_b = sum(x > y for x, y in zip(a, b)), sum(x < y for x, y in zip(a, b))
        return {"question": name, "A": sum(a), "B": sum(b), "only A": only_a, "only B": only_b, "sign test p": sign_test(only_a, only_b)}

    return {
        "claims": n,
        "upper limit: a marked paper is among the five": round(sum(paper_found) / n, 3),
        "ranking": {m: {**{f"hit@{k}": round(sum(x <= k for x in place[m]) / n, 3) for k in PLACES},
                        "hit@1 95%": _interval(first[m], one)} for m in MODES},
        "kept": {m: {cut: {"kept": round(sum(kept[m, cut]) / n, 3), "95%": _interval(kept[m, cut], one),
                           "share of the text": round(sum(words_shown[m, cut]) / sum(words_read), 3)} for cut in CUTS} for m in MODES},
        "claim by claim": [
            against("marked sentence first: A learned, B both", first["learned"], first["both"]),
            against("kept with 8 together: A learned, B both", kept["learned", "8 together"], kept["both", "8 together"]),
            against("learned ranking: A 10 together, B 2 per paper", kept["learned", "10 together"], kept["learned", "2 per paper"]),
            against("same words, no learning: A 10 together, B 2 per paper", kept["words", "10 together"], kept["words", "2 per paper"]),
            against("new and old: A learned, 8 together, B words, 2 per paper", kept["learned", "8 together"], kept["words", "2 per paper"]),
        ],
    }


def print_core(numbers: dict) -> None:
    for name, t in numbers.items():
        print(f"\n{name}: {t['claims']} claims, a marked paper is among the five for {t['upper limit: a marked paper is among the five']:.1%}")
        print(f"{'':10}" + "".join(f"{'top ' + str(k):>8}" for k in PLACES) + "".join(f"{cut:>14}{'text':>7}" for cut in CUTS))
        for m in MODES:
            print(f"{m:10}" + "".join(f"{t['ranking'][m][f'hit@{k}']:8.1%}" for k in PLACES)
                  + "".join(f"{x['kept']:14.1%}{x['share of the text']:7.0%}" for x in t["kept"][m].values()))
        for x in t["claim by claim"]:
            print(f"  {x['question']}: {x['A']} and {x['B']}; only A {x['only A']}, only B {x['only B']}, p = {x['sign test p']}")
        for text, count in t.get("floor", {}).items():
            print(f"  floor: {text}: {count}")


def core_numbers() -> dict:
    """The table for the training claims (weights that did not learn from the claim) and for the dev claims."""
    from .pipeline import Pipeline

    library = Pipeline.load()
    finders = Finders(library)
    train, dev = ([c for c in load_claims(split) if c["evidence"]] for split in ("train", "test"))
    learned_from = {d for c in train for d in c["evidence"]}
    unknown = [c for c in dev if not set(c["evidence"]) & learned_from]
    numbers = {"train": core_table(train, library, finders), "dev": core_table(dev, library, finders),
               "dev, marked papers that no training claim has": core_table(unknown, library, finders)}
    for name, split in (("train", "train"), ("dev", "test")):
        numbers[name]["floor"] = floor_table(load_claims(split), library, finders)
    return numbers


def floor_table(claims: List[dict], library, finders: Finders) -> dict:
    """How many claims does the floor stop before the model is asked? With a marked sentence this is an error.

    Like the agent, it looks only at the sentences that would be shown.
    """
    stopped = {True: 0, False: 0}
    for c in claims:
        finder = finders.get(c)[0]
        ranked = finder.rank(c["claim"], library.retrieve(c["claim"], PAPERS))
        stopped[bool(c["evidence"])] += core.closest(core.pick(ranked)) < finder.floor
    some = sum(bool(c["evidence"]) for c in claims)
    return {"stopped although a sentence is marked": f"{stopped[True]}/{some}",
            "stopped and nothing is marked": f"{stopped[False]}/{len(claims) - some}"}


# ---------------------------------------------------------------- command line

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("search")
    sub.add_parser("core")
    r = sub.add_parser("run")
    r.add_argument("--setup", choices=SETUPS, required=True)
    r.add_argument("--claims", required=True, help='"test" for the dev claims, or a text file with training claim ids')
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--workers", type=int, default=3)
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    e = sub.add_parser("errors")
    e.add_argument("file")
    args = ap.parse_args()

    if args.cmd in ("search", "core"):
        numbers = search_numbers() if args.cmd == "search" else core_numbers()
        missed = numbers.pop("missed_ids", None)
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"{args.cmd}.json").write_text(json.dumps(numbers, indent=1) + "\n")
        print_core(numbers) if args.cmd == "core" else print(json.dumps(numbers, indent=1))
        if missed is not None:
            (RESULTS / "missed_ids.txt").write_text("\n".join(missed) + "\n")
            print(len(missed), "claims whose marked paper is not among the first five")
        return
    if args.cmd == "run":
        if args.claims == "test":
            claims = load_claims("test")
        else:
            by_id = {c["id"]: c for c in load_claims("train")}
            claims = [by_id[i] for i in Path(args.claims).read_text().split()]
        run(args.setup, claims, args.out, args.workers)
        return
    gold = {c["id"]: c for split in ("train", "test") for c in load_claims(split)}
    if args.cmd == "compare":
        print(json.dumps(compare(gold, load_run(args.a)[1], load_run(args.b)[1]), indent=1))
    elif args.cmd == "errors":
        final = load_run(args.file)[1]
        found = errors([gold[i] for i in final], final)
        lines = found.pop("list")
        print(json.dumps(found, indent=1))
        for w in lines:
            print(f"{w['step']} | {w['id']} | marked {w['marked']}, said {w['said']} | {w['claim']} | {w['reason']}")
    else:
        for path in args.files:
            first, final = load_run(path)
            claims = [gold[i] for i in final]
            print(path, json.dumps({"before the repeats": {k: v for k, v in metrics(claims, first).items() if k in
                                    ("source_correct_per_verdict", "source_correct_claims", "not_checked")},
                                    **metrics(claims, final)}, indent=1))


if __name__ == "__main__":
    main()
