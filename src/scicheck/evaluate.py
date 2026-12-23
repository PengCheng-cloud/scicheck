"""Measure SciCheck on SciFact claims with known answers. Rules: results/PROTOCOL.md.

    python -m scicheck.evaluate search                          search only, offline
    python -m scicheck.evaluate run --setup W-loop --claims ids.txt --out run.jsonl
    python -m scicheck.evaluate report run.jsonl [other.jsonl]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

from .answer import CONTRADICT, NOT_CHECKED, NOT_ENOUGH, SUPPORT
from .config import PROJECT_ROOT, load_settings

DATA = PROJECT_ROOT / "data" / "full"
RESULTS = PROJECT_ROOT / "results" / "v1.0.0"
LABELS = (SUPPORT, CONTRADICT, NOT_ENOUGH)
# setup -> (whole abstracts?, papers per search, rounds)
SETUPS = {"S-loop": (False, 5, 4), "W-one": (True, 5, 1), "W-ten": (True, 10, 1), "W-loop": (True, 5, 4)}


def read_jsonl(path: str | Path) -> List[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def load_claims(split: str) -> List[dict]:
    """split: "train" or "test". SciFact numbers sentences from 0, SciCheck from 1."""
    rows = read_jsonl(DATA / ("dev_claims.jsonl" if split == "test" else "train_claims.jsonl"))
    return [{"id": r["claim_id"], "claim": r["claim"], "label": r["gold_label"],
             "evidence": {d: [s + 1 for s in sents] for d, sents in r["gold_evidence"].items()}} for r in rows]


# ---------------------------------------------------------------- numbers

def source_correct(gold: dict, row: dict) -> bool:
    """Right label, right paper, and at least one annotated sentence among the cited ones."""
    return (row["label"] == gold["label"] != NOT_ENOUGH
            and bool(set(row["sentences"]) & set(gold["evidence"].get(row["doc_id"], []))))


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
    verdict = [int(r["label"] in (SUPPORT, CONTRADICT)) for _, r in pairs]
    src = [int(source_correct(g, r)) for g, r in pairs]
    claim_ok = [int(s or (g["label"] == NOT_ENOUGH == r["label"])) for s, (g, r) in zip(src, pairs)]
    right = [int(g["label"] == r["label"]) for g, r in pairs]
    one = [1] * len(pairs)
    f1 = []
    for label in LABELS:
        tp = sum(g["label"] == label == r["label"] for g, r in pairs)
        n = sum(g["label"] == label for g, _ in pairs) + sum(r["label"] == label for _, r in pairs)
        f1.append(2 * tp / n if n else 0.0)
    none = [(g, r) for g, r in pairs if g["label"] == NOT_ENOUGH]
    some = [(g, r) for g, r in pairs if g["label"] != NOT_ENOUGH]
    n = len(pairs)
    return {
        "claims": n,
        "verdicts": sum(verdict),
        "source_correct_verdicts": sum(src),
        "source_correct_per_verdict": round(sum(src) / max(1, sum(verdict)), 3),
        "source_correct_per_verdict_95": _interval(src, verdict),
        "verdicts_without_evidence": f"{sum(r['label'] in (SUPPORT, CONTRADICT) for _, r in none)}/{len(none)}",
        "missed_evidence": f"{sum(r['label'] == NOT_ENOUGH for _, r in some)}/{len(some)}",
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
    }


def load_run(path: str | Path):
    """Return (first answers, final answers) of a run; final = after the repeat passes."""
    first, final = {}, {}
    for row in read_jsonl(path):
        first.setdefault(row["id"], row)
        final[row["id"]] = row
    return first, final


# ---------------------------------------------------------------- run

def run(setup: str, claims: List[dict], out: Path, workers: int = 3, passes: int = 3,
        exclude: Dict[str, List[str]] | None = None) -> None:
    """Ask every claim once and write each answer to disk at once. Stops and restarts safely.

    Claims that end as "not checked" are asked again in later passes; answered claims never are.
    """
    from . import agent
    from .llm_client import LLMClient
    from .pipeline import Pipeline

    whole, top_k, rounds = SETUPS[setup]
    library = Pipeline.load()
    library.dense.load_model()
    select = None
    if not whole:
        from .locate import V04Selector
        select = V04Selector(library)
    settings = load_settings()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                            cwd=PROJECT_ROOT).stdout.strip()
    prompt = hashlib.sha1("\n".join([agent.RULES, agent.ANSWER, agent.ABSTAIN_LATER, agent.SEARCH]).encode()).hexdigest()[:10]
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, passes + 1):
        final = load_run(out)[1] if out.exists() else {}
        tried = {}
        for row in (read_jsonl(out) if out.exists() else []):
            tried[row["id"]] = tried.get(row["id"], 0) + 1
        todo = [c for c in claims if c["id"] not in final
                or (final[c["id"]]["status"] == NOT_CHECKED and tried[c["id"]] < passes)]
        if not todo:
            break
        with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
            def one(c: dict) -> dict:
                a = agent.check_claim(c["claim"], library, LLMClient(settings, retries=4), rounds, top_k,
                                      (exclude or {}).get(c["id"], ()), select=select)
                return {"id": c["id"], "status": a.status, "label": a.label, "reason": a.reason,
                        "doc_id": a.source["doc_id"] if a.source else None,
                        "sentences": [s["number"] for s in a.source["sentences"]] if a.source else [],
                        "papers": [p["doc_id"] for p in a.papers_read],
                        "searches": sum(s["by"] == "code" and s["did"] == "search" for s in a.steps),
                        "queries": [s["text"] for s in a.steps if s["by"] == "code" and s["did"] == "search"][1:],
                        "rejected": sum(s["did"] == "reject" for s in a.steps),
                        "calls": a.calls, "tokens": a.tokens, "seconds": a.seconds, "model": a.model,
                        "setup": setup, "prompt": prompt, "commit": commit}
            for i, row in enumerate(pool.map(one, todo), 1):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(f"{setup} pass {attempt}: {i}/{len(todo)}", flush=True)


# ---------------------------------------------------------------- search numbers

def search_numbers() -> dict:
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
            "recall@5": round(sum(x <= 5 for x in r) / len(r), 3),
            "recall@10": round(sum(x <= 10 for x in r) / len(r), 3),
            "mrr@10": round(sum(1 / x for x in r if x <= 10) / len(r), 3)} for name, r in ranks.items()}}
        if split == "train":
            out["missed_ids"] = [c["id"] for c, x in zip(claims, ranks["both"]) if x > 5]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("search")
    r = sub.add_parser("run")
    r.add_argument("--setup", choices=SETUPS, required=True)
    r.add_argument("--claims", required=True, help='"test", or a text file with training claim ids')
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--workers", type=int, default=3)
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    args = ap.parse_args()

    if args.cmd == "search":
        numbers = search_numbers()
        missed = numbers.pop("missed_ids")
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "search.json").write_text(json.dumps(numbers, indent=1) + "\n")
        (RESULTS / "missed_ids.txt").write_text("\n".join(missed) + "\n")
        print(json.dumps(numbers, indent=1), len(missed), "missed")
    elif args.cmd == "run":
        if args.claims == "test":
            claims = load_claims("test")
        else:
            by_id = {c["id"]: c for c in load_claims("train")}
            claims = [by_id[i] for i in Path(args.claims).read_text().split()]
        run(args.setup, claims, args.out, args.workers)
    else:
        gold = {c["id"]: c for split in ("train", "test") for c in load_claims(split)}
        for path in args.files:
            first, final = load_run(path)
            claims = [gold[i] for i in final]
            print(path, json.dumps({"before_repeats_not_checked": sum(x["status"] == NOT_CHECKED for x in first.values()),
                                    **metrics(claims, final)}, indent=1))


if __name__ == "__main__":
    main()
