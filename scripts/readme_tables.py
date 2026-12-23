"""Fill the tables in README.md from the result files, so no number is typed by hand.

    python scripts/readme_tables.py           write the tables
    python scripts/readme_tables.py --check   only say whether they are up to date
    python scripts/readme_tables.py --show    print all tables, change nothing

A table goes between two comments in the README: <!-- name --> and <!-- end -->. Tables without a
place in the README are left out. A run that does not exist yet or is still going on is not in its table.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.evaluate import (CONFLICT, FAILURES, OLD_RESULTS, RESULTS, SETUPS, errors, load_claims, load_run,  # noqa: E402
                               metrics, verdict)

README = ROOT / "README.md"
V04 = ROOT / "results" / "v0.4.0" / "eval_full_all_dense_agent_20261209_1835.json"
OLD_NAMES = {"W-loop": "**Agent** (5 abstracts, may search again)", "W-one": "One call, 5 abstracts",
             "W-ten": "One call, 10 abstracts", "S-loop": "Agent as in v0.4 (1-2 selected sentences per paper)"}
NAMES = {"v2": "**v2**: hunt on 8 core sentences + counter-check", "v2-hunt": "v2 without the counter-check",
         "v2-one": "One look at 8 core sentences", "v2-more": "One look at 20 sentences",
         "W-loop": "v1: agent, 5 whole abstracts", "W-one": "v1: one call, 5 whole abstracts"}
MODES = {"words": "same words (BM25)", "meaning": "similar meaning (embedding)", "both": "both, fixed weights",
         "learned": "**13 signals, learned weights**"}
NOT_YET = "(result follows)"


def percent(x: float) -> str:
    return f"{100 * x:.0f}%"


def table(head: list, rows: list) -> str:
    if not rows:
        return NOT_YET
    lines = ["| " + " | ".join(map(str, line)) + " |" for line in [head, *rows]]
    return "\n".join([lines[0], "|---" * len(head) + "|", *lines[1:]])


def run_table(files, split: str, new: bool = False) -> str:
    """One line per run. new: also show how many verdicts were shown as a conflict (v2 only)."""
    gold = {c["id"]: c for c in load_claims(split)}
    head = ["Version", "Source-correct verdicts", "Verdict although nothing is annotated", "Source-correct claims",
            "Accuracy / macro-F1", "Not checked", "Calls, tokens per claim"]
    out = []
    for name, path in files:
        if not path.exists():
            continue
        rows = load_run(path)[1]
        m = metrics([gold[i] for i in rows], rows)
        low, high = m["source_correct_per_verdict_95"]
        line = [name, f"{m['source_correct_verdicts']} of {m['verdicts']} = {percent(m['source_correct_per_verdict'])} "
                      f"({percent(low)} to {percent(high)})", m["verdicts_without_evidence"].replace("/", " of "),
                f"{m['source_correct_claims']} of {m['claims']}" if new else percent(m["source_correct_per_claim"]),
                f"{m['accuracy']:.3f} / {m['macro_f1']:.3f}", m["not_checked"],
                f"{m['calls_per_claim']}, {m['tokens_per_claim']:,}" if m["tokens_per_claim"] else "not saved"]
        out.append(line + [m["conflicts"] if "conflicts" in m else "-"] if new else line)
    return table(head + ["Shown as conflict"] if new else head, out)


def claims_in(prefix: str) -> int:
    """How many claims a complete run of this set has."""
    ids = {"tuning": OLD_RESULTS / "tuning_ids.txt", "fresh": RESULTS / "fresh_ids.txt"}.get(prefix)
    return len(ids.read_text().split()) if ids else len(load_claims("test"))


def runs(prefix: str, setups, folder: Path | None = None) -> list:
    """[(name in the table, result file)], normally in results/v2. Only complete runs: half a run would mislead."""
    files = [(NAMES[s], (folder or RESULTS) / f"{prefix}_{s}.jsonl") for s in setups]
    return [(name, path) for name, path in files if path.exists() and len(load_run(path)[1]) >= claims_in(prefix)]


def core_table() -> str:
    """The core sentence: how good is the ranking, and what survives the cut?"""
    if not (RESULTS / "core.json").exists():
        return NOT_YET
    numbers = json.loads((RESULTS / "core.json").read_text())
    out = []
    for part, name in (("train", "505 training claims"), ("dev", "188 dev claims")):
        t = numbers[part]
        for m, text in MODES.items():
            rank, kept = t["ranking"][m], t["kept"][m]
            out.append([name, text, f"{rank['hit@1']:.1%}", f"{rank['hit@3']:.1%}", f"{rank['hit@5']:.1%}",
                        *(f"{kept[cut]['kept']:.1%} with {percent(kept[cut]['share of the text'])} of the text"
                          for cut in ("8 together", "10 together", "2 per paper"))])
        out.append([name, "upper limit (paper found)", *[f"{t['upper limit: a marked paper is among the five']:.1%}"] * 6])
    return table(["Claims", "Ranking of all sentences", "Marked sentence first", "in the top 3", "in the top 5",
                  "kept: 8 places for all papers together", "kept: 10 places together", "kept: 2 per paper (close to v0.4)"], out)


def hunt_table() -> str:
    """Does the loop bring the marked sentence into view, and what does it cost?"""
    gold = {c["id"]: c for c in load_claims("train")}
    out = []
    for name, path in runs("tuning", SETUPS):
        if path.exists():
            rows = load_run(path)[1]
            m = metrics([gold[i] for i in rows], rows)
            out.append([name, m["marked_sentence_on_board_first_look"].replace("/", " of "),
                        m["marked_sentence_on_board_at_the_end"].replace("/", " of "), m["looked_around"], m["second_search"],
                        m["sentences_seen_per_claim"], m["calls_per_claim"]])
    return table(["Version", "Marked sentence seen in the first look", "seen at the end of the hunt", "Claims with look around",
                  "Claims with a second search", "Sentences seen per claim", "Calls per claim"], out)


def error_table() -> str:
    """The first step that failed, for all wrong claims of the v2 runs."""
    names = {"tuning": ("200 tuning claims", "train"), "fresh": ("200 fresh claims", "train"), "test": ("300 dev claims", "test")}
    columns = []
    for prefix, (text, split) in names.items():
        path = next((p for _, p in runs(prefix, SETUPS) if p.exists()), None)       # v2 if it exists
        if path:
            rows = load_run(path)[1]
            found = errors([c for c in load_claims(split) if c["id"] in rows], rows)
            columns.append((text, found["wrong"], found["first step that failed"]))
    if not columns:
        return NOT_YET
    return table(["First step that failed", *(text for text, _, _ in columns)],
                 [[step, *(c[step]["claims"] for _, _, c in columns)] for step in FAILURES]
                 + [["all wrong claims", *(wrong for _, wrong, _ in columns)]])


def search_table() -> str:
    s = json.loads((OLD_RESULTS / "search.json").read_text())          # the search for papers did not change in v2
    out = []
    for key, name in (("BM25", "Words only (BM25)"), ("vector", "Meaning only (bge-small + FAISS)"), ("both", "**Both, merged 0.3 / 0.7**")):
        a, b = s["train"][key], s["test"][key]
        out.append([name, f"{a['hit@5']:.3f}", f"{b['hit@5']:.3f}", f"{a['mrr@10']:.3f} / {b['mrr@10']:.3f}"])
    return table(["Search", f"hit@5 on {s['train']['claims']} training claims", f"hit@5 on {s['test']['claims']} test claims",
                  "MRR@10 training / test"], out)


def missed_table() -> str:
    gold = {c["id"]: c for c in load_claims("train")}
    out = []
    for setup in ("W-loop", "W-ten"):
        rows = load_run(OLD_RESULTS / f"missed_{setup}.jsonl")[1]
        m = metrics([gold[i] for i in rows], rows)
        out.append([OLD_NAMES[setup], m["annotated_paper_read"].replace("/", " of "), f"{m['source_correct_verdicts']} of {m['claims']}"])
    return table(["Version", "Annotated paper read", "Source-correct"], out)


def removal_table(files, first_column: bool = True) -> str:
    gold = {c["id"]: c for c in load_claims("test")}
    out = []
    for name, path in files:
        if not path.exists() or len(load_run(path)[1]) < int(path.stem.rsplit("_", 1)[1]):       # the number in the file name
            continue
        count = Counter("not checked" if r["label"] is None else "no evidence" if verdict(r) == "NOT_ENOUGH_INFO" else
                        "conflict" if r["label"] == CONFLICT else
                        "same" if r["label"] == gold[i]["label"] else "opposite" for i, r in load_run(path)[1].items())
        line = [count["no evidence"], count["same"], count["opposite"], count["not checked"]]
        out.append([name, *line[:3], count["conflict"], line[3]] if first_column else line)
    head = ["\"Not enough evidence\"", "Same verdict from another paper", "Opposite verdict", "Not checked"]
    return table(["Hidden", "\"Not enough evidence\"", "Same verdict from another sentence", "Opposite verdict", "Conflict", "Not checked"]
                 if first_column else head, out)


OLD_RUNS = ("W-loop", "W-one")
TABLES = {
    # v2
    "core": core_table,
    "design": lambda: run_table(runs("tuning", SETUPS) + runs("tuning", OLD_RUNS, OLD_RESULTS), "train", new=True),
    "hunt": hunt_table,
    "fresh": lambda: run_table(runs("fresh", [*SETUPS, "W-one"]), "train", new=True),
    "dev": lambda: run_table(runs("test", SETUPS) + runs("test", OLD_RUNS, OLD_RESULTS) + [("v0.4: agent (16 of 300 answered by its keyword rules)", V04)], "test", new=True),
    "errors": error_table,
    "removal-v2": lambda: removal_table([("the marked papers", RESULTS / "removal_papers_50.jsonl"),
                                         ("only the marked sentences", RESULTS / "removal_sentences_50.jsonl")]),
    # v1.0.0, as measured then
    "test": lambda: run_table([(OLD_NAMES[s], OLD_RESULTS / f"test_{s}.jsonl") for s in OLD_RUNS], "test"),
    "tuning": lambda: run_table([(name, OLD_RESULTS / f"tuning_{s}.jsonl") for s, name in OLD_NAMES.items()], "train"),
    "search": search_table, "missed": missed_table,
    "removal": lambda: removal_table([("", OLD_RESULTS / "removal_50.jsonl")], first_column=False),
}


def fill(text: str) -> str:
    """Put the current numbers into every table that has a place in the text."""
    def one(m) -> str:
        if m.group(1) not in TABLES:
            raise SystemExit(f"README.md asks for a table '{m.group(1)}', known are: {', '.join(TABLES)}")
        return f"<!-- {m.group(1)} -->\n{TABLES[m.group(1)]()}\n<!-- end -->"

    return re.sub(r"<!-- ([\w-]+) -->\n.*?<!-- end -->", one, text, flags=re.S)


if __name__ == "__main__":
    if "--show" in sys.argv:
        for table_name, build in TABLES.items():
            print(f"\n{table_name}\n{build()}")
        sys.exit()
    old = README.read_text(encoding="utf-8")
    new = fill(old)
    if "--check" in sys.argv:
        sys.exit(0 if new == old else "README.md is not up to date: run python scripts/readme_tables.py")
    README.write_text(new, encoding="utf-8")
