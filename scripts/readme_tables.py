"""Fill the tables in README.md from the result files, so no number is typed by hand.

    python scripts/readme_tables.py           write the tables
    python scripts/readme_tables.py --check   only say whether they are up to date
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.evaluate import RESULTS, load_claims, load_run, metrics  # noqa: E402

README = ROOT / "README.md"
NAMES = {"W-loop": "**Agent** (5 abstracts, may search again)", "W-one": "One call, 5 abstracts",
         "W-ten": "One call, 10 abstracts", "S-loop": "Agent as in v0.4 (1-2 selected sentences per paper)"}


def percent(x: float) -> str:
    return f"{100 * x:.0f}%"


def run_table(files, split: str) -> str:
    gold = {c["id"]: c for c in load_claims(split)}
    out = ["| Version | Source-correct verdicts | Verdict although nothing is annotated | Source-correct claims | Accuracy / macro-F1 | Not checked | Calls, tokens per claim |",
           "|---|---|---|---|---|---|---|"]
    for name, path in files:
        rows = load_run(path)[1]
        m = metrics([gold[i] for i in rows], rows)
        low, high = m["source_correct_per_verdict_95"]
        out.append(f"| {name} | {m['source_correct_verdicts']} of {m['verdicts']} = {percent(m['source_correct_per_verdict'])} "
                   f"({percent(low)} to {percent(high)}) | {m['verdicts_without_evidence'].replace('/', ' of ')} | "
                   f"{percent(m['source_correct_per_claim'])} | {m['accuracy']:.3f} / {m['macro_f1']:.3f} | {m['not_checked']} | "
                   f"{m['calls_per_claim']}, {m['tokens_per_claim']:,} |")
    return "\n".join(out)


def search_table() -> str:
    s = json.loads((RESULTS / "search.json").read_text())
    out = [f"| Search | hit@5 on {s['train']['claims']} training claims | hit@5 on {s['test']['claims']} test claims | MRR@10 training / test |",
           "|---|---|---|---|"]
    for key, name in (("BM25", "Words only (BM25)"), ("vector", "Meaning only (bge-small + FAISS)"), ("both", "**Both, merged 0.3 / 0.7**")):
        a, b = s["train"][key], s["test"][key]
        out.append(f"| {name} | {a['hit@5']:.3f} | {b['hit@5']:.3f} | {a['mrr@10']:.3f} / {b['mrr@10']:.3f} |")
    return "\n".join(out)


def missed_table() -> str:
    gold = {c["id"]: c for c in load_claims("train")}
    out = ["| Version | Annotated paper read | Source-correct |", "|---|---|---|"]
    for setup in ("W-loop", "W-ten"):
        rows = load_run(RESULTS / f"missed_{setup}.jsonl")[1]
        m = metrics([gold[i] for i in rows], rows)
        out.append(f"| {NAMES[setup]} | {m['annotated_paper_read'].replace('/', ' of ')} | {m['source_correct_verdicts']} of {m['claims']} |")
    return "\n".join(out)


def removal_table() -> str:
    gold = {c["id"]: c for c in load_claims("test")}
    rows = load_run(RESULTS / "removal_50.jsonl")[1]
    count = Counter("not checked" if r["label"] is None else "no evidence" if r["label"] == "NOT_ENOUGH_INFO" else
                    "same" if r["label"] == gold[i]["label"] else "opposite" for i, r in rows.items())
    return ("| \"Not enough evidence\" | Same verdict from another paper | Opposite verdict | Not checked |\n|---|---|---|---|\n"
            f"| {count['no evidence']} | {count['same']} | {count['opposite']} | {count['not checked']} |")


TABLES = {
    "test": lambda: run_table([(NAMES[s], RESULTS / f"test_{s}.jsonl") for s in ("W-loop", "W-one")], "test"),
    "tuning": lambda: run_table([(NAMES[s], RESULTS / f"tuning_{s}.jsonl") for s in ("W-loop", "W-one", "W-ten", "S-loop")], "train"),
    "search": search_table, "missed": missed_table, "removal": removal_table,
}


def fill(text: str) -> str:
    for name, build in TABLES.items():
        block = re.compile(rf"(<!-- {name} -->\n).*?(<!-- end -->)", re.S)
        if not block.search(text):
            raise SystemExit(f"README.md has no place for the table '{name}'")
        text = block.sub(lambda m: m.group(1) + build() + "\n" + m.group(2), text)
    return text


if __name__ == "__main__":
    old = README.read_text(encoding="utf-8")
    new = fill(old)
    if "--check" in sys.argv:
        sys.exit(0 if new == old else "README.md is not up to date: run python scripts/readme_tables.py")
    README.write_text(new, encoding="utf-8")
