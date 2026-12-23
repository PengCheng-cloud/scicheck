"""Check one claim in the terminal.

    scicheck "ALDH1 expression is associated with better prognosis in breast cancer."
    scicheck "..." --steps                                  also print every step of the hunt
    scicheck "..." --paper notes.txt --paper other.txt      your own texts, first line = title
    scicheck "..." --library my_library.jsonl               your own library (scripts/build_corpus.py)
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import List, Optional

from .agent import MAX_CHARS, MAX_PAPERS, check_claim, check_papers
from .answer import CONFLICT, CONTRADICT, NOT_CHECKED, NOT_ENOUGH, SUPPORT, Answer
from .config import load_settings
from .core import CoreFinder
from .corpus import Document, one_line, paper_from_text
from .llm_client import LLMClient
from .pipeline import Pipeline

WORDS = {SUPPORT: "SUPPORTED by this sentence", CONTRADICT: "CONTRADICTED by this sentence",
         CONFLICT: "CONFLICT: one paper supports the claim, another one contradicts it",
         NOT_ENOUGH: "NO DECIDING SENTENCE FOUND (this does not mean the claim is false)"}
SIDE = {SUPPORT: "supports the claim", CONTRADICT: "contradicts the claim"}


def read_papers(paths: List[Path]) -> List[Document]:
    """Read text files. Too much text is an error, so nobody thinks a cut-off part was checked."""
    if len(paths) > MAX_PAPERS:
        raise SystemExit(f"at most {MAX_PAPERS} papers, please")
    papers = []
    for path in paths:
        try:
            doc = paper_from_text(str(path), path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise SystemExit(str(e)) from None
        if sum(map(len, doc.sentences)) > MAX_CHARS:
            raise SystemExit(f"{path.name} is longer than {MAX_CHARS} characters. Please cut it, for example to the abstract.")
        papers.append(doc)
    return papers


def load_library(path: Optional[Path], papers: List[Document]) -> Pipeline:
    """Own papers use the big library too, but only to know how rare a word is. Without it they have to do alone."""
    try:
        return Pipeline.load(path)
    except FileNotFoundError as e:
        if papers and path is None:
            return Pipeline(list({d.doc_id: d for d in papers}.values()))      # the same file twice is one paper
        raise SystemExit(str(e)) from None


def show(a: Answer, steps: bool = False) -> str:
    out = [f"Claim:   {a.claim}", f"Result:  {'NOT CHECKED' if a.status == NOT_CHECKED else WORDS[a.label]}"]
    for side in filter(None, (a.source, a.against)):
        out.append(f"Paper:   {side['title']} ({SIDE[side['says']]}, core score {side['score']:.2f})")
        out += [f"  [{s['number']}] {s['text']}" for s in side["sentences"]]
    if a.label in SIDE:
        out.append(f"Model's explanation (not a quote): {a.reason or 'none'}")
    elif a.reason:
        out.append(a.reason)
    if a.missing:
        out.append(f"What would decide it: {a.missing}")
    out += [f"Warning: {g['text']}" for g in a.gates if not g["passed"] and not g["blocks"]]
    if not a.source and a.board:
        out.append("Closest sentences, not evidence:")
        best = sorted(a.board, key=lambda row: -row["score"])[:3]
        out += [f"  - {r['text']} ({r['title']}, sentence {r['number']})" for r in best]
    if steps:
        out.append("Steps:")
        out += [f"  {s['round']} {s['by']:5} {s['did']}: {s['text']} [{s['ms']} ms, {s['tokens']} tokens]" for s in a.steps]
    f = a.funnel
    out.append(f"{f['papers']} papers -> {f['candidates']} candidates -> {f['read']} read -> {f['sentences']} sentences "
               f"-> {f['shown']} on the board -> {f['cited']} cited")
    out.append(f"{a.calls} model calls, {a.tokens} tokens, {a.seconds} s")
    return "\n".join(textwrap.fill(x, 100, subsequent_indent="      ") for x in out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="scicheck", description="Find the sentence that supports or contradicts a claim.")
    ap.add_argument("claim")
    ap.add_argument("--paper", type=Path, action="append", help="text file with your own paper (repeat for more)")
    ap.add_argument("--library", type=Path, help="library file; default is SciFact")
    ap.add_argument("--steps", action="store_true", help="also print every step: who did what, time, tokens")
    ap.add_argument("--json", action="store_true", help="print the full answer as JSON")
    args = ap.parse_args(argv)
    try:
        client = LLMClient(load_settings())
    except ValueError as e:
        raise SystemExit(f"Wrong setting: {e}") from None
    claim, papers = one_line(args.claim), read_papers(args.paper or [])
    library = load_library(args.library, papers)
    if papers:
        answer = check_papers(claim, papers, client, finder=CoreFinder(library))
    else:
        answer = check_claim(claim, library, client)
    print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2) if args.json else show(answer, args.steps))
    return 1 if answer.status == NOT_CHECKED else 0


if __name__ == "__main__":
    raise SystemExit(main())
