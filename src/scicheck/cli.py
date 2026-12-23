"""Check one claim in the terminal.

    scicheck "ALDH1 expression is associated with better prognosis in breast cancer."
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
from .answer import NOT_CHECKED, NOT_ENOUGH, Answer
from .config import load_settings
from .corpus import Document, paper_from_text
from .llm_client import LLMClient
from .pipeline import Pipeline

WORDS = {"SUPPORT": "SUPPORTED by this sentence", "CONTRADICT": "CONTRADICTED by this sentence",
         NOT_ENOUGH: "NO PROOF FOUND (this does not mean the claim is false)"}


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


def show(a: Answer) -> str:
    out = [f"Claim:   {a.claim}", f"Result:  {'NOT CHECKED' if a.status == NOT_CHECKED else WORDS[a.label]}"]
    if a.source:
        out.append(f"Paper:   {a.source['title']}")
        out += [f"  [{s['number']}] {s['text']}" for s in a.source["sentences"]]
    out.append(f"Model's explanation (not a quote): {a.reason}" if a.status != NOT_CHECKED else a.reason)
    if a.closest:
        out.append("Similar sentences, not evidence:")
        out += [f"  - {c['text']} ({c['title']}, sentence {c['number']})" for c in a.closest]
    out.append(f"Read {len(a.papers_read)} papers, {a.calls} model calls, {a.tokens} tokens, {a.seconds} s")
    return "\n".join(textwrap.fill(x, 100, subsequent_indent="      ") for x in out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="scicheck", description="Check a scientific claim against papers.")
    ap.add_argument("claim")
    ap.add_argument("--paper", type=Path, action="append", help="text file with your own paper (repeat for more)")
    ap.add_argument("--library", type=Path, help="library file; default is SciFact")
    ap.add_argument("--json", action="store_true", help="print the full answer as JSON")
    args = ap.parse_args(argv)
    try:
        client = LLMClient(load_settings())
    except ValueError as e:
        raise SystemExit(f"Wrong setting: {e}") from None
    if args.paper:
        answer = check_papers(args.claim, read_papers(args.paper), client)
    else:
        answer = check_claim(args.claim, Pipeline.load(args.library), client)
    print(json.dumps(answer.to_dict(), ensure_ascii=False, indent=2) if args.json else show(answer))
    return 1 if answer.status == NOT_CHECKED else 0


if __name__ == "__main__":
    raise SystemExit(main())
