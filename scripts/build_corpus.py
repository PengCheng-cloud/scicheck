"""Build your own library from a folder of text files.

    python scripts/build_corpus.py my_papers/ -o my_library.jsonl
    .venv/bin/scicheck "a claim" --library my_library.jsonl

One .txt or .md file per paper: first line = title, then the abstract or text.
To add papers later, put more files into the folder and run this again.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.agent import MAX_CHARS  # noqa: E402
from scicheck.corpus import paper_from_text  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Build your own library from a folder of text files.")
    ap.add_argument("folder", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=Path("my_library.jsonl"))
    args = ap.parse_args()
    files = sorted(p for p in args.folder.rglob("*") if p.suffix.lower() in (".txt", ".md"))
    try:
        papers = [paper_from_text(str(p.relative_to(args.folder)), p.read_text(encoding="utf-8")) for p in files]
    except ValueError as e:
        sys.exit(str(e))                             # an empty file, or not UTF-8 text
    if not papers:
        sys.exit(f"no .txt or .md files in {args.folder}")
    with open(args.output, "w", encoding="utf-8") as f:
        for d in papers:
            f.write(json.dumps({"doc_id": d.doc_id, "title": d.title, "sentences": d.sentences, "source": d.source},
                               ensure_ascii=False) + "\n")
    print(f"{len(papers)} papers, {sum(len(d.sentences) for d in papers)} sentences -> {args.output}")
    long = [d.doc_id for d in papers if sum(map(len, d.sentences)) > MAX_CHARS]
    if long:
        print(f"At most the first {MAX_CHARS} characters of these papers are shown to the model: {', '.join(long)}")


if __name__ == "__main__":
    main()
