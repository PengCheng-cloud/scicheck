"""Build a SciCheck corpus from your own papers.

Input: a folder of .txt / .md files (one paper or abstract per file; the first
non-empty line is the title) or a .csv / .jsonl file with `title` and `abstract`
(optional: `doc_id`, `year`, `source`). Output: one JSON object per line in the
format `scicheck.corpus.load_corpus` reads.

    python scripts/build_corpus.py my_papers/ -o my_corpus.jsonl
    python scripts/build_corpus.py abstracts.csv -o my_corpus.jsonl

    docker run -p 8000:8000 -v $PWD/my_corpus.jsonl:/data/corpus.jsonl:ro \
        -e SCICHECK_CORPUS=/data/corpus.jsonl ghcr.io/pengcheng-cloud/scicheck
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, Iterator, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.corpus import split_sentences  # noqa: E402


def _row(doc_id: str, title: str, abstract: str, source: str, year=None) -> Dict[str, object]:
    """One corpus line. Sentences are split once here so sentence numbers stay stable."""
    abstract = " ".join((abstract or "").split())
    return {"doc_id": str(doc_id), "title": (title or "").strip(), "abstract": abstract,
            "sentences": split_sentences(abstract), "source": source,
            "year": str(year) if year else None}


def from_folder(folder: Path) -> Iterator[Dict[str, object]]:
    """Each .txt/.md file is one document: first non-empty line = title, rest = text."""
    for path in sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".txt", ".md")):
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            continue
        title = lines[0].lstrip("# ").strip()
        body = " ".join(lines[1:]) or title
        yield _row(path.stem, title, body, "user")


def from_table(path: Path) -> Iterator[Dict[str, object]]:
    """A .csv or .jsonl file with at least `abstract` (or `text`) per record."""
    if path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as f:
            records: Iterable[dict] = list(csv.DictReader(f))
    else:
        records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    for i, rec in enumerate(records, 1):
        text = rec.get("abstract") or rec.get("text") or ""
        if not text.strip():
            continue
        yield _row(rec.get("doc_id") or rec.get("id") or f"doc{i}", rec.get("title", ""),
                   text, rec.get("source") or "user", rec.get("year"))


def build(src: Path) -> List[Dict[str, object]]:
    rows = list(from_folder(src) if src.is_dir() else from_table(src))
    rows = [r for r in rows if r["sentences"]]
    ids = [r["doc_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate doc_id values: every document needs a unique id")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", type=Path, help="folder of .txt/.md files, or a .csv/.jsonl file")
    ap.add_argument("-o", "--output", type=Path, default=Path("my_corpus.jsonl"))
    args = ap.parse_args()
    if not args.source.exists():
        raise SystemExit(f"not found: {args.source}")
    rows = build(args.source)
    if not rows:
        raise SystemExit("no documents found")
    with open(args.output, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_sent = sum(len(r["sentences"]) for r in rows)
    print(f"wrote {len(rows)} documents / {n_sent} sentences -> {args.output}")


if __name__ == "__main__":
    main()
