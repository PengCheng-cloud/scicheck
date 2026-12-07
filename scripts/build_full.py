"""Build the full SciFact benchmark (open-retrieval setting).

Unlike scripts/build_data.py (a 330-abstract demo subset), this keeps the whole
SciFact corpus so retrieval is evaluated against all 5,183 abstracts:

    data/full/corpus.jsonl        5,183 abstracts
    data/full/dev_claims.jsonl    300 claims  -> held-out test set
    data/full/train_claims.jsonl  809 claims  -> tuning set (never used for reporting)

Usage:
    python scripts/build_full.py            # downloads SciFact if build/data is missing
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ensure_raw(raw: Path) -> None:
    if (raw / "corpus.jsonl").exists():
        return
    print(f"downloading SciFact from {SCIFACT_URL} ...")
    blob = urllib.request.urlopen(SCIFACT_URL, timeout=120).read()
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        tar.extractall(raw.parent, filter="data")


def convert_claim(c: dict) -> dict:
    """SciFact claim -> our format. A claim with no evidence is NOT_ENOUGH_INFO."""
    gold: Dict[str, List[int]] = {}
    labels = []
    for doc_id, anns in (c.get("evidence") or {}).items():
        sents = sorted({s for a in anns for s in (a.get("sentences") or [])})
        gold[str(doc_id)] = sents
        labels.extend(str(a.get("label", "")).upper() for a in anns)
    label = Counter(labels).most_common(1)[0][0] if labels else "NOT_ENOUGH_INFO"
    first = next(iter(gold), None)
    return {
        "claim_id": f"sf-{c['id']}",
        "claim": c["claim"],
        "gold_label": label,
        "gold_doc_id": first,
        "gold_sentences": gold.get(first, []) if first else [],
        "gold_doc_ids": sorted(gold),
        "gold_evidence": gold,
        "group": "scifact",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "build" / "data"))
    ap.add_argument("--out", default=str(ROOT / "data" / "full"))
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    ensure_raw(raw)

    docs = []
    for c in read_jsonl(raw / "corpus.jsonl"):
        sents = [s.strip() for s in c["abstract"]]
        docs.append({
            "doc_id": str(c["doc_id"]),
            "title": c["title"],
            "sentences": sents,   # keep original indices: gold labels point at them
            "source": "scifact",
        })
    dev = [convert_claim(c) for c in read_jsonl(raw / "claims_dev.jsonl")]
    train = [convert_claim(c) for c in read_jsonl(raw / "claims_train.jsonl")]

    write_jsonl(out / "corpus.jsonl", docs)
    write_jsonl(out / "dev_claims.jsonl", dev)
    write_jsonl(out / "train_claims.jsonl", train)
    stats = {
        "documents": len(docs),
        "sentences": sum(len(d["sentences"]) for d in docs),
        "dev_claims": len(dev),
        "dev_by_label": dict(Counter(r["gold_label"] for r in dev)),
        "train_claims": len(train),
        "train_by_label": dict(Counter(r["gold_label"] for r in train)),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
