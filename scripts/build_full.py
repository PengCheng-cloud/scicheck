"""Download SciFact and build the library and the claims.

    data/full/corpus.jsonl         5,183 abstracts, already split into sentences by SciFact
    data/full/train_claims.jsonl   809 claims, used to choose settings
    data/full/dev_claims.jsonl     300 claims, the test set

SciFact (Wadden et al., 2020), https://github.com/allenai/scifact. The checksums make sure
that everybody works with exactly the same files.
"""

import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "full"
URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SHA256 = {
    "corpus.jsonl": "6af5a789908e445d2b3ad36a0c67adcadb2ffd92ff21b3293a0a198930d16f1a",
    "dev_claims.jsonl": "fd2861706c623098500e8b05705a703977b8733cc122ce05b277a191d13161f0",
    "train_claims.jsonl": "0c941181701aff5fcf6854d01cf42e64bbcb4aa5ce89bad77285d9b6f471ac56",
}


def paper(row: dict) -> dict:
    return {"doc_id": str(row["doc_id"]), "title": row["title"],
            "sentences": [s.strip() for s in row["abstract"]], "source": "scifact"}


def claim(row: dict) -> dict:
    """One claim with its label and the annotated sentences per paper (numbered from 0, as in SciFact)."""
    gold, labels = {}, []
    for doc_id, notes in (row.get("evidence") or {}).items():
        gold[str(doc_id)] = sorted({s for n in notes for s in (n.get("sentences") or [])})
        labels += [str(n.get("label", "")).upper() for n in notes]
    first = next(iter(gold), None)
    return {"claim_id": f"sf-{row['id']}", "claim": row["claim"],
            "gold_label": Counter(labels).most_common(1)[0][0] if labels else "NOT_ENOUGH_INFO",
            "gold_doc_id": first, "gold_sentences": gold.get(first, []) if first else [],
            "gold_doc_ids": sorted(gold), "gold_evidence": gold, "group": "scifact"}


def main() -> None:
    print("downloading", URL)
    blob = urllib.request.urlopen(URL, timeout=120).read()
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        def rows(name):
            return [json.loads(x) for x in tar.extractfile(f"data/{name}").read().decode("utf-8").splitlines() if x.strip()]
        files = {"corpus.jsonl": [paper(r) for r in rows("corpus.jsonl")],
                 "dev_claims.jsonl": [claim(r) for r in rows("claims_dev.jsonl")],
                 "train_claims.jsonl": [claim(r) for r in rows("claims_train.jsonl")]}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in content).encode("utf-8")
        if hashlib.sha256(raw).hexdigest() != SHA256[name]:
            sys.exit(f"{name} is not the file the results were made with (checksum differs). Nothing was changed.")
        (OUT / name).write_bytes(raw)
        print(f"{name}: {len(content)} rows")


if __name__ == "__main__":
    main()
