"""从 SciFact 原始数据构建本项目的离线论文库与测试集。

用法（先确保 build/data.tar.gz 已经解压到 build/data/）：
    python scripts/build_data.py --raw build/data --out data

做三件事：
  1. 从 claims_train 里抽 60 条做「调阈值用」的调参集；
  2. 从 claims_dev 里抽 45 条做「只跑一次」的测试集；
  3. 把这 105 条说法涉及的原论文，加上一批「容易混淆」的论文（hard negative），
     一起装进 300 篇左右的离线论文库。

为什么要有调参集：如果直接在测试集上调阈值，报出来的准确率是虚高的。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.bm25 import BM25Index  # noqa: E402
from scicheck.tokenize import tokenize  # noqa: E402

# 抽取数量
N_EVAL = {"SUPPORT": 18, "CONTRADICT": 12, "NOT_ENOUGH_INFO": 15}
N_TUNE = {"SUPPORT": 24, "CONTRADICT": 16, "NOT_ENOUGH_INFO": 20}
TARGET_DOCS = 300
HARD_NEG_PER_CLAIM = 1
RANDOM_FILL_SEED = 42


def read_jsonl(path: Path) -> List[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def evidence_of(claim: dict) -> List[Tuple[str, str, List[int]]]:
    """把 SciFact 的 evidence 结构摊平成 [(label, doc_id, sentences)]。"""
    out: List[Tuple[str, str, List[int]]] = []
    for doc_id, anns in (claim.get("evidence") or {}).items():
        for a in anns:
            out.append((str(a.get("label", "")).upper(), str(doc_id), list(a.get("sentences") or [])))
    return out


def pick_labeled(claims: List[dict], label: str, n: int) -> List[dict]:
    picked = []
    for c in claims:
        anns = [a for a in evidence_of(c) if a[0] == label]
        if label in ("SUPPORT", "CONTRADICT"):
            anns = [a for a in anns if a[2]]  # 至少要能指到具体句子
        if not anns:
            continue
        gold = next((a for a in anns if a[2]), anns[0])
        picked.append({
            "claim_id": f"sf-{c['id']}",
            "claim": c["claim"],
            "gold_label": label,
            "gold_doc_id": gold[1],
            "gold_sentences": gold[2],
            "gold_doc_ids": sorted({a[1] for a in anns}),
        })
        if len(picked) >= n * 2:  # 多拿一些，后面再打散截断
            break
    return picked


def pick_nei(claims: List[dict], n: int) -> List[dict]:
    picked = []
    for c in claims:
        if evidence_of(c):
            continue
        picked.append({
            "claim_id": f"sf-{c['id']}",
            "claim": c["claim"],
            "gold_label": "NOT_ENOUGH_INFO",
            "gold_doc_id": None,
            "gold_sentences": [],
            "gold_doc_ids": [],
        })
        if len(picked) >= n * 2:
            break
    return picked


def balanced(claims: List[dict], n_map: Dict[str, int], seed: int) -> List[dict]:
    rng = random.Random(seed)
    rows: List[dict] = []
    for label, n in n_map.items():
        part = pick_labeled(claims, label, n) if label != "NOT_ENOUGH_INFO" else pick_nei(claims, n)
        rng.shuffle(part)
        rows.extend(part[:n])
    # 同一句说法出现两次没有意义
    seen, uniq = set(), []
    for r in rows:
        if r["claim"].lower() in seen:
            continue
        seen.add(r["claim"].lower())
        uniq.append(r)
    return uniq


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "build" / "data"))
    ap.add_argument("--out", default=str(ROOT / "data"))
    args = ap.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    corpus_raw = read_jsonl(raw / "corpus.jsonl")
    train = read_jsonl(raw / "claims_train.jsonl")
    dev = read_jsonl(raw / "claims_dev.jsonl")

    eval_claims = balanced(dev, N_EVAL, seed=2024)
    tune_claims = balanced(train, N_TUNE, seed=7)

    # 全库索引，用来找「相似但不该被引用」的论文（hard negative）
    all_docs = {str(c["doc_id"]): c for c in corpus_raw}
    all_tokens = [tokenize(d["title"] + " " + " ".join(d["abstract"])) for d in corpus_raw]
    index = BM25Index(all_tokens)
    doc_keys = list(all_docs.keys())

    must_have: List[str] = []
    for row in eval_claims + tune_claims:
        for did in row["gold_doc_ids"]:
            if did in all_docs and did not in must_have:
                must_have.append(did)

    negatives: List[str] = []
    for row in eval_claims + tune_claims:
        q = tokenize(row["claim"])
        hits = index.search(q, top_k=12)
        added = 0
        for idx, _ in hits:
            did = doc_keys[idx]
            if did in must_have or did in negatives:
                continue
            negatives.append(did)
            added += 1
            if added >= HARD_NEG_PER_CLAIM:
                break

    rng = random.Random(RANDOM_FILL_SEED)
    need = TARGET_DOCS - len(must_have) - len(negatives)
    if need > 0:
        rest = [d for d in doc_keys if d not in set(must_have) | set(negatives)]
        rng.shuffle(rest)
        negatives.extend(rest[:need])

    chosen = must_have + negatives
    docs_out = []
    for did in chosen:
        c = all_docs[did]
        sents = [s for s in c["abstract"] if s and s.strip()]
        docs_out.append({
            "doc_id": did,
            "title": c["title"],
            "abstract": " ".join(sents),
            "sentences": sents,
            "source": "scifact",
        })

    # 自建中文演示数据（明确标注，避免被当成真实文献）
    zh_corpus = read_jsonl(ROOT / "data" / "raw" / "zh_demo_corpus.jsonl")
    zh_claims = read_jsonl(ROOT / "data" / "raw" / "zh_demo_claims.jsonl")
    docs_out.extend(zh_corpus)
    eval_claims.extend(zh_claims)

    write_jsonl(out / "corpus.jsonl", docs_out)
    write_jsonl(out / "eval_claims.jsonl", eval_claims)
    write_jsonl(out / "tune_claims.jsonl", tune_claims)

    stats = {
        "documents": len(docs_out),
        "sentences": sum(len(d["sentences"]) for d in docs_out),
        "scifact_docs": len(docs_out) - len(zh_corpus),
        "selfbuilt_zh_docs": len(zh_corpus),
        "eval_claims": len(eval_claims),
        "eval_by_label": dict(Counter(r["gold_label"] for r in eval_claims)),
        "tune_claims": len(tune_claims),
        "gold_docs_covered": len(must_have),
    }
    (out / "corpus_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
