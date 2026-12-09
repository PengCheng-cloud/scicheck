"""评测：跑带标准答案的说法，和「整段当证据」的笨办法对比。

    python -m scicheck.evaluate                      # 小样例库（330 篇 / 57 条）
    python -m scicheck.evaluate --dataset full       # 完整 SciFact（5183 篇 / dev 300 条）
    python -m scicheck.evaluate --dataset full --retriever hash    # 对比：哈希向量
    python -m scicheck.evaluate --dataset full --judge llm --limit 100 --save
                                                     # 大模型判定（要先配 key）
    python -m scicheck.evaluate --tune               # 在调参集上网格搜阈值
    python -m scicheck.evaluate --group zh           # 只看自建中文题
    python -m scicheck.evaluate --save               # 结果写进 results/

指标定义（都在这份代码里算出来，没有一个数字是手填的）：
  Recall@k     标准答案里的那篇论文，有没有出现在前 k 篇候选里
  判定准确率    三分类（支持 / 反驳 / 没提到）猜对的比例
  证据句命中率  选中的句子和标准答案标注的句子有没有重合
                 （只在「选对论文」的题里统计，否则等于把检索的锅算到定位头上）
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .bm25 import BM25Index
from .corpus import Document, load_corpus, sentence_table
from .hybrid import fuse
from .judge import (JudgeParams, LABEL_CONTRADICT, LABEL_NEI, LABEL_SUPPORT,
                    Verdict, decide)
from .locate import Evidence, coverage_score, select_evidence
from .llm import is_configured, verdict_from_abstract
from .polarity import analyze
from .pipeline import W_EVIDENCE, W_RETRIEVAL, Pipeline
from .tokenize import tokenize

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "data" / "corpus.jsonl"
DEFAULT_CLAIMS = ROOT / "data" / "eval_claims.jsonl"
TUNE_CLAIMS = ROOT / "data" / "tune_claims.jsonl"
FULL_DIR = ROOT / "data" / "full"

DATASETS = {
    # 名字: (论文库, 测试集, 调参集)
    "demo": (DEFAULT_CORPUS, DEFAULT_CLAIMS, TUNE_CLAIMS),
    "full": (FULL_DIR / "corpus.jsonl", FULL_DIR / "dev_claims.jsonl",
             FULL_DIR / "train_claims.jsonl"),
}


def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def retrieval_metrics(ans, gold_doc_ids: Sequence[str], k: int) -> Dict[str, float]:
    ids = [c.doc.doc_id for c in ans.candidates[:k]]
    hit = any(g in ids for g in gold_doc_ids) if gold_doc_ids else False
    rank = 0
    for i, did in enumerate(ids, start=1):
        if did in gold_doc_ids:
            rank = i
            break
    return {"hit": 1.0 if hit else 0.0, "mrr": 1.0 / rank if rank else 0.0}


def naive_paragraph(p: Pipeline, claim: str, top_k: int = 5):
    """笨办法：不做句子定位，把第一篇候选的整段摘要当成证据。"""
    fused, rows = p.retrieve(claim, top_k=top_k)
    if not rows:
        return None, 0.0
    cand = rows[0]
    doc_idx = next(i for i, d in enumerate(p.docs) if d.doc_id == cand.doc.doc_id)
    q = tokenize(claim)
    abstract_tokens = tokenize(cand.doc.abstract)
    cov = coverage_score(q, abstract_tokens, p.idf, p.doc_index.oov_idf)
    ev = Evidence(
        doc_idx=doc_idx,
        sid=-1,
        text=cand.doc.abstract,
        score=cand.fused.score,
        coverage=cov,
        polarity=analyze(cand.doc.abstract, focus=q),
    )
    verdict = decide(claim, [ev], cand.final_score, p.params)
    return verdict, cand.doc.doc_id


def bm25_only(p: Pipeline, claim: str, top_k: int = 5):
    """只保留关键词检索这一路，用同样的下游流程。"""
    q = tokenize(claim)
    hits = p.doc_index.search(q, top_k=20)
    vec_dummy = [(i, 0.0) for i, _ in hits[:5]]
    fused = fuse(hits, vec_dummy, top_k=top_k)
    return _judge_fused(p, claim, q, fused)


def vector_only(p: Pipeline, claim: str, top_k: int = 5):
    """只保留向量检索这一路。"""
    q = tokenize(claim)
    hits = p.vector_search(claim, q, top_k=20)
    fused = fuse(hits, [(i, 0.0) for i, _ in hits[:5]], top_k=top_k)
    return _judge_fused(p, claim, q, fused)


def no_polarity(p: Pipeline, claim: str, top_k: int = 5):
    """消融：不做方向/否定判断，词面过了就算支持（相当于最粗糙的做法）。"""
    q = tokenize(claim)
    hits = p.doc_index.search(q, top_k=20)
    vec_hits = p.vector_search(claim, q, top_k=20)
    fused = fuse(hits, vec_hits, top_k=top_k, w_bm25=p.w_bm25, w_vec=p.w_vec)
    rows = _rows(p, q, fused, claim=claim)
    if not rows:
        return None, None
    final, hit, evs = rows[0]
    if evs[0].coverage >= p.params.min_coverage and final >= p.params.min_retrieval:
        return Verdict(LABEL_SUPPORT, 0.5, "词面匹配通过（未做方向判断）"), p.docs[hit.doc_idx].doc_id
    return Verdict(LABEL_NEI, 0.5, "词面覆盖不足"), p.docs[hit.doc_idx].doc_id


def _rows(p: Pipeline, q, fused, claim: str = ""):
    rows = []
    for hit in fused:
        evs = select_evidence(
            hit.doc_idx, p.docs, p.sent_texts, p.sent_where, p.sent_tokens,
            p.sent_index, q, p.idf, claim_text=claim, default_idf=p.doc_index.oov_idf,
            doc_sentences=p.doc_sentences,
        )
        if not evs:
            continue
        final = W_RETRIEVAL * hit.score + W_EVIDENCE * evs[0].score
        rows.append((final, hit, evs))
    rows.sort(key=lambda x: -x[0])
    return rows


def _judge_fused(p: Pipeline, claim: str, q, fused):
    rows = _rows(p, q, fused, claim=claim)
    if not rows:
        return None, None
    final, hit, evs = rows[0]
    return decide(claim, evs, final, p.params), p.docs[hit.doc_idx].doc_id


def _rank_metrics(runs: Sequence[Sequence[str]], golds: Sequence[Sequence[str]]) -> Dict[str, float]:
    """runs[i] 是第 i 条说法检索出的 doc_id 排名；golds[i] 是它的标准论文。"""
    n = len(runs) or 1
    out: Dict[str, float] = {}
    for k in (1, 3, 5):
        out[f"recall@{k}"] = round(sum(1 for r, g in zip(runs, golds)
                                       if any(d in g for d in r[:k])) / n, 3)
    mrr = 0.0
    for r, g in zip(runs, golds):
        for rank, d in enumerate(r[:10], start=1):
            if d in g:
                mrr += 1.0 / rank
                break
    out["mrr@10"] = round(mrr / n, 3)
    return out


def retrieval_report(p: Pipeline, claims: List[dict]) -> Dict[str, Dict[str, float]]:
    """只看「找论文」这一步：BM25 / 向量 / 两路融合 各自的 Recall@k 和 MRR。

    只统计有标准论文的说法（没提到类的说法没有标准论文，算不了召回）。
    """
    rows = [c for c in claims if c.get("gold_doc_ids")]
    golds = [c["gold_doc_ids"] for c in rows]
    ids = [d.doc_id for d in p.docs]
    bm25_runs, vec_runs, fused_runs = [], [], []
    for c in rows:
        q = tokenize(c["claim"])
        b = p.doc_index.search(q, top_k=20)
        v = p.vector_search(c["claim"], q, top_k=20)
        f = fuse(b, v, top_k=10, w_bm25=p.w_bm25, w_vec=p.w_vec)
        bm25_runs.append([ids[i] for i, _ in b[:10]])
        vec_runs.append([ids[i] for i, _ in v[:10]])
        fused_runs.append([ids[h.doc_idx] for h in f])
    vec_name = "dense" if p.dense is not None else "hash_vector"
    return {
        "n": len(rows),
        "bm25": _rank_metrics(bm25_runs, golds),
        vec_name: _rank_metrics(vec_runs, golds),
        "hybrid": _rank_metrics(fused_runs, golds),
    }


def confusion(rows: Sequence[tuple]) -> Dict[str, Dict[str, int]]:
    table: Dict[str, Dict[str, int]] = {}
    for gold, pred in rows:
        table.setdefault(gold, {}).setdefault(pred, 0)
        table[gold][pred] += 1
    return table


def prf(rows: Sequence[tuple], label: str) -> Dict[str, float]:
    tp = sum(1 for g, p_ in rows if g == label and p_ == label)
    fp = sum(1 for g, p_ in rows if g != label and p_ == label)
    fn = sum(1 for g, p_ in rows if g == label and p_ != label)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}


def _commit_stats(rows) -> dict:
    """系统「敢下结论」（判支持/反驳）的那些题里，判对了多少。"""
    committed = [(g, p_) for g, p_ in rows if p_ != LABEL_NEI]
    right = sum(1 for g, p_ in committed if g == p_)
    return {"committed": len(committed), "correct": right,
            "precision": round(right / len(committed), 3) if committed else None}


def _answer_all(p: Pipeline, claims: List[dict], k: int, judge_mode: str,
                settings, workers: int):
    """对每条说法跑一遍完整流程，返回 [(Answer, Trace)]，顺序和 claims 一致。

    规则模式串行就够快；大模型模式主要在等网络，用线程池并发。
    """
    from .trace import Trace

    def one(row: dict):
        trace = Trace(project="scicheck", mode=judge_mode)
        ans = p.answer(row["claim"], top_k=k, judge_mode=judge_mode,
                       settings=settings, trace=trace)
        return ans, trace

    if judge_mode == "rules" or workers <= 1:
        return [one(r) for r in claims]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, claims))


def evaluate(p: Pipeline, claims: List[dict], k: int = 5, want_llm_baseline: bool = False,
             judge_mode: str = "rules", settings=None, workers: int = 4) -> dict:
    """跑评测。

    参数：
        p            建好索引的 Pipeline
        claims       带标准答案的说法列表
        k            保留前几篇候选
        judge_mode   "rules" 规则判定；"llm" 大模型判定（需要 settings 里有 key）
        settings     大模型配置（config.load_settings() 的结果）
        workers      大模型模式的并发数
    """
    if judge_mode == "rules":
        from .config import Settings

        settings = Settings(api_key="")   # 强制离线：就算环境里有 key 也不调模型
    answers = _answer_all(p, claims, k, judge_mode, settings, workers)
    modes: Counter = Counter()
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    preds, golds, groups = [], [], []
    ret_hits, mrr = [], []
    ev_correct, ev_considered = [], []
    naive_preds, bm25_preds = [], []
    vec_preds, nopol_preds = [], []
    abstain_on_nei, abstain_on_pos = [], []
    llm_preds, llm_skipped = [], 0
    details = []
    rounds, cite_checks, cite_ok = [], 0, 0
    actions: Counter = Counter()

    for row, (ans, trace) in zip(claims, answers):
        claim = row["claim"]
        modes[ans.mode] += 1
        for key in usage:
            usage[key] += int(trace.usage.get(key, 0))
        pred = ans.verdict.label
        gold = row["gold_label"]
        decided = [s for s in trace.steps if s.get("stage") == "decide"]
        if decided:
            rounds.append(len(decided))
        for s in trace.steps:
            if s.get("stage") in ("search", "expand") and s.get("ok", True):
                actions[s["stage"]] += 1
            if s.get("stage") == "validate_citation":
                cite_checks += 1
                cite_ok += 1 if s.get("ok", True) else 0
        preds.append(pred)
        golds.append(gold)
        groups.append(row.get("group", "scifact"))

        gold_docs = row.get("gold_doc_ids") or []
        rm = retrieval_metrics(ans, gold_docs, k)
        if gold_docs:
            ret_hits.append(rm["hit"])
            mrr.append(rm["mrr"])

        # 证据句命中（只在选对论文时统计）
        sel_doc = ans.doc.doc_id if ans.doc else None
        gold_ev = row.get("gold_evidence")
        if gold_ev and sel_doc in gold_ev:      # 完整库：每篇标准论文各有自己的证据句
            gold_sents = set(gold_ev[sel_doc])
        else:
            gold_sents = set(row.get("gold_sentences") or [])
        if gold_docs and sel_doc in gold_docs and gold_sents:
            picked = {e.sid for e in ans.evidence}
            ev_correct.append(1.0 if picked & gold_sents else 0.0)
            ev_considered.append(1.0)

        if gold == LABEL_NEI:
            abstain_on_nei.append(1.0 if pred == LABEL_NEI else 0.0)
        else:
            abstain_on_pos.append(1.0 if pred == LABEL_NEI else 0.0)

        nv, ndoc = naive_paragraph(p, claim, top_k=k)
        naive_preds.append(nv.label if nv else LABEL_NEI)
        bv, _ = bm25_only(p, claim, top_k=k)
        bm25_preds.append(bv.label if bv else LABEL_NEI)
        vv, _ = vector_only(p, claim, top_k=k)
        vec_preds.append(vv.label if vv else LABEL_NEI)
        npv, _ = no_polarity(p, claim, top_k=k)
        nopol_preds.append(npv.label if npv else LABEL_NEI)

        llm_label = None
        if want_llm_baseline:
            if is_configured() and ans.doc is not None:
                llm_label = verdict_from_abstract(claim, ans.doc)
            if llm_label is None:
                llm_skipped += 1
            else:
                llm_preds.append(llm_label)

        details.append({
            "claim_id": row.get("claim_id", ""),
            "claim": claim,
            "group": row.get("group", "scifact"),
            "gold": gold,
            "pred": pred,
            "confidence": ans.verdict.confidence,
            "mode": ans.mode,
            "doc_id": sel_doc,
            "gold_doc_ids": gold_docs,
            "sentences": [e.sid for e in ans.evidence],
            "gold_sentences": sorted(gold_sents),
        })

    gold_rows = list(zip(golds, preds))
    n = len(gold_rows)
    acc = sum(1 for g, p_ in gold_rows if g == p_) / n if n else 0.0
    naive_acc = sum(1 for g, p_ in zip(golds, naive_preds) if g == p_) / n if n else 0.0
    bm25_acc = sum(1 for g, p_ in zip(golds, bm25_preds) if g == p_) / n if n else 0.0
    vec_acc = sum(1 for g, p_ in zip(golds, vec_preds) if g == p_) / n if n else 0.0
    nopol_acc = sum(1 for g, p_ in zip(golds, nopol_preds) if g == p_) / n if n else 0.0

    result = {
        "claims": n,
        "by_group": dict(Counter(groups)),
        "by_label": dict(Counter(golds)),
        "retrieval": {
            "n": len(ret_hits),
            f"recall@{k}": round(sum(ret_hits) / len(ret_hits), 3) if ret_hits else None,
            f"mrr@{k}": round(sum(mrr) / len(mrr), 3) if mrr else None,
        },
        "verdict": {
            "accuracy": round(acc, 3),
            "confusion": confusion(gold_rows),
            "per_class": {lab: {kk: round(vv, 3) if isinstance(vv, float) else vv
                                for kk, vv in prf(gold_rows, lab).items()}
                          for lab in (LABEL_SUPPORT, LABEL_CONTRADICT, LABEL_NEI)},
            "macro_f1": round(sum(prf(gold_rows, lab)["f1"]
                                  for lab in (LABEL_SUPPORT, LABEL_CONTRADICT, LABEL_NEI)) / 3, 3),
        },
        "evidence_sentence": {
            "n": len(ev_correct),
            "hit_rate": round(sum(ev_correct) / len(ev_correct), 3) if ev_correct else None,
        },
        "abstain": {
            "nei_abstain_rate": round(sum(abstain_on_nei) / len(abstain_on_nei), 3) if abstain_on_nei else None,
            "wrong_abstain_rate_on_labeled": round(sum(abstain_on_pos) / len(abstain_on_pos), 3) if abstain_on_pos else None,
            "nei_total": len(abstain_on_nei),
        },
        "baselines": {
            "naive_whole_abstract_accuracy": round(naive_acc, 3),
            "bm25_only_accuracy": round(bm25_acc, 3),
            "vector_only_accuracy": round(vec_acc, 3),
            "no_polarity_accuracy": round(nopol_acc, 3),
            "llm_whole_abstract": (
                {
                    "n": len(llm_preds),
                    "accuracy": round(sum(1 for g, p_ in zip(golds, llm_preds) if g == p_) / len(llm_preds), 3),
                    "skipped_no_key_or_failed": llm_skipped,
                } if want_llm_baseline else "未运行（未要求）"
            ),
        },
        "judge": {"requested": judge_mode, "modes": dict(modes), "usage": usage},
        "commit": _commit_stats(gold_rows),
        "agent": ({
            "avg_rounds": round(sum(rounds) / len(rounds), 2) if rounds else None,
            "extra_searches": actions.get("search", 0),
            "context_expansions": actions.get("expand", 0),
            "citation_checks": cite_checks,
            "citation_pass_rate": round(cite_ok / cite_checks, 3) if cite_checks else None,
            "tokens_per_claim": round(usage["total_tokens"] / n) if n else None,
        } if judge_mode == "agent" else None),
        "details": details,
    }
    return result


def print_report(res: dict) -> None:
    print(f"\n评测说法数：{res['claims']}  分组：{res['by_group']}  标签：{res['by_label']}")
    r = res["retrieval"]
    print(f"检索：Recall@k = {r['recall@5']}（{r['n']} 条有标准论文的题）  MRR@5 = {r['mrr@5']}")
    v = res["verdict"]
    print(f"判定三分类准确率 = {v['accuracy']}   macro-F1 = {v['macro_f1']}")
    print("混淆矩阵（行=标准答案，列=系统判定）：")
    labels = [LABEL_SUPPORT, LABEL_CONTRADICT, LABEL_NEI]
    head = "            " + "".join(f"{x:>18}" for x in labels)
    print(head)
    for lab in labels:
        row = v["confusion"].get(lab, {})
        print(f"{lab:<12}" + "".join(f"{row.get(c, 0):>18}" for c in labels))
    for lab in labels:
        pc = v["per_class"][lab]
        print(f"  {lab:<14} P={pc['precision']:.3f} R={pc['recall']:.3f} F1={pc['f1']:.3f} (n={pc['support']})")
    e = res["evidence_sentence"]
    print(f"证据句命中率 = {e['hit_rate']}（{e['n']} 条「论文选对了」的题）")
    a = res["abstain"]
    print(f"弃权：没提到题上正确弃权 {a['nei_abstain_rate']}；有答案题上误弃权 {a['wrong_abstain_rate_on_labeled']}")
    b = res["baselines"]
    print(f"对比：整段当证据 = {b['naive_whole_abstract_accuracy']}；"
          f"只用 BM25 = {b['bm25_only_accuracy']}；只用向量 = {b['vector_only_accuracy']}；"
          f"不做方向判断 = {b['no_polarity_accuracy']}；本系统 = {v['accuracy']}")
    print(f"大模型整段基线：{b['llm_whole_abstract']}")
    j = res.get("judge") or {}
    c = res.get("commit")
    if c:
        print(f"下结论的题：{c['committed']} 条，其中判对 {c['correct']} 条（{c['precision']}）")
    ag = res.get("agent")
    if ag:
        print(f"多轮 Agent：平均 {ag['avg_rounds']} 轮；追加检索 {ag['extra_searches']} 次；"
              f"展开上下文 {ag['context_expansions']} 次；引用校验通过率 {ag['citation_pass_rate']}；"
              f"每条约 {ag['tokens_per_claim']} tokens")
    if j.get("requested") in ("llm", "agent"):
        print(f"大模型判定：各条实际走的模式 {j['modes']}（llm-degraded = 模型没走通、退回规则）；"
              f"调用 {j['usage']['calls']} 次，共 {j['usage']['total_tokens']} tokens")
    rr = res.get("retrieval_routes")
    if rr:
        print(f"检索分路对比（{rr['n']} 条有标准论文的题）：")
        for name, m in rr.items():
            if name == "n":
                continue
            print(f"  {name:<12} " + "  ".join(f"{kk}={vv:.3f}" for kk, vv in m.items()))


def tune(p: Pipeline, claims: List[dict]) -> dict:
    """在调参集上网格搜阈值；只用于定参数，不在测试集上做。

    目标用 macro-F1，不用总体准确率：总体准确率会把「全部不弃权」的配置选出来，
    那样三分类里「没提到」这一类永远是 0 分，弃权能力等于没有。
    """
    # 检索和阈值无关，先算一次，后面只重跑判定，速度快 10 倍以上
    pre = []
    for c in claims:
        _, rows = p.retrieve(c["claim"], top_k=5)
        pre.append((c["gold_label"], c["claim"], rows))

    lab = [LABEL_SUPPORT, LABEL_CONTRADICT, LABEL_NEI]
    best = (-1.0, None, 0.0)
    for cov in (0.24, 0.32, 0.40, 0.48, 0.56):
        for ret in (0.05, 0.18, 0.30):
            for evs in (0.15, 0.28, 0.40):
                for weak in (0.52, 0.62, 0.75, 1.01):
                    for nodir in (0.34, 0.50, 0.66):
                        for key in (0.00, 0.34, 0.67, 1.00):
                            params = JudgeParams(
                                min_coverage=cov, min_retrieval=ret,
                                min_evidence_score=evs,
                                weak_support_coverage=weak,
                                min_coverage_nodir=nodir,
                                min_key_coverage=key,
                            )
                            preds = []
                            for gold, claim, rows in pre:
                                if rows:
                                    preds.append(decide(claim, rows[0].evidence,
                                                        rows[0].final_score, params).label)
                                else:
                                    preds.append(LABEL_NEI)
                            golds = [g for g, _, _ in pre]
                            f1 = sum(prf(list(zip(golds, preds)), x)["f1"] for x in lab) / 3
                            acc = sum(1 for g, pr in zip(golds, preds) if g == pr) / len(pre)
                            if f1 > best[0]:
                                best = (f1, (cov, ret, evs, weak, nodir, key), acc)
    cov, ret, evs, weak, nodir, key = best[1]
    print(f"调参集最优 macro-F1 {best[0]:.3f}（总体准确率 {best[2]:.3f}）"
          f"  参数：min_coverage={cov} min_retrieval={ret} min_evidence_score={evs} "
          f"weak_support_coverage={weak} min_coverage_nodir={nodir} min_key_coverage={key}")
    return {"macro_f1": best[0], "accuracy": best[2], "min_coverage": cov,
            "min_retrieval": ret, "min_evidence_score": evs,
            "weak_support_coverage": weak, "min_coverage_nodir": nodir,
            "min_key_coverage": key}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="demo",
                    help="demo：330 篇小样例库；full：完整 SciFact（先跑 scripts/build_full.py）")
    ap.add_argument("--corpus", default=None, help="自定义论文库路径（覆盖 --dataset）")
    ap.add_argument("--claims", default=None, help="自定义测试集路径（覆盖 --dataset）")
    ap.add_argument("--retriever", choices=["auto", "dense", "hash"], default=None,
                    help="第二路检索：dense=embedding 模型，hash=哈希词袋")
    ap.add_argument("--embed-model", default=None, help="dense 模式的模型名")
    ap.add_argument("--judge", choices=["rules", "llm", "agent"], default="rules",
                    help="rules=规则判定（离线）；llm=固定流程的大模型判定；"
                         "agent=多轮查证 Agent（后两个要先配 key）")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条（省钱/省时间）")
    ap.add_argument("--workers", type=int, default=4, help="大模型模式的并发数")
    ap.add_argument("--group", default=None, help="只评某个分组：scifact 或 zh")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--llm-baseline", action="store_true", help="有 API key 时额外跑整段丢模型的基线")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    d_corpus, d_claims, d_tune = DATASETS[args.dataset]
    corpus = Path(args.corpus) if args.corpus else d_corpus
    claims_path = Path(args.claims) if args.claims else d_claims
    if not corpus.exists():
        print(f"找不到论文库：{corpus}")
        if args.dataset == "full":
            print("先运行：python scripts/build_full.py（会自动下载 SciFact）")
        return 2

    p = Pipeline.load(corpus, retriever=args.retriever, embed_model=args.embed_model)
    info = p.retriever_info()
    print(f"论文库：{len(p.docs)} 篇 / {len(p.sent_texts)} 句   "
          f"第二路检索：{info['mode']}" + (f"（{info['model']}，{info['index']}）" if info["model"] else ""))
    if args.tune:
        res = tune(p, read_jsonl(d_tune))
        print(json.dumps(res, ensure_ascii=False))
        return 0

    claims = read_jsonl(claims_path)
    if args.group:
        claims = [c for c in claims if c.get("group", "scifact") == args.group]
    if args.limit:
        # 每隔几条取一条，而不是取前 N 条：测试集按 id 排序，前 N 条会偏向某些主题
        step = max(1, len(claims) // args.limit)
        claims = claims[::step][:args.limit]

    settings = None
    if args.judge in ("llm", "agent"):
        from .config import load_settings

        settings = load_settings()
        if not settings.available:
            print(f"指定了 --judge {args.judge}，但没有配置 API key。先执行：")
            print("  export SCICHECK_PROVIDER=deepseek")
            print("  export SCICHECK_API_KEY=你的key")
            return 2
        print(f"大模型：{settings.provider}/{settings.model}   并发：{args.workers}")
        # 先打一枪：接口不通就立刻停，别让 300 条全部悄悄退回规则判定
        from .llm_client import LLMClient, LLMError, parse_json
        try:
            probe = LLMClient(settings).chat(
                [{"role": "system", "content": "只输出 JSON。"},
                 {"role": "user", "content": '请原样输出：{"ok": true}'}], json_mode=True)
            parse_json(probe.text)
            print(f"接口自检通过（{probe.total_tokens} tokens）")
        except LLMError as exc:
            print(f"接口自检失败，评测没有开始：{exc}")
            print(f"  base_url = {settings.base_url}   model = {settings.model}")
            return 2

    res = evaluate(p, claims, k=args.k, want_llm_baseline=args.llm_baseline,
                   judge_mode=args.judge, settings=settings, workers=args.workers)
    res["retrieval_routes"] = retrieval_report(p, claims)
    res["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    res["params"] = vars(p.params)
    res["dataset"] = args.dataset
    res["retriever"] = info
    res["mode"] = ("rules（离线）" if args.judge == "rules"
                   else f"{args.judge}（{settings.provider}/{settings.model}）")
    print_report(res)

    if args.save:
        out = ROOT / "results"
        out.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        tag = "_".join([args.dataset, args.group or "all", info["mode"], args.judge])
        path = out / f"eval_{tag}_{stamp}.json"
        path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已保存：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
