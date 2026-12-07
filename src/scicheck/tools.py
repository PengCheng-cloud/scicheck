"""工具层：把现有的检索、规则判定、引用校验包成可被编排器调用的函数。

每个工具都返回 (给 trace 用的可序列化结果, 给流程用的真实对象)。
工具本身是确定性的，不做任何网络请求。
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple, TYPE_CHECKING

from .hybrid import explain_merge
from .judge import decide

if TYPE_CHECKING:  # 只为类型标注，避免运行时循环导入
    from .pipeline import Candidate, Pipeline


def serialize_rows(rows: Sequence["Candidate"]) -> Dict[str, Any]:
    candidates: List[Dict[str, Any]] = []
    for row in rows:
        candidates.append({
            "doc_id": row.doc.doc_id,
            "title": row.doc.title,
            "year": row.doc.year,
            "score": round(row.final_score, 4),
            "route": row.fused.reason,
            "sentences": [
                {
                    "sid": e.sid,
                    "sentence_no": e.sid + 1,
                    "text": e.text,
                    "score": round(e.score, 4),
                    "coverage": round(e.coverage, 4),
                }
                for e in row.evidence
            ],
        })
    return {"candidates": candidates, "merge_note": explain_merge()}


def verdict_payload(verdict) -> Dict[str, Any]:
    return {
        "label": verdict.label,
        "label_zh": verdict.label_zh,
        "confidence": verdict.confidence,
        "reason": verdict.reason,
        "notes": list(verdict.notes),
        "source": verdict.source,
    }


def retrieve(pipeline: "Pipeline", claim: str, top_k: int = 5,
             ) -> Tuple[Dict[str, Any], List["Candidate"]]:
    """两路检索（BM25 + 向量）并选出每篇的证据句。"""
    _, rows = pipeline.retrieve(claim, top_k=top_k)
    return serialize_rows(rows), rows


def rewrite_query(pipeline: "Pipeline", query: str, top_k: int = 5,
                  ) -> Tuple[Dict[str, Any], List["Candidate"]]:
    """用模型改写后的问法重新检索，结果结构和 retrieve 一致。"""
    _, rows = pipeline.retrieve(query, top_k=top_k)
    payload = serialize_rows(rows)
    payload["query"] = query
    return payload, rows


def merge_rows(primary: Sequence["Candidate"],
               extra: Sequence["Candidate"]) -> List["Candidate"]:
    """按 doc_id 去重，同一个文档保留最终分更高的那次检索结果。"""
    best: Dict[str, Any] = {}
    for row in list(primary) + list(extra):
        doc_id = row.doc.doc_id
        if doc_id not in best or row.final_score > best[doc_id].final_score:
            best[doc_id] = row
    return sorted(best.values(), key=lambda c: (-c.final_score, c.doc.doc_id))


def rule_verdict(pipeline: "Pipeline", claim: str, rows: Sequence["Candidate"],
                 ) -> Tuple[Any, Dict[str, Any]]:
    """规则判定：也就是离线时的兜底基线。"""
    if not rows:
        raise ValueError("没有候选段落，无法做规则判定")
    best = rows[0]
    verdict = decide(claim, best.evidence, best.final_score, pipeline.params)
    return verdict, {
        "claim": claim,
        "doc_id": best.doc.doc_id,
        "retrieval_score": round(best.final_score, 4),
        **verdict_payload(verdict),
    }


def validate_citation(rows: Sequence["Candidate"], doc_id: str, sids: Sequence[int],
                      ) -> Dict[str, Any]:
    """引用校验：doc_id 必须在本轮候选里，句子编号必须在证据白名单里。"""
    if not doc_id:
        return {"valid": False, "reason": "模型没有给出 doc_id"}
    if not sids:
        return {"valid": False, "reason": "模型没有给出引用句子编号"}
    target = next((c for c in rows if c.doc.doc_id == doc_id), None)
    if target is None:
        allowed = [c.doc.doc_id for c in rows]
        return {"valid": False, "reason": f"doc_id={doc_id} 不在本轮候选里（可选：{allowed}）"}
    allowed_sids = {e.sid for e in target.evidence}
    bad = [s for s in sids if s not in allowed_sids]
    if bad:
        return {
            "valid": False,
            "reason": f"句子编号 {bad} 不在该文档本轮证据白名单里（可选：{sorted(allowed_sids)}）",
        }
    chosen = [e for e in target.evidence if e.sid in set(sids)]
    return {
        "valid": True,
        "reason": "引用通过本地编号校验",
        "doc_id": doc_id,
        "sentences": [
            {"sid": e.sid, "sentence_no": e.sid + 1, "text": e.text}
            for e in chosen
        ],
    }


# 工具注册表：名字 -> 说明。编排器按名字调用，trace 里也按名字记录。
TOOLS = {
    "retrieve": {"fn": retrieve, "desc": "检索候选论文与证据句"},
    "rewrite_query": {"fn": rewrite_query, "desc": "用改写后的问法重新检索"},
    "rule_verdict": {"fn": rule_verdict, "desc": "规则判定（离线兜底基线）"},
    "validate_citation": {"fn": validate_citation, "desc": "校验 doc_id 与句子编号是否真实存在"},
}
