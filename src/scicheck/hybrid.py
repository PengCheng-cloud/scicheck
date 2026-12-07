"""两路检索结果的合并。

BM25 给的是没有上界的分数（可以是 3 分，也可以是 30 分），余弦相似度天然落在 0~1，
两者的分数不能直接相加。做法是：
  1. 先各自做 min-max 归一化（把每个分数压到 0~1）；
  2. 加权相加（BM25 权重大一些，见下面的默认值）；
  3. 两路都排进前 10 的文档再加一点分（两路都说是它，可信度更高）。

为什么 BM25 权重更大：这个任务里「说法和原文用的是不是同一批词」是最强的信号，
词面匹配没命中时，向量那一路的候选大多是「看着像但说的不是一回事」。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

W_BM25 = 0.65
W_VECTOR = 0.35
# 第二路换成真正的 embedding 模型后的权重（在 SciFact train 上选的，见 README）
W_BM25_DENSE = 0.3
W_VECTOR_DENSE = 0.7
BOTH_BONUS = 0.08
BOTH_TOP = 10


@dataclass
class FusedHit:
    doc_idx: int
    score: float
    bm25_raw: float
    vec_raw: float
    bm25_norm: float
    vec_norm: float
    in_bm25: bool
    in_vector: bool

    @property
    def reason(self) -> str:
        if self.in_bm25 and self.in_vector:
            return "两路都命中"
        return "仅 BM25 命中" if self.in_bm25 else "仅向量命中"


def _minmax(hits: Sequence[Tuple[int, float]], pool_idx: List[int]) -> Dict[int, float]:
    if not hits:
        return {}
    lo = min(s for _, s in hits)
    hi = max(s for _, s in hits)
    if hi - lo < 1e-9:
        return {i: 1.0 if s > 0 else 0.0 for i, s in hits}
    return {i: (s - lo) / (hi - lo) for i, s in hits}


def fuse(
    bm25_hits: Sequence[Tuple[int, float]],
    vec_hits: Sequence[Tuple[int, float]],
    top_k: int = 5,
    w_bm25: float = W_BM25,
    w_vec: float = W_VECTOR,
    bonus: float = BOTH_BONUS,
) -> List[FusedHit]:
    """bm25_hits / vec_hits 都是 [(doc_idx, 原始分)]，顺序不重要。"""
    b_map = dict(bm25_hits)
    v_map = dict(vec_hits)

    b_norm = _minmax(bm25_hits, list(b_map))
    v_norm = _minmax(vec_hits, list(v_map))

    b_top = {i for i, _ in list(bm25_hits)[:BOTH_TOP]}
    v_top = {i for i, _ in list(vec_hits)[:BOTH_TOP]}

    fused: List[FusedHit] = []
    for idx in set(b_map) | set(v_map):
        score = w_bm25 * b_norm.get(idx, 0.0) + w_vec * v_norm.get(idx, 0.0)
        if idx in b_top and idx in v_top:
            score += bonus
        fused.append(
            FusedHit(
                doc_idx=idx,
                score=round(score, 6),
                bm25_raw=round(b_map.get(idx, 0.0), 4),
                vec_raw=round(v_map.get(idx, 0.0), 4),
                bm25_norm=round(b_norm.get(idx, 0.0), 4),
                vec_norm=round(v_norm.get(idx, 0.0), 4),
                in_bm25=idx in b_map,
                in_vector=idx in v_map,
            )
        )
    fused.sort(key=lambda h: (-h.score, h.doc_idx))
    return fused[:top_k]


def explain_merge(w_bm25: float = W_BM25, w_vec: float = W_VECTOR, bonus: float = BOTH_BONUS) -> str:
    return (
        f"合并方式：两路各取前 20 篇 → 各自 min-max 归一化到 0~1 → "
        f"加权求和（BM25 {w_bm25:.2f} + 向量 {w_vec:.2f}）→ "
        f"两路都进前 {BOTH_TOP} 名再加 {bonus:.2f} 分。"
    )
