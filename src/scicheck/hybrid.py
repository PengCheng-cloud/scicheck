"""Merge the word search and the meaning search into one ranking.

BM25 scores have no upper limit, cosine similarity stays below 1, so they
cannot be added directly. Each list is first scaled to 0..1 (its best paper
gets 1, its last paper 0), then added with fixed weights.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

W_BM25, W_VECTOR = 0.3, 0.7        # chosen on training claims, see results/PROTOCOL.md

Hits = Sequence[Tuple[int, float]]


def _scale(hits: Hits) -> Dict[int, float]:
    if not hits:
        return {}
    low, high = min(s for _, s in hits), max(s for _, s in hits)
    if high - low < 1e-9:
        return {i: 1.0 for i, _ in hits}
    return {i: (s - low) / (high - low) for i, s in hits}


def fuse(bm25: Hits, vector: Hits, top_k: int) -> List[Tuple[int, float]]:
    """Both lists are [(paper index, score)]. Returns the merged top_k, best first."""
    a, b = _scale(bm25), _scale(vector)
    merged = [(i, W_BM25 * a.get(i, 0.0) + W_VECTOR * b.get(i, 0.0)) for i in set(a) | set(b)]
    merged.sort(key=lambda x: (-x[1], x[0]))
    return merged[:top_k]
