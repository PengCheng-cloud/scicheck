"""向量检索（第二路）。

这里的「向量」不是神经网络嵌入（就是那种下载几百 MB 模型、把句子变成一串数字的
东西），而是在本地即时算出来的「哈希词袋向量」：
  1. 把词的 TF-IDF 权重按哈希值扔进固定长度的数组（1024 维）；
  2. 长度归一化；
  3. 两句的相似度 = 两个向量的点积（余弦相似度）。

为什么还值得留一路：BM25 分数没有上界、长短文档不好直接比；余弦相似度天然落在
0~1，合并时好拼。它还能把词内部的片段（比如 transfection / transfected 的公共部分）
算进相似度，对词形变化更宽容一点。

已知短板：它不懂同义词（「心梗」和「心肌梗死」在它眼里是两回事）。真要做得更好，
把 embed_texts() 换成真正的嵌入模型即可，接口不用动。
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Dict, Iterable, List, Sequence

import numpy as np

DIM = 1024


def _bucket(term: str, dim: int = DIM) -> int:
    # 用 md5 而不是内置 hash()：内置 hash 每次启动进程的随机种子不同，
    # 会导致同一句话两次运行得到不同向量
    h = hashlib.md5(term.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") % dim


def _features(tokens: Iterable[str]) -> Counter:
    """词 + 长英文词的 4 字片段（只在本地算，不额外下载任何东西）。"""
    feats: Counter = Counter()
    for tok in tokens:
        feats[tok] += 1
        if tok.isascii() and len(tok) >= 6:
            for i in range(len(tok) - 3):
                feats["#" + tok[i:i + 4]] += 0.5
    return feats


def embed_tokens(tokens: Sequence[str], idf: Dict[str, float], dim: int = DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    feats = _features(tokens)
    if not feats:
        return vec
    for term, cnt in feats.items():
        weight = (1.0 + math.log(cnt)) * idf.get(term, 1.0)
        vec[_bucket(term, dim)] += weight
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else vec


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b))


class VectorIndex:
    def __init__(self, token_lists: Sequence[Sequence[str]], idf: Dict[str, float]):
        self.vectors = [embed_tokens(list(t), idf) for t in token_lists]
        self.idf = idf

    def embed_query(self, tokens: Sequence[str]) -> np.ndarray:
        return embed_tokens(list(tokens), self.idf)

    def search(self, query_tokens: Sequence[str], top_k: int = 10,
               allowed=None) -> List[tuple]:
        qv = self.embed_query(query_tokens)
        if not qv.any():
            return []
        pool = range(len(self.vectors)) if allowed is None else list(allowed)
        scored = [(i, cosine(qv, self.vectors[i])) for i in pool]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]
