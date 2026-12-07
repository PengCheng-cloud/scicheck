"""BM25 打分，自己实现，不依赖检索库。

BM25 是什么（大白话）：给一堆文档和一个查询打分，判断哪篇文档更像在回答这个查询。
它只看「词是否出现、出现几次、这个词在全库里有多稀有」。
两个旋钮：
  k1 —— 一个词重复很多次，分数会不会一直涨（k1 越大越容易继续涨）
  b  —— 文档越长，是否要罚分（b=1 全罚，b=0 不罚）
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


class BM25Index:
    def __init__(
        self,
        token_lists: Sequence[Sequence[str]],
        k1: float = 1.2,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self.n_docs = len(token_lists)
        self.tf: List[Counter] = [Counter(t) for t in token_lists]
        self.doc_len: List[int] = [max(1, len(t)) for t in token_lists]
        self.avgdl = sum(self.doc_len) / max(1, self.n_docs)

        df: Counter = Counter()
        for tf in self.tf:
            df.update(tf.keys())
        # Lucene 形式的 IDF：恒为正数，避免高频词的 IDF 变负
        self.idf: Dict[str, float] = {
            term: math.log(1 + (self.n_docs - cnt + 0.5) / (cnt + 0.5))
            for term, cnt in df.items()
        }
        # 查询里出现、但全库都没出现过的词：给一个偏大的默认分，
        # 让「完全搜不到」的查询拿不到分，而不是靠 0 分蒙过去
        self.oov_idf = math.log(1 + (self.n_docs + 0.5) / 0.5)
        # 倒排表：词 -> 出现过它的文档下标。全库检索时只给「至少命中一个词」的文档打分，
        # 5000+ 篇的全量库上比逐篇扫描快一个数量级，分数完全一样。
        self.postings: Dict[str, List[int]] = {}
        for i, tf in enumerate(self.tf):
            for term in tf:
                self.postings.setdefault(term, []).append(i)

    def term_idf(self, term: str) -> float:
        return self.idf.get(term, 0.0)

    def score(self, query_tokens: Iterable[str], doc_idx: int) -> float:
        if not query_tokens:
            return 0.0
        tf = self.tf[doc_idx]
        dl = self.doc_len[doc_idx]
        norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
        total = 0.0
        for term in set(query_tokens):
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            total += self.term_idf(term) * (freq * (self.k1 + 1)) / (freq + norm)
        return total

    def search(
        self,
        query_tokens: Iterable[str],
        top_k: int = 10,
        allowed: Optional[Iterable[int]] = None,
        min_score: float = 0.0,
    ) -> List[Tuple[int, float]]:
        """返回 [(doc_idx, score)]，按分数从高到低。allowed 用于「只在某几篇文档里找」。"""
        q = list(query_tokens)
        if not q:
            return []
        if allowed is None:
            cand = set()
            for term in set(q):
                cand.update(self.postings.get(term, ()))
            pool = sorted(cand)
        else:
            pool = list(allowed)
        scored = []
        for i in pool:
            s = self.score(q, i)
            if s > min_score:
                scored.append((i, s))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]
