"""证据句定位：从一篇摘要里挑出真正支撑说法的 1~2 句。

为什么不能整段丢给模型：一段摘要十几句，模型看到「相关词很多」就很容易顺口说
「原文支持」，但其实那句关键结论可能压根没出现，甚至是反着说的。句子级定位逼着
系统指到一个具体句子，指不出来就必须弃权。

打分 = 0.5 × 词覆盖度 + 0.5 × 句子级 BM25（按本篇最高分归一化）
  - 词覆盖度：说法里的实词，这句命中了多少（按 IDF 加权，越稀有的词越值钱）
  - 句子级 BM25：这句在「整句」粒度上和说法的匹配程度，压掉长句靠词多刷分
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .bm25 import BM25Index
from .polarity import Polarity, analyze

# 结果句的提示词（更可能是证据）
_RESULT_CUES = (
    "conclusion", "we show", "we found", "we demonstrate", "our results",
    "results suggest", "findings suggest", "in summary", "therefore",
    "结论", "研究表明", "研究发现", "结果显示", "提示", "作者认为",
)
# 背景/方法句的提示词（通常不是证据）
_NON_RESULT_CUES = (
    "objective", "we searched", "data sources", "study selection",
    "background:", "目的", "检索", "方法",
)


@dataclass
class Evidence:
    doc_idx: int
    sid: int
    text: str
    score: float
    coverage: float
    polarity: Polarity
    bm25_score: float = 0.0
    key_coverage: float = 1.0   # 说法里最「稀有」的几个词，这句命中了多少


def coverage_score(claim_tokens: Sequence[str], sent_tokens: Sequence[str],
                   idf: Dict[str, float], default_idf: float = 1.0) -> float:
    """说法里的实词，这句覆盖了多少（IDF 加权）。

    论文库里从没出现过的词按 default_idf（通常取全库最高 IDF）算：
    这种词往往是最具体、最关键的（比如「阿尔茨海默」），漏掉它不能只罚一点点。
    """
    q = set(claim_tokens)
    if not q:
        return 0.0
    total = sum(idf.get(t, default_idf) for t in q)
    sent_set = set(sent_tokens)
    hit = sum(idf.get(t, default_idf) for t in q if t in sent_set)
    return hit / total if total else 0.0


def select_evidence(
    doc_idx: int,
    docs: Sequence,
    sent_texts: Sequence[str],
    sent_where: Sequence[Tuple[int, int]],
    sent_tokens: Sequence[Sequence[str]],
    sent_index: BM25Index,
    claim_tokens: Sequence[str],
    idf: Dict[str, float],
    claim_text: str = "",
    top_n: int = 2,
    second_ratio: float = 0.75,
    w_cov: float = 0.5,
    default_idf: float = 1.0,
    doc_sentences: Optional[Dict[int, List[int]]] = None,
) -> List[Evidence]:
    """在指定文档内部选句；返回按分数从高到低的前 top_n 句。

    doc_sentences：{文档下标: [它的句子在句子表里的下标]}，传了就不用每次扫全表
    （全量库有 4 万多句，扫一遍很慢）。
    """
    if doc_sentences is not None:
        allowed = doc_sentences.get(doc_idx, [])
    else:
        allowed = [i for i, (di, _) in enumerate(sent_where) if di == doc_idx]
    if not allowed:
        return []

    claim_pol = analyze(claim_text) if claim_text else None
    claim_has_direction = bool(
        claim_pol and (claim_pol.direction != "none" or claim_pol.no_effect)
    )

    raw = {i: sent_index.score(claim_tokens, i) for i in allowed}
    best_raw = max(raw.values()) or 1.0
    # 说法里最稀有的 3 个词：通常是主语/关键实体。它们没命中，就不该判有支持。
    key_terms = sorted(set(claim_tokens),
                       key=lambda t: -idf.get(t, default_idf))[:3]
    scored: List[Evidence] = []
    for i in allowed:
        cov = coverage_score(claim_tokens, sent_tokens[i], idf, default_idf)
        s = (1 - w_cov) * (raw[i] / best_raw) + w_cov * cov
        sent_set = set(sent_tokens[i])
        key_cov = (sum(1 for t in key_terms if t in sent_set) / len(key_terms)
                   if key_terms else 1.0)
        pol = analyze(sent_texts[i], focus=claim_tokens)
        low = sent_texts[i].lower()
        # 小先验：结论句更像证据；背景/方法句不像
        if any(c in low for c in _RESULT_CUES):
            s += 0.04
        if any(c in low for c in _NON_RESULT_CUES):
            s -= 0.05
        # 说法有方向时，优先选「也给出了方向」的句子
        if claim_has_direction and (pol.direction != "none" or pol.no_effect):
            s += 0.06
        scored.append(
            Evidence(
                doc_idx=doc_idx,
                sid=sent_where[i][1],
                text=sent_texts[i],
                score=round(s, 6),
                coverage=round(cov, 6),
                polarity=pol,
                bm25_score=round(raw[i], 4),
                key_coverage=round(key_cov, 4),
            )
        )
    scored.sort(key=lambda e: (-e.score, e.sid))
    if not scored:
        return []
    picked = [scored[0]]
    for cand in scored[1:top_n]:
        if cand.score >= second_ratio * scored[0].score and cand.sid != scored[0].sid:
            picked.append(cand)
    return picked


def best_evidence(evs: Sequence[Evidence]) -> Optional[Evidence]:
    return evs[0] if evs else None


class V04Selector:
    """TUNING ONLY: chooses the 1-2 sentences per paper exactly as v0.4 did."""

    def __init__(self, library):
        import math
        from .tokenize import tokenize
        self._tok = tokenize
        self.docs = library.docs
        self.pos = {d.doc_id: i for i, d in enumerate(self.docs)}
        self.texts, self.where, self.by_doc = [], [], {}
        for di, d in enumerate(self.docs):
            for si, s in enumerate(d.sentences):
                self.by_doc.setdefault(di, []).append(len(self.texts))
                self.texts.append(s); self.where.append((di, si))
        self.tokens = [tokenize(s) for s in self.texts]
        self.index = BM25Index(self.tokens)
        self.idf = library.bm25.idf
        self.oov = math.log(1 + (len(self.docs) + 0.5) / 0.5)

    def __call__(self, query, doc):
        di = self.pos[doc.doc_id]
        ev = select_evidence(di, self.docs, self.texts, self.where, self.tokens, self.index,
                             self._tok(query), self.idf, claim_text=query, default_idf=self.oov,
                             doc_sentences=self.by_doc)
        return {e.sid + 1 for e in ev}
