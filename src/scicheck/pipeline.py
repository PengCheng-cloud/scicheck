"""端到端流程：说法 -> 检索段落 -> 定位证据句 -> 判定 -> 输出出处。

这里没有「黑盒」步骤：一个说法进来，你会看到两路检索各自给了谁多少分、
合并后谁排第一、第一名里哪一句被选中、判定用了什么方向信号。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import os

from .bm25 import BM25Index
from .config import PROJECT_ROOT
from .corpus import Document, load_corpus, sentence_table
from . import dense as dense_mod
from .hybrid import (FusedHit, W_BM25, W_BM25_DENSE, W_VECTOR, W_VECTOR_DENSE,
                     explain_merge, fuse)
from .judge import (JudgeParams, LABEL_NEI, LABEL_ZH, LABEL_SUPPORT, Verdict,
                    decide)
from .locate import Evidence, select_evidence
from .llm import is_configured, judge as llm_judge
from .tokenize import tokenize
from .vector import VectorIndex

# 段落检索分和句子分合成最终排序时的权重
W_RETRIEVAL = 0.55
W_EVIDENCE = 0.45


@dataclass
class Candidate:
    doc: Document
    fused: FusedHit
    evidence: List[Evidence]
    final_score: float

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc.doc_id,
            "title": self.doc.title,
            "year": self.doc.year,
            "source": self.doc.source,
            "score": round(self.final_score, 4),
            "bm25": self.fused.bm25_raw,
            "vector": self.fused.vec_raw,
            "route": self.fused.reason,
            "best_sentence": self.evidence[0].text if self.evidence else "",
            "best_sentence_score": self.evidence[0].score if self.evidence else 0.0,
        }


@dataclass
class Answer:
    claim: str
    verdict: Verdict
    doc: Optional[Document]
    evidence: List[Evidence]
    candidates: List[Candidate]
    retrieval_score: float
    mode: str
    mode_note: str = ""
    merge_note: str = ""
    trace: Optional[dict] = None

    def evidence_context(self, radius: int = 1) -> str:
        if not self.doc or not self.evidence:
            return ""
        return self.doc.context(self.evidence[0].sid, radius=radius)

    def to_dict(self) -> dict:
        ev = []
        for e in self.evidence:
            ev.append({
                "sid": e.sid,
                "sentence_no": e.sid + 1,
                "text": e.text,
                "score": e.score,
                "coverage": e.coverage,
                "direction": e.polarity.direction,
                "no_effect": e.polarity.no_effect,
                "context": self.doc.context(e.sid, radius=1) if self.doc else "",
            })
        data = {
            "claim": self.claim,
            "verdict": {
                "label": self.verdict.label,
                "label_zh": self.verdict.label_zh,
                "confidence": self.verdict.confidence,
                "reason": self.verdict.reason,
                "notes": self.verdict.notes,
                "source": self.verdict.source,
            },
            "document": None if not self.doc else {
                "doc_id": self.doc.doc_id,
                "title": self.doc.title,
                "year": self.doc.year,
                "source": self.doc.source,
            },
            "evidence": ev,
            "context": self.evidence_context(),
            "mode": self.mode,
            "mode_note": self.mode_note,
            "merge_note": self.merge_note,
            "candidates": [c.to_dict() for c in self.candidates],
        }
        if self.trace:
            data["trace"] = self.trace
        return data


class Pipeline:
    """端到端流程。

    参数：
        docs          论文库（Document 列表）
        params        判定阈值；不传用默认值
        retriever     第二路检索用什么向量：
                        "dense" 真正的 embedding 模型 + FAISS（需要 sentence-transformers）
                        "hash"  本地哈希词袋向量（零依赖、可离线）
                        "auto"  装了 sentence-transformers 就用 dense，否则 hash
                      不传时读环境变量 SCICHECK_RETRIEVER，默认 auto
        embed_model   dense 模式用的模型名；不传读 SCICHECK_EMBED_MODEL
        dense_encoder 可注入的编码函数（测试用，代替真模型）
        cache_dir     论文库向量的缓存目录
    """

    def __init__(self, docs: Sequence[Document], params: Optional[JudgeParams] = None,
                 retriever: Optional[str] = None, embed_model: Optional[str] = None,
                 dense_encoder=None, cache_dir: Optional[Path] = None):
        if not docs:
            raise ValueError("论文库为空")
        self.docs: List[Document] = list(docs)
        self.params = params or JudgeParams()
        self.doc_tokens = [tokenize(d.title + " " + d.abstract) for d in self.docs]
        self.doc_index = BM25Index(self.doc_tokens)
        self.idf: Dict[str, float] = self.doc_index.idf
        self._doc_pos = {d.doc_id: i for i, d in enumerate(self.docs)}

        mode = (retriever or os.environ.get("SCICHECK_RETRIEVER") or "auto").lower()
        if mode not in ("auto", "dense", "hash"):
            raise ValueError(f"未知的 retriever：{mode}（可选 auto / dense / hash）")
        if mode == "auto":
            mode = "dense" if (dense_encoder is not None or dense_mod.is_available()) else "hash"
        if mode == "dense" and dense_encoder is None and not dense_mod.is_available():
            raise RuntimeError(
                "retriever=dense 需要先安装：pip install sentence-transformers faiss-cpu")
        self.retriever = mode
        self.dense: Optional[dense_mod.DenseIndex] = None
        self._vec_index: Optional[VectorIndex] = None
        if mode == "dense":
            model = (embed_model or os.environ.get("SCICHECK_EMBED_MODEL")
                     or dense_mod.DEFAULT_MODEL)
            self.dense = dense_mod.DenseIndex(
                [d.full_text for d in self.docs], model_name=model,
                cache_dir=cache_dir or dense_mod.default_cache_dir(PROJECT_ROOT),
                encoder=dense_encoder,
            )
            self.w_bm25, self.w_vec = W_BM25_DENSE, W_VECTOR_DENSE
        else:
            self.w_bm25, self.w_vec = W_BM25, W_VECTOR

        self.sent_texts, self.sent_where = sentence_table(self.docs)
        self.sent_tokens = [tokenize(t) for t in self.sent_texts]
        self.sent_index = BM25Index(self.sent_tokens)
        self.doc_sentences: Dict[int, List[int]] = {}
        for i, (di, _) in enumerate(self.sent_where):
            self.doc_sentences.setdefault(di, []).append(i)

    @classmethod
    def load(cls, path: str | Path, params: Optional[JudgeParams] = None,
             **kwargs) -> "Pipeline":
        return cls(load_corpus(path), params=params, **kwargs)

    @property
    def vec_index(self) -> VectorIndex:
        """哈希词袋向量索引。dense 模式下平时用不到，第一次访问时才建。"""
        if self._vec_index is None:
            self._vec_index = VectorIndex(self.doc_tokens, self.idf)
        return self._vec_index

    def vector_search(self, claim: str, q_tokens: Sequence[str],
                      top_k: int = 20) -> List[Tuple[int, float]]:
        """第二路检索：dense 模式查 embedding 索引，否则查哈希向量。"""
        if self.dense is not None:
            return self.dense.search(claim, top_k=top_k)
        return self.vec_index.search(q_tokens, top_k=top_k)

    def retriever_info(self) -> dict:
        if self.dense is not None:
            return {"mode": "dense", "model": self.dense.model_name,
                    "index": self.dense.backend, "dim": self.dense.dim,
                    "w_bm25": self.w_bm25, "w_vector": self.w_vec}
        return {"mode": "hash", "model": None, "index": "numpy", "dim": 1024,
                "w_bm25": self.w_bm25, "w_vector": self.w_vec}

    def doc_by_id(self, doc_id: str) -> Optional[Document]:
        i = self._doc_pos.get(str(doc_id))
        return self.docs[i] if i is not None else None

    def merge_note(self) -> str:
        return explain_merge(self.w_bm25, self.w_vec)

    # ------------------------------------------------------------------
    def retrieve(self, claim: str, top_k: int = 5) -> Tuple[List[FusedHit], List[Candidate]]:
        """返回 (合并后的前 top_k 段落, 这些段落里各自最好的句子)。"""
        q_tokens = tokenize(claim)
        if not q_tokens:
            return [], []
        bm25_hits = self.doc_index.search(q_tokens, top_k=20)
        vec_hits = self.vector_search(claim, q_tokens, top_k=20)
        fused = fuse(bm25_hits, vec_hits, top_k=top_k,
                     w_bm25=self.w_bm25, w_vec=self.w_vec)

        rows: List[Candidate] = []
        for hit in fused:
            evs = select_evidence(
                doc_idx=hit.doc_idx,
                docs=self.docs,
                sent_texts=self.sent_texts,
                sent_where=self.sent_where,
                sent_tokens=self.sent_tokens,
                sent_index=self.sent_index,
                claim_tokens=q_tokens,
                idf=self.idf,
                claim_text=claim,
                default_idf=self.doc_index.oov_idf,
                doc_sentences=self.doc_sentences,
            )
            if not evs:
                continue
            final = W_RETRIEVAL * hit.score + W_EVIDENCE * evs[0].score
            rows.append(Candidate(self.docs[hit.doc_idx], hit, evs, round(final, 6))
                        )
        rows.sort(key=lambda c: (-c.final_score, c.doc.doc_id))
        return fused, rows

    # ------------------------------------------------------------------
    def answer(
        self,
        claim: str,
        top_k: int = 5,
        judge_mode: str = "auto",
        judge_docs: int = 3,
        settings=None,
        trace=None,
    ) -> Answer:
        claim = (claim or "").strip()

        if settings is None:
            try:
                from .config import load_settings

                settings = load_settings()
            except Exception:
                settings = None

        # auto（默认）和 agent：多轮查证，模型每轮自己决定 再检索 / 展开上下文 / 下结论 / 弃权。
        # 同一个模型、同样 300 条，agent 的准确率 0.800，固定流程 0.653，所以默认走 agent。
        if judge_mode in ("auto", "agent") and settings is not None and settings.available:
            from .agent import ResearchAgent

            answer, _ = ResearchAgent(self, settings, trace=trace).run(claim, top_k=top_k)
            return answer

        # llm：固定流程（检索 → 可选改写 → 判断一次），只在明确指定时使用，用来和 agent 对比。
        if judge_mode == "llm" and settings is not None and settings.available:
            from .orchestrator import ClaimOrchestrator

            answer, _ = ClaimOrchestrator(self, settings, trace=trace).run(
                claim, top_k=top_k, judge_mode=judge_mode
            )
            return answer

        fused, rows = self.retrieve(claim, top_k=top_k)
        merge_note = self.merge_note()

        if not rows:
            verdict = Verdict(LABEL_NEI, 0.9, "论文库里没有任何段落能和这个说法匹配上。")
            answer = Answer(claim, verdict, None, [], [], 0.0, "rules",
                            "检索没有返回结果，直接弃权。", merge_note)
            self._trace_rules(trace, claim, top_k, rows, verdict)
            return answer

        best = rows[0]
        verdict = decide(claim, best.evidence, best.final_score, self.params)
        mode = "rules"
        mode_note = "规则判定（可离线运行）"

        if judge_mode in ("auto", "llm"):
            configured = settings.available if settings is not None else is_configured()
            if configured:
                cands = [(c.doc, c.evidence) for c in rows[:judge_docs]]
                result = llm_judge(claim, cands)
                if result:
                    verdict = self._apply_llm(result, rows, verdict)
                    mode = "llm"
                    mode_note = "大模型判定，且引用的句子编号已通过本地校验"
                else:
                    mode = "rules-fallback"
                    mode_note = "大模型调用失败或输出未通过证据校验，已退回规则判定"
            else:
                mode_note = "未检测到 OPENAI_API_KEY，使用规则判定（离线模式）"
                if judge_mode == "llm":
                    mode_note = "指定了 llm 模式，但未配置 OPENAI_API_KEY，已退回规则判定"
        elif judge_mode == "agent":
            mode_note = "指定了 agent 模式，但没有可用的大模型配置，已退回规则判定"

        answer = Answer(
            claim, verdict, best.doc, best.evidence, rows,
            best.final_score, mode, mode_note, merge_note,
        )
        self._trace_rules(trace, claim, top_k, rows, verdict)
        return answer

    def _trace_rules(self, trace, claim: str, top_k: int, rows: Sequence[Candidate],
                     verdict: Verdict) -> None:
        """规则路径的轨迹：记录两个确定性工具，token 用量为 0。"""
        if trace is None:
            return
        from . import tools

        trace.add_step(
            "retrieve",
            "两路检索候选论文与证据句（确定性工具，不交给模型）",
            "retrieve",
            {"claim": claim, "top_k": top_k},
            tools.serialize_rows(rows),
        )
        trace.add_step(
            "rule_verdict",
            "没有可用模型，直接用规则判定（离线兜底基线）",
            "rule_verdict",
            {"claim": claim},
            tools.verdict_payload(verdict),
        )
        trace.set_mode("rules")
        trace.record_usage(client=None)

    # ------------------------------------------------------------------
    def _apply_llm(self, result: dict, rows: Sequence[Candidate], fallback: Verdict) -> Verdict:
        label = result["label"]
        if label == LABEL_NEI:
            return Verdict(LABEL_NEI, 0.7, result.get("reason") or "模型认为证据不足。",
                           ["判定来自大模型"], source="llm")

        doc_id = result["doc_id"]
        sids = set(result["sids"])
        target = next((c for c in rows if c.doc.doc_id == doc_id), None)
        if target is None:
            return fallback
        chosen = [e for e in target.evidence if e.sid in sids]
        if not chosen:
            return fallback
        # 用模型给的判定，但引用的句子必须是本地真实存在的句子
        return Verdict(
            label,
            _confidence(label, chosen[0]),
            result.get("reason") or "大模型判定",
            ["参考句已通过本地编号校验（doc_id + 句子序号）"],
            source="llm",
        )


def _confidence(label: str, ev: Evidence) -> float:
    base = 0.55 + 0.35 * ev.coverage
    return round(min(0.95, base), 2)
