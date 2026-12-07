"""判定：支持 / 反驳 / 论文里没提到（弃权）。

判定只用两类信号，全部可以从原文里指出来：
  1. 说法里的实词，证据句覆盖了多少（覆盖不到就是「没提到」）；
  2. 方向是否一致（升高 / 降低 / 没差别）。

没有模型也能跑。接上大模型时，模型只负责在这个规则框架内给出判断，
它说的每一句都必须能在我们检索到的句子里找到编号，否则视为无效、退回规则判定。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from .locate import Evidence
from .polarity import analyze, has_cause_intent, is_cause_word
from .tokenize import normalize_numbers

LABEL_SUPPORT = "SUPPORT"
LABEL_CONTRADICT = "CONTRADICT"
LABEL_NEI = "NOT_ENOUGH_INFO"

LABEL_ZH = {
    LABEL_SUPPORT: "有支持",
    LABEL_CONTRADICT: "有反驳",
    LABEL_NEI: "论文里没提到",
}


@dataclass
class JudgeParams:
    # 下面四个数是在 data/tune_claims.jsonl（claims_train 抽样 30 条）上网格搜出来的，
    # 测试集（claims_dev 45 条 + 自建中文 12 条）一次都没参与调参
    min_coverage: float = 0.24       # 证据句至少覆盖说法里多少实词
    min_retrieval: float = 0.05      # 段落检索的综合分下限
    min_evidence_score: float = 0.15 # 句子得分下限
    strict_numbers: bool = True      # 说法带数字、原文对不上时直接弃权
    weak_support_coverage: float = 0.52  # 原文只有定性表述时，允许判支持的最低覆盖度
    min_coverage_nodir: float = 0.34     # 说法和原文都没有方向词时，至少要覆盖多少才敢判支持
    min_key_coverage: float = 0.0        # 「最稀有 3 个词必须命中」试过，调参时反而掉分，默认关掉


@dataclass
class Verdict:
    label: str
    confidence: float
    reason: str
    notes: List[str] = field(default_factory=list)
    source: str = "rules"          # "rules" 或 "llm"

    @property
    def label_zh(self) -> str:
        return LABEL_ZH.get(self.label, self.label)


def _clip(x: float, lo: float = 0.0, hi: float = 0.99) -> float:
    return round(max(lo, min(hi, x)), 2)


def decide(
    claim: str,
    evidences: Sequence[Evidence],
    retrieval_score: float,
    params: Optional[JudgeParams] = None,
) -> Verdict:
    params = params or JudgeParams()

    if not evidences:
        return Verdict(LABEL_NEI, 0.9, "没有检索到相关段落。")

    best = evidences[0]
    if retrieval_score < params.min_retrieval:
        return Verdict(
            LABEL_NEI,
            _clip(1 - retrieval_score),
            f"最相关的段落综合分只有 {retrieval_score:.2f}，低于阈值 {params.min_retrieval}。",
        )
    if best.coverage < params.min_coverage:
        return Verdict(
            LABEL_NEI,
            _clip(1 - best.coverage),
            f"最贴近的一句只覆盖了说法里 {best.coverage:.0%} 的实词（门槛 {params.min_coverage:.0%}）。",
        )
    if best.score < params.min_evidence_score:
        return Verdict(
            LABEL_NEI,
            _clip(1 - best.score),
            f"句子匹配度 {best.score:.2f} 低于阈值 {params.min_evidence_score}。",
        )
    if best.key_coverage < params.min_key_coverage:
        return Verdict(
            LABEL_NEI,
            _clip(1 - best.key_coverage + 0.2),
            f"说法里最关键的 3 个词，证据句只命中了 {best.key_coverage:.0%}，不能确认说的是同一件事。",
        )

    claim_pol = analyze(claim)
    ev_pol = best.polarity
    notes: List[str] = []

    # 数字核对：说法里的数字在证据句里一个都找不到，就不下结论
    c_nums = set(normalize_numbers(claim))
    e_nums = set(normalize_numbers(best.text))
    if c_nums and not (c_nums & e_nums):
        if params.strict_numbers:
            return Verdict(
                LABEL_NEI,
                0.75,
                f"说法里的数字 {sorted(c_nums)} 在证据句里找不到，不能据此判定。",
            )
        notes.append(f"说法里的数字 {sorted(c_nums)} 在证据句里没出现，请人工核对。")

    claim_dir = "no_effect" if claim_pol.no_effect else claim_pol.direction
    ev_dir = "no_effect" if ev_pol.no_effect else ev_pol.direction

    label = LABEL_NEI
    reason = ""

    if claim_dir == "no_effect":
        if ev_dir in ("up", "down"):
            label = LABEL_CONTRADICT
            reason = f"说法认为没有变化，原文却给出了「{ev_pol.matched[-1] if ev_pol.matched else ev_dir}」这样的方向。"
        elif ev_dir == "no_effect":
            label = LABEL_SUPPORT
            reason = "说法和原文都表示「没有明显差别」。"
        else:
            reason = "说法在讲「没有差别」，但这一句没有给出可比的方向信息。"
    elif claim_dir in ("up", "down"):
        if ev_dir == "none":
            cause_word = claim_pol.matched[-1] if claim_pol.matched else ""
            if (is_cause_word(cause_word) and best.coverage >= params.weak_support_coverage
                    and not ev_pol.negated):
                label = LABEL_SUPPORT
                reason = "原文用定性表述给出结论，没有出现方向词，但关键概念覆盖度高、也没有否定信号。"
                notes.append("这条属于弱证据：方向没有在原文里显式出现。")
            else:
                reason = "原文这一句只提到了对象，没有给出升高/降低的结论。"
        elif ev_dir == "no_effect":
            label = LABEL_CONTRADICT
            reason = "说法给出了方向，原文却报告「没有明显差别/没有关联」。"
        elif ev_dir == claim_dir:
            label = LABEL_SUPPORT
            reason = f"说法和原文的方向一致（{ev_pol.matched[-1] if ev_pol.matched else ev_dir}）。"
        else:
            label = LABEL_CONTRADICT
            c_word = claim_pol.matched[-1] if claim_pol.matched else claim_dir
            e_word = ev_pol.matched[-1] if ev_pol.matched else ev_dir
            reason = (
                f"方向相反：说法用的是「{c_word}」"
                f"（{'升高/增加' if claim_dir == 'up' else '降低/减少'}），"
                f"原文用的是「{e_word}」（{'升高/增加' if ev_dir == 'up' else '降低/减少'}）。"
            )
    else:
        # 说法本身没有明确方向
        if ev_dir == "no_effect":
            label = LABEL_CONTRADICT
            reason = "说法给出了一种关联/作用，原文报告没有关联。"
        elif has_cause_intent(claim) and ev_dir in ("up", "down"):
            label = LABEL_SUPPORT
            reason = "说法讲的是「会不会导致/促进」，原文给出了相应方向的效应。"
        else:
            if best.coverage >= params.min_coverage_nodir:
                label = LABEL_SUPPORT
                reason = "原文这一句覆盖了说法里的主要概念（属于词面级证据，没有明显相反信号）。"
                notes.append("说法本身没有明确的方向词，这条判定主要靠词面重合。")
            else:
                reason = "说法和原文都没有明确的方向信息，且词面覆盖不足，不能确认。"

    if label == LABEL_SUPPORT or label == LABEL_CONTRADICT:
        margin = best.score - (evidences[1].score if len(evidences) > 1 else 0.0)
        conf = 0.42 + 0.38 * best.coverage + 0.18 * max(0.0, margin)
        if notes:
            conf -= 0.1
        confidence = _clip(conf)
    else:
        confidence = _clip(1 - best.coverage + 0.15, lo=0.02)

    return Verdict(label, confidence, reason, notes)


def compare_polarity(claim: str, sentence: str) -> str:
    """供测试用：直接给出两句的方向关系。"""
    c = analyze(claim)
    e = analyze(sentence)
    c_dir = "no_effect" if c.no_effect else c.direction
    e_dir = "no_effect" if e.no_effect else e.direction
    if c_dir == e_dir:
        return "same"
    if {c_dir, e_dir} == {"up", "down"}:
        return "opposite"
    return "unknown"
