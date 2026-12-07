"""判断一句话的「方向」：升高 / 降低 / 没有差别。

判定支持还是反驳，最省事又最不容易瞎编的办法是先看方向对不对：
说法说「降低」，原文也说「降低」，才可能算支持；原文说「没差别」或「升高」，
就是反驳。这个模块只做这件事，不调用任何模型。

专业词解释：这里的「极性（polarity）」就是指一句话的方向性（变大/变小/没变化）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

# ---------------- 词表（中英各一份） ----------------
UP_WORDS_ZH = [
    "升高", "增加", "提高", "上升", "增高", "提升", "增强", "促进", "增长",
    "上调", "改善", "好转", "高于", "多于",
]
DOWN_WORDS_ZH = [
    "降低", "减少", "下降", "减轻", "缓解", "抑制", "减弱", "缩小", "延缓",
    "下调", "削弱", "加重", "加剧", "恶化", "变差", "低于", "少于",
]
NO_EFFECT_ZH = [
    "无明显差异", "无显著差异", "无统计学差异", "无统计学意义", "没有显著差异",
    "没有明显差异", "未见明显", "未发现显著", "无显著", "没有影响", "无影响",
    "无关联", "无关", "不相关", "无差异", "没有关联", "未降低", "未减少",
    "没有降低", "不能降低", "并未降低", "未见降低", "未见改善", "没有改善",
    "未能改善", "未能降低", "并不一致", "结果不一致", "没有明显影响", "无明显影响",
    "没有显著影响", "无显著影响", "没有效果", "无明显效果", "未见明显影响",
    "没有差异", "未见差异",
]
NEGATION_ZH = ["未", "没有", "不", "无", "并非", "缺乏", "未见", "不能", "未能"]

# 整句级的「否定证据」说法：否定词离方向词很远，靠 4 字窗口抓不到
_NEGATION_PHRASES_ZH = ("没有证据表明", "没有证据显示", "无证据表明", "缺乏证据",
                        "未发现证据", "并不能证明")
_NEGATION_PHRASES_EN = (r"\bno\s+evidence\s+(?:that|of|for)\b",
                        r"\bfailed\s+to\s+(?:show|demonstrate|find|observe)\b",
                        r"\bdid\s+not\s+(?:show|demonstrate|find|observe)\b")

UP_WORDS_EN = [
    "increase", "increased", "increases", "raise", "raised", "raises", "higher",
    "rise", "rises", "rose", "elevate", "elevated", "greater", "improve",
    "improved", "improves", "improvement", "promote", "promotes", "promoted",
    "enhance", "enhanced", "enhancement", "boosts", "boost", "augment",
    "amplify", "growth", "grow", "upregulate", "upregulated", "more",
]
DOWN_WORDS_EN = [
    "decrease", "decreased", "decreases", "reduce", "reduced", "reduces",
    "reduction", "lower", "lowered", "lowers", "less", "decline", "declined",
    "declines", "diminish", "diminished", "suppress", "suppressed", "inhibit",
    "inhibited", "attenuate", "attenuated", "drop", "dropped", "smaller",
    "fewer", "alleviate", "alleviated", "impaired", "impair", "worsen",
    "worsened", "exacerbate", "exacerbated", "aggravate", "worse",
]
NO_EFFECT_EN_PATTERNS = [
    r"\bno\s+(?:significant\s+)?(?:evidence|association|difference|effect|effects|change|changes|reduction|increase|decrease|impact|relationship|correlation|link|benefit)\b",
    r"\bnot\s+(?:significantly\s+)?(?:associated|correlated|related|different)\b",
    r"\bno\s+(?:statistically\s+)?significant\b",
    r"\b(?:did|does|do|was|were)\s+not\s+(?:significantly\s+)?(?:reduce|increase|change|affect|alter|improve|decrease)\b",
    r"\b(?:failed|fail|fails)\s+to\s+(?:reduce|increase|show|demonstrate|reach|find)\b",
    r"\black\s+of\s+(?:association|effect|evidence|difference|support)\b",
    r"\bnot\s+effective\b",
    r"\bno\s+effect\b",
    r"\bunrelated\b",
    r"\bunchanged\b",
]
NEGATION_EN = ["not", "never", "without", "lack", "lacks", "absent", "cannot"]

# 说法里表示「导致/促使」的动词
CAUSE_ZH = ["导致", "引起", "诱发", "促进", "促使", "造成", "增加风险"]
CAUSE_EN = ["cause", "causes", "caused", "lead", "leads", "led", "induce",
            "induces", "induced", "trigger", "triggers", "contribute",
            "contributes", "associated", "promote", "promotes", "promoted",
            "prevent", "prevents", "prevented", "protect", "protects", "protected",
            "inhibit", "inhibits", "reduces", "reduce", "increases", "increase"]

# 这些词后面的方向词描述的是「摄入了多少」，不是「结果变好还是变坏」
_INTAKE_FOLLOW_ZH = ("摄入", "剂量", "用量", "摄取", "补充量", "摄入量", "服用量")
_INTAKE_FOLLOW_EN = ("intake", "dose", "dosage", "consumption", "supplementation")


@dataclass
class Polarity:
    direction: str = "none"          # "up" / "down" / "none"
    no_effect: bool = False
    negated: bool = False
    matched: List[str] = field(default_factory=list)


@dataclass
class _Hit:
    pos: int
    direction: str
    word: str
    focus: int


def _normalize(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", t)
    return " " + t.strip() + " "


def _find_all(norm: str, words: Sequence[str], direction: str) -> List[_Hit]:
    hits: List[_Hit] = []
    for w in words:
        if w.isascii():
            # 允许常见的词形变化：lower -> lowering / lowered / lowers
            pattern = r"\b" + re.escape(w) + r"(?:s|es|ed|d|ing)?\b"
            for m in re.finditer(pattern, norm):
                hits.append(_Hit(m.start(), direction, w, 0))
        else:
            start = 0
            while True:
                pos = norm.find(w, start)
                if pos < 0:
                    break
                hits.append(_Hit(pos, direction, w, 0))
                start = pos + 1
    return hits


def _is_intake_amount(norm: str, pos: int, word: str) -> bool:
    """「增加摄入量」「higher dose」里的方向词，说的是摄入量，不是结局指标。"""
    after = norm[pos + len(word): pos + len(word) + 14]
    if word.isascii():
        return any(re.search(r"\b" + k + r"\b", after) for k in _INTAKE_FOLLOW_EN)
    return any(k in after for k in _INTAKE_FOLLOW_ZH)


def _focus_score(norm: str, pos: int, focus: Sequence[str]) -> int:
    """方向词附近有多少「说法里的词」，用来判断这个方向词到底在说哪件事。"""
    window = norm[max(0, pos - 26): pos + 40]
    return sum(len(t) - 1 for t in focus if len(t) >= 2 and t in window)


def _has_no_effect(norm: str) -> bool:
    if any(re.search(p, norm) for p in NO_EFFECT_EN_PATTERNS):
        return True
    return any(w in norm for w in NO_EFFECT_ZH)


def _has_negation_phrase(norm: str) -> bool:
    """「没有证据表明…」这类整句否定，否定词可能离方向词很远。"""
    if any(p in norm for p in _NEGATION_PHRASES_ZH):
        return True
    return any(re.search(p, norm) for p in _NEGATION_PHRASES_EN)


def _negated_before(norm: str, pos: int, word: str) -> bool:
    if word.isascii():
        window = norm[max(0, pos - 26):pos]
        return bool(re.search(r"\b(not|never|without|lack|lacks|absent|cannot)\b", window))
    # 中文只往前看 4 个字：像「睡眠不足会降低」里的「不足」不是在否定「降低」
    window = norm[max(0, pos - 4):pos]
    if any(x in window for x in ("不仅", "不但", "不论", "不同", "不断", "不止", "已经")):
        return False
    return any(n in window for n in NEGATION_ZH)


def analyze(text: str, focus: Optional[Sequence[str]] = None) -> Polarity:
    """给出这句话的极性与是否含否定。

    focus：说法切出来的词。给了它，方向词会挑「离说法主题最近」的那个，
    而不是简单取第一个（例如「增加摄入后血糖下降」应该取「下降」）。
    """
    norm = _normalize(text)
    pol = Polarity()
    focus = list(focus or [])

    if _has_no_effect(norm):
        pol.no_effect = True
        pol.direction = "none"
        pol.matched.append("no_effect")

    hits = _find_all(norm, UP_WORDS_EN, "up") + _find_all(norm, UP_WORDS_ZH, "up")
    hits += _find_all(norm, DOWN_WORDS_EN, "down") + _find_all(norm, DOWN_WORDS_ZH, "down")
    hits = [h for h in hits if not _is_intake_amount(norm, h.pos, h.word)]

    if _has_negation_phrase(norm):
        pol.negated = True
        pol.direction = "none"
        pol.no_effect = True
        if hits:
            hits.sort(key=lambda h: h.pos)
            pol.matched.append(hits[0].word)
        return pol

    if not hits:
        return pol

    for h in hits:
        h.focus = _focus_score(norm, h.pos, focus)
    # 说法里没出现的词，按位置靠前的优先；有关键词时按「附近有几个说法里的词」优先
    hits.sort(key=lambda h: (-h.focus, h.pos))
    best = hits[0]
    pol.matched.append(best.word)

    if _negated_before(norm, best.pos, best.word):
        pol.negated = True
        pol.direction = "none"
        pol.no_effect = True
    elif not pol.no_effect:
        pol.direction = best.direction

    return pol


def has_cause_intent(text: str) -> bool:
    norm = _normalize(text)
    return any(w in norm for w in CAUSE_ZH) or any(
        re.search(r"\b" + re.escape(w) + r"\b", norm) for w in CAUSE_EN
    )


def is_cause_word(word: str) -> bool:
    """这个方向词本身是不是在说「造成/防止某个结果」。"""
    return word in CAUSE_EN or word in CAUSE_ZH
