"""The gates: what the code checks after the model has judged.

The model says "sentence S3 supports the claim". The code cannot understand the sentence
like the model does, but it can check a few simple facts about it, always in the same way:

    shown      the sentence was on the board                              (blocks)
    arrived    the question reached the model                             (blocks)
    strength   the core score of the cited sentence is not low
    numbers    the numbers of the claim are in the sentence or next to it
    key words  the rarest words of the claim are in the sentence or the title
    direction  claim and sentence do not say opposite things ("reduces" and "increased")

A gate that blocks takes the verdict away. The first two always do: without them there is no
basis for a verdict. The others look at the content, and simple rules about content are often
wrong. So scripts/measure_gates.py counted on old verdicts what each of them would stop. The
result: none may block. They are warnings: the page shows them, the reader decides.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from .answer import CONTRADICT, SUPPORT
from .tokenize import tokenize

# Counted on 253 different verdicts of the tuning runs, 175 right and 78 wrong (results/v2/gates.json).
# To block, a gate must stop at least 2 wrong ones for each right one, and at least 5 wrong ones.
#   strength   17 wrong,  4 right. But 10 of the 17 cite a paper that was not among the first five, and
#              this replay scores those too low. For the first five it is 7 wrong, 4 right: not enough.
#   numbers     2 wrong,  5 right. Often the number stands in another sentence, for example the dose.
#   key words  14 wrong,  9 right. Papers use other words: "EGFR" for "epidermal growth factor receptor".
#   direction   0 wrong,  0 right. When we turn the labels of training claims round, it finds 50 of 194,
#              with 11 false alarms on 370 right ones. But the model did not make this mistake here.
BLOCKING = {"shown", "arrived"}
STRENGTH = 0.5               # 10% of the sentences marked by experts are below this core score
KEY_WORDS = 3                # so many of the rarest words of the claim are looked at ...
KEY_WORDS_FOUND = 1          # ... and so many of them must be there
NEAR = 6                     # "near a word" means at most so many words before or after it


@dataclass
class Gate:
    """One check. It stops the verdict only if `blocks` is true and `passed` is false."""
    name: str
    value: str               # what was found
    limit: str               # what was asked for
    passed: bool
    blocks: bool
    text: str                # one plain sentence for the page


def stopped(gates: Sequence[Gate]) -> List[Gate]:
    """The gates that take the verdict away. Empty = the verdict may stand."""
    return [g for g in gates if g.blocks and not g.passed]


def check(claim: str, label: str, items: Sequence, board, library, arrived: bool = True) -> List[Gate]:
    """Check one verdict. items: the cited sentences (board.Item).

    arrived: llm_client.py compares how much text was sent and how much the service counted.
    If a question got lost it stops there and there is no verdict, so here it is only reported.
    """
    gates = [_shown(items, board), _arrived(arrived)]
    if not items:
        return gates
    return gates + [_strength(items), _numbers(claim, label, items, board),
                    _key_words(claim, items, library), _direction(claim, label, items)]


def _gate(name: str, value: str, limit: str, passed: bool, text: str) -> Gate:
    return Gate(name, value, limit, passed, name in BLOCKING, text)


# ---------------------------------------------------------------- shown, arrived, strength

def _shown(items: Sequence, board) -> Gate:
    unseen = [i.id for i in items if i.core.key not in board.shown]
    passed = bool(items) and not unseen
    if not items:
        text = "Shown: no sentence was cited."
    elif unseen:
        text = f"Shown: the model cites {', '.join(unseen)}, but this was not on the board."
    else:
        text = "Shown: every cited sentence was on the board, its text is copied from the paper."
    return _gate("shown", f"{len(items) - len(unseen)} of {len(items)}", "all cited sentences", passed, text)


def _arrived(arrived: bool) -> Gate:
    return _gate("arrived", "yes" if arrived else "no", "yes", arrived,
                 "Arrived: the model service did not report that a part of the question was missing." if arrived else
                 "Arrived: a part of the question got lost on the way to the model.")


def _strength(items: Sequence) -> Gate:
    best = max(i.core.score for i in items)
    passed = best >= STRENGTH
    return _gate("strength", f"{best:.2f}", f"at least {STRENGTH:.2f}", passed,
                 f"Strength: the core score of the cited sentence is {best:.2f}"
                 + ("." if passed else f", below {STRENGTH:.2f}. The search did not see it as a core sentence."))


# ---------------------------------------------------------------- numbers

class Number(NamedTuple):
    kind: str                # "percent", "times" (twofold) or "number"
    value: float
    bound: str               # "", "about", "at least" or "at most"
    text: str                # as it is written


_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
          "ten": 10, "eleven": 11, "twelve": 12, "twenty": 20, "thirty": 30, "fifty": 50}
_PARTS = {"half": 50.0, "a third": 100 / 3, "one third": 100 / 3, "two third": 200 / 3, "two thirds": 200 / 3,
          "a quarter": 25.0, "one quarter": 25.0, "three quarter": 75.0, "three quarters": 75.0}
_TIMES = {"twice": 2, "double": 2, "doubled": 2, "doubles": 2, "doubling": 2, "triple": 3, "tripled": 3, "triples": 3}
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}

_N = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_W = "|".join(_WORDS)
_IN = re.compile(rf"\b({_N}|{_W}) (?:in|out of)(?: every)? (?!(?:19|20)\d\d\b)({_N}|{_W})( thousand| million)?\b(?!%)")
# Every form that this finds must be in _PARTS. Not "a third group" and not "two third-generation drugs".
_PART = re.compile(r"\bhalf\b(?!-| maxim| li[fv]e)|"
                   r"\b(?:one[ -]third|two[ -]thirds?|one[ -]quarter|three[ -]quarters?)\b(?!-)|"
                   r"(?<=by )a (?:third|quarter)\b|\ba (?:third|quarter)(?= of)")
_FOLD = re.compile(rf"\b({_N}|{_W})[- ]?(?:fold|times)\b")
_TWICE = re.compile(r"\b(" + "|".join(_TIMES) + r")\b(?![- ](?:strand|blind|bond|mutant|knock|positive|negative))")
_PERCENT = re.compile(rf"(?<![\d.])({_N})(?:-({_N}))? ?(?:%|percent\b|per cent\b)(?! ?(?:ci\b|confidence|credible))")
_WORD_PERCENT = re.compile(rf"\b({_W}) (?:percent|per cent)\b")
_PLAIN = re.compile(rf"(?<![\w./+])(?<![a-z]-)({_N})(?! ?%)(?=$|[^\w'/]|(?:mg|g|kg|ml|l|mm|cm|kb|h|d|x)\b)( thousand| million| billion)?")
_WORD = re.compile(rf"\b({_W})\b( thousand| million| billion)?")

# "type 2", "phase 3", "factor 21", "transglutaminase 2", "PGE 2": a part of a name, not a measured value.
_NAME_BEFORE = re.compile(r"(?:\b(?i:types?|phases?|stages?|grades?|class|groups?|chromosomes?|factor|interleukin|proteins?|"
                          r"helper|domain|receptor|version|vitamin [a-z]|\w+ase)|\b(?!(?:OR|HR|RR) )[A-Z][a-zA-Z]*[A-Z])[ -]$")
_AT_LEAST = re.compile(r"(?:more than|over|at least|above|greater than|higher than|exceed\w*|[>≥]) ?$", re.I)
_AT_MOST = re.compile(r"(?:less than|fewer than|under|at most|below|lower than|[<≤]) ?$", re.I)
_ABOUT = re.compile(r"(?:about|approximately|around|roughly|nearly|almost|some|~|estimated) ?$", re.I)


def _value(text: str) -> float:
    return float(_WORDS[text]) if text in _WORDS else float(text.replace(",", ""))


def find_numbers(text: str) -> List[Number]:
    """All measured numbers of a text. Numbers inside names (IL-6, p53, type 2) are left out."""
    text = re.sub(r"[‐‑–—−]", "-", text)
    low, out = text.lower(), []

    def add(m, kind: str, value: float, about: bool = False) -> None:
        nonlocal low
        before = text[max(0, m.start() - 24):m.start()]
        bound = ("at least" if _AT_LEAST.search(before) else "at most" if _AT_MOST.search(before)
                 else "about" if about or _ABOUT.search(before) else "")
        out.append(Number(kind, value, bound, text[m.start():m.end()].strip()))
        low = low[:m.start()] + "#" * (m.end() - m.start()) + low[m.end():]      # do not count it twice

    # The longer forms first: "one in five" is 20%, not the numbers 1 and 5.
    for m in _IN.finditer(low):
        a, b = _value(m[1]), _value(m[2]) * _SCALE.get((m[3] or "").strip(), 1)
        if 0 < a < b:
            add(m, "percent", 100 * a / b, about=True)
    for m in _PART.finditer(low):
        add(m, "percent", _PARTS[m[0].replace("-", " ")], about=True)
    for m in _FOLD.finditer(low):
        add(m, "times", _value(m[1]))
    for m in _TWICE.finditer(low):
        add(m, "times", float(_TIMES[m[1]]))
    for m in _PERCENT.finditer(low):
        for part in filter(None, m.groups()):                     # "20-40%" is 20% and 40%
            add(m, "percent", _value(part))
    for m in _WORD_PERCENT.finditer(low):
        add(m, "percent", _value(m[1]))
    for pattern in (_PLAIN, _WORD):
        for m in pattern.finditer(low):
            if m[1] == "one" or _NAME_BEFORE.search(text[:m.start()]) or re.match(r"-[A-Z]", text[m.end():]):
                continue                                          # "one of the reasons", "type 2", "4-PBA"
            add(m, "number", _value(m[1]) * _SCALE.get((m[2] or "").strip(), 1))
    return out


def same_number(asked: Number, given: Number) -> bool:
    """Does a number of the paper fit the number of the claim? 30% never fits 60%, and never the plain number 30."""
    if asked.kind != given.kind:
        return False
    if asked.bound == "at least":
        return given.value >= asked.value
    if asked.bound == "at most":
        return given.value <= asked.value
    if "about" in (asked.bound, given.bound):
        return abs(given.value - asked.value) <= 0.1 * asked.value
    if asked.kind == "percent" and asked.value == int(asked.value):
        return round(given.value) == asked.value                  # 6.3% in the paper, 6% in the claim
    return given.value == asked.value


def _around(items: Sequence, board) -> List[str]:
    """The cited sentences and the sentences directly before and after them, if they are on the board."""
    keys = {i.core.key for i in items}
    near = {(d, m) for d, n in keys for m in (n - 1, n, n + 1)}
    return [i.core.text for i in items] + [i.core.text for i in board.items if i.core.key in near - keys]


def _numbers(claim: str, label: str, items: Sequence, board) -> Gate:
    asked = find_numbers(claim)
    if not asked:
        return _gate("numbers", "none", "every number of the claim", True,
                     "Numbers: the claim has no number that must be checked.")
    given = [n for text in _around(items, board) for n in find_numbers(text)]
    missing = [a for a in asked if not any(same_number(a, g) for g in given)]
    if label == CONTRADICT:
        # A paper that says 30% speaks against a claim that says 60%. So another number of the same kind is fine.
        missing = [a for a in missing if not any(a.kind == g.kind for g in given)]
    names = ", ".join(dict.fromkeys(a.text for a in (missing or asked)))
    return _gate("numbers", f"{len(asked) - len(missing)} of {len(asked)}", "every number of the claim", not missing,
                 f"Numbers: the claim says {names}, " + (
                     "this is not in the cited sentence or directly next to it." if missing else
                     "the cited sentence or the one next to it has this or another number of the same kind." if label == CONTRADICT else
                     "the cited sentence or the one next to it says the same."))


# ---------------------------------------------------------------- key words

def key_words(claim: str, rarity: Dict[str, float]) -> List[str]:
    """The rarest words of the claim. rarity: word -> how rare it is in the library (BM25 idf)."""
    rarest = max(rarity.values(), default=1.0)
    words = [w for w in dict.fromkeys(tokenize(claim)) if not w.isdigit()]
    return sorted(words, key=lambda w: -rarity.get(w, rarest))[:KEY_WORDS]


def _key_words(claim: str, items: Sequence, library) -> Gate:
    keys = key_words(claim, library.bm25.idf)
    text = set(tokenize(" ".join(i.core.text + " " + i.core.doc.title for i in items)))
    found = [w for w in keys if w in text]
    need = min(KEY_WORDS_FOUND, len(keys))
    return _gate("key words", f"{len(found)} of {len(keys)}", f"at least {need}", len(found) >= need,
                 f"Key words: {len(found)} of the {len(keys)} rarest words of the claim are in the sentence or the title. "
                 "Other words for the same thing are not recognised.")


# ---------------------------------------------------------------- direction

_UP = re.compile(r"(increas|rais|rise|rose|risen|higher|elevat|greater|enhanc|promot(?!er)|boost|augment|upregulat|up-regulat|"
                 r"amplif|accelerat|stimulat|potentiat|exacerbat|longer|prolong|extend|speed|encourag|more$)")
_DOWN = re.compile(r"(decreas|reduc|lower|fewer|declin|diminish|suppress|supress|inhibit(?!or)|attenuat|drop|fell$|fallen|"
                   r"shorter|smaller|alleviat|impair|prevent|repress|downregulat|down-regulat|abolish|slow|mitigat|"
                   r"ameliorat|less$)")
_NOT = {"no", "not", "never", "neither", "nor", "without", "cannot", "fail", "failed", "fails", "unable"}
_NO_CHANGE = {"unchanged", "unaffected", "unrelated"}
_NO_WHAT = {"difference", "differences", "effect", "effects", "association", "associations", "associated", "change", "changes",
            "impact", "influence", "affect", "alter", "correlated", "related", "correlation", "benefit", "differ"}
# "Whether X lowers Y is unknown" says nothing about the direction, and "insufficient evidence" is not a "no".
_OPEN = {"whether", "unclear", "unknown", "insufficient", "hypothesis", "hypothesized", "hypothesised", "if"}
# "Lack of B12 increases ..." and "B12 lowers ..." agree. Such words turn the meaning round.
_TURN = re.compile(r"(lack|loss|deficien|deplet|absen|delet|knockout|knock-out|knockdown|inhibitor|inhibition|"
                   r"blockade|blocking|neutrali|silenc|ablat|inactivat|inverse|null$|disrupt|antagonis)")
# "X fell, but Y rose": the words around "fell" must not come from the other part.
_BREAK = re.compile(r"[,;:()]|\b(?:but|whereas|while|although|however)\b", re.I)


class Mark(NamedTuple):
    way: str                 # "up", "down" or "no change"
    word: str                # the word or words in the text
    near: frozenset          # the content words around it


def _way(word: str) -> str:
    return "up" if _UP.match(word) else "down" if _DOWN.match(word) else "no change" if word in _NO_CHANGE else ""


def marks(text: str) -> List[Mark]:
    """All words of a text that say up, down or no change, each with the content words around it."""
    if _OPEN & set(re.findall(r"\w+", text.lower())):
        return []
    out = []
    for part in _BREAK.split(text):
        words = re.findall(r"\w+(?:-\w+)*", part)
        low = [w.lower() for w in words]
        for i, w in enumerate(low):
            if w in ("more", "less") and (low[i + 1:i + 2] == ["than"] or low[:i][-1:] == ["or"]):
                continue                                          # "more than 50", "3 months or less": numbers
            way, said = _way(w), words[i]
            denied = [k for k in range(max(0, i - 4), i) if low[k] in _NOT]
            if denied and "only" not in low[denied[0]:i] and (way or w in _NO_WHAT):
                way = "no change"                                 # "did not reduce"; but "not only reduced" is no "not"
                said = " ".join(words[denied[0]:i + 1])
            if way:
                around = low[max(0, i - NEAR):i] + low[i + 1:i + 1 + NEAR]
                near = {t for x in around if not _way(x) for t in tokenize(x)}
                out.append(Mark(way, said, frozenset(near)))
    return out


def _turned(text: str) -> bool:
    """Is there an odd number of words like "lack of" or "deficiency"? Two of them cancel each other."""
    return len([w for w in re.findall(r"[a-z\-]+", text.lower()) if _TURN.match(w)]) % 2 == 1


def compare_direction(claim: str, sentence: str) -> Tuple[str, Optional[Mark], Optional[Mark]]:
    """("same" | "opposite" | "unclear", mark of the claim, mark of the sentence).

    A sentence can have several directions ("increased intake reduced the risk"). We compare
    the two that stand near the same words. If this is not clear, we say so and do not guess.
    """
    pairs = [(len(c.near & s.near), c, s) for c in marks(claim) for s in marks(sentence)]
    most = max((p[0] for p in pairs), default=0)
    if most == 0 or _turned(claim) != _turned(sentence):
        return "unclear", None, None
    best = [(c, s) for shared, c, s in pairs if shared == most]
    for c, s in best:
        if c.way == s.way:
            return "same", c, s
    return "opposite", *best[0]


def _direction(claim: str, label: str, items: Sequence) -> Gate:
    """A warning if the verdict is SUPPORT, one cited sentence says the opposite and none says the same."""
    fits, against = ("same", "opposite") if label == SUPPORT else ("opposite", "same")
    results = [compare_direction(claim, i.core.text) for i in items]
    relation, c, s = min(results, key=lambda r: (fits, against, "unclear").index(r[0]))      # one that fits is enough
    limit = "not opposite" if label == SUPPORT else "not checked"
    if relation == "unclear":
        return _gate("direction", "not clear", limit, True, "Direction: no words like 'increases' or 'reduces' that can be "
                     "compared. 'Associated with' has no direction.")
    words = f"Direction: the claim says '{c.word}', the sentence says '{s.word}'"
    if label == CONTRADICT:
        # Tried and left out: a warning for "same direction, so this is no contradiction". On the
        # tuning runs it met 4 wrong and 5 right verdicts (results/v2/gates.json).
        return _gate("direction", f"{c.way} / {s.way}", limit, True, words + ".")
    return _gate("direction", f"{c.way} / {s.way}", limit, relation == "same",
                 words + (", this fits." if relation == "same" else "."))
