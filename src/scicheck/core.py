"""The heart of SciCheck: find the core sentence.

A search engine finds papers. But a claim is not proved by a paper, it is proved by one
sentence in it. Of the 9 or 10 sentences of an abstract most are background and method.
This file scores every sentence of the candidate papers with 13 simple signals that a
person can read, multiplies each with a learned weight, and lets the sentences compete
for a few places. Only the winners are shown to the language model.

The weights are learned from training claims whose proof sentences were marked by experts
(scripts/train_core.py). They are in core_weights.json, so every point of a score can be
explained: explain(core) lists them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .bm25 import BM25Index
from .corpus import Document
from .dense import QUERY_PREFIX
from .tokenize import tokenize

SHOW = 8                     # places on the board for the first look
WEIGHTS_FILE = Path(__file__).with_name("core_weights.json")

# key, name on the page, what it means
SIGNALS: List[Tuple[str, str, str]] = [
    ("words", "same words", "words of the claim that are in the sentence, rare words count more (BM25)"),
    ("coverage", "rare words covered", "share of the claim's words that the sentence contains, weighted by how rare they are"),
    ("meaning", "similar meaning", "the sentence says something similar, also with other words (embedding)"),
    ("meaning_title", "meaning with title", "the same, but read together with the title: 'this drug' alone says little"),
    ("closeness", "closeness", "how near sentence and claim are in absolute terms, not only compared with the others"),
    ("paper_rank", "paper found early", "the paper of this sentence was found near the top"),
    ("position", "late in the abstract", "conclusions stand near the end"),
    ("last", "last sentence", "the very last sentence is often an outlook, not a result"),
    ("result_words", "result words", "'we found', 'suggest', 'associated with' and similar"),
    ("method_words", "method words", "'we measured', 'objective', 'study design' and similar"),
    ("length", "length", "very short sentences rarely state a full result"),
    ("numbers", "same numbers", "numbers of the claim that are also in the sentence"),
    ("neighbour", "close neighbour", "the sentence before or after is also close to the claim"),
]
KEYS = [k for k, _, _ in SIGNALS]
NAMES = {k: name for k, name, _ in SIGNALS}

_RESULT = re.compile(r"\b(conclu|we (show|found|find|demonstrate|report|identif)|result|suggest|indicat|"
                     r"significant|associated with|therefore|thus|reveal)", re.I)
_METHOD = re.compile(r"\b(objective|background|we (searched|used|performed|enrolled|measured)|data sources|"
                     r"study selection|design|methods?:|setting|aim)\b", re.I)
_NUMBER = re.compile(r"(?<![A-Za-z\d.\-])\d+(?:\.\d+)?")      # not the 1 in ALDH1 or the 6 in IL-6

# Simple versions without learning, for comparison and for the switch on the page.
FIXED = {"words": {"words": 1.0}, "meaning": {"meaning_title": 1.0},
         "both": {"words": 0.25, "meaning": 0.25, "meaning_title": 0.5}}


@dataclass(frozen=True)
class Core:
    """One scored sentence."""
    doc: Document
    n: int                       # sentence number in the paper, from 1
    score: float                 # 0..1
    signals: Dict[str, float]    # each about 0..1
    parts: Dict[str, float]      # signal * weight; they add up to the raw score

    @property
    def text(self) -> str:
        return self.doc.sentences[self.n - 1]

    @property
    def key(self) -> Tuple[str, int]:
        return self.doc.doc_id, self.n


def _scale(x: Sequence[float]) -> np.ndarray:
    """Best sentence 1, weakest 0."""
    a = np.asarray(x, dtype=float)
    span = a.max() - a.min()
    return (a - a.min()) / span if span > 1e-9 else np.ones_like(a)


def load_weights(path: Path = WEIGHTS_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class CoreFinder:
    """Scores sentences. `library` gives the word statistics and the sentence vectors."""

    def __init__(self, library, weights: Optional[Dict[str, float]] = None):
        self.library = library
        saved = load_weights()
        self.weights = weights or saved["weights"]
        self.low, self.high = saved["raw_low"], saved["raw_high"]      # to show the raw score as 0..1
        # The floor uses "closeness", the only signal that does not compare sentences with each other:
        # among five papers about cheese there is always a best one, also for a claim about the moon.
        self.floor = saved["floor"]              # no sentence this close: the library is about something else
        self.weakest = saved["weakest"]          # a later search brings no sentence with a lower score

    # ---------------------------------------------------------------- signals

    def signals(self, claim: str, docs: Sequence[Document], found: bool = True) -> Tuple[List[Tuple[Document, int]], np.ndarray]:
        """Return the sentences and a table: one row per sentence, one column per signal.

        found: False if no search put the papers in order (own papers). Then each counts like the first one.
        """
        pool = [(d, n) for d in docs for n in range(1, len(d.sentences) + 1)]
        if not pool:
            return [], np.zeros((0, len(KEYS)))
        words = tokenize(claim)
        rare, rarest = self.library.bm25.idf, max(self.library.bm25.idf.values(), default=1.0)
        total = sum(rare.get(w, rarest) for w in set(words)) or 1.0
        tokens = [tokenize(d.sentences[n - 1]) for d, n in pool]
        bm25 = self.library.sentence_bm25(tokens)
        by_words = _scale([bm25.score(words, i) for i in range(len(pool))])
        query = self.library.dense.encode([QUERY_PREFIX + claim])[0]
        alone, titled = self.library.sentence_vectors(pool)
        near, near_title = alone @ query, titled @ query
        meaning, meaning_title = _scale(near), _scale(near_title)
        place = {d.doc_id: k if found else 0 for k, d in enumerate(dict.fromkeys(docs))}
        where = {(d.doc_id, n): i for i, (d, n) in enumerate(pool)}
        numbers = set(_NUMBER.findall(claim))
        rows = []
        for i, (d, n) in enumerate(pool):
            text, count = d.sentences[n - 1], len(d.sentences)
            around = [meaning_title[where[(d.doc_id, m)]] for m in (n - 1, n + 1) if (d.doc_id, m) in where]
            rows.append([
                by_words[i],
                sum(rare.get(w, rarest) for w in set(words) & set(tokens[i])) / total,
                meaning[i], meaning_title[i], float(near_title[i]),
                max(0.0, 1 - place[d.doc_id] / 4),
                n / count, float(n == count),
                float(bool(_RESULT.search(text))), float(bool(_METHOD.search(text))),
                min(len(text.split()), 60) / 60,
                len(numbers & set(_NUMBER.findall(text))) / len(numbers) if numbers else 0.0,
                max(around, default=0.0),
            ])
        return pool, np.array(rows)

    # ---------------------------------------------------------------- ranking

    def rank(self, claim: str, docs: Sequence[Document], mode: str = "learned", found: bool = True) -> List[Core]:
        """All sentences of these papers, best first. mode: learned, both, words, meaning. found: see signals()."""
        docs = list({d.doc_id: d for d in docs}.values())
        pool, table = self.signals(claim, docs, found)
        weights = self.weights if mode == "learned" else FIXED[mode]
        out = []
        for (d, n), row in zip(pool, table):
            signals = dict(zip(KEYS, (round(float(x), 4) for x in row)))
            parts = {k: round(signals[k] * w, 4) for k, w in weights.items() if w}
            raw = sum(parts.values())
            score = (raw - self.low) / (self.high - self.low) if mode == "learned" else raw
            out.append(Core(d, n, round(min(1.0, max(0.0, score)), 4), signals, parts))
        order = {d.doc_id: k for k, d in enumerate(docs)}
        out.sort(key=lambda c: (-sum(c.parts.values()), order[c.doc.doc_id], c.n))
        return out


def closest(cores: Sequence[Core]) -> float:
    """How near is the nearest sentence to the claim, in absolute terms?"""
    return max((c.signals["closeness"] for c in cores), default=0.0)


def pick(ranked: Sequence[Core], show: int = SHOW) -> List[Core]:
    """The competition: `show` places for all sentences of all papers together.

    Every paper keeps one place, so a second opinion is never lost. The other places go to
    the best remaining sentences, from any paper. Nobody gets more than half of an abstract.
    """
    best_of: Dict[str, Core] = {}
    for c in ranked:
        best_of.setdefault(c.doc.doc_id, c)
    chosen = sorted(best_of.values(), key=ranked.index)[:show]
    used = {c.key for c in chosen}
    count = {d: 1 for d in best_of}
    for c in ranked:
        if len(chosen) >= show:
            break
        d = c.doc.doc_id
        if c.key in used or count[d] + 1 > max(1, (len(c.doc.sentences) + 1) // 2):
            continue
        chosen.append(c)
        used.add(c.key)
        count[d] += 1
    return sorted(chosen, key=ranked.index)


def explain(core: Core) -> List[dict]:
    """Why this sentence? The signals with their points, biggest first."""
    rows = [{"key": k, "name": NAMES[k], "value": core.signals[k], "points": p} for k, p in core.parts.items()]
    return sorted(rows, key=lambda r: -abs(r["points"]))
