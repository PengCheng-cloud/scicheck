"""BM25: score papers by the words they share with the claim. Written from scratch.

A paper scores higher when it contains the words of the claim, more so when
the words are rare in the library. Two numbers shape the score:
    k1  how much repeating the same word still helps (higher = helps longer)
    b   how strongly long papers are held back (0 = not at all, 1 = fully)
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Collection, Dict, List, Sequence, Tuple


class BM25Index:
    def __init__(self, token_lists: Sequence[Sequence[str]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf: List[Counter] = [Counter(t) for t in token_lists]      # word -> count, per paper
        self.length: List[int] = [max(1, len(t)) for t in token_lists]
        self.avg_length = sum(self.length) / max(1, len(self.length))
        # Inverted index: word -> papers that contain it. Only these are scored.
        self.postings: Dict[str, List[int]] = {}
        for i, counts in enumerate(self.tf):
            for word in counts:
                self.postings.setdefault(word, []).append(i)
        n = len(token_lists)
        # Rare words get a high value. This form is never negative.
        self.idf: Dict[str, float] = {
            w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.postings.items()
        }

    def score(self, words: Collection[str], i: int) -> float:
        counts = self.tf[i]
        norm = self.k1 * (1 - self.b + self.b * self.length[i] / self.avg_length)
        total = 0.0
        for w in sorted(set(words)):
            f = counts.get(w, 0)
            if f:
                total += self.idf[w] * f * (self.k1 + 1) / (f + norm)
        return total

    def search(self, words: Sequence[str], top_k: int,
               exclude: Collection[int] = ()) -> List[Tuple[int, float]]:
        """Return [(paper index, score)], best first."""
        found = {i for w in set(words) for i in self.postings.get(w, ())} - set(exclude)
        scored = [(i, self.score(words, i)) for i in found]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]
