"""Cut English text into search words.

Lower case, common words removed, simple endings cut ("reduced", "reduces" and
"reducing" become one word). Single letters and digits are kept, because in
biology they carry meaning: IL-6 and IL-4 are different proteins.
"""

from __future__ import annotations

import re
from typing import List

_WORD = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by",
    "at", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its",
    "this", "that", "these", "those", "we", "our", "they", "their", "from",
    "than", "then", "which", "who", "whom", "can", "could", "may", "might",
    "will", "would", "should", "do", "does", "did", "has", "have", "had",
    "not", "no", "but", "also", "such", "between", "among", "into", "about",
    "there", "here", "both", "each", "more", "most", "some", "any", "all",
    "however", "therefore", "although", "while", "when", "where", "how",
}


def _stem(word: str) -> str:
    """Cut only the most common endings: plural, past tense, -ing, final e."""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if word.endswith("ing") and len(word) > 5:
        word = word[:-3]
    elif word.endswith("ed") and len(word) > 4:
        word = word[:-2]
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def tokenize(text: str) -> List[str]:
    """Return the search words of a text, in order, with repeats."""
    return [w if w.isdigit() else _stem(w)
            for w in _WORD.findall((text or "").lower()) if w not in STOPWORDS]
