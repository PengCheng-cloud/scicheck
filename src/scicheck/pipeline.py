"""The library: all papers plus the two search indexes.

    claim -> words   -> BM25 top 20  \
                                      merge -> best papers
    claim -> vector  -> FAISS top 20 /
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Collection, Dict, List, Optional, Sequence, Tuple

from .bm25 import BM25Index
from .config import PROJECT_ROOT
from .corpus import Document, load_corpus
from .dense import DenseIndex, Encoder
from .hybrid import fuse
from .tokenize import tokenize

DEFAULT_CORPUS = PROJECT_ROOT / "data" / "full" / "corpus.jsonl"
CANDIDATES = 20                     # papers taken from each search before merging


class Pipeline:
    def __init__(self, docs: Sequence[Document], encoder: Optional[Encoder] = None,
                 cache_dir: Optional[Path] = None):
        self.docs: List[Document] = list(docs)
        self._position: Dict[str, int] = {d.doc_id: i for i, d in enumerate(self.docs)}
        if len(self._position) != len(self.docs):
            raise ValueError("two papers have the same doc_id")
        self.bm25 = BM25Index([tokenize(d.full_text) for d in self.docs])
        self.dense = DenseIndex([d.full_text for d in self.docs], cache_dir, encoder)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Pipeline":
        path = Path(path or os.environ.get("SCICHECK_CORPUS") or DEFAULT_CORPUS)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run 'make data' to build the library.")
        cache = Path(os.environ.get("SCICHECK_CACHE_DIR") or PROJECT_ROOT / ".cache" / "embeddings")
        return cls(load_corpus(path), cache_dir=cache)

    def rank(self, claim: str, top_k: int = 5,
             exclude: Collection[str] = ()) -> List[Tuple[int, float]]:
        """Merged ranking as [(paper index, score)]. exclude: doc_ids that must not appear."""
        hidden = {self._position[d] for d in exclude if d in self._position}
        words = tokenize(claim)
        return fuse(self.bm25.search(words, CANDIDATES, hidden),
                    self.dense.search(claim, CANDIDATES, hidden), top_k)

    def retrieve(self, claim: str, top_k: int = 5,
                 exclude: Collection[str] = ()) -> List[Document]:
        """The best papers for a claim, best first."""
        return [self.docs[i] for i, _ in self.rank(claim, top_k, exclude)]


def closest_sentences(claim: str, docs: Sequence[Document], idf: Optional[Dict[str, float]] = None,
                      top_n: int = 3) -> List[Tuple[Document, int]]:
    """Sentences that share the most (rare) words with the claim, as (paper, sentence number).

    Shown when there is no verdict, so the reader can look for themselves. This is not evidence.
    """
    words = set(tokenize(claim))
    scored = []
    for order, doc in enumerate(docs):
        for i, sentence in enumerate(doc.sentences):
            shared = words & set(tokenize(sentence))
            value = sum((idf or {}).get(w, 1.0) for w in shared)
            if value > 0:
                scored.append((-value, order, i, doc))
    scored.sort(key=lambda x: x[:3])
    return [(doc, i + 1) for _, _, i, doc in scored[:top_n]]
