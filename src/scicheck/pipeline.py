"""The library: all papers, the two search indexes, and the statistics of all sentences.

    claim -> words   -> BM25 top 20  \
                                      merge -> best papers
    claim -> vector  -> FAISS top 20 /
"""

from __future__ import annotations

import hashlib
import math
import os
from collections import Counter
from pathlib import Path
from typing import Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .bm25 import BM25Index
from .config import PROJECT_ROOT
from .corpus import Document, load_corpus
from .dense import MODEL, REVISION, DenseIndex, Encoder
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
        self._start = np.cumsum([0] + [len(d.sentences) for d in self.docs])     # first sentence of each paper
        self._cache_dir, self._vectors = cache_dir, None
        # How rare is a word among all sentences? Used to score single sentences.
        sentences = [tokenize(s) for d in self.docs for s in d.sentences]
        seen = Counter(w for s in sentences for w in set(s))
        n = len(sentences)
        self._sentence_idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in seen.items()}
        self._sentence_length = sum(map(len, sentences)) / max(1, n)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Pipeline":
        path = Path(path or os.environ.get("SCICHECK_CORPUS") or DEFAULT_CORPUS)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run 'make data' to build the library.")
        cache = Path(os.environ.get("SCICHECK_CACHE_DIR") or PROJECT_ROOT / ".cache" / "embeddings")
        return cls(load_corpus(path), cache_dir=cache)

    # ---------------------------------------------------------------- sentences

    def sentence_bm25(self, tokens: Sequence[Sequence[str]]) -> BM25Index:
        """BM25 over a few sentences, with the word statistics of the whole library."""
        index = BM25Index(tokens)
        unknown = max(self._sentence_idf.values(), default=1.0)
        index.idf = {w: self._sentence_idf.get(w, unknown) for w in index.idf}
        index.avg_length = self._sentence_length or 1.0
        return index

    def _vector_file(self) -> Optional[Path]:
        if self._cache_dir is None:
            return None
        key = hashlib.sha1("\0".join([MODEL, REVISION, *(d.full_text for d in self.docs)]).encode("utf-8")).hexdigest()[:16]
        return Path(self._cache_dir) / f"sentences-{key}.npy"

    def prepare_sentences(self) -> None:
        """Encode all sentences once, alone and with their title, and keep them on disk (about 70 MB for SciFact)."""
        path = self._vector_file()
        alone = self.dense.encode([s for d in self.docs for s in d.sentences])
        titled = self.dense.encode([f"{d.title}. {s}" for d in self.docs for s in d.sentences])
        self._vectors = np.stack([alone, titled]).astype(np.float16)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f"{path.stem}.{os.getpid()}.npy")
            np.save(temporary, self._vectors)
            os.replace(temporary, path)

    def sentence_vectors(self, pool: Sequence[Tuple[Document, int]]) -> Tuple[np.ndarray, np.ndarray]:
        """Vectors of these sentences, alone and with title. Prepared ones are read, others are made now."""
        if self._vectors is None:
            path = self._vector_file()
            self._vectors = np.load(path, mmap_mode="r") if path and path.exists() else False
        places = [self._position.get(d.doc_id) for d, _ in pool]
        known = self._vectors is not False and all(p is not None and self.docs[p] is d for p, (d, _) in zip(places, pool))
        if known:
            rows = [self._start[p] + n - 1 for p, (_, n) in zip(places, pool)]
            return np.asarray(self._vectors[0][rows], np.float32), np.asarray(self._vectors[1][rows], np.float32)
        both = self.dense.encode([d.sentences[n - 1] for d, n in pool] + [f"{d.title}. {d.sentences[n - 1]}" for d, n in pool])
        return both[:len(pool)], both[len(pool):]

    # ---------------------------------------------------------------- papers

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
