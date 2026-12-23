"""Search by meaning: a small embedding model plus a FAISS index.

Every paper (title + abstract) becomes a vector of 384 numbers. Texts with a
similar meaning get similar vectors, even when they use different words.
The vectors have length 1, so their inner product is the cosine similarity.
FAISS compares the claim with every paper exactly; for 5,183 papers that takes
less than a millisecond, so no approximate index is needed.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Callable, Collection, List, Optional, Sequence, Tuple

import numpy as np

if sys.platform == "darwin":
    # On macOS torch and faiss both bring an OpenMP library; allow both to load.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"      # fixed, so results can be repeated
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # from the model card

Encoder = Callable[[Sequence[str]], np.ndarray]


class DenseIndex:
    """texts: one text per paper. encoder: replaces the real model in tests."""

    def __init__(self, texts: Sequence[str], cache_dir: Optional[Path] = None,
                 encoder: Optional[Encoder] = None):
        import faiss

        if sys.platform == "darwin":
            faiss.omp_set_num_threads(1)
        self._encoder = encoder
        self._model = None
        vectors = self._load_or_encode(list(texts), cache_dir)
        self.size = len(vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def load_model(self) -> None:
        """Load the model now instead of during the first request."""
        if self._encoder is None and self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(MODEL, revision=REVISION)

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._encoder is not None:
            vectors = np.asarray(self._encoder(list(texts)), dtype=np.float32)
            return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
        self.load_model()
        return np.asarray(self._model.encode(
            list(texts), batch_size=32, convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=len(texts) > 500), dtype=np.float32)

    def _load_or_encode(self, texts: List[str], cache_dir: Optional[Path]) -> np.ndarray:
        if cache_dir is None or self._encoder is not None:
            return self._encode(texts)
        key = hashlib.sha1("\0".join([MODEL, REVISION, *texts]).encode("utf-8")).hexdigest()[:16]
        path = Path(cache_dir) / f"{key}.npy"
        if path.exists():
            return np.load(path)
        vectors = self._encode(texts)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f"{key}.{os.getpid()}.npy")
            np.save(temporary, vectors)
            os.replace(temporary, path)              # so a half-written file never has the final name
        except OSError:
            pass                       # read-only disk (for example AWS Lambda): work without a cache
        return vectors

    def search(self, claim: str, top_k: int,
               exclude: Collection[int] = ()) -> List[Tuple[int, float]]:
        """Return [(paper index, cosine similarity)], best first."""
        query = self._encode([QUERY_PREFIX + claim])
        k = min(top_k + len(exclude), self.size)
        scores, ids = self.index.search(query, k)
        hits = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0 and i not in exclude]
        return hits[:top_k]
