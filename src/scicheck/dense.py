"""稠密向量检索：真正的神经网络 embedding + FAISS。

和 vector.py（哈希词袋）的区别：
  - vector.py 只是在「数词」，「LDL 下降」和「低密度脂蛋白降低」对不上；
  - 这里用预训练的句向量模型（默认 BAAI/bge-small-en-v1.5），意思相近的句子
    向量也相近，不要求用词相同。

流程：
  1. 建库：把每篇「标题 + 摘要」编码成一个向量，做 L2 归一化；
  2. 向量存进 FAISS 的内积索引（归一化后的内积 = 余弦相似度）；
  3. 查询：把说法编码成向量，取内积最大的 top_k 篇。

论文库的向量会缓存到 .cache/embeddings/ 下（按 模型名 + 文本内容 的哈希命名），
第二次启动直接读盘，不用重新编码。

依赖是可选的：没装 sentence-transformers 时 ``is_available()`` 返回 False，
Pipeline 会自动退回哈希向量，整条链路照常离线可跑。
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

if sys.platform == "darwin":
    # macOS 上 torch 和 faiss 各带一份 OpenMP 库，同时加载会直接报
    # 「OMP: Error #15」退出；这个开关允许两份共存。
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge 的英文 v1.5 系列建议给「查询」加这句指令，文档不加
BGE_EN_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

Encoder = Callable[[Sequence[str]], np.ndarray]


def is_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except Exception:
        return False
    return True


def query_prefix_for(model_name: str) -> str:
    name = model_name.lower()
    if "bge" in name and "-en" in name:
        return BGE_EN_QUERY_PREFIX
    if "e5" in name:
        return "query: "
    return ""


def passage_prefix_for(model_name: str) -> str:
    return "passage: " if "e5" in model_name.lower() else ""


def _normalize(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class DenseIndex:
    """稠密向量索引。

    参数：
        texts       要入库的文本列表（一篇论文一条）
        model_name  sentence-transformers 模型名
        cache_dir   向量缓存目录；None 表示不缓存
        encoder     可注入的编码函数（texts -> 矩阵），测试时用它代替真模型
    """

    def __init__(
        self,
        texts: Sequence[str],
        model_name: str = DEFAULT_MODEL,
        cache_dir: Optional[Path] = None,
        encoder: Optional[Encoder] = None,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self._encoder = encoder
        self._model = None
        self._query_cache: dict = {}   # 同一句说法只编码一次（评测里同一句会查好几遍）
        self.query_prefix = "" if encoder else query_prefix_for(model_name)
        self.passage_prefix = "" if encoder else passage_prefix_for(model_name)

        self.vectors = self._load_or_encode(list(texts), cache_dir)
        self.dim = int(self.vectors.shape[1]) if len(self.vectors) else 0
        self.backend = "numpy"
        self._faiss = None
        try:
            import faiss

            if sys.platform == "darwin":
                faiss.omp_set_num_threads(1)   # 同上：避免两份 OpenMP 抢线程导致崩溃
            index = faiss.IndexFlatIP(self.dim)
            index.add(self.vectors)
            self._faiss = index
            self.backend = "faiss"
        except Exception:
            self._faiss = None  # 没装 faiss 就用 numpy 矩阵乘法，结果一样

    # ------------------------------------------------------------------
    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._encoder is not None:
            return _normalize(self._encoder(list(texts)))
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        vecs = self._model.encode(
            list(texts), batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=len(texts) > 500,
        )
        return np.asarray(vecs, dtype=np.float32)

    def _load_or_encode(self, texts: List[str], cache_dir: Optional[Path]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        path = None
        if cache_dir is not None and self._encoder is None:
            h = hashlib.sha1(self.model_name.encode("utf-8"))
            for t in texts:
                h.update(b"\x00")
                h.update(t.encode("utf-8"))
            path = Path(cache_dir) / f"{h.hexdigest()[:16]}.npy"
            if path.exists():
                try:
                    vecs = np.load(path)
                    if vecs.shape[0] == len(texts):
                        return np.ascontiguousarray(vecs, dtype=np.float32)
                except Exception:
                    pass
        vecs = self._encode([self.passage_prefix + t for t in texts])
        vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, vecs)
            except OSError:
                pass
        return vecs

    # ------------------------------------------------------------------
    def embed_query(self, text: str) -> np.ndarray:
        hit = self._query_cache.get(text)
        if hit is not None:
            return hit
        vec = self._encode([self.query_prefix + text])[0]
        if len(self._query_cache) >= 2048:
            self._query_cache.clear()
        self._query_cache[text] = vec
        return vec

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """返回 [(文档下标, 余弦相似度)]，按相似度从高到低。"""
        if not query.strip() or not len(self.vectors):
            return []
        qv = self.embed_query(query).reshape(1, -1)
        k = min(top_k, len(self.vectors))
        if self._faiss is not None:
            scores, idx = self._faiss.search(qv, k)
            return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        sims = self.vectors @ qv[0]
        order = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in order]

    def similarity(self, query: str, texts: Sequence[str]) -> List[float]:
        """说法和一组句子逐个算余弦相似度（证据句打分用，不走索引）。"""
        if not texts:
            return []
        qv = self.embed_query(query)
        mat = self._encode([self.passage_prefix + t for t in texts])
        return [float(x) for x in (mat @ qv)]


def default_cache_dir(project_root: Path) -> Path:
    return Path(os.environ.get("SCICHECK_CACHE_DIR") or project_root / ".cache" / "embeddings")
