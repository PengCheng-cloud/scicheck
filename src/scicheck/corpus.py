"""论文库的加载与句子切分。

论文库就是一个 .jsonl 文件，一行一篇摘要：
    {"doc_id": "...", "title": "...", "abstract": "...",
     "sentences": ["第一句", "第二句"], "source": "scifact", "year": "2019"}

为什么提前把 sentences 存好：评测要按「第几句」对答案，如果每次现切，
切分规则一变，标准答案就对不上了。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class Document:
    doc_id: str
    title: str
    abstract: str
    sentences: List[str] = field(default_factory=list)
    source: str = ""
    year: Optional[str] = None

    @property
    def full_text(self) -> str:
        return f"{self.title}. {self.abstract}".strip()

    def context(self, sid: int, radius: int = 1) -> str:
        """返回某句前后各 radius 句，拼成一段，用来展示「原句上下文」。"""
        lo = max(0, sid - radius)
        hi = min(len(self.sentences), sid + radius + 1)
        return " ".join(self.sentences[lo:hi])


def load_corpus(path: str | Path) -> List[Document]:
    docs: List[Document] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            doc = Document(
                doc_id=str(obj["doc_id"]),
                title=obj.get("title", ""),
                abstract=obj.get("abstract", ""),
                sentences=obj.get("sentences") or [],
                source=obj.get("source", ""),
                year=obj.get("year"),
            )
            if not doc.sentences:
                doc.sentences = split_sentences(doc.abstract)
            elif not doc.abstract:
                doc.abstract = " ".join(doc.sentences)
            docs.append(doc)
    if not docs:
        raise ValueError(f"论文库是空的：{path}")
    return docs


_SENT_END = ".!?。！？；;"


def split_sentences(text: str) -> List[str]:
    """按句号/问号/感叹号/分号切句，保留句子本身。只用于没有预切分的文本。"""
    text = (text or "").strip()
    if not text:
        return []
    out, buf = [], []
    for ch in text:
        buf.append(ch)
        if ch in _SENT_END:
            s = "".join(buf).strip()
            if s:
                out.append(s)
            buf = []
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def sentence_table(docs: Sequence[Document]) -> Tuple[List[str], List[Tuple[int, int]]]:
    """把所有句子摊平，返回 (句子列表, [(文档下标, 句子下标)])。

    句子级检索用这个表；拿到结果后再按 (文档下标, 句子下标) 还原出处。
    """
    texts: List[str] = []
    where: List[Tuple[int, int]] = []
    for di, doc in enumerate(docs):
        for si, sent in enumerate(doc.sentences):
            texts.append(sent)
            where.append((di, si))
    return texts, where


def corpus_stats(docs: Sequence[Document]) -> Dict[str, object]:
    n_sent = sum(len(d.sentences) for d in docs)
    sources: Dict[str, int] = {}
    for d in docs:
        sources[d.source or "unknown"] = sources.get(d.source or "unknown", 0) + 1
    return {"documents": len(docs), "sentences": n_sent, "sources": sources}
