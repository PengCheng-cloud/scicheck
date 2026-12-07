"""稠密检索的测试：用一个假的编码函数代替真模型，不联网、不下载。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from scicheck.dense import DenseIndex, query_prefix_for
from scicheck.judge import LABEL_SUPPORT
from scicheck.pipeline import Pipeline

# 假的「语义」：把同义词映射到同一个维度，模拟 embedding 模型能对上同义词
_CONCEPTS = {
    "ldl": 0, "低密度脂蛋白": 0, "low-density lipoprotein": 0,
    "他汀": 1, "statin": 1,
    "咖啡": 2, "caffeine": 2,
    "睡眠": 3, "sleep": 3,
}


def fake_encoder(texts):
    """参数 texts：字符串列表。返回 (len(texts), 4) 的矩阵，每个概念占一维。"""
    mat = np.zeros((len(texts), 4), dtype=np.float32)
    for row, text in enumerate(texts):
        low = text.lower()
        for word, dim in _CONCEPTS.items():
            if word in low:
                mat[row, dim] += 1.0
    return mat


def test_dense_index_matches_synonyms():
    index = DenseIndex(["Statin therapy lowered LDL.", "Caffeine disrupts sleep."],
                       encoder=fake_encoder)
    hits = index.search("他汀 低密度脂蛋白", top_k=2)
    assert hits[0][0] == 0            # 一个英文词都没重合，照样找到第一篇
    assert hits[0][1] > 0.99
    assert index.backend in ("faiss", "numpy")


def test_dense_index_empty_query_returns_nothing():
    index = DenseIndex(["Statin therapy lowered LDL."], encoder=fake_encoder)
    assert index.search("   ") == []


def test_query_prefix_only_for_models_that_need_it():
    assert query_prefix_for("BAAI/bge-small-en-v1.5").startswith("Represent")
    assert query_prefix_for("intfloat/multilingual-e5-small") == "query: "
    assert query_prefix_for("BAAI/bge-m3") == ""


@pytest.fixture()
def tiny_corpus(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [
        {"doc_id": "t1", "title": "他汀与血脂（自建示例）",
         "sentences": ["他汀是常用降脂药。", "研究显示他汀能降低低密度脂蛋白。"]},
        {"doc_id": "t2", "title": "咖啡与睡眠（自建示例）",
         "sentences": ["咖啡因会让人更难入睡。", "摄入咖啡因后睡眠质量下降。"]},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                    encoding="utf-8")
    return path


def test_pipeline_runs_end_to_end_with_dense_retriever(tiny_corpus):
    p = Pipeline.load(tiny_corpus, retriever="dense", dense_encoder=fake_encoder)
    info = p.retriever_info()
    assert info["mode"] == "dense" and info["dim"] == 4
    ans = p.answer("他汀能降低低密度脂蛋白", judge_mode="rules")
    assert ans.doc.doc_id == "t1"
    assert ans.verdict.label == LABEL_SUPPORT
    assert ans.candidates[0].fused.in_vector


def test_pipeline_rejects_unknown_retriever(tiny_corpus):
    with pytest.raises(ValueError):
        Pipeline.load(tiny_corpus, retriever="magic")


def test_abstract_is_rebuilt_from_sentences(tiny_corpus):
    p = Pipeline.load(tiny_corpus, retriever="hash")
    assert "低密度脂蛋白" in p.doc_by_id("t1").abstract
    assert p.doc_by_id("nope") is None
