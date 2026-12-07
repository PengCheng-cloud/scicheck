"""基础测试：只覆盖“最容易改坏、坏了又不明显”的几处。

    python -m pytest -q

这些测试不检查准确率（准确率在评测脚本里看），只检查规则是否符合设计。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.bm25 import BM25Index          # noqa: E402
from scicheck.corpus import Document, load_corpus, split_sentences  # noqa: E402
from scicheck.hybrid import fuse             # noqa: E402
from scicheck.judge import (JudgeParams, LABEL_CONTRADICT, LABEL_NEI,  # noqa: E402
                            LABEL_SUPPORT, decide)
from scicheck.locate import Evidence, select_evidence  # noqa: E402
from scicheck.pipeline import Pipeline       # noqa: E402
from scicheck.polarity import analyze        # noqa: E402
from scicheck.tokenize import tokenize       # noqa: E402


# ---------------------------------------------------------------- 分词
def test_tokenize_english_stems_inflections():
    toks = tokenize("Reduced LDL levels were lower")
    assert "reduc" in toks and "reduced" not in toks
    assert "level" in toks and "levels" not in toks


def test_tokenize_chinese_keeps_bigrams():
    toks = tokenize("低密度脂蛋白")
    assert "低" in toks and "密" in toks
    assert "低密" in toks and "密度" in toks and "脂蛋" in toks


# ---------------------------------------------------------------- BM25
def test_bm25_ranks_matching_document_first():
    docs = [
        tokenize("statins lower ldl cholesterol"),
        tokenize("ldl levels and coffee intake"),
        tokenize("exercise reduces blood pressure"),
    ]
    idx = BM25Index(docs)
    hits = idx.search(tokenize("statins ldl"), top_k=3)
    assert hits[0][0] == 0
    assert hits[0][1] > hits[1][1]
    assert all(i != 2 for i, _ in hits)


def test_bm25_unknown_term_scores_zero():
    idx = BM25Index([tokenize("alpha beta"), tokenize("gamma delta")])
    assert idx.score(["zzzz"], 0) == 0.0


# ---------------------------------------------------------------- 合并
def test_fuse_both_routes_beats_single_route():
    bm25_hits = [(0, 5.0), (1, 4.0)]
    vec_hits = [(0, 0.9), (2, 0.8)]
    fused = fuse(bm25_hits, vec_hits, top_k=3)
    assert fused[0].doc_idx == 0
    assert fused[0].reason == "两路都命中"
    assert fused[0].score > fused[1].score


def test_fuse_is_monotonic_in_weight():
    """同一路分数更高，合并分不应该更低（防止归一化写反）。"""
    fused = fuse([(0, 10.0), (1, 1.0)], [(0, 0.0)], top_k=2)
    score_of = {h.doc_idx: h.score for h in fused}
    assert score_of[0] > score_of[1]


# ---------------------------------------------------------------- 方向判断
def test_polarity_up_and_down():
    assert analyze("他汀类药物降低了低密度脂蛋白").direction == "down"
    assert analyze("低密度脂蛋白显著升高").direction == "up"


def test_polarity_no_effect():
    pol = analyze("益生菌对肠道菌群没有明显影响")
    assert pol.no_effect is True


def test_polarity_negation():
    pol = analyze("没有证据表明他汀能降低低密度脂蛋白")
    assert pol.negated is True


# ---------------------------------------------------------------- 证据句定位
def _doc_and_index():
    doc = Document(
        doc_id="d1",
        title="示例",
        abstract="背景：他汀是常用药。结果：他汀使低密度脂蛋白降低了 39%。",
        sentences=["背景：他汀是常用药。", "结果：他汀使低密度脂蛋白降低了 39%。"],
        source="test",
    )
    docs = [doc]
    sent_texts = doc.sentences
    sent_where = [(0, 0), (0, 1)]
    sent_tokens = [tokenize(t) for t in sent_texts]
    sent_index = BM25Index(sent_tokens)
    return doc, docs, sent_texts, sent_where, sent_tokens, sent_index, sent_index.idf


def test_select_evidence_prefers_conclusion_sentence():
    doc, docs, texts, where, toks, idx, idf = _doc_and_index()
    evs = select_evidence(
        0, docs, texts, where, toks, idx,
        tokenize("他汀能降低低密度脂蛋白"), idf,
        claim_text="他汀能降低低密度脂蛋白",
    )
    assert evs[0].sid == 1
    assert "39%" in evs[0].text


# ---------------------------------------------------------------- 判定与弃权
def _ev(text, sid=0, score=0.8, cov=0.9):
    return Evidence(doc_idx=0, sid=sid, text=text, score=score,
                    coverage=cov, polarity=analyze(text))


def test_judge_support_when_direction_matches():
    v = decide("他汀能降低低密度脂蛋白", [_ev("他汀使低密度脂蛋白降低了 39%")], 0.8)
    assert v.label == LABEL_SUPPORT


def test_judge_contradict_when_direction_opposite():
    v = decide("他汀能降低低密度脂蛋白", [_ev("他汀使低密度脂蛋白升高了")], 0.8)
    assert v.label == LABEL_CONTRADICT


def test_judge_abstains_on_low_coverage():
    v = decide("阿尔茨海默病的发病机制", [_ev("他汀降低胆固醇", cov=0.1)], 0.8)
    assert v.label == LABEL_NEI


def test_judge_abstains_when_no_evidence():
    v = decide("随便一句话", [], 0.0)
    assert v.label == LABEL_NEI


def test_judge_abstains_when_number_missing():
    v = decide("他汀能让低密度脂蛋白降低 60%", [_ev("他汀使低密度脂蛋白降低 30%")], 0.8)
    assert v.label == LABEL_NEI


# ---------------------------------------------------------------- 端到端
@pytest.fixture()
def tiny_corpus(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [
        {
            "doc_id": "t1",
            "title": "他汀与血脂（自建示例）",
            "abstract": "他汀是常用降脂药。研究显示他汀能降低低密度脂蛋白。",
            "sentences": ["他汀是常用降脂药。", "研究显示他汀能降低低密度脂蛋白。"],
            "source": "selfbuilt-test",
        },
        {
            "doc_id": "t2",
            "title": "咖啡与睡眠（自建示例）",
            "abstract": "咖啡因会让人更难入睡。摄入咖啡因后睡眠质量下降。",
            "sentences": ["咖啡因会让人更难入睡。", "摄入咖啡因后睡眠质量下降。"],
            "source": "selfbuilt-test",
        },
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                    encoding="utf-8")
    return path


def test_pipeline_end_to_end(tiny_corpus):
    p = Pipeline.load(tiny_corpus)
    ans = p.answer("他汀能降低低密度脂蛋白", judge_mode="rules")
    assert ans.doc is not None and ans.doc.doc_id == "t1"
    assert ans.verdict.label == LABEL_SUPPORT
    assert ans.evidence and ans.evidence[0].sid == 1
    assert ans.evidence_context()


def test_pipeline_abstains_on_unrelated_claim(tiny_corpus):
    p = Pipeline.load(tiny_corpus)
    ans = p.answer("火星上的重力对植物生长的影响", judge_mode="rules")
    assert ans.verdict.label == LABEL_NEI


def test_pipeline_serializes_to_json(tiny_corpus):
    p = Pipeline.load(tiny_corpus)
    ans = p.answer("咖啡因会降低睡眠质量", judge_mode="rules")
    data = ans.to_dict()
    json.dumps(data, ensure_ascii=False)
    assert data["verdict"]["label"] in (LABEL_SUPPORT, LABEL_NEI)
    assert data["evidence"][0]["context"]


def test_split_sentences_handles_chinese_punctuation():
    parts = split_sentences("第一句。第二句！第三句？")
    assert len(parts) == 3


def test_load_corpus_rejects_empty(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_corpus(path)
