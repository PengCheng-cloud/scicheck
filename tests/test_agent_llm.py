"""Agent（大模型）路径的测试：用假的 urlopen 扮演模型，不发真实请求。

覆盖三件事：
  1. 正常路径：plan -> judge -> 引用校验通过；
  2. 模型编造了不存在的引用：把错误反馈给它，重试一次后改对；
  3. 模型要求改写问法：会多做一次检索；
  以及评测脚本的 --judge llm 路径能跑通并统计 token。
"""

from __future__ import annotations

import json

import pytest

from scicheck.config import Settings
from scicheck.evaluate import evaluate
from scicheck.pipeline import Pipeline
from scicheck.trace import Trace

CLAIM = "他汀能降低低密度脂蛋白"


class _FakeResponse:
    def __init__(self, content: str):
        self._payload = {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def scripted_llm(monkeypatch, plan_replies, judge_replies):
    """按顺序回放模型的回答。

    参数：
        plan_replies   调度（plan）那一步依次返回的 JSON 字符串
        judge_replies  判定（judge）那一步依次返回的 JSON 字符串（用完后重复最后一条）
    返回 seen：记录每次请求里用户消息的列表，方便断言「反馈有没有传回模型」。
    """
    seen = {"plan": [], "judge": []}

    def fake_urlopen(request, timeout=None):
        body = json.loads(request.data.decode("utf-8"))
        system, user = body["messages"][0]["content"], body["messages"][1]["content"]
        kind = "plan" if "调度者" in system else "judge"
        seen[kind].append(user)
        replies = plan_replies if kind == "plan" else judge_replies
        idx = min(len(seen[kind]) - 1, len(replies) - 1)
        return _FakeResponse(replies[idx])

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return seen


@pytest.fixture()
def pipeline(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [
        {"doc_id": "t1", "title": "他汀与血脂（自建示例）",
         "sentences": ["他汀是常用降脂药。", "研究显示他汀能降低低密度脂蛋白。"]},
        {"doc_id": "t2", "title": "咖啡与睡眠（自建示例）",
         "sentences": ["咖啡因会让人更难入睡。", "摄入咖啡因后睡眠质量下降。"]},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                    encoding="utf-8")
    return Pipeline.load(path, retriever="hash")


@pytest.fixture()
def settings():
    return Settings(provider="deepseek", base_url="https://example.invalid/v1",
                    model="test-model", api_key="test-key", max_retries=0, max_steps=4)


GOOD = '{"verdict":"SUPPORT","doc_id":"t1","sentences":[1],"reason":"原文明确说降低"}'
HALLUCINATED = '{"verdict":"SUPPORT","doc_id":"t9","sentences":[7],"reason":"编的"}'


def test_llm_verdict_with_valid_citation(pipeline, settings, monkeypatch):
    scripted_llm(monkeypatch, ['{"action":"judge"}'], [GOOD])
    trace = Trace()
    ans = pipeline.answer(CLAIM, judge_mode="llm", settings=settings, trace=trace)

    assert ans.mode == "llm" and ans.verdict.source == "llm"
    assert ans.verdict.label == "SUPPORT"
    assert ans.doc.doc_id == "t1" and [e.sid for e in ans.evidence] == [1]
    assert [s["stage"] for s in trace.steps] == ["retrieve", "plan", "judge", "validate_citation"]
    assert trace.usage == {"calls": 2, "prompt_tokens": 200,
                           "completion_tokens": 40, "total_tokens": 240}


def test_hallucinated_citation_is_rejected_then_corrected(pipeline, settings, monkeypatch):
    seen = scripted_llm(monkeypatch, ['{"action":"judge"}'], [HALLUCINATED, GOOD])
    trace = Trace()
    ans = pipeline.answer(CLAIM, judge_mode="llm", settings=settings, trace=trace)

    checks = [s for s in trace.steps if s["stage"] == "validate_citation"]
    assert [c["ok"] for c in checks] == [False, True]     # 第一次被拦下，第二次通过
    assert "t9" in seen["judge"][1]                       # 错误原因确实反馈给了模型
    assert ans.mode == "llm" and ans.doc.doc_id == "t1"


def test_hallucinated_citation_twice_falls_back_to_rules(pipeline, settings, monkeypatch):
    scripted_llm(monkeypatch, ['{"action":"judge"}'], [HALLUCINATED])
    trace = Trace()
    ans = pipeline.answer(CLAIM, judge_mode="llm", settings=settings, trace=trace)

    assert ans.mode == "llm-degraded" and trace.degraded
    assert ans.verdict.source == "rules"                  # 结论来自规则，不采信编造的引用
    assert ans.doc.doc_id == "t1"


def test_plan_can_rewrite_the_query(pipeline, settings, monkeypatch):
    scripted_llm(monkeypatch,
                 ['{"action":"rewrite","query":"他汀 低密度脂蛋白 降低"}'], [GOOD])
    trace = Trace()
    pipeline.answer("那种降脂药管用吗", judge_mode="llm", settings=settings, trace=trace)
    assert "rewrite_query" in [s["stage"] for s in trace.steps]


def test_evaluate_with_llm_judge_counts_modes_and_tokens(pipeline, settings, monkeypatch):
    scripted_llm(monkeypatch, ['{"action":"judge"}'], [GOOD])
    claims = [{"claim_id": "c1", "claim": CLAIM, "gold_label": "SUPPORT",
               "gold_doc_ids": ["t1"], "gold_sentences": [1]}]
    res = evaluate(pipeline, claims, judge_mode="llm", settings=settings, workers=2)

    assert res["verdict"]["accuracy"] == 1.0
    assert res["judge"]["modes"] == {"llm": 1}
    assert res["judge"]["usage"]["total_tokens"] == 240
    assert res["evidence_sentence"]["hit_rate"] == 1.0


def test_evaluate_rules_mode_never_calls_the_model(pipeline, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("规则模式不应该发任何网络请求")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    monkeypatch.setenv("SCICHECK_API_KEY", "should-be-ignored")
    claims = [{"claim_id": "c1", "claim": CLAIM, "gold_label": "SUPPORT",
               "gold_doc_ids": ["t1"], "gold_sentences": [1]}]
    res = evaluate(pipeline, claims, judge_mode="rules")
    assert res["judge"]["usage"]["calls"] == 0
