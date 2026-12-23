"""多轮查证 Agent 的离线测试：用假的 urlopen 按剧本扮演模型，不发真实请求。

覆盖：
  1. 证据够了直接下结论；
  2. 先展开上下文，再引用「展开后才看到」的句子；
  3. 引用没展示过的句子会被拒绝，反馈后改对；连续两次不通过回落规则；
  4. 重复的检索问法不执行；
  5. 轮次用完强制弃权；
  6. 模型主动弃权；
  7. 模型输出一直不合法时回落规则；
  8. 没有 key 时 agent 模式退回规则；评测脚本能统计轮次和引用通过率。
"""

from __future__ import annotations

import json

import pytest

from scicheck.agent import EvidencePool, ResearchAgent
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


def script(monkeypatch, replies):
    """按顺序回放模型每一轮的回答（用完后重复最后一条）；返回每轮看到的用户消息。"""
    seen = []

    def fake_urlopen(request, timeout=None):
        body = json.loads(request.data.decode("utf-8"))
        seen.append(body["messages"][1]["content"])
        reply = replies[min(len(seen) - 1, len(replies) - 1)]
        return _FakeResponse(reply if isinstance(reply, str) else json.dumps(reply))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return seen


@pytest.fixture()
def pipeline(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [
        {"doc_id": "t1", "title": "他汀与血脂（自建示例）",
         "sentences": ["本研究纳入两百名受试者。", "受试者随机分为两组。",
                       "研究显示他汀能降低低密度脂蛋白。", "这一下降幅度在十二周后保持稳定。",
                       "两组不良反应发生率没有差别。", "结论有待更大样本验证。"]},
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


def run(pipeline, settings, **kw):
    trace = Trace(project="scicheck", mode="agent")
    answer, trace = ResearchAgent(pipeline, settings, trace=trace, **kw).run(CLAIM)
    return answer, trace


def stages(trace):
    return [s["stage"] for s in trace.steps]


def test_answers_directly_when_evidence_is_shown(monkeypatch, pipeline, settings):
    seen = script(monkeypatch, [
        {"action": "answer", "verdict": "SUPPORT", "doc_id": "t1", "sentences": [2],
         "reason": "原句直接支持"}])
    answer, trace = run(pipeline, settings)
    assert answer.mode == "agent"
    assert answer.verdict.label == "SUPPORT"
    assert answer.doc.doc_id == "t1"
    assert [e.sid for e in answer.evidence] == [2]
    assert len(seen) == 1
    assert trace.usage["calls"] == 1
    assert "validate_citation" in stages(trace)


def test_expand_then_cite_a_sentence_only_seen_after_expanding(monkeypatch, pipeline, settings):
    _, rows = pipeline.retrieve(CLAIM, top_k=5)
    pool = EvidencePool(pipeline, CLAIM)
    pool.add_rows(rows)
    assert 4 not in pool.shown["t1"]          # 第 4 句一开始没有展示
    assert pool.validate("t1", [4])["valid"] is False

    seen = script(monkeypatch, [
        {"action": "expand", "doc_id": "t1", "sid": 2},
        {"action": "answer", "verdict": "SUPPORT", "doc_id": "t1", "sentences": [2, 4],
         "reason": "结合上下文支持"}])
    answer, trace = run(pipeline, settings)
    assert answer.verdict.label == "SUPPORT"
    assert [e.sid for e in answer.evidence] == [2, 4]
    assert answer.evidence[1].text == "两组不良反应发生率没有差别。"
    assert "expand" in stages(trace)
    assert "(4) 两组不良反应发生率没有差别。" in seen[1]     # 展开后的句子进了下一轮上下文
    assert "(4)" not in seen[0]


def test_fabricated_citation_is_rejected_then_fixed(monkeypatch, pipeline, settings):
    seen = script(monkeypatch, [
        {"action": "answer", "verdict": "SUPPORT", "doc_id": "t1", "sentences": [5], "reason": "x"},
        {"action": "answer", "verdict": "SUPPORT", "doc_id": "t1", "sentences": [2], "reason": "y"}])
    answer, trace = run(pipeline, settings)
    assert answer.mode == "agent"
    assert [e.sid for e in answer.evidence] == [2]
    assert "引用无效" in seen[1]
    checks = [s for s in trace.steps if s["stage"] == "validate_citation"]
    assert [c["ok"] for c in checks] == [False, True]


def test_two_bad_citations_fall_back_to_rules(monkeypatch, pipeline, settings):
    script(monkeypatch, [
        {"action": "answer", "verdict": "CONTRADICT", "doc_id": "nope", "sentences": [0],
         "reason": "x"}])
    answer, trace = run(pipeline, settings)
    assert answer.mode == "agent-degraded"
    assert answer.verdict.source == "rules"
    assert trace.mode == "agent-degraded"
    assert "rule_verdict" in stages(trace)


def test_repeated_search_is_blocked(monkeypatch, pipeline, settings):
    seen = script(monkeypatch, [
        {"action": "search", "query": CLAIM},              # 和原始说法一样：不执行
        {"action": "search", "query": "咖啡因 睡眠"},        # 新问法：执行
        {"action": "search", "query": "睡眠 咖啡因"},        # 换了顺序还是同一个问法：不执行
        {"action": "abstain", "reason": "没有相关证据"}])
    answer, trace = run(pipeline, settings)
    assert answer.verdict.label == "NOT_ENOUGH_INFO"
    assert stages(trace).count("search") == 1
    assert stages(trace).count("guard") == 2
    assert "已经用过" in seen[1]


def test_round_limit_forces_abstain(monkeypatch, pipeline, settings):
    queries = iter(["阿司匹林", "维生素", "胰岛素", "抗生素", "疫苗"])
    seen = []

    def fake_urlopen(request, timeout=None):
        seen.append(1)
        return _FakeResponse(json.dumps({"action": "search", "query": next(queries)}))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    answer, trace = run(pipeline, settings, max_rounds=3)
    assert len(seen) == 3                       # 不会超过轮次上限
    assert answer.verdict.label == "NOT_ENOUGH_INFO"
    assert answer.mode == "agent"
    assert "force_abstain" in stages(trace)
    assert stages(trace).count("search") == 2   # 最后一轮的 search 不再执行


def test_model_can_abstain(monkeypatch, pipeline, settings):
    script(monkeypatch, [{"action": "abstain", "reason": "句子没有提到"}])
    answer, _ = run(pipeline, settings)
    assert answer.verdict.label == "NOT_ENOUGH_INFO"
    assert answer.verdict.source == "llm"


def test_invalid_output_twice_falls_back_to_rules(monkeypatch, pipeline, settings):
    script(monkeypatch, ['{"action":"dance"}'])
    answer, trace = run(pipeline, settings)
    assert answer.mode == "agent-degraded"
    assert answer.verdict.source == "rules"


def test_bad_expand_position_gives_feedback(monkeypatch, pipeline, settings):
    seen = script(monkeypatch, [
        {"action": "expand", "doc_id": "t1", "sid": 99},
        {"action": "answer", "verdict": "SUPPORT", "doc_id": "t1", "sentences": [2], "reason": "y"}])
    answer, _ = run(pipeline, settings)
    assert answer.verdict.label == "SUPPORT"
    assert "展开失败" in seen[1]


def test_agent_mode_without_key_uses_rules(pipeline):
    ans = pipeline.answer(CLAIM, judge_mode="agent", settings=Settings(api_key=""))
    assert ans.mode == "rules"
    assert "agent" in ans.mode_note


def test_evaluate_reports_agent_stats(monkeypatch, pipeline, settings):
    script(monkeypatch, [
        {"action": "answer", "verdict": "SUPPORT", "doc_id": "t1", "sentences": [2], "reason": "y"}])
    claims = [{"claim": CLAIM, "gold_label": "SUPPORT", "gold_doc_ids": ["t1"],
               "gold_sentences": [2]}]
    res = evaluate(pipeline, claims, judge_mode="agent", settings=settings, workers=1)
    assert res["verdict"]["accuracy"] == 1.0
    assert res["judge"]["modes"] == {"agent": 1}
    assert res["agent"]["avg_rounds"] == 1.0
    assert res["agent"]["citation_pass_rate"] == 1.0
    assert res["commit"] == {"committed": 1, "correct": 1, "precision": 1.0}


def test_auto_uses_the_agent_when_a_key_is_configured(pipeline, settings, monkeypatch):
    script(monkeypatch, [{"action": "abstain", "reason": "没有证据"}])
    trace = Trace(project="scicheck")
    ans = pipeline.answer(CLAIM, settings=settings, trace=trace)   # 不传 judge_mode，走默认
    assert ans.mode == "agent"
    assert trace.mode == "agent"


def test_saved_key_file_is_ignored_in_tests():
    from scicheck.config import load_settings
    assert load_settings().available is False
