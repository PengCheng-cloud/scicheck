"""离线降级测试：没有 key 时走规则兜底，trace 如实记录 token 用量为 0。

不发起任何真实网络请求；需要「模型」时用 monkeypatch 伪造 urlopen。
"""

from __future__ import annotations

import http.client
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scicheck.config import Settings              # noqa: E402
from scicheck.llm_client import LLMClient         # noqa: E402
from scicheck.pipeline import Pipeline            # noqa: E402
from scicheck.trace import Trace                  # noqa: E402

CLAIM = "他汀能降低低密度脂蛋白"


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


@pytest.fixture()
def offline_settings():
    return Settings(
        provider="openai",
        base_url="https://example.invalid/v1",
        model="test-model",
        api_key="",
    )


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_offline_auto_equals_rules(tiny_corpus, offline_settings, monkeypatch):
    calls = {"n": 0}

    def fake_urlopen(*args, **kwargs):
        calls["n"] += 1
        raise AssertionError("离线模式不应发起网络请求")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    p = Pipeline.load(tiny_corpus)
    auto = p.answer(CLAIM, judge_mode="auto", settings=offline_settings)
    rules = p.answer(CLAIM, judge_mode="rules", settings=offline_settings)

    assert auto.mode == "rules"
    assert calls["n"] == 0
    assert auto.verdict.label == rules.verdict.label
    assert auto.verdict.confidence == rules.verdict.confidence
    assert auto.verdict.reason == rules.verdict.reason
    assert [(e.sid, e.text) for e in auto.evidence] == [(e.sid, e.text) for e in rules.evidence]
    assert auto.doc is not None and auto.doc.doc_id == rules.doc.doc_id


def test_offline_writes_trace(tiny_corpus, offline_settings, tmp_path):
    p = Pipeline.load(tiny_corpus)
    trace = Trace(project="scicheck")
    ans = p.answer(CLAIM, judge_mode="auto", settings=offline_settings, trace=trace)
    path = trace.write(tmp_path / "trace.json", result=ans.to_dict())

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["project"] == "scicheck"
    assert data["mode"] == "rules"
    assert data["degraded"] is False
    assert data["usage"]["calls"] == 0
    assert data["usage"]["total_tokens"] == 0
    stages = {step["stage"] for step in data["steps"]}
    assert {"retrieve", "rule_verdict"} <= stages
    assert data["result"]["verdict"]["label"]


def test_client_retries_on_429_then_succeeds(monkeypatch):
    settings = Settings(
        provider="openai", base_url="https://example.invalid/v1",
        model="test-model", api_key="test-key", max_retries=2,
    )
    calls = {"n": 0}

    def fake_urlopen(request, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(
                request.full_url, 429, "Too Many Requests", None,
                io.BytesIO(b'{"error": "rate limited"}'),
            )
        return _FakeResponse({
            "model": "test-model",
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = LLMClient(settings, sleep=lambda _seconds: None)
    result = client.chat([{"role": "user", "content": "hi"}], json_mode=True)

    assert calls["n"] == 2
    assert result.text == '{"ok": true}'
    assert result.total_tokens == 15
    assert client.calls == 1
    assert client.prompt_tokens == 10
    assert client.completion_tokens == 5


def test_invalid_json_falls_back_to_rules(tiny_corpus, monkeypatch):
    settings = Settings(
        provider="openai", base_url="https://example.invalid/v1",
        model="test-model", api_key="test-key", max_retries=0, max_steps=4,
    )

    def fake_urlopen(request, timeout=None):
        return _FakeResponse({
            "choices": [{"message": {"content": "我觉得这个说法不太对"}}],
        })

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    p = Pipeline.load(tiny_corpus)
    trace = Trace(project="scicheck")
    ans = p.answer(CLAIM, judge_mode="llm", settings=settings, trace=trace)
    rules = p.answer(CLAIM, judge_mode="rules", settings=settings)

    assert trace.degraded is True
    assert trace.mode == "llm-degraded"
    assert ans.verdict.label == rules.verdict.label
    assert ans.verdict.reason == rules.verdict.reason
    assert trace.usage["calls"] == 3


class _CutResponse(_FakeResponse):
    """模拟中转站：声明的长度比实际多，read() 抛 IncompleteRead。keep 是实际收到的比例。"""

    def __init__(self, payload, keep=1.0):
        super().__init__(payload)
        self._keep = keep

    def read(self):
        raw = super().read()
        raise http.client.IncompleteRead(raw[:int(len(raw) * self._keep)], 5)


def _client():
    return LLMClient(Settings(provider="deepseek", base_url="https://example.invalid/v1",
                              model="test-model", api_key="test-key", max_retries=1),
                     sleep=lambda _seconds: None)


def test_wrong_content_length_but_complete_json_is_used(monkeypatch):
    reply = {"choices": [{"message": {"content": "ok"}}]}
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: _CutResponse(reply))
    client = _client()
    assert client.chat([{"role": "user", "content": "hi"}]).text == "ok"
    assert client.attempts == 1


def test_truncated_answer_is_retried(monkeypatch):
    reply = {"choices": [{"message": {"content": "ok"}}]}
    replies = [_CutResponse(reply, keep=0.5), _FakeResponse(reply)]
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: replies.pop(0))
    client = _client()
    assert client.chat([{"role": "user", "content": "hi"}]).text == "ok"
    assert client.attempts == 2
