"""上线保护的测试：限流、LLM 日预算、指标、token 校验、请求追踪头。全部离线。"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from scicheck.api import create_app                          # noqa: E402
from scicheck.guard import DailyBudget, Metrics, RateLimiter  # noqa: E402
from scicheck.pipeline import Pipeline                       # noqa: E402

CLAIM = {"claim": "他汀能降低低密度脂蛋白"}


def _pipeline(tmp_path) -> Pipeline:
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


def test_rate_limiter_blocks_then_recovers():
    now = [0.0]
    rl = RateLimiter(limit=2, window=60, clock=lambda: now[0])
    assert rl.check("a") == (True, 0)
    assert rl.check("a") == (True, 0)
    allowed, retry = rl.check("a")
    assert not allowed and retry > 0
    assert rl.check("b") == (True, 0)        # 别的客户端不受影响
    now[0] = 61.0
    assert rl.check("a") == (True, 0)        # 窗口滑过去后恢复


def test_rate_limiter_can_be_disabled():
    rl = RateLimiter(limit=0)
    assert all(rl.check("a")[0] for _ in range(100))


def test_daily_budget_resets_next_day():
    now = [0.0]
    b = DailyBudget(limit=3, clock=lambda: now[0])
    b.spend(3)
    assert not b.has_room() and b.used == 3
    now[0] = 86400.0
    assert b.has_room() and b.used == 0


def test_metrics_render_prometheus_text():
    m = Metrics()
    m.inc("scicheck_verdicts_total", label="SUPPORT", mode="rules")
    m.observe_latency(0.2)
    text = m.render()
    assert 'scicheck_verdicts_total{label="SUPPORT",mode="rules"} 1' in text
    assert 'scicheck_verify_latency_seconds_bucket{le="0.25"} 1' in text
    assert "scicheck_verify_latency_seconds_count 1" in text


def test_verify_returns_429_after_limit(tmp_path):
    app = create_app(_pipeline(tmp_path), rate_limiter=RateLimiter(limit=2))
    with TestClient(app) as c:
        assert c.post("/verify", json=CLAIM).status_code == 200
        assert c.post("/verify", json=CLAIM).status_code == 200
        r = c.post("/verify", json=CLAIM)
        assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
        assert c.get("/health").status_code == 200      # 只限 /verify，不影响健康检查


def test_request_id_and_security_headers(tmp_path):
    with TestClient(create_app(_pipeline(tmp_path))) as c:
        r = c.post("/verify", json=CLAIM, headers={"X-Request-ID": "abc123"})
        assert r.headers["x-request-id"] == "abc123" and r.json()["request_id"] == "abc123"
        assert r.headers["x-content-type-options"] == "nosniff"
        assert len(c.get("/health").headers["x-request-id"]) == 16   # 没带就自动生成


def test_metrics_endpoint_counts_verdicts(tmp_path):
    with TestClient(create_app(_pipeline(tmp_path))) as c:
        c.post("/verify", json=CLAIM)
        text = c.get("/metrics").text
        assert 'scicheck_verdicts_total{label="SUPPORT",mode="rules"} 1' in text
        assert 'scicheck_http_requests_total{path="/verify",status="200"} 1' in text
        assert "scicheck_llm_calls_total 0" in text


def test_bearer_token_required_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("SCICHECK_API_TOKEN", "s3cret")
    with TestClient(create_app(_pipeline(tmp_path))) as c:
        assert c.post("/verify", json=CLAIM).status_code == 401
        assert c.post("/verify", json=CLAIM,
                      headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.post("/verify", json=CLAIM,
                      headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_llm_budget_exhausted_falls_back_to_rules(tmp_path, monkeypatch):
    # 配了 key 但预算已用完：不调用模型，直接规则判定，并在响应里说明
    monkeypatch.setenv("SCICHECK_PROVIDER", "deepseek")
    monkeypatch.setenv("SCICHECK_API_KEY", "sk-test-not-real")
    budget = DailyBudget(limit=1)
    budget.spend(1)
    with TestClient(create_app(_pipeline(tmp_path), budget=budget)) as c:
        body = c.post("/verify", json=CLAIM).json()
        assert body["mode"] == "rules" and body["usage"]["calls"] == 0
        assert "budget" in body["budget_note"].lower()
        assert c.get("/health").json()["llm"]["calls_today"] == 1


def test_demo_page_posts_to_verify(tmp_path):
    with TestClient(create_app(_pipeline(tmp_path))) as c:
        page = c.get("/").text
        assert 'fetch("/verify"' in page and "innerHTML" not in page
