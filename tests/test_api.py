"""FastAPI 接口测试：用 TestClient 在进程内调用，不开端口、不联网。"""

from __future__ import annotations

import json

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from scicheck.api import create_app          # noqa: E402
from scicheck.pipeline import Pipeline       # noqa: E402


@pytest.fixture()
def client(tmp_path):
    path = tmp_path / "corpus.jsonl"
    rows = [
        {"doc_id": "t1", "title": "他汀与血脂（自建示例）",
         "sentences": ["他汀是常用降脂药。", "研究显示他汀能降低低密度脂蛋白。"]},
        {"doc_id": "t2", "title": "咖啡与睡眠（自建示例）",
         "sentences": ["咖啡因会让人更难入睡。", "摄入咖啡因后睡眠质量下降。"]},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
                    encoding="utf-8")
    app = create_app(Pipeline.load(path, retriever="hash"))
    with TestClient(app) as c:
        yield c


def test_health_reports_corpus_and_modes(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["documents"] == 2 and body["sentences"] == 4
    assert body["retriever"]["mode"] == "hash"
    assert body["llm"]["available"] is False


def test_verify_returns_verdict_with_cited_sentence(client):
    r = client.post("/verify", json={"claim": "他汀能降低低密度脂蛋白"})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"]["label"] == "SUPPORT"
    assert body["document"]["doc_id"] == "t1"
    assert body["evidence"][0]["sentence_no"] == 2
    assert body["usage"]["calls"] == 0            # 离线：没有调用任何模型
    assert "trace" not in body and body["latency_ms"] >= 0


def test_verify_can_include_trace(client):
    body = client.post("/verify", json={"claim": "他汀能降低低密度脂蛋白",
                                        "include_trace": True}).json()
    stages = [s["stage"] for s in body["trace"]["steps"]]
    assert stages == ["retrieve", "rule_verdict"]


def test_verify_abstains_on_unrelated_claim(client):
    body = client.post("/verify", json={"claim": "火星上的重力对植物生长的影响"}).json()
    assert body["verdict"]["label"] == "NOT_ENOUGH_INFO"


def test_verify_rejects_bad_input(client):
    assert client.post("/verify", json={"claim": ""}).status_code == 422
    assert client.post("/verify", json={"claim": "   "}).status_code == 422
    assert client.post("/verify", json={"claim": "x", "top_k": 0}).status_code == 422


def test_document_lookup(client):
    body = client.get("/documents/t2").json()
    assert [s["sentence_no"] for s in body["sentences"]] == [1, 2]
    assert client.get("/documents/missing").status_code == 404


def test_legacy_page_still_served(client):
    assert "<html" in client.get("/").text
    assert client.get("/api", params={"claim": "他汀能降低低密度脂蛋白"}).json()["verdict"]
