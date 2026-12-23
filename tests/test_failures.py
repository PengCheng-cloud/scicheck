"""If the model cannot be used, the answer is "not checked". Every case goes through POST /verify."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

import scicheck.agent
import scicheck.api
from scicheck.config import Settings

CLAIM = {"claim": "Statins lower LDL cholesterol"}
GOOD = {"action": "answer", "label": "SUPPORT", "paper": "P1", "sentences": [2], "reason": "ok"}


@pytest.fixture()
def service(library, llm, monkeypatch):
    monkeypatch.setattr(scicheck.api, "load_settings", lambda: llm.settings)
    monkeypatch.setattr(scicheck.api, "LLMClient",
                        lambda settings, take: scicheck.agent.LLMClient(settings, take=take, sleep=lambda _: None))
    with TestClient(scicheck.api.create_app(library, rate_limit=0, daily_calls=0)) as client:
        yield client


@pytest.mark.parametrize("replies, words", [
    ([401], "refused the key"),
    ([429], "busy"),
    ([500], "problem"),
    (["cut"], "connection"),
    (["broken"], "unusable answer twice"),
    ([{"action": "answer", "label": "SUPPORT", "paper": "P9", "sentences": [1]}], "unusable answer twice"),
    ([{"action": "search", "query": "a b"}, {"action": "search", "query": "c d"}, {"action": "search", "query": "e f"}, 500], "problem"),
])
def test_no_failure_returns_a_label(service, llm, replies, words):
    llm.replies = replies
    a = service.post("/verify", json=CLAIM).json()
    assert (a["status"], a["label"], a["source"]) == ("not_checked", None, None)
    assert words in a["reason"]


def test_no_key(service, monkeypatch):
    monkeypatch.setattr(scicheck.api, "load_settings", lambda: Settings("http://x", "m"))
    a = service.post("/verify", json=CLAIM).json()
    assert a["status"] == "not_checked" and "no API key" in a["reason"] and a["closest"] and a["calls"] == 0


def test_a_slow_model_is_stopped(service, llm, monkeypatch):
    monkeypatch.setattr(scicheck.agent.check_claim, "__kwdefaults__", None)
    real = scicheck.agent.check_claim
    monkeypatch.setattr(scicheck.api, "check_claim", lambda c, lib, cl: real(c, lib, cl, time_limit=0.6))
    llm.replies = ["slow"]
    began = time.monotonic()
    a = service.post("/verify", json=CLAIM).json()
    assert a["status"] == "not_checked" and "time limit" in a["reason"]
    assert time.monotonic() - began < 2.6


@pytest.mark.parametrize("first", [429, 503, "cut", "broken"])
def test_one_hiccup_is_not_a_failure(service, llm, first):
    llm.replies = [first, GOOD]
    assert service.post("/verify", json=CLAIM).json()["label"] == "SUPPORT"


def test_the_daily_budget_holds_with_50_parallel_requests(library, llm, monkeypatch):
    monkeypatch.setattr(scicheck.api, "load_settings", lambda: llm.settings)
    llm.replies = [GOOD]
    with TestClient(scicheck.api.create_app(library, rate_limit=0, daily_calls=20)) as client:
        with ThreadPoolExecutor(50) as pool:
            answers = list(pool.map(lambda _: client.post("/verify", json=CLAIM).json(), range(50)))
    assert len(llm.prompts) == 20
    assert sorted(a["status"] for a in answers) == ["checked"] * 20 + ["not_checked"] * 30


def test_the_key_is_sent_only_in_the_header(service, llm):
    llm.replies = [GOOD]
    r = service.post("/verify", json=CLAIM)
    assert llm.keys == ["Bearer test-key"]
    assert "test-key" not in r.text and "test-key" not in service.get("/health").text and "test-key" not in llm.prompts[0]
