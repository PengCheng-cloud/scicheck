"""If the model cannot be used, the answer is "not checked". Every case goes through POST /verify."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

import scicheck.agent
import scicheck.api
from scicheck.config import PRESETS, Settings, load_settings

CLAIM = {"claim": "Statins lower LDL cholesterol"}
GRADES = [{"id": "S1", "says": "supports", "why": "ok"}]
GOOD = {"grades": GRADES, "next": {"action": "answer", "label": "SUPPORT", "ids": ["S1"], "opposite": "Garlic prevents infections"}}
LOOK = {"grades": [], "next": {"action": "look_around", "id": "S1"}}
ONE_PAPER = {**CLAIM, "papers": [{"text": "Statins lower LDL."}]}         # no other paper, so no counter-check: one call


def search(query):
    return {"grades": [], "next": {"action": "search", "query": query}}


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
    (["cut"], "incomplete answer"),
    (["broken"], "unusable answer twice"),
    ([("raw", None)], "unusable answer twice"),
    ([("body", {"error": {"message": "no credit"}})], "incomplete answer"),
    ([("lost", GOOD)], "did not pass on the whole question"),
    ([("raw", [{"type": "text", "text": "{}"}])], "unusable answer twice"),
    ([{"grades": GRADES}], "unusable answer twice"),
    ([{"grades": GRADES, "next": {"action": "answer", "label": "SUPPORT", "ids": ["S²"]}}], "unusable answer twice"),
    ([{"grades": [], "next": {"action": "answer", "label": "SUPPORT", "ids": ["S1"]}}], "unusable answer twice"),
    ([{"action": "answer", "label": "SUPPORT", "paper": "P1", "sentences": [1]}], "unusable answer twice"),
    ([LOOK, search("green tea weight"), 500], "problem"),
    ([LOOK, LOOK], "already looked around S1"),
    ([GOOD, 500], "problem (HTTP 500) while looking for the other side"),
    ([GOOD, "broken"], "unusable answer twice"),
    ([GOOD, ("lost", GOOD)], "did not pass on the whole question while looking for the other side"),
])
def test_no_failure_returns_a_label(service, llm, replies, words):
    llm.replies = replies
    a = service.post("/verify", json=CLAIM).json()
    assert (a["status"], a["label"], a["source"]) == ("not_checked", None, None)
    assert words in a["reason"]


def test_no_key(service, monkeypatch):
    service.app.state.settings = Settings("http://x", "m")
    a = service.post("/verify", json=CLAIM).json()
    assert a["status"] == "not_checked" and "no API key" in a["reason"] and a["calls"] == 0
    assert a["board"] and a["funnel"]["shown"] == len(a["board"])         # what the search found is still there


@pytest.mark.parametrize("behaviour", ["slow", "silent"])
def test_a_slow_or_silent_model_is_stopped(service, llm, monkeypatch, behaviour):
    real = scicheck.agent.check_claim
    monkeypatch.setattr(scicheck.api, "check_claim", lambda *a, **kw: real(*a, **{**kw, "time_limit": 0.6}))
    llm.replies = [behaviour]
    began = time.monotonic()
    a = service.post("/verify", json=CLAIM).json()
    assert a["status"] == "not_checked" and "time limit" in a["reason"]
    assert time.monotonic() - began < 1.5


@pytest.mark.parametrize("first", [429, 503, "cut", "broken", ("lost", GOOD)])
def test_one_hiccup_is_not_a_failure(service, llm, first):
    llm.replies = [first, GOOD]
    a = service.post("/verify", json=CLAIM).json()
    assert (a["label"], a["calls"]) == ("SUPPORT", 3)             # the hiccup, the answer, the counter-check


@pytest.mark.parametrize("second", [429, "broken", ("lost", GOOD)])
def test_one_hiccup_in_the_counter_check_is_not_a_failure(service, llm, second):
    llm.replies = [GOOD, second, {"grades": []}]
    a = service.post("/verify", json=CLAIM).json()
    assert (a["label"], a["calls"]) == ("SUPPORT", 3)


def test_a_failed_check_still_says_where_it_failed(service, llm):
    llm.replies = [LOOK, 401]
    a = service.post("/verify", json=CLAIM).json()
    assert [s["did"] for s in a["steps"]][-3:] == ["look_around", "look_around", "failed"]
    assert a["steps"][-1]["round"] == 2 and "refused the key" in a["steps"][-1]["text"]


def test_the_daily_budget_holds_with_50_parallel_requests(library, llm, monkeypatch):
    monkeypatch.setattr(scicheck.api, "load_settings", lambda: llm.settings)
    llm.replies = [GOOD]
    with TestClient(scicheck.api.create_app(library, rate_limit=0, daily_calls=20)) as client:
        with ThreadPoolExecutor(50) as pool:
            answers = list(pool.map(lambda _: client.post("/verify", json=ONE_PAPER).json(), range(50)))
    assert len(llm.prompts) == 20
    assert sorted(a["status"] for a in answers) == ["checked"] * 20 + ["not_checked"] * 30


def test_the_key_never_follows_a_redirect(service, llm):
    from fake_llm import FakeLLM
    other = FakeLLM()
    llm.replies, llm.redirect_to = [302], other.settings.base_url + "/chat/completions"
    a = service.post("/verify", json=CLAIM).json()
    other.close()
    assert a["status"] == "not_checked" and "HTTP 302" in a["reason"]
    assert other.prompts == [] and other.keys == []


@pytest.mark.parametrize("provider", ["openai", "deepseek"])            # the saved file has the name "deepseek" with another address
def test_a_new_key_never_goes_to_the_old_saved_address(tmp_path, monkeypatch, provider):
    f = tmp_path / "config.local.json"
    f.write_text(json.dumps({"provider": "deepseek", "base_url": "https://relay.example/v1", "model": "relay-model", "api_key": "OLD-KEY"}))
    monkeypatch.setattr("scicheck.config.CONFIG_FILE", f)
    assert load_settings({"SCICHECK_PROVIDER": provider, "SCICHECK_API_KEY": "NEW-KEY"}) == Settings(*PRESETS[provider], "NEW-KEY")
    assert load_settings({"SCICHECK_PROVIDER": provider}) == Settings(*PRESETS[provider], "")          # the old key stays at home, too
    assert load_settings({}) == Settings("https://relay.example/v1", "relay-model", "OLD-KEY")


@pytest.mark.parametrize("address", ["http://127.0.0.1:9/v1", "http://[abc/v1"])
def test_nobody_answers_at_the_address(service, address):
    service.app.state.settings = Settings(address, "m", "key")
    a = service.post("/verify", json=CLAIM).json()
    assert a["status"] == "not_checked" and "connection to the model failed" in a["reason"]


def test_retries_and_own_papers_also_use_the_daily_budget(library, llm, monkeypatch):
    monkeypatch.setattr(scicheck.api, "load_settings", lambda: llm.settings)
    llm.replies = [503]
    with TestClient(scicheck.api.create_app(library, rate_limit=0, daily_calls=2)) as client:
        a = client.post("/verify", json=ONE_PAPER).json()
    assert len(llm.prompts) == 2 and "daily limit" in a["reason"]


def test_a_budget_that_ends_before_the_counter_check_gives_no_verdict(library, llm, monkeypatch):
    monkeypatch.setattr(scicheck.api, "load_settings", lambda: llm.settings)
    llm.replies = [GOOD]
    with TestClient(scicheck.api.create_app(library, rate_limit=0, daily_calls=1)) as client:
        a = client.post("/verify", json=CLAIM).json()
    assert a["label"] is None and "daily limit of model calls is used up while looking for the other side" in a["reason"]


def test_a_normal_start_has_limits(library, monkeypatch):
    assert scicheck.api.create_app(library).state.budget.limit == 500
    monkeypatch.setenv("SCICHECK_LLM_DAILY_BUDGET", "7")
    assert scicheck.api.create_app(library).state.budget.limit == 7
    monkeypatch.setenv("SCICHECK_LLM_DAILY_BUDGET", "many")
    with pytest.raises(ValueError, match="whole number"):
        scicheck.api.create_app(library)


def test_the_key_is_sent_only_in_the_header(service, llm):
    llm.replies = [GOOD]
    r = service.post("/verify", json=CLAIM)
    assert set(llm.keys) == {"Bearer test-key"}
    assert "test-key" not in r.text and "test-key" not in service.get("/health").text and "test-key" not in str(llm.prompts)
