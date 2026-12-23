"""Settings, command line, own library, and the numbers of the evaluation."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import scicheck.cli
from scicheck.config import load_settings
from scicheck.evaluate import metrics, source_correct

ROOT = Path(__file__).resolve().parents[1]


def test_settings_from_environment_and_file(tmp_path, monkeypatch):
    assert not load_settings({}).available
    f = tmp_path / "config.local.json"
    f.write_text(json.dumps({"api_key": "from-file", "model": "m1", "base_url": "http://x/v1/"}))
    monkeypatch.setattr("scicheck.config.CONFIG_FILE", f)
    s = load_settings({"SCICHECK_MODEL": "m2"})
    assert (s.api_key, s.model, s.base_url) == ("from-file", "m2", "http://x/v1")


def test_a_wrong_provider_name_is_an_error():
    with pytest.raises(ValueError, match="deepsek"):
        load_settings({"SCICHECK_PROVIDER": "deepsek"})


def test_command_line_with_own_paper(tmp_path, llm, monkeypatch, capsys):
    f = tmp_path / "p.txt"
    f.write_text("A title\nZinc helps. Garlic does not.")
    monkeypatch.setattr(scicheck.cli, "load_settings", lambda: llm.settings)
    llm.replies = [{"action": "answer", "label": "CONTRADICT", "paper": "P1", "sentences": [2], "reason": "no"}]
    assert scicheck.cli.main(["Garlic helps", "--paper", str(f)]) == 0
    out = capsys.readouterr().out
    assert "CONTRADICTED by this sentence" in out and "[2] Garlic does not." in out
    llm.replies = [401]
    assert scicheck.cli.main(["Garlic helps", "--paper", str(f), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "not_checked"


def test_own_library_from_a_folder(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.txt").write_text("Title A\n\nWe tried, e.g. twice. It worked.")
    (tmp_path / "in" / "b.md").write_text("# Title B\nOne line.")
    out = tmp_path / "lib.jsonl"
    subprocess.run([sys.executable, ROOT / "scripts/build_corpus.py", tmp_path / "in", "-o", out], check=True, capture_output=True)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [(r["doc_id"], r["title"], r["sentences"]) for r in rows] == [
        ("a", "Title A", ["We tried, e.g. twice.", "It worked."]), ("b", "Title B", ["One line."])]


GOLD = [{"id": "1", "label": "SUPPORT", "evidence": {"d1": [3, 4]}}, {"id": "2", "label": "CONTRADICT", "evidence": {"d2": [1]}},
        {"id": "3", "label": "NOT_ENOUGH_INFO", "evidence": {}}, {"id": "4", "label": "NOT_ENOUGH_INFO", "evidence": {}}]


def row(label, doc=None, sentences=(), status="checked"):
    return {"label": label, "doc_id": doc, "sentences": list(sentences), "status": status}


def test_a_verdict_is_only_source_correct_with_the_right_sentence():
    assert source_correct(GOLD[0], row("SUPPORT", "d1", [1, 4]))
    assert not source_correct(GOLD[0], row("SUPPORT", "d1", [1]))
    assert not source_correct(GOLD[0], row("SUPPORT", "d9", [3]))
    assert not source_correct(GOLD[0], row("CONTRADICT", "d1", [3]))


def test_metrics_on_four_claims():
    m = metrics(GOLD, {"1": row("SUPPORT", "d1", [3]), "2": row("CONTRADICT", "d9", [1]),
                       "3": row("NOT_ENOUGH_INFO"), "4": row(None, status="not_checked")})
    assert (m["verdicts"], m["source_correct_verdicts"], m["source_correct_per_claim"], m["accuracy"], m["not_checked"]) == (2, 1, 0.5, 0.75, 1)
    assert m["verdicts_without_evidence"] == "0/2"


@pytest.mark.skipif(not (ROOT / "data/full/dev_claims.jsonl").exists(), reason="run 'make data' first")
@pytest.mark.parametrize("name, right, verdicts, per_claim", [("agent_20261209_1835", 123, 183, 0.707), ("llm_20261209_1919", 82, 124, 0.593)])
def test_metrics_give_the_known_numbers_of_v04(name, right, verdicts, per_claim):
    from scicheck.evaluate import load_claims
    old = json.loads((ROOT / f"results/v0.4.0/eval_full_all_dense_{name}.json").read_text())["details"]
    rows = {r["claim_id"]: row(r["pred"], str(r["doc_id"]), [s + 1 for s in r["sentences"]]) for r in old}
    m = metrics(load_claims("test"), rows)
    assert (m["source_correct_verdicts"], m["verdicts"], m["source_correct_per_claim"]) == (right, verdicts, per_claim)
