"""Settings, command line, own library, and the numbers of the evaluation."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import scicheck.cli
from scicheck.config import load_settings
from scicheck.evaluate import compare, load_run, metrics, run, source_correct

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


@pytest.mark.parametrize("key", ["sk-abc\nsk-def", "sk-“abc”", "sk-密钥"])
def test_a_damaged_key_is_an_error_that_does_not_show_the_key(key, monkeypatch):
    with pytest.raises(ValueError) as e:
        load_settings({"SCICHECK_API_KEY": key})
    assert "abc" not in str(e.value) and "密钥" not in str(e.value)
    monkeypatch.setenv("SCICHECK_API_KEY", key)
    with pytest.raises(SystemExit, match="copy it again"):
        scicheck.cli.main(["Garlic helps"])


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


def test_too_much_own_text_is_an_error_not_a_silent_cut(tmp_path, llm, monkeypatch):
    f = tmp_path / "long.txt"
    f.write_text("Title\n" + "One more sentence. " * 400)
    monkeypatch.setattr(scicheck.cli, "load_settings", lambda: llm.settings)
    with pytest.raises(SystemExit, match="longer than 6000"):
        scicheck.cli.main(["Garlic helps", "--paper", str(f)])


def test_a_long_first_line_is_text_not_a_title():
    from scicheck.corpus import paper_from_text
    long = "This first line is a whole abstract. " * 12
    assert paper_from_text("x.txt", long + "\nEnd.").title == "x.txt"
    assert paper_from_text("x.txt", "Only one line.").sentences == ("Only one line.",)


def test_a_wrong_address_is_an_error():
    with pytest.raises(ValueError, match="http"):
        load_settings({"SCICHECK_BASE_URL": "api.example.com/v1"})


def test_a_run_repeats_failures_keeps_answers_and_hides_papers(tmp_path, library, llm, monkeypatch):
    """First pass: the key is refused. Second pass: the model searches again, then answers. Third run: nothing to do."""
    from scicheck.pipeline import Pipeline
    monkeypatch.setattr(Pipeline, "load", classmethod(lambda cls: library))
    monkeypatch.setattr("scicheck.evaluate.load_settings", lambda: llm.settings)
    llm.replies = [401, {"action": "search", "query": "statins trial adults"},
                   {"action": "answer", "label": "SUPPORT", "paper": "P1", "sentences": [1], "reason": "ok"}]
    out, claims = tmp_path / "run.jsonl", [{"id": "1", "claim": "Statins lower LDL cholesterol"}]
    hidden = library.docs[0].doc_id
    for _ in range(2):
        run("W-loop", claims, out, exclude={"1": [hidden]})
    first, final = load_run(out)
    assert len(llm.prompts) == 3
    assert (first["1"]["status"], final["1"]["label"]) == ("not_checked", "SUPPORT")
    assert final["1"]["papers"] and hidden not in final["1"]["papers"]
    with pytest.raises(SystemExit, match="another setup"):
        run("W-one", claims, out)


def test_own_library_from_a_folder(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.txt").write_text("Title A\n\nWe tried, e.g. twice. It worked.")
    (tmp_path / "in" / "b.md").write_text("# Title B\nOne line.")
    out = tmp_path / "lib.jsonl"
    subprocess.run([sys.executable, ROOT / "scripts/build_corpus.py", tmp_path / "in", "-o", out], check=True, capture_output=True)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [(r["doc_id"], r["title"], r["sentences"]) for r in rows] == [
        ("a.txt", "Title A", ["We tried, e.g. twice.", "It worked."]), ("b.md", "Title B", ["One line."])]


GOLD = [{"id": "1", "label": "SUPPORT", "evidence": {"d1": [3, 4]}}, {"id": "2", "label": "CONTRADICT", "evidence": {"d2": [1]}},
        {"id": "3", "label": "NOT_ENOUGH_INFO", "evidence": {}}, {"id": "4", "label": "NOT_ENOUGH_INFO", "evidence": {}}]


def row(label, doc=None, sentences=(), status="checked"):
    return {"label": label, "doc_id": doc, "sentences": list(sentences), "status": status, "papers": [doc] if doc else []}


def test_a_verdict_is_only_source_correct_with_the_right_sentence():
    assert source_correct(GOLD[0], row("SUPPORT", "d1", [1, 4]))
    assert not source_correct(GOLD[0], row("SUPPORT", "d1", [1]))
    assert not source_correct(GOLD[0], row("SUPPORT", "d9", [3]))
    assert not source_correct(GOLD[0], row("CONTRADICT", "d1", [3]))


def test_metrics_on_four_claims():
    m = metrics(GOLD, {"1": row("SUPPORT", "d1", [3]), "2": row("CONTRADICT", "d9", [1]),
                       "3": row("NOT_ENOUGH_INFO"), "4": row(None, status="not_checked")})
    assert (m["verdicts"], m["source_correct_verdicts"], m["source_correct_per_claim"], m["accuracy"], m["not_checked"]) == (2, 1, 0.5, 0.75, 1)
    assert (m["verdicts_without_evidence"], m["missed_evidence"], m["annotated_paper_read"]) == ("0/2", "0/2", "1/2")
    assert m["macro_f1"] == round((1 + 1 + 2 / 3) / 3, 3)
    assert 0 <= m["accuracy_95"][0] < 0.75 < m["accuracy_95"][1] <= 1


def test_two_runs_are_compared_only_where_both_answered():
    gold = {g["id"]: g for g in GOLD}
    a = {"1": row("SUPPORT", "d1", [3]), "2": row("SUPPORT", "d2", [1]), "3": row("NOT_ENOUGH_INFO"), "4": row(None, status="not_checked")}
    b = {"1": row("NOT_ENOUGH_INFO"), "2": row("CONTRADICT", "d2", [1]), "3": row("NOT_ENOUGH_INFO"), "4": row("NOT_ENOUGH_INFO")}
    assert list(compare(gold, a, b).values()) == [3, 2, 2, 1, 1]


@pytest.mark.skipif(not (ROOT / "data/full/dev_claims.jsonl").exists(), reason="run 'make data' first")
@pytest.mark.parametrize("name, right, verdicts, per_claim", [("agent_20261209_1835", 123, 183, 0.707), ("llm_20261209_1919", 82, 124, 0.593)])
def test_metrics_give_the_known_numbers_of_v04(name, right, verdicts, per_claim):
    from scicheck.evaluate import load_claims
    old = json.loads((ROOT / f"results/v0.4.0/eval_full_all_dense_{name}.json").read_text())["details"]
    rows = {r["claim_id"]: row(r["pred"], str(r["doc_id"]), [s + 1 for s in r["sentences"]]) for r in old}
    m = metrics(load_claims("test"), rows)
    assert (m["source_correct_verdicts"], m["verdicts"], m["source_correct_per_claim"]) == (right, verdicts, per_claim)


@pytest.mark.skipif(not (ROOT / "data/full/dev_claims.jsonl").exists(), reason="run 'make data' first")
def test_the_tables_in_the_readme_come_from_the_result_files():
    done = subprocess.run([sys.executable, ROOT / "scripts/readme_tables.py", "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
