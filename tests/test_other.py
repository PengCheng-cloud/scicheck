"""Settings, command line, own library, and the numbers of the evaluation."""

import importlib.util
import json
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import scicheck.cli
from scicheck import evaluate
from scicheck.config import load_settings
from scicheck.core import Core
from scicheck.corpus import Document
from scicheck.evaluate import (Finders, compare, core_table, errors, first_failure, floor_table, load_claims, load_run, metrics,
                               per_paper, read_jsonl, run, sign_test, source_correct, verdict)
from scicheck.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
needs_data = pytest.mark.skipif(not (ROOT / "data/full/dev_claims.jsonl").exists(), reason="run 'make data' first")


def script(name):
    """Load a file of scripts/ like a module."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def judge(text, label):
    """A model that looks for this sentence on the board and answers with it. In the counter-check it finds nothing."""
    def reply(prompt):
        if '"next"' not in prompt:
            return {"grades": []}
        found = re.search(rf"^(S\d+)[^:\n]*: {re.escape(text)}", prompt, re.M)
        if not found:
            return {"grades": [], "next": {"action": "stop", "missing": "a sentence about it"}}
        says = {"SUPPORT": "supports", "CONTRADICT": "contradicts"}[label]
        return {"grades": [{"id": found[1], "says": says, "why": "it says so"}],
                "next": {"action": "answer", "label": label, "ids": [found[1]], "opposite": "The drug does not do this"}}
    return reply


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


def test_command_line_with_own_paper(tmp_path, llm, library, monkeypatch, capsys):
    f = tmp_path / "p.txt"
    f.write_text("A title\nZinc is a metal. Garlic does not help. We used mice.")
    monkeypatch.setattr(scicheck.cli, "load_settings", lambda: llm.settings)
    monkeypatch.setattr(Pipeline, "load", classmethod(lambda cls, path=None: library))
    llm.replies = [judge("Garlic does not help.", "CONTRADICT")]
    assert scicheck.cli.main(["Garlic helps", "--paper", str(f)]) == 0
    out = capsys.readouterr().out
    assert "CONTRADICTED by this sentence" in out and "[2] Garlic does not help." in out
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


# ---------------------------------------------------------------- a whole evaluation with the fake model

CLAIMS = [{"id": "1", "claim": "Aspirin lowered cholesterol", "label": "SUPPORT", "evidence": {"long0": [4]}, "split": "test"},
          {"id": "2", "claim": "Garlic raised cholesterol", "label": "SUPPORT", "evidence": {"long4": [5]}, "split": "test"},
          {"id": "3", "claim": "Morphine was safe in children", "label": "NOT_ENOUGH_INFO", "evidence": {}, "split": "test"}]


@pytest.fixture()
def lab(tmp_path, long_library, llm, monkeypatch):
    """The evaluation on a small library, with the fake model and its own result folder."""
    monkeypatch.setattr(Pipeline, "load", classmethod(lambda cls: long_library))
    monkeypatch.setattr(evaluate, "load_settings", lambda: llm.settings)
    monkeypatch.setattr(evaluate, "FOLDS_FILE", tmp_path / "no_folds.json")
    monkeypatch.setattr(evaluate, "load_claims", lambda split: CLAIMS if split == "test" else [])
    return tmp_path


def test_a_run_repeats_failures_keeps_answers_and_hides_papers(lab, llm):
    """First pass: the key is refused. Second pass: the model searches again, then answers. Third run: nothing to do."""
    llm.replies = [401, {"grades": [], "next": {"action": "search", "query": "heparin placebo trial"}},
                   judge("The garlic lowered cholesterol, part 43.", "SUPPORT")]
    out = lab / "run.jsonl"
    for _ in range(2):
        run("v2-hunt", CLAIMS[:1], out, exclude={"1": ["long0"]}, hide={"1": [("long4", 5)]})
    first, final = load_run(out)
    assert len(llm.prompts) == 3
    assert (first["1"]["status"], final["1"]["label"]) == ("not_checked", "SUPPORT")
    assert final["1"]["papers"] and "long0" not in final["1"]["papers"]
    assert ("long4", 5) not in {(x["doc_id"], x["number"]) for x in final["1"]["board"]}
    assert final["1"]["searches"] == 2 and final["1"]["queries"] == ["heparin placebo trial"]
    with pytest.raises(SystemExit, match="another setup"):
        run("v2-one", CLAIMS[:1], out)


def test_after_ctrl_c_no_new_claim_is_asked_and_every_answer_is_saved(lab, llm):
    ctrl_c = iter([signal.SIGINT])                   # pressed once

    def stop_at_the_third(prompt):
        if len(llm.prompts) >= 3 and next(ctrl_c, None):
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        return {"grades": [], "next": {"action": "stop", "missing": "x"}}

    llm.replies, out = [stop_at_the_third], lab / "run.jsonl"
    claims = [{**CLAIMS[0], "id": str(i)} for i in range(30)]
    before = signal.signal(signal.SIGINT, signal.default_int_handler)      # a shell ignores Ctrl-C in background jobs
    try:
        with pytest.raises(KeyboardInterrupt):
            run("v2-one", claims, out)
    finally:
        signal.signal(signal.SIGINT, before)
    asked = len(llm.prompts)
    assert 3 <= asked < 30 and len(read_jsonl(out)) == asked
    run("v2-one", claims, out)                       # the same command goes on with the others
    assert len(llm.prompts) == len(read_jsonl(out)) == len(load_run(out)[1]) == 30


def test_an_error_in_the_program_stops_a_run(lab, llm, monkeypatch):
    """A bug is no "not checked": it must stop the run and not look like a finished one."""
    def broken(*args, **kwargs):
        raise ZeroDivisionError("a bug")
    monkeypatch.setattr("scicheck.agent.check_claim", broken)
    with pytest.raises(ZeroDivisionError):
        run("v2-one", CLAIMS, lab / "run.jsonl")


def test_a_broken_character_in_a_reply_does_not_stop_a_run(lab, llm):
    llm.replies = [{"grades": [{"id": "S1", "says": "supports", "why": "half an emoji \ud83d"}],
                    "next": {"action": "answer", "label": "SUPPORT", "ids": ["S1"]}}]
    run("v2-one", CLAIMS, lab / "run.jsonl")
    assert len(llm.prompts) == len(load_run(lab / "run.jsonl")[1]) == 3


def test_the_note_about_a_lost_question_is_not_a_try(lab, llm):
    """Asked twice, the second question was lost: the third pass is still allowed, a fourth is not."""
    out, same = lab / "run.jsonl", {"id": "1", "setup": "v2-one", "version": evaluate.version()}
    rows = [{**same, "status": "not_checked"}, {**same, "status": "checked"}, {**same, "status": "not_checked", "lost": True}]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    llm.replies = [401]
    for _ in range(2):
        run("v2-one", CLAIMS[:1], out)
    assert len(llm.prompts) == 1 and len(read_jsonl(out)) == 4


def test_papers_of_the_counter_check_do_not_count_as_read(lab, llm):
    """They came after the model had chosen. The same replies without the counter-check show which papers it had."""
    again = {"grades": [], "next": {"action": "search", "query": "heparin placebo trial"}}
    answer = {"grades": [{"id": "S1", "says": "supports", "why": ""}],
              "next": {"action": "answer", "label": "SUPPORT", "ids": ["S1"], "opposite": "Zinc raised cholesterol"}}
    rows = {}
    for setup in ("v2", "v2-hunt"):
        llm.prompts.clear()
        llm.replies = [again, answer, {"grades": []}]
        run(setup, CLAIMS[:1], lab / f"{setup}.jsonl")
        rows[setup] = load_run(lab / f"{setup}.jsonl")[1]["1"]
    late = [p for p in rows["v2"]["papers"] if p not in rows["v2-hunt"]["papers"]]
    assert late and len(rows["v2-hunt"]["papers"]) > 5
    for marked, wanted in ((late[0], "paper not found"), (rows["v2-hunt"]["papers"][-1], "sentence not on the board")):
        gold = {"id": "1", "claim": "x", "label": "CONTRADICT", "evidence": {marked: [99]}}
        assert [first_failure(gold, r) for r in rows.values()] == [wanted] * 2
        assert {metrics([gold], {"1": r})["annotated_paper_read"] for r in rows.values()} == {"0/1" if marked == late[0] else "1/1"}


def test_one_look_never_offers_another_step_and_more_shows_more(lab, llm):
    llm.replies = [{"grades": [], "next": {"action": "stop", "missing": "x"}}]
    for setup in ("v2-one", "v2-more"):
        run(setup, CLAIMS[:1], lab / f"{setup}.jsonl")
    one, more = (load_run(lab / f"{s}.jsonl")[1]["1"] for s in ("v2-one", "v2-more"))
    assert '"look_around"' not in llm.prompts[0] and '"action": "search"' not in llm.prompts[0]
    assert (one["calls"], len(one["board"]), len(more["board"])) == (1, 8, 20)


def test_the_whole_path_from_the_run_to_the_removal_test(lab, llm, monkeypatch, capsys):
    """run -> report -> errors -> compare -> lost questions -> removal test, offline."""
    def model(prompt):
        for text, label in (("aspirin lowered cholesterol", "SUPPORT"), ("garlic raised cholesterol", "CONTRADICT")):
            if text in prompt.lower().split("sentences:")[0]:
                return judge(f"The {text}, part", label)(prompt)
        return {"grades": [], "next": {"action": "stop", "missing": "x"}}

    llm.replies = [model]
    out = lab / "test_v2.jsonl"
    run("v2", CLAIMS, out)
    rows = load_run(out)[1]
    row = rows["1"]
    assert (row["label"], row["doc_id"], row["sentences"], row["weights"]) == ("SUPPORT", "long0", [4], "final")
    assert {"found", "counter-check"} == {x["how"] for x in row["board"]}
    assert [g["name"] for g in row["gates"]] == ["shown", "arrived", "strength", "numbers", "key words", "direction"]
    assert len(row["sent"]) == row["calls"] == 2
    assert {s["prompt_chars"] + 1 for s in row["sent"]} <= {len(p) for p in llm.prompts}      # +1: the fake joins two messages

    for command in (["report", str(out)], ["errors", str(out)], ["compare", str(out), str(out)]):
        monkeypatch.setattr(sys, "argv", ["evaluate", *command])
        evaluate.main()
    text = capsys.readouterr().out
    assert '"marked_sentence_on_board_first_look": "2/2"' in text and '"source_correct_claims": 2' in text
    assert "judged wrong | 2 | marked SUPPORT, said CONTRADICT | Garlic raised cholesterol" in text

    tables = script("readme_tables")
    monkeypatch.setattr(tables, "RESULTS", lab)
    monkeypatch.setattr(tables, "load_claims", evaluate.load_claims)
    assert "| judged wrong | 1 |" in tables.fill("<!-- errors -->\nold\n<!-- end -->")
    assert "| 2 of 3 |" in tables.run_table(tables.runs("test", ["v2", "v2-one"]), "test", new=True)
    assert tables.TABLES["hunt"]() == tables.NOT_YET
    with pytest.raises(SystemExit, match="asks for a table 'x'"):
        tables.fill("<!-- x -->\nold\n<!-- end -->")

    removal = script("removal_test")
    for name in ("load_claims", "run", "load_run"):
        monkeypatch.setattr(removal, name, getattr(evaluate, name))
    monkeypatch.setattr(removal, "RESULTS", lab)
    llm.replies = [judge("The garlic lowered cholesterol, part", "SUPPORT")]
    assert removal.main(str(out), "v2-one", "papers", count=1) == {"same verdict from another paper": 1}
    llm.replies = [judge("The aspirin was given to patients, part", "SUPPORT")]
    assert sum(removal.main(str(out), "v2-one", "sentences", count=1).values()) == 1
    assert load_run(lab / "removal_sentences_1.jsonl")[1]["1"]["hidden_sentences"] == [["long0", 4]]


def test_lost_questions_are_found_by_their_length_and_asked_again(tmp_path, capsys):
    def saved(i, chars, tokens):
        return {"id": str(i), "status": "checked", "label": "SUPPORT", "reason": "r", "calls": 1, "doc_id": "d", "sentences": [1],
                "sent": [{"prompt_chars": chars, "prompt_tokens": tokens, "total_tokens": tokens + 50}]}

    path = tmp_path / "run.jsonl"
    rows = [saved(i, 4000 + i, 1000) for i in range(9)] + [saved(9, 5600, 1000)]
    path.write_text("\n".join(map(json.dumps, rows)) + "\n")
    lost = script("find_lost_questions")
    lost.main(tmp_path, mark=True)
    lost.main(tmp_path, mark=True)                       # a marked one is not marked twice
    out = capsys.readouterr().out
    assert "10 answers, 1 with a lost question" in out and "9 answers, 0 with a lost question" in out
    first, final = load_run(path)
    assert (first["9"]["label"], final["9"]["status"], final["9"]["label"], final["8"]["status"]) == ("SUPPORT", "not_checked", None, "checked")
    assert len(read_jsonl(path)) == 11


def test_a_training_claim_is_scored_with_weights_that_did_not_see_it(tmp_path, long_library, monkeypatch):
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps([{"ids": ["a"], "weights": {"words": 1.0}}, {"ids": ["b"], "weights": {"meaning": 1.0}}]))
    monkeypatch.setattr(evaluate, "FOLDS_FILE", folds)
    finders = Finders(long_library)
    claim = {"id": "b", "split": "train", "evidence": {"long0": [1]}}
    finder, name = finders.get(claim)
    assert (finder.weights, name) == ({"meaning": 1.0}, "without fold 2")
    assert finders.get({**claim, "id": "c", "evidence": {}})[1] == "final"          # no marked sentence: nothing was learned from it
    with pytest.raises(SystemExit, match="in no fold"):
        finders.get({**claim, "id": "c"})


def test_core_table_counts_marked_sentences_and_text(long_library, tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "FOLDS_FILE", tmp_path / "none.json")
    claims = [CLAIMS[0], {**CLAIMS[1], "evidence": {"not-in-the-library": [1]}}]
    t = core_table(claims, long_library, Finders(long_library))
    assert (t["claims"], t["upper limit: a marked paper is among the five"]) == (2, 0.5)
    assert t["ranking"]["words"]["hit@1"] == t["kept"]["words"]["8 together"]["kept"] == 0.5
    shares = {cut: x["share of the text"] for cut, x in t["kept"]["learned"].items()}
    assert 0.1 < shares["8 together"] < shares["10 together"] < 0.3             # 8 and 10 of 50 sentences
    ranked = Finders(long_library).final.rank("Aspirin lowered cholesterol", long_library.docs[:5])
    assert len(per_paper(ranked, 2)) == 10 and {c.doc.doc_id for c in per_paper(ranked, 2)} == {f"long{i}" for i in range(5)}


def test_the_floor_table_looks_only_at_the_shown_sentences():
    """The nearest sentence is the 9th of the ranking. Nobody would see it, so the claim is stopped, as in the agent."""
    doc = Document("d", "T", tuple(f"Sentence {n}." for n in range(1, 21)))
    ranked = [Core(doc, n, 1 - n / 100, {"closeness": 0.9 if n == 9 else 0.1}, {}) for n in range(1, 21)]
    finders = SimpleNamespace(get=lambda claim: (SimpleNamespace(floor=0.5, rank=lambda text, docs: ranked), "final"))
    table = floor_table([CLAIMS[0], CLAIMS[2]], SimpleNamespace(retrieve=lambda text, n: [doc]), finders)
    assert table == {"stopped although a sentence is marked": "1/1", "stopped and nothing is marked": "1/1"}


@needs_data
def test_fresh_claims_were_never_used_and_have_the_mix_of_the_dev_set():
    fresh = script("pick_fresh_claims")
    ids, by_id = set(fresh.OUT.read_text().split()), {c["id"]: c for c in load_claims("train")}
    used = fresh.used_claims()
    assert len(ids) == 200 and not ids & used
    assert not {d for i in ids for d in by_id[i]["evidence"]} & {d for i in used for d in by_id[i]["evidence"]}
    labels = [by_id[i]["label"] for i in ids]
    assert {x: labels.count(x) for x in fresh.WANTED} == fresh.WANTED


def test_own_library_from_a_folder(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.txt").write_text("Title A\n\nWe tried, e.g. twice. It worked.")
    (tmp_path / "in" / "b.md").write_text("# Title B\nOne line.")
    out = tmp_path / "lib.jsonl"
    subprocess.run([sys.executable, ROOT / "scripts/build_corpus.py", tmp_path / "in", "-o", out], check=True, capture_output=True)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [(r["doc_id"], r["title"], r["sentences"]) for r in rows] == [
        ("a.txt", "Title A", ["We tried, e.g. twice.", "It worked."]), ("b.md", "Title B", ["One line."])]


GOLD = [{"id": "1", "claim": "Aspirin helps", "label": "SUPPORT", "evidence": {"d1": [3, 4]}}, {"id": "2", "label": "CONTRADICT", "evidence": {"d2": [1]}},
        {"id": "3", "label": "NOT_ENOUGH_INFO", "evidence": {}}, {"id": "4", "label": "NOT_ENOUGH_INFO", "evidence": {}}]


def row(label, doc=None, sentences=(), status="checked"):
    return {"label": label, "doc_id": doc, "sentences": list(sentences), "status": status, "papers": [doc] if doc else []}


def test_a_verdict_is_only_source_correct_with_the_right_sentence():
    assert source_correct(GOLD[0], row("SUPPORT", "d1", [1, 4]))
    assert not source_correct(GOLD[0], row("SUPPORT", "d1", [1]))
    assert not source_correct(GOLD[0], row("SUPPORT", "d9", [3]))
    assert not source_correct(GOLD[0], row("CONTRADICT", "d1", [3]))


def test_a_conflict_counts_by_its_first_verdict_and_is_listed():
    seen = {"board": [{"doc_id": "d1", "number": 3, "how": "found"}], "gates": [], "calls": 1}
    conflict = {**row("CONFLICT", "d1", [3]), "first_label": "SUPPORT", "id": "1", **seen}
    assert verdict(conflict) == "SUPPORT" and source_correct(GOLD[0], conflict)
    m = metrics(GOLD[:1], {"1": conflict})
    assert (m["verdicts"], m["conflicts"], m["conflict_ids"], m["right_verdicts_that_became_a_conflict"]) == (1, 1, ["1"], 1)


@pytest.mark.parametrize("step, change", [
    (None, {}),
    ("not checked", {"status": "not_checked", "label": None}),
    ("paper not found", {"papers": ["d9"], "label": "NOT_ENOUGH_INFO"}),
    ("stopped by the floor", {"label": "NOT_ENOUGH_INFO", "calls": 0}),
    ("sentence not on the board", {"label": "NOT_ENOUGH_INFO", "board": [{"doc_id": "d1", "number": 1, "how": "found"}]}),
    ("sentence not on the board", {"label": "NOT_ENOUGH_INFO", "board": [{"doc_id": "d1", "number": 3, "how": "counter-check"}]}),
    ("other sentence or paper than marked", {"sentences": [1]}),
    ("stopped by a gate", {"label": "NOT_ENOUGH_INFO", "gates": [{"name": "shown", "passed": False, "blocks": True}]}),
    ("judged wrong", {"label": "NOT_ENOUGH_INFO", "gates": [{"name": "strength", "passed": False, "blocks": False}]}),
    ("judged wrong", {"label": "CONTRADICT"}),
])
def test_the_first_step_that_failed(step, change):
    answer = {**row("SUPPORT", "d1", [3]), "board": [{"doc_id": "d1", "number": 3, "how": "found"}], "gates": [], "calls": 2,
              "reason": "", **change}
    assert first_failure(GOLD[0], answer) == step
    found = errors(GOLD[:1], {"1": answer})
    assert found["wrong"] == (step is not None) and (step is None or found["first step that failed"][step]["claims"] == 1)


def test_errors_needs_a_run_that_saved_its_steps():
    with pytest.raises(SystemExit, match="only runs of v2"):
        errors(GOLD[:1], {"1": row("SUPPORT", "d1", [3])})


def test_sign_test():
    assert (sign_test(14, 14), sign_test(14, 23), sign_test(0, 0)) == (1.0, 0.19, 1.0)          # 0.19: published for v1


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
    assert list(compare(gold, a, b).values())[:6] == [3, 2, 2, 1, 1, 1.0]


@needs_data
@pytest.mark.parametrize("name, right, verdicts, per_claim", [("agent_20261209_1835", 123, 183, 0.707), ("llm_20261209_1919", 82, 124, 0.593)])
def test_metrics_give_the_known_numbers_of_v04(name, right, verdicts, per_claim):
    rows = load_run(ROOT / f"results/v0.4.0/eval_full_all_dense_{name}.json")[1]
    m = metrics(load_claims("test"), rows)
    assert (m["source_correct_verdicts"], m["verdicts"], m["source_correct_per_claim"]) == (right, verdicts, per_claim)


@needs_data
def test_metrics_give_the_known_numbers_of_v1():
    first, final = load_run(ROOT / "results/v1.0.0/test_W-loop.jsonl")
    m = metrics(load_claims("test"), final)
    assert (m["source_correct_verdicts"], m["verdicts"], m["source_correct_claims"]) == (136, 192, 222)


@needs_data
def test_the_tables_in_the_readme_come_from_the_result_files():
    done = subprocess.run([sys.executable, ROOT / "scripts/readme_tables.py", "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
