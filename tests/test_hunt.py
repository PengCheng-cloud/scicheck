"""The hunt: what goes on the board, what each step of the model does, and who stops the loop."""

import random
import re
from dataclasses import asdict

import pytest

from scicheck import gates
from scicheck.agent import check_claim, check_papers
from scicheck.board import Board, NotShown
from scicheck.cli import show as show_in_terminal
from scicheck.core import CoreFinder, pick
from scicheck.corpus import Document
from scicheck.llm_client import LLMClient

CLAIM = "Aspirin lowered cholesterol"
STOP = {"grades": [], "next": {"action": "stop", "missing": "a trial of aspirin"}}
SEARCHES = ["insulin sleep", "zinc children", "garlic surgery pain", "morphine placebo", "heparin trials"]


def ask(library, llm, claim=CLAIM, **kw):
    return check_claim(claim, library, LLMClient(llm.settings, sleep=lambda _: None), **kw)


def reply(action, grades=(), **more):
    """grades: ("S1", "supports"), ..."""
    return {"grades": [{"id": i, "says": says, "why": f"why {i}"} for i, says in grades], "next": {"action": action, **more}}


def answer(id="S1", label="SUPPORT", also=(), opposite="Aspirin raised cholesterol"):
    says = "supports" if label == "SUPPORT" else "contradicts"
    return reply("answer", [(id, says), *also], label=label, ids=[id], opposite=opposite)


def on_board(prompt):
    return dict(re.findall(r"^(S\d+)(?: \(directly [^)]*\))?: (.*)$", prompt, re.M))


def question(prompt):
    """The part of a prompt after the rules."""
    return prompt[prompt.index("\nClaim: "):]


# ---------------------------------------------------------------- before the model is asked

def test_below_the_floor_the_model_is_never_asked(library, llm):
    finder = CoreFinder(library)
    finder.floor = 0.99
    a = ask(library, llm, "Statins influence something unknown", finder=finder)
    assert (a.status, a.label, a.calls, llm.prompts) == ("checked", "NOT_ENOUGH_INFO", 0, [])
    assert "about this claim" in a.missing and a.steps[-1]["did"] == "floor"
    finder.floor = 0.0
    assert ask(library, llm, "Statins influence something unknown", finder=finder).calls == 1


def test_no_papers_no_model_call(library, llm):
    a = ask(library, llm, exclude=[d.doc_id for d in library.docs])
    assert (a.label, a.calls, a.board) == ("NOT_ENOUGH_INFO", 0, [])


def test_the_board_is_what_core_py_picks(long_library, llm):
    a = ask(long_library, llm)
    ranked = CoreFinder(long_library).rank(CLAIM, long_library.retrieve(CLAIM, 5))
    assert [(r["doc_id"], r["number"]) for r in a.board] == [c.key for c in pick(ranked)]
    assert [r["id"] for r in a.board] == [f"S{i}" for i in range(1, 9)]
    assert {r["how"] for r in a.board} == {"found"}
    assert a.funnel == {"papers": 8, "candidates": 8, "read": 5, "sentences": 50, "shown": 8, "cited": 0}


# ---------------------------------------------------------------- the promise of v2: never a whole abstract

def shown_per_paper(library, prompt):
    seen = set(on_board(question(prompt)).values())
    return {d.doc_id: sum(s in seen for s in d.sentences) for d in library.docs}


def test_no_prompt_of_any_run_contains_a_whole_abstract(long_library, llm):
    """150 models that open and search as much as they can. All prompts of all runs are looked at."""
    rng, first_board, most = random.Random(3), 0, 0

    def greedy(prompt):
        ids = list(on_board(question(prompt)))
        look = reply("look_around", id=rng.choice(ids[:3] + ids[-3:]))
        steps = [look, look, reply("search", query=rng.choice(SEARCHES + ["aspirin children", "aspirin sleep trials"])),
                 answer(rng.choice(ids)), STOP]
        return rng.choice(steps if '"look_around"' in prompt else steps[3:])

    llm.replies = [greedy]
    for _ in range(150):
        llm.prompts.clear()
        a = ask(long_library, llm)
        for k, prompt in enumerate(llm.prompts):
            text = question(prompt)
            counts = shown_per_paper(long_library, prompt)
            opened = sum(r["how"] == "neighbour" for r in a.board)
            for d in long_library.docs:
                assert d.full_text not in text and " ".join(d.sentences) not in text
                assert counts[d.doc_id] < len(d.sentences)                          # never all of it
                assert counts[d.doc_id] <= len(d.sentences) // 2 + opened           # more than half only if it was opened
            if k == 0:
                first_board = max(first_board, max(counts.values()))
            most = max(most, max(counts.values()))
            # Everything from a paper that is in the question stands on a numbered line.
            assert sum(text.count(s) for d in long_library.docs for s in d.sentences) == len(on_board(text))
    assert first_board <= 5 < most


def test_the_last_sentence_of_an_abstract_stays_closed(long_library):
    board, doc = Board(), long_library.docs[0]
    ranked = CoreFinder(long_library).rank(CLAIM, [doc])
    assert board.add(ranked) == 5                                                   # a search never shows more than half
    for _ in range(9):
        for item in list(board.items):
            board.neighbours(item.id, ranked)
    assert len(board.items) == 9


def test_a_short_note_may_be_opened_completely(library):
    doc = Document("note", "Note", ("Mice got the drug.", "It lowered LDL.", "This was stable."))
    board, ranked = Board(), CoreFinder(library).rank("The drug lowered LDL", [doc])
    assert board.add(ranked) == 2
    board.neighbours("S1", ranked)
    board.neighbours("S2", ranked)
    assert len(board.items) == 3


# ---------------------------------------------------------------- look around

def test_look_around_opens_the_sentences_before_and_after(long_library, llm):
    llm.replies = [reply("look_around", id="S1"), STOP]
    a = ask(long_library, llm)
    hit = a.board[0]
    new = {r["number"]: r for r in a.board if r["how"] == "neighbour"}
    assert new and set(new) <= {hit["number"] - 1, hit["number"] + 1} and all(r["doc_id"] == hit["doc_id"] for r in new.values())
    lines = question(llm.prompts[1]).splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("S1: "))
    for k, (number, r) in enumerate(sorted(new.items(), key=lambda x: x[1]["id"]), 1):       # directly below its sentence
        side = "before" if number < hit["number"] else "after"
        assert lines[at + k] == f"{r['id']} (directly {side} S1): {r['text']}"
    assert f"You looked around S1: {len(new)} new sentence" in llm.prompts[1]
    assert all(r["parts"] for r in new.values())                                    # neighbours have points too


def test_looking_around_the_same_sentence_twice_is_refused(long_library, llm):
    llm.replies = [reply("look_around", id="S1"), reply("look_around", id="s1"), STOP]
    a = ask(long_library, llm)
    assert a.label == "NOT_ENOUGH_INFO" and "already looked around S1" in llm.prompts[2]


# ---------------------------------------------------------------- search again

def test_new_sentences_are_scored_for_the_original_claim(long_library, llm):
    llm.replies = [reply("search", query="insulin sleep"), STOP]
    a = ask(long_library, llm)
    new = [r for r in a.board if r["how"] == "second search"]
    assert 1 <= len(new) <= 4
    papers = [next(d for d in long_library.docs if d.doc_id == p["doc_id"]) for p in a.papers_read]
    points = {c.key: c.score for c in CoreFinder(long_library).rank(CLAIM, papers)}
    assert all(r["score"] == points[r["doc_id"], r["number"]] for r in new)


def test_a_search_never_brings_a_very_weak_sentence(long_library, llm):
    finder = CoreFinder(long_library)
    finder.weakest = 0.5
    llm.replies = [reply("search", query="insulin sleep"), STOP]
    a = ask(long_library, llm, finder=finder)
    assert a.calls == 2 and all(r["score"] >= 0.5 for r in a.board if r["how"] == "second search")
    finder.weakest = a.board[0]["score"]
    assert not [r for r in ask(long_library, llm, finder=finder).board if r["how"] == "second search" and r["score"] < finder.weakest]


def test_the_model_is_told_what_happened_and_how_often_it_tried(long_library, llm):
    llm.replies = [reply("search", [("S1", "supports")], query="insulin sleep"), reply("look_around", id="S2"),
                   reply("search", query="zinc children"), STOP]
    a = ask(long_library, llm)
    texts = [question(p) for p in llm.prompts]
    assert texts[0].endswith("Round 1 of 4.")
    assert "Round 2 of 4. You searched once and looked around 0 times." in texts[1]
    assert 'You searched for "insulin sleep":' in texts[1] and "best core score" in texts[1]
    assert "Your grades so far: S1 supports." in texts[1]
    assert "Round 4 of 4. You searched twice and looked around once." in texts[3]
    assert a.calls == 4


def test_a_search_without_anything_new_closes_the_search(library, llm):
    everything = [reply("search", query="green tea music"), reply("search", query="tea green weight"),
                  reply("search", query="noise zinc"), STOP]
    llm.replies = everything
    a = ask(library, llm, "Statins lower LDL", exclude=[f"m{i}" for i in range(5, 13)])         # only 4 papers exist
    assert "0 new core sentences from 0 new papers" in llm.prompts[1] and "Searching is closed now." in llm.prompts[1]
    assert '"action": "search"' in llm.prompts[0] and '"action": "search"' not in llm.prompts[1]
    assert "searching is not possible any more" in llm.prompts[2]
    assert a.status == "not_checked"                                                # it insisted twice


def test_the_code_ends_the_loop_after_four_rounds_and_at_the_time_limit(long_library, llm):
    llm.replies = [reply("look_around", id=f"S{i}") for i in (1, 2, 3)] + [STOP]
    a = ask(long_library, llm)
    assert a.calls == 4 and max(s["round"] for s in a.steps) == 4
    a = ask(long_library, llm, time_limit=0)
    assert (a.status, a.calls) == ("not_checked", 0) and "time limit" in a.reason


def test_one_look_only(long_library, llm):
    a = ask(long_library, llm, max_rounds=1, show=20, counter=False)
    assert a.calls == 1 and len(a.board) == 20
    assert '"look_around"' not in llm.prompts[0] and '"action": "search"' not in llm.prompts[0]


# ---------------------------------------------------------------- the counter-check

def test_the_counter_check_finds_the_other_side(long_library, llm):
    def grade_new(prompt):
        return {"grades": [{"id": i, "says": "contradicts", "why": "the opposite"} for i in on_board(question(prompt))]}

    llm.replies = [answer(), grade_new]
    a = ask(long_library, llm)
    assert (a.label, a.calls) == ("CONFLICT", 2)
    assert (a.source["says"], a.against["says"]) == ("SUPPORT", "CONTRADICT")
    assert a.source["doc_id"] != a.against["doc_id"] and a.funnel["cited"] == 2
    new = [r for r in a.board if r["how"] == "counter-check"]
    assert 1 <= len(new) <= 4 and all(r["doc_id"] != a.source["doc_id"] for r in new)
    assert set(on_board(question(llm.prompts[1]))) == {r["id"] for r in new}         # it grades only the new ones
    assert "SUPPORT\"" not in question(llm.prompts[1]) and "supports" not in question(llm.prompts[1])    # and is not told the verdict
    assert any(s["did"] == "counter-check" and "Aspirin raised cholesterol" in s["text"] for s in a.steps)


@pytest.mark.parametrize("bad", [{}, {"grades": None}, {"grading": []}, {"S9": "contradicts"},
                                 {"id": "S9", "says": "contradicts", "why": "the opposite"}])
def test_a_counter_check_reply_without_a_list_is_not_a_no(long_library, llm, bad):
    llm.replies = [answer(), bad]
    a = ask(long_library, llm)
    assert (a.status, a.label, a.calls) == ("not_checked", None, 3) and '"grades" must be a list' in a.reason
    llm.prompts.clear()
    llm.replies = [answer(), bad, {"grades": []}]                                   # the second try is good
    assert ask(long_library, llm).label == "SUPPORT"


def test_a_verdict_stands_if_the_other_side_has_nothing(long_library, llm):
    llm.replies = [answer(), {"grades": []}]
    a = ask(long_library, llm)
    assert (a.label, a.calls, a.against) == ("SUPPORT", 2, None)
    assert [r["grade"] for r in a.board if r["how"] == "counter-check"].count("neither") >= 1


def test_the_counter_check_cannot_change_older_grades(long_library, llm):
    old = [("S1", "contradicts"), ("S2", "contradicts"), ("S3", "contradicts")]
    llm.replies = [answer(), {"grades": [{"id": i, "says": s, "why": ""} for i, s in old]}]
    a = ask(long_library, llm)
    assert a.label == "SUPPORT" and a.board[0]["grade"] == "supports"


def test_the_counter_check_can_be_switched_off(long_library, llm):
    llm.replies = [answer()]
    a = ask(long_library, llm, counter=False)
    assert (a.label, a.calls) == ("SUPPORT", 1)
    assert not any(s["did"] == "counter-check" for s in a.steps)


def test_an_answer_without_an_opposite_is_still_checked_against_other_papers(long_library, llm):
    llm.replies = [answer(opposite=None), {"grades": []}]
    a = ask(long_library, llm)
    assert a.calls == 2 and any(s["did"] == "counter-check" and s["text"].startswith(CLAIM) for s in a.steps)


def test_two_papers_that_disagree_on_the_first_board_are_a_conflict(long_library, llm):
    first = ask(long_library, llm).board
    same = next(r["id"] for r in first[1:] if r["doc_id"] == first[0]["doc_id"])
    other = next(r["id"] for r in first if r["doc_id"] != first[0]["doc_id"])
    for id, label in [(same, "SUPPORT"), (other, "CONFLICT")]:          # one paper with two results is no conflict
        llm.prompts.clear()
        llm.replies = [answer(also=[(id, "contradicts")])]
        assert ask(long_library, llm, counter=False).label == label


def test_a_single_own_paper_needs_no_counter_check(library, llm):
    llm.replies = [answer()]
    paper = Document("own-1", "Mine", ("Aspirin lowered cholesterol.", "Mice were used.", "It was safe.", "It was cheap."))
    a = check_papers(CLAIM, [paper], LLMClient(llm.settings), finder=CoreFinder(library))
    assert (a.label, a.calls) == ("SUPPORT", 1)
    assert "Statins" not in llm.prompts[0] and '"action": "search"' not in llm.prompts[0]
    assert '"action": "look_around"' in llm.prompts[0]


def test_the_same_text_under_two_names_is_no_second_opinion(library, llm):
    def grade_by_text(prompt):
        ids = {text: i for i, text in on_board(question(prompt)).items()}
        return answer(ids[text[0]], also=[(ids[text[1]], "contradicts")])

    text = ("Zinc shortened the cold in adults.", "Zinc prolonged the cold in children.", "The dose was high.", "It was safe.")
    llm.replies = [grade_by_text]
    for names in (["own-1"], ["own-1", "own-2"]):
        a = check_papers("Zinc shortened the cold", [Document(n, "Mine", text) for n in names], LLMClient(llm.settings),
                         finder=CoreFinder(library))
        assert (a.label, a.against, [p["doc_id"] for p in a.papers_read]) == ("SUPPORT", None, ["own-1"])


def test_own_papers_without_a_library(llm, monkeypatch):
    import scicheck.agent
    from conftest import fake_encoder
    from scicheck.pipeline import Pipeline
    monkeypatch.setattr(scicheck.agent, "Pipeline", lambda docs: Pipeline(docs, encoder=fake_encoder))
    llm.replies = [answer()]
    a = check_papers(CLAIM, [Document("own-1", "Mine", ("Mice were used.", "Aspirin lowered cholesterol."))], LLMClient(llm.settings))
    assert a.source["sentences"] == [{"number": 2, "text": "Aspirin lowered cholesterol."}]


# ---------------------------------------------------------------- gates, hidden sentences, titles, trace

def test_a_blocking_gate_takes_the_verdict_away_and_a_warning_does_not(long_library, llm, monkeypatch):
    real = gates.check

    def with_gate(blocks):
        def check(*args):
            return real(*args) + [gates.Gate("test", "0", "1", False, blocks, "Test: it does not fit.")]
        return check

    llm.replies = [answer()]
    monkeypatch.setattr(gates, "check", with_gate(blocks=False))
    a = ask(long_library, llm, counter=False)
    assert a.label == "SUPPORT" and a.gates[-1] == asdict(gates.Gate("test", "0", "1", False, False, "Test: it does not fit."))
    assert "Warning: Test: it does not fit." in show_in_terminal(a)
    monkeypatch.setattr(gates, "check", with_gate(blocks=True))
    llm.prompts.clear()
    a = ask(long_library, llm)
    assert (a.label, a.source, a.calls) == ("NOT_ENOUGH_INFO", None, 1)             # no counter-check for a stopped answer
    assert "a check stopped it. Test: it does not fit." in a.reason and "'test'" in a.missing


def test_the_other_side_must_pass_the_gates_too(long_library, llm, monkeypatch):
    other = next(r["id"] for r in ask(long_library, llm).board if r["doc_id"] != ask(long_library, llm).board[0]["doc_id"])
    real = gates.check
    monkeypatch.setattr(gates, "check", lambda claim, label, *rest: real(claim, label, *rest) + (
        [gates.Gate("test", "", "", False, True, "no")] if label == "CONTRADICT" else []))
    llm.prompts.clear()
    llm.replies = [answer(also=[(other, "contradicts")])]
    assert ask(long_library, llm, counter=False).label == "SUPPORT"


def test_hidden_sentences_never_reach_the_board(long_library, llm):
    first = ask(long_library, llm).board[0]
    hidden = (first["doc_id"], first["number"])
    llm.prompts.clear()
    llm.replies = [reply("look_around", id="S1"), reply("look_around", id="S2"), reply("search", query="aspirin cholesterol trial"), answer(), answer()]
    a = ask(long_library, llm, hide=[list(hidden)])
    assert hidden not in {(r["doc_id"], r["number"]) for r in a.board}
    assert first["text"] not in "".join(llm.prompts)
    board, ranked = Board(hide=[hidden]), CoreFinder(long_library).rank(CLAIM, long_library.docs[:1])
    board.add([c for c in ranked if c.n == hidden[1] + 1])
    board.neighbours("S1", ranked)
    assert hidden not in board.shown


def test_titles_are_context_and_have_no_id(long_library, llm):
    ask(long_library, llm)
    text = question(llm.prompts[0])
    titles = [line for line in text.splitlines() if line.startswith("Title (only context): ")]
    assert len(titles) == len(set(titles)) == 5                                     # once per paper
    assert "They have no id and cannot be graded or cited." in llm.prompts[0]
    board = Board()
    with pytest.raises(NotShown):
        board.item("A trial of aspirin")


def test_the_trace_shows_who_did_what_and_its_numbers_add_up(long_library, llm):
    llm.replies = [reply("look_around", id="S1"), "broken", answer(), {"grades": []}]
    a = ask(long_library, llm)
    assert [(s["round"], s["by"], s["did"]) for s in a.steps] == [
        (0, "code", "search"), (0, "code", "core sentences"), (0, "code", "floor"),
        (1, "model", "look_around"), (1, "code", "look_around"),
        (2, "code", "reject"), (2, "model", "answer"), (2, "code", "gates"),
        (3, "code", "counter-check"), (3, "code", "core sentences"), (3, "model", "grade")]
    assert all(set(s) == {"round", "by", "did", "text", "ms", "tokens"} for s in a.steps)
    assert sum(s["tokens"] for s in a.steps) == a.tokens == 40
    assert "SUPPORT with S1. Grades: S1 supports" in a.steps[6]["text"]
    text = show_in_terminal(a, steps=True)
    assert "SUPPORTED by this sentence" in text and "8 papers -> 8 candidates -> 6 read" in text and "2 model answer" in text
