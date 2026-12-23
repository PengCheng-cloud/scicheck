"""The gates: simple checks of a verdict. Only "shown" and "arrived" may take a verdict away."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scicheck import gates
from scicheck.board import Board, Item
from scicheck.core import Core
from scicheck.corpus import Document, load_corpus
from scicheck.gates import check, compare_direction, find_numbers, stopped

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "v2" / "gates.json"
needs_data = pytest.mark.skipif(not (ROOT / "data/full/corpus.jsonl").exists(), reason="run 'make data' first")


def run(library, claim, sentence, label="SUPPORT", before="", title="A paper", score=0.8, on_board=True, before_open=True):
    """Check a verdict that cites one sentence. before: the sentence in front of it. Returns {name: gate}."""
    doc = Document("d", title, (before or "Some background.", sentence))
    cited = Item("S1", Core(doc, 2, score, {}, {}), "found")
    near = Item("S2", Core(doc, 1, 0.3, {}, {}), "neighbour")
    items = ([cited] if on_board else []) + ([near] if before_open else [])
    board = SimpleNamespace(items=items, shown={i.core.key for i in items})
    return {g.name: g for g in check(claim, label, [cited], board, library)}


# ---------------------------------------------------------------- which gates may block

def test_a_good_verdict_passes_every_gate_and_every_gate_has_a_text(library):
    result = run(library, "Statins reduce cholesterol by 38%", "Statins reduced cholesterol by 38%.")
    assert list(result) == ["shown", "arrived", "strength", "numbers", "key words", "direction"]
    assert all(g.passed and g.text and g.value and g.limit for g in result.values())
    assert stopped(result.values()) == []


def test_a_sentence_that_was_not_on_the_board_stops_the_verdict(library):
    result = run(library, "Statins reduce cholesterol", "Statins reduced cholesterol.", on_board=False)
    assert [g.name for g in stopped(result.values())] == ["shown"]
    assert "S1" in result["shown"].text


def test_no_cited_sentence_stops_the_verdict(library):
    result = check("Statins reduce cholesterol", "SUPPORT", [], SimpleNamespace(items=[], shown=set()), library)
    assert [g.name for g in stopped(result)] == ["shown"]


def test_a_lost_question_stops_the_verdict(library):
    doc = Document("d", "T", ("Statins reduced cholesterol.",))
    item = Item("S1", Core(doc, 1, 0.9, {}, {}), "found")
    board = SimpleNamespace(items=[item], shown={("d", 1)})
    assert [g.name for g in stopped(check("Statins reduce cholesterol", "SUPPORT", [item], board, library, arrived=False))] == ["arrived"]


def test_the_checks_of_the_content_are_only_warnings(library):
    result = run(library, "Coffee increases migraine by 60%", "Tea lowered it, but migraine did not increase, 30%.", score=0.1)
    assert not any(result[n].passed for n in ("strength", "numbers", "direction"))
    assert stopped(result.values()) == []


def test_only_gates_that_were_good_enough_in_the_measurement_block():
    measured = json.loads(RESULT.read_text())
    assert gates.BLOCKING == {"shown", "arrived"} | set(measured["may block"])
    assert measured["limits"]["strength"] == gates.STRENGTH


def test_it_works_with_the_real_board(library):
    doc = library.docs[0]
    board = Board()
    board.add([Core(doc, 2, 0.9, {}, {})])
    result = {g.name: g for g in check("Statins lower LDL cholesterol by 38%", "SUPPORT", board.items, board, library)}
    assert all(g.passed for g in result.values())
    assert "'lower'" in result["direction"].text and "'reduced'" in result["direction"].text


# ---------------------------------------------------------------- strength

@pytest.mark.parametrize("score, passed", [(gates.STRENGTH, True), (gates.STRENGTH - 0.01, False)])
def test_strength_has_a_limit(library, score, passed):
    assert run(library, "Statins work", "Statins work.", score=score)["strength"].passed is passed


# ---------------------------------------------------------------- numbers

def values(text):
    return [(n.kind, round(n.value, 1)) for n in find_numbers(text)]


@pytest.mark.parametrize("text, expected", [
    ("30% of patients", [("percent", 30)]),
    ("30 percent and ten percent", [("percent", 30), ("percent", 10)]),
    ("a reduction of 20–40%", [("percent", 20), ("percent", 40)]),
    ("four in ten patients", [("percent", 40)]),
    ("1 in 5 trials", [("percent", 20)]),
    ("over half of the children", [("percent", 50)]),
    ("cut by a third", [("percent", 33.3)]),
    ("a third group of mice", []),
    ("two third of patients", [("percent", 66.7)]),                      # not good English, but it is in the library
    ("three-quarter of the carcinomas", [("percent", 75)]),
    ("two thirds and one-quarter", [("percent", 66.7), ("percent", 25)]),
    ("two third-generation drugs", [("number", 2)]),
    ("two quarters", [("number", 2)]),
    ("a twofold rise", [("times", 2)]),
    ("ten times that of men", [("times", 10)]),
    ("the risk doubled", [("times", 2)]),
    ("double-blind trial", []),
    ("250,000 people", [("number", 250000)]),
    ("30 million cases in 2010", [("number", 30e6), ("number", 2010)]),
    ("40mg/day for 6 weeks", [("number", 40), ("number", 6)]),
    ("a 7-day-old worm", [("number", 7)]),
])
def test_numbers_are_read_in_many_forms(text, expected):
    assert sorted(values(text)) == sorted(expected)


@needs_data
def test_the_numbers_of_every_sentence_of_the_library_can_be_read():
    for doc in load_corpus(ROOT / "data" / "full" / "corpus.jsonl"):
        for sentence in doc.sentences:
            find_numbers(sentence)                   # one unknown form would stop the whole check


@pytest.mark.parametrize("text", ["IL-6 and p53", "Type 2 diabetes", "a phase 3 trial", "vitamin B12", "CD4+ T cells", "PGE 2",
                                  "4-PBA treatment", "NIH 3T3 cells", "10/66 dementia", "H3.3", "transglutaminase 2",
                                  "one of the reasons", "(95% CI)"])
def test_numbers_in_names_are_harmless(text):
    assert find_numbers(text) == []


@pytest.mark.parametrize("claim, sentence, passed", [
    ("It helps 60% of patients", "It helped 30% of patients.", False),
    ("It helps 30% of patients", "It helped 30 patients.", False),               # 30 is not 30%
    ("It helps 60% of patients", "It helped six in ten patients.", True),
    ("One in five trials stop early", "Of these, 21% stopped early.", True),     # words are rough numbers
    ("It helps 6% of patients", "It helped 6.3% of patients.", True),
    ("It helps more than 50% of patients", "It helped 62% of patients.", True),
    ("It helps more than 50% of patients", "It helped 42% of patients.", False),
    ("The risk is twice as high", "There was a 2-fold higher risk.", True),
    ("It prevents type 2 diabetes", "It prevented diabetes.", True),
])
def test_a_number_of_the_claim_must_be_there(library, claim, sentence, passed):
    gate = run(library, claim, sentence)["numbers"]
    assert gate.passed is passed
    assert passed or "is not in the cited sentence" in gate.text


def test_the_number_may_stand_in_the_open_sentence_next_to_it(library):
    texts = ("It helped after 12 weeks", "It helped the patients.")
    assert run(library, *texts, before="We treated them for 12 weeks.")["numbers"].passed
    assert not run(library, *texts, before="We treated them for 12 weeks.", before_open=False)["numbers"].passed


def test_another_number_is_what_a_contradiction_looks_like(library):
    claim = "It helps 60% of patients"
    assert run(library, claim, "It helped 30% of patients.", "CONTRADICT")["numbers"].passed
    assert not run(library, claim, "It helped nobody.", "CONTRADICT")["numbers"].passed


# ---------------------------------------------------------------- key words

def test_the_rarest_words_come_first():
    rarity = {"statin": 5.0, "patient": 0.5, "cholesterol": 3.0, "lower": 1.0}
    assert gates.key_words("Statins lower cholesterol in patients", rarity) == ["statin", "cholesterol", "lower"]


def test_key_words_may_stand_in_the_title_but_other_words_are_not_seen(library):
    claim = "Statins lower cholesterol"
    assert run(library, claim, "This drug worked.", title="Statins in adults")["key words"].passed
    gate = run(library, claim, "Simvastatin worked.")["key words"]
    assert not gate.passed and "Other words for the same thing are not recognised" in gate.text


# ---------------------------------------------------------------- direction

@pytest.mark.parametrize("claim, sentence, expected", [
    ("Coffee reduces migraine", "Coffee increased migraine in adults.", "opposite"),
    ("Coffee reduces migraine", "Coffee lowered migraine in adults.", "same"),
    ("Coffee reduces migraine", "Coffee did not reduce migraine.", "opposite"),
    ("Coffee reduces migraine", "There was no difference in migraine with coffee.", "opposite"),
    ("Coffee does not reduce migraine", "Coffee had no effect on migraine.", "same"),
    ("Coffee is not associated with an increased risk of migraine", "Coffee increased the risk of migraine.", "opposite"),
    ("Coffee is associated with migraine", "Coffee increased migraine.", "unclear"),              # no direction in the claim
    ("Coffee reduces migraine", "Evidence that coffee reduces migraine is insufficient.", "unclear"),   # not a "no"
    ("Coffee reduces migraine", "Whether coffee increases migraine is unknown.", "unclear"),
    ("Coffee reduces migraine", "Coffee not only reduced migraine.", "same"),
    ("Vitamin B12 reduces homocysteine", "Lack of vitamin B12 increased homocysteine.", "unclear"),     # turned round
    ("Coffee reduces migraine", "Noise increased stress.", "unclear"),                            # other words around it
    ("Coffee reduces migraine", "Sleep increased, but migraine was reduced with coffee.", "same"),
    ("Coffee reduces migraine", "We studied more than 50 adults with migraine and coffee.", "unclear"),
])
def test_direction_is_compared_near_the_same_words(claim, sentence, expected):
    assert compare_direction(claim, sentence)[0] == expected


def test_the_direction_text_names_both_words(library):
    gate = run(library, "Coffee reduces migraine", "Coffee increased migraine.")["direction"]
    assert not gate.passed
    assert gate.text == "Direction: the claim says 'reduces', the sentence says 'increased'."


def test_the_opposite_direction_is_fine_for_a_contradiction(library):
    assert run(library, "Coffee reduces migraine", "Coffee increased migraine.", "CONTRADICT")["direction"].passed


def test_one_cited_sentence_that_fits_is_enough(library):
    doc = Document("d", "T", ("Coffee increased migraine on day one.", "Coffee reduced migraine after a week."))
    items = [Item(f"S{n}", Core(doc, n, 0.8, {}, {}), "found") for n in (1, 2)]
    board = SimpleNamespace(items=items, shown={("d", 1), ("d", 2)})
    assert check("Coffee reduces migraine", "SUPPORT", items, board, library)[-1].passed
