"""The heart with its real, learned weights. The other tests use simple weights, so they would not notice a wrong sign here."""

import pytest

from scicheck import core
from scicheck.agent import check_papers
from scicheck.core import CoreFinder, closest, pick
from scicheck.corpus import Document
from scicheck.llm_client import LLMClient
from scicheck.pipeline import Pipeline

from conftest import fake_encoder

CLAIM = "Zinc shortens the common cold"
FILLER = ("Many people are ill in winter.", "The weather changes every week.", "Schools are full of children.")
PROOF = "Zinc shortens the common cold by two days."


def finder(*papers):
    library = Pipeline(list(papers), encoder=fake_encoder)
    real = core.load_weights(core.WEIGHTS_FILE)
    f = CoreFinder(library, real["weights"])
    f.low, f.high, f.floor, f.weakest = real["raw_low"], real["raw_high"], real["floor"], real["weakest"]
    return f


def ranked(*papers, claim=CLAIM):
    return finder(*papers).rank(claim, papers)


def points(cores, doc_id, n):
    return sum(next(c for c in cores if c.key == (doc_id, n)).parts.values())


def test_the_proof_sentence_wins():
    paper = Document("a", "A trial of zinc", FILLER + (PROOF, "More trials are needed."))
    assert ranked(paper)[0].key == ("a", 4)


def test_every_signal_has_a_learned_weight():
    weights = core.load_weights(core.WEIGHTS_FILE)["weights"]
    assert set(weights) == set(core.KEYS) and weights["method_words"] < 0 and weights["last"] < 0
    assert all(w > 0 for k, w in weights.items() if k not in ("method_words", "last"))


def test_later_in_the_abstract_is_better():
    paper = Document("a", "A trial", (FILLER[0], PROOF, FILLER[1], FILLER[2], PROOF, FILLER[0]))
    cores = ranked(paper)
    assert points(cores, "a", 5) > points(cores, "a", 2)


def test_a_paper_found_early_is_better():
    text = FILLER + (PROOF,)
    cores = ranked(Document("first", "A trial", text), Document("second", "A trial", text), Document("third", "A trial", text))
    assert points(cores, "first", 4) > points(cores, "second", 4) > points(cores, "third", 4)


def test_the_order_of_own_papers_does_not_count(llm):
    """Nobody searched for them. With the learned weights the first paper would get a bonus only for its place."""
    drugs = ("Zinc", "Honey", "Garlic", "Ginger", "Sleep", "Vitamin C")
    papers = [Document(f"own-{i}", f"A trial of {x}", (*FILLER, f"{x} shortens the common cold by {i} days.", f"{x} is cheap."))
              for i, x in enumerate(drugs, 2)]
    boards = []
    for order in (papers, papers[::-1]):
        a = check_papers(CLAIM, order, LLMClient(llm.settings), finder=finder(*papers))
        boards.append({(r["doc_id"], r["number"]): r["score"] for r in a.board})
    assert boards[0] == boards[1] and len(boards[0]) == 8


def test_a_method_sentence_loses_points():
    same = "zinc and the common cold in adults."
    paper = Document("a", "A trial", (FILLER[0], f"We measured {same}", f"We described {same}", FILLER[1], FILLER[2]))
    method, other = (next(c for c in ranked(paper) if c.n == n) for n in (2, 3))
    assert method.parts["method_words"] < 0 == other.parts.get("method_words", 0)


def test_a_good_neighbour_helps():
    lonely = Document("a", "Trial", (FILLER[0], FILLER[1], FILLER[2], PROOF))
    c = {x.n: x.signals["neighbour"] for x in ranked(lonely)}
    assert c[3] == 1.0 > c[1]


@pytest.mark.parametrize("claim, stopped", [(CLAIM, False), ("Bitcoin will rise next year", True)])
def test_the_floor_looks_at_closeness_and_not_at_the_score(claim, stopped):
    paper = Document("a", "Zinc and the cold", FILLER + (CLAIM + ".",))      # the word-counting test encoder needs a near copy
    f = finder(paper)
    cores = f.rank(claim, [paper])
    assert (closest(pick(cores)) < f.floor) is stopped
    assert cores[0].score > 0                     # there is always a best sentence, also for a claim about nothing here


# ---------------------------------------------------------------- every signal must do its work, not only have a weight

def signals_of(*texts, claim=CLAIM, title="A trial"):
    """The signals of the sentences of one paper, in the order they were given."""
    paper = Document("a", title, texts)
    return [c.signals for c in sorted(ranked(paper, claim=claim), key=lambda c: c.n)]


def test_signal_rare_words_covered():
    """Every paper here is about colds, one is about zinc. So "zinc" says more than "cold"."""
    papers = [Document("a", "A trial", ("A cold winter", "Some zinc", "Schools open"))] + [Document(x, "A trial", ("A cold day",)) for x in "bcd"]
    c = {x.key: x.signals["coverage"] for x in ranked(*papers, claim="zinc cold")}
    assert c["a", 2] > c["a", 1] > c["a", 3] == 0


def test_signal_similar_meaning_reads_the_sentence_alone():
    near, far = signals_of("Zinc shortens the cold", "Schools are full")
    assert near["meaning"] == 1 and far["meaning"] == 0


def test_signal_meaning_with_title():
    """"It shortened illness." names no drug. Only the title tells what "it" is."""
    text = ("It shortened illness.", "Schools are full.")
    one, two = Document("zinc", "Zinc shortens the common cold", text), Document("other", "Teachers in large schools", text)
    c = {x.key: x.signals for x in ranked(one, two)}
    assert c["zinc", 1]["meaning"] == c["other", 1]["meaning"]
    assert c["zinc", 1]["meaning_title"] > c["other", 1]["meaning_title"]


@pytest.mark.parametrize("text, value", [("We found that zinc works.", 1), ("CONCLUSIONS Zinc is associated with shorter colds.", 1),
                                         ("Zinc is a metal.", 0)])
def test_signal_result_words(text, value):
    assert signals_of(text)[0]["result_words"] == value


def test_signal_length_grows_up_to_60_words():
    short, long, longer = signals_of("zinc " * 6, "zinc " * 60, "zinc " * 90)
    assert (short["length"], long["length"], longer["length"]) == (0.1, 1, 1)


def test_signal_same_numbers():
    both, one, none = signals_of("It fell by 5% in 12 days.", "It fell by 5%.", "It fell.", claim="Zinc cuts colds by 5% in 12 days")
    assert (both["numbers"], one["numbers"], none["numbers"]) == (1, 0.5, 0)
    assert signals_of("It fell by 5%.")[0]["numbers"] == 0           # the claim has no number: nothing to win


def test_signal_last_sentence():
    assert [s["last"] for s in signals_of("One.", "Two.", "Three.")] == [0, 0, 1]
