import pytest

from scicheck.bm25 import BM25Index
from scicheck.hybrid import W_BM25, W_VECTOR, fuse
from scicheck.pipeline import Pipeline, closest_sentences


def test_bm25_rare_words_count_more():
    index = BM25Index([["cancer", "rare"], ["cancer", "cancer"], ["cancer"]])
    assert index.idf["rare"] > index.idf["cancer"] > 0
    assert index.search(["rare", "cancer"], 3)[0][0] == 0


def test_bm25_repeating_a_word_helps_less_and_less():
    one, two, three = (BM25Index([["x"] * n + ["y"] * (9 - n), ["z"] * 9]).score(["x"], 0) for n in (1, 2, 3))
    assert two - one > three - two > 0


def test_bm25_long_papers_are_held_back():
    index = BM25Index([["x"], ["x"] + ["y"] * 50])
    assert index.score(["x"], 0) > index.score(["x"], 1)


def test_fuse_scales_both_lists_before_adding():
    merged = dict(fuse([(1, 30.0), (2, 10.0)], [(2, 0.9), (3, 0.5)], 5))
    assert merged == {1: W_BM25, 2: W_VECTOR, 3: 0.0}


def test_fuse_with_an_empty_or_flat_list():
    assert fuse([], [(4, 0.3)], 5) == [(4, W_VECTOR)]
    assert fuse([], [], 5) == []


def test_right_paper_comes_first(library):
    assert library.retrieve("Statins lower LDL cholesterol")[0].doc_id == "m1"
    assert library.retrieve("IL-6 is higher in arthritis")[0].doc_id == "m3"


def test_hidden_papers_never_appear(library):
    for claim in ("Statins lower LDL cholesterol", "statins cholesterol trial adults"):
        assert "m1" not in {d.doc_id for d in library.retrieve(claim, 12, exclude=["m1"])}


def test_two_papers_with_the_same_id_are_an_error(library):
    with pytest.raises(ValueError):
        Pipeline([library.docs[0], library.docs[0]], encoder=lambda t: [[1.0]] * len(t))


def test_closest_sentences_are_numbered_from_one(library):
    doc, number = closest_sentences("caffeine reduced sleep quality", library.docs, library.bm25.idf)[0]
    assert (doc.doc_id, number) == ("m2", 2)


def test_missing_library_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="make data"):
        Pipeline.load(tmp_path / "none.jsonl")
