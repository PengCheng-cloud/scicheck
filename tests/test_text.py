import json

import pytest

from scicheck.corpus import load_corpus, split_sentences
from scicheck.tokenize import tokenize


@pytest.mark.parametrize("text, wanted", [
    ("It fell. It rose.", ["It fell.", "It rose."]),
    ("Many drugs, e.g. Aspirin, i.e. Pills, help. Others do not.", ["Many drugs, e.g. Aspirin, i.e. Pills, help.", "Others do not."]),
    ("The effect was small (p = 0.05). We stopped.", ["The effect was small (p = 0.05).", "We stopped."]),
    ("Code is at https://react-lm.github.io/ now. Try it.", ["Code is at https://react-lm.github.io/ now.", "Try it."]),
    ("See doi 10.1038/ng894. It is old.", ["See doi 10.1038/ng894.", "It is old."]),
    ("As in Fig. 2 and by Smith et al. Then we left.", ["As in Fig. 2 and by Smith et al. Then we left."]),      # unsure: join
    ("J. Smith wrote it. We agree.", ["J. Smith wrote it.", "We agree."]),
    ("We gave vitamin D. The dose was low.", ["We gave vitamin D. The dose was low."]),                             # unsure: join
    ("It fell. p53 is a gene.", ["It fell. p53 is a gene."]),                                                       # unsure: join
    ("Did it work? Yes! (It did.) 40 patients left.", ["Did it work?", "Yes!", "(It did.)", "40 patients left."]),
    ("One\nsentence over\n two lines. Next.", ["One sentence over two lines.", "Next."]),
    ("The U.S. Preventive Task Force agrees. We gave it i.p. 24 h before.", ["The U.S. Preventive Task Force agrees.", "We gave it i.p. 24 h before."]),
    ("no full stop", ["no full stop"]),
    ("", []),
])
def test_split_sentences(text, wanted):
    assert split_sentences(text) == wanted


def test_no_text_is_lost_when_splitting():
    text = "A (b) c. D e.g. F? G! H 1.5 mg. 'I j.' K."
    assert " ".join(split_sentences(text)) == text


def test_single_letters_and_digits_stay():
    assert tokenize("IL-6 increases inflammation") != tokenize("IL-4 increases inflammation")
    assert "d" in tokenize("vitamin D")


def test_word_forms_become_one_word_and_common_words_go():
    assert set(tokenize("reduced reduces reducing the of and")) == {"reduc"}


def test_library_text_is_one_line(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text(json.dumps({"doc_id": 1, "title": "a\nb", "sentences": ["x  y\n z"]}) + "\n")
    doc = load_corpus(f)[0]
    assert (doc.doc_id, doc.title, doc.sentences) == ("1", "a b", ("x y z",))


def test_empty_library_is_an_error(tmp_path):
    (tmp_path / "x.jsonl").write_text("\n")
    with pytest.raises(ValueError):
        load_corpus(tmp_path / "x.jsonl")
