"""Load papers and split text into sentences.

A paper is a title plus a list of sentences. Sentence numbers matter: every
citation in SciCheck is "paper X, sentence N", so the text must never change
after it is loaded.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    sentences: tuple          # sentence texts in order; sentence 1 is sentences[0]
    source: str = ""

    @property
    def full_text(self) -> str:
        return f"{self.title}. {' '.join(self.sentences)}".strip()


def one_line(text: str) -> str:
    """Join all white space, so a line break in a paper can never look like a new prompt line."""
    return " ".join((text or "").split())


def load_corpus(path: str | Path) -> List[Document]:
    """Read a .jsonl file with one paper per line: doc_id, title, sentences (or abstract)."""
    docs: List[Document] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            sentences = [one_line(s) for s in row.get("sentences") or []]
            if not sentences:
                sentences = split_sentences(row.get("abstract", ""))
            docs.append(Document(str(row["doc_id"]), one_line(row.get("title", "")),
                                 tuple(sentences), row.get("source", "")))
    if not docs:
        raise ValueError(f"the library is empty: {path}")
    return docs


# A full stop after one of these is not the end of a sentence.
_SHORT_FORMS = {
    "p", "pp", "vs", "al", "fig", "figs", "eq", "ref", "refs", "no", "nos", "dr", "prof",
    "mr", "mrs", "ms", "st", "approx", "ca", "cf", "etc", "resp", "vol", "pp", "sp", "spp",
}
_LETTERS = re.compile(r"[A-Z]|([A-Za-z]\.)+[A-Za-z]")          # "J", "U.S", "e.g", "i.p"
_POSSIBLE_END = re.compile(r"""[.!?]["')\]]*\s+(?=["'(\[]?[A-Z0-9])""")


def split_sentences(text: str) -> List[str]:
    """Split text into sentences. When unsure, join.

    A joined sentence is still exact text from the paper; a wrong cut is not.
    We cut only at . ! ? followed by a space and a capital letter or digit,
    and not after short forms ("Fig.", "e.g.", "U.S.") or a single capital letter ("J.").
    """
    text = one_line(text)
    out, start = [], 0
    for m in _POSSIBLE_END.finditer(text):
        before = text[start:m.start()]
        last_word = before.split(" ")[-1].lstrip("([\"'")
        if text[m.start()] == ".":
            if last_word.lower() in _SHORT_FORMS or _LETTERS.fullmatch(last_word):
                continue
        out.append(text[start:m.end()].strip())
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def paper_from_text(doc_id: str, text: str, source: str = "own") -> Document:
    """Make a paper from a text file. The first line is the title if more text follows and it is short."""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if not lines:
        raise ValueError(f"{doc_id} has no text")
    title = doc_id
    if len(lines) > 1 and len(lines[0]) <= 300:
        title = lines.pop(0).lstrip("# ")
    return Document(doc_id, one_line(title), tuple(split_sentences(" ".join(lines))), source)
