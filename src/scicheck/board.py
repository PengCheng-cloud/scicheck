"""The board: the working memory of one check.

Core sentences are written on the board as S1, S2, ... It is everything the model can see
and everything it can cite. The board also remembers how each sentence got there and what
the model said about it. It lives as long as one check and is then sent with the answer.

Whole abstracts never get here. At most half of an abstract can be FOUND by a search. More
of it is only opened when the model asks for the neighbours of a sentence, and one sentence
of every abstract stays closed even then.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection, List, Optional, Sequence, Set, Tuple

from .core import Core

FOUND, NEIGHBOUR, SECOND, COUNTER = "found", "neighbour", "second search", "counter-check"
SHORT = 3                    # a text of up to 3 sentences is no abstract: its neighbours may show all of it
MAX_TITLE = 300              # characters of a title in the prompt


class NotShown(Exception):
    """The model named a sentence that is not on the board."""


@dataclass
class Item:
    """One sentence on the board."""
    id: str                      # "S1"
    core: Core
    how: str                     # found, neighbour, second search or counter-check
    grade: Optional[str] = None  # supports, contradicts or neither; None = the model has not judged it
    why: str = ""                # the model's reason, a few words
    of: str = ""                 # only for a neighbour: the id of the sentence it stands next to


class Board:
    def __init__(self, hide: Collection[Tuple[str, int]] = ()):
        """hide: (doc_id, sentence number) pairs that must never be used in this check."""
        self.items: List[Item] = []
        self._hide = set(hide)

    @property
    def shown(self) -> Set[Tuple[str, int]]:
        return {i.core.key for i in self.items}

    @property
    def best(self) -> float:
        return max((i.core.score for i in self.items), default=0.0)

    def item(self, name: Any) -> Item:
        """The sentence with this id. The name comes from the model, so it can be anything."""
        wanted = str(name).strip().upper()
        for i in self.items:
            if i.id == wanted:
                return i
        raise NotShown(f"there is no sentence {str(name)[:20]!r} on the board")

    # ---------------------------------------------------------------- what may be shown

    def _free(self, core: Core) -> bool:
        """Not hidden, not here yet, and not the last closed sentence of an abstract."""
        size = len(core.doc.sentences)
        here = sum(i.core.doc.doc_id == core.doc.doc_id for i in self.items)
        return (core.key not in self._hide and core.key not in self.shown
                and (size <= SHORT or here + 1 < size))

    def fits(self, core: Core) -> bool:
        """May a search put this sentence on the board? Searches never show more than half of a paper."""
        found = sum(i.core.doc.doc_id == core.doc.doc_id and i.how != NEIGHBOUR for i in self.items)
        return self._free(core) and found < (len(core.doc.sentences) + 1) // 2

    # ---------------------------------------------------------------- putting sentences on it

    def _put(self, core: Core, how: str, of: str = "") -> None:
        self.items.append(Item(f"S{len(self.items) + 1}", core, how, of=of))       # an id never changes later

    def add(self, cores: Sequence[Core], how: str = FOUND) -> int:
        """Write these sentences on the board. Returns how many were new."""
        before = len(self.items)
        for core in cores:
            if self.fits(core):
                self._put(core, how)
        return len(self.items) - before

    def neighbours(self, name: Any, ranked: Sequence[Core]) -> int:
        """Open the sentence before and after this one (sentence window). Returns how many were new.

        ranked: all scored sentences of the papers that were read, so a neighbour has its points too.
        """
        item, before = self.item(name), len(self.items)
        scored = {c.key: c for c in ranked}
        for n in (item.core.n - 1, item.core.n + 1):
            core = scored.get((item.core.doc.doc_id, n))
            if core and self._free(core):
                self._put(core, NEIGHBOUR, of=item.id)
        return len(self.items) - before

    # ---------------------------------------------------------------- the text for the prompt

    def render(self, items: Optional[Sequence[Item]] = None) -> str:
        """The board as text: each paper once with its title, below it its sentences.

        items: only these sentences (used when the model grades only the new ones).
        """
        items = self.items if items is None else items
        ids = {i.id for i in items}
        lines: List[str] = []

        def write(item: Item) -> None:
            place = ""
            if item.of:
                side = "before" if item.core.n < self.item(item.of).core.n else "after"
                place = f" (directly {side} {item.of})"
            lines.append(f"{item.id}{place}: {item.core.text}")
            for other in items:
                if other.of == item.id:              # a neighbour stands directly below its sentence
                    write(other)

        for doc_id in dict.fromkeys(i.core.doc.doc_id for i in items):
            mine = [i for i in items if i.core.doc.doc_id == doc_id]
            lines.append(f"Title (only context): {mine[0].core.doc.title[:MAX_TITLE]}")
            for item in mine:
                if item.of not in ids:
                    write(item)
        return "\n".join(lines)
