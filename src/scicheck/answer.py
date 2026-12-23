"""The result of one check.

    SUPPORT, CONTRADICT   one paper decides the claim, with its sentence
    CONFLICT              one paper supports the claim, another one contradicts it; both sentences are shown
    NOT_ENOUGH_INFO       no sentence decides the claim; `missing` says what kind of sentence would
    status "not_checked"  something failed, so there is no result (never a guess)

The model only names sentences of the board, for example S3. The text of a source is copied
from the paper by this file, so a source sentence cannot be invented. The model's short
reason is free text; it is shown, but it is not checked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .board import Board, Item, NotShown

SUPPORT, CONTRADICT, CONFLICT, NOT_ENOUGH = "SUPPORT", "CONTRADICT", "CONFLICT", "NOT_ENOUGH_INFO"
CHECKED, NOT_CHECKED = "checked", "not_checked"


@dataclass
class Answer:
    claim: str
    status: str                             # "checked", or "not_checked" if something failed
    label: Optional[str]                    # None when not checked
    reason: str
    source: Optional[Dict[str, Any]] = None      # the sentence behind SUPPORT, CONTRADICT and CONFLICT
    against: Optional[Dict[str, Any]] = None     # only for CONFLICT: the sentence of the other side
    missing: str = ""                            # what kind of sentence would have decided the claim
    board: List[Dict[str, Any]] = field(default_factory=list)       # everything the model could see
    gates: List[Dict[str, Any]] = field(default_factory=list)       # the checks of gates.py
    funnel: Dict[str, int] = field(default_factory=dict)            # from all papers down to the cited sentence
    papers_read: List[Dict[str, str]] = field(default_factory=list)
    steps: List[Dict[str, Any]] = field(default_factory=list)       # the trace: who did what, how long, how many tokens
    calls: int = 0
    tokens: int = 0
    seconds: float = 0.0
    model: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def make_source(items: Sequence[Item], says: str, board: Board) -> Dict[str, Any]:
    """Build one side of a verdict from sentences of the board, all from the same paper."""
    for i in items:
        if i.core.key not in board.shown:
            raise NotShown(f"sentence {i.id} was not shown")
    strongest = max(items, key=lambda i: i.core.score).core
    doc, numbers = strongest.doc, sorted({i.core.n for i in items})
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "says": says,                                   # SUPPORT or CONTRADICT
        "sentences": [{"number": n, "text": doc.sentences[n - 1]} for n in numbers],
        "score": strongest.score,
        "signals": strongest.signals,
        "abstract": list(doc.sentences),                # for the reader; the model did not get it
    }


def board_rows(board: Board) -> List[Dict[str, Any]]:
    """The board as plain data for the page."""
    return [{"id": i.id, "doc_id": i.core.doc.doc_id, "title": i.core.doc.title, "number": i.core.n,
             "text": i.core.text, "score": i.core.score, "parts": i.core.parts,
             "grade": i.grade, "why": i.why, "how": i.how} for i in board.items]
