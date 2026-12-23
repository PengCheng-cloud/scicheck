"""The result of one check, and the one gate every verdict must pass.

The model only names a paper and sentence numbers. The text on the card is
copied from the paper by this file, so a source sentence cannot be invented.
The model's short reason is free text; it is shown, but it is not checked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

from .corpus import Document

SUPPORT, CONTRADICT, NOT_ENOUGH = "SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"
CHECKED, NOT_CHECKED = "checked", "not_checked"

Shown = Collection[Tuple[str, int]]        # (doc_id, sentence number) pairs that were in the prompt


class NotShown(Exception):
    """The model cited something it was not shown."""


@dataclass
class Answer:
    claim: str
    status: str                             # "checked", or "not_checked" if the model could not be used
    label: Optional[str]                    # None when not checked
    reason: str
    source: Optional[Dict[str, Any]] = None     # only for SUPPORT and CONTRADICT
    closest: List[Dict[str, Any]] = field(default_factory=list)     # similar sentences, NOT evidence
    papers_read: List[Dict[str, str]] = field(default_factory=list)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    calls: int = 0
    tokens: int = 0
    seconds: float = 0.0
    model: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def make_source(doc: Document, numbers: Sequence[int], shown: Shown) -> Dict[str, Any]:
    """Build the source of a verdict. Raises NotShown if any sentence was not in the prompt."""
    if not numbers:
        raise NotShown("no sentence number was given")
    for n in numbers:
        if (doc.doc_id, n) not in shown:
            raise NotShown(f"sentence {n} of this paper was not shown")
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "sentences": [{"number": n, "text": doc.sentences[n - 1]} for n in sorted(set(numbers))],
        "abstract": list(doc.sentences),
    }


def similar(items: Sequence[Tuple[Document, int]]) -> List[Dict[str, Any]]:
    return [{"doc_id": d.doc_id, "title": d.title, "number": n, "text": d.sentences[n - 1]}
            for d, n in items]
