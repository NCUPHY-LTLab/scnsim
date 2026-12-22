"""What ``check`` reports, and the limits that keep a report small enough to store.

A document can come from anyone, so a report must not grow with it. One problem, written by
``json.dumps`` with its default escapes, never takes more than 3,000 bytes: the number of ids
and the encoded size of every piece of quoted document text are limited here.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import accumulate

SHOWN_IDS = 10
# The size of one quoted text in escaped JSON, where an emoji takes 12 bytes. A problem quotes
# at most 13 texts (10 ids, 2 in the message, 1 in the path) beside about 500 bytes of its own.
SHOWN_BYTES = 180
CUT_MARK = "…[shortened]"


@dataclass(frozen=True, slots=True)
class CircuitProblem:
    """One problem in a circuit document.

    ``path`` is a JSON Pointer to the place, ``code`` a fixed word for the kind of problem,
    ``message`` an explanation for a person, and ``ids`` the nodes, elements, couplings or
    Ports involved. The wording of ``message`` may change between SCNSim versions.

    Names are quoted as the document wrote them. They may hold quotation marks, HTML or
    characters that change the direction of text, so escape them before showing them.
    """

    path: str
    code: str
    message: str
    ids: list[str]


@dataclass(frozen=True, slots=True)
class CircuitSize:
    """How much a circuit document asks for, so that a caller can apply its own limits."""

    nodes: int
    elements: int
    line_sections: int
    ports: int
    frequencies: int
    s_values: int


@dataclass(frozen=True, slots=True)
class CircuitReport:
    """The answer of ``check``: the problems found and the size of the circuit.

    ``problems`` holds at most ``max_problems`` entries while ``problem_count`` counts all
    of them. ``size`` counts what the document lists, and is ``None`` when the document
    could not be read far enough to count.
    """

    problems: list[CircuitProblem]
    problem_count: int
    size: CircuitSize | None

    @property
    def valid(self) -> bool:
        """Whether the document has no problem."""
        return self.problem_count == 0

    def to_dict(self) -> dict[str, object]:
        """Return the whole report as plain data that JSON and UTF-8 can always encode."""
        return {"valid": self.valid, **asdict(self)}


class ProblemLog:
    """Counts every problem, and keeps only the first ``max_problems`` of them."""

    def __init__(self, max_problems: int) -> None:
        self.max_problems = max_problems
        self.count = 0
        self.kept: list[CircuitProblem] = []

    def add(
        self, path: str, code: str, message: str, *quotes: str, ids: Sequence[str] = (), field: str | None = None
    ) -> None:
        """Record one problem.

        ``quotes`` are texts from the document that replace each ``{}`` in the message, and
        ``field`` is a field name from the document that ends the path. They are shortened
        only for a problem that is kept, so that millions of problems stay cheap to count.
        """
        self.count += 1
        if len(self.kept) >= self.max_problems:
            return
        if quotes:
            message = message.format(*(f"'{shown(text)}'" for text in quotes))
        if field is not None:
            path = f"{path}/{shown(_pointer_step(field))}"
        if len(ids) > SHOWN_IDS:
            message = f"{message} (ids lists the first {SHOWN_IDS} of {len(ids)})"
        self.kept.append(CircuitProblem(path, code, message, [shown(name) for name in ids[:SHOWN_IDS]]))

    def report(self, size: CircuitSize | None) -> CircuitReport:
        """Close the log into the report that callers receive."""
        return CircuitReport(self.kept, self.count, size)


def shown(text: str) -> str:
    """Return document text fit for a report: always encodable, and cut when it is long."""
    # Every character takes at least one byte, so the rest cannot fit and need not be read.
    # A lone surrogate has no UTF-8 encoding, so it is shown as its escape, such as \ud800.
    characters = [
        character.encode("utf-8", "backslashreplace").decode("utf-8") for character in text[: SHOWN_BYTES + 1]
    ]
    sizes = list(accumulate(_encoded_size(character) for character in characters))
    if not sizes or sizes[-1] <= SHOWN_BYTES:
        return "".join(characters)
    fitting = bisect_right(sizes, SHOWN_BYTES - _encoded_size(CUT_MARK))
    return "".join(characters[:fitting]) + CUT_MARK


def _encoded_size(text: str) -> int:
    """Return how many bytes a text takes inside the quotation marks of ``json.dumps``."""
    return len(json.dumps(text)) - 2


def _pointer_step(field: str) -> str:
    return field.replace("~", "~0").replace("/", "~1")
