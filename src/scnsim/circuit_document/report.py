"""What ``check`` reports, and the limits that keep a report small enough to store.

A document can come from anyone, so a report never grows with it: the number of problems,
the ids in one problem and every piece of quoted document text are all limited here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

SHOWN_CHARACTERS = 200
SHOWN_IDS = 20
CUT_MARK = "…[shortened]"


@dataclass(frozen=True, slots=True)
class CircuitProblem:
    """One problem in a circuit document.

    ``path`` is a JSON Pointer to the place, ``code`` a fixed word for the kind of problem,
    ``message`` an explanation for a person, and ``ids`` the nodes, elements, couplings or
    Ports involved. The wording of ``message`` may change between SCNSim versions.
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

    def add(self, path: str, code: str, message: str, ids: Sequence[str] = ()) -> None:
        """Record one problem; quoted text in ``path`` and ``message`` is already shortened."""
        self.count += 1
        if len(self.kept) >= self.max_problems:
            return
        if len(ids) > SHOWN_IDS:
            message = f"{message} (ids lists the first {SHOWN_IDS} of {len(ids)})"
        self.kept.append(CircuitProblem(path, code, message, [shown(name) for name in ids[:SHOWN_IDS]]))

    def report(self, size: CircuitSize | None) -> CircuitReport:
        """Close the log into the report that callers receive."""
        return CircuitReport(self.kept, self.count, size)


def shown(text: str) -> str:
    """Return document text fit for a report: UTF-8 encodable, at most 200 characters."""
    # Cutting before escaping bounds the work. A lone surrogate has no UTF-8 encoding, so it
    # is shown as its escape, such as \ud800.
    text = text[: SHOWN_CHARACTERS + 1].encode("utf-8", "backslashreplace").decode("utf-8")
    if len(text) <= SHOWN_CHARACTERS:
        return text
    return text[: SHOWN_CHARACTERS - len(CUT_MARK)] + CUT_MARK


def quoted(text: str) -> str:
    """Return document text in quotation marks, for use inside a message."""
    return f"'{shown(text)}'"


def pointer(field: str) -> str:
    """Return a field name written in the document as one step of a JSON Pointer."""
    return shown(field.replace("~", "~0").replace("/", "~1"))
