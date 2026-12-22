"""The problems of an input package, and the limits that keep their report small enough to store.

A package can come from anyone, so a report must not grow with it. One problem, written by
``json.dumps`` with its default escapes, never takes more than 3,000 bytes: the number of ids
and the encoded size of every piece of quoted document text are limited here.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import accumulate

from ..errors import SCNSimValidationError

SHOWN_IDS = 10
# The size of one quoted text in escaped JSON, where an emoji takes 12 bytes. A problem quotes
# at most 13 texts (10 ids, 2 in the message, 1 in the path) beside about 500 bytes of its own.
SHOWN_BYTES = 180
CUT_MARK = "…[shortened]"


@dataclass(frozen=True, slots=True)
class InputPackageProblem:
    """One problem in an input package.

    ``path`` is a JSON Pointer to the place, ``code`` a fixed word for the kind of problem,
    ``message`` an explanation for a person, and ``ids`` the nodes, elements, couplings or
    Ports involved. The wording of ``message`` may change between SCNSim versions.

    Names are quoted as the file wrote them. They may hold quotation marks, HTML or characters
    that change the direction of text, so escape them before showing them.
    """

    path: str
    code: str
    message: str
    ids: list[str]


@dataclass(frozen=True, slots=True)
class InputPackageSize:
    """How much an input package asks for, so that a caller can apply its own limits.

    ``line_sections`` adds up all transmission lines, ``max_line_conductors`` is the largest
    number of conductors in one of them, and ``s_values`` counts the complex values of S.
    """

    nodes: int
    elements: int
    couplings: int
    line_sections: int
    max_line_conductors: int
    ports: int
    frequencies: int
    s_values: int


class InputPackageError(SCNSimValidationError):
    """An input package was refused. The error lists the problems found in it.

    ``problems`` holds at most the requested number of :class:`InputPackageProblem` entries,
    while ``problem_count`` counts all that were found. ``size`` is ``None`` when the file could not be
    read far enough to count. Use ``to_dict()`` to store the refusal.
    """

    kind = "input_package"

    def __init__(
        self, problems: list[InputPackageProblem], problem_count: int, size: InputPackageSize | None
    ) -> None:
        self.problems = problems
        self.problem_count = problem_count
        self.size = size
        message = f"the input package has {problem_count} problem(s)"
        if problems:
            first = problems[0]
            message += f"; the first is {first.code} at '{first.path}': {first.message}"
            # The names are otherwise only in ``ids``, which a traceback does not show.
            unnamed = [f"'{name}'" for name in first.ids if f"'{name}'" not in first.message]
            if unnamed:
                message += f" (ids: {', '.join(unnamed)})"
        super().__init__(message, stage="input_package", evidence=self.to_dict())

    def to_dict(self) -> dict[str, object]:
        """Return the refusal as plain data that JSON and UTF-8 can always encode."""
        return {
            "problems": [asdict(problem) for problem in self.problems],
            "problem_count": self.problem_count,
            "size": None if self.size is None else asdict(self.size),
        }


class ProblemLog:
    """Counts every problem, and keeps only the first ``max_problems`` of them."""

    def __init__(self, max_problems: int) -> None:
        self.max_problems = max_problems
        self.count = 0
        self.kept: list[InputPackageProblem] = []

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
        self.kept.append(InputPackageProblem(path, code, message, [shown(name) for name in ids[:SHOWN_IDS]]))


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
