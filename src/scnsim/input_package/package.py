"""Check the file of an input package, and solve exactly the content that was checked."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..authoring import CircuitPlan
from ..specs import DirectSolveSpec
from .checking import read_circuit
from .content_id import content_id
from .parsing import parse_json
from .problems import InputPackageError, InputPackageSize, ProblemLog
from .solving import build_circuit, solve_circuit


def check_input_package(
    path: str | os.PathLike[str], *, expected_input_id: str | None = None, max_problems: int = 20
) -> InputPackage:
    """Check an input package, and return it only when it has no problem.

    Checking neither solves the circuit nor imports JAX. A package with problems raises
    :class:`InputPackageError`, which lists at most ``max_problems`` of them and counts all that
    were found. A file that cannot be read raises ``OSError``.

    One call finds every problem that can be judged on its own. A check that needs a whole group
    of values (one connected set of couplings, one line matrix, the paths to ground) runs once
    every value in that group can be read. Until then the package is refused for the value that
    cannot be read, so a corrected file may show another problem.

    Give ``expected_input_id`` whenever the file comes from someone else: a file with any
    other content is then refused. It is the ``input_id`` of the package that was approved.

    There is no built-in limit on size, so set two limits of your own for such a file:

    1. Limit the size of the file before this call, because time and memory grow with it.
       Measure and check a finished copy that nobody else can change, because the file is
       opened after you measured it.
    2. Compare ``package.size`` with what your machine can solve before ``package.load()``
       or ``package.solve()``. A transmission line with a billion ``sections`` takes only a
       few characters and is valid, but solving it would exhaust the memory.
    """
    _require_input_id(expected_input_id)
    _require_count(max_problems)
    content = Path(path).read_bytes()
    log = ProblemLog(max_problems)
    document, size = read_circuit(content, log)
    if log.count == 0:
        input_id = content_id(document)
        if expected_input_id in (None, input_id):
            return _checked_package(input_id, size, content)
        log.add("", "input_id_mismatch", f"expected input_id {expected_input_id}, but this content has {input_id}")
    raise InputPackageError(log.kept, log.count, size)


@dataclass(frozen=True, slots=True, init=False)
class InputPackage:
    """An input package without problems, from :func:`check_input_package`.

    ``input_id`` identifies the content: the circuit, its Ports and its frequencies. ``size``
    counts what solving it asks for. The package keeps the content that was checked and never
    reads the file again.
    """

    input_id: str
    size: InputPackageSize
    # Bytes, because nobody can change them after the check.
    _content: bytes = field(repr=False)

    def __init__(self) -> None:
        raise TypeError("an InputPackage comes from check_input_package(), which checks the file first")

    def load(self) -> tuple[CircuitPlan, DirectSolveSpec]:
        """Return the circuit and its frequencies as new SCNSim objects.

        There is no built-in limit on size: compare :attr:`size` with your own limits first.
        """
        return build_circuit(parse_json(self._content))

    def solve(self) -> dict[str, object]:
        """Solve the circuit and return its S matrix as a result document.

        The result is plain data for ``json.dumps``, in the format ``scnsim.scattering``
        version 1. It names the Ports in the order of the package and records this package's
        ``input_id`` in ``source_input``. Solving writes no file and opens no network
        connection. A package can be valid and still fail, for example when its values are too
        extreme; an ``SCNSimError`` is then raised and there is no partial result.

        There is no built-in limit on size: compare :attr:`size` with your own limits first.
        """
        return solve_circuit(parse_json(self._content), self.input_id)


def _checked_package(input_id: str, size: InputPackageSize, content: bytes) -> InputPackage:
    package = object.__new__(InputPackage)
    for name, value in (("input_id", input_id), ("size", size), ("_content", content)):
        object.__setattr__(package, name, value)
    return package


def _require_input_id(expected: str | None) -> None:
    """Refuse a mistyped expectation: it says nothing about the file."""
    if expected is None:
        return
    if not isinstance(expected, str):
        raise TypeError("expected_input_id must be text")
    if not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("expected_input_id must be a SHA-256 in 64 lower-case hexadecimal digits")


def _require_count(max_problems: int) -> None:
    if isinstance(max_problems, bool) or not isinstance(max_problems, int):
        raise TypeError("max_problems must be an integer")
    if max_problems < 0:
        raise ValueError("max_problems must not be negative")
