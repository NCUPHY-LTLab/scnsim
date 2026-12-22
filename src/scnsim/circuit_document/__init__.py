"""Circuits as plain data: check, load and solve a versioned JSON document.

A circuit document (format ``scnsim.circuit``, version 1) describes elements, inductive
couplings, Ports and frequencies in SI units. Another system can store it, approve it and
pass it on without running any uploaded code.

- :func:`check` finds every problem in the text, and never solves.
- :func:`load` returns the ``CircuitPlan`` and ``DirectSolveSpec`` the text describes.
- :func:`solve` returns the S matrix as a result document (format ``scnsim.scattering``).

All three take the JSON text itself, because a parsed object has already lost any field
that was written twice. They treat it as data from an untrusted source: nothing in it is run,
and no name in it is used as a file, address or command. Two limits stay with the caller: the
length of the text before :func:`check`, and the size that :func:`check` reports before
:func:`load` or :func:`solve`. The page "Circuits as JSON" in the documentation defines both
formats; their JSON Schemas are ``scnsim/_schemas/circuit-v1.schema.json`` and
``scnsim/_schemas/scattering-v1.schema.json``.
"""

from .checking import check
from .report import CircuitProblem, CircuitReport, CircuitSize
from .solving import load, solve

__all__ = ["CircuitProblem", "CircuitReport", "CircuitSize", "check", "load", "solve"]
