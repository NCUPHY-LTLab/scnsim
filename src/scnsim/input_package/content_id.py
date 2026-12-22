"""The ``input_id`` of an input package: a SHA-256 of what its circuit document says.

The calculation belongs to version 1 of the format ``scnsim.circuit`` and is specified in the
documentation. It must never change: a stored id has to match on every computer, with every
later version of SCNSim.
"""

from __future__ import annotations

from ..canonical import float64_hex, sha256_hex

# Counted, not measured: these stay exact however large they are.
_WHOLE_NUMBERS = frozenset({"version", "sections"})


def content_id(document: object) -> str:
    """Return the id of a checked document, which does not depend on how its JSON is spelled."""
    return sha256_hex(_spelled_one_way(document))


def _spelled_one_way(value: object, field: str | None = None) -> object:
    """Replace every measured number by the bits of the float that SCNSim calculates with."""
    if isinstance(value, dict):
        return {name: _spelled_one_way(entry, name) for name, entry in value.items()}
    if isinstance(value, list):
        return [_spelled_one_way(entry) for entry in value]
    if isinstance(value, str) or field in _WHOLE_NUMBERS:
        return value
    return float64_hex(value + 0.0)  # adding zero turns -0.0 into 0.0
