"""The per-length matrices of a transmission line, and what SCNSim accepts as one.

``RLGC`` owns the physical rules (symmetry, sign pattern, definiteness). Both the check and
the building of a Plan go through :func:`line_rlgc`, so they cannot disagree.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .. import units as u
from ..authoring import RLGC
from ..errors import SCNSimValidationError

# Document field: the RLGC argument it fills and its SI unit.
LINE_MATRICES = {
    "resistance_ohm_per_meter": ("resistance_per_length", u.ohm / u.meter),
    "inductance_henry_per_meter": ("inductance_per_length", u.henry / u.meter),
    "conductance_siemens_per_meter": ("conductance_per_length", u.siemens / u.meter),
    "capacitance_farad_per_meter": ("capacitance_per_length", u.farad / u.meter),
}


def line_rlgc(matrices: Mapping[str, Sequence[Sequence[float]]]) -> RLGC:
    """Build the ``RLGC`` of one line from its four document matrices."""
    conductors = len(matrices["capacitance_farad_per_meter"])
    quantities = {
        argument: real_matrix(matrices[field]) * unit
        for field, (argument, unit) in LINE_MATRICES.items()
    }
    # Extreme but finite entries may overflow inside the tests of RLGC, which then refuses them.
    with np.errstate(all="ignore"):
        return RLGC(conductors=conductor_names(conductors), reference_conductor="reference", **quantities)


def matrix_refusals(matrices: Mapping[str, Sequence[Sequence[float]]]) -> dict[str, str]:
    """Return why SCNSim refuses each matrix, by document field; empty when it accepts the line."""
    if _refusal(matrices) is None:
        return {}
    # RLGC names only the first fault, so ask again about each matrix beside three harmless ones.
    count = len(matrices["capacitance_farad_per_meter"])
    zero, identity = np.zeros((count, count)), np.eye(count)
    harmless = dict(zip(LINE_MATRICES, (zero, identity, zero, identity)))
    refusals = {field: _refusal({**harmless, field: matrices[field]}) for field in LINE_MATRICES}
    return {field: reason for field, reason in refusals.items() if reason is not None}


def conductor_names(count: int) -> tuple[str, ...]:
    """Name the conductors of a line in the order of its node lists."""
    return tuple(f"conductor {index + 1}" for index in range(count))


def real_matrix(rows: Sequence[Sequence[float]]) -> np.ndarray:
    """Return document rows as floats; adding zero turns -0.0 into 0.0."""
    # RLGC compares the bits of mirrored entries, so -0.0 beside 0.0 would not be symmetric.
    return np.array(rows, dtype=np.float64) + 0.0


def _refusal(matrices: Mapping[str, Sequence[Sequence[float]]]) -> str | None:
    try:
        line_rlgc(matrices)
    except (SCNSimValidationError, ValueError) as error:
        return str(error)
    return None
