"""Public linear-mode values from one stored or detached mode body.

Memory and Workspace results call this same projection on the same body bits,
so both expose identical frequencies, shapes, residuals and node labels.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .. import units
from ..errors import EvidenceIntegrityError


def linear_mode_fields(frequencies_hz, shapes, residuals, evidence: Mapping[str, object]) -> dict[str, object]:
    node_ids, nodes = tuple(evidence["node_ids"]), tuple(evidence["nodes"])
    zero_count = int(evidence["zero_frequency_count"])
    frequencies, shapes, residuals = (np.asarray(value) for value in (frequencies_hz, shapes, residuals))
    modes = len(node_ids) - zero_count
    if (len(nodes) != len(node_ids) or frequencies.shape != (modes,)
            or shapes.shape != (len(node_ids), modes) or residuals.shape != (modes,)):
        raise EvidenceIntegrityError("Linear-mode arrays differ from their node and mode axes",
                                     stage="result_decode")
    return {
        "frequencies": units.registry.Quantity(frequencies, "hertz"),
        "shapes": units.registry.Quantity(shapes, "volt"),
        "residuals": units.registry.Quantity(residuals, "dimensionless"),
        "zero_frequency_count": zero_count,
        "nodes": nodes,
        "node_ids": node_ids,
        "reference": evidence["reference"],
    }
