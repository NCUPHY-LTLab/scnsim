"""The public evidence of a root-type Result, the same in Memory and a Workspace.

Both storages hold the same root record: the Newton, closure and certificate
facts of the certified root, without the solver's working state at the root.
Each reader passes that record here with the values it already holds; this
module adds only what the request and the Result name. It runs no numerics.
"""
from __future__ import annotations

from collections.abc import Mapping

from .. import units


def root_evidence(record: Mapping[str, object], spec: Mapping[str, object], *,
                  null_vector: object = None, branches: tuple = ()) -> dict[str, object]:
    """Return ``result.evidence`` of one diagonal root, operator-element root,
    hybridized pole, transfer zero or residue-normalised coupling."""
    evidence = dict(record)
    kind = spec["type"]
    if kind == "operator_element_root":
        evidence["row"] = spec["row"]
        evidence["column"] = spec["column"]
    elif kind == "transfer_zero":
        evidence["family"] = spec["family"]
        evidence["input"] = spec["input_coordinate"]
        evidence["output"] = spec["output_coordinate"]
    elif kind == "hybridized_pole":
        evidence["null_vector"] = units.registry.Quantity(null_vector, "dimensionless")
    elif kind == "residue_normalized_coupling":
        evidence["branches"] = tuple(branches)
    return evidence


def coupling_branch(*, role: str, binding: Mapping[str, object], root: object, slope: object,
                    record: Mapping[str, object], null_vector: object, residue: object) -> dict[str, object]:
    """One entry of a coupling's ``branches``: the branch root and its own record."""
    branch = {
        "role": role,
        "binding": binding,
        "root": units.registry.Quantity(root, "radian / second"),
        "slope": units.registry.Quantity(slope, "siemens"),
        "certificates": record,
    }
    if null_vector is not None:
        branch["null_vector"] = units.registry.Quantity(null_vector, "dimensionless")
    branch["residue"] = units.registry.Quantity(residue, "ohm")
    return branch
