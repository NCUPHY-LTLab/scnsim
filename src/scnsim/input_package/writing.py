"""Write the circuit that a ``CircuitRun`` would solve as the file of an input package.

A Run already holds its circuit as a flat list of the six element kinds of the format, joined
by nets. This module gives every part and net a name, puts the values of one parameter point in
place, and applies the rules of ``check_input_package`` before any file exists.
"""

from __future__ import annotations

import errno
import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from uuid import uuid4

import numpy as np

from ..authoring import ParameterSet, ParameterSpace
from ..authoring.resolution import ResolvedPlanPoint
from ..compilation.compiler import parameter_key, parameter_values, resolve_fields
from ..compilation.mesh import matrix, quantity, realize_line
from ..compilation.models import MeshSpec
from ..errors import SCNSimCapabilityError
from ..specs import DirectSolveSpec
from .checking import ELEMENT_VALUES, FORMAT, GROUND, VERSION
from .line_matrices import LINE_MATRICES
from .package import InputPackage, check_content
from .problems import InputPackageError

type _Path = tuple[str, ...]

# Document field of a two-terminal element: the field of a Plan that holds its value.
_PLAN_FIELDS = {
    "resistance_ohm": "resistance",
    "capacitance_farad": "capacitance",
    "inductance_henry": "inductance",
    "josephson_inductance_henry": "josephson_inductance",
    "junction_capacitance_farad": "junction_capacitance",
}


def write_circuit(
    path: str | os.PathLike[str],
    *,
    plan: Mapping,
    view: Mapping,
    spec: DirectSolveSpec,
    parameters: ParameterSet | ParameterSpace | None,
    resolve_point: Callable[[ParameterSet | None], ResolvedPlanPoint],
) -> InputPackage:
    """Write one request of a Run to a new file, or raise and leave no file.

    ``plan`` is the Run's Plan document, ``view`` the lineage of the requested View, and
    ``resolve_point`` completes a ``ParameterSet`` with the baseline values, as for a solve.
    """
    if not isinstance(spec, DirectSolveSpec):
        raise TypeError("spec must be a DirectSolveSpec")
    _refuse_what_the_format_cannot_hold(plan, view, spec, parameters)
    document = _circuit_document(plan, resolve_point(parameters).parameter_record, spec)
    content = _json_text(document).encode("utf-8")
    package = _checked(content)
    _write_new_file(Path(path), content)
    return package


# ---- What a package cannot say


def _refuse_what_the_format_cannot_hold(
    plan: Mapping, view: Mapping, spec: DirectSolveSpec, parameters: object
) -> None:
    """Name everything in the request that has no place in the format, all in one error."""
    reasons = []
    if isinstance(parameters, ParameterSpace):
        reasons.append("parameters is a ParameterSpace: a package holds one point, so write one package for each")
    if view["ptc"] or view["transforms"] or view["retain"]:
        reasons.append("ref is a reduced view: a package always asks for S at the Ports, so pass run.original")
    reasons += [
        f"trace '{trace.id}' in spec: the result is always the whole S matrix, so leave out traces"
        for trace in spec.traces
    ]
    reasons += [
        f"Port '{port['id']}' is a {port['role']}: every Port of a package loads the circuit with its impedance"
        for port in plan["connectivity"]["ports"]
        if port["role"] != "terminated"
    ]
    kinds = {tuple(leaf["path"]): leaf["model"] for leaf in plan["physical_leaves"]}
    reasons += [
        f"coupling '{coupling_id}' includes the {kinds[inductor]} '{_joined(inductor)}': only inductors can be coupled"
        for coupling_id, inductors, _ in _couplings(plan["scope_hierarchy"])
        for inductor in inductors
        if kinds[inductor] != "inductor"
    ]
    reasons += [
        f"bus '{GROUND}' is not the ground of the Plan: this name is reserved, so give the bus another"
        for bus in plan["scope_hierarchy"]["buses"]
        if bus["id"] == GROUND and bus["final_net"] != plan["connectivity"]["canonical_ground"]
    ]
    if reasons:
        raise SCNSimCapabilityError(
            "\n- ".join(["an input package cannot hold this request, and no file was written:", *reasons]),
            stage="input_package",
            evidence={"reasons": reasons},
        )


# ---- The circuit in the fields of the format


def _circuit_document(plan: Mapping, point: Mapping, spec: DirectSolveSpec) -> dict[str, object]:
    """Describe the Plan at one complete parameter point, with the numbers its solve would use."""
    connectivity, hierarchy = plan["connectivity"], plan["scope_hierarchy"]
    paths = list(_element_paths(hierarchy))
    nodes = _node_names(plan, paths)
    return {
        "format": FORMAT,
        "version": VERSION,
        "name": plan["plan_id"],
        "nodes": [name for net, name in nodes.items() if net != connectivity["canonical_ground"]],
        "elements": _elements(plan, paths, nodes, point),
        "couplings": [
            {"id": coupling_id, "inductors": [_joined(path) for path in inductors], "coefficient": coefficient}
            for coupling_id, inductors, coefficient in _couplings(hierarchy)
        ],
        "ports": [
            {
                "id": port["id"],
                "node": nodes[port["net"]],
                "reference_impedance_ohm": quantity(port["reference_impedance"]),
            }
            for port in connectivity["ports"]
        ],
        "frequencies_hertz": np.asarray(spec.frequencies.to("hertz").magnitude, dtype=np.float64).tolist(),
    }


def _elements(
    plan: Mapping, paths: Sequence[_Path], nodes: Mapping[str, str], point: Mapping
) -> list[dict[str, object]]:
    """Describe every element, in the order of ``paths``."""
    values = parameter_values(point)
    extrapolated = {parameter_key(parameter) for parameter in point["allow_extrapolation"]}
    fields, _ = resolve_fields(plan, values, extrapolated)
    pins = plan["connectivity"]["physical_endpoints"]
    node_at = {(tuple(pin["path"]), pin["pin"]): nodes[pin["net"]] for pin in pins}
    leaves = {tuple(leaf["path"]): leaf for leaf in plan["physical_leaves"]}
    elements = []
    for path in paths:
        leaf = leaves[path]
        kind = leaf["model"]
        if kind == "transmission_line":
            content = _line(leaf, fields, node_at, values)
        elif kind == "capacitance_network":
            content = {
                "nodes": [node_at[path, pin] for pin in leaf["pin_order"]],
                "maxwell_capacitance_farad": matrix(fields[path, "matrix"]).tolist(),
            }
        else:
            content = {
                "nodes": [node_at[path, pin] for pin in _two_pins(leaf)],
                **{field: fields[path, _PLAN_FIELDS[field]] for field in ELEMENT_VALUES[kind]},
            }
        elements.append({"id": _joined(path), "kind": kind, **content})
    return elements


def _line(leaf: Mapping, fields: Mapping, node_at: Mapping, values: dict) -> dict[str, object]:
    path = tuple(leaf["path"])
    length, rlgc = fields[path, "length"], fields[path, "rlgc"]
    return {
        "head_nodes": [node_at[path, f"head.{conductor}"] for conductor in rlgc["conductors"]],
        "tail_nodes": [node_at[path, f"tail.{conductor}"] for conductor in rlgc["conductors"]],
        "length_meter": length,
        # The number a solve of this point would choose, when the line leaves it open.
        "sections": realize_line(leaf, length, rlgc, values, MeshSpec())["n_sections"],
        **{field: matrix(rlgc[name]).tolist() for field, (name, _) in LINE_MATRICES.items()},
    }


def _two_pins(leaf: Mapping) -> Sequence[str]:
    """Return the pins of a two-terminal element, with the positive end of an inductor first."""
    for branch in leaf["oriented_branches"]:
        return branch["positive_pin"], branch["negative_pin"]
    return leaf["pin_order"]


def _couplings(hierarchy: Mapping) -> Iterator[tuple[str, tuple[_Path, _Path], float]]:
    """Yield the name, the two inductors and the coefficient of every coupling.

    One of exactly zero is left out: it changes nothing, and the format does not allow it.
    """
    for scope in _scopes(hierarchy):
        for structure in scope["structures"]:
            if structure["kind"] != "coupling":
                continue
            coefficient = quantity(structure["coupling_coefficient"])
            if coefficient != 0:
                inductors = tuple(structure["inductor_a"]["path"]), tuple(structure["inductor_b"]["path"])
                yield _joined((*scope["path"], structure["id"])), inductors, coefficient


# ---- Names and order


def _joined(path: Sequence[str]) -> str:
    """Name a part with the names of the subsystems and components that hold it, outermost first.

    Two parts can still get one name, when the author used dots or called a coupling like an
    element. The check then refuses the package, because the id would be used twice.
    """
    return ".".join(path)


def _scopes(scope: Mapping) -> Iterator[Mapping]:
    """Yield a scope, then every subsystem and composite component inside it."""
    yield scope
    for inner in _inner_scopes(scope).values():
        yield from _scopes(inner)


def _inner_scopes(scope: Mapping) -> dict[str, Mapping]:
    return {
        **{child["id"]: child for child in scope["children"]},
        **{component["occurrence_id"]: component["body"] for component in scope["component_bodies"]},
    }


def _element_paths(scope: Mapping) -> Iterator[_Path]:
    """Yield the path of every element in the order the author added it."""
    inner_scopes = _inner_scopes(scope)
    for entry in scope["declaration_order"]:
        if entry["kind"] == "structure":
            continue
        if entry["id"] in inner_scopes:
            yield from _element_paths(inner_scopes[entry["id"]])
        else:
            yield (*scope["path"], entry["id"])


def _node_names(plan: Mapping, paths: Sequence[_Path]) -> dict[str, str]:
    """Name every net, in an order that a package keeps when it is loaded and written again.

    A net takes the name of its outermost bus, and of a bus the author named before one that
    SCNSim numbered. A net without a bus takes the name of the first element pin on it.
    """
    connectivity = plan["connectivity"]
    buses = [(scope["path"], bus) for scope in _scopes(plan["scope_hierarchy"]) for bus in scope["buses"]]
    buses.sort(key=lambda entry: (entry[1]["anonymous"], len(entry[0])))
    names = {connectivity["canonical_ground"]: GROUND}
    for path, bus in buses:
        names.setdefault(bus["final_net"], _joined((*path, bus["id"])))
    pins: dict[_Path, list[Mapping]] = {}
    for end in connectivity["physical_endpoints"]:
        pins.setdefault(tuple(end["path"]), []).append(end)
    for path in paths:
        for end in pins[path]:
            names.setdefault(end["net"], _joined((*path, end["pin"])))
    return names


# ---- The file


def _json_text(document: Mapping[str, object]) -> str:
    """Write one element, coupling or Port per line, so that a person can read and compare files."""
    fields = []
    for name, value in document.items():
        text = json.dumps(value, ensure_ascii=False)
        if name in ("elements", "couplings", "ports") and value:
            rows = ",\n".join("    " + json.dumps(entry, ensure_ascii=False) for entry in value)
            text = f"[\n{rows}\n  ]"
        fields.append(f'  "{name}": {text}')
    return "{\n" + ",\n".join(fields) + "\n}\n"


def _checked(content: bytes) -> InputPackage:
    try:
        return check_content(content)
    except InputPackageError as error:
        # The error points at places in a file that does not exist, so name the parts instead.
        error.add_note("No file was written.")
        for problem in error.problems:
            error.add_note(f"{problem.code}: {problem.message} [{', '.join(problem.ids)}]")
        raise


def _write_new_file(path: Path, content: bytes) -> None:
    """Put the complete file at ``path``, or none; refuse a path that is already taken."""
    if os.path.lexists(path):
        raise FileExistsError(errno.EEXIST, "an input package is only written to a new file", str(path))
    if not path.parent.is_dir():
        raise FileNotFoundError(errno.ENOENT, "the folder for the input package does not exist", str(path.parent))
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
