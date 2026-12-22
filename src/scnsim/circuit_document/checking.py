"""Find every problem in a circuit document, without solving it.

The rules here are the format itself (``scnsim.circuit``, version 1): which fields exist,
which numbers are allowed, and how nodes must connect. Physical rules that SCNSim already
owns are asked of SCNSim, so that a circuit that passes is one that ``load`` can build.

A problem is reported only when it is certain. When part of the wiring cannot be read, for
example, nodes that seem unconnected are left out: they may be connected by that part.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

import numpy as np

from ..authoring.physical_values import identifier
from .line_matrices import LINE_MATRICES, matrix_refusals
from .parsing import JsonObject, NotJson, parse_json
from .report import SHOWN_CHARACTERS, CircuitReport, CircuitSize, ProblemLog, pointer, quoted

FORMAT = "scnsim.circuit"
VERSION = 1
GROUND = "ground"

# Two-terminal kinds and the values each one takes, in SI units.
ELEMENT_VALUES = {
    "resistor": ("resistance_ohm",),
    "capacitor": ("capacitance_farad",),
    "inductor": ("inductance_henry",),
    "josephson_junction": ("josephson_inductance_henry", "junction_capacitance_farad"),
}
_MAY_BE_ZERO = frozenset({"junction_capacitance_farad"})

_DOCUMENT_FIELDS = (
    "format", "version", "name", "nodes", "elements", "couplings", "ports", "frequencies_hertz",
)
_ELEMENT_FIELDS = {
    **{kind: ("id", "kind", "nodes", *values) for kind, values in ELEMENT_VALUES.items()},
    "transmission_line": (
        "id", "kind", "head_nodes", "tail_nodes", "length_meter", "sections", *LINE_MATRICES,
    ),
    "capacitance_network": ("id", "kind", "nodes", "maxwell_capacitance_farad"),
}
_COUPLING_FIELDS = ("id", "inductors", "coefficient")
_PORT_FIELDS = ("id", "node", "reference_impedance_ohm")

# Unicode normalisation takes quadratic time on some texts, so names need a limit. With this
# one, a report always shows an allowed name whole.
_LONGEST_NAME = SHOWN_CHARACTERS

# Testing n coupled inductors needs an n by n matrix, however short the text is. A larger
# group is left to the solver, which makes the same test.
_LARGEST_TESTED_GROUP = 2000


def check(text: str | bytes, *, max_problems: int = 100) -> CircuitReport:
    """Find every problem in the JSON text of a circuit document.

    The report lists at most ``max_problems`` problems and counts all of them. Checking
    neither solves the circuit nor imports JAX. The time it takes grows with the length of
    the text, so limit that length before calling. A valid document can still fail to
    solve, for example when its values are too extreme for the solver.
    """
    if isinstance(max_problems, bool) or not isinstance(max_problems, int):
        raise TypeError("max_problems must be an integer")
    if max_problems < 0:
        raise ValueError("max_problems must not be negative")
    return read_circuit(text, max_problems)[0]


def read_circuit(text: str | bytes, max_problems: int = 100) -> tuple[CircuitReport, JsonObject | None]:
    """Return the report of ``check`` together with the parsed document, if it is valid."""
    log = ProblemLog(max_problems)
    try:
        document = parse_json(text)
    except NotJson as error:
        log.add("", "invalid_json", f"the text is not valid JSON: {error}")
        return log.report(None), None
    size = _CircuitCheck(document, log).run()
    report = log.report(size)
    return report, document if report.valid else None


class _Coupling(NamedTuple):
    """One readable coupling; ``owner`` holds its id, or nothing when the id is not text."""

    owner: tuple[str, ...]
    inductors: tuple[str, str]
    coefficient: float


class _CircuitCheck:
    """One pass over a parsed document, gathering names and wiring while it reports problems."""

    def __init__(self, document: object, log: ProblemLog) -> None:
        self.document = document
        self.log = log
        # Position of each listed node.
        self.nodes: dict[str, int] = {}
        self.nodes_read = True
        # Kind of each element by id; None when the kind could not be read.
        self.kinds: dict[str, str | None] = {}
        self.elements_read = True
        self.coupling_ids: set[str] = set()
        # Nodes joined through an element, in both directions.
        self.joined: dict[str, list[str]] = {GROUND: []}
        self.line_sections = 0
        # Every element's node lists were readable, so an unused node is certain.
        self.terminals_read = True
        # Every element's terminals are known nodes, so a missing path to ground is certain.
        self.wiring_known = True

    def run(self) -> CircuitSize | None:
        """Check the document in its own order and return its size, if it can be counted."""
        document = self.document
        if not self._is_circuit_document(document):
            return None
        self._check_fields(document, _DOCUMENT_FIELDS, "", ())
        if "name" in document and self._is_text(document["name"], "/name", ()):
            self._check_name(document["name"], "/name")
        lists = {field: self._list(document, field, "", ()) for field in _DOCUMENT_FIELDS[3:]}
        nodes, elements, couplings, ports, frequencies = lists.values()
        self._check_nodes(nodes)
        self._check_elements(elements)
        self._check_connections()
        self._check_couplings(couplings)
        self._check_ports(ports)
        self._check_frequencies(frequencies)
        if None in lists.values():
            return None
        return CircuitSize(
            nodes=len(nodes),
            elements=len(elements),
            line_sections=self.line_sections,
            ports=len(ports),
            frequencies=len(frequencies),
            s_values=len(ports) ** 2 * len(frequencies),
        )

    # ---- The document as a whole

    def _is_circuit_document(self, document: object) -> bool:
        """Say whether this is a version of the format whose rules are known here."""
        if not self._is_object(document, "", ()):
            return False
        if document.get("format") != FORMAT:
            self.log.add("/format", "unknown_format", f"expected '{FORMAT}'")
            return False
        version = document.get("version")
        if not _is_number(version) or version != VERSION:
            self.log.add("/version", "unsupported_version", f"this SCNSim reads version {VERSION}")
            return False
        return True

    # ---- Nodes and how elements join them

    def _check_nodes(self, nodes: list | None) -> None:
        if nodes is None:
            self.nodes_read = False
            return
        for index, node in enumerate(nodes):
            path = f"/nodes/{index}"
            if not self._is_text(node, path, ()):
                continue
            if node == GROUND:
                self.log.add(path, "reserved_name", f"'{GROUND}' always exists and is not listed", [node])
                continue
            if node in self.nodes:
                self.log.add(path, "duplicate_id", f"node {quoted(node)} is listed twice", [node])
                continue
            self._check_name(node, path)
            # A badly named node is still a listed node, so uses of it are not unknown.
            self.nodes[node] = index

    def _check_connections(self) -> None:
        """Find nodes that no element uses, and groups of nodes with no path to ground."""
        if not self.terminals_read:
            return
        for node, index in self.nodes.items():
            if node not in self.joined:
                self.log.add(f"/nodes/{index}", "unconnected_node", f"no element uses node {quoted(node)}", [node])
        if not self.wiring_known:
            return
        for group in _connected_groups(self.joined):
            if GROUND in group:
                continue
            self.log.add(
                "/nodes", "no_path_to_ground",
                f"{len(group)} node(s) have no path to ground through elements; a coupling alone does not count",
                sorted(group, key=self.nodes.__getitem__),
            )

    def _terminals(self, element: JsonObject, field: str, path: str, owner: Sequence[str]) -> list[str] | None:
        """Return the nodes of one terminal list, or None when any of them is not a node."""
        names = self._list(element, field, path, owner)
        if names is None:
            self.terminals_read = self.wiring_known = False
            return None
        nodes = []
        for index, name in enumerate(names):
            place = f"{path}/{field}/{index}"
            if not self._is_text(name, place, owner):
                self.terminals_read = False
            elif name != GROUND and name not in self.nodes:
                self._add_unknown_node(name, place, owner)
            else:
                self.joined.setdefault(name, [])
                nodes.append(name)
        if len(nodes) != len(names):
            self.wiring_known = False
            return None
        return nodes

    def _add_unknown_node(self, node: str, path: str, owner: Sequence[str]) -> None:
        # Without the node list, every node would look unknown.
        if not self.nodes_read:
            return
        user = quoted(owner[0]) if owner else "this"
        self.log.add(path, "unknown_node", f"{user} refers to node {quoted(node)}, which is not listed", [*owner, node])

    def _join(self, first: str, others: Iterable[str]) -> None:
        for other in others:
            self.joined[first].append(other)
            self.joined[other].append(first)

    # ---- Elements

    def _check_elements(self, elements: list | None) -> None:
        if elements is None:
            self.elements_read = self.terminals_read = self.wiring_known = False
            return
        for index, element in enumerate(elements):
            path = f"/elements/{index}"
            owner = _owner(element)
            kind = self._read_kind(element, path, owner)
            for name in owner:
                self.kinds.setdefault(name, kind)
            if kind is None:
                self.terminals_read = self.wiring_known = False
                continue
            self._check_fields(element, _ELEMENT_FIELDS[kind], path, owner)
            if kind == "transmission_line":
                self._check_line(element, path, owner)
            elif kind == "capacitance_network":
                self._check_capacitance_network(element, path, owner)
            else:
                self._check_two_terminal(element, path, owner, ELEMENT_VALUES[kind])

    def _read_kind(self, element: object, path: str, owner: Sequence[str]) -> str | None:
        """Check the element's id and return its kind, or None when it is not a known kind."""
        if not self._is_object(element, path, owner):
            return None
        self._is_new_id(element, path, taken=(self.kinds,))
        if "kind" not in element:
            self.log.add(f"{path}/kind", "missing_field", "field 'kind' is required", owner)
            return None
        kind = element["kind"]
        if self._is_text(kind, f"{path}/kind", owner):
            if kind in _ELEMENT_FIELDS:
                return kind
            self.log.add(
                f"{path}/kind", "unknown_kind",
                f"{quoted(kind)} is not one of {', '.join(_ELEMENT_FIELDS)}", owner,
            )
        return None

    def _check_two_terminal(
        self, element: JsonObject, path: str, owner: Sequence[str], values: Sequence[str]
    ) -> None:
        nodes = self._terminals(element, "nodes", path, owner)
        if nodes is not None:
            self._join_two_terminals(nodes, f"{path}/nodes", owner)
        for field in values:
            self._check_positive(element, field, path, owner, zero_allowed=field in _MAY_BE_ZERO)

    def _join_two_terminals(self, nodes: list[str], path: str, owner: Sequence[str]) -> None:
        if len(nodes) != 2:
            self.log.add(path, "wrong_shape", f"expected 2 nodes, not {len(nodes)}", owner)
        elif nodes[0] == nodes[1]:
            self.log.add(
                path, "shorted_element", f"both terminals are on node {quoted(nodes[0])}", [*owner, nodes[0]]
            )
        else:
            self._join(nodes[0], nodes[1:])
            return
        self.wiring_known = False

    def _check_line(self, line: JsonObject, path: str, owner: Sequence[str]) -> None:
        heads = self._terminals(line, "head_nodes", path, owner)
        tails = self._terminals(line, "tail_nodes", path, owner)
        # Capacitance to the reference conductor grounds every conductor of a line.
        self._join(GROUND, [*(heads or ()), *(tails or ())])
        conductors = self._conductor_count(line, path, owner)
        self._check_positive(line, "length_meter", path, owner)
        self._check_sections(line, path, owner)
        square = [self._is_matrix(line, field, path, owner, conductors) for field in LINE_MATRICES]
        if all(square):
            for field, reason in matrix_refusals({name: line[name] for name in LINE_MATRICES}).items():
                self.log.add(f"{path}/{field}", "invalid_value", f"SCNSim refuses this matrix: {reason}", owner)

    def _conductor_count(self, line: JsonObject, path: str, owner: Sequence[str]) -> int | None:
        """Return how many conductors both ends of the line list, or None when they do not agree."""
        heads, tails = line.get("head_nodes"), line.get("tail_nodes")
        if not isinstance(heads, list) or not isinstance(tails, list):
            return None
        if not heads:
            self.log.add(f"{path}/head_nodes", "wrong_shape", "a line needs at least one conductor", owner)
            return None
        if len(heads) != len(tails):
            self.log.add(
                f"{path}/tail_nodes", "wrong_shape",
                f"expected {len(heads)} node(s) as in head_nodes, not {len(tails)}", owner,
            )
            return None
        return len(heads)

    def _check_sections(self, line: JsonObject, path: str, owner: Sequence[str]) -> None:
        if not self._check_positive(line, "sections", path, owner):
            return
        if line["sections"] != int(line["sections"]):
            self.log.add(f"{path}/sections", "invalid_value", "expected a whole number", owner)
            return
        self.line_sections += int(line["sections"])

    def _check_capacitance_network(self, network: JsonObject, path: str, owner: Sequence[str]) -> None:
        # The Maxwell matrix is taken against ground, so each of its nodes counts as grounded.
        self._join(GROUND, self._terminals(network, "nodes", path, owner) or ())
        nodes = network.get("nodes")
        count = len(nodes) if isinstance(nodes, list) else None
        if count is not None and count < 2:
            self.log.add(
                f"{path}/nodes", "wrong_shape",
                f"expected 2 or more nodes, not {count}; one capacitance to ground is a capacitor", owner,
            )
            count = None
        self._is_matrix(network, "maxwell_capacitance_farad", path, owner, count)

    # ---- Couplings

    def _check_couplings(self, couplings: list | None) -> None:
        coupled: dict[frozenset[str], _Coupling] = {}
        all_known = True
        for index, coupling in enumerate(couplings or ()):
            path = f"/couplings/{index}"
            owner = _owner(coupling)
            if not self._is_object(coupling, path, owner):
                all_known = False
                continue
            if self._is_new_id(coupling, path, taken=(self.kinds, self.coupling_ids)):
                self.coupling_ids.add(coupling["id"])
            self._check_fields(coupling, _COUPLING_FIELDS, path, owner)
            inductors = self._coupled_inductors(coupling, path, owner)
            coefficient_valid = self._check_coefficient(coupling, path, owner)
            if inductors is None:
                all_known = False
                continue
            earlier = coupled.get(frozenset(inductors))
            if earlier is not None:
                self.log.add(
                    f"{path}/inductors", "duplicate_coupling",
                    f"{quoted(inductors[0])} and {quoted(inductors[1])} are already coupled",
                    [*owner, *earlier.owner, *inductors],
                )
                all_known = False
            elif coefficient_valid:
                coupled[frozenset(inductors)] = _Coupling(owner, inductors, coupling["coefficient"])
            else:
                all_known = False
        if all_known:
            self._check_stored_energy(list(coupled.values()))

    def _coupled_inductors(
        self, coupling: JsonObject, path: str, owner: Sequence[str]
    ) -> tuple[str, str] | None:
        """Return the two inductors a coupling names, or None when they are not two inductors."""
        names = self._list(coupling, "inductors", path, owner)
        if names is None:
            return None
        if len(names) != 2:
            self.log.add(f"{path}/inductors", "wrong_shape", f"expected 2 inductors, not {len(names)}", owner)
            return None
        # Every entry is checked, so that both of two wrong names are reported.
        if not all([self._is_inductor(name, f"{path}/inductors/{index}", owner) for index, name in enumerate(names)]):
            return None
        if names[0] == names[1]:
            self.log.add(
                f"{path}/inductors/1", "unknown_inductor",
                f"{quoted(names[1])} cannot be coupled to itself; name another inductor", [*owner, names[1]],
            )
            return None
        return names[0], names[1]

    def _is_inductor(self, name: object, path: str, owner: Sequence[str]) -> bool:
        if not self._is_text(name, path, owner) or not self.elements_read:
            return False
        if name not in self.kinds:
            self.log.add(path, "unknown_inductor", f"no element is called {quoted(name)}", [*owner, name])
            return False
        kind = self.kinds[name]
        # An element whose kind could not be read may be meant as an inductor.
        if kind not in ("inductor", None):
            self.log.add(path, "unknown_inductor", f"{quoted(name)} is a {kind}, not an inductor", [*owner, name])
        return kind == "inductor"

    def _check_coefficient(self, coupling: JsonObject, path: str, owner: Sequence[str]) -> bool:
        if not self._has_number(coupling, "coefficient", path, owner):
            return False
        if -1 < coupling["coefficient"] < 1 and coupling["coefficient"] != 0:
            return True
        self.log.add(
            f"{path}/coefficient", "invalid_value", "expected a number between -1 and 1 that is not 0", owner
        )
        return False

    def _check_stored_energy(self, couplings: Sequence[_Coupling]) -> None:
        """Test that the coupled inductors store positive energy for every set of currents."""
        partners: dict[str, list[str]] = {}
        for coupling in couplings:
            first, second = coupling.inductors
            partners.setdefault(first, []).append(second)
            partners.setdefault(second, []).append(first)
        groups = _connected_groups(partners)
        group_of = {name: number for number, group in enumerate(groups) for name in group}
        couplings_in: list[list[_Coupling]] = [[] for _ in groups]
        for coupling in couplings:
            couplings_in[group_of[coupling.inductors[0]]].append(coupling)
        for group, members in zip(groups, couplings_in):
            if len(group) > _LARGEST_TESTED_GROUP or _stores_positive_energy(group, members):
                continue
            self.log.add(
                "/couplings", "unphysical_couplings",
                f"the {len(members)} coupling(s) among {len(group)} inductors together allow stored energy "
                "that is not positive; no such set of inductors exists",
                [name for coupling in members for name in coupling.owner],
            )

    # ---- Ports and frequencies

    def _check_ports(self, ports: list | None) -> None:
        if ports is None:
            return
        if not ports:
            self.log.add("/ports", "no_ports", "at least one Port is required")
        ids: set[str] = set()
        port_at: dict[str, Sequence[str]] = {}
        for index, port in enumerate(ports):
            path = f"/ports/{index}"
            owner = _owner(port)
            if not self._is_object(port, path, owner):
                continue
            if self._is_new_id(port, path, taken=(ids,)):
                ids.add(port["id"])
            self._check_fields(port, _PORT_FIELDS, path, owner)
            self._check_port_node(port, path, owner, port_at)
            self._check_positive(port, "reference_impedance_ohm", path, owner)

    def _check_port_node(
        self, port: JsonObject, path: str, owner: Sequence[str], port_at: dict[str, Sequence[str]]
    ) -> None:
        if "node" not in port or not self._is_text(port["node"], f"{path}/node", owner):
            return
        node = port["node"]
        if node == GROUND:
            self.log.add(
                f"{path}/node", "unknown_node", f"a Port cannot be on '{GROUND}'; name a listed node", [*owner, node]
            )
        elif node not in self.nodes:
            self._add_unknown_node(node, f"{path}/node", owner)
        elif node in port_at:
            self.log.add(
                f"{path}/node", "shared_port_node", f"node {quoted(node)} already has a Port",
                [*port_at[node], *owner, node],
            )
        else:
            port_at[node] = owner

    def _check_frequencies(self, frequencies: list | None) -> None:
        if frequencies is not None and not frequencies:
            self.log.add("/frequencies_hertz", "no_frequencies", "at least one frequency is required")
        for index, frequency in enumerate(frequencies or ()):
            self._is_positive(frequency, f"/frequencies_hertz/{index}", ())

    # ---- Fields and values, wherever they occur

    def _is_object(self, value: object, path: str, owner: Sequence[str]) -> bool:
        """Say whether a value is an object that can be read; one with repeated fields cannot."""
        if not isinstance(value, JsonObject):
            self._add_wrong_type(value, "an object", path, owner)
            return False
        for field in value.repeated:
            self.log.add(
                f"{path}/{pointer(field)}", "invalid_json", f"field {quoted(field)} is written more than once", owner
            )
        return not value.repeated

    def _check_fields(self, value: JsonObject, required: Sequence[str], path: str, owner: Sequence[str]) -> None:
        for field in value:
            if field not in required:
                self.log.add(
                    f"{path}/{pointer(field)}", "unknown_field",
                    f"field {quoted(field)} does not belong here in version {VERSION}", owner,
                )
        for field in required:
            if field not in value:
                self.log.add(f"{path}/{field}", "missing_field", f"field '{field}' is required", owner)

    def _list(self, holder: JsonObject, field: str, path: str, owner: Sequence[str]) -> list | None:
        """Return a field that must be a list; a missing one is already reported."""
        if field not in holder:
            return None
        if not isinstance(holder[field], list):
            self._add_wrong_type(holder[field], "a list", f"{path}/{field}", owner)
            return None
        return holder[field]

    def _is_text(self, value: object, path: str, owner: Sequence[str]) -> bool:
        if not isinstance(value, str):
            self._add_wrong_type(value, "text", path, owner)
        return isinstance(value, str)

    def _check_name(self, name: str, path: str) -> None:
        """Apply SCNSim's rule for identifiers, refusing what SCNSim would silently change."""
        fault = _name_fault(name)
        if fault is not None:
            self.log.add(path, "invalid_name", f"{quoted(name)} {fault}", [name])

    def _is_new_id(self, holder: JsonObject, path: str, taken: Iterable[Iterable[str]]) -> bool:
        if "id" not in holder or not self._is_text(holder["id"], f"{path}/id", ()):
            return False
        name = holder["id"]
        if any(name in names for names in taken):
            self.log.add(f"{path}/id", "duplicate_id", f"id {quoted(name)} is used twice", [name])
            return False
        self._check_name(name, f"{path}/id")
        return True

    def _has_number(self, holder: JsonObject, field: str, path: str, owner: Sequence[str]) -> bool:
        if field not in holder:
            return False
        if not _is_number(holder[field]):
            self._add_wrong_type(holder[field], "a number", f"{path}/{field}", owner)
        return _is_number(holder[field])

    def _check_positive(
        self, holder: JsonObject, field: str, path: str, owner: Sequence[str], *, zero_allowed: bool = False
    ) -> bool:
        """Say whether a field holds a positive number; a missing one is already reported."""
        return field in holder and self._is_positive(
            holder[field], f"{path}/{field}", owner, zero_allowed=zero_allowed
        )

    def _is_positive(self, value: object, path: str, owner: Sequence[str], *, zero_allowed: bool = False) -> bool:
        if not _is_number(value):
            self._add_wrong_type(value, "a number", path, owner)
        elif not math.isfinite(value):
            self.log.add(path, "invalid_value", "the number is too large", owner)
        elif value < 0 or (value == 0 and not zero_allowed):
            expected = "0 or a positive number" if zero_allowed else "a number greater than 0"
            self.log.add(path, "invalid_value", f"expected {expected}", owner)
        else:
            return True
        return False

    def _is_matrix(
        self, holder: JsonObject, field: str, path: str, owner: Sequence[str], size: int | None
    ) -> bool:
        """Say whether a field is a symmetric square matrix of finite numbers.

        ``size`` is None when the nodes do not tell how large the matrix must be.
        """
        rows = self._list(holder, field, path, owner)
        if rows is None:
            return False
        place = f"{path}/{field}"
        expected = len(rows) if size is None else size
        if len(rows) != expected or any(not isinstance(row, list) or len(row) != expected for row in rows):
            self.log.add(place, "wrong_shape", f"expected a {expected} by {expected} list of rows", owner)
            return False
        entries_valid = True
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                if not _is_number(value):
                    self._add_wrong_type(value, "a number", f"{place}/{i}/{j}", owner)
                    entries_valid = False
                elif not math.isfinite(value):
                    self.log.add(f"{place}/{i}/{j}", "invalid_value", "the number is too large", owner)
                    entries_valid = False
        if not entries_valid:
            return False
        for i, row in enumerate(rows):
            for j in range(i):
                if row[j] != rows[j][i]:
                    self.log.add(
                        place, "not_symmetric",
                        f"row {i}, column {j} differs from row {j}, column {i}, counting from 0", owner,
                    )
                    return False
        return size is not None

    def _add_wrong_type(self, value: object, expected: str, path: str, owner: Sequence[str]) -> None:
        self.log.add(path, "wrong_type", f"expected {expected}, not {_json_type(value)}", owner)


def _owner(entry: object) -> tuple[str, ...]:
    """Return the id of an element, coupling or Port for reports, or nothing when it has none."""
    name = entry.get("id") if isinstance(entry, JsonObject) else None
    return (name,) if isinstance(name, str) else ()


def _connected_groups(joined: Mapping[str, Sequence[str]]) -> list[list[str]]:
    """Split names into groups that reach each other, in the order they are first seen."""
    groups: list[list[str]] = []
    seen: set[str] = set()
    for start in joined:
        if start in seen:
            continue
        seen.add(start)
        group = [start]
        for name in group:  # grows while it is read
            new = [other for other in dict.fromkeys(joined[name]) if other not in seen]
            seen.update(new)
            group.extend(new)
        groups.append(group)
    return groups


def _stores_positive_energy(inductors: Sequence[str], couplings: Iterable[_Coupling]) -> bool:
    """Apply the solver's own test to the coupling matrix: whether its Cholesky factor exists."""
    place = {name: index for index, name in enumerate(inductors)}
    matrix = np.eye(len(inductors))
    for coupling in couplings:
        row, column = (place[name] for name in coupling.inductors)
        matrix[row, column] = matrix[column, row] = coupling.coefficient
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return False
    return True


def _name_fault(name: str) -> str | None:
    """Say what is wrong with a name, or None when SCNSim takes it exactly as written."""
    if len(name) > _LONGEST_NAME:
        return f"is longer than {_LONGEST_NAME} characters"
    try:
        accepted = identifier(name, field="name")
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "holds half of a surrogate pair, which is not text"
    except ValueError:
        return "is empty or holds a control character, '/' or '\\'"
    # SCNSim would normalise the name, so two different spellings could become one id.
    return None if accepted == name else "is not in Unicode normal form NFC"


def _is_number(value: object) -> bool:
    # A bool is an int in Python but not a number in JSON.
    return type(value) in (int, float)


def _json_type(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true or false"
    if isinstance(value, str):
        return "text"
    if isinstance(value, list):
        return "a list"
    return "an object" if isinstance(value, dict) else "a number"
