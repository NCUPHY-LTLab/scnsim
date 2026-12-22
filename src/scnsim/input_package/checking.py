"""Find the problems of a circuit document, without solving it.

The rules here are the format itself (``scnsim.circuit``, version 1): which fields exist,
which numbers are allowed, and how nodes must connect. Physical rules that SCNSim already
owns are asked of SCNSim, so that a circuit that passes is one that SCNSim can build.

A problem is reported only when it is certain. When part of the wiring cannot be read, for
example, nodes that seem unconnected are left out: they may be connected by that part.

A check that needs a whole group of values runs once every value in the group can be read. The
groups are one connected set of couplings, one line matrix, and the paths to ground. Until
then the document is refused for the value that cannot be read.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

from ..authoring.physical_values import identifier
from .coupled_energy import stores_positive_energy
from .line_matrices import LINE_MATRICES, matrix_refusals
from .parsing import JsonObject, NotJson, parse_json
from .problems import InputPackageSize, ProblemLog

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


def read_circuit(content: bytes, log: ProblemLog) -> tuple[object, InputPackageSize | None]:
    """Parse a circuit document, add its problems to ``log``, and count what it lists.

    The size is ``None`` when the document cannot be read far enough to count. The document
    itself is only fit for use when no problem was added.
    """
    try:
        document = parse_json(content)
    except NotJson as error:
        log.add("", "invalid_json", f"the file is not valid JSON: {error}")
        return None, None
    return document, _CircuitCheck(document, log).run()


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
        self.max_line_conductors = 0
        # Every element's node lists were readable, so an unused node is certain.
        self.terminals_read = True
        # Every element's terminals are known nodes, so a missing path to ground is certain.
        self.wiring_known = True

    def run(self) -> InputPackageSize | None:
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
        return InputPackageSize(
            nodes=len(nodes),
            elements=len(elements),
            couplings=len(couplings),
            line_sections=self.line_sections,
            max_line_conductors=self.max_line_conductors,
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
            if "format" not in document.repeated:
                self.log.add("/format", "unknown_format", f"expected '{FORMAT}'")
            return False
        version = document.get("version")
        # A float is a number that is not whole, even when it was rounded to 1.0.
        if type(version) is not int or version != VERSION:
            if "version" not in document.repeated:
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
                self.log.add(path, "reserved_name", f"'{GROUND}' always exists and is not listed", ids=[node])
                continue
            if node in self.nodes:
                self.log.add(path, "duplicate_id", "node {} is listed twice", node, ids=[node])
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
                self.log.add(f"/nodes/{index}", "unconnected_node", "no element uses node {}", node, ids=[node])
        if not self.wiring_known:
            return
        for group in _connected_groups(self.joined):
            if GROUND in group:
                continue
            self.log.add(
                "/nodes", "no_path_to_ground",
                f"{len(group)} node(s) have no path to ground through elements; a coupling alone does not count",
                ids=sorted(group, key=self.nodes.__getitem__),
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
        self.log.add(
            path, "unknown_node", ("{} refers to " if owner else "") + "node {}, which is not listed",
            *owner, node, ids=[*owner, node],
        )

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
                if isinstance(element, JsonObject):
                    self._require(element, ("id", "kind"), path, owner)  # every kind has these two
                continue
            self._check_fields(element, _ELEMENT_FIELDS[kind], path, owner)
            if kind == "transmission_line":
                self._check_line(element, path, owner)
            elif kind == "capacitance_network":
                self._check_capacitance_network(element, path, owner)
            else:
                self._check_two_terminal(element, path, owner, ELEMENT_VALUES[kind])

    def _read_kind(self, element: object, path: str, owner: Sequence[str]) -> str | None:
        """Check the element's id and return its kind, or None when it has no known kind."""
        if not self._is_object(element, path, owner):
            return None
        self._is_new_id(element, path, taken=(self.kinds,))
        if "id" in element.repeated:
            self.elements_read = False  # any unknown name may be one of its two ids
        if "kind" not in element:
            return None
        kind = element["kind"]
        if self._is_text(kind, f"{path}/kind", owner):
            if kind in _ELEMENT_FIELDS:
                return kind
            self.log.add(
                f"{path}/kind", "unknown_kind",
                f"{{}} is not one of {', '.join(_ELEMENT_FIELDS)}", kind, ids=owner,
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
            self.log.add(path, "wrong_shape", f"expected 2 nodes, not {len(nodes)}", ids=owner)
        elif nodes[0] == nodes[1]:
            self.log.add(
                path, "shorted_element", "both terminals are on node {}", nodes[0], ids=[*owner, nodes[0]]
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
        matrices = {
            field: line[field] for field in LINE_MATRICES if self._is_matrix(line, field, path, owner, conductors)
        }
        for field, reason in matrix_refusals(matrices).items():
            self.log.add(f"{path}/{field}", "invalid_value", f"SCNSim refuses this matrix: {reason}", ids=owner)

    def _conductor_count(self, line: JsonObject, path: str, owner: Sequence[str]) -> int | None:
        """Return how many conductors both ends of the line list, or None when they do not agree."""
        heads, tails = line.get("head_nodes"), line.get("tail_nodes")
        if not isinstance(heads, list) or not isinstance(tails, list):
            return None
        self.max_line_conductors = max(self.max_line_conductors, len(heads), len(tails))
        if not heads:
            self.log.add(f"{path}/head_nodes", "wrong_shape", "a line needs at least one conductor", ids=owner)
            return None
        if len(heads) != len(tails):
            self.log.add(
                f"{path}/tail_nodes", "wrong_shape",
                f"expected {len(heads)} node(s) as in head_nodes, not {len(tails)}", ids=owner,
            )
            return None
        return len(heads)

    def _check_sections(self, line: JsonObject, path: str, owner: Sequence[str]) -> None:
        if not self._check_positive(line, "sections", path, owner):
            return
        if not isinstance(line["sections"], int):
            self.log.add(f"{path}/sections", "invalid_value", "expected a whole number", ids=owner)
            return
        self.line_sections += line["sections"]

    def _check_capacitance_network(self, network: JsonObject, path: str, owner: Sequence[str]) -> None:
        # The Maxwell matrix is taken against ground, so each of its nodes counts as grounded.
        self._join(GROUND, self._terminals(network, "nodes", path, owner) or ())
        nodes = network.get("nodes")
        count = len(nodes) if isinstance(nodes, list) else None
        if count is not None and count < 2:
            self.log.add(
                f"{path}/nodes", "wrong_shape",
                f"expected 2 or more nodes, not {count}; one capacitance to ground is a capacitor", ids=owner,
            )
            count = None
        self._is_matrix(network, "maxwell_capacitance_farad", path, owner, count)

    # ---- Couplings

    def _check_couplings(self, couplings: list | None) -> None:
        readable: list[_Coupling] = []
        # For each other coupling, the inductors it names for certain; empty when there are none.
        faulty: list[tuple[str, ...]] = []
        coupled_by: dict[frozenset[str], tuple[str, ...]] = {}
        for index, coupling in enumerate(couplings or ()):
            path = f"/couplings/{index}"
            owner = _owner(coupling)
            if not self._is_object(coupling, path, owner):
                faulty.append(())
                continue
            if self._is_new_id(coupling, path, taken=(self.kinds, self.coupling_ids)):
                self.coupling_ids.add(coupling["id"])
            self._check_fields(coupling, _COUPLING_FIELDS, path, owner)
            inductors = self._coupled_inductors(coupling, path, owner)
            coefficient_valid = self._check_coefficient(coupling, path, owner)
            if inductors is None:
                faulty.append(self._certain_inductors(coupling))
                continue
            pair = frozenset(inductors)
            if pair in coupled_by:
                self.log.add(
                    f"{path}/inductors", "duplicate_coupling", "{} and {} are already coupled", *inductors,
                    ids=[*owner, *coupled_by[pair], *inductors],
                )
                faulty.append(inductors)
                continue
            coupled_by[pair] = owner
            if coefficient_valid:
                readable.append(_Coupling(owner, inductors, coupling["coefficient"]))
            else:
                faulty.append(inductors)
        self._check_stored_energy(readable, faulty)

    def _coupled_inductors(
        self, coupling: JsonObject, path: str, owner: Sequence[str]
    ) -> tuple[str, str] | None:
        """Return the two inductors a coupling names, or None when they are not two inductors."""
        names = self._list(coupling, "inductors", path, owner)
        if names is None:
            return None
        if len(names) != 2:
            self.log.add(f"{path}/inductors", "wrong_shape", f"expected 2 inductors, not {len(names)}", ids=owner)
            return None
        # Every entry is checked, so that both of two wrong names are reported.
        if not all([self._is_inductor(name, f"{path}/inductors/{index}", owner) for index, name in enumerate(names)]):
            return None
        if names[0] == names[1]:
            self.log.add(
                f"{path}/inductors/1", "unknown_inductor",
                "{} cannot be coupled to itself; name another inductor", names[1], ids=[*owner, names[1]],
            )
            return None
        return names[0], names[1]

    def _certain_inductors(self, coupling: JsonObject) -> tuple[str, ...]:
        """Return the inductors that a coupling without two valid ones still names for certain."""
        names = coupling.get("inductors")
        if not isinstance(names, list) or len(names) != 2:
            return ()
        return tuple({name for name in names if isinstance(name, str) and self.kinds.get(name) == "inductor"})

    def _is_inductor(self, name: object, path: str, owner: Sequence[str]) -> bool:
        if not self._is_text(name, path, owner):
            return False
        if name not in self.kinds:
            if self.elements_read:
                self.log.add(path, "unknown_inductor", "no element is called {}", name, ids=[*owner, name])
            return False
        kind = self.kinds[name]
        # An element whose kind could not be read may be meant as an inductor.
        if kind not in ("inductor", None):
            self.log.add(path, "unknown_inductor", f"{{}} is a {kind}, not an inductor", name, ids=[*owner, name])
        return kind == "inductor"

    def _check_coefficient(self, coupling: JsonObject, path: str, owner: Sequence[str]) -> bool:
        if "coefficient" not in coupling:
            return False
        if not self._is_finite(coupling["coefficient"], f"{path}/coefficient", owner):
            return False
        if -1 < coupling["coefficient"] < 1 and coupling["coefficient"] != 0:
            return True
        self.log.add(
            f"{path}/coefficient", "invalid_value", "expected a number between -1 and 1 that is not 0", ids=owner
        )
        return False

    def _check_stored_energy(self, couplings: Sequence[_Coupling], faulty: Sequence[tuple[str, ...]]) -> None:
        """Test that the coupled inductors store positive energy for every set of currents.

        Inductors that no coupling connects are independent, so each connected group is tested
        alone. A group is left out when a faulty coupling may lie between two of its inductors.
        """
        if () in faulty:
            return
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
        undecided: set[int | None] = set()
        for names in faulty:
            numbers = {group_of.get(name) for name in names}
            # A coupling between two groups cannot help either: each must also be possible alone.
            if len(names) == 1 or len(numbers) == 1:
                undecided |= numbers
        for number, (group, members) in enumerate(zip(groups, couplings_in)):
            # Two inductors may have any coefficient between -1 and 1.
            if number in undecided or len(group) == 2:
                continue
            if stores_positive_energy((*coupling.inductors, coupling.coefficient) for coupling in members):
                continue
            self.log.add(
                "/couplings", "unphysical_couplings",
                f"the {len(members)} coupling(s) among {len(group)} inductors together allow stored energy "
                "that is not positive, or so close to it that rounding hides the difference",
                ids=[name for coupling in members for name in coupling.owner],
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
                f"{path}/node", "unknown_node", f"a Port cannot be on '{GROUND}'; name a listed node",
                ids=[*owner, node],
            )
        elif node not in self.nodes:
            self._add_unknown_node(node, f"{path}/node", owner)
        elif node in port_at:
            self.log.add(
                f"{path}/node", "shared_port_node", "node {} already has a Port", node,
                ids=[*port_at[node], *owner, node],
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
        """Say whether a value is an object, and report the fields that it repeats."""
        if not isinstance(value, JsonObject):
            self._add_wrong_type(value, "an object", path, owner)
            return False
        for field in value.repeated:
            self.log.add(path, "invalid_json", "field {} is written more than once", field, ids=owner, field=field)
        return True

    def _check_fields(self, value: JsonObject, required: Sequence[str], path: str, owner: Sequence[str]) -> None:
        for field in (*value, *value.repeated):
            if field not in required:
                self.log.add(
                    path, "unknown_field", f"field {{}} does not belong here in version {VERSION}", field,
                    ids=owner, field=field,
                )
        self._require(value, required, path, owner)

    def _require(self, value: JsonObject, fields: Sequence[str], path: str, owner: Sequence[str]) -> None:
        for field in fields:
            if field not in value and field not in value.repeated:
                self.log.add(f"{path}/{field}", "missing_field", f"field '{field}' is required", ids=owner)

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
            self.log.add(path, "invalid_name", f"{{}} {fault}", name, ids=[name])

    def _is_new_id(self, holder: JsonObject, path: str, taken: Iterable[Iterable[str]]) -> bool:
        if "id" not in holder or not self._is_text(holder["id"], f"{path}/id", ()):
            return False
        name = holder["id"]
        if any(name in names for names in taken):
            self.log.add(f"{path}/id", "duplicate_id", "id {} is used twice", name, ids=[name])
            return False
        self._check_name(name, f"{path}/id")
        return True

    def _is_finite(self, value: object, path: str, owner: Sequence[str]) -> bool:
        """Say whether a value is a number that keeps its meaning as a float."""
        if _is_finite_number(value):
            return True
        if type(value) not in (int, float):
            self._add_wrong_type(value, "a number", path, owner)
        elif math.isnan(value):
            self.log.add(path, "invalid_value", "the number is too small; it is not 0 but would become 0", ids=owner)
        else:
            self.log.add(path, "invalid_value", "the number is too large", ids=owner)
        return False

    def _check_positive(
        self, holder: JsonObject, field: str, path: str, owner: Sequence[str], *, zero_allowed: bool = False
    ) -> bool:
        """Say whether a field holds a positive number; a missing one is already reported."""
        return field in holder and self._is_positive(
            holder[field], f"{path}/{field}", owner, zero_allowed=zero_allowed
        )

    def _is_positive(self, value: object, path: str, owner: Sequence[str], *, zero_allowed: bool = False) -> bool:
        if not self._is_finite(value, path, owner):
            return False
        if value > 0 or (value == 0 and zero_allowed):
            return True
        expected = "0 or a positive number" if zero_allowed else "a number greater than 0"
        self.log.add(path, "invalid_value", f"expected {expected}", ids=owner)
        return False

    def _is_matrix(
        self, holder: JsonObject, field: str, path: str, owner: Sequence[str], size: int | None
    ) -> bool:
        """Say whether a field is a symmetric square matrix of finite numbers, with at least one row.

        ``size`` is None when the nodes do not tell how large the matrix must be.
        """
        rows = self._list(holder, field, path, owner)
        if rows is None:
            return False
        place = f"{path}/{field}"
        expected = len(rows) if size is None else size
        square = len(rows) == expected and all(isinstance(row, list) and len(row) == expected for row in rows)
        if not square:
            self.log.add(place, "wrong_shape", f"expected a {expected} by {expected} list of rows", ids=owner)
        # A large matrix is mostly in order, so its paths are only written for faulty entries.
        finite = [
            [
                _is_finite_number(value) or self._is_finite(value, f"{place}/{i}/{j}", owner)
                for j, value in enumerate(row)
            ]
            for i, row in enumerate(rows) if isinstance(row, list)
        ]
        if not square:
            return False
        for i, row in enumerate(rows):
            for j in range(i):
                # SCNSim compares floats, so two whole numbers with the same float are equal.
                if finite[i][j] and finite[j][i] and float(row[j]) != float(rows[j][i]):
                    self.log.add(
                        place, "not_symmetric",
                        f"row {i}, column {j} differs from row {j}, column {i}, counting from 0", ids=owner,
                    )
                    return False
        return expected > 0 and all(map(all, finite))

    def _add_wrong_type(self, value: object, expected: str, path: str, owner: Sequence[str]) -> None:
        self.log.add(path, "wrong_type", f"expected {expected}, not {_json_type(value)}", ids=owner)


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


def _name_fault(name: str) -> str | None:
    """Say what is wrong with a name, or None when SCNSim takes it exactly as written."""
    # SCNSim normalises names, so two spellings could become one id. This test comes first
    # because it takes linear time, while normalising a badly ordered text takes quadratic time.
    if not unicodedata.is_normalized("NFC", name):
        return "is not in Unicode normal form NFC"
    try:
        identifier(name, field="name")
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "holds half of a surrogate pair, which is not text"
    except ValueError:
        return "is empty or holds a control character, '/' or '\\'"
    return None


def _is_finite_number(value: object) -> bool:
    # A bool is an int in Python but not a number in JSON.
    return type(value) in (int, float) and math.isfinite(value)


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
