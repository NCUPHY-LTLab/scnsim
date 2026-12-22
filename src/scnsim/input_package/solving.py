"""Turn a checked circuit document into a Plan, and its solution into a result document.

Everything here goes through SCNSim's public API: the document adds no physics of its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib.metadata import version

import numpy as np

from .. import units as u
from ..authoring import CircuitPlan, ComponentInstance, InductiveBranchRef, PinRef, components
from ..errors import SCNSimExecutionError
from ..results import MatrixView
from ..runtime import CircuitRun
from ..specs import DirectSolveSpec
from .checking import GROUND
from .line_matrices import LINE_MATRICES, conductor_names, line_rlgc, real_matrix
from .parsing import JsonObject

RESULT_FORMAT = "scnsim.scattering"
RESULT_VERSION = 1
CONVENTIONS = {
    "time_dependence": "exp(-i*omega*t)",
    "matrix_axes": ["frequency", "output_port", "input_port"],
    "waves": "power waves, real reference impedance per port",
    "s_unit": "dimensionless",
}

_STAGE = "input_package"


def build_circuit(document: JsonObject) -> tuple[CircuitPlan, DirectSolveSpec]:
    """Build the Plan and the frequency request that a document describes."""
    plan = _PlanBuilder(document).build()
    return plan, DirectSolveSpec(frequencies=_floats(document["frequencies_hertz"]) * u.hertz)


def solve_circuit(document: JsonObject, input_id: str) -> dict[str, object]:
    """Solve a document and describe its S matrix as a result document."""
    plan, request = build_circuit(document)
    run = CircuitRun(plan=plan, storage="memory")
    try:
        return _result_document(document, input_id, run.solve(run.original, request).s.view)
    finally:
        run.close()


class _PlanBuilder:
    """Add every part of one valid document to a new Plan.

    Every name of the document stays as it is, so that the circuit can be written again as the
    same package. A Plan also wants an id for each connection of an element, in one namespace
    with the couplings; those ids are made here and avoid the names of the couplings.
    """

    def __init__(self, document: JsonObject) -> None:
        self.document = document
        self.plan = CircuitPlan(id=document["name"])
        self.nodes = {node: self.plan.bus(id=node) for node in document["nodes"]}
        self.nodes[GROUND] = self.plan.ground
        self.inductors: dict[str, InductiveBranchRef] = {}
        self.structure_ids = {coupling["id"] for coupling in document["couplings"]}

    def build(self) -> CircuitPlan:
        """Add the elements, then the couplings between them, then the Ports in order."""
        for element in self.document["elements"]:
            if element["kind"] == "transmission_line":
                self.add_line(element)
            elif element["kind"] == "capacitance_network":
                self.add_capacitance_network(element)
            else:
                self.add_two_terminal(element)
        for coupling in self.document["couplings"]:
            self.add_coupling(coupling)
        for port in self.document["ports"]:
            self.plan.add_port(
                id=port["id"],
                at=self.nodes[port["node"]],
                role="terminated",
                reference_impedance=float(port["reference_impedance_ohm"]) * u.ohm,
            )
        return self.plan

    def add_two_terminal(self, element: JsonObject) -> None:
        component = self.plan.add(_two_terminal_component(element))
        # The first node is the positive end of an inductor, even when it is ground, because
        # the sign of a coupling depends on it. Never swap the two ends.
        first, second = element["nodes"]
        self.plan.series(
            id=self.connection_id(f"element {element['id']}"),
            start=self.nodes[first], elements=(component,), end=self.nodes[second],
        )
        if element["kind"] == "inductor":
            self.inductors[element["id"]] = component.inductive_branch("self")

    def add_line(self, line: JsonObject) -> None:
        component = self.plan.add(
            components.transmission_line(
                id=line["id"],
                length=float(line["length_meter"]) * u.meter,
                rlgc=line_rlgc({field: line[field] for field in LINE_MATRICES}),
                n_sections=line["sections"],
            )
        )
        conductors = conductor_names(len(line["head_nodes"]))
        pins = [component.pin(end, conductor=name) for end in ("head", "tail") for name in conductors]
        self.wire(component, pins, [*line["head_nodes"], *line["tail_nodes"]])

    def add_capacitance_network(self, network: JsonObject) -> None:
        terminals = tuple(f"terminal {index + 1}" for index in range(len(network["nodes"])))
        matrix = real_matrix(network["maxwell_capacitance_farad"]) * u.farad
        component = self.plan.add(
            components.capacitance_network(id=network["id"], terminals=terminals, matrix=matrix)
        )
        self.wire(component, [component.pin(name) for name in terminals], network["nodes"])

    def wire(self, component: ComponentInstance, pins: Sequence[PinRef], nodes: Sequence[str]) -> None:
        """Join each pin to its node; a Plan grounds pins by a call of their own."""
        for index, (pin, node) in enumerate(zip(pins, nodes)):
            if node != GROUND:
                wire = self.connection_id(f"wire {index + 1} {component.id}")
                self.plan.link(id=wire, endpoints=(self.nodes[node], pin))
        grounded = tuple(pin for pin, node in zip(pins, nodes) if node == GROUND)
        if grounded:
            self.plan.ground_pins(pins=grounded)

    def connection_id(self, name: str) -> str:
        """Return an id that no coupling and no other connection has."""
        while name in self.structure_ids:
            name += "'"
        self.structure_ids.add(name)
        return name

    def add_coupling(self, coupling: JsonObject) -> None:
        first, second = coupling["inductors"]
        self.plan.couple_inductive(
            id=coupling["id"],
            inductor_a=self.inductors[first],
            inductor_b=self.inductors[second],
            coupling_coefficient=float(coupling["coefficient"]) * u.dimensionless,
        )


def _two_terminal_component(element: JsonObject) -> ComponentInstance:
    name, kind = element["id"], element["kind"]
    if kind == "resistor":
        return components.resistor(id=name, resistance=float(element["resistance_ohm"]) * u.ohm)
    if kind == "capacitor":
        return components.capacitor(id=name, capacitance=float(element["capacitance_farad"]) * u.farad)
    if kind == "inductor":
        return components.inductor(id=name, inductance=float(element["inductance_henry"]) * u.henry)
    return components.josephson_junction(
        id=name,
        josephson_inductance=float(element["josephson_inductance_henry"]) * u.henry,
        junction_capacitance=float(element["junction_capacitance_farad"]) * u.farad,
    )


def _result_document(document: JsonObject, input_id: str, scattering: MatrixView) -> dict[str, object]:
    """Describe the solved S matrix, after confirming that it answers this document."""
    ports = [
        {"id": port["id"], "reference_impedance_ohm": port["reference_impedance_ohm"]}
        for port in document["ports"]
    ]
    frequencies = scattering.frequencies.to("hertz").magnitude
    s = scattering.matrix.to("dimensionless").magnitude
    if list(scattering.coordinates) != [port["id"] for port in ports]:
        raise SCNSimExecutionError("the solved Ports are not in the order of the document", stage=_STAGE)
    if not np.array_equal(frequencies, _floats(document["frequencies_hertz"])):
        raise SCNSimExecutionError("the solved frequencies are not those of the document", stage=_STAGE)
    if s.shape != (len(frequencies), len(ports), len(ports)) or not np.isfinite(s).all():
        raise SCNSimExecutionError("the solved S matrix is incomplete or not finite", stage=_STAGE)
    return {
        "format": RESULT_FORMAT,
        "version": RESULT_VERSION,
        "name": document["name"],
        "scnsim_version": version("scnsim"),
        "source_input": {"input_id": input_id},
        "conventions": {**CONVENTIONS, "matrix_axes": list(CONVENTIONS["matrix_axes"])},
        "ports": ports,
        "frequencies_hertz": frequencies.tolist(),
        "s_real": s.real.tolist(),
        "s_imag": s.imag.tolist(),
    }


def _floats(values: Sequence[float]) -> np.ndarray:
    return np.array(values, dtype=np.float64)
