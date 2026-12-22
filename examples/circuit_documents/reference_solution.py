"""An independent S matrix for circuit documents, to compare a solver against.

This file reads the same JSON as ``scnsim.circuit_document`` and shares no code with SCNSim:
it needs only NumPy. It writes Kirchhoff's current law for the node voltages, adds one
current per inductor (modified nodal analysis), and closes every Port with its reference
impedance. Time dependence is exp(-i*omega*t), so a capacitor is ``-i*omega*C``.

It covers what the three example documents use: resistors, capacitors, coupled inductors
and a lossless single-conductor line, which is solved exactly instead of in sections.

    python reference_solution.py two_port_unequal_impedance.json
"""

import json
import sys

import numpy as np


def reference_scattering(document):
    """Return S as a complex array indexed by frequency, output Port and input Port."""
    return np.array([_scattering_at(document, 2 * np.pi * f) for f in document["frequencies_hertz"]])


def _scattering_at(document, omega):
    nodes = {name: index for index, name in enumerate(document["nodes"])}
    inductors = [element for element in document["elements"] if element["kind"] == "inductor"]
    admittance = np.zeros((len(nodes), len(nodes)), dtype=complex)
    for element in document["elements"]:
        if element["kind"] != "inductor":
            _add_admittance(admittance, nodes, element, omega)

    ports = np.zeros((len(nodes), len(document["ports"])))
    for column, port in enumerate(document["ports"]):
        ports[nodes[port["node"]], column] = 1
    root = np.sqrt([port["reference_impedance_ohm"] for port in document["ports"]])
    admittance += ports @ np.diag(1 / root**2) @ ports.T

    # Unknowns: node voltages, then the current through each inductor from its first node.
    # The last rows say that this voltage drop plus i*omega*L*I is zero.
    currents = np.zeros((len(nodes), len(inductors)))
    for column, inductor in enumerate(inductors):
        currents[:, column] = _difference(nodes, *inductor["nodes"])
    inductance = _inductance_matrix(inductors, document["couplings"])
    system = np.block([[admittance, currents], [currents.T, 1j * omega * inductance]])

    # A unit incoming wave at one Port drives 2/sqrt(R) into its node.
    drive = np.vstack([ports @ np.diag(2 / root), np.zeros((len(inductors), len(root)))])
    voltages = np.linalg.solve(system, drive)[: len(nodes)]
    return np.diag(1 / root) @ ports.T @ voltages - np.eye(len(root))


def _add_admittance(admittance, nodes, element, omega):
    if element["kind"] == "transmission_line":
        _add_lossless_line(admittance, nodes, element, omega)
        return
    if element["kind"] == "resistor":
        value = 1 / element["resistance_ohm"]
    elif element["kind"] == "capacitor":
        value = -1j * omega * element["capacitance_farad"]
    else:
        raise NotImplementedError(element["kind"])
    drop = _difference(nodes, *element["nodes"])
    admittance += value * np.outer(drop, drop)


def _add_lossless_line(admittance, nodes, line, omega):
    """Add the exact two-ended admittance of a uniform lossless line."""
    if len(line["head_nodes"]) != 1 or line["resistance_ohm_per_meter"][0][0] or line["conductance_siemens_per_meter"][0][0]:
        raise NotImplementedError("only a lossless line with one conductor")
    inductance = line["inductance_henry_per_meter"][0][0]
    capacitance = line["capacitance_farad_per_meter"][0][0]
    phase = omega * np.sqrt(inductance * capacitance) * line["length_meter"]
    characteristic = np.sqrt(capacitance / inductance)
    head = _difference(nodes, line["head_nodes"][0], "ground")
    tail = _difference(nodes, line["tail_nodes"][0], "ground")
    admittance += 1j * characteristic / np.tan(phase) * (np.outer(head, head) + np.outer(tail, tail))
    admittance -= 1j * characteristic / np.sin(phase) * (np.outer(head, tail) + np.outer(tail, head))


def _inductance_matrix(inductors, couplings):
    matrix = np.diag([inductor["inductance_henry"] for inductor in inductors]).astype(float)
    place = {inductor["id"]: index for index, inductor in enumerate(inductors)}
    for coupling in couplings:
        a, b = (place[name] for name in coupling["inductors"])
        matrix[a, b] = matrix[b, a] = coupling["coefficient"] * np.sqrt(matrix[a, a] * matrix[b, b])
    return matrix


def _difference(nodes, first, second):
    """Return the row that takes the voltage from the first node to the second."""
    row = np.zeros(len(nodes))
    if first != "ground":
        row[nodes[first]] += 1
    if second != "ground":
        row[nodes[second]] -= 1
    return row


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as file:
        example = json.load(file)
    for frequency, matrix in zip(example["frequencies_hertz"], reference_scattering(example)):
        print(f"{frequency / 1e9:g} GHz")
        print(np.array2string(matrix, precision=6))
