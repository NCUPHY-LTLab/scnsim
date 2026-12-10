"""Capacitance networks and linear modes of lossless lumped circuits (Issue 64).

A ``capacitance_network`` stamps its Maxwell matrix into the nodal C as it is.
``LinearModesSpec`` solves ``K v = ω² C v`` on the original node basis. The
analytic cases compare frequencies and shapes with a 50-digit Decimal oracle of
the same binary64 primitives (oracle precision, not a tolerance), using the
existing forward rule ``relative_error <= 100 * kappa * float64_epsilon``.
Each ``kappa`` sums the exact first-order change of the observable over every
relatively perturbed primitive (network entry, capacitor or inductor):

- eigenvalue: ``p dλ = vᵀ (p dK - λ p dC) v`` with ``vᵀ C v = 1``, and a
  frequency changes by half of that relative eigenvalue change;
- shape: ``p dv_i = sum_{j != i} v_j vⱼᵀ (p dK - λ_i p dC) v_i / (λ_i - λ_j)
  - v_i (v_iᵀ p dC v_i) / 2``, normalized by ``max |v_i|``.

A ``ParameterSpace`` sweeps the same leaf point by point (Issue 68): each point
is checked against the same oracle and bound, and must equal the single call
at its ParameterSet bit for bit, in both storages.
"""
from __future__ import annotations

from decimal import Decimal, localcontext
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from jsonschema import Draft202012Validator
import numpy as np
from referencing import Registry, Resource

from scnsim import (CircuitPlan, CircuitRun, InMemoryLinearModesResult,
                    InMemoryParameterSweepResult, LinearModesResult, LinearModesSpec,
                    NumericalResolutionUnresolved, ParameterDefinitions, ParameterSet,
                    ParameterSpace, ParameterSpec, ParameterSweepResult, ReductionPipeline,
                    RuntimePreparationError, SCNSimError, SCNSimValidationError,
                    SensitivitySpec, StaticCapacitanceSpec,
                    UnsupportedSingularCapacitanceForLinearModes, components, units as u)
from scnsim.authoring.identity import canonical_plan_snapshot
from scnsim.numeric_encoding import array_from_record
from tests.analytic_conditions import CA, CB, CM, LA, LB, assert_forward


ORACLE_DIGITS = 50  # Oracle arithmetic precision, not a comparison tolerance.

# Maxwell matrix of four terminals in farads. One positive off-diagonal entry
# (a, c) and a nonzero coupling to the grounded shield show that nothing is
# clipped and no diagonal is rebuilt from row sums.
NETWORK = np.array([[100.0e-15, -5.0e-15, 1.0e-15, -4.0e-15],
                    [-5.0e-15, 80.0e-15, -3.0e-15, -2.0e-15],
                    [1.0e-15, -3.0e-15, 60.0e-15, -6.0e-15],
                    [-4.0e-15, -2.0e-15, -6.0e-15, 90.0e-15]])
EXTRA_A, EXTRA_BC, SERIES_C = 7.0e-15, 2.0e-15, 3.0e-15


def _network_plan():
    """Network on pad_a, pad_b, coupler and a grounded shield, plus extra C.

    Every nodal C entry has at most two contributions, so the expected matrix
    has one binary64 addition per entry and its bits are order-independent.
    """
    plan = CircuitPlan(id="network_round_trip")
    net = plan.add(components.capacitance_network(
        id="maxwell", terminals=("a", "b", "c", "shield"), matrix=NETWORK * u.F))
    pad_a, pad_b, coupler = plan.bus(id="pad_a"), plan.bus(id="pad_b"), plan.bus(id="coupler")
    for terminal, bus in (("a", pad_a), ("b", pad_b), ("c", coupler)):
        plan.link(id="wire_" + terminal, endpoints=(bus, net.pin(terminal)))
    plan.ground_pins(pins=(net.pin("shield"),))
    extra = plan.add(components.capacitor(id="extra_a", capacitance=EXTRA_A * u.F))
    plan.branch(id="extra_a_branch", at=pad_a, elements=(extra,), end=plan.ground)
    mutual = plan.add(components.capacitor(id="extra_bc", capacitance=EXTRA_BC * u.F))
    plan.series(id="extra_bc_series", start=pad_b, elements=(mutual,), end=coupler)
    shunt = plan.add(components.inductor(id="la", inductance=8.0e-9 * u.H))
    plan.branch(id="la_branch", at=pad_a, elements=(shunt,), end=plan.ground)
    # pad_a -> L -> unnamed node -> C -> ground: the unnamed node has no bus.
    feed = plan.add(components.inductor(id="feed", inductance=9.0e-9 * u.H))
    tail = plan.add(components.capacitor(id="tail", capacitance=SERIES_C * u.F))
    plan.series(id="feed_series", start=pad_a, elements=(feed, tail), end=plan.ground)
    return plan


def _expected_network_c(labels):
    """Nodal C by bus label; the unnamed node carries only the tail capacitor."""
    rows = {"pad_a": 0, "pad_b": 1, "coupler": 2}
    expected = np.zeros((len(labels), len(labels)))
    for i, row in enumerate(labels):
        for j, column in enumerate(labels):
            if row in rows and column in rows:
                expected[i, j] = NETWORK[rows[row], rows[column]]
    index = {label: i for i, label in enumerate(labels)}
    a, b, c = index["pad_a"], index["pad_b"], index["coupler"]
    expected[a, a] = NETWORK[0, 0] + EXTRA_A
    expected[b, b] = NETWORK[1, 1] + EXTRA_BC
    expected[c, c] = NETWORK[2, 2] + EXTRA_BC
    expected[b, c] = NETWORK[1, 2] - EXTRA_BC
    expected[c, b] = NETWORK[2, 1] - EXTRA_BC
    (unnamed,) = (i for i, label in enumerate(labels) if label not in rows)
    expected[unnamed, unnamed] = SERIES_C
    return expected


def _single_lc_plan():
    plan = CircuitPlan(id="single_lc")
    node = plan.bus(id="resonator")
    capacitor = plan.add(components.capacitor(id="c", capacitance=CA * u.F))
    inductor = plan.add(components.inductor(id="l", inductance=LA * u.H))
    plan.parallel(id="lc", start=node, branches=((capacitor,), (inductor,)), end=plan.ground)
    return plan


def _coupled_matrix():
    return np.array([[CA + CM, -CM], [-CM, CB + CM]])


def _coupled_plan(inductance_a=LA * u.H):
    """Two grounded LCs whose capacitance, with the coupling, is one network."""
    plan = CircuitPlan(id="coupled_lc")
    net = plan.add(components.capacitance_network(
        id="maxwell", terminals=("a", "b"), matrix=_coupled_matrix() * u.F))
    for terminal, inductance in (("a", inductance_a), ("b", LB * u.H)):
        bus = plan.bus(id="pad_" + terminal)
        plan.link(id="wire_" + terminal, endpoints=(bus, net.pin(terminal)))
        inductor = plan.add(components.inductor(id="l_" + terminal, inductance=inductance))
        plan.branch(id="l_" + terminal + "_branch", at=bus, elements=(inductor,), end=plan.ground)
    return plan


FLOAT_CA, FLOAT_CB, FLOAT_CM, FLOAT_L = 70.0e-15, 50.0e-15, 10.0e-15, 6.0e-9


def _floating_matrix():
    return np.array([[FLOAT_CA + FLOAT_CM, -FLOAT_CM], [-FLOAT_CM, FLOAT_CB + FLOAT_CM]])


def _floating_plan():
    """A floating pair: one inductor between two pads, none to ground."""
    plan = CircuitPlan(id="floating_pair")
    net = plan.add(components.capacitance_network(
        id="maxwell", terminals=("a", "b"), matrix=_floating_matrix() * u.F))
    pad_a, pad_b = plan.bus(id="pad_a"), plan.bus(id="pad_b")
    plan.link(id="wire_a", endpoints=(pad_a, net.pin("a")))
    plan.link(id="wire_b", endpoints=(pad_b, net.pin("b")))
    inductor = plan.add(components.inductor(id="junction", inductance=FLOAT_L * u.H))
    plan.series(id="junction_series", start=pad_a, elements=(inductor,), end=pad_b)
    return plan


# The two bare frequencies 1/sqrt(L C_ii) of the coupled pair are equal at
# L_CROSS; the sweep of pad_a's inductance passes through it.
L_CROSS = LB * (CB + CM) / (CA + CM)
SWEEP_LA = (6.0e-9, 7.0e-9, 8.0e-9, L_CROSS, 8.5e-9, 9.5e-9, 11.0e-9)

# 2⁻⁴⁶ F (about 14.2 fF) on each pad: its square root is a power of two, so the
# Cholesky factor and the reduced matrix of the grounded pair are exact.
PAIR_C = 2.0 ** -46
# 1/LARGE_L is far below half an ulp of 1/FLOAT_L, so pad_a's stiffness rounds
# to the junction's alone and the assembled K is exactly singular.
LARGE_L = 1.0e30
GROUND_L = (8.0e-9, LARGE_L, 12.0e-9)


def _sweep_parameter(baseline):
    definitions = ParameterDefinitions(id="sweep_inputs")
    return definitions.parameter(id="l", baseline=baseline * u.H, spec=ParameterSpec(unit=u.H))


def _grounded_pair_plan(inductance):
    """Two pads joined by a junction; one more inductor ties pad_a to ground.

    Both pads reach ground inductively, so no mode has zero frequency by
    topology. With ``LARGE_L`` the computed K is singular all the same, and
    the eigenvalue of the mode that the ground inductor sets is exactly 0.
    """
    plan = CircuitPlan(id="grounded_pair")
    net = plan.add(components.capacitance_network(
        id="maxwell", terminals=("a", "b"), matrix=np.diag([PAIR_C, PAIR_C]) * u.F))
    pad_a, pad_b = plan.bus(id="pad_a"), plan.bus(id="pad_b")
    plan.link(id="wire_a", endpoints=(pad_a, net.pin("a")))
    plan.link(id="wire_b", endpoints=(pad_b, net.pin("b")))
    junction = plan.add(components.inductor(id="junction", inductance=FLOAT_L * u.H))
    plan.series(id="junction_series", start=pad_a, elements=(junction,), end=pad_b)
    ground = plan.add(components.inductor(id="l_ground", inductance=inductance))
    plan.branch(id="ground_branch", at=pad_a, elements=(ground,), end=plan.ground)
    return plan


def _pencil_oracle(capacitance, stiffness):
    """Ascending eigenpairs of a 1x1 or 2x2 pencil; vᵀCv = 1, largest entry positive."""
    with localcontext() as context:
        context.prec = ORACLE_DIGITS
        c = [[Decimal.from_float(float(x)) for x in row] for row in capacitance]
        k = [[Decimal.from_float(float(x)) for x in row] for row in stiffness]
        if len(c) == 1:
            pairs = [(k[0][0] / c[0][0], [1 / c[0][0].sqrt()])]
        else:
            a = c[0][0] * c[1][1] - c[0][1] * c[1][0]
            b = k[0][0] * c[1][1] + k[1][1] * c[0][0] - k[0][1] * c[1][0] - k[1][0] * c[0][1]
            d = k[0][0] * k[1][1] - k[0][1] * k[1][0]
            root = (b * b - 4 * a * d).sqrt()
            pairs = []
            for value in ((b - root) / (2 * a), (b + root) / (2 * a)):
                q = [[k[i][j] - value * c[i][j] for j in range(2)] for i in range(2)]
                first, second = [-q[0][1], q[0][0]], [q[1][1], -q[1][0]]
                vector = first if abs(first[0]) + abs(first[1]) >= abs(second[0]) + abs(second[1]) else second
                norm = sum(vector[i] * c[i][j] * vector[j] for i in range(2) for j in range(2)).sqrt()
                vector = [item / norm for item in vector]
                if abs(vector[1]) > abs(vector[0]) and vector[1] < 0 or abs(vector[0]) >= abs(vector[1]) and vector[0] < 0:
                    vector = [-item for item in vector]
                pairs.append((value, vector))
        return (np.array([float(value) for value, _ in pairs]),
                np.array([[float(item) for item in vector] for _, vector in pairs]).T)


def _conditions(eigenvalues, shapes, perturbations, *, skip=0):
    """Componentwise first-order bounds of frequencies and shapes over primitives."""
    frequency, shape = [], []
    for i in range(skip, len(eigenvalues)):
        vi, li = shapes[:, i], eigenvalues[i]
        df, dv = 0.0, 0.0
        for dc, dk in perturbations:
            df += abs(vi @ (dk - li * dc) @ vi) / (2 * li)
            change = -0.5 * vi * (vi @ dc @ vi)
            for j in range(len(eigenvalues)):
                if j != i:
                    vj = shapes[:, j]
                    change = change + vj * (vj @ (dk - li * dc) @ vi) / (li - eigenvalues[j])
            dv += np.max(np.abs(change)) / np.max(np.abs(vi))
        frequency.append(df)
        shape.append(dv)
    return frequency, shape


def _entry_perturbations(matrix):
    """Relative perturbation of each independent symmetric matrix entry."""
    rows = []
    for i in range(len(matrix)):
        for j in range(i, len(matrix)):
            unit = np.zeros_like(matrix)
            unit[i, j] = unit[j, i] = matrix[i, j]
            rows.append((unit, np.zeros_like(matrix)))
    return rows


def _inductor_perturbation(incidence, inductance):
    b = np.asarray(incidence, dtype=float)
    return np.zeros((len(b), len(b))), -np.outer(b, b) / inductance


def _bits(array):
    value = np.asarray(array)
    return {"dtype": value.dtype.str, "shape": list(value.shape), "bytes": value.tobytes(order="C").hex()}


def _tree(value):
    if isinstance(value, dict) or hasattr(value, "items"):
        if set(value) == {"dtype", "shape", "data_hex"}:
            return _bits(array_from_record(dict(value)))
        return {key: _tree(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_tree(child) for child in value]
    if isinstance(value, np.ndarray):
        return _bits(value)
    if isinstance(value, float):
        return {"f64": struct.pack(">d", value).hex()}
    return value


def _public(result):
    """Every public value of a mode result, with exact array bits."""
    return {"frequencies": _bits(result.frequencies.magnitude), "frequency_unit": str(result.frequencies.units),
            "shapes": _bits(result.shapes.magnitude), "shape_unit": str(result.shapes.units),
            "residuals": _bits(result.residuals.magnitude), "residual_unit": str(result.residuals.units),
            "zero_frequency_count": result.zero_frequency_count, "nodes": list(result.nodes),
            "node_ids": list(result.node_ids), "reference": result.reference,
            "evidence": _tree(result.evidence)}


def _saved_modes(workspace):
    """Reopen a Workspace and read the saved result; used from a fresh process."""
    run = CircuitRun(plan=_network_plan(), workspace=Path(workspace), precision="float64")
    try:
        return _public(run.resolve(run.original, LinearModesSpec()))
    finally:
        run.close()


def _evaluate(plan, storage, directory, spec):
    run = CircuitRun(plan=plan, storage=storage, precision="float64",
                     **({"workspace": Path(directory)} if storage == "workspace" else {}))
    try:
        return run.evaluate(run.original, spec)
    finally:
        run.close()


def _failure_record(error):
    """Type, kind, stage and evidence of a typed failure, with exact array bits."""
    return {"type": type(error).__name__, "kind": error.kind, "stage": error.stage,
            "evidence": _tree(dict(error.evidence))}


def _outcome(point):
    return _public(point.result) if point.succeeded else _failure_record(point.failure)


def _sweep_runs(plan, parameter, values, storage, directory):
    """One sweep, the single call at each of its points and, for a Workspace, the readback.

    Returns the sweep and its point outcomes, the outcome of each single call
    (its public values, or the typed error it raised), the outcomes of the
    points that ``select`` finds for the last value, and the outcomes that
    ``resolve`` reads from a reopened Workspace (``None`` in memory).
    """
    def open_run():
        return CircuitRun(plan=plan, storage=storage, precision="float64",
                          **({"workspace": Path(directory)} if storage == "workspace" else {}))

    space = ParameterSpace.grid(axes={parameter: np.array(values) * u.H})
    run = open_run()
    try:
        sweep = run.evaluate(run.original, LinearModesSpec(), parameters=space)
        outcomes = [_outcome(point) for point in sweep.points]
        selected = [_outcome(point) for point in
                    sweep.select(parameters=ParameterSet({parameter: values[-1] * u.H})).points]
        singles = []
        for value in values:
            try:
                single = run.evaluate(run.original, LinearModesSpec(),
                                      parameters=ParameterSet({parameter: value * u.H}))
            except SCNSimError as error:
                singles.append(_failure_record(error))
            else:
                singles.append(_public(single))
    finally:
        run.close()
    readback = None
    if storage == "workspace":
        run = open_run()
        try:
            readback = [_outcome(point) for point in
                        run.resolve(run.original, LinearModesSpec(), parameters=space).points]
        finally:
            run.close()
    return sweep, outcomes, singles, selected, readback


class CapacitanceNetworkTests(unittest.TestCase):
    def test_static_capacitance_reads_back_the_network_and_extra_capacitors(self):
        with TemporaryDirectory() as directory:
            for storage in ("memory", "workspace"):
                with self.subTest(storage=storage):
                    run = CircuitRun(plan=_network_plan(), storage=storage, precision="float64",
                                     **({"workspace": Path(directory)} if storage == "workspace" else {}))
                    try:
                        static = run.evaluate(run.original, StaticCapacitanceSpec())
                        modes = run.evaluate(run.original, LinearModesSpec())
                    finally:
                        run.close()
                    # Both results share the compiled node order; the mode
                    # result names each compiled node by its Plan bus.
                    self.assertEqual(tuple(static.row_coordinates), modes.node_ids)
                    labels = dict(zip(modes.node_ids, modes.nodes))
                    self.assertEqual(sorted(label for label in modes.nodes if not label.startswith("net-")),
                                     ["coupler", "pad_a", "pad_b"])
                    unnamed = [node for node in modes.node_ids if labels[node] == node]
                    self.assertEqual(len(unnamed), 1)
                    self.assertEqual(modes.reference, "ground")
                    expected = _expected_network_c([labels[node] for node in static.row_coordinates])
                    self.assertEqual(str(static.matrix.units), "farad")
                    # Bit equality of every entry is the energy statement: for
                    # any node potentials v, vᵀCv is the network's own energy
                    # (shield at ground) plus each extra capacitor's, once.
                    self.assertEqual(_bits(static.matrix.magnitude), _bits(expected))

    def test_inductive_islands_set_the_zero_frequency_count(self):
        result = _evaluate(_network_plan(), "memory", None, LinearModesSpec())
        # pad_b and coupler have no inductive path; pad_a and the unnamed node
        # reach ground through la.
        self.assertEqual(result.zero_frequency_count, 2)
        self.assertEqual(result.frequencies.magnitude.shape, (2,))
        self.assertEqual(result.shapes.magnitude.shape, (4, 2))
        self.assertTrue(np.all(np.diff(result.frequencies.magnitude) > 0))

    def test_factory_refuses_unsupported_matrices(self):
        definitions = ParameterDefinitions(id="network_inputs")
        scalar = definitions.parameter(id="c", baseline=1.0 * u.fF, spec=ParameterSpec(unit=u.fF))
        cases = (
            (TypeError, dict(matrix=scalar)),
            (TypeError, dict(matrix=np.eye(2))),
            (ValueError, dict(matrix=np.array([[2.0, -1.0], [-1.000001, 2.0]]) * u.fF)),
            (ValueError, dict(matrix=np.array([[np.nan, 0.0], [0.0, 1.0]]) * u.fF)),
            (SCNSimValidationError, dict(matrix=np.eye(3) * u.fF)),
            (ValueError, dict(matrix=np.eye(2) * u.fF, reference="shield")),
            (ValueError, dict(matrix=np.eye(2) * u.H)),
        )
        for error, arguments in cases:
            with self.subTest(arguments=sorted(arguments)), self.assertRaises(error):
                components.capacitance_network(id="bad", terminals=("a", "b"), **arguments)
        with self.assertRaises(ValueError):
            components.capacitance_network(id="bad", terminals=("a", "a"), matrix=np.eye(2) * u.fF)

    def test_plan_with_a_network_satisfies_the_published_v2_plan_schema(self):
        schemas = Path(__file__).parents[1] / "src" / "scnsim" / "_schemas"
        common = json.loads((schemas / "identity-common.schema.json").read_text(encoding="utf-8"))
        v2 = json.loads((schemas / "identity-v2.schema.json").read_text(encoding="utf-8"))
        # identity-v2 names identity-common by its file name.
        registry = Registry().with_resources([
            (common["$id"], Resource.from_contents(common)),
            ("identity-common.schema.json", Resource.from_contents(common)),
            (v2["$id"], Resource.from_contents(v2)),
        ])
        validator = Draft202012Validator({"$ref": v2["$id"] + "#/$defs/plan"}, registry=registry)
        for plan in (_network_plan(), _coupled_plan()):
            document = dict(canonical_plan_snapshot(plan._capture_authoring_snapshot()), schema="scnsim.plan")
            with self.subTest(plan=document["plan_id"]):
                self.assertEqual([error.message for error in validator.iter_errors(document)], [])

    def test_schematic_refuses_a_capacitance_network(self):
        with self.assertRaises(SCNSimValidationError) as caught:
            _coupled_plan().prepare_schematic()
        self.assertEqual(caught.exception.stage, "schematic_layout")


class LinearModeAnalyticTests(unittest.TestCase):
    def test_single_lc(self):
        result = _evaluate(_single_lc_plan(), "memory", None, LinearModesSpec())
        eigenvalues, shapes = _pencil_oracle([[CA]], [[1 / LA]])
        self.assertEqual(result.zero_frequency_count, 0)
        self.assertEqual(result.nodes, ("resonator",))
        frequency, shape = _conditions(eigenvalues, shapes, [
            (np.array([[CA]]), np.zeros((1, 1))), _inductor_perturbation([1.0], LA)])
        assert_forward(self, "single LC frequency", result.frequencies.to("hertz").magnitude,
                       np.sqrt(eigenvalues) / (2 * np.pi), frequency[0], "hertz")
        assert_forward(self, "single LC shape", result.shapes.to("volt").magnitude,
                       shapes, shape[0], "volt")

    def test_two_lcs_coupled_by_a_capacitance_network(self):
        matrix = _coupled_matrix()
        stiffness = np.diag([1 / LA, 1 / LB])
        eigenvalues, shapes = _pencil_oracle(matrix, stiffness)
        frequency, shape = _conditions(eigenvalues, shapes, [
            *_entry_perturbations(matrix), _inductor_perturbation([1.0, 0.0], LA),
            _inductor_perturbation([0.0, 1.0], LB)])
        result = _evaluate(_coupled_plan(), "memory", None, LinearModesSpec())
        self.assertEqual(result.zero_frequency_count, 0)
        self.assertEqual(result.nodes, ("pad_a", "pad_b"))
        for mode in range(2):
            assert_forward(self, f"coupled LC frequency {mode}", result.frequencies.to("hertz").magnitude[mode],
                           np.sqrt(eigenvalues[mode]) / (2 * np.pi), frequency[mode], "hertz")
            assert_forward(self, f"coupled LC shape {mode}", result.shapes.to("volt").magnitude[:, mode],
                           shapes[:, mode], shape[mode], "volt")
            column = result.shapes.magnitude[:, mode]
            self.assertGreater(column[np.argmax(np.abs(column))], 0)

    def test_floating_pair_has_one_zero_frequency_mode(self):
        matrix = _floating_matrix()
        g = 1 / FLOAT_L
        stiffness = np.array([[g, -g], [-g, g]])
        eigenvalues, shapes = _pencil_oracle(matrix, stiffness)
        frequency, shape = _conditions(eigenvalues, shapes, [
            *_entry_perturbations(matrix), _inductor_perturbation([1.0, -1.0], FLOAT_L)], skip=1)
        result = _evaluate(_floating_plan(), "memory", None, LinearModesSpec())
        self.assertEqual(result.zero_frequency_count, 1)
        self.assertEqual(result.frequencies.magnitude.shape, (1,))
        self.assertEqual(result.evidence["zero_frequency_count"], 1)
        self.assertEqual(array_from_record(dict(result.evidence["zero_mode_eigenvalues_rad2_s2"])).shape, (1,))
        assert_forward(self, "floating pair frequency", result.frequencies.to("hertz").magnitude[0],
                       np.sqrt(eigenvalues[1]) / (2 * np.pi), frequency[0], "hertz")
        assert_forward(self, "floating pair shape", result.shapes.to("volt").magnitude[:, 0],
                       shapes[:, 1], shape[0], "volt")


class LinearModeStorageTests(unittest.TestCase):
    def test_memory_and_workspace_agree_bit_for_bit_after_close_and_in_a_fresh_process(self):
        with TemporaryDirectory() as directory:
            memory = _evaluate(_network_plan(), "memory", None, LinearModesSpec())
            self.assertIsInstance(memory, InMemoryLinearModesResult)
            workspace = _evaluate(_network_plan(), "workspace", directory, LinearModesSpec())
            self.assertIsInstance(workspace, LinearModesResult)
            expected = _public(memory)
            self.assertEqual(expected, _public(workspace))
            self.assertEqual(expected, _saved_modes(directory))
            command = [sys.executable, "-c",
                       "import json,sys; from tests.test_linear_modes import _saved_modes; "
                       "print(json.dumps(_saved_modes(sys.argv[1])))", directory]
            child = subprocess.run(command, capture_output=True, text=True, cwd=Path(__file__).parents[1])
            self.assertEqual(child.returncode, 0, child.stderr)
            self.assertEqual(expected, json.loads(child.stdout))

    def test_singular_capacitance_raises_the_same_typed_error_in_both_storages(self):
        def plan():
            # The node between two inductors carries no capacitance at all.
            result = CircuitPlan(id="singular_c")
            pad, mid = result.bus(id="pad"), result.bus(id="mid")
            capacitor = result.add(components.capacitor(id="c", capacitance=CA * u.F))
            result.branch(id="c_branch", at=pad, elements=(capacitor,), end=result.ground)
            first = result.add(components.inductor(id="l_1", inductance=LA * u.H))
            second = result.add(components.inductor(id="l_2", inductance=LB * u.H))
            result.series(id="l_1_series", start=pad, elements=(first,), end=mid)
            result.branch(id="l_2_branch", at=mid, elements=(second,), end=result.ground)
            return result

        errors = []
        with TemporaryDirectory() as directory:
            for storage in ("memory", "workspace"):
                with self.subTest(storage=storage), \
                        self.assertRaises(UnsupportedSingularCapacitanceForLinearModes) as caught:
                    _evaluate(plan(), storage, directory, LinearModesSpec())
                errors.append(caught.exception)
        self.assertEqual({error.stage for error in errors}, {"linear_modes_capacitance_factor"})
        self.assertEqual(_tree(dict(errors[0].evidence)), _tree(dict(errors[1].evidence)))


class LinearModeSweepTests(unittest.TestCase):
    def test_every_point_matches_the_oracle_through_the_crossing_of_the_bare_frequencies(self):
        parameter = _sweep_parameter(LA)
        run = CircuitRun(plan=_coupled_plan(parameter), storage="memory", precision="float64")
        try:
            sweep = run.evaluate(run.original, LinearModesSpec(), parameters=ParameterSpace.grid(
                axes={parameter: np.array(SWEEP_LA) * u.H}))
        finally:
            run.close()
        self.assertIsInstance(sweep, InMemoryParameterSweepResult)
        self.assertEqual(len(sweep.points), len(SWEEP_LA))
        matrix = _coupled_matrix()
        dominant = []
        for inductance, point in zip(SWEEP_LA, sweep.points, strict=True):
            self.assertTrue(point.succeeded)
            result = point.result
            self.assertIsInstance(result, InMemoryLinearModesResult)
            self.assertEqual(result.nodes, ("pad_a", "pad_b"))
            eigenvalues, shapes = _pencil_oracle(matrix, np.diag([1 / inductance, 1 / LB]))
            frequency, shape = _conditions(eigenvalues, shapes, [
                *_entry_perturbations(matrix), _inductor_perturbation([1.0, 0.0], inductance),
                _inductor_perturbation([0.0, 1.0], LB)])
            for mode in range(2):
                label = f"swept L_a={inductance!r} H mode {mode}"
                assert_forward(self, label + " frequency", result.frequencies.to("hertz").magnitude[mode],
                               np.sqrt(eigenvalues[mode]) / (2 * np.pi), frequency[mode], "hertz")
                assert_forward(self, label + " shape", result.shapes.to("volt").magnitude[:, mode],
                               shapes[:, mode], shape[mode], "volt")
            columns = np.abs(result.shapes.magnitude)
            dominant.append(tuple(result.nodes[np.argmax(columns[:, mode])] for mode in range(2)))
        # Ascending order follows the adiabatic branch: the lower mode lives on
        # pad_b while pad_a's bare frequency is the higher one, then on pad_a.
        self.assertEqual(dominant[0], ("pad_b", "pad_a"))
        self.assertEqual(dominant[-1], ("pad_a", "pad_b"))

    def test_each_point_equals_its_single_call_in_both_storages_and_after_reopening(self):
        parameter = _sweep_parameter(LA)
        plan = _coupled_plan(parameter)
        with TemporaryDirectory() as directory:
            memory = _sweep_runs(plan, parameter, SWEEP_LA, "memory", None)
            workspace = _sweep_runs(plan, parameter, SWEEP_LA, "workspace", directory)
        self.assertIsInstance(memory[0], InMemoryParameterSweepResult)
        self.assertIsInstance(workspace[0], ParameterSweepResult)
        for storage, (_, outcomes, singles, selected, _) in (("memory", memory), ("workspace", workspace)):
            with self.subTest(storage=storage):
                self.assertEqual(outcomes, singles)
                self.assertEqual(selected, outcomes[-1:])
        self.assertEqual(memory[1], workspace[1])
        self.assertEqual(workspace[4], workspace[1])

    def test_a_failed_point_stays_in_the_sweep_and_its_single_call_raises(self):
        parameter = _sweep_parameter(GROUND_L[0])
        plan = _grounded_pair_plan(parameter)
        with TemporaryDirectory() as directory:
            memory = _sweep_runs(plan, parameter, GROUND_L, "memory", None)
            workspace = _sweep_runs(plan, parameter, GROUND_L, "workspace", directory)
        for storage, (_, outcomes, singles, _, _) in (("memory", memory), ("workspace", workspace)):
            with self.subTest(storage=storage):
                self.assertEqual([outcome.get("type") for outcome in outcomes],
                                 [None, "NumericalResolutionUnresolved", None])
                self.assertEqual(outcomes[1]["stage"], "linear_modes_spectrum")
                self.assertEqual([outcomes[0]["zero_frequency_count"], outcomes[2]["zero_frequency_count"]],
                                 [0, 0])
                # The single call at the failed point raised this same error.
                self.assertEqual(outcomes, singles)
        self.assertEqual(memory[1], workspace[1])
        self.assertEqual(workspace[4], workspace[1])
        failed = memory[0].points[1]
        self.assertFalse(failed.succeeded)
        self.assertIsInstance(failed.failure, NumericalResolutionUnresolved)
        with self.assertRaises(NumericalResolutionUnresolved):
            failed.result


class LinearModeRefusalTests(unittest.TestCase):
    def test_reduced_views_lossy_plans_and_static_capacitance_sweeps_are_refused_before_an_attempt(self):
        definitions = ParameterDefinitions(id="sweep_inputs")
        capacitance = definitions.parameter(id="c", baseline=CA * u.F, spec=ParameterSpec(unit=u.F))
        plan = CircuitPlan(id="refusals")
        node = plan.bus(id="resonator")
        capacitor = plan.add(components.capacitor(id="c", capacitance=capacitance))
        inductor = plan.add(components.inductor(id="l", inductance=LA * u.H))
        plan.parallel(id="lc", start=node, branches=((capacitor,), (inductor,)), end=plan.ground)
        with TemporaryDirectory() as directory:
            for storage in ("memory", "workspace"):
                run = CircuitRun(plan=plan, storage=storage, precision="float64",
                                 **({"workspace": Path(directory)} if storage == "workspace" else {}))
                try:
                    retained = run.original.reduce(ReductionPipeline().retain(node.node))
                    with self.subTest(storage=storage, case="retain"), \
                            self.assertRaises(SCNSimValidationError) as caught:
                        run.evaluate(retained, LinearModesSpec())
                    self.assertEqual(caught.exception.stage, "preflight")
                    # Linear modes accept a ParameterSpace; static capacitance does not.
                    sweep = ParameterSpace.grid(axes={capacitance: [CA, CB] * u.F})
                    with self.subTest(storage=storage, case="static capacitance sweep"), \
                            self.assertRaises(RuntimePreparationError) as refused:
                        run.evaluate(run.original, StaticCapacitanceSpec(), parameters=sweep)
                    self.assertEqual(refused.exception.stage, "preflight")
                finally:
                    run.close()

        lossy = CircuitPlan(id="lossy")
        node = lossy.bus(id="resonator")
        resistor = lossy.add(components.resistor(id="r", resistance=50.0 * u.ohm))
        inductor = lossy.add(components.inductor(id="l", inductance=LA * u.H))
        capacitor = lossy.add(components.capacitor(id="c", capacitance=CA * u.F))
        lossy.parallel(id="rlc", start=node, branches=((resistor,), (inductor,), (capacitor,)), end=lossy.ground)
        with self.assertRaises(SCNSimValidationError) as caught:
            _evaluate(lossy, "memory", None, LinearModesSpec())
        self.assertEqual(caught.exception.evidence["models"], ("resistor",))

    def test_modes_offer_no_sensitivity_or_optimization_selector(self):
        self.assertFalse(any(hasattr(LinearModesSpec(), name) for name in ("frequency", "value", "matrix")))
        with self.assertRaises(TypeError):
            SensitivitySpec(quantities={"modes": LinearModesSpec()}, wrt=(), derivative=None)


if __name__ == "__main__":
    unittest.main()
