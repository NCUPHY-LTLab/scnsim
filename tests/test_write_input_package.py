"""Input packages written from a ``CircuitRun`` (Issue 75).

A written package has to give the S matrix that the Run itself gives, so each circuit is solved
both ways and the whole complex matrix is compared. Every request that a package cannot hold
must be refused by name, and a refused request must leave the folder as it was.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np

from scnsim import (
    RLGC, CircuitPlan, CircuitRun, DirectSolveSpec, ElectricalResolution, InputPackageError, ParameterDefinitions,
    ParameterSet, ParameterSpace, ParameterSpec, ReductionPipeline, SCNSimCapabilityError, SParameterTrace,
    check_input_package, components, units as u,
)
from tests.test_input_package import BRIDGE, LINE, UNEQUAL, case, checked, every_kind
from tests.test_manual_diagrams import _chapter_one_plan

LARGEST_DIFFERENCE = 1e-10
SPEC = DirectSolveSpec(frequencies=[7.5, 4.0, 5.2, 6.0] * u.GHz)
TRACED = DirectSolveSpec(frequencies=SPEC.frequencies, traces=[SParameterTrace(
    id="reflection", input_port="port a", output_port="port a", input_mode=(), output_mode=(),
)])


def add_port(plan, bus, *, role="terminated", impedance=50):
    return plan.add_port(id=f"port {bus.id}", at=bus, role=role, reference_impedance=impedance * u.ohm)


def pumped_squid():
    """A floating symmetric SQUID in a subsystem, coupled with both signs to a line that starts at ground.

    Returns the Plan and the parameter for the capacitance of one island.
    """
    island = ParameterDefinitions(id="design").parameter(
        id="island capacitance", baseline=70 * u.fF, spec=ParameterSpec(unit=u.fF)
    )
    plan = CircuitPlan(id="pumped SQUID")
    chip = plan.subsystem(id="chip")
    signal, pump = plan.bus(id="signal"), plan.bus(id="pump")
    line = plan.add(components.inductor(id="line", inductance=1.5 * u.nH))
    plan.series(id="pump line", start=plan.ground, elements=(line,), end=pump)

    qubit = chip.add(components.floating_parallel_symmetric_squid_resonator(
        id="qubit",
        terminal_1_to_reference_capacitance=island,
        terminal_2_to_reference_capacitance=65 * u.fF,
        terminal_mutual_capacitance=20 * u.fF,
        josephson_inductance=12 * u.nH,
        junction_capacitance=1 * u.fF,
        loop_inductance=0.4 * u.nH,
    ))
    first, second = chip.bus(id="first"), chip.bus()
    chip.link(id="to first", endpoints=(first, qubit.pin("terminal_1")))
    chip.link(id="to second", endpoints=(second, qubit.pin("terminal_2")))
    pickup = chip.add(components.inductor(id="pickup", inductance=3 * u.nH))
    chip.series(id="shunt", start=second, elements=(pickup,), end=chip.ground)
    to_first = chip.expose_pin(id="drive", at=first)
    pickup_branch = chip.expose_inductive_branch(id="pickup", branch=pickup.inductive_branch("self"))
    loop_branch = chip.expose_inductive_branch(id="loop", branch=qubit.inductive_branch("loop"))

    resistor = plan.add(components.resistor(id="attenuator", resistance=15 * u.ohm))
    capacitor = plan.add(components.capacitor(id="coupler", capacitance=9 * u.fF))
    plan.series(id="drive", start=signal, elements=(resistor, capacitor), end=to_first)
    for name, branch, coefficient in (
        ("to pickup", pickup_branch, 0.4), ("to loop", loop_branch, -0.3),
    ):
        plan.couple_inductive(
            id=name, inductor_a=line.inductive_branch("self"), inductor_b=branch,
            coupling_coefficient=coefficient * u.dimensionless,
        )
    add_port(plan, signal)
    add_port(plan, pump, impedance=30)
    return plan, island


def coupled_line():
    """Two coupled conductors, one grounded at its tail, whose sections follow from the length.

    Returns the Plan and the parameter for the length.
    """
    length = ParameterDefinitions(id="line").parameter(
        id="length", baseline=2 * u.mm, spec=ParameterSpec(unit=u.mm)
    )
    plan = CircuitPlan(id="coupled line")
    line = plan.add(components.transmission_line(
        id="line", length=length,
        rlgc=RLGC(
            conductors=("wide", "narrow"), reference_conductor="shield",
            resistance_per_length=np.zeros((2, 2)) * u.ohm / u.m,
            inductance_per_length=[[420, 60], [60, 395]] * u.nH / u.m,
            conductance_per_length=np.zeros((2, 2)) * u.S / u.m,
            capacitance_per_length=[[175, -22], [-22, 160]] * u.pF / u.m,
        ),
        discretization=ElectricalResolution(max_frequency=10 * u.GHz, sections_per_wavelength=40),
    ))
    for name, end, conductor in (("in", "head", "wide"), ("out", "tail", "wide"), ("side", "head", "narrow")):
        bus = plan.bus(id=name)
        plan.link(id=f"to {name}", endpoints=(bus, line.pin(end, conductor=conductor)))
        add_port(plan, bus)
    plan.ground_pins(pins=(line.pin("tail", conductor="narrow"),))
    return plan, length


def ladder(plan_id="ladder"):
    """A capacitor to ground at one Port, for tests that need no particular circuit."""
    plan = CircuitPlan(id=plan_id)
    bus = plan.bus(id="a")
    capacitor = plan.add(components.capacitor(id="c", capacitance=100 * u.fF))
    plan.series(id="shunt", start=bus, elements=(capacitor,), end=plan.ground)
    add_port(plan, bus)
    return plan, bus


def add_inductor(plan, name, *, start, end):
    inductor = plan.add(components.inductor(id=name, inductance=2 * u.nH))
    plan.series(id=f"{name} wire", start=start, elements=(inductor,), end=end)
    return inductor.inductive_branch("self")


class WrittenPackages(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "package.json"

    def run_of(self, plan, **options):
        run = CircuitRun(plan=plan, **(options or {"storage": "memory"}))
        self.addCleanup(run.close)
        return run

    def written(self, plan, **options):
        """Write a Plan and return the package with the document in its file."""
        run = self.run_of(plan)
        package = run.write_input_package(self.path, run.original, SPEC, **options)
        return package, json.loads(self.path.read_text("utf-8"))

    def assertRefused(self, error, plan, *words, view=None, spec=SPEC, **options):
        """Check that a request is refused with these words in the message, and leaves no file."""
        run = self.run_of(plan)
        with self.assertRaises(error) as caught:
            run.write_input_package(self.path, view(run) if view else run.original, spec, **options)
        text = "\n".join([str(caught.exception), *getattr(caught.exception, "__notes__", ())])
        for word in words:
            self.assertIn(word, text)
        self.assertEqual(list(self.folder.iterdir()), [])
        return caught.exception

    # ---- The same circuit

    def test_a_package_solves_like_the_run_that_wrote_it(self):
        squid, island = pumped_squid()
        line, length = coupled_line()
        tutorial, capacitance = _chapter_one_plan()
        for plan, point in (
            (squid, {island: 95 * u.fF}), (line, {length: 5 * u.mm}), (tutorial, {capacitance: 140 * u.fF}),
        ):
            with self.subTest(plan.id):
                run = self.run_of(plan)
                parameters = ParameterSet(point)
                path = self.folder / f"{plan.id}.json"
                package = run.write_input_package(path, run.original, SPEC, parameters=parameters)
                here = run.solve(run.original, SPEC, parameters=parameters).s.view.matrix.magnitude
                result = check_input_package(path, expected_input_id=package.input_id).solve()
                there = np.array(result["s_real"]) + 1j * np.array(result["s_imag"])
                self.assertLessEqual(np.abs(here - there).max(), LARGEST_DIFFERENCE)

                # A loaded package is written again as the same package.
                loaded, request = package.load()
                again = self.run_of(loaded)
                copy = again.write_input_package(self.folder / f"{plan.id} again.json", again.original, request)
                self.assertEqual(copy.input_id, package.input_id)

    def test_a_package_of_any_kind_is_written_again_as_the_same_package(self):
        for document in (*map(case, (UNEQUAL, BRIDGE, LINE)), every_kind()):
            with self.subTest(document["name"]):
                package = checked(document)
                plan, request = package.load()
                run = self.run_of(plan)
                copy = run.write_input_package(self.folder / document["name"], run.original, request)
                self.assertEqual(copy.input_id, package.input_id)

    def test_parameters_choose_the_point(self):
        plan, length = coupled_line()
        _, baseline = self.written(plan)
        self.path.unlink()
        _, longer = self.written(plan, parameters=ParameterSet({length: 5 * u.mm}))
        lines = [document["elements"][0] for document in (baseline, longer)]
        np.testing.assert_allclose([line["length_meter"] for line in lines], [0.002, 0.005])
        # The line leaves its number of sections open, so each length gets its own.
        self.assertEqual([line["sections"] for line in lines], [7, 17])

    # ---- Names, order and signs

    def test_names_keep_the_hierarchy_and_the_order_of_the_author(self):
        _, document = self.written(pumped_squid()[0])
        self.assertEqual(document["name"], "pumped SQUID")
        # Outer buses come before inner ones, and last come the nets that have no bus.
        self.assertEqual(document["nodes"], [
            "signal", "pump", "chip.first", "chip.qubit.terminal_2",
            "chip.qubit.squid.loop.terminal_2", "attenuator.terminal_2",
        ])
        self.assertEqual([element["id"] for element in document["elements"]], [
            "chip.qubit.capacitor.terminal_1_to_reference", "chip.qubit.capacitor.terminal_2_to_reference",
            "chip.qubit.capacitor.terminal_mutual", "chip.qubit.squid.junction_1", "chip.qubit.squid.loop",
            "chip.qubit.squid.junction_2", "chip.pickup", "line", "attenuator", "coupler",
        ])
        self.assertEqual([port["id"] for port in document["ports"]], ["port signal", "port pump"])

    def test_couplings_keep_their_sign_and_the_positive_ends(self):
        _, document = self.written(pumped_squid()[0])
        self.assertEqual(document["couplings"], [
            {"id": "to pickup", "inductors": ["line", "chip.pickup"], "coefficient": 0.4},
            {"id": "to loop", "inductors": ["line", "chip.qubit.squid.loop"], "coefficient": -0.3},
        ])
        nodes = {element["id"]: element["nodes"] for element in document["elements"]}
        self.assertEqual(nodes["line"], ["ground", "pump"])
        self.assertEqual(nodes["chip.pickup"], ["chip.qubit.terminal_2", "ground"])

    def test_a_coupling_of_zero_is_left_out(self):
        plan, bus = ladder()
        first, second = (add_inductor(plan, name, start=bus, end=plan.ground) for name in ("l1", "l2"))
        plan.couple_inductive(
            id="k", inductor_a=first, inductor_b=second, coupling_coefficient=0 * u.dimensionless
        )
        self.assertEqual(self.written(plan)[1]["couplings"], [])

    def test_a_loaded_package_keeps_every_name(self):
        """Ids that SCNSim makes for connections give way to the names of couplings."""
        plan, bus = ladder()
        first, second = (add_inductor(plan, name, start=bus, end=plan.ground) for name in ("l1", "l2"))
        plan.couple_inductive(
            id="element l1", inductor_a=first, inductor_b=second, coupling_coefficient=0.1 * u.dimensionless
        )
        package, document = self.written(plan)
        self.assertEqual(document["couplings"][0]["id"], "element l1")
        run = self.run_of(package.load()[0])
        copy = run.write_input_package(self.folder / "again", run.original, SPEC)
        self.assertEqual(copy.input_id, package.input_id)

    # ---- What a package cannot hold

    def test_everything_the_format_cannot_hold_is_named_in_one_error(self):
        design = ParameterDefinitions(id="design")
        capacitance = design.parameter(id="c", baseline=1 * u.fF, spec=ParameterSpec(unit=u.fF))
        plan, bus = ladder()
        probed = plan.bus(id="ground")
        coupler = plan.add(components.capacitor(id="coupler", capacitance=capacitance))
        plan.series(id="probe", start=bus, elements=(coupler,), end=probed)
        junction = plan.add(components.josephson_junction(id="junction", josephson_inductance=9 * u.nH))
        plan.series(id="junction wire", start=probed, elements=(junction,), end=plan.ground)
        plan.couple_inductive(
            id="k", inductor_a=add_inductor(plan, "l", start=bus, end=plan.ground),
            inductor_b=junction.inductive_branch("self"), coupling_coefficient=0.1 * u.dimensionless,
        )
        add_port(plan, probed, role="nonloading_probe")
        error = self.assertRefused(
            SCNSimCapabilityError, plan,
            "ParameterSpace", "one package for each", "reduced view", "run.original", "trace 'reflection'",
            "Port 'port ground' is a nonloading_probe", "coupling 'k' includes the josephson_junction 'junction'",
            "bus 'ground' is not the ground",
            view=lambda run: run.original.reduce(ReductionPipeline().retain("a")),
            spec=TRACED,
            parameters=ParameterSpace.grid(axes={capacitance: [1, 2] * u.fF}),
        )
        self.assertEqual(len(error.evidence["reasons"]), 6)

    def test_each_reason_is_enough_to_refuse(self):
        self.assertRefused(
            SCNSimCapabilityError, ladder()[0], "trace 'reflection'",
            spec=TRACED,
        )
        self.assertRefused(
            SCNSimCapabilityError, ladder()[0], "reduced view",
            view=lambda run: run.original.reduce(ReductionPipeline().retain("a")),
        )
        squid, island = pumped_squid()
        self.assertRefused(
            SCNSimCapabilityError, squid, "ParameterSpace",
            parameters=ParameterSpace.grid(axes={island: [60, 70] * u.fF}),
        )
        probed, bus = ladder()
        other = probed.bus(id="b")
        add_inductor(probed, "l", start=bus, end=other)
        add_port(probed, other, role="nonloading_probe")
        self.assertRefused(SCNSimCapabilityError, probed, "Port 'port b' is a nonloading_probe")

    def test_the_rules_of_the_check_apply_before_a_file_exists(self):
        plan = CircuitPlan(id="series capacitor")
        left, right = plan.bus(id="left"), plan.bus(id="right")
        capacitor = plan.add(components.capacitor(id="c", capacitance=100 * u.fF))
        plan.series(id="s", start=left, elements=(capacitor,), end=right)
        add_port(plan, left)
        add_port(plan, right)
        error = self.assertRefused(InputPackageError, plan, "No file was written", "no_path_to_ground", "left, right")
        self.assertEqual([problem.code for problem in error.problems], ["no_path_to_ground"])

    def test_two_parts_with_one_name_are_refused(self):
        plan, bus = ladder()
        inner = plan.subsystem(id="s")
        for scope, name in ((plan, "s.l"), (inner, "l")):
            inductor = scope.add(components.inductor(id=name, inductance=1 * u.nH))
            node = bus if scope is plan else inner.bus(id="n")
            scope.series(id=f"{name} wire", start=node, elements=(inductor,), end=scope.ground)
        plan.link(id="joined", endpoints=(bus, inner.expose_pin(id="n", at=inner.buses["n"])))
        self.assertRefused(InputPackageError, plan, "duplicate_id: id 's.l' is used twice")

    # ---- The file

    def test_the_same_run_writes_the_same_bytes(self):
        plan, _ = pumped_squid()
        run = self.run_of(plan)
        files = [self.folder / name for name in ("first", "second")]
        for path in files:
            run.write_input_package(path, run.original, SPEC)
        self.assertEqual(files[0].read_bytes(), files[1].read_bytes())
        self.assertEqual(sorted(self.folder.iterdir()), files)

    def test_an_existing_file_is_never_changed(self):
        self.path.write_text("mine")
        run = self.run_of(ladder()[0])
        with self.assertRaises(FileExistsError):
            run.write_input_package(self.path, run.original, SPEC)
        self.assertEqual(self.path.read_text(), "mine")
        self.assertEqual(list(self.folder.iterdir()), [self.path])

    def test_a_missing_folder_is_named(self):
        run = self.run_of(ladder()[0])
        with self.assertRaisesRegex(FileNotFoundError, "folder .* does not exist.*missing'$"):
            run.write_input_package(self.folder / "missing" / "package.json", run.original, SPEC)

    def test_a_failure_while_writing_leaves_nothing(self):
        for step in ("fsync", "replace"):
            with self.subTest(step), mock.patch(f"os.{step}", side_effect=OSError("disk full")):
                self.assertRefused(OSError, ladder()[0], "disk full")

    def test_writing_records_nothing_in_a_workspace(self):
        workspace = self.folder / "workspace"
        run = self.run_of(ladder()[0], workspace=workspace)

        def state():
            return {path: path.read_bytes() for path in workspace.rglob("*") if path.is_file()}

        before = state()
        self.assertTrue(before)
        run.write_input_package(self.path, run.original, SPEC)
        self.assertEqual(state(), before)

    def test_writing_needs_no_jax(self):
        script = (
            "import sys; from tests.test_write_input_package import *\n"
            "run = CircuitRun(plan=ladder()[0], storage='memory')\n"
            "run.write_input_package(sys.argv[1], run.original, SPEC)\n"
            "print('jax' in sys.modules)"
        )
        answer = subprocess.run(
            [sys.executable, "-c", script, str(self.path)],
            capture_output=True, text=True, check=True, cwd=Path(__file__).resolve().parents[1],
        )
        self.assertEqual(answer.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
