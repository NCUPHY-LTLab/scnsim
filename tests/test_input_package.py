"""Input packages: check a file, then solve exactly what was checked (Issue 75).

The three packages in ``examples/input_packages`` are solved by SCNSim and by the independent
calculation beside them, and the whole complex S matrix is compared. The two lumped cases
agree to 1e-10. The line is lumped into 200 sections and compared with the exact line, so its
bound of 1e-4 covers that approximation.

Every problem code is provoked by one small change to a valid package, and the error must list
exactly that problem: its path, its code and its ids, with nothing else beside it. Every check
goes through a file, as it does for a caller.
"""
from __future__ import annotations

import ast
from copy import copy, deepcopy
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
import importlib.util
from itertools import permutations, product
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest import mock

from jsonschema import Draft202012Validator
import numpy as np

import scnsim
from scnsim import (
    CircuitRun, InputPackage, InputPackageError, SCNSimExecutionError, SCNSimValidationError, check_input_package,
)
from scnsim.input_package.coupled_energy import stores_positive_energy
from scnsim.input_package.problems import CUT_MARK, SHOWN_IDS
from scnsim.input_package.solving import _result_document

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / "examples" / "input_packages"
SCHEMAS = Path(scnsim.__file__).parent / "_schemas"
UNEQUAL, BRIDGE, LINE = "two_port_unequal_impedance", "three_port_coupled_bridge", "lossless_line"
LARGEST_DIFFERENCE = {UNEQUAL: 1e-10, BRIDGE: 1e-10, LINE: 1e-4}
# The calculation of these ids belongs to version 1 of the format. Never update them to make a
# test pass: stored ids would no longer match.
INPUT_IDS = {
    UNEQUAL: "d6530360832381352cbe0d560ba384ff885ec4102f3ce1ac6f062fa8dc0d9044",
    BRIDGE: "abe8127193adddc3b8057d34bd6eea03d03de292a9477e89e5d89ff4ef607ab4",
    LINE: "6865c202a6a3a13cec29500095c48d571b3c742f7e59954a5b41c346696b185c",
}


def _reference_module():
    spec = importlib.util.spec_from_file_location("reference_solution", PACKAGES / "reference_solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference_scattering = _reference_module().reference_scattering


def case(name):
    return json.loads((PACKAGES / f"{name}.json").read_text(encoding="utf-8"))


def changed(document, change):
    """Return a copy of a document after ``change`` has altered it."""
    copy = deepcopy(document)
    change(copy)
    return copy


def checked(content, **options):
    """Check a document, JSON text or bytes through a file, which is gone afterwards."""
    if not isinstance(content, (str, bytes)):
        content = json.dumps(content)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "package.json"
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        return check_input_package(path, **options)


def refusal(content, **options):
    """Return the error that refuses a document, or None when it has no problem."""
    try:
        checked(content, **options)
    except InputPackageError as error:
        return error
    return None


def complex_matrix(result):
    return np.array(result["s_real"]) + 1j * np.array(result["s_imag"])


def text_with(field, number):
    """Return ``every_kind()`` as JSON, with the first value of a field spelled as given."""
    written, count = re.subn(
        rf'("{field}": \[*)[-+.\de]+', lambda found: found[1] + number, json.dumps(every_kind()), count=1)
    assert count == 1, field
    return written


def scattering(document):
    return complex_matrix(checked(document).solve())


def difference(first, second):
    return np.abs(first - second).max()


def matrix(size, diagonal, other=0):
    return [[diagonal if row == column else other for column in range(size)] for row in range(size)]


def every_kind():
    """Return one valid document that uses every kind of element, with two coupled inductors."""
    return {
        "format": "scnsim.circuit",
        "version": 1,
        "name": "every kind",
        "nodes": ["a", "b", "c"],
        "elements": [
            {"id": "r1", "kind": "resistor", "nodes": ["a", "b"], "resistance_ohm": 20},
            {"id": "c1", "kind": "capacitor", "nodes": ["b", "ground"], "capacitance_farad": 1e-13},
            {"id": "l1", "kind": "inductor", "nodes": ["ground", "a"], "inductance_henry": 1e-9},
            {"id": "l2", "kind": "inductor", "nodes": ["b", "ground"], "inductance_henry": 1e-9},
            {"id": "l3", "kind": "inductor", "nodes": ["c", "ground"], "inductance_henry": 1e-9},
            {"id": "j1", "kind": "josephson_junction", "nodes": ["b", "c"],
             "josephson_inductance_henry": 1e-8, "junction_capacitance_farad": 0},
            {"id": "t1", "kind": "transmission_line", "head_nodes": ["a", "b"], "tail_nodes": ["c", "ground"],
             "length_meter": 0.001, "sections": 3,
             "resistance_ohm_per_meter": matrix(2, 1, 0.1), "inductance_henry_per_meter": matrix(2, 4e-7, 1e-8),
             "conductance_siemens_per_meter": matrix(2, 0),
             "capacitance_farad_per_meter": matrix(2, 1.6e-10, -1e-11)},
            {"id": "n1", "kind": "capacitance_network", "nodes": ["a", "c"],
             "maxwell_capacitance_farad": matrix(2, 2e-13, -1e-13)},
        ],
        "couplings": [
            {"id": "k1", "inductors": ["l1", "l2"], "coefficient": 0.2},
            {"id": "k2", "inductors": ["l2", "l3"], "coefficient": 0.2},
        ],
        "ports": [
            {"id": "p1", "node": "a", "reference_impedance_ohm": 50},
            {"id": "p2", "node": "c", "reference_impedance_ohm": 50},
        ],
        "frequencies_hertz": [5e9, 4e9],
    }


def element(index, **fields):
    return lambda document: document["elements"][index].update(fields)


def without(*place):
    def change(document):
        for step in place[:-1]:
            document = document[step]
        del document[place[-1]]
    return change


def put(value, *place):
    def change(document):
        for step in place[:-1]:
            document = document[step]
        document[place[-1]] = value
    return change


def add(field, *entries):
    return lambda document: document[field].extend(entries)


# One change to ``every_kind()``: the code it causes, the path, the ids, and whether the JSON
# Schema refuses the document too. R, C, L, J, T and N below are places in the element list.
R, C, L, J, T, N = 0, 1, 2, 5, 6, 7
ONE_PROBLEM = [
    ("unknown_format", put("other", "format"), "/format", [], True),
    ("unknown_format", without("format"), "/format", [], True),
    ("unsupported_version", put(2, "version"), "/version", [], True),
    ("unsupported_version", put(True, "version"), "/version", [], True),
    ("unknown_field", put(1, "note/~"), "/note~1~0", [], True),
    ("unknown_field", element(R, resistance_kiloohm=1), "/elements/0/resistance_kiloohm", ["r1"], True),
    ("unknown_field", put(1, "couplings", 0, "note"), "/couplings/0/note", ["k1"], True),
    ("unknown_field", put(1, "ports", 1, "note"), "/ports/1/note", ["p2"], True),
    ("missing_field", without("couplings"), "/couplings", [], True),
    ("missing_field", without("elements", R, "resistance_ohm"), "/elements/0/resistance_ohm", ["r1"], True),
    ("missing_field", without("elements", T, "sections"), "/elements/6/sections", ["t1"], True),
    ("missing_field", without("elements", R, "id"), "/elements/0/id", [], True),
    ("missing_field", without("elements", R, "kind"), "/elements/0/kind", ["r1"], True),
    ("wrong_type", put({}, "frequencies_hertz"), "/frequencies_hertz", [], True),
    ("wrong_type", put("5e9", "frequencies_hertz", 1), "/frequencies_hertz/1", [], True),
    ("wrong_type", element(R, resistance_ohm=True), "/elements/0/resistance_ohm", ["r1"], True),
    ("wrong_type", element(R, resistance_ohm="20 ohm"), "/elements/0/resistance_ohm", ["r1"], True),
    ("wrong_type", element(R, id=7), "/elements/0/id", [], True),
    ("wrong_type", element(R, kind=[]), "/elements/0/kind", ["r1"], True),
    ("wrong_type", put(None, "elements", R, "nodes", 1), "/elements/0/nodes/1", ["r1"], True),
    ("wrong_type", put({}, "couplings", 0, "inductors", 1), "/couplings/0/inductors/1", ["k1"], True),
    ("wrong_type", put(None, "elements", T, "resistance_ohm_per_meter", 0, 1),
     "/elements/6/resistance_ohm_per_meter/0/1", ["t1"], True),
    ("wrong_type", put(5, "ports", 0), "/ports/0", [], True),
    ("unknown_kind", element(R, kind="memristor"), "/elements/0/kind", ["r1"], True),
    ("invalid_name", put("", "name"), "/name", [""], True),
    ("invalid_name", element(R, id="r/1"), "/elements/0/id", ["r/1"], True),
    ("invalid_name", put("p\n", "ports", 0, "id"), "/ports/0/id", ["p\n"], True),
    ("invalid_name", put("e\u0301", "name"), "/name", ["e\u0301"], False),
    ("reserved_name", lambda document: document["nodes"].insert(1, "ground"), "/nodes/1", ["ground"], True),
    ("duplicate_id", add("nodes", "b"), "/nodes/3", ["b"], True),
    ("duplicate_id", element(C, id="r1"), "/elements/1/id", ["r1"], False),
    ("duplicate_id", put("r1", "couplings", 1, "id"), "/couplings/1/id", ["r1"], False),
    ("duplicate_id", put("p1", "ports", 1, "id"), "/ports/1/id", ["p1"], False),
    ("invalid_value", element(R, resistance_ohm=0), "/elements/0/resistance_ohm", ["r1"], True),
    ("invalid_value", element(J, junction_capacitance_farad=-1e-15),
     "/elements/5/junction_capacitance_farad", ["j1"], True),
    ("invalid_value", element(T, sections=2.5), "/elements/6/sections", ["t1"], True),
    ("invalid_value", put(0, "frequencies_hertz", 0), "/frequencies_hertz/0", [], True),
    ("invalid_value", put(1, "couplings", 0, "coefficient"), "/couplings/0/coefficient", ["k1"], True),
    ("invalid_value", put(0, "couplings", 0, "coefficient"), "/couplings/0/coefficient", ["k1"], True),
    ("invalid_value", element(T, capacitance_farad_per_meter=matrix(2, 1.6e-10, 1e-11)),
     "/elements/6/capacitance_farad_per_meter", ["t1"], False),
    ("invalid_value", element(T, inductance_henry_per_meter=matrix(2, 4e-7, 5e-7)),
     "/elements/6/inductance_henry_per_meter", ["t1"], False),
    ("wrong_shape", put(["a", "b", "c"], "elements", R, "nodes"), "/elements/0/nodes", ["r1"], True),
    ("wrong_shape", put(["c"], "elements", T, "tail_nodes"), "/elements/6/tail_nodes", ["t1"], False),
    ("wrong_shape", put(["a"], "elements", N, "nodes"), "/elements/7/nodes", ["n1"], True),
    ("wrong_shape", put(["l1"], "couplings", 0, "inductors"), "/couplings/0/inductors", ["k1"], True),
    ("wrong_shape", element(N, maxwell_capacitance_farad=[[1e-13, 0], [0]]),
     "/elements/7/maxwell_capacitance_farad", ["n1"], False),
    ("not_symmetric", element(N, maxwell_capacitance_farad=[[2e-13, -1e-13], [0, 2e-13]]),
     "/elements/7/maxwell_capacitance_farad", ["n1"], False),
    # Each coupling alone is possible, but l1 and l3 cannot both follow l2 this closely.
    ("unphysical_couplings", lambda document: [k.update(coefficient=0.8) for k in document["couplings"]],
     "/couplings", ["k1", "k2"], False),
    ("unknown_node", put("B", "elements", R, "nodes", 1), "/elements/0/nodes/1", ["r1", "B"], False),
    ("unknown_node", put("x", "elements", T, "head_nodes", 0), "/elements/6/head_nodes/0", ["t1", "x"], False),
    ("unknown_node", put("x", "ports", 0, "node"), "/ports/0/node", ["p1", "x"], False),
    ("unknown_node", put("ground", "ports", 0, "node"), "/ports/0/node", ["p1", "ground"], True),
    ("unconnected_node", add("nodes", "d"), "/nodes/3", ["d"], False),
    ("shorted_element", put(["a", "a"], "elements", R, "nodes"), "/elements/0/nodes", ["r1", "a"], False),
    ("unknown_inductor", put("l9", "couplings", 0, "inductors", 0), "/couplings/0/inductors/0", ["k1", "l9"], False),
    ("unknown_inductor", put("j1", "couplings", 0, "inductors", 0), "/couplings/0/inductors/0", ["k1", "j1"], False),
    ("unknown_inductor", put("l1", "couplings", 0, "inductors", 1), "/couplings/0/inductors/1", ["k1", "l1"], True),
    ("duplicate_coupling", add("couplings", {"id": "k3", "inductors": ["l2", "l1"], "coefficient": 0.1}),
     "/couplings/2/inductors", ["k3", "k1", "l2", "l1"], False),
    ("no_ports", put([], "ports"), "/ports", [], True),
    ("shared_port_node", put("a", "ports", 1, "node"), "/ports/1/node", ["p1", "p2", "a"], False),
    ("no_frequencies", put([], "frequencies_hertz"), "/frequencies_hertz", [], True),
]


def series_capacitor():
    """Return two Ports joined by one capacitor: a circuit without ground."""
    return changed(case(UNEQUAL), lambda document: document.update(
        nodes=["b", "a"],
        elements=[{"id": "c1", "kind": "capacitor", "nodes": ["a", "b"], "capacitance_farad": 1e-13}],
    ))


def places(value, place=()):
    """Yield the place of every value inside a document."""
    if place:
        yield place
    entries = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    for step, entry in entries:
        yield from places(entry, (*place, step))


class SolvedCases(unittest.TestCase):
    """The published packages, and variations of them, against the independent calculation."""

    @classmethod
    def setUpClass(cls):
        cls.packages = {name: check_input_package(PACKAGES / f"{name}.json") for name in LARGEST_DIFFERENCE}
        cls.results = {name: package.solve() for name, package in cls.packages.items()}
        cls.solved = {name: complex_matrix(result) for name, result in cls.results.items()}

    def test_whole_matrix_agrees_with_the_independent_calculation(self):
        for name, bound in LARGEST_DIFFERENCE.items():
            with self.subTest(name):
                self.assertLessEqual(difference(self.solved[name], reference_scattering(case(name))), bound)

    def test_independent_calculation_uses_only_numpy(self):
        tree = ast.parse((PACKAGES / "reference_solution.py").read_text(encoding="utf-8"))
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        self.assertEqual(imported, {"json", "sys", "numpy"})
        self.assertFalse([node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)])

    def test_cases_reveal_likely_mistakes(self):
        """A solver that makes one of these mistakes would miss the agreed bound by far."""
        def reverse_ports(document):
            document["ports"].reverse()

        def in_radians(document):
            document["frequencies_hertz"] = [f / (2 * np.pi) for f in document["frequencies_hertz"]]

        mistakes = [
            ("ports swapped", UNEQUAL, reverse_ports),
            ("ports reversed", BRIDGE, reverse_ports),
            ("coupling sign", BRIDGE, put(-0.35, "couplings", 0, "coefficient")),
            ("coupling left out", BRIDGE, put([], "couplings")),
            ("impedance 20 ohm off", UNEQUAL, put(95, "ports", 1, "reference_impedance_ohm")),
            ("impedance 20 ohm off", BRIDGE, put(100, "ports", 2, "reference_impedance_ohm")),
            ("frequency in rad/s", UNEQUAL, in_radians),
        ]
        for mistake, name, change in mistakes:
            with self.subTest(mistake, case=name):
                wrong = reference_scattering(changed(case(name), change))
                self.assertGreater(difference(self.solved[name], wrong), 0.1)
        for name, solved in self.solved.items():
            with self.subTest("opposite phase convention", case=name):
                self.assertGreater(difference(solved, reference_scattering(case(name)).conj()), 1)

    def test_first_node_is_the_positive_end_even_when_it_is_ground(self):
        reversed_inductor = changed(case(BRIDGE), put(["ground", "c"], "elements", 3, "nodes"))
        solved = scattering(reversed_inductor)
        self.assertLessEqual(difference(solved, reference_scattering(reversed_inductor)), 1e-10)
        opposite_sign = changed(case(BRIDGE), put(-0.35, "couplings", 0, "coefficient"))
        self.assertLessEqual(difference(solved, reference_scattering(opposite_sign)), 1e-10)
        self.assertGreater(difference(solved, self.solved[BRIDGE]), 0.4)

    def test_line_end_on_ground_is_a_shorted_stub(self):
        stub = case(LINE)
        stub["nodes"].remove("right")
        stub["elements"][0]["tail_nodes"] = ["ground"]
        del stub["ports"][1]
        self.assertLessEqual(difference(scattering(stub), reference_scattering(stub)), 1e-4)

    def test_junction_and_capacitance_network_equal_their_plain_elements(self):
        def capacitor(name, first, second, value):
            return {"id": name, "kind": "capacitor", "nodes": [first, second], "capacitance_farad": value}

        plain = case(UNEQUAL)
        plain["elements"] += [capacitor("cj", "m", "b", 3e-14), capacitor("cm", "m", "b", 5e-14)]
        compact = case(UNEQUAL)
        compact["elements"] = [
            compact["elements"][0],
            {"id": "j1", "kind": "josephson_junction", "nodes": ["m", "b"],
             "josephson_inductance_henry": 2e-9, "junction_capacitance_farad": 3e-14},
            {"id": "n1", "kind": "capacitance_network", "nodes": ["b", "ground", "m"],
             "maxwell_capacitance_farad": [[1.5e-13, 0, -5e-14], [0, 1e-13, 0], [-5e-14, 0, 4.5e-13]]},
        ]
        self.assertLessEqual(difference(scattering(compact), reference_scattering(plain)), 1e-10)

    def test_result_document_explains_itself(self):
        validator = Draft202012Validator(json.loads((SCHEMAS / "scattering-v1.schema.json").read_text("utf-8")))
        for name, result in self.results.items():
            with self.subTest(name):
                self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
                validator.validate(result)
                document = case(name)
                self.assertEqual(result["name"], name)
                self.assertEqual(result["scnsim_version"], scnsim.__version__)
                self.assertEqual(result["source_input"], {"input_id": INPUT_IDS[name]})
                self.assertEqual(result["frequencies_hertz"], document["frequencies_hertz"])
                self.assertEqual(
                    [(port["id"], port["reference_impedance_ohm"]) for port in result["ports"]],
                    [(port["id"], port["reference_impedance_ohm"]) for port in document["ports"]],
                )

    def test_result_states_the_numbers_that_were_used(self):
        """2**53 + 1 has no float. A resistor of the impedance really used reflects nothing."""
        number = 2**53 + 1
        package = checked({
            "format": "scnsim.circuit", "version": 1, "name": "matched", "nodes": ["a"], "couplings": [],
            "elements": [{"id": "r", "kind": "resistor", "nodes": ["a", "ground"], "resistance_ohm": number}],
            "ports": [{"id": "p", "node": "a", "reference_impedance_ohm": number}],
            "frequencies_hertz": [number],
        })
        result = package.solve()
        self.assertLess(np.abs(complex_matrix(result)).max(), 1e-10)
        self.assertEqual(result["ports"][0]["reference_impedance_ohm"], 2**53)
        self.assertEqual(result["frequencies_hertz"], [2**53])

    def test_guide_handler_compares_every_count_with_a_limit(self):
        """The handler of the guide refuses a small file with a huge answer, and never solves it."""
        guide = (ROOT / "docs" / "guides" / "input-packages.qmd").read_text(encoding="utf-8")
        (handler,) = (block for block in re.findall(r"```python\n(.*?)```", guide, re.S) if "def solve_submitted" in block)
        names = {}
        exec(handler, names)
        solve_submitted, limits = names["solve_submitted"], names["LIMITS"]

        def many_values(document):
            document["nodes"] = [f"n{i}" for i in range(100)]
            document["elements"] = [
                {"id": f"r{i}", "kind": "resistor", "nodes": [f"n{i}", "ground"], "resistance_ohm": 50} for i in range(100)
            ]
            document["couplings"] = []
            document["ports"] = [
                {"id": f"p{i}", "node": f"n{i}", "reference_impedance_ohm": 50} for i in range(100)
            ]
            document["frequencies_hertz"] = [1e9 + i for i in range(20_000)]

        with TemporaryDirectory() as folder, mock.patch.object(InputPackage, "solve", return_value="solved") as solve:
            def submit(document):
                path = Path(folder) / "package.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                return solve_submitted(path, checked(document).input_id)

            with self.assertRaisesRegex(ValueError, "^ports is 100,"):
                submit(changed(every_kind(), many_values))
            size = asdict(checked(every_kind()).size)
            self.assertEqual(set(limits), set(size))
            for count, value in size.items():
                with mock.patch.dict(limits, {count: value - 1}), self.assertRaisesRegex(ValueError, f"^{count} is"):
                    submit(every_kind())
            solve.assert_not_called()
            self.assertEqual(submit(every_kind()), "solved")

    def test_an_editable_installation_leaves_the_git_index_alone(self):
        """``git status`` may write new file times into the index of the person's own checkout."""
        source = str(Path(scnsim.__file__).parent)
        script = (
            "import sys; from scnsim import check_input_package\n"
            "package = check_input_package(sys.argv[1]); package.load(); package.solve()"
        )
        with TemporaryDirectory() as folder:
            # A separate index file without any file times, so that Git finds all of them outdated.
            index = Path(folder) / "index"
            environment = {**os.environ, "GIT_INDEX_FILE": str(index)}
            if subprocess.run(["git", "-C", source, "read-tree", "HEAD"], env=environment, capture_output=True).returncode:
                self.skipTest("SCNSim is not installed inside a Git checkout, so it does not ask Git")
            outdated = index.read_bytes()
            subprocess.run([sys.executable, "-B", "-c", script, str(PACKAGES / f"{UNEQUAL}.json")],
                           env=environment, check=True, capture_output=True)
            self.assertEqual(index.read_bytes(), outdated)
            subprocess.run(["git", "-C", source, "status"], env=environment, check=True, capture_output=True)
            self.assertNotEqual(index.read_bytes(), outdated)  # an ordinary call would have written it

    def test_guide_shows_a_real_package_its_id_and_its_result(self):
        guide = (ROOT / "docs" / "guides" / "input-packages.qmd").read_text(encoding="utf-8")
        shown, shown_result, *_ = (json.loads(block) for block in re.findall(r"```json\n(.*?)```", guide, re.S))
        self.assertEqual(shown, {**case(UNEQUAL), "frequencies_hertz": case(UNEQUAL)["frequencies_hertz"][:1]})
        package = checked(shown)
        result = package.solve()
        for field in ("s_real", "s_imag"):
            result[field] = np.round(result[field], 6).tolist()
        self.assertEqual(shown_result, {**result, "scnsim_version": shown_result["scnsim_version"]})
        (hashed,) = re.findall(r"```text\n(.*?)\n```", guide, re.S)
        self.assertEqual(sha256(hashed.encode("utf-8")).hexdigest(), package.input_id)

    def test_loaded_plan_solves_alike_and_a_mismatched_answer_is_refused(self):
        document = case(UNEQUAL)
        plan, request = self.packages[UNEQUAL].load()
        run = CircuitRun(plan=plan, storage="memory")
        self.addCleanup(run.close)
        answer = run.solve(run.original, request).s.view
        self.assertEqual(_result_document(document, INPUT_IDS[UNEQUAL], answer), self.results[UNEQUAL])
        for change in (lambda other: other["ports"].reverse(), lambda other: other["frequencies_hertz"].reverse()):
            with self.assertRaises(SCNSimExecutionError):
                _result_document(changed(document, change), INPUT_IDS[UNEQUAL], answer)

    def test_only_the_checked_content_is_solved(self):
        """Neither the file nor anything the package gives away can change the answer."""
        with TemporaryDirectory() as folder:
            path = Path(folder) / "package.json"
            path.write_bytes((PACKAGES / f"{UNEQUAL}.json").read_bytes())
            package = check_input_package(path, expected_input_id=INPUT_IDS[UNEQUAL])
            path.write_bytes((PACKAGES / f"{BRIDGE}.json").read_bytes())
            self.assertEqual(package.solve(), self.results[UNEQUAL])
        plan, _ = package.load()
        plan.add_port(id="another", at=plan.bus(id="another"), role="terminated", reference_impedance=5 * scnsim.units.ohm)
        result = package.solve()
        result["ports"].reverse()
        result["frequencies_hertz"].clear()
        result["source_input"].clear()
        for name in ("input_id", "size", "_content", "note"):
            with self.assertRaises((AttributeError, TypeError)):
                setattr(package, name, None)
        with self.assertRaises(AttributeError):
            package.size.nodes = 0
        self.assertEqual(package.input_id, INPUT_IDS[UNEQUAL])
        self.assertEqual(copy(package).solve(), self.results[UNEQUAL])


class InputId(unittest.TestCase):
    """The id of a package: the same for the same content, on every computer and in every version."""

    def test_ids_of_the_published_packages(self):
        for name, input_id in INPUT_IDS.items():
            with self.subTest(name):
                self.assertEqual(check_input_package(PACKAGES / f"{name}.json").input_id, input_id)

    def test_documented_calculation_gives_the_same_id(self):
        """The rule of the guide, written again without SCNSim."""
        def rewritten(value, field=None):
            if isinstance(value, dict):
                fields = (f'"{name}":{rewritten(entry, name)}' for name, entry in sorted(value.items()))
                return "{" + ",".join(fields) + "}"
            if isinstance(value, list):
                return "[" + ",".join(map(rewritten, value)) + "]"
            if isinstance(value, str):
                return '"' + value.replace('"', '\\"') + '"'
            if field in ("version", "sections"):
                return str(value)
            return '"' + struct.pack(">d", 0.0 if value == 0 else value).hex() + '"'

        document = changed(every_kind(), put('節點 "\U0001f600" \u2028', "name"))
        for written in (document, *map(case, LARGEST_DIFFERENCE)):
            text = rewritten(written)
            self.assertEqual(checked(written).input_id, sha256(text.encode("utf-8")).hexdigest())

    def test_spelling_does_not_change_the_id(self):
        document = every_kind()
        input_id = checked(document).input_id
        compact = json.dumps(document, separators=(",", ":"))
        backwards = json.dumps(json.loads(compact, object_pairs_hook=lambda pairs: dict(reversed(pairs))), indent=4)
        escaped = compact.replace('"every kind"', '"\\u0065very\\u0020kind"')
        for text in (compact, backwards, backwards.replace("\n", "\r\n"), escaped):
            self.assertEqual(checked(text).input_id, input_id)
        for field, spellings in {
            '"resistance_ohm":20': ("20.0", "2e1", "2E+1", "200e-1", "20.000000000000000000001"),
            '"version":1': ("1.0", "10e-1"),
            '"sections":3': ("3.0", "0.3e1"),
            '"junction_capacitance_farad":0': ("0.0", "-0.0", "-0", "0e9"),
            '[5000000000.0,': ("5000000000", "5e9"),
        }.items():
            before = re.match(r'.*[:\[]', field).group()
            for spelling in spellings:
                with self.subTest(field, spelling=spelling):
                    text = compact.replace(field, before + spelling + ("," if field[-1] == "," else ""), 1)
                    self.assertNotEqual(text, compact)
                    self.assertEqual(checked(text).input_id, input_id)

    def test_spelling_does_not_decide_what_is_too_large(self):
        """The largest number written with an exponent is also accepted, and equal, as plain digits."""
        def with_resistance(number):
            return json.dumps(every_kind()).replace('"resistance_ohm": 20', f'"resistance_ohm": {number}')

        for number, digits in (("1.7976931348623158e308", "17976931348623158" + "0" * 292),
                               ("1.7976931348623157e308", str(int(sys.float_info.max)))):
            self.assertEqual(checked(with_resistance(number)).input_id, checked(with_resistance(digits)).input_id)
        for number in ("1.7976931348623159e308", "17976931348623159" + "0" * 292):
            self.assertEqual(refusal(with_resistance(number)).problems[0].code, "invalid_value")

    def test_every_change_of_a_number_changes_the_id(self):
        """Each number becomes the closest other number that is still valid at its place."""
        document = changed(every_kind(), element(T, conductance_siemens_per_meter=matrix(2, 1e-3, -1e-4)))
        ids = [checked(document).input_id]
        for place in places(document):
            value = document
            for step in place:
                value = value[step]
            if type(value) not in (int, float) or place == ("version",):
                continue
            *matrix_place, row, column = place
            in_matrix = isinstance(row, int) and isinstance(column, int)
            if in_matrix and row < column:
                continue  # changed together with its mirrored entry
            mirrored = (*matrix_place, column, row) if in_matrix else place
            closest = [value + 1] if column == "sections" else np.nextafter(value, [np.inf, -np.inf]).tolist()
            candidates = [changed(changed(document, put(other, *place)), put(other, *mirrored)) for other in closest]
            valid = [candidate for candidate in candidates if refusal(candidate) is None]
            self.assertTrue(valid, place)
            ids += [checked(candidate).input_id for candidate in valid]
        self.assertGreater(len(ids), 50)
        self.assertEqual(len(set(ids)), len(ids))

    def test_every_other_change_of_the_content_changes_the_id(self):
        document = every_kind()

        def reverse(field):
            return lambda other: other[field].reverse()

        def become_a_capacitor(other):
            other["elements"][R] = {"id": "r1", "kind": "capacitor", "nodes": ["a", "b"], "capacitance_farad": 20}

        def split_the_resistor(other):
            other["nodes"].append("d")
            other["elements"][R]["nodes"] = ["a", "d"]
            other["elements"].append({"id": "r3", "kind": "resistor", "nodes": ["d", "b"], "resistance_ohm": 20})

        changes = [
            *map(reverse, ("nodes", "elements", "couplings", "ports", "frequencies_hertz")),
            put("another name", "name"), become_a_capacitor, element(R, id="r2"), element(R, nodes=["b", "a"]),
            element(R, nodes=["a", "c"]), element(R, nodes=["a", "ground"]), split_the_resistor,
            put(["l2", "l1"], "couplings", 0, "inductors"), put("k3", "couplings", 0, "id"),
            put("b", "ports", 1, "node"), put("p3", "ports", 1, "id"), add("frequencies_hertz", 6e9),
            lambda other: other["couplings"].pop(), lambda other: other["ports"].pop(),
        ]
        ids = [checked(document).input_id, *(checked(changed(document, change)).input_id for change in changes)]
        self.assertEqual(len(set(ids)), len(changes) + 1)

    def test_sections_stay_exact_however_large(self):
        def id_for(sections):
            text = json.dumps(every_kind()).replace('"sections": 3', f'"sections": {sections}')
            package = checked(text)
            return package.input_id, package.size.line_sections

        self.assertEqual(id_for("1e23"), id_for("1" + "0" * 23))
        self.assertEqual(id_for("1e23")[1], 10**23)
        numbers = (2**53, 2**53 + 1, 10**23, 10**23 + 1, 10**300, 10**300 + 1)
        self.assertEqual(len({id_for(number) for number in numbers}), len(numbers))
        for number in ("9007199254740992.5", "2.99999999999999999999"):
            self.assertEqual(refusal(json.dumps(every_kind()).replace('"sections": 3', f'"sections": {number}'))
                             .problems[0].path, "/elements/6/sections")

    def test_another_content_than_expected_is_refused(self):
        expected, found = INPUT_IDS[UNEQUAL], INPUT_IDS[BRIDGE]
        self.assertEqual(checked(case(BRIDGE), expected_input_id=found).input_id, found)
        error = refusal(case(BRIDGE), expected_input_id=expected)
        ((problem,), count, size) = error.problems, error.problem_count, error.size
        self.assertEqual((problem.path, problem.code, problem.ids, count), ("", "input_id_mismatch", [], 1))
        self.assertIn(expected, problem.message)
        self.assertIn(found, problem.message)
        self.assertEqual(size, checked(case(BRIDGE)).size)
        self.assertLessEqual(len(json.dumps(error.to_dict()["problems"][0])), 3000)
        # The id says something about a document only when the document is in order.
        error = refusal(changed(case(BRIDGE), put([], "ports")), expected_input_id=expected)
        self.assertEqual([problem.code for problem in error.problems], ["no_ports"])

    def test_a_mistyped_expected_id_is_a_mistake_of_the_caller(self):
        good = INPUT_IDS[UNEQUAL]
        for expected, error in (
            ("", ValueError), (good[:-1], ValueError), (good.upper(), ValueError), (good + "\n", ValueError),
            ("sha256:" + good, ValueError), (good.encode(), TypeError), (0, TypeError),
        ):
            with self.subTest(expected), self.assertRaises(error) as caught:
                check_input_package(PACKAGES / f"{UNEQUAL}.json", expected_input_id=expected)
            self.assertNotIsInstance(caught.exception, InputPackageError)


class Checking(unittest.TestCase):
    """What a check finds, and what it does with a file that is not a circuit at all."""

    def assertProblems(self, document, *expected, **options):
        """Check a document; return its error when problems are expected, and its package when not."""
        if not expected:
            return checked(document, **options)
        error = refusal(document, **options)
        self.assertIsNotNone(error)
        self.assertEqual([(problem.code, problem.path, problem.ids) for problem in error.problems], list(expected))
        return error

    def test_valid_packages_and_their_size(self):
        size = self.assertProblems(every_kind()).size
        self.assertEqual((size.nodes, size.elements, size.couplings), (3, 8, 2))
        self.assertEqual((size.line_sections, size.max_line_conductors), (3, 2))
        self.assertEqual((size.ports, size.frequencies, size.s_values), (2, 2, 8))
        self.assertEqual(self.assertProblems(case(BRIDGE)).size.max_line_conductors, 0)
        checked(every_kind()).load()

    def test_a_package_comes_only_from_a_check(self):
        for arguments in ((), ("0" * 64, None, b"{}")):
            with self.assertRaises(TypeError):
                InputPackage(*arguments)

    def test_a_file_that_cannot_be_read_is_not_a_problem_of_its_content(self):
        with TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                check_input_package(Path(folder) / "missing.json")
            with self.assertRaises(OSError):
                check_input_package(folder)
        self.assertEqual(check_input_package(str(PACKAGES / f"{LINE}.json")).input_id, INPUT_IDS[LINE])

    def test_every_code_names_its_place(self):
        for code, change, path, ids, _ in ONE_PROBLEM:
            with self.subTest(code, path=path):
                self.assertProblems(changed(every_kind(), change), (code, path, ids))

    def test_node_without_a_path_to_ground(self):
        self.assertProblems(series_capacitor(), ("no_path_to_ground", "/nodes", ["b", "a"]))
        # The coupled inductor l1 is grounded, but a coupling fixes no node voltage.
        only_coupled = every_kind()
        only_coupled["nodes"] += ["x", "y"]
        only_coupled["elements"].append(
            {"id": "l4", "kind": "inductor", "nodes": ["y", "x"], "inductance_henry": 1e-9})
        only_coupled["couplings"].append({"id": "k3", "inductors": ["l4", "l1"], "coefficient": 0.1})
        self.assertProblems(only_coupled, ("no_path_to_ground", "/nodes", ["x", "y"]))

    def test_text_that_is_not_json(self):
        nested = json.dumps(every_kind()).replace('"every kind"', "[" * 200_000 + "]" * 200_000)
        for text in ("", "{", "{} {}", '{"version": NaN}', '{"version": -Infinity}', b'{"name": "\xff"}',
                     json.dumps(every_kind()).encode("utf-16"), "[" * 200_000, '{"a":' * 200_000, nested):
            with self.subTest(text[:20]):
                report = self.assertProblems(text, ("invalid_json", "", []))
                self.assertIsNone(report.size)
        for text in ("[]", "null", '"text"', "5"):
            self.assertProblems(text, ("wrong_type", "", []))

    def test_repeated_fields_are_refused_where_they_are(self):
        text = json.dumps(every_kind())
        report = self.assertProblems('{"name": "x", ' + text[1:], ("invalid_json", "/name", []))
        self.assertEqual(report.size.elements, 8)
        self.assertProblems(
            text.replace('"resistance_ohm": 20', '"resistance_ohm": 20, "resistance_ohm": 30'),
            ("invalid_json", "/elements/0/resistance_ohm", ["r1"]),
        )
        for field, path in (('"format": "scnsim.circuit"', "/format"), ('"version": 1', "/version")):
            self.assertIsNone(self.assertProblems(text.replace(field, f"{field}, {field}"),
                                                  ("invalid_json", path, [])).size)

    def test_a_repeated_field_hides_no_other_problem_and_invents_none(self):
        text = json.dumps(changed(every_kind(), element(C, capacitance_farad=0)))
        capacitance = ("invalid_value", "/elements/1/capacitance_farad", ["c1"])
        self.assertProblems('{"name": "x", ' + text[1:], ("invalid_json", "/name", []), capacitance)
        for field, path, ids in (
            ('"kind": "capacitor"', "/elements/1/kind", ["c1"]),
            ('"nodes": ["b", "ground"], "capacitance', "/elements/1/nodes", ["c1"]),
            ('"nodes": ["a", "b", "c"]', "/nodes", []),
        ):
            repeated = text.replace(field, field.partition(', "cap')[0] + ", " + field)
            with self.subTest(field):
                self.assertProblems(repeated, ("invalid_json", path, ids), *([] if "kind" in field else [capacitance]))
        # Either of the two ids may be meant, so the coupling to l1 is not a second problem.
        self.assertProblems(json.dumps(every_kind()).replace('"id": "l1"', '"id": "l1", "id": "x"'),
                            ("invalid_json", "/elements/2/id", []))

    def test_wrong_limit_is_a_mistake_of_the_caller(self):
        for limit, error in ((-1, ValueError), (True, TypeError), (2.0, TypeError)):
            with self.assertRaises(error):
                checked("{}", max_problems=limit)

    def test_numbers_of_any_length_get_a_report(self):
        text = json.dumps(every_kind())
        for field, path, ids in (
            ('"resistance_ohm": 20', "/elements/0/resistance_ohm", ["r1"]),
            ('"sections": 3', "/elements/6/sections", ["t1"]),
            ('"coefficient": 0.2', "/couplings/0/coefficient", ["k1"]),
        ):
            for number in ("1e999", "9" * 400, "9" * 5000, "-" + "9" * 100_000, "9" * 100_000 + ".5", "-1e999999999"):
                with self.subTest(field, number=number[:6]):
                    self.assertProblems(
                        text.replace(field, f"{field.split(':')[0]}: {number}", 1), ("invalid_value", path, ids))
        for number in ("9" * 400, "1e-400", "1.00000000000000001", "0.99999999999999999"):
            self.assertProblems(text_with("version", number), ("unsupported_version", "/version", []))

    def test_a_number_that_would_become_zero_is_refused_in_every_field(self):
        places = {
            "resistance_ohm": ("/elements/0/resistance_ohm", ["r1"]),
            "capacitance_farad": ("/elements/1/capacitance_farad", ["c1"]),
            "inductance_henry": ("/elements/2/inductance_henry", ["l1"]),
            "josephson_inductance_henry": ("/elements/5/josephson_inductance_henry", ["j1"]),
            "junction_capacitance_farad": ("/elements/5/junction_capacitance_farad", ["j1"]),
            "length_meter": ("/elements/6/length_meter", ["t1"]),
            "sections": ("/elements/6/sections", ["t1"]),
            "resistance_ohm_per_meter": ("/elements/6/resistance_ohm_per_meter/0/0", ["t1"]),
            "inductance_henry_per_meter": ("/elements/6/inductance_henry_per_meter/0/0", ["t1"]),
            "conductance_siemens_per_meter": ("/elements/6/conductance_siemens_per_meter/0/0", ["t1"]),
            "capacitance_farad_per_meter": ("/elements/6/capacitance_farad_per_meter/0/0", ["t1"]),
            "maxwell_capacitance_farad": ("/elements/7/maxwell_capacitance_farad/0/0", ["n1"]),
            "coefficient": ("/couplings/0/coefficient", ["k1"]),
            "reference_impedance_ohm": ("/ports/0/reference_impedance_ohm", ["p1"]),
            "frequencies_hertz": ("/frequencies_hertz/0", []),
        }
        numbers = {field for field in re.findall(r'"(\w+)": \[*[-\d]', json.dumps(every_kind()))}
        self.assertEqual(numbers, set(places) | {"version"})
        for field, (path, ids) in places.items():
            for number in ("1e-400", "-1e-400", "2.4e-324", "1e-999999999", "0." + "0" * 100_000 + "1"):
                with self.subTest(field, number=number[:10]):
                    report = self.assertProblems(text_with(field, number), ("invalid_value", path, ids))
                    self.assertIn("too small", report.problems[0].message)
        for field in ("junction_capacitance_farad", "conductance_siemens_per_meter"):
            for number in ("0", "0.0", "-0.0", "-0", "0e-999999999", "2.5e-324"):
                with self.subTest(field, number=number):
                    self.assertProblems(text_with(field, number))

    def test_several_problems_are_reported_together_in_document_order(self):
        document = every_kind()
        document["nodes"].append("a")
        document["elements"][R] = {"id": "r1", "kind": "resistor", "nodes": ["a", "z"], "ohm": 5}
        document["ports"][1]["reference_impedance_ohm"] = -50
        self.assertProblems(
            document,
            ("duplicate_id", "/nodes/3", ["a"]),
            ("unknown_field", "/elements/0/ohm", ["r1"]),
            ("missing_field", "/elements/0/resistance_ohm", ["r1"]),
            ("unknown_node", "/elements/0/nodes/1", ["r1", "z"]),
            ("invalid_value", "/ports/1/reference_impedance_ohm", ["p2"]),
        )

    def test_coupling_with_a_wrong_coefficient_still_counts_as_a_coupling(self):
        document = changed(every_kind(), put(0, "couplings", 0, "coefficient"))
        document["couplings"].append({"id": "k3", "inductors": ["l2", "l1"], "coefficient": 0.1})
        self.assertProblems(document, ("invalid_value", "/couplings/0/coefficient", ["k1"]),
                            ("duplicate_coupling", "/couplings/2/inductors", ["k3", "k1", "l2", "l1"]))

    def test_a_faulty_coupling_hides_no_impossible_group_of_others(self):
        """A group is only left out when the faulty coupling may lie between two of its inductors."""
        impossible = every_kind()
        impossible["elements"] += [
            {"id": f"x{i}", "kind": "inductor", "nodes": ["a", "ground"], "inductance_henry": 1e-9} for i in range(4)
        ]
        impossible["couplings"] = [
            {"id": f"k{i}{j}", "inductors": [f"x{i}", f"x{j}"], "coefficient": -0.6} for i, j in ((0, 1), (0, 2), (1, 2))
        ]
        group = ("unphysical_couplings", "/couplings", ["k01", "k02", "k12"])
        self.assertProblems(impossible, group)
        for inductors, coefficient, problem, certain in (
            (["l1", "l2"], "x", ("wrong_type", "/coefficient", ["k"]), True),
            (["l1", "x0"], 0, ("invalid_value", "/coefficient", ["k"]), True),
            (["l1", "l9"], 0.1, ("unknown_inductor", "/inductors/1", ["k", "l9"]), True),
            (["x1", "x0"], 0.1, ("duplicate_coupling", "/inductors", ["k", "k01", "x1", "x0"]), False),
            (["x0", "l9"], 0.1, ("unknown_inductor", "/inductors/1", ["k", "l9"]), False),
            (["l8", "l9"], 0.1, ("unknown_inductor", "/inductors/0", ["k", "l8"]), False),
            (["l1"], 0.1, ("wrong_shape", "/inductors", ["k"]), False),
        ):
            document = deepcopy(impossible)
            document["couplings"].append({"id": "k", "inductors": inductors, "coefficient": coefficient})
            code, field, ids = problem
            expected = [(code, "/couplings/3" + field, ids)]
            if inductors == ["l8", "l9"]:
                expected.append(("unknown_inductor", "/couplings/3/inductors/1", ["k", "l9"]))
            with self.subTest(inductors, coefficient=coefficient):
                self.assertProblems(document, *expected, *([group] if certain else []))
        # A group is judged as a whole: x0, x1 and x2 are impossible whatever follows from x3, but
        # their group cannot be read until the coupling of x1 and x3 is corrected.
        self.assertProblems(changed(impossible, add(
            "couplings", {"id": "k03", "inductors": ["x0", "x3"], "coefficient": 0.1},
            {"id": "k13", "inductors": ["x1", "x3"], "coefficient": "x"},
        )), ("wrong_type", "/couplings/4/coefficient", ["k13"]))
        impossible["couplings"].append(5)
        self.assertProblems(impossible, ("wrong_type", "/couplings/3", []))

    def test_each_line_matrix_is_judged_on_its_own(self):
        negative = matrix(2, -1)
        resistance = ("invalid_value", "/elements/6/resistance_ohm_per_meter", ["t1"])
        for change, problem in (
            (put([[1e-10]], "elements", T, "capacitance_farad_per_meter"),
             ("wrong_shape", "/elements/6/capacitance_farad_per_meter", ["t1"])),
            (put("x", "elements", T, "inductance_henry_per_meter", 0, 0),
             ("wrong_type", "/elements/6/inductance_henry_per_meter/0/0", ["t1"])),
            (without("elements", T, "conductance_siemens_per_meter"),
             ("missing_field", "/elements/6/conductance_siemens_per_meter", ["t1"])),
            (put(["c"], "elements", T, "tail_nodes"), ("wrong_shape", "/elements/6/tail_nodes", ["t1"])),
        ):
            document = changed(changed(every_kind(), change), element(T, resistance_ohm_per_meter=negative))
            with self.subTest(problem[0], path=problem[1]):
                self.assertProblems(document, problem, resistance)
        # One matrix is judged as a whole, so its -1 is not a finding until "x" is corrected.
        self.assertProblems(changed(every_kind(), element(T, resistance_ohm_per_meter=[[-1, 0], [0, "x"]])),
                            ("wrong_type", "/elements/6/resistance_ohm_per_meter/1/1", ["t1"]))

    def test_one_faulty_entry_hides_no_other_fault_of_a_matrix(self):
        place = "/elements/7/maxwell_capacitance_farad"
        entries = [[2e-13, None, -1e-14], [-1e-13, 2e-13, 0], [0, 0, 2e-13]]
        change = element(N, nodes=["a", "b", "c"], maxwell_capacitance_farad=entries)
        self.assertProblems(changed(every_kind(), change),
                            ("wrong_type", f"{place}/0/1", ["n1"]), ("not_symmetric", place, ["n1"]))
        self.assertProblems(changed(every_kind(), element(N, maxwell_capacitance_farad=[[2e-13, "x"], [0]])),
                            ("wrong_shape", place, ["n1"]), ("wrong_type", f"{place}/0/1", ["n1"]))

    def test_an_element_without_a_known_kind_still_needs_an_id(self):
        for fields, code in (({}, "missing_field"), ({"kind": "memristor"}, "unknown_kind"), ({"kind": 5}, "wrong_type")):
            document = changed(every_kind(), lambda document: document["elements"].append(fields))
            expected = [(code, "/elements/8/kind", []), ("missing_field", "/elements/8/id", [])]
            with self.subTest(code):
                self.assertProblems(document, *(reversed(expected) if code == "missing_field" else expected))

    def test_symmetry_is_judged_by_the_floats_that_are_used(self):
        """Both entries become the same float, whichever way they are written."""
        text = json.dumps(changed(every_kind(), element(N, maxwell_capacitance_farad=[[2, 7], [8, 2]])))
        for first, second in (("9007199254740993", "9007199254740992"), ("0.1", "0.10000000000000000001")):
            self.assertProblems(text.replace("[[2, 7], [8, 2]]", f"[[2, {first}], [{second}, 2]]"))

    def test_an_unreadable_list_hides_no_other_problem_and_invents_none(self):
        for field, change, path, ids in (
            ("nodes", element(R, resistance_ohm=0), "/elements/0/resistance_ohm", ["r1"]),
            ("elements", put(0, "couplings", 0, "coefficient"), "/couplings/0/coefficient", ["k1"]),
            ("couplings", put(0, "frequencies_hertz", 0), "/frequencies_hertz/0", []),
        ):
            document = changed(every_kind(), change)
            document[field] = None
            report = self.assertProblems(document, ("wrong_type", f"/{field}", []), ("invalid_value", path, ids))
            self.assertIsNone(report.size)

    def test_any_value_in_any_place_gets_a_report(self):
        strange = [None, True, -1, 0, 2.5, 10**400, "", "ground", "a", "\ud800", [], {}, [["a"]], {"id": []}, [None, 1]]
        document = every_kind()
        for place in list(places(document)):
            for value in strange:
                error = refusal(changed(document, put(value, *place)))
                if error is not None:
                    self.assertGreater(error.problem_count, 0)
                    self._assert_storable(error)

    def test_a_billion_line_sections_are_counted_and_not_allocated(self):
        for sections in (10**9, 10**300):
            report = self.assertProblems(changed(every_kind(), element(T, sections=sections)))
            self.assertEqual(report.size.line_sections, sections)

    def test_nasty_documents_take_time_in_proportion_to_their_length(self):
        """Work or memory that grew with the square of the length would take minutes or gigabytes."""
        def many_resistors(document):
            nodes = [f"n{i}" for i in range(20_000)]
            document["nodes"] += nodes
            document["elements"] += [
                {"id": f"e{i}", "kind": "resistor", "nodes": nodes[i:i + 2], "resistance_ohm": 1} for i in range(19_999)
            ]
            document["ports"] = [{"id": node, "node": node, "reference_impedance_ohm": 1} for node in nodes]

        def coupled_chain(document):
            document["elements"] += [
                {"id": f"x{i}", "kind": "inductor", "nodes": ["a", "ground"], "inductance_henry": 1}
                for i in range(20_000)
            ]
            document["couplings"] = [
                {"id": f"k{i}", "inductors": [f"x{i}", f"x{i + 1}"], "coefficient": 0.4} for i in range(19_999)
            ]

        def many_bad_nodes_in_an_element_with_a_long_id(document):
            document["elements"][T].update(id="\u0301" * 200_000, head_nodes=["?"] * 200_000)

        documents = {
            "marks to sort in a name": put("a" + "\u0301\u0316" * 200_000, "name"),
            "marks to compose in a name": put("q" + "\u0301" * 400_000, "name"),
            "nodes and Ports in one chain": many_resistors,
            "coupled inductors in one chain": coupled_chain,
            "problems with a long name each": many_bad_nodes_in_an_element_with_a_long_id,
            "frequencies": put([1e9] * 200_000, "frequencies_hertz"),
            "objects": put([{}] * 200_000, "elements"),
        }
        for label, change in documents.items():
            text = json.dumps(changed(every_kind(), change), ensure_ascii=False).encode("utf-8")
            start = time.perf_counter()
            refusal(text)
            with self.subTest(label):
                self.assertLess(time.perf_counter() - start, 10)

    def test_checking_needs_no_jax(self):
        script = (
            "import sys; from scnsim import check_input_package\n"
            "check_input_package(sys.argv[1])\n"
            "print('jax' in sys.modules)"
        )
        answer = subprocess.run(
            [sys.executable, "-c", script, str(PACKAGES / f"{BRIDGE}.json")],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(answer.stdout.strip(), "False")

    def test_schema_agrees_with_the_check(self):
        schema = json.loads((SCHEMAS / "circuit-v1.schema.json").read_text("utf-8"))
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        for document in (*map(case, LARGEST_DIFFERENCE), every_kind(), series_capacitor()):
            validator.validate(document)
        for code, change, path, _, refused in ONE_PROBLEM:
            with self.subTest(code, path=path):
                self.assertEqual(validator.is_valid(changed(every_kind(), change)), not refused)

    # ---- Names and limits of the report

    def test_names_are_only_labels(self):
        """Names written as code, paths, addresses or format strings never leave the document."""
        script = """
import json, os, sys
marker, folder, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
reached, written, connected = [], [], []
WRITING = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

def watch(event, arguments):
    if marker in event or marker in repr(arguments):
        reached.append(event)
    if event.startswith("socket."):
        connected.append(event)
    if event == "open":
        path, mode, flags = arguments
        # The null device keeps nothing, and a number is a pipe or file that is already open.
        writes = set(mode) & set("wax+") if isinstance(mode, str) else (flags or 0) & WRITING
        if writes and path != os.devnull and not isinstance(path, int):
            written.append(str(path))

from scnsim import InputPackageError, check_input_package
sys.addaudithook(watch)
outcomes = []
for number in range(count):
    try:
        package = check_input_package(os.path.join(folder, f"{number}.json"))
    except InputPackageError as error:
        json.dumps(error.to_dict())
        outcomes.append(False)
    else:
        package.load()
        json.dumps(package.solve())
        outcomes.append(True)
seen = [list(events) for events in (reached, written, connected)]
try:  # the watcher itself must notice a name that is used as a file
    open(os.path.join(marker, "missing", "file"), "w")
except OSError:
    pass
print(json.dumps([outcomes, *seen, len(reached), len(written)]))
"""
        marker = "mk7q"
        labels = [
            f"__import__('os').system('{marker}')", f"{{0.__class__}}%s%n{marker}", f"$(touch {marker})",
            f"`{marker}`", f"..{marker}", f"~{marker}", f"{marker}.json", f"<img src=x onerror={marker}>",
            f"\u202e{marker}\u202c", f"'; DROP TABLE {marker}; --", f"{marker}\u2028", f"-{marker}",
        ]
        addresses = [f"http://127.0.0.1:9/{marker}", f"../../{marker}", f"C:\\{marker}", f"/dev/{marker}"]

        def rename(document, names):
            """Use the names for the circuit and for every node, element, coupling and Port."""
            names = [f"{name}{copy}" for copy in ("", 2) for name in names]
            node_names = dict(zip(document["nodes"], names))
            ids = dict(zip([part["id"] for part in document["elements"] + document["couplings"]], names))
            document["name"] = names[0]
            document["nodes"] = list(node_names.values())
            for part in (*document["elements"], *document["couplings"]):
                part["id"] = ids[part["id"]]
                for field in ("nodes", "head_nodes", "tail_nodes"):
                    if field in part:
                        part[field] = [node_names.get(node, node) for node in part[field]]
                if "inductors" in part:
                    part["inductors"] = [ids[name] for name in part["inductors"]]
            for port, name in zip(document["ports"], names):
                port.update(id=name, node=node_names[port["node"]])
            document["frequencies_hertz"] = [5e9]

        legal = [changed(every_kind(), lambda document, shift=shift: rename(document, labels[shift:] + labels[:shift]))
                 for shift in (0, 6)]
        refused = [changed(every_kind(), change) for name in (*labels, *addresses) for change in (
            put(name, "elements", R, "kind"), put(1, name), put(name, "elements", R, "nodes", 0),
            put(name, "format"), put(name, "ports", 0, "node"))]
        refused += [changed(every_kind(), put(name, "name")) for name in addresses]
        with TemporaryDirectory() as folder:
            for number, document in enumerate(legal + refused):
                (Path(folder) / f"{number}.json").write_text(json.dumps(document), encoding="utf-8")
            answer = subprocess.run(
                [sys.executable, "-B", "-c", script, marker, folder, str(number + 1)],
                capture_output=True, text=True, check=True,
            )
        outcomes, reached, written, connected, *control = json.loads(answer.stdout.splitlines()[-1])
        self.assertEqual(outcomes, [True] * len(legal) + [False] * len(refused))
        self.assertEqual((reached, written, connected), ([], [], []))
        self.assertEqual(control, [1, 1])

    def _assert_storable(self, error):
        """A refusal is plain data: text everywhere, encodable, bounded, and the same after a round trip."""
        data = error.to_dict()
        self.assertEqual(json.loads(json.dumps(data, ensure_ascii=False).encode("utf-8")), data)
        self.assertEqual(json.loads(json.dumps(data)), data)
        for problem, plain in zip(error.problems, data["problems"], strict=True):
            self.assertTrue(all(type(text) is str for text in (problem.path, problem.code, problem.message)))
            self.assertIs(type(problem.ids), list)
            self.assertTrue(all(type(name) is str for name in problem.ids))
            self.assertLessEqual(len(json.dumps(plain)), 3000)

    def test_problems_beyond_the_limit_are_counted_but_not_listed(self):
        document = changed(every_kind(), put([None] * 250, "frequencies_hertz"))
        for options, listed in (({}, 20), ({"max_problems": 3}, 3), ({"max_problems": 0}, 0)):
            error = refusal(document, **options)
            self.assertEqual((len(error.problems), error.problem_count), (listed, 250))
            self.assertEqual(error.to_dict()["problem_count"], 250)
            self.assertIn("250 problem(s)", str(error))
        self.assertEqual(error.size.frequencies, 250)

    def test_error_is_an_ordinary_validation_error(self):
        error = refusal(changed(every_kind(), put(0, "frequencies_hertz", 0)))
        self.assertIsInstance(error, SCNSimValidationError)
        self.assertEqual((error.kind, error.stage), ("input_package", "input_package"))
        self.assertIn("/frequencies_hertz/0", str(error))
        self.assertEqual(error.evidence["problem_count"], 1)
        self.assertEqual(error.evidence["problems"][0]["code"], "invalid_value")

    def test_error_text_names_what_the_first_problem_is_about(self):
        """A traceback shows no ``ids``, so the text adds those that the message leaves out."""
        self.assertIn("alone does not count (ids: 'b', 'a')", str(refusal(series_capacitor())))
        text = str(refusal(changed(every_kind(), put("B", "elements", R, "nodes", 1))))
        self.assertTrue(text.endswith("'r1' refers to node 'B', which is not listed"), text)

    def test_long_id_list_is_cut_and_its_length_stated(self):
        document = every_kind()
        names = [f"n{i}" for i in range(500)]
        document["nodes"] += names
        document["elements"] += [
            {"id": f"e{i}", "kind": "resistor", "nodes": names[i:i + 2], "resistance_ohm": 1} for i in range(499)
        ]
        report = self.assertProblems(document, ("no_path_to_ground", "/nodes", names[:SHOWN_IDS]))
        self.assertIn("500", report.problems[0].message)
        coupled = every_kind()
        coupled["elements"] += [
            {"id": f"x{i}", "kind": "inductor", "nodes": ["a", "ground"], "inductance_henry": 1e-9} for i in range(31)
        ]
        coupled["couplings"] = [
            {"id": f"k{i}", "inductors": [f"x{i}", f"x{i + 1}"], "coefficient": 0.9} for i in range(30)
        ]
        first_ids = [f"k{i}" for i in range(SHOWN_IDS)]
        report = self.assertProblems(coupled, ("unphysical_couplings", "/couplings", first_ids))
        self.assertIn("30", report.problems[0].message)

    def test_long_text_is_cut_with_a_mark_everywhere(self):
        long = "x" * 5000
        document = changed(every_kind(), put(long, "elements", R, "nodes", 1))
        document[long] = 1
        report = refusal(document)
        cut = report.problems[1].ids[1]
        self.assertRegex(cut, "^x{100,}" + re.escape(CUT_MARK) + "$")
        self.assertEqual(report.problems[0].path, "/" + cut)
        for problem in report.problems:
            self.assertIn(cut, problem.message)
        # A long name is legal; only its copy in a report is short.
        self.assertProblems(changed(every_kind(), put(long, "name")))

    def test_every_problem_stays_below_3000_bytes_with_the_worst_names(self):
        """Each code again, with every name made as long as escaped JSON can make it."""
        for tail in ("\U0001f600", "\u7bc0", "\u0000", "\ud800", '"', "\\", "/", "~", "x"):
            def lengthen(value):
                if isinstance(value, list):
                    return [lengthen(entry) for entry in value]
                if not isinstance(value, dict):
                    return value
                return {
                    key: entry + tail * 400 if isinstance(entry, str) and key in ("id", "name", "node")
                    else [name if name == "ground" else name + tail * 400 for name in entry]
                    if key in ("nodes", "head_nodes", "tail_nodes", "inductors")
                    and all(isinstance(name, str) for name in entry)
                    else lengthen(entry)
                    for key, entry in value.items()
                }

            seen = set()
            for code, change, *_ in ONE_PROBLEM:
                error = refusal(lengthen(changed(every_kind(), change)), max_problems=1000)
                if error is not None:  # an empty name became a legal one
                    self._assert_storable(error)
                    seen.update(problem.code for problem in error.problems)
            self.assertGreaterEqual(seen, {code for code, *_ in ONE_PROBLEM} - {"unphysical_couplings", "invalid_name"})

    def test_half_a_surrogate_pair_is_refused_and_shown_as_its_escape(self):
        report = self.assertProblems(
            changed(every_kind(), put("\ud800", "name")), ("invalid_name", "/name", ["\\ud800"]))
        self._assert_storable(report)
        report = self.assertProblems(changed(every_kind(), put(1, "\udfff")), ("unknown_field", "/\\udfff", []))
        self._assert_storable(report)

    def test_report_on_a_hostile_document_stays_small(self):
        """The largest report: every problem lists ten names of emoji, which take 12 bytes each."""
        emoji = [chr(0x1F600 + i) for i in range(64)]
        names = [emoji[i // 64] + emoji[i % 64] * 14 for i in range(4000)]
        document = every_kind()
        document["nodes"] += names
        document["elements"] += [
            {"id": f"e{i}", "kind": "resistor", "nodes": [names[i], names[i + 1]], "resistance_ohm": 1}
            for i in range(3999) if (i + 1) % 25
        ]
        longer = changed(document, lambda other: other.update({
            "nodes": [name * 900 for name in names], "F" * 1_000_000: 1}))
        for hostile in (document, longer):
            report = refusal(hostile)
            self.assertEqual(len(report.problems), 20)
            self.assertGreaterEqual(report.problem_count, 160)
            self._assert_storable(report)
            self.assertLess(len(json.dumps(report.to_dict())), 60_500)

    # ---- Loading

    def test_coupling_test_agrees_with_the_full_matrix(self):
        """Elimination in any order must reach the answer of a dense Cholesky factorisation."""
        random = np.random.default_rng(75)
        answers = []
        for size, partners in ((3, 2), (6, 3), (30, 3), (60, 20), (90, 40)):
            for _ in range(20):
                matrix = np.eye(size)
                chosen = np.triu(random.random((size, size)) < partners / size, 1)
                matrix[chosen] = random.uniform(-1, 1, chosen.sum()) * random.uniform(0.3, 1.2) / partners**0.5
                matrix = np.where(matrix == 0, matrix.T, matrix)
                couplings = [(f"l{i}", f"l{j}", matrix[i, j]) for i, j in zip(*np.nonzero(chosen))]
                expected = bool(np.linalg.eigvalsh(matrix)[0] > 0)
                self.assertEqual(stores_positive_energy(couplings), expected)
                answers.append(expected)
        self.assertTrue(20 < sum(answers) < 80)
        # Three inductors that oppose each other equally store exactly no energy at -1/2.
        self.assertFalse(stores_positive_energy([("a", "b", -0.5), ("b", "c", -0.5), ("a", "c", -0.5)]))

    def test_order_of_the_couplings_does_not_change_the_answer(self):
        """Nor does the order of the two names in one. Rounding must not make a difference."""
        pairs = (("a", "b"), ("a", "c"), ("b", "c"))
        possible = (-0.5000000000000007, -0.4999999999999991, -0.4999999999999987)
        impossible = (-0.500000000000001, -0.49999999999999983, -0.4999999999999992)
        for coefficients in (possible, impossible):
            answers = [
                stores_positive_energy(
                    (*(pair[::-1] if swapped else pair), coefficient)
                    for (pair, coefficient), swapped in zip(couplings, swaps))
                for couplings in permutations(list(zip(pairs, coefficients)))
                for swaps in product((False, True), repeat=3)
            ]
            self.assertEqual((len(answers), len(set(answers))), (48, 1))
        self.assertFalse(answers[0])

    def test_coupled_inductors_within_rounding_of_impossible_are_refused_in_any_order(self):
        def exact_determinant(ab, ac, bc):
            ab, ac, bc = map(Fraction, (ab, ac, bc))
            return 1 + 2 * ab * ac * bc - ab**2 - ac**2 - bc**2

        impossible = (-0.500000000000001, -0.49999999999999983, -0.4999999999999992)
        possible = tuple(coefficient + 5e-13 for coefficient in impossible)
        self.assertLess(exact_determinant(*impossible), 0)
        self.assertGreater(exact_determinant(*possible), 0)
        for coefficients, expected in ((impossible, False), (possible, True)):
            named = list(zip(("a", "a", "b"), ("b", "c", "c"), coefficients))
            for couplings in permutations(named):
                self.assertEqual(stores_positive_energy(couplings), expected)
        # Two inductors alone may have any coefficient between -1 and 1.
        self.assertProblems(changed(every_kind(), put(
            [{"id": "k1", "inductors": ["l1", "l2"], "coefficient": 1 - 2**-53}], "couplings")))

    def test_no_impossible_set_of_inductors_passes_by_rounding(self):
        """Compare sets whose smallest eigenvalue is almost 0 with exact arithmetic, in two orders."""
        def is_possible(matrix):
            rows = [[Fraction(value) for value in row] for row in matrix.tolist()]
            for pivot, row in enumerate(rows):
                if row[pivot] <= 0:
                    return False
                for other in rows[pivot + 1:]:
                    factor = other[pivot] / row[pivot]
                    other[:] = [value - factor * above for value, above in zip(other, row)]
            return True

        random = np.random.default_rng(76)
        impossible = 0
        answers = set()
        for few_partners in (16, 1):  # the second value sends most of the matrix to the dense part
            for _ in range(300):
                size = random.integers(3, 8)
                couplings = np.triu(random.uniform(-1, 1, (size, size)), 1)
                # The smallest eigenvalue becomes a few roundings below or above 0.
                couplings /= -np.linalg.eigvalsh(couplings + couplings.T)[0] * (1 + random.integers(-5, 15) * 2.0**-52)
                if np.abs(couplings).max() >= 1:
                    continue
                named = [(f"l{i}", f"l{j}", couplings[i, j]) for i, j in zip(*np.triu_indices(size, 1))]
                shuffled = [(named[k][1], named[k][0], named[k][2]) for k in random.permutation(len(named))]
                with mock.patch("scnsim.input_package.coupled_energy._FEW_PARTNERS", few_partners):
                    answer = stores_positive_energy(named)
                    self.assertEqual(stores_positive_energy(shuffled), answer)
                answers.add(answer)
                if not is_possible(np.eye(size) + couplings + couplings.T):
                    impossible += 1
                    self.assertFalse(answer)
        self.assertGreater(impossible, 100)
        self.assertEqual(answers, {True, False})

    def test_legal_names_never_collide_inside_the_plan(self):
        """A node, element and Port may share a name, also with ids that SCNSim makes itself."""
        document = every_kind()
        renamed = {"a": "element r", "b": "wire 1 r", "c": "節點 {0} \u200b", "ground": "ground"}
        document["nodes"] = [renamed[node] for node in document["nodes"]]
        for entry in document["elements"]:
            for field in ("nodes", "head_nodes", "tail_nodes"):
                if field in entry:
                    entry[field] = [renamed[node] for node in entry[field]]
        for entry, name in zip(document["elements"], (
            "r", "element r", "wire 1 r", "coupling r", "ground", "terminal_1", "net-0001", "1 r"
        )):
            entry["id"] = name
        document["couplings"] = [
            {"id": "wire 1 1 r", "inductors": ["wire 1 r", "coupling r"], "coefficient": 0.2},
            {"id": "coupling wire 1 r", "inductors": ["coupling r", "ground"], "coefficient": 0.2},
        ]
        document["ports"] = [
            {"id": "element r", "node": "element r", "reference_impedance_ohm": 50},
            {"id": "ground", "node": renamed["c"], "reference_impedance_ohm": 50},
        ]
        self.assertProblems(document)
        self.assertEqual(checked(document).solve()["ports"][1]["id"], "ground")


if __name__ == "__main__":
    unittest.main()
