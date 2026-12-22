"""Circuits as JSON documents: check, load and solve (Issue 75).

The three documents in ``examples/circuit_documents`` are solved by SCNSim and by the
independent calculation beside them, and the whole complex S matrix is compared. The two
lumped cases agree to 1e-10. The line is lumped into 200 sections and compared with the
exact line, so its bound of 1e-4 covers that approximation.

Every problem code is provoked by one small change to a valid document, and the report must
be exactly that problem: its path, its code and its ids, with nothing else beside it.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest

from jsonschema import Draft202012Validator
import numpy as np

import scnsim
from scnsim import CircuitRun, SCNSimExecutionError, SCNSimValidationError
from scnsim.circuit_document import check, load, solve
from scnsim.circuit_document.report import CUT_MARK, SHOWN_CHARACTERS, SHOWN_IDS
from scnsim.circuit_document.solving import _result_document

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "examples" / "circuit_documents"
SCHEMAS = Path(scnsim.__file__).parent / "_schemas"
UNEQUAL, BRIDGE, LINE = "two_port_unequal_impedance", "three_port_coupled_bridge", "lossless_line"
LARGEST_DIFFERENCE = {UNEQUAL: 1e-10, BRIDGE: 1e-10, LINE: 1e-4}


def _reference_module():
    spec = importlib.util.spec_from_file_location("reference_solution", DOCUMENTS / "reference_solution.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference_scattering = _reference_module().reference_scattering


def case(name):
    return json.loads((DOCUMENTS / f"{name}.json").read_text(encoding="utf-8"))


def changed(document, change):
    """Return a copy of a document after ``change`` has altered it."""
    copy = deepcopy(document)
    change(copy)
    return copy


def scattering(document):
    result = solve(json.dumps(document))
    return np.array(result["s_real"]) + 1j * np.array(result["s_imag"])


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
    """The published documents, and variations of them, against the independent calculation."""

    @classmethod
    def setUpClass(cls):
        cls.results = {name: solve((DOCUMENTS / f"{name}.json").read_bytes()) for name in LARGEST_DIFFERENCE}
        cls.solved = {
            name: np.array(result["s_real"]) + 1j * np.array(result["s_imag"])
            for name, result in cls.results.items()
        }

    def test_whole_matrix_agrees_with_the_independent_calculation(self):
        for name, bound in LARGEST_DIFFERENCE.items():
            with self.subTest(name):
                self.assertLessEqual(difference(self.solved[name], reference_scattering(case(name))), bound)

    def test_independent_calculation_uses_only_numpy(self):
        tree = ast.parse((DOCUMENTS / "reference_solution.py").read_text(encoding="utf-8"))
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
                self.assertEqual(result["frequencies_hertz"], document["frequencies_hertz"])
                self.assertEqual(
                    [(port["id"], port["reference_impedance_ohm"]) for port in result["ports"]],
                    [(port["id"], port["reference_impedance_ohm"]) for port in document["ports"]],
                )

    def test_guide_shows_the_real_document_and_result(self):
        guide = (ROOT / "docs" / "guides" / "circuit-documents.qmd").read_text(encoding="utf-8")
        shown, shown_result, *_ = (json.loads(block) for block in re.findall(r"```json\n(.*?)```", guide, re.S))
        first_frequency = case(UNEQUAL)["frequencies_hertz"][:1]
        self.assertEqual(shown, {**case(UNEQUAL), "frequencies_hertz": first_frequency})
        result = {**self.results[UNEQUAL], "frequencies_hertz": first_frequency}
        for field in ("s_real", "s_imag"):
            result[field] = np.round(result[field][:1], 6).tolist()
        self.assertEqual(shown_result, {**result, "scnsim_version": shown_result["scnsim_version"]})

    def test_loaded_plan_solves_alike_and_a_mismatched_answer_is_refused(self):
        document = case(UNEQUAL)
        plan, request = load(json.dumps(document))
        run = CircuitRun(plan=plan, storage="memory")
        self.addCleanup(run.close)
        answer = run.solve(run.original, request).s.view
        self.assertEqual(_result_document(document, answer), self.results[UNEQUAL])
        for change in (lambda other: other["ports"].reverse(), lambda other: other["frequencies_hertz"].reverse()):
            with self.assertRaises(SCNSimExecutionError):
                _result_document(changed(document, change), answer)


class Checking(unittest.TestCase):
    """What ``check`` finds, and what it does with text that is not a circuit at all."""

    def assertProblems(self, document, *expected, **options):
        text = document if isinstance(document, (str, bytes)) else json.dumps(document)
        report = check(text, **options)
        self.assertEqual([(problem.code, problem.path, problem.ids) for problem in report.problems], list(expected))
        self.assertEqual(report.valid, not expected)
        return report

    def test_valid_documents_and_their_size(self):
        size = self.assertProblems(every_kind()).size
        self.assertEqual((size.nodes, size.elements, size.line_sections), (3, 8, 3))
        self.assertEqual((size.ports, size.frequencies, size.s_values), (2, 2, 8))
        for name in LARGEST_DIFFERENCE:
            self.assertProblems(case(name))
        load(json.dumps(every_kind()))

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
        nested = json.dumps(every_kind()).replace('"every kind"', "[" * 100_000 + "]" * 100_000)
        for text in ("", "{", "{} {}", '{"version": NaN}', '{"version": -Infinity}', b'{"name": "\xff"}',
                     "[" * 100_000, '{"a":' * 100_000, nested):
            with self.subTest(text[:20]):
                report = self.assertProblems(text, ("invalid_json", "", []))
                self.assertIsNone(report.size)
        for text in ("[]", "null", '"text"', "5"):
            self.assertProblems(text, ("wrong_type", "", []))

    def test_repeated_fields_are_refused_where_they_are(self):
        text = json.dumps(every_kind())
        self.assertProblems('{"name": "x", ' + text[1:], ("invalid_json", "/name", []))
        self.assertProblems(
            text.replace('"resistance_ohm": 20', '"resistance_ohm": 20, "resistance_ohm": 30'),
            ("invalid_json", "/elements/0/resistance_ohm", ["r1"]),
        )

    def test_only_text_is_accepted(self):
        for value in (every_kind(), None, bytearray(b"{}")):
            with self.assertRaises(TypeError):
                check(value)
        for limit, error in ((-1, ValueError), (True, TypeError), (2.0, TypeError)):
            with self.assertRaises(error):
                check("{}", max_problems=limit)

    def test_numbers_too_large_for_a_float(self):
        text = json.dumps(every_kind())
        for number in ("1e999", "9" * 400, "-" + "9" * 100_000):
            self.assertProblems(
                text.replace('"resistance_ohm": 20', f'"resistance_ohm": {number}'),
                ("invalid_value", "/elements/0/resistance_ohm", ["r1"]),
            )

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
                report = check(json.dumps(changed(document, put(value, *place))))
                self.assertEqual(report.valid, not report.problems)
                self._assert_storable(report)

    def test_long_documents_take_little_time(self):
        """Work that grew with the square of the length would take minutes here."""
        long_name = "a" + "\u0301\u0316" * 200_000
        chain = every_kind()
        chain["nodes"] += [f"n{i}" for i in range(20_000)]
        chain["elements"] += [
            {"id": f"e{i}", "kind": "resistor", "nodes": [f"n{i}", f"n{i + 1}"], "resistance_ohm": 1}
            for i in range(19_999)
        ]
        documents = {
            "name": changed(every_kind(), put(long_name, "name")),
            "chain": chain,
            "frequencies": changed(every_kind(), put([1e9] * 200_000, "frequencies_hertz")),
        }
        for label, document in documents.items():
            text = json.dumps(document, ensure_ascii=False)
            start = time.perf_counter()
            check(text)
            with self.subTest(label):
                self.assertLess(time.perf_counter() - start, 10)

    def test_check_needs_no_jax(self):
        script = (
            "import sys; from scnsim.circuit_document import check\n"
            "text = open(sys.argv[1], encoding='utf-8').read()\n"
            "assert check(text).valid and not check('{}').valid\n"
            "print('jax' in sys.modules)"
        )
        answer = subprocess.run(
            [sys.executable, "-c", script, str(DOCUMENTS / f"{BRIDGE}.json")],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(answer.stdout.strip(), "False")

    def test_schema_agrees_with_check(self):
        schema = json.loads((SCHEMAS / "circuit-v1.schema.json").read_text("utf-8"))
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        for document in (*map(case, LARGEST_DIFFERENCE), every_kind(), series_capacitor()):
            validator.validate(document)
        for code, change, path, _, refused in ONE_PROBLEM:
            with self.subTest(code, path=path):
                self.assertEqual(validator.is_valid(changed(every_kind(), change)), not refused)

    def _assert_storable(self, report):
        """A report is plain data: text everywhere, encodable, and the same after a round trip."""
        data = report.to_dict()
        self.assertEqual(json.loads(json.dumps(data, ensure_ascii=False).encode("utf-8")), data)
        for problem in report.problems:
            self.assertTrue(all(type(text) is str for text in (problem.path, problem.code, problem.message)))
            self.assertIs(type(problem.ids), list)
            self.assertTrue(all(type(name) is str for name in problem.ids))

    # ---- Limits on the report

    def test_problems_beyond_the_limit_are_counted_but_not_listed(self):
        document = changed(every_kind(), put([None] * 250, "frequencies_hertz"))
        for options, listed in (({}, 100), ({"max_problems": 3}, 3), ({"max_problems": 0}, 0)):
            report = check(json.dumps(document), **options)
            self.assertEqual((len(report.problems), report.problem_count, report.valid), (listed, 250, False))
            self.assertEqual(report.to_dict()["problem_count"], 250)
        self.assertEqual(report.size.frequencies, 250)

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
        report = self.assertProblems(coupled, ("unphysical_couplings", "/couplings", [f"k{i}" for i in range(20)]))
        self.assertIn("30", report.problems[0].message)

    def test_long_text_is_cut_with_a_mark_everywhere(self):
        long = "x" * 5000
        document = changed(every_kind(), put(long, "elements", R, "nodes", 1))
        document[long] = 1
        report = check(json.dumps(document))
        cut = "x" * (SHOWN_CHARACTERS - len(CUT_MARK)) + CUT_MARK
        self.assertEqual(report.problems[0].path, "/" + cut)
        self.assertEqual(report.problems[1].ids, ["r1", cut])
        for problem in report.problems:
            self.assertIn(cut, problem.message)
            self.assertLess(len(problem.message), 2 * SHOWN_CHARACTERS + 200)
        longest_name = "y" * SHOWN_CHARACTERS
        self.assertProblems(changed(every_kind(), put(longest_name, "name")))
        self.assertProblems(changed(every_kind(), add("nodes", longest_name)),
                            ("unconnected_node", "/nodes/3", [longest_name]))

    def test_half_a_surrogate_pair_is_refused_and_shown_as_its_escape(self):
        report = self.assertProblems(
            changed(every_kind(), put("\ud800", "name")), ("invalid_name", "/name", ["\\ud800"]))
        self._assert_storable(report)
        report = self.assertProblems(changed(every_kind(), put(1, "\udfff")), ("unknown_field", "/\\udfff", []))
        self._assert_storable(report)

    def test_report_on_a_hostile_document_stays_small(self):
        """100 problems of 20 names of 200 characters, each 12 bytes in escaped JSON, is the most."""
        emoji = [chr(0x1F600 + i) for i in range(64)]
        names = [emoji[i // 64] + emoji[i % 64] * (SHOWN_CHARACTERS - 1) for i in range(4000)]
        document = every_kind()
        document["nodes"] += names
        document["elements"] += [
            {"id": f"e{i}", "kind": "resistor", "nodes": [names[i], names[i + 1]], "resistance_ohm": 1}
            for i in range(3999) if (i + 1) % 25
        ]
        largest = check(json.dumps(document))
        self.assertEqual((len(largest.problems), largest.problem_count), (100, 160))
        too_long = changed(document, lambda other: other.update({
            "nodes": [name * 9 for name in names], "F" * 1_000_000: 1}))
        for report in (largest, check(json.dumps(too_long))):
            self._assert_storable(report)
            self.assertLess(len(json.dumps(report.to_dict())), 5_000_000)
            self.assertLess(len(json.dumps(report.to_dict(), ensure_ascii=False).encode("utf-8")), 2_000_000)

    # ---- Loading

    def test_load_and_solve_carry_the_same_report(self):
        text = json.dumps(changed(every_kind(), put([None] * 250, "frequencies_hertz")))
        for refuse in (load, solve):
            with self.assertRaises(SCNSimValidationError) as caught:
                refuse(text)
            self.assertEqual(caught.exception.evidence["report"], check(text))
            self.assertIn("250 problem(s)", str(caught.exception))

    def test_legal_names_never_collide_inside_the_plan(self):
        """A node, element, coupling and Port may share names, also with ids SCNSim makes itself."""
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
        self.assertEqual(solve(json.dumps(document))["ports"][1]["id"], "ground")


if __name__ == "__main__":
    unittest.main()
