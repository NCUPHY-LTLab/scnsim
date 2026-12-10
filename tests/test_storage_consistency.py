"""A Result says the same thing in Memory and in a Workspace (Issue 63).

Root-type Results expose the same evidence in both storages, without the
solver's working state at the root (``selected_state``), which a Workspace no
longer stores. A single-point call whose requested point fails raises the same
typed error in both storages. Every comparison is of exact bits and types.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scnsim import (CMAESSpec, CircuitRun, CostObjective, DiagonalRootSpec, DirectSolveSpec,
                    HybridizedPoleSpec, OperatorElementRootSpec, OperatorSpec, OptimizationSpec,
                    OptimizationVariable, ParameterSet, ReductionPipeline, ResidueNormalizedCouplingSpec,
                    ResponseElementSpec, RootSearchSpec, StaticCapacitanceElementSpec,
                    StaticCapacitanceSpec, TransferZeroSpec, components, units as u)
from scnsim.errors import SCNSimError
from tests.test_evidence_v4 import _coupled_plan, _database_census
from tests.test_workspace_readback import _primitive_plan

# A capacitance at which every requested family fails at the requested point.
HUGE = 1e308

ROOT_FAMILIES = ("diagonal_root", "operator_element_root", "hybridized_pole", "transfer_zero",
                 "residue_coupling")


def _fixture(family, capacitance=110.0):
    if family in ("operator_element_root", "hybridized_pole", "residue_coupling"):
        return _coupled_plan()
    return _primitive_plan(capacitance=capacitance)


def _floating_plan():
    """The resonator plus an isolated capacitor pair, whose eliminated block is singular."""
    plan, coordinate, parameter = _primitive_plan(plan_id="primitive_with_floating_pair")
    a, b = plan.bus(id="floating_a"), plan.bus(id="floating_b")
    floating = plan.add(components.capacitor(id="isolated_capacitor", capacitance=6.0*u.fF))
    plan.series(id="isolated_pair", start=a, elements=(floating,), end=b)
    return plan, coordinate, parameter


def _request(run, family, coordinate):
    """The view and Spec of one family on its fixture."""
    if family == "operator":
        return run.original.reduce(ReductionPipeline().retain(coordinate)), \
            OperatorSpec(frequencies=[5.5, 6.0]*u.GHz)
    if family == "response":
        return run.original.reduce(ReductionPipeline().retain(coordinate)), ResponseElementSpec(
            family="Z", input_coordinate=coordinate, output_coordinate=coordinate, frequency=6.0*u.GHz)
    if family == "static_matrix":
        return run.original.reduce(ReductionPipeline().retain(coordinate)), StaticCapacitanceSpec()
    if family == "static_element":
        return run.original.reduce(ReductionPipeline().retain(coordinate)), \
            StaticCapacitanceElementSpec(row=coordinate, column=coordinate)
    if family == "diagonal_root":
        return run.original.reduce(ReductionPipeline().retain(coordinate)), \
            DiagonalRootSpec(coordinate=coordinate, root_hint=6.0*u.GHz)
    if family == "searched_root":
        return run.original.reduce(ReductionPipeline().retain(coordinate)), DiagonalRootSpec(
            coordinate=coordinate, root_hint=6.0*u.GHz, search=RootSearchSpec(
                method="finite_seeds", tie="source_order", hint_frequency_factor=10, seeds=[6.0*u.GHz]))
    if family in ("transfer_zero", "transfer_zero_Y"):
        return run.original, TransferZeroSpec(anchor=6.0*u.GHz, family=family[-1] if family.endswith("Y") else "S",
                                              input_coordinate="signal_in", output_coordinate="signal_in")
    view = run.original.reduce(ReductionPipeline().retain(*coordinate))
    if family == "operator_element_root":
        return view, OperatorElementRootSpec(row=coordinate[0], column=coordinate[0], root_hint=6.2*u.GHz)
    if family == "hybridized_pole":
        return view, HybridizedPoleSpec(coordinates=coordinate, anchor=6.1*u.GHz)
    if family == "residue_coupling":
        return view, ResidueNormalizedCouplingSpec(
            branch_a=DiagonalRootSpec(coordinate=coordinate[0], root_hint=6.2*u.GHz),
            branch_b=DiagonalRootSpec(coordinate=coordinate[1], root_hint=6.2*u.GHz),
            frequency=5.5*u.GHz)
    raise ValueError(family)


def _open(plan, storage, directory):
    return CircuitRun(plan=plan, storage=storage, precision="float64",
                      **({"workspace": Path(directory)} if storage == "workspace" else {}))


def _exact(value):
    """A JSON form that keeps the type and the bits of every value."""
    if isinstance(value, u.Quantity):
        return {"Quantity": str(value.units), "magnitude": _exact(np.asarray(value.magnitude))}
    if isinstance(value, np.ndarray):
        return {"ndarray": value.dtype.str, "shape": list(value.shape), "bytes": value.tobytes().hex()}
    if isinstance(value, Mapping):
        return {"mapping": {str(key): _exact(child) for key, child in value.items()}}
    if isinstance(value, tuple):
        return {"tuple": [_exact(child) for child in value]}
    if isinstance(value, list):
        return {"list": [_exact(child) for child in value]}
    if isinstance(value, float):
        return {"float": struct.pack(">d", value).hex()}
    if isinstance(value, complex):
        return {"complex": [struct.pack(">d", value.real).hex(), struct.pack(">d", value.imag).hex()]}
    if isinstance(value, np.generic):
        return {"numpy": value.dtype.str, "bytes": value.tobytes().hex()}
    if value is None or isinstance(value, (bool, int, str)):
        return {type(value).__name__: value}
    raise TypeError("unexpected public evidence value " + type(value).__name__)


def _failure(error):
    return {"type": type(error).__module__ + "." + type(error).__qualname__, "kind": error.kind,
            "category": error.category, "stage": error.stage, "message": str(error),
            "evidence": _exact(error.evidence)}


def _keys(value):
    """Every mapping key reachable in a value."""
    if isinstance(value, Mapping):
        return set(map(str, value)).union(*(_keys(child) for child in value.values()))
    if isinstance(value, (tuple, list)):
        return set().union(*(_keys(child) for child in value))
    return set()


def _saved_evidence(directory, family):
    """The evidence of a saved single-point root, read from a reopened Workspace."""
    plan, coordinate, _ = _fixture(family)
    run = _open(plan, "workspace", directory)
    try:
        return _exact(run.resolve(*_request(run, family, coordinate)).evidence)
    finally:
        run.close()


class RootEvidenceTests(unittest.TestCase):
    def test_single_point_root_evidence_is_the_same_in_memory_and_a_workspace(self):
        with TemporaryDirectory() as root:
            expected = {}
            for family in ROOT_FAMILIES:
                with self.subTest(family=family):
                    directory = Path(root) / family
                    readings = {}
                    for storage in ("memory", "workspace"):
                        plan, coordinate, _ = _fixture(family)
                        run = _open(plan, storage, directory)
                        try:
                            result = run.evaluate(*_request(run, family, coordinate))
                            readings[storage] = _exact(result.evidence)
                        finally:
                            run.close()
                        self.assertEqual(readings[storage], _exact(result.evidence), "after close")
                        self.assertNotIn("selected_state", _keys(result.evidence))
                    self.assertEqual(readings["memory"], readings["workspace"])
                    self.assertIn("certificates", result.evidence)
                    if family == "hybridized_pole":
                        self.assertIsInstance(result.evidence["null_vector"], u.Quantity)
                    if family == "residue_coupling":
                        # One producer: a single point records the coupling's
                        # equation certificates, as a sweep point does.
                        self.assertIn("equation_certificates", result.evidence)
                        self.assertEqual([branch["role"] for branch in result.evidence["branches"]], ["a", "b"])
                    expected[family] = readings["memory"]
                    self.assertEqual(expected[family], _saved_evidence(directory, family), "reopened")
            child = subprocess.run(
                [sys.executable, "-c",
                 "import json,sys; from pathlib import Path; "
                 "from tests.test_storage_consistency import ROOT_FAMILIES, _saved_evidence; "
                 "print(json.dumps({f: _saved_evidence(Path(sys.argv[1]) / f, f) for f in ROOT_FAMILIES}))",
                 root], capture_output=True, text=True, cwd=Path(__file__).parents[1])
            self.assertEqual(child.returncode, 0, child.stderr)
            self.assertEqual(expected, json.loads(child.stdout), "fresh process")

    def test_a_searched_root_is_stored_and_read_like_any_root(self):
        # A Workspace stores the context of an explicit root search, whose
        # Hints are complex; on develop 41dc42e it raised at canonical_identity.
        with TemporaryDirectory() as directory:
            values = {}
            for storage in ("memory", "workspace"):
                plan, coordinate, _ = _primitive_plan()
                run = _open(plan, storage, directory)
                try:
                    result = run.evaluate(*_request(run, "searched_root", coordinate))
                    values[storage] = {"root": _exact(result.root), "evidence": _exact(result.evidence)}
                finally:
                    run.close()
            self.assertEqual(values["memory"], values["workspace"])
            self.assertIn("root_search", result.evidence)
            plan, coordinate, _ = _primitive_plan()
            run = _open(plan, "workspace", directory)
            try:
                saved = run.resolve(*_request(run, "searched_root", coordinate))
                self.assertEqual(values["workspace"], {"root": _exact(saved.root), "evidence": _exact(saved.evidence)})
            finally:
                run.close()

    def test_a_workspace_stores_no_solver_working_state(self):
        with TemporaryDirectory() as directory:
            plan, coordinate, capacitance = _coupled_plan()
            run = _open(plan, "workspace", directory)
            try:
                for family in ("operator_element_root", "hybridized_pole", "residue_coupling"):
                    run.evaluate(*_request(run, family, coordinate))
                with self.assertRaises(SCNSimError):
                    run.evaluate(*_request(run, "hybridized_pole", coordinate),
                                 parameters=ParameterSet({capacitance: HUGE*u.fF}))
            finally:
                run.close()
            bodies = _database_census(directory)["bodies"]
            self.assertTrue(any("certificates" in _keys(body) for body in bodies.values()))
            self.assertFalse([digest for digest, body in bodies.items() if "selected_state" in _keys(body)])


class SinglePointFailureTests(unittest.TestCase):
    def _raised(self, family, storage, directory, *, capacitance=110.0, point=HUGE, fixture=None):
        plan, coordinate, parameter = (fixture or (lambda: _fixture(family, capacitance)))()
        run = _open(plan, storage, directory)
        try:
            view, spec = _request(run, family, coordinate)
            parameters = {} if point is None else {"parameters": ParameterSet({parameter: point*u.fF})}
            with self.assertRaises(SCNSimError) as caught:
                run.evaluate(view, spec, **parameters)
        finally:
            run.close()
        return caught.exception

    def test_a_failed_requested_point_raises_the_same_error_in_both_storages(self):
        # A huge capacitance fails the response and every root; the operator
        # and static capacitance fail on a singular eliminated block.
        singular = dict(fixture=_floating_plan, point=None)
        families = {"operator": singular, "static_matrix": singular, "static_element": singular,
                    "response": {}, **{family: {} for family in ROOT_FAMILIES}}
        with TemporaryDirectory() as root:
            for family, options in families.items():
                with self.subTest(family=family):
                    errors = [self._raised(family, storage, Path(root) / family, **options)
                              for storage in ("memory", "workspace")]
                    self.assertEqual(_failure(errors[0]), _failure(errors[1]))
                    self.assertTrue(errors[0].evidence)
                    self.assertNotIn("selected_state", _keys(errors[0].evidence))

    def test_a_failed_root_baseline_raises_the_same_error_in_both_storages(self):
        # The diagonal root's eliminated block cannot be solved at the Plan
        # baseline; the admittance of this one-port has no transfer zero.
        cases = {"diagonal_root": dict(capacitance=HUGE, point=None),
                 "transfer_zero_Y": dict(point=None)}
        stages = {"diagonal_root": "eliminated_block", "transfer_zero_Y": "transfer_denominator"}
        with TemporaryDirectory() as root:
            for family, options in cases.items():
                with self.subTest(family=family):
                    errors = [self._raised(family, storage, Path(root) / family, **options)
                              for storage in ("memory", "workspace")]
                    self.assertEqual(_failure(errors[0]), _failure(errors[1]))
                    self.assertEqual(errors[0].stage, stages[family])
                    self.assertEqual(str(errors[0]), "root did not satisfy its existing local Newton/closure contract")

    def test_a_failed_direct_solve_has_one_certificate_form(self):
        # Only the last of four frequencies fails; the failure carries the
        # certificates of that frequency alone, as plain arrays, in both storages.
        errors = []
        with TemporaryDirectory() as directory:
            for storage in ("memory", "workspace"):
                plan, _, _ = _primitive_plan()
                run = _open(plan, storage, directory)
                try:
                    with self.assertRaises(SCNSimError) as caught:
                        run.solve(run.original, DirectSolveSpec(
                            frequencies=[5.5e9, 6.0e9, 6.5e9, 1.0e308]*u.Hz))
                finally:
                    run.close()
                errors.append(caught.exception)
        self.assertEqual(_failure(errors[0]), _failure(errors[1]))
        certificates = errors[0].evidence["certificates"]
        self.assertTrue(certificates)
        self.assertEqual({len(row) for row in certificates}, {10})

    def test_a_failed_optimization_trial_names_its_evidence_the_same_way(self):
        rows = {}
        with TemporaryDirectory() as directory:
            for storage in ("memory", "workspace"):
                plan, coordinate, capacitance = _primitive_plan()
                run = _open(plan, storage, directory)
                try:
                    view, root = _request(run, "diagonal_root", coordinate)
                    result = run.optimize(view, OptimizationSpec(
                        variables=(OptimizationVariable(parameter=capacitance, bounds=(80.0*u.fF, HUGE*u.fF)),),
                        objectives=(CostObjective(id="objective", quantity=root.frequency, target=6.2*u.GHz,
                                                  weight=1.0*u.dimensionless),),
                        optimizer=CMAESSpec(seed=7, population_size=4, max_evaluations=8)), progress=False)
                finally:
                    run.close()
                history = result.stages[0].history
                failures = [row.failure if storage == "memory" else row["failure"] for row in history
                            if (row.status if storage == "memory" else row["status"]) == "failure"]
                rows[storage] = failures
        self.assertTrue(rows["memory"])
        self.assertEqual(len(rows["memory"]), len(rows["workspace"]))
        for memory, workspace in zip(rows["memory"], rows["workspace"]):
            self.assertIn("evidence", workspace)
            self.assertNotIn("evidence_bytes", workspace)
            self.assertEqual(_exact(memory["evidence"]), _exact(workspace["evidence"]))


if __name__ == "__main__":
    unittest.main()
