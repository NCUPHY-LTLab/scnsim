"""Time a linear-modes sweep against a loop that rebuilds the Plan per point (Issue 68).

Circuit: the two LCs of tests/test_linear_modes.py coupled through a constant
capacitance_network; the first inductance takes N values from 6 nH to 11 nH.

Methods, each measured in a fresh Python process after imports, so every one
pays its own compilation:

- sweep: one CircuitRun, one ``evaluate(..., parameters=ParameterSpace)``.
- rebuild: for each value, a new Plan with that inductance as a literal, a new
  CircuitRun, one ``evaluate``, then ``close``.
- single calls: one CircuitRun, one ``evaluate(..., parameters=ParameterSet)``
  per value.

Each time includes Run creation and close. Only numbers are reported; no
threshold is applied.

Usage: python studies/68-linear-modes-sweep/timing.py [--counts 1 4 16 64]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

CHILD = r'''
import json, sys, time, tempfile
from pathlib import Path
import numpy as np
from scnsim import (CircuitPlan, CircuitRun, LinearModesSpec, ParameterDefinitions,
                    ParameterSet, ParameterSpace, ParameterSpec, components, units as u)

CA, CB, CM, LA, LB = 80.0e-15, 95.0e-15, 2.0e-15, 8.0e-9, 7.0e-9
method, storage, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
values = np.linspace(6.0e-9, 11.0e-9, count)


def plan(inductance_a):
    plan = CircuitPlan(id="coupled_lc")
    matrix = np.array([[CA + CM, -CM], [-CM, CB + CM]]) * u.F
    net = plan.add(components.capacitance_network(id="maxwell", terminals=("a", "b"), matrix=matrix))
    for terminal, inductance in (("a", inductance_a), ("b", LB * u.H)):
        bus = plan.bus(id="pad_" + terminal)
        plan.link(id="wire_" + terminal, endpoints=(bus, net.pin(terminal)))
        inductor = plan.add(components.inductor(id="l_" + terminal, inductance=inductance))
        plan.branch(id="l_" + terminal + "_branch", at=bus, elements=(inductor,), end=plan.ground)
    return plan


with tempfile.TemporaryDirectory() as directory:
    counter = iter(range(10**6))

    def open_run(circuit):
        extra = {"workspace": Path(directory) / str(next(counter))} if storage == "workspace" else {}
        return CircuitRun(plan=circuit, storage=storage, precision="float64", **extra)

    definitions = ParameterDefinitions(id="sweep_inputs")
    parameter = definitions.parameter(id="l_a", baseline=LA * u.H, spec=ParameterSpec(unit=u.H))
    start = time.perf_counter()
    if method == "sweep":
        run = open_run(plan(parameter))
        sweep = run.evaluate(run.original, LinearModesSpec(),
                             parameters=ParameterSpace.grid(axes={parameter: values * u.H}))
        assert all(point.succeeded for point in sweep.points) and len(sweep.points) == count
        run.close()
    elif method == "rebuild":
        for value in values:
            run = open_run(plan(value * u.H))
            run.evaluate(run.original, LinearModesSpec())
            run.close()
    elif method == "single":
        run = open_run(plan(parameter))
        for value in values:
            run.evaluate(run.original, LinearModesSpec(), parameters=ParameterSet({parameter: value * u.H}))
        run.close()
    else:
        raise ValueError(method)
    print(json.dumps({"seconds": time.perf_counter() - start}))
'''


def measure(method, storage, count):
    child = subprocess.run([sys.executable, "-c", CHILD, method, storage, str(count)],
                           capture_output=True, text=True, check=True)
    return json.loads(child.stdout.strip().splitlines()[-1])["seconds"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--storages", nargs="+", default=["memory", "workspace"])
    args = parser.parse_args()
    print("| Storage | Points | Sweep (s) | Rebuild Plan per point (s) | Single calls on one Run (s) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for storage in args.storages:
        for count in args.counts:
            row = [measure(method, storage, count) for method in ("sweep", "rebuild", "single")]
            print(f"| {storage} | {count} | " + " | ".join(f"{value:.2f}" for value in row) + " |",
                  flush=True)


if __name__ == "__main__":
    main()
