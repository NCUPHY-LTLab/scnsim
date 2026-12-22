---
title: "Circuit inputs and components"
lang: en
sidebar: testing
---


These tests begin with explicit input data and declarations. They check that SCNSim keeps conductor order and source identity, and that a small component network is assembled from the declared branches.

## What the RLGC/Q2D fixture contains

Ansys Q2D is a quasi-static two-dimensional cross-section extraction tool that can export the per-unit-length parameters of a distributed transmission line. This test uses a synthetic CSV only to exercise that file format and its conductor mapping; it does not read a CAD layout or run an electromagnetic solver. The 5 GHz field is extraction-frequency metadata, not a frequency-sweep result.

The CSV names two signal conductors, `trace_a` and `trace_b`, and maps them one-to-one, in order, to `readout` and `filter`. `ground` is the reference conductor and is implicit in the two signal rows and columns. The fields are resistance `R` (series conductor loss, Ω/m), inductance `L` (self and mutual magnetic storage, H/m), conductance `G` (shunt leakage, S/m), and capacitance `C` (nodal electric storage, F/m); together these per-length matrices are the RLGC parameters:

```text
R = [[0.18,  0.00], [ 0.00, 0.22]] ohm/m
L = [[420,   75 ], [ 75, 395 ]] nH/m
G = [[0,      0 ], [  0,   0  ]] S/m
C = [[175,  -22 ], [-22, 168 ]] pF/m
```

The negative off-diagonal entries of `C` encode coupling under the matrix convention; they are not negative physical capacitors. The fixture contains no line length, conductor width, gap, thickness, substrate, or dielectric stack, so it cannot determine a unique physical geometry. These values describe a loader contract, not extracted geometry or a fabricated cross-section.

![Synthetic Q2D CSV topology with two signal conductors and an implicit ground reference; the lines are schematic and have no CAD dimensions.](figures/rlgc-inputs.svg){#fig-rlgc-inputs}

{{< askr-image-view target="fig-rlgc-inputs" mode="inline" >}}

[Open the interactive Plotly diagram](figures/rlgc-inputs.html).

## How the input checks work

1. Construct an `RLGC` object, then check the ordered signal names, reference conductor, and all four matrices. Attempt to mutate returned arrays and assign attributes; the values must remain unchanged and attribute assignment must be rejected.
2. Load the synthetic CSV and check its content digest and one-to-one ordered mapping. Change the mapping or file contents and confirm that an incomplete mapping, changed header, or invalid text fails explicitly.
3. Supply invalid coefficients and duplicate conductor names. The tests reject a nonsymmetric resistance matrix, non-positive-definite inductance or capacitance matrices, positive off-diagonal conductance, and duplicate names with `SCNSimValidationError`. These are RLGC coefficient checks, not checks of a separately constructed admittance matrix. Source: [`test_rlgc.py`](test_rlgc.py).

## How catalog components are checked

The component fixture declares two symmetric SQUID components in parallel with ground. Each Josephson junction has 8 nH and 2 fF; the two loops have 4 nH and 9 nH, the mutual-coupling coefficient is 0.25, and the model includes a 50-ohm port.

1. Read each branch incidence from the declared component expansion and independently assemble the three-by-three stiffness matrix `K` using `M = k sqrt(La Lb)`.
2. Compare the assembled matrix with the compiled component stamp under the test's declared numerical condition bound.
3. Replace the mutual-inductance graph with three 1 nH inductors and pairwise coefficients 0.9, 0.9, and -0.9. Because the complete inductance matrix is not positive definite, the component declaration must raise `SCNSimError`.

These component-factory and branch-expansion tests do not run a nonlinear or harmonic-balance simulation. Source: [`test_component_models.py`](test_component_models.py).

## How input packages are checked

An [input package](../docs/guides/input-packages.qmd) is a circuit and its frequencies in one JSON file. Three published examples cover two Ports with different impedances, a three-Port bridge with a mutual inductance and Ports out of alphabetical order, and a lossless line.

1. Solve each example and compare every complex entry of S with an independent NumPy calculation that reads the same JSON and does not import SCNSim. The two lumped circuits must agree to 1e-10. The line, solved with 200 sections, must agree with the exact line to 1e-4.
2. Repeat the independent calculation with a deliberate mistake: swapped Ports, the opposite coupling sign, a wrong impedance, or the opposite phase convention. Each one must move S by more than 0.1, so the examples would reveal it.
3. Make one small change to a valid package for each problem code. `check_input_package` must refuse it with that problem alone, at the right path and with the right names.
4. Check hostile files: deep nesting, enormous numbers, unusual characters and very long names. Each refusal must be plain data that can be written as JSON, with at most 3,000 bytes for each problem.
5. Use names that look like code, paths, addresses and format strings, and watch every file, process, import and network event of Python while the package is checked and solved. No name may reach one of these events, no file may be written and no connection opened.

6. Calculate the `input_id` of the examples and compare it with fixed values on every platform. Changing any value, node, order or frequency must change it, and formatting the file differently must not.
7. Replace the file after the check. The content that was checked must still be the one that is solved. A file with another `input_id` than expected must be refused.
8. Write circuits with `run.write_input_package()`, solve the files, and compare every complex entry of S with `run.solve()` of the same Run. They must agree to 1e-10. The circuits are a floating symmetric SQUID in a subsystem, with couplings of both signs to a line inductor that starts at ground; two coupled conductors whose number of sections follows from the length; and the circuit of tutorial Chapter 1. Each one uses a parameter point other than the baseline. A file that is loaded and written again must keep its `input_id`.
9. Ask for everything that the format cannot hold. The refusal must name every reason, and a refused or interrupted write must leave no file behind.

Sources: [`test_input_package.py`](test_input_package.py) and [`test_write_input_package.py`](test_write_input_package.py).
