---
title: "Failure handling and diagnostics"
lang: en
sidebar: testing
---


These tests show three separate responsibilities: raise a native failure that SCNSim does not own while an equation failure stays evidence, return the certificate of every equation from a compiled program, and describe the solution that a linear solve actually returned. The routing and certificate cases solve one small banded system inside a compiled program; they do not solve a physical circuit.

![Identity-matrix diagnostic fixture: one right-hand side has a missing second component, producing componentwise residual 1 but aggregate residual 5 × 10⁻²¹.](figures/residual-metrics.svg){#fig-residual-metrics}

{{< askr-image-view target="fig-residual-metrics" mode="inline" >}}

[Open the interactive Plotly diagram](figures/residual-metrics.html).

## Native failure routing

A compiled program returns two kinds of failure beside its values. A failed equation is evidence: the analysis reports it as a typed failure from the status values, so the host must not raise it and must leave its certificate as it is. A failed check that SCNSim does not own means that an internal invariant broke, so the host must raise it with its original message and cause.

The routing cases run compiled programs on the banded four-node system of the next section. A singular matrix makes an equation fail, and a check written with JAX's `checkify.check` stands for one that SCNSim does not own. The equation belongs to a response and fails with status 7.

1. Let the equation fail in one program, in some lanes of a batched program, and inside a sequentially mapped Newton body. Nothing is raised, every array of the returned evidence is unchanged bit for bit, and the certificate row still names the response and holds status 7 in exactly the lanes that failed.
2. Let the foreign check fail alone, in one lane, in another lane than an equation failure, and inside a sequentially mapped body. It is raised first, as JAX's runtime error with the message and cause of the check, by every reader. A program in which nothing failed raises nothing.
3. Raise every failure of a program whose every failure stops its caller. The foreign check comes first; otherwise the first failed equation is raised with its role, status and `site`.

These cases catch swallowed native errors and an equation failure raised where it should stay evidence. Source: [`test_native_failure_routing.py`](test_native_failure_routing.py).

## Equation certificates from a compiled program

Every equation SCNSim solves returns a certificate: a status, the backward residual `eta` with its numerator and denominator, and whether the solve was performed. These cases solve one banded four-node complex system inside a compiled JAX program and read the certificates back as rows. Each row is identified by its role, stage, derivative order and dependency.

| Case | What the rows must show |
| --- | --- |
| Solved, failed, skipped and not run | An equation that did not run is marked absent, with status 0 and NaN residual values. A solve skipped after an earlier failure carries that failure's status and is marked as not performed. A singular matrix reports the stage of its equation as status, with infinite residual values. |
| `cond`, `while_loop` and `scan` | An equation keeps one row. A branch that was not taken and a loop without a trip leave it absent. A loop reports its first failure, otherwise its latest trip. |
| `vmap` | A row has one entry per lane. A lane is absent in the branch it did not take. |
| Derivative equations | Reverse mode adds an adjoint row, forward mode a tangent row, a second forward derivative a mixed row, and a frequency jet a frequency-tangent row. A failed primal equation skips its derivative equation. |
| Derivative availability | The null-vector chart records whether its derivative is available only where its derivative rule ran, with its dependency and reason, separately for each lane, and also under reverse mode. |
| Sequentially mapped Newton body | Lanes that stop after different trip counts, including a lane without a trip and a failing lane, return their rows with a lane axis. |
| Single precision | Complex64 operands keep float32 certificate values, and the global x64 setting is unchanged. |

No tolerance is asserted. The cases check status codes, the performed and present flags, and whether the residual values are finite, infinite, NaN or exactly zero. A zero right-hand side gives an exactly zero residual, which shows which trip a loop reports.

One separate test records the `site` label of each row and the order in which rows are returned. `site` is `(n,)`, where `n` counts SCNSim's equations of the program from 0 in program order: an equation in a branch or a loop body counts once at its place, both branches of a `cond` count in branch order, each equation of a primitive that solves several counts, and the rows of a sequentially mapped body count at the place of the mapped call. JAX's own equations do not count. Rows are returned in that order, and a derivative-availability fact is numbered the same way among the facts. No other case relies on `site`. Source: [`test_certificate_transport.py`](test_certificate_transport.py).

## The certificate ledger

SCNSim returns these certificates in a ledger of its own: an ordinary output of the compiled program with one entry for every equation, filled by a pass over the finished program that uses public JAX interfaces only. These cases cover the pass and the ledger.

| Case | What must hold |
| --- | --- |
| Public interfaces | The ledger's module imports only public JAX modules and reads no private attribute. |
| An equation out of reach | An equation inside a JAX primitive that the ledger has no rule for, or in the predicate of a loop, stops compilation with a typed error. An equation the pass did not record, outside any certified program or hidden from the pass, is refused when the program is compiled. Its certificate cannot be lost silently. |
| One entry per equation | An entry keeps its first failure, otherwise its latest execution. |
| A program that did not run | Its ledger is built from shapes alone and marks every entry absent. A derivative-availability fact that is absent reads as available, so only a fact that is present can make a derivative unavailable. |
| Single precision | Entries of complex64 equations hold float32 values, present or absent. |
| The ledger as data | A ledger passes through a later compiled call unchanged, and the slice of one lane equals the ledger of that lane computed alone. |
| Completed programs | When a program continues from programs that already ran, their rows and facts come first, bit for bit, and `site` counts through all of them. |
| Checks SCNSim does not own | Such a check returns with its own message. An equation failure is never returned as one. A certified program inside another has its equations recorded in both. |
| Facts that travel with a value | The two operations that attach a fact to a value return the value unchanged outside a certified program, and their derivative rules return the tangent and the cotangent unchanged. A fact stated inside a sequentially mapped body reaches the enclosing program with its lane axis. |

Source: [`test_certificate_ledger.py`](test_certificate_ledger.py); the derivative rules are in [`test_differentiation_rules.py`](test_differentiation_rules.py).

## Evidence as the analyses use it

The analyses do not look inside the evidence a compiled program returns. They use a small set of operations: cut out one lane, build the evidence of a program that did not run, ask inside a program whether an equation or a fact failed, join the rows of completed roots to the program that continues from them, read rows and facts, and raise a check that SCNSim does not own. These cases cover what only those operations show, on the same four-node system. A frame here is one compiled program together with the evidence it returned.

| Case | What must hold |
| --- | --- |
| Ordered chunk of frequencies | After the first failing point the remaining points of the chunk do not run, and their rows are absent. The same points computed as independent lanes are all present. |
| A frame that did not run | Its evidence is built from shapes alone: every row and every derivative-availability fact is absent, nothing has failed and nothing is raised. |
| A failure seen inside a program | A failed equation in any lane counts, and so does an equation skipped after an earlier failure. |
| Completed roots | When a later frame continues from completed roots, each solved by its own call, the rows of those roots, successful or failed, appear in its evidence bit for bit in front of its own, and `site` counts through all of them. |
| Product paths that continue from a completed root | A transmission zero found by the polynomial search reads the frame of its coefficients for failures. A sensitivity and an optimization of that zero continue from the branch the search completed, and their frames take its rows in front of their own, bit for bit. |
| Evidence as data | Evidence passes through a later compiled program unchanged. One lane of batched evidence equals the evidence of that lane computed alone, also with two lane axes. |
| Order of frames | A sensitivity over three frequencies in chunks of two lists the rows of its frames in the order they ran: first the frames without a derivative direction, then those of the direction, each in work order. |
| Message of a foreign check | The raised text is the text of the check with the values it was given. A check inside a sequentially mapped body with several lanes gives the values of one failing lane. |
| Equation failure and foreign check together | Every reader raises the foreign check, whether the equation failed before or after it and in whichever lane; an equation failure alone is raised by none. A derivative-availability fact that does not hold is read by a derivative frame and raised by a primal one. |
| Who reads the evidence | A scan of the package sources finds the inside of the evidence read only by the module that returns certificates, the one that holds these operations and the equation module, and no private field of JAX's check object read anywhere. |
| Facts handed over without an equation | A derivative rule states whether a derivative is available through a gate that returns the value the rule goes on with, and a sequentially mapped Newton body hands over its rows through one wrapping function. Both record the same facts and rows, with the same labels and the same `site`, as the ledger's own gate and mapped body. A scan finds the six gates and the two mapped bodies, finds every gate's value used, and finds the ledger's forms used only by the module that holds the two forms and by the equation module. |

Source: [`test_frame_evidence.py`](test_frame_evidence.py).

## Solve diagnostics

A small identity-matrix system makes the aggregate metric differ from a componentwise diagnostic. With `A = I₂`, one right-hand side containing two components, `b = [1, 1e-20]`, and approximate solution `x = [1, 0], the aggregate normalized residual is `5e-21`, while the second equation component has residual 1. The aggregate metric satisfies the original solver threshold even though the per-RHS diagnostic exposes that component. A separate two-column case checks per-RHS values `[1, 0]` when the second solution column is exact.

The dense case compares diagnostics with the actual original solve result. Sparse and compensated paths also retain the original solution and their four auxiliary scalar values. No new threshold is introduced: the test checks that diagnostic fields describe the solve that ran and do not hide a failing right-hand side behind aggregation. Source: [`test_solve_diagnostics.py`](test_solve_diagnostics.py).
