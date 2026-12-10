# Issue 68: linear-mode sweep timing

[`timing.py`](timing.py) times a `LinearModesSpec` sweep against two ways of
getting the same points without a `ParameterSpace`:

- **Sweep**: one `CircuitRun`, one `evaluate(run.original, LinearModesSpec(), parameters=ParameterSpace)`.
- **Rebuild Plan per point**: for each value, a new Plan with the inductance as
  a literal, a new `CircuitRun`, one `evaluate`, then `close`. This is what a
  caller had to do before the sweep was supported.
- **Single calls on one Run**: one `CircuitRun`, one `evaluate` with a
  `ParameterSet` per value.

The circuit is the analytic case of `tests/test_linear_modes.py`: two LCs
coupled through a constant `capacitance_network`, with the first inductance
taking N values from 6 nH to 11 nH. Each measurement runs in a fresh Python
process after imports, so each pays its own compilation; the times include
Run creation and close. Only numbers are reported; no threshold is applied.

```sh
uv run --locked --group course-generation python studies/68-linear-modes-sweep/timing.py --counts 1 4 16 64
```

## Result

Linux x86-64, 64 logical CPUs (shared, load about 6), Python 3.12, CPU JAX,
float64, branch `feature/68-linear-modes-sweep`.

| Storage | Points | Sweep (s) | Rebuild Plan per point (s) | Single calls on one Run (s) |
| --- | ---: | ---: | ---: | ---: |
| memory | 1 | 2.01 | 2.03 | 2.01 |
| memory | 4 | 2.04 | 3.29 | 2.10 |
| memory | 16 | 2.10 | 8.58 | 2.21 |
| memory | 64 | 2.18 | 29.56 | 2.86 |
| workspace | 1 | 2.14 | 2.11 | 2.11 |
| workspace | 4 | 2.18 | 3.59 | 2.29 |
| workspace | 16 | 2.28 | 9.33 | 3.01 |
| workspace | 64 | 3.40 | 32.21 | 5.82 |

Inside one Run, the compile owner records one executable build for the first
sweep and none for later sweeps of the same Plan: the compiled program is
reused across points, and each point lowers its declarations again (two owner
misses and three hits per point).
