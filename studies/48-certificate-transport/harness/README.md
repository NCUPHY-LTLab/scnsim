# Comparison harness for steps 4 and 5 of Issue 48

Scripts that compared a base commit with a head commit while the certificate
transport was switched. They are study tools, not product code. Run each from
the repository root of the commit under test, with that commit's environment
(`uv run --locked python ...`); write outputs outside the repository.

| Script | What it does | Where it applies |
|---|---|---|
| `record.py` | Runs unittest modules and records every checked frame the consumers build (rows, facts, values without nested evidence, as digests, read inside the compiled program) and every host projection they make (`frame_evidence.certificates`, `.availability`). It replaces JAX's debug-callback impl by one that runs with x64 on, through JAX's internal `debugging` module, because the callback otherwise narrows 64-bit operands on a thread where x64 is off | Any commit from step 3 on: it needs `native_sparse.checked_native`, `sparse_certificates`, `derivative_availability` and `frame_evidence` |
| `record_modules.sh` | Runs `record.py` once per module, in parallel | |
| `readers.py` | Records what each host reader (`raise_foreign` by `FrameKind`, `raise_any_failure`) is handed: facts held, present, present and failing, and whether it raised | Any commit from step 3 on |
| `compare_records.py` | Compares two `record.py` outputs; classifies each frame and projection as identical, site only, order and site, rows moved to the host, or different, checks the projections as a multiset (concurrent candidates finish in any order), and lists every `site` change | Base against head |
| `callsites.py` | Runs unittest modules with `sys.monitoring` line events on every statement that calls `frame_evidence.<operation>` in the package, and counts how often each ran | Any commit from step 3 on |
| `classify_measure.py` | Explains every differing leaf of two `measure_sited.py` outputs as a changed `site`, a moved row, a digest or size derived from them, or a content key of a body that holds them; lists the rest | Base against head of step 5 |
| `measure_timing.py` | Sums the Memory and Workspace seconds of two `measure.py` runs made at the same time, by operation family | Base against head |
| `modules.txt` | The test modules both records ran | |
| `measure_sited.py` | Runs `studies/63-storage-semantics/measure.py` (branch `study/63-storage-semantics`) with `sites`, `unsited_sha` and `unsited_sorted_sha` added to each certificate summary | Any commit |
| `measure_diff.py` | Compares two `measure.py` outputs leaf by leaf, with `--ignore KEY` for identifiers and timings | Base against head |
| `shadow.py`, `run_shadow.py`, `summarise_shadow.py` | Step 4's shadow comparison: every product `checked_native` call traced again with `certificate_transport.certified` in the same program, compared bit for bit | Only where both transports exist (steps 2 to 4) |
| `make_transition.py` | Writes the source-only Tutorial binding transition after the three constants of `scripts/engineer_publication_binding.py` are set | Any change under `src/scnsim` |
| `check_chapters.sh` | Runs the eight chapter generators with `--check` | After a rebinding |

A record of the step 5 runs:

```
python record.py base.json $(cat modules.txt)       # on the base
python record.py head.json $(cat modules.txt)       # on the head
python compare_records.py base.json head.json

python measure_sited.py <measure.py> base.json      # on the base
python measure_sited.py <measure.py> head.json      # on the head
python measure_diff.py base.json head.json --ignore request_sha256 --ignore program_sha256 \
    --ignore initialization_ns
python classify_measure.py base.json head.json --ignore request_sha256 --ignore program_sha256 \
    --ignore initialization_ns
python measure_timing.py base.json head.json
```

Run the base and the head of a pair at the same time on an otherwise idle
machine when the timings are to be compared.

`request_sha256` and `program_sha256` include the hash of the package source,
so any source change moves them; `initialization_ns` is a timing.
