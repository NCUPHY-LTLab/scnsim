"""Record every checked frame and every host projection of its rows, as digests.

Run from the repository root of the commit under test, once on the base and
once on the head, with the same test modules; then compare the two files with
``compare_records.py``:

    python record.py <out.json> <unittest names...>

Two views are recorded, in the order they happen:

- ``frames``: every execution of a function built by
  ``scnsim.numerics.native_sparse.checked_native``, read inside the compiled
  program and sent to the host with ``jax.debug.callback``: the labels of each
  certificate row and availability fact, a digest of each row's six arrays and
  each fact's two arrays, and a digest of the returned values.
- ``projections``: every call of ``frame_evidence.certificates`` and
  ``frame_evidence.availability`` on the host, which is what the consumers
  store and show: the locators they passed, and the same labels and digests.

``site`` is kept apart from the other labels so that a comparison can tell a
changed label from a changed row. Only the calls the consumers make are
recorded: a frame that the transport builds inside another (the body of a
sequential map) and a projection that ``frame_evidence`` makes for itself (a
reader reading facts) are not, so that both sides record the same calls. The script needs only names that exist on
both sides of Issue 48 step 5 (``checked_native``, ``sparse_certificates``,
``derivative_availability`` and the two projections of ``frame_evidence``).
"""
import hashlib
import itertools
import json
import os
import sys
import threading
import unittest

sys.path.insert(0, os.getcwd())

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from scnsim.numerics import frame_evidence as fe
from scnsim.numerics import native_sparse as ns

ROW_FIELDS = ('status', 'eta', 'residual_numerator', 'residual_denominator', 'performed', 'present')
FACT_FIELDS = ('available', 'present')
_frames = itertools.count()
_lock = threading.Lock()
FRAMES, PROJECTIONS = [], []
STATS = {'frames_traced': 0, 'executions': 0, 'rows': 0, 'facts': 0, 'arrays': 0,
         'projections': 0, 'projected_rows': 0, 'projected_facts': 0}


def digest(arrays):
    h = hashlib.sha256()
    for array in arrays:
        array = np.asarray(array)
        h.update(array.dtype.str.encode())
        h.update(repr(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()[:24]


def _debug_callback_keeping_64_bits():
    """Run ``jax.debug.callback`` with x64 on, so that 64-bit operands reach it unnarrowed.

    JAX hands the operands to ``device_put`` under the x64 setting of the thread
    that runs the callback, which narrows a 64-bit array where that setting is
    off. This study tool reaches JAX's internal module for it; SCNSim does not.
    """
    from jax._src import debugging
    impl = debugging.debug_callback_impl

    def impl_in_x64(*args, **params):
        with jax.enable_x64(True):
            return impl(*args, **params)

    debugging.debug_callback_p.def_impl(impl_in_x64)


_debug_callback_keeping_64_bits()


def is_evidence(value):
    """The evidence of a nested frame inside a frame's values; it is recorded as its own frame."""
    return type(value).__name__ in {'Error', 'Evidence'}


def row_label(row):
    return [repr(row.role), row.stage, row.derivative_order, repr(row.dependency)]


def fact_label(fact):
    return [repr(fact.dependency), fact.reason]


def described(rows, facts, row_arrays, fact_arrays):
    return {'rows': [{'site': repr(row.site), 'label': row_label(row), 'digest': digest(arrays)}
                     for row, arrays in zip(rows, row_arrays)],
            'facts': [{'site': repr(fact.site), 'label': fact_label(fact), 'digest': digest(arrays)}
                      for fact, arrays in zip(facts, fact_arrays)]}


_original_checked_native = ns.checked_native
# Modules whose own calls are not the consumers' calls.
INTERNAL = {'scnsim.numerics.native_sparse', 'scnsim.numerics.certificate_transport',
            'scnsim.numerics.frame_evidence'}


def internal_caller() -> bool:
    """Whether the function that called the wrapper's caller is one of ``INTERNAL``."""
    return sys._getframe(2).f_globals.get('__name__') in INTERNAL


def checked_native(function):
    if internal_caller():
        return _original_checked_native(function)
    checked_function = _original_checked_native(function)

    def checked(*operands):
        evidence, values = checked_function(*operands)
        frame = next(_frames)
        STATS['frames_traced'] += 1
        with jax.enable_x64(True):
            rows, facts = ns.sparse_certificates(evidence), ns.derivative_availability(evidence)
            leaves = [leaf for leaf in jax.tree.leaves(values, is_leaf=is_evidence)
                      if not is_evidence(leaf) and hasattr(leaf, 'dtype')
                      and leaf.dtype != jax.dtypes.float0]
            payload = ([[getattr(row, name) for name in ROW_FIELDS] for row in rows],
                       [[getattr(fact, name) for name in FACT_FIELDS] for fact in facts], leaves)

        def callback(payload):
            row_arrays, fact_arrays, value_arrays = payload
            with _lock:
                STATS['executions'] += 1
                STATS['rows'] += len(row_arrays)
                STATS['facts'] += len(fact_arrays)
                STATS['arrays'] += 6 * len(row_arrays) + 2 * len(fact_arrays) + len(value_arrays)
                FRAMES.append({'frame': frame, **described(rows, facts, row_arrays, fact_arrays),
                               'values': digest(value_arrays)})

        with jax.enable_x64(True):
            jax.debug.callback(callback, payload)
        return evidence, values
    return checked


_original_certificates, _original_availability = fe.certificates, fe.availability


def certificates(evidence, **locators):
    rows = _original_certificates(evidence, **locators)
    if internal_caller():
        return rows
    with _lock:
        STATS['projections'] += 1
        STATS['projected_rows'] += len(rows)
        PROJECTIONS.append({'kind': 'certificates', 'locators': repr(sorted(locators.items())),
                            **described(rows, (), [[getattr(row, name) for name in ROW_FIELDS]
                                                   for row in rows], ())})
    return rows


def availability(evidence):
    facts = _original_availability(evidence)
    if internal_caller():
        return facts
    with _lock:
        STATS['projections'] += 1
        STATS['projected_facts'] += len(facts)
        PROJECTIONS.append({'kind': 'availability', 'locators': '[]',
                            **described((), facts, (), [[getattr(fact, name) for name in FACT_FIELDS]
                                                       for fact in facts])})
    return facts


ns.checked_native = checked_native
fe.certificates, fe.availability = certificates, availability

if __name__ == '__main__':
    out, names = sys.argv[1], sys.argv[2:]
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    with open(out, 'w') as handle:
        json.dump({'stats': STATS, 'tests_run': result.testsRun,
                   'failures': [str(test) for test, _ in result.failures + result.errors],
                   'frames': FRAMES, 'projections': PROJECTIONS}, handle, indent=0)
    print(STATS, result.testsRun, len(result.failures + result.errors))
