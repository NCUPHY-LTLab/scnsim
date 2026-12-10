"""Shadow comparison: current transport vs certificate_transport inside product tests.

Every product call of ``checked_native`` (outside nested frames) is traced a
second time with ``certificate_transport.certified``, in the same program, with
the forms of ``certificate_forms`` switched to their step 5 bodies
(``derivative_gate``, ``certified_sequential_primal``) during that trace. Both
results are projected inside the program and sent to the host with
``jax.debug.callback``; the host compares labels (including site), every row
array and fact array bit for bit, and returned values.

Usage: python run_shadow.py <out.json> <unittest names...>
"""
from __future__ import annotations

import contextvars
import itertools
import json
import threading
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from scnsim.numerics import certificate_forms as cf
from scnsim.numerics import certificate_transport as ct
from scnsim.numerics import native_sparse as ns

_mode = contextvars.ContextVar('shadow_mode', default='old')
_inside = contextvars.ContextVar('shadow_inside', default=False)
_orig_checked_native = ns.checked_native
_orig_gate = cf.derivative_gate
_orig_sequential = cf.sequential_primal
_orig_archive_completed = ns.archive_completed_primal_errors
_completed = contextvars.ContextVar('shadow_completed', default=None)
_counter = itertools.count()
_lock = threading.Lock()

STATS = {
    'frames_traced': 0, 'frames_compared': 0, 'frames_not_comparable': [],
    'callbacks': 0, 'rows': 0, 'facts': 0, 'archive_rows': 0, 'archive_facts': 0,
    'arrays': 0, 'value_arrays': 0, 'differences': [], 'site_only_differences': [],
    'nested_passthrough': 0, 'completed_branch_rows_skipped': 0, 'completed_branch_frames': 0, 'gate_calls_new': 0, 'sequential_calls_new': 0,
}


def gate(value, available, *, dependency, reason):
    if _mode.get() == 'new':
        STATS['gate_calls_new'] += 1
        return ct.derivative_gate(value, available, dependency=dependency, reason=reason)
    return _orig_gate(value, available, dependency=dependency, reason=reason)


def sequential_primal(function):
    old = _orig_sequential(function)
    new = ct.certified_sequential_primal(function)

    def primal(*operands):
        if _mode.get() == 'new':
            STATS['sequential_calls_new'] += 1
            return new(*operands)
        token = _inside.set(True)
        try:
            return old(*operands)
        finally:
            _inside.reset(token)
    return primal


def archive_completed_primal_errors(errors):
    holder = _completed.get()
    if holder is not None:
        holder.append(len(errors))
    return _orig_archive_completed(errors)


def _labels(rows):
    return [(row.site, row.role, row.stage, row.derivative_order, row.dependency) for row in rows]


def _fact_labels(facts):
    return [(fact.site, fact.dependency, fact.reason) for fact in facts]


ROW_FIELDS = ('status', 'eta', 'residual_numerator', 'residual_denominator', 'performed', 'present')


def _bits(array):
    array = np.asarray(array)
    return array.dtype.str, array.shape, array.tobytes()


def checked_native(function):
    old = _orig_checked_native(function)
    new = ct.certified(function)

    def checked(*args):
        if _inside.get() or _mode.get() == 'new':
            STATS['nested_passthrough'] += 1
            return old(*args)
        frame = next(_counter)
        STATS['frames_traced'] += 1
        token = _inside.set(True)
        completed = []
        completed_token = _completed.set(completed)
        try:
            try:
                error, values = old(*args)
            finally:
                _completed.reset(completed_token)
            mode = _mode.set('new')
            try:
                # Inner jit and custom-rule traces are cached by JAX without the
                # mode; drop them so the new trace runs the step 5 forms, and
                # again afterwards so later old traces do not reuse new ones.
                jax.clear_caches()
                try:
                    evidence, new_values = new(*args)
                finally:
                    jax.clear_caches()
                old_rows, old_facts = ns.sparse_certificates(error), ns.derivative_availability(error)
                new_rows = ct.ledger_certificates(evidence.ledger)
                new_facts = ct.ledger_availability(evidence.ledger)
            except Exception as exception:  # noqa: BLE001 - recorded, not hidden
                STATS['frames_not_comparable'].append(
                    (frame, type(exception).__name__, str(exception)[:300],
                     ''.join(traceback.format_exception(exception)[-3:])[:600]))
                return error, values
            finally:
                _mode.reset(mode)
        finally:
            _inside.reset(token)

        archived = sum(1 for key in evidence.ledger.keys
                       if isinstance(key, ct.EquationKey) and key.archived)
        archived_facts = sum(1 for key in evidence.ledger.keys
                             if isinstance(key, ct.AvailabilityKey) and key.archived)
        static = {
            'frame': frame,
            'old_labels': _labels(old_rows), 'new_labels': _labels(new_rows),
            'old_fact_labels': _fact_labels(old_facts), 'new_fact_labels': _fact_labels(new_facts),
            'archived_entries': archived, 'archived_facts': archived_facts,
            'completed_branches': sum(completed),
        }

        def leaves(values_tree):
            return [leaf for leaf in jax.tree.leaves(values_tree)
                    if hasattr(leaf, 'dtype') and leaf.dtype != jax.dtypes.float0]

        payload = (
            [[getattr(row, field) for field in ROW_FIELDS] for row in old_rows],
            [[getattr(row, field) for field in ROW_FIELDS] for row in new_rows],
            [[fact.available, fact.present] for fact in old_facts],
            [[fact.available, fact.present] for fact in new_facts],
            leaves(values), leaves(new_values),
        )

        def compare(payload, static=static):
            _compare(static, payload)

        with jax.enable_x64(True):
            jax.debug.callback(compare, payload)
        STATS['frames_compared'] += 1
        return error, values
    return checked


def _compare(static, payload):
    old_rows, new_rows, old_facts, new_facts, old_values, new_values = payload
    with _lock:
        STATS['callbacks'] += 1
        frame = static['frame']
        problems = []
        strip = lambda labels: [label[1:] for label in labels]
        old_labels, new_labels = static['old_labels'], static['new_labels']
        if static['completed_branches'] and len(old_labels) != len(new_labels):
            # Completed-branch archives are not a form of step 4; the new pass
            # cannot see them. Compare the rows both have, matched by label.
            keep = [i for i, label in enumerate(old_labels) if label in new_labels]
            extra = [old_labels[i] for i in range(len(old_labels)) if i not in keep]
            STATS['completed_branch_rows_skipped'] += len(extra)
            if [old_labels[i] for i in keep] != new_labels or not all(
                    label[4][0] == 'root_occurrence' for label in extra):
                problems.append(('completed-branch frame labels', old_labels, new_labels))
            old_rows = [old_rows[i] for i in keep]
            old_labels = [old_labels[i] for i in keep]
        if strip(old_labels) != strip(new_labels):
            problems.append(('row labels', old_labels, new_labels))
        if strip(static['old_fact_labels']) != strip(static['new_fact_labels']):
            problems.append(('fact labels', static['old_fact_labels'], static['new_fact_labels']))
        if len(old_rows) == len(new_rows):
            for index, (a, b) in enumerate(zip(old_rows, new_rows)):
                for field, x, y in zip(ROW_FIELDS, a, b):
                    STATS['arrays'] += 1
                    if _bits(x) != _bits(y):
                        problems.append(('row array', index, field, str(np.asarray(x))[:200], str(np.asarray(y))[:200]))
        if len(old_facts) == len(new_facts):
            for index, ((a_av, a_pr), (b_av, b_pr)) in enumerate(zip(old_facts, new_facts)):
                STATS['arrays'] += 2
                if _bits(a_pr) != _bits(b_pr):
                    problems.append(('fact present', index, str(np.asarray(a_pr)), str(np.asarray(b_pr))))
                elif _bits(a_av) != _bits(b_av):
                    problems.append(('fact available', index, str(np.asarray(a_av)), str(np.asarray(b_av)),
                                     str(np.asarray(a_pr))))
        if len(old_values) != len(new_values):
            problems.append(('value count', len(old_values), len(new_values)))
        else:
            for index, (x, y) in enumerate(zip(old_values, new_values)):
                STATS['value_arrays'] += 1
                if _bits(x) != _bits(y):
                    problems.append(('value', index))
        STATS['rows'] += len(old_rows)
        STATS['facts'] += len(old_facts)
        STATS['archive_rows'] += static['archived_entries']
        STATS['completed_branch_frames'] += bool(static['completed_branches'])
        STATS['archive_facts'] += static['archived_facts']
        if not problems and old_labels != new_labels:
            STATS['site_only_differences'].append((frame, 'rows'))
        if not problems and static['old_fact_labels'] != static['new_fact_labels']:
            STATS['site_only_differences'].append((frame, 'facts'))
        if problems:
            STATS['differences'].append((frame, problems[:5]))


def install():
    ns.checked_native = checked_native
    cf.derivative_gate = gate
    cf.sequential_primal = sequential_primal
    ns.archive_completed_primal_errors = archive_completed_primal_errors


def summary():
    out = dict(STATS)
    return json.loads(json.dumps(out, default=repr))
