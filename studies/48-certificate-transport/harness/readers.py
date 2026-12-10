"""Record what each host reader of checked-frame evidence is handed.

    python readers.py <out.json> <unittest names...>

Wraps ``frame_evidence.raise_foreign`` and ``frame_evidence.raise_any_failure``
and records, per call, the reader (its ``FrameKind`` or ``any_failure``), how
many availability facts the evidence holds, how many are present, how many
are present and do not hold, and whether the call raised. It answers whether
a product path hands a reader that does not read facts (every kind but
``DERIVATIVE_PROJECTION``) a fact at all.
"""
import collections
import json
import os
import sys
import unittest

sys.path.insert(0, os.getcwd())

import numpy as np

from scnsim.numerics import frame_evidence as fe

CALLS = collections.Counter()
EXAMPLES = []


def facts_of(evidence):
    facts = fe.availability(evidence)
    present = [np.asarray(fact.present) for fact in facts]
    failing = [p & ~np.asarray(fact.available) for p, fact in zip(present, facts)]
    return (len(facts), sum(bool(p.any()) for p in present), sum(bool(f.any()) for f in failing),
            tuple(sorted({fact.reason for fact in facts})))


def wrapped(name, original, reader):
    def call(evidence, **options):
        count, present, failing, reasons = facts_of(evidence)
        try:
            original(evidence, **options)
            raised = None
        except Exception as error:  # noqa: BLE001 - recorded and raised again
            raised = type(error).__name__
            raise
        finally:
            key = (reader(options), count, present, failing, raised)
            CALLS[key] += 1
            if count and len(EXAMPLES) < 50:
                EXAMPLES.append((key, reasons))
    return call


fe.raise_foreign = wrapped('raise_foreign', fe.raise_foreign,
                           lambda options: options['frame'].name)
fe.raise_any_failure = wrapped('raise_any_failure', fe.raise_any_failure, lambda options: 'any_failure')

if __name__ == '__main__':
    out, names = sys.argv[1], sys.argv[2:]
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    rows = [{'reader': key[0], 'facts': key[1], 'present': key[2], 'failing': key[3],
             'raised': key[4], 'calls': count} for key, count in sorted(CALLS.items(), key=str)]
    with open(out, 'w') as handle:
        json.dump({'tests_run': result.testsRun,
                   'failures': [str(test) for test, _ in result.failures + result.errors],
                   'calls': rows, 'examples': EXAMPLES}, handle, indent=1, default=str)
    print(rows)
