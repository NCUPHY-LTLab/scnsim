"""Compare two outputs of ``measure.py`` (or ``measure_sited.py``) leaf by leaf.

    python measure_diff.py <base.json> <head.json> [--ignore KEY ...] [--show N]

Every leaf is compared except those under a key named by ``--ignore``
(``seconds`` is always ignored: it is a timing). Prints the number of leaves
compared, the differing leaves grouped by their path below the case and
reading, and for each differing key the cases it occurs in.
"""
import collections
import json
import sys

arguments = sys.argv[1:]
ignored = {'seconds'}
show = 4
while '--ignore' in arguments:
    index = arguments.index('--ignore')
    ignored.add(arguments[index + 1])
    del arguments[index:index + 2]
if '--show' in arguments:
    index = arguments.index('--show')
    show = int(arguments[index + 1])
    del arguments[index:index + 2]
base, head = (json.load(open(path)) for path in arguments[:2])
diffs = []
leaves = collections.Counter()


def walk(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key in ignored:
                continue
            if key not in a or key not in b:
                diffs.append((path + (key,), 'missing', key in a, key in b))
                continue
            walk(a[key], b[key], path + (key,))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append((path, 'length', len(a), len(b)))
        for index, (x, y) in enumerate(zip(a, b)):
            walk(x, y, path + (index,))
    else:
        leaves['all'] += 1
        if a != b:
            diffs.append((path, repr(a)[:160], repr(b)[:160]))


print('cases', len(base), len(head), 'only in one:', sorted(set(base) ^ set(head)))
walk(base, head, ())
print('leaves compared', leaves['all'], 'differences', len(diffs), 'ignored keys', sorted(ignored))
by_key = collections.Counter('/'.join(str(p) for p in d[0][2:]) for d in diffs)
for key, count in by_key.most_common(60):
    print(count, key)
cases_by_field = collections.defaultdict(set)
for d in diffs:
    cases_by_field[d[0][-1]].add(d[0][0])
for field, cases in cases_by_field.items():
    print(field, len(cases), sorted(cases))
for d in diffs[:show]:
    print(d)
