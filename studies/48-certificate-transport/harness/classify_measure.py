"""Explain every leaf where two ``measure_sited.py`` outputs differ, or list it as unexplained.

    python classify_measure.py <base.json> <head.json> [--ignore KEY ...]

Issue 48 step 5 changes ``site`` and the order of certificate rows and
nothing else. A differing leaf is explained when it is

- ``site`` of a stored certificate row, inside a list of rows that holds the
  same rows once ``site`` is dropped, in any order (``row list``);
- any other leaf of such a list whose rows only moved (``row order``);
- a digest, JSON size or byte count of an evidence record whose tree differs
  only in the two ways above (``derived``);
- a summary of ``result.certificates`` whose ``unsited_sorted_sha`` is equal
  (``summary``), or such a summary in a fresh-process reading whose ``sha``
  equals the ``sha`` of the in-process readings of the same commit
  (``summary, fresh process``);
- a message or reason whose text differs only in the ``site`` it names
  (``message``).

Everything else is printed as unexplained; the exit status is 1 if any is.
"""
import collections
import json
import re
import sys

arguments = sys.argv[1:]
ignored = {'seconds'}
while '--ignore' in arguments:
    index = arguments.index('--ignore')
    ignored.add(arguments[index + 1])
    del arguments[index:index + 2]
base, head = (json.load(open(path)) for path in arguments[:2])
DIGESTS = {'sha', 'json_bytes', 'evidence_bytes_len', 'evidence_json_bytes', 'evidence_array_bytes'}
explained = collections.Counter()
unexplained = []
leaves = 0


def is_row_list(value):
    return (isinstance(value, list) and value and all(
        isinstance(item, dict) and {'site', 'role', 'stage'} <= set(item) for item in value))


def unsited_rows(rows):
    return sorted(json.dumps({key: value for key, value in row.items() if key != 'site'},
                             sort_keys=True) for row in rows)


def diff(a, b, path, out):
    """Every differing leaf path below a and b."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key in ignored:
                continue
            if key not in a or key not in b:
                out.append((path + (key,), 'missing'))
                continue
            diff(a[key], b[key], path + (key,), out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, 'length'))
        for index, (x, y) in enumerate(zip(a, b)):
            diff(x, y, path + (index,), out)
    else:
        global leaves
        leaves += 1
        if a != b:
            out.append((path, (a, b)))


def node(tree, path):
    for key in path:
        tree = tree[key]
    return tree


def classify(case, reading, a, b, path=()):
    """Classify the differences between two readings of one case."""
    differences = []
    diff(a, b, path, differences)
    # Lists of certificate rows: are they the same rows, site dropped?
    for where, what in differences:
        kind = None
        for depth in range(len(where), 0, -1):
            prefix = where[:depth]
            try:
                old, new = node(a, prefix), node(b, prefix)
            except (KeyError, IndexError, TypeError):
                continue
            if is_row_list(old) and is_row_list(new):
                if unsited_rows(old) == unsited_rows(new):
                    kind = 'row list: site' if 'site' in where[depth:] else 'row list: order'
                break
        name = where[-1] if where else None
        if kind is None and name in ('sites',) or (kind is None and len(where) > 1 and where[-2] == 'sites'):
            summary = node(a, where[:where.index('sites')]), node(b, where[:where.index('sites')])
            if summary[0].get('unsited_sorted_sha') == summary[1].get('unsited_sorted_sha'):
                kind = 'summary'
        if kind is None and name == 'unsited_sha':
            summary = node(a, where[:-1]), node(b, where[:-1])
            if summary[0]['unsited_sorted_sha'] == summary[1]['unsited_sorted_sha']:
                kind = 'summary'
        if kind is None and what == 'missing' and len(where) > 1 and where[-2] == 'dependencies':
            kind = renamed_body(a, b, where[:-1])
        if kind is None and name == 'sha' and len(where) > 1 and where[-2] == 'certificates':
            summary = node(a, where[:-1]), node(b, where[:-1])
            if 'unsited_sorted_sha' in summary[0]:
                if summary[0]['unsited_sorted_sha'] == summary[1]['unsited_sorted_sha']:
                    kind = 'summary'
            else:
                kind = fresh_process_summary(case, reading, where)
        if kind is None and name in DIGESTS:
            kind = derived(case, reading, a, b, where)
        if kind is None and isinstance(what, tuple) and all(isinstance(x, str) for x in what):
            if site_free(what[0]) == site_free(what[1]):
                kind = 'message'
        if kind is None:
            unexplained.append((case, reading, where, str(what)[:300]))
        else:
            explained[kind] += 1


def renamed_body(a, b, where):
    """A dependency body keyed by its content digest: one key on each side, bodies explained."""
    old, new = node(a, where), node(b, where)
    only_old = [key for key in old if key not in new]
    only_new = [key for key in new if key not in old]
    if len(only_old) != 1 or len(only_new) != 1:
        return None
    body_old, body_new = old[only_old[0]], new[only_new[0]]
    differences = []
    diff(body_old, body_new, (), differences)
    for path, _ in differences:
        if path[-1] in DIGESTS:
            continue
        if not tree_explained(node(body_old, path[:path.index('tree') + 1]),
                              node(body_new, path[:path.index('tree') + 1])) if 'tree' in path else True:
            return None
    return 'content key of a body'


def site_free(text):
    return re.sub(r'(at site |failed at )\([^)]*\)', r'\1()', text)


def derived(case, reading, a, b, where):
    """A digest or size of an evidence record whose tree differs only in site and row order."""
    parent = where[:-1]
    try:
        old, new = node(a, parent), node(b, parent)
    except (KeyError, IndexError, TypeError):
        return None
    for tree_key in ('tree', 'evidence_tree'):
        if tree_key in old and tree_key in new:
            if tree_explained(old[tree_key], new[tree_key]):
                return 'derived'
            return None
    if 'evidence_bytes' in old and isinstance(old['evidence_bytes'], dict) and 'tree' in old['evidence_bytes']:
        if tree_explained(old['evidence_bytes']['tree'], new['evidence_bytes']['tree']):
            return 'derived'
    return None


def tree_explained(old, new):
    differences = []
    diff(old, new, (), differences)
    for where, _ in differences:
        ok = False
        for depth in range(len(where), 0, -1):
            prefix = where[:depth]
            try:
                x, y = node(old, prefix), node(new, prefix)
            except (KeyError, IndexError, TypeError):
                continue
            if is_row_list(x) and is_row_list(y):
                ok = unsited_rows(x) == unsited_rows(y)
                break
        if not ok:
            return False
    return True


def fresh_process_summary(case, reading, where):
    """In a fresh-process reading, the summary sha equals the in-process sha on each side."""
    pass
    rest = where
    for other in ('workspace', 'workspace_reopened', 'memory'):
        if other == reading:
            continue
        try:
            same = (node(base[case][other], rest) == node(base[case][reading], rest) and
                    node(head[case][other], rest) == node(head[case][reading], rest))
            unsited = (node(base[case][other], rest[:-1])['unsited_sorted_sha'] ==
                       node(head[case][other], rest[:-1])['unsited_sorted_sha'])
        except (KeyError, IndexError, TypeError):
            continue
        if same and unsited:
            return 'summary, fresh process'
    return None


for case in sorted(set(base) | set(head)):
    if case not in base or case not in head:
        unexplained.append((case, None, (), 'case missing'))
        continue
    for reading in sorted(set(base[case]) | set(head[case])):
        if reading in ignored:
            continue
        if reading not in base[case] or reading not in head[case]:
            unexplained.append((case, reading, (), 'reading missing'))
            continue
        classify(case, reading, base[case][reading], head[case][reading])
print('leaves compared', leaves)
for kind, count in sorted(explained.items()):
    print(f'{count:7d}  explained: {kind}')
print(f'{len(unexplained):7d}  unexplained')
by_key = collections.Counter('/'.join(str(p) for p in where if not isinstance(p, int))
                             for _, _, where, _ in unexplained)
for key, count in by_key.most_common(30):
    print(f'      {count:5d} {key}')
for item in unexplained[:12]:
    print('   ', item)
sys.exit(1 if unexplained else 0)
