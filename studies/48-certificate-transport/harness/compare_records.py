"""Compare two outputs of ``record.py`` (base, head) and classify every difference.

    python compare_records.py <base.json> <head.json> [--show N]

A frame execution or a projection is

- ``identical``: same rows and facts, in the same order, with the same
  ``site``, labels and array digests, and the same value digest;
- ``site only``: the same rows and facts in the same order; only ``site``
  differs;
- ``order and site``: the same multiset of (labels, digest); the order differs
  and ``site`` may too;
- ``rows moved to the host``: the base frame has every row of the head frame
  and more; the extra rows are listed by label. A frame that consumes
  completed branches on the base holds their rows; on a head that merges them
  on the host only the projection shows them;
- ``different``: anything else, with the first details.

Frames are matched by their number and the order of their executions,
projections by their order. Exit status 1 if any comparison is ``different``
or the two runs did not run the same tests.
"""
import collections
import json
import sys


def entries(record, kind):
    return [(entry['site'], tuple(map(json.dumps, entry['label'])), entry['digest'])
            for entry in record[kind]]


def classify(base, head):
    rows = (entries(base, 'rows'), entries(head, 'rows'))
    facts = (entries(base, 'facts'), entries(head, 'facts'))
    values_equal = base.get('values') == head.get('values')
    if rows[0] == rows[1] and facts[0] == facts[1] and values_equal:
        return 'identical', None
    if not values_equal:
        return 'different', 'values'

    def unsited(items):
        return [item[1:] for item in items]

    if unsited(rows[0]) == unsited(rows[1]) and unsited(facts[0]) == unsited(facts[1]):
        return 'site only', None
    if (collections.Counter(unsited(rows[0])) == collections.Counter(unsited(rows[1]))
            and collections.Counter(unsited(facts[0])) == collections.Counter(unsited(facts[1]))):
        return 'order and site', None
    extra = collections.Counter(unsited(rows[0])) - collections.Counter(unsited(rows[1]))
    if (not collections.Counter(unsited(rows[1])) - collections.Counter(unsited(rows[0]))
            and collections.Counter(unsited(facts[0])) == collections.Counter(unsited(facts[1]))):
        return 'rows moved to the host', sorted({label for label, _ in extra})
    return 'different', {'base rows': rows[0][:6], 'head rows': rows[1][:6],
                         'base facts': facts[0][:4], 'head facts': facts[1][:4]}


def unsited_key(record) -> str:
    """A key of a frame execution or projection that ignores site and the order of entries."""
    return json.dumps([record.get('kind'), record.get('locators'), record.get('values'),
                       sorted(item[1:] for item in entries(record, 'rows')),
                       sorted(item[1:] for item in entries(record, 'facts'))])


def site_changes(base, head, kind):
    """(base site, head site) for entries matched by labels and digest in order."""
    pending = collections.defaultdict(collections.deque)
    for site, label, digest in entries(base, kind):
        pending[(label, digest)].append(site)
    changes = collections.Counter()
    for site, label, digest in entries(head, kind):
        if pending[(label, digest)]:
            old = pending[(label, digest)].popleft()
            if old != site:
                changes[(old, site)] += 1
    return changes


def main():
    base, head = (json.load(open(path)) for path in sys.argv[1:3])
    show = int(sys.argv[sys.argv.index('--show') + 1]) if '--show' in sys.argv else 5
    print('base', base['stats'], base['tests_run'], 'failures', len(base['failures']))
    print('head', head['stats'], head['tests_run'], 'failures', len(head['failures']))
    trouble = base['tests_run'] != head['tests_run'] or base['failures'] or head['failures']

    def by_frame(record):
        frames = collections.defaultdict(list)
        for execution in record['frames']:
            frames[execution['frame']].append(execution)
        return frames

    base_frames, head_frames = by_frame(base), by_frame(head)
    classes, examples = collections.Counter(), collections.defaultdict(list)
    sites = {'rows': collections.Counter(), 'facts': collections.Counter()}
    moved = collections.Counter()
    for frame in sorted(set(base_frames) | set(head_frames)):
        old, new = base_frames.get(frame, []), head_frames.get(frame, [])
        if len(old) != len(new):
            classes['frames: execution count differs'] += 1
            examples['frames: execution count differs'].append((frame, len(old), len(new)))
            continue
        # The executions of one frame (lanes of a mapped call report one by
        # one) arrive in any order: pair them by what does not depend on site.
        for a, b in zip(sorted(old, key=unsited_key), sorted(new, key=unsited_key)) if len(old) > 1 \
                else zip(old, new):
            kind, detail = classify(a, b)
            classes['frames: ' + kind] += 1
            if kind == 'rows moved to the host':
                moved[tuple(detail)] += 1
            elif kind != 'identical' and len(examples['frames: ' + kind]) < show:
                examples['frames: ' + kind].append((frame, detail))
            for key in sites:
                sites[key].update(site_changes(a, b, key))
    projections = (base['projections'], head['projections'])
    if len(projections[0]) != len(projections[1]):
        classes['projections: count differs'] += 1
        examples['projections: count differs'].append(tuple(map(len, projections)))
    for index, (a, b) in enumerate(zip(*projections)):
        if (a['kind'], a['locators']) != (b['kind'], b['locators']):
            kind, detail = 'different', ('call', a['kind'], a['locators'], b['kind'], b['locators'])
        else:
            kind, detail = classify(a, b)
        classes['projections: ' + kind] += 1
        if kind != 'identical' and len(examples['projections: ' + kind]) < show:
            examples['projections: ' + kind].append((index, detail))
        for key in sites:
            sites[key].update(site_changes(a, b, key))
    # Projections made by concurrent candidates (an optimization's threads)
    # are recorded in the order they finish. As a multiset, ignoring the order
    # of calls, of rows and site, they must still agree.
    unmatched = (collections.Counter(map(unsited_key, projections[0]))
                 - collections.Counter(map(unsited_key, projections[1])))
    print('projections as a multiset (call order, row order and site ignored):',
          'equal' if not unmatched and len(projections[0]) == len(projections[1])
          else f'{sum(unmatched.values())} base projections without a head match')
    if (not unmatched and len(projections[0]) == len(projections[1])
            and classes['projections: different']):
        examples.pop('projections: different', None)
        classes = collections.Counter({name: count for name, count in classes.items()
                                       if not name.startswith('projections: ')})
        classes['projections: equal as a multiset'] = len(projections[0])
    print()
    for name, count in sorted(classes.items()):
        print(f'{count:7d}  {name}')
    for labels, count in moved.items():
        print(f'{count:7d}  frames whose base rows include {list(labels)}')
    for key, changes in sites.items():
        print(f'\n{key}: {sum(changes.values())} entries changed site, {len(changes)} distinct changes;'
              f' first {show}:')
        for (old, new), count in changes.most_common(show):
            print(f'{count:7d}  {old} -> {new}')
    for name, items in examples.items():
        print('\n' + name)
        for item in items:
            print('   ', str(item)[:600])
    different = any(name.endswith('different') or 'differs' in name for name in classes)
    sys.exit(1 if different or trouble else 0)


if __name__ == '__main__':
    main()
