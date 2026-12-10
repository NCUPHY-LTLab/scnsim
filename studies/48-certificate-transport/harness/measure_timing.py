"""Compare the wall times of two ``measure.py`` runs made at the same time on one machine.

    python measure_timing.py <base.json> <head.json>

Sums the ``seconds`` of the Memory and Workspace readings of every case, by
operation family (the part of the case name before ``/``), and in total.
"""
import collections
import json
import sys

base, head = (json.load(open(path)) for path in sys.argv[1:3])
families = collections.defaultdict(lambda: [0.0, 0.0, 0])
for case in sorted(base):
    family = case.split('/')[0]
    for side, report in ((0, base), (1, head)):
        for reading in ('memory', 'workspace'):
            value = report[case].get(reading, {})
            if isinstance(value, dict) and 'seconds' in value:
                families[family][side] += value['seconds']
    families[family][2] += 1
total = [sum(row[0] for row in families.values()), sum(row[1] for row in families.values())]
print(f'{"family":24s} {"cases":>5s} {"base s":>9s} {"head s":>9s} {"head/base":>9s}')
for family, (old, new, count) in sorted(families.items()):
    print(f'{family:24s} {count:5d} {old:9.1f} {new:9.1f} {new / old:9.3f}')
print(f'{"all":24s} {len(base):5d} {total[0]:9.1f} {total[1]:9.1f} {total[1] / total[0]:9.3f}')
