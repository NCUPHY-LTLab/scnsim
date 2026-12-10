"""Summarise the shadow runs: totals, and every difference classified."""
import collections
import glob
import json
import sys

directory = sys.argv[1]
total = collections.Counter()
classes = collections.Counter()
for path in sorted(glob.glob(directory + '/*.json')):
    data = json.load(open(path))
    for key, value in data.items():
        if key == 'callbacks':
            continue
        total[key] += len(value) if isinstance(value, list) else value
    if data['test_failures'] or data['frames_not_comparable']:
        print('ATTENTION', path, data['test_failures'][:2], data['frames_not_comparable'][:2])
    for frame, problems in data['differences']:
        for problem in problems:
            kind = problem[0]
            if kind in ('row labels', 'fact labels', 'completed-branch frame labels'):
                old, new = problem[1], problem[2]
                subset = all(x in old for x in new)
                extra = [x for x in old if x not in new]
                deps = tuple(sorted({json.dumps(x[-1] if kind == 'fact labels' else x[4]) for x in extra}))
                classes[(path.split('/')[-1][:-5], kind, subset, deps)] += 1
            else:
                classes[(path.split('/')[-1][:-5], kind, str(problem)[:200])] += 1
print(dict(total))
for key, count in classes.items():
    print(count, key)
