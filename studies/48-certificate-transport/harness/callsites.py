"""Record which call sites of the evidence interface the tests execute.

    python callsites.py <out.json> <unittest names...>

A call site is a call ``frame_evidence.<operation>(...)`` in a product module
(every module of the installed ``scnsim`` package except ``frame_evidence``
itself). The script finds them in the sources, then runs the tests with
``sys.monitoring`` line events on exactly the lines where those statements
start, and writes every call site with the number of times it ran. Merge the
outputs of several runs by summing ``runs`` per site.
"""
import ast
import json
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, os.getcwd())

import scnsim

PACKAGE = Path(scnsim.__file__).parent


def call_sites():
    """{(absolute path, statement line): description} of every interface call."""
    sites = {}
    for path in sorted(PACKAGE.rglob('*.py')):
        relative = path.relative_to(PACKAGE).as_posix()
        if relative == 'numerics/frame_evidence.py':
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for statement in ast.walk(tree):
            if not isinstance(statement, ast.stmt):
                continue
            # A compound statement starts with its header; its body holds
            # statements of their own.
            if isinstance(statement, (ast.If, ast.While)):
                parts = [statement.test]
            elif isinstance(statement, ast.For):
                parts = [statement.iter]
            elif isinstance(statement, ast.With):
                parts = [item.context_expr for item in statement.items]
            elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Try)):
                parts = []
            else:
                parts = [statement]
            for node in (node for part in parts for node in ast.walk(part)):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == 'frame_evidence'):
                    key = (str(path), statement.lineno)
                    sites.setdefault(key, []).append(f'{relative}:{node.lineno} {node.func.attr}')
    return sites


SITES = call_sites()
TARGETS = {}
for (path, line) in SITES:
    TARGETS.setdefault(path, set()).add(line)
HITS = {key: 0 for key in SITES}
TOOL = sys.monitoring.PROFILER_ID if hasattr(sys.monitoring, 'PROFILER_ID') else 2


def on_line(code, line):
    lines = TARGETS.get(code.co_filename)
    if lines is None or line not in lines:
        return sys.monitoring.DISABLE
    HITS[(code.co_filename, line)] += 1
    return None


sys.monitoring.use_tool_id(TOOL, 'scnsim-callsites')
sys.monitoring.register_callback(TOOL, sys.monitoring.events.LINE, on_line)
sys.monitoring.set_events(TOOL, sys.monitoring.events.LINE)

if __name__ == '__main__':
    out, names = sys.argv[1], sys.argv[2:]
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    sys.monitoring.set_events(TOOL, 0)
    rows = [{'site': ' | '.join(SITES[key]), 'runs': HITS[key]} for key in sorted(SITES)]
    with open(out, 'w') as handle:
        json.dump({'tests_run': result.testsRun,
                   'failures': [str(test) for test, _ in result.failures + result.errors],
                   'sites': rows}, handle, indent=1)
    print(sum(row['runs'] > 0 for row in rows), 'of', len(rows), 'call sites ran')
