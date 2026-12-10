import json, sys, unittest
sys.path.insert(0, __import__('os').path.dirname(__file__))
sys.path.insert(0, __import__('os').getcwd())
import shadow
shadow.install()
out, names = sys.argv[1], sys.argv[2:]
suite = unittest.defaultTestLoader.loadTestsFromNames(names)
result = unittest.TextTestRunner(verbosity=1).run(suite)
summary = shadow.summary()
summary['tests_run'] = result.testsRun
summary['test_failures'] = [(str(t), e[-1500:]) for t, e in result.failures + result.errors]
summary['skipped'] = len(result.skipped)
json.dump(summary, open(out, 'w'), indent=1, default=repr)
print({k: (v if not isinstance(v, list) else len(v)) for k, v in summary.items()})
