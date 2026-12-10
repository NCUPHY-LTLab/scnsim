"""Run ``studies/63-storage-semantics/measure.py`` with three more leaves per certificate list.

    python measure_sited.py <path to measure.py> <output.json> [case-name-prefix ...]

Run it from the repository root, as ``measure.py``. Every summary of
``result.certificates`` (and of an Optimization trial's) gains ``sites`` (the
``site`` of each row, in order), ``unsited_sha`` (the rows without ``site``,
in order) and ``unsited_sorted_sha`` (the same rows sorted). Where ``sha``
differs between two commits these tell a changed ``site`` or a changed row
order from a changed row. Everything else is ``measure.py`` unchanged; the
fresh-process readings run ``measure.py`` itself and lack the extra leaves.
"""
import importlib.util
import json
from pathlib import Path
import sys
from dataclasses import fields, is_dataclass

path = sys.argv.pop(1)
sys.path.insert(0, str(Path(path).resolve().parent))
spec = importlib.util.spec_from_file_location('measure', path)
measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(measure)
_certificates = measure._certificates


def unsited(certificate):
    if is_dataclass(certificate):
        return {f.name: measure.tree(getattr(certificate, f.name)) for f in fields(certificate)
                if f.name != 'site'}
    return measure.tree(certificate)


def certificates(rows):
    row = _certificates(rows)
    row['sites'] = [repr(getattr(certificate, 'site', None)) for certificate in rows]
    row['unsited_sha'] = measure.sha([unsited(certificate) for certificate in rows])
    row['unsited_sorted_sha'] = measure.sha(sorted(
        (unsited(certificate) for certificate in rows),
        key=lambda value: json.dumps(value, sort_keys=True)))
    return row


measure._certificates = certificates
sys.argv[0] = str(Path(path).resolve())
measure.main()
