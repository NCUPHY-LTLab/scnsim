"""Input packages: a circuit and its frequencies in one JSON file, checked before it is solved.

An input package lets another computer solve a circuit without running any uploaded code. Its
content is a circuit document (format ``scnsim.circuit``, version 1) in SI units, and solving
it gives a result document (format ``scnsim.scattering``).

``CircuitRun.write_input_package`` writes such a file. ``check_input_package`` is the only way to
use one: it returns an ``InputPackage`` that can be loaded and solved, or raises an
``InputPackageError`` that lists every problem. The file is treated as data from an untrusted
source: nothing in it is run, and no name in it is used as a file, address or command.

The page "Input packages" in the documentation defines both formats and ``input_id``. Their
JSON Schemas are ``scnsim/_schemas/circuit-v1.schema.json`` and
``scnsim/_schemas/scattering-v1.schema.json``.
"""

from .package import InputPackage, check_input_package
from .problems import InputPackageError, InputPackageProblem, InputPackageSize

__all__ = [
    "InputPackage", "InputPackageError", "InputPackageProblem", "InputPackageSize", "check_input_package",
]
