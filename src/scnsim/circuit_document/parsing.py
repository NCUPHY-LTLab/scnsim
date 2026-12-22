"""Read JSON text strictly, without losing what an ordinary parser hides.

Python's parser keeps the last of two fields with the same name, accepts NaN, and refuses
or slowly converts very long integers. A document from another system needs a plain answer
in each case.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter

# Every finite float is below 1.8e308, so a longer integer can never become one.
_LONGEST_INTEGER = 310


class NotJson(ValueError):
    """The text is not one JSON document; the message says why."""


class JsonObject(dict[str, object]):
    """One JSON object that remembers the names of fields written more than once."""

    __slots__ = ("repeated",)

    def __init__(self, pairs: list[tuple[str, object]]) -> None:
        super().__init__(pairs)
        self.repeated: tuple[str, ...] = ()
        if len(self) != len(pairs):
            counts = Counter(name for name, _ in pairs)
            self.repeated = tuple(name for name, count in counts.items() if count > 1)


def parse_json(text: str | bytes) -> object:
    """Parse JSON text; every number that comes back is a float or fits in one."""
    if not isinstance(text, (str, bytes)):
        raise TypeError(
            "a circuit document is JSON text (str, or bytes in UTF-8); "
            "a parsed object has already lost repeated fields"
        )
    try:
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        return json.loads(
            text, object_pairs_hook=JsonObject, parse_int=_integer, parse_constant=_refuse_constant
        )
    except UnicodeDecodeError as error:
        raise NotJson(f"the bytes are not UTF-8: {error.reason} at byte {error.start}") from error
    except json.JSONDecodeError as error:
        raise NotJson(f"{error.msg} at line {error.lineno}, column {error.colno}") from error
    except RecursionError as error:
        raise NotJson("lists or objects are nested too deeply") from error


def _integer(digits: str) -> int | float:
    """Convert one integer; one too large for a float becomes infinity, which no field accepts."""
    if len(digits) > _LONGEST_INTEGER:
        return math.inf
    value = int(digits)
    return value if abs(value) <= sys.float_info.max else math.inf


def _refuse_constant(name: str) -> object:
    raise NotJson(f"{name} is not a JSON number")
