"""Read JSON text strictly, without losing what an ordinary parser hides.

Python's parser keeps the last of two fields with the same name, accepts NaN, refuses or
slowly converts very long integers, rounds large whole numbers written like ``1e23``, and turns
very small numbers into 0. A document from another system needs a plain answer in each case.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from decimal import Decimal

# Every finite float is below 1.8e308, so a longer integer can never become one.
_LONGEST_INTEGER = 310


class NotJson(ValueError):
    """The text is not one JSON document; the message says why."""


class JsonObject(dict[str, object]):
    """One JSON object without the fields that were written more than once, whose names it remembers.

    Nobody can tell which of the values was meant, while the other fields remain readable.
    """

    __slots__ = ("repeated",)

    def __init__(self, pairs: list[tuple[str, object]]) -> None:
        super().__init__(pairs)
        self.repeated: tuple[str, ...] = ()
        if len(self) != len(pairs):
            counts = Counter(name for name, _ in pairs)
            self.repeated = tuple(name for name, count in counts.items() if count > 1)
            for name in self.repeated:
                del self[name]


def parse_json(content: bytes) -> object:
    """Parse JSON in UTF-8.

    Every whole number comes back as an ``int``, however it is spelled, and every other
    number as a ``float``. An infinite float stands for a number too large for one, and
    ``math.nan`` for a number that is not 0 but would become 0.
    """
    try:
        return json.loads(
            content.decode("utf-8"),
            object_pairs_hook=JsonObject, parse_int=_integer, parse_float=_decimal, parse_constant=_refuse_constant,
        )
    except UnicodeDecodeError as error:
        raise NotJson(f"the bytes are not UTF-8: {error.reason} at byte {error.start}") from error
    except json.JSONDecodeError as error:
        raise NotJson(f"{error.msg} at line {error.lineno}, column {error.colno}") from error
    except RecursionError as error:
        raise NotJson("lists or objects are nested too deeply") from error


def _integer(digits: str) -> int | float:
    """Convert a number written with digits alone."""
    if len(digits) > _LONGEST_INTEGER:
        return math.inf
    value = int(digits)
    try:
        float(value)  # rounds like a number with an exponent, so both are too large from the same value on
    except OverflowError:
        return math.inf
    return value


def _decimal(text: str) -> int | float:
    """Convert a number written with a point or an exponent."""
    value = float(text)
    if value == 0:
        mantissa = text.lower().partition("e")[0]
        return math.nan if mantissa.strip("-0.") else value
    # The exact value is only expanded when it is known to have at most 309 digits.
    if math.isinf(value):
        return value
    exact = Decimal(text)
    return int(exact) if exact == exact.to_integral_value() else value


def _refuse_constant(name: str) -> object:
    raise NotJson(f"{name} is not a JSON number")
