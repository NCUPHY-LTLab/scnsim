"""Whether a group of coupled inductors stores positive energy for every set of currents.

It does exactly when the matrix with ones on its diagonal and the coupling coefficients
elsewhere is positive definite. A short document can couple thousands of inductors, so the
full matrix is never written out: that would cost memory with the square of their number.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable

import numpy as np

# An inductor with more partners than this is left for the dense matrix at the end.
_FEW_PARTNERS = 16


def stores_positive_energy(couplings: Iterable[tuple[str, str, float]]) -> bool:
    """Factorise the coupling matrix and say whether every pivot is positive.

    This is Cholesky factorisation in an order chosen to keep the matrix sparse. The
    inductor with the fewest partners is eliminated first, as in the elimination of a node
    from a circuit. Only a densely coupled remainder, if any, is factorised as a matrix.
    """
    partners = _partners(couplings)
    energy = [1.0] * len(partners)
    waiting = [(len(row), inductor) for inductor, row in enumerate(partners)]
    heapq.heapify(waiting)
    remaining = set(range(len(partners)))
    while waiting:
        count, inductor = heapq.heappop(waiting)
        if inductor not in remaining or count != len(partners[inductor]):
            continue  # an outdated entry; the current one is also in the heap
        if count > _FEW_PARTNERS:
            break
        if not energy[inductor] > 0:
            return False
        remaining.remove(inductor)
        _eliminate(inductor, partners, energy)
        for partner in partners[inductor]:
            heapq.heappush(waiting, (len(partners[partner]), partner))
    return _is_positive_definite(sorted(remaining), partners, energy)


def _partners(couplings: Iterable[tuple[str, str, float]]) -> list[dict[int, float]]:
    """Number the inductors and list, for each one, its coefficient with every partner."""
    numbers: dict[str, int] = {}
    partners: list[dict[int, float]] = []
    for first, second, coefficient in couplings:
        for name in (first, second):
            if name not in numbers:
                numbers[name] = len(numbers)
                partners.append({})
        partners[numbers[first]][numbers[second]] = coefficient
        partners[numbers[second]][numbers[first]] = coefficient
    return partners


def _eliminate(inductor: int, partners: list[dict[int, float]], energy: list[float]) -> None:
    """Let the current of one inductor take its lowest-energy value and update its partners."""
    row = list(partners[inductor].items())
    for index, (first, first_value) in enumerate(row):
        del partners[first][inductor]
        energy[first] -= first_value * first_value / energy[inductor]
        for second, second_value in row[:index]:
            value = partners[first].get(second, 0.0) - first_value * second_value / energy[inductor]
            partners[first][second] = partners[second][first] = value


def _is_positive_definite(remaining: list[int], partners: list[dict[int, float]], energy: list[float]) -> bool:
    place = {inductor: row for row, inductor in enumerate(remaining)}
    matrix = np.zeros((len(remaining), len(remaining)))
    for inductor, row in place.items():
        matrix[row, row] = energy[inductor]
        for partner, value in partners[inductor].items():
            matrix[row, place[partner]] = value
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return False
    return True
