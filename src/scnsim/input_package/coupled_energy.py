"""Whether a group of coupled inductors stores positive energy for every set of currents.

It does exactly when the matrix with ones on its diagonal and the coupling coefficients
elsewhere is positive definite. A short document can couple thousands of inductors, so the
full matrix is never written out: that would cost memory with the square of their number.

Rounding could make a matrix pass that is not positive definite. The answer is therefore a
proof in one direction, after S. M. Rump, "Verification of positive definiteness", BIT
Numerical Mathematics 46 (2006) 433-452, theorem 2.3 and corollary 2.4: if a factorisation
succeeds after a bound on its own rounding errors was subtracted from the diagonal, then the
original matrix is positive definite. A matrix within that bound of singular is refused.
Rounding depends on the order of the calculation, so that order comes from the names alone.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

# An inductor with more partners than this is left for the dense matrix at the end.
_FEW_PARTNERS = 16

# Rump bounds the error of an entry that takes s updates by (s + 2) * 2**-53, to first order,
# whatever the order of the updates. Dividing by the pivot, as here, instead of by its square
# root needs no more: s subtractions, a product and a quotient. The doubled unit leaves room
# for the higher orders, for underflow, and for rounding in the subtraction of the bound.
_ERROR_PER_OPERATION = 2.0**-52


@dataclass(slots=True)
class _Inductor:
    """One row of the matrix while it is factorised.

    ``updates`` counts the partners eliminated so far, and so bounds the updates of every
    entry in the row. ``operations`` adds up the error bounds, counted in operations, of the
    entries that the row shares with those partners.
    """

    partners: dict[int, float] = field(default_factory=dict)
    energy: float = 1.0
    updates: int = 0
    operations: int = 0


def stores_positive_energy(couplings: Iterable[tuple[str, str, float]]) -> bool:
    """Factorise the coupling matrix and say whether every pivot is certainly positive.

    This is Cholesky factorisation in an order chosen to keep the matrix sparse. The
    inductor with the fewest partners is eliminated first, as in the elimination of a node
    from a circuit. Only a densely coupled remainder, if any, is factorised as a matrix.
    """
    inductors = _coupling_matrix(couplings)
    waiting = [(len(inductor.partners), number) for number, inductor in enumerate(inductors)]
    heapq.heapify(waiting)
    remaining = set(range(len(inductors)))
    while waiting:
        count, number = heapq.heappop(waiting)
        if number not in remaining or count != len(inductors[number].partners):
            continue  # an outdated entry; the current one is also in the heap
        if count > _FEW_PARTNERS:
            break
        remaining.remove(number)
        if not _eliminate(number, inductors):
            return False
        for partner in inductors[number].partners:
            heapq.heappush(waiting, (len(inductors[partner].partners), partner))
    return _is_positive_definite(sorted(remaining), inductors)


def _coupling_matrix(couplings: Iterable[tuple[str, str, float]]) -> list[_Inductor]:
    """Number the inductors and list, for each one, its coefficient with every partner.

    Sorting makes everything that follows the same for every order of the couplings, and of the
    two inductors in each of them.
    """
    ordered = sorted((*sorted((first, second)), coefficient) for first, second, coefficient in couplings)
    numbers: dict[str, int] = {}
    inductors: list[_Inductor] = []
    for first, second, coefficient in ordered:
        for name in (first, second):
            if name not in numbers:
                numbers[name] = len(numbers)
                inductors.append(_Inductor())
        inductors[numbers[first]].partners[numbers[second]] = coefficient
        inductors[numbers[second]].partners[numbers[first]] = coefficient
    return inductors


def _eliminate(number: int, inductors: list[_Inductor]) -> bool:
    """Let the current of one inductor take its lowest-energy value and update its partners.

    Return False when its own energy is not certainly positive.
    """
    eliminated = inductors[number]
    row = list(eliminated.partners.items())
    # Entries that were never updated are exact, so they add no error.
    operations = eliminated.updates + 2 if eliminated.updates else 0
    bound = (eliminated.operations + operations * (len(row) + 1)) * _ERROR_PER_OPERATION
    # The bound of a row is at least the sum of the errors in it. The subtracted bounds and
    # the errors together then form a diagonally dominant matrix, which is never negative.
    pivot = eliminated.energy - bound
    if not pivot > 0:
        return False
    for index, (first, first_value) in enumerate(row):
        partner = inductors[first]
        del partner.partners[number]
        partner.energy -= first_value * first_value / pivot
        partner.updates += 1
        partner.operations += operations
        for second, second_value in row[:index]:
            value = partner.partners.get(second, 0.0) - first_value * second_value / pivot
            partner.partners[second] = inductors[second].partners[first] = value
    return True


def _is_positive_definite(remaining: list[int], inductors: list[_Inductor]) -> bool:
    """Factorise the rows that are left as one dense matrix, with the same proof."""
    if not remaining:
        return True
    place = {number: row for row, number in enumerate(remaining)}
    # One more operation than above, because a library may multiply by a rounded reciprocal.
    operations = max(inductors[number].updates for number in remaining) + len(remaining) + 2
    matrix = np.zeros((len(remaining), len(remaining)))
    for number, row in place.items():
        inductor = inductors[number]
        bound = (inductor.operations + operations * len(remaining)) * _ERROR_PER_OPERATION
        matrix[row, row] = inductor.energy - bound
        for partner, value in inductor.partners.items():
            matrix[row, place[partner]] = value
    try:
        factor = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return False
    # Some libraries carry on after a pivot that is not a number.
    return bool(np.isfinite(np.diagonal(factor)).all())
