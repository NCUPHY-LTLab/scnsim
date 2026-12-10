"""The evidence of a checked frame, as its consumers use it.

``checked_native`` returns ``(evidence, values)`` for a complete transformed
function. The evidence holds the certificate of every equation of the frame,
its derivative-availability facts and the checks SCNSim does not own. To a
consumer it is opaque: it is handed to the operations of this module, and to
JAX as a pytree of arrays, and to nothing else.

What a consumer may rely on:

- The evidence is a pytree of arrays. It is an output of ``jax.jit`` and an
  input of a later compiled call, and ``vmap``, ``scan`` and ``lax.map`` stack
  it with their lane axes in front.
- On the host, ``lane`` and ``lane_shapes`` read lanes, ``certificates`` and
  ``availability`` project rows and facts, ``after_completed`` joins the
  evidence of completed root branches to the frame that consumes them, and
  ``raise_foreign`` and ``raise_any_failure`` raise.
- Inside a traced program, ``absent`` is the evidence of a frame that did not
  run and ``any_failed`` tells whether a frame holds a failure of its own.

Not owned here: building a checked frame (``checked_native``), the equation
primitives and their certificates, and the status reducers that decide the
kind, stage and order of a failure.

The evidence is the ``Evidence`` of ``certificate_transport.py``: SCNSim's
ledger of certificates and facts, and JAX's public ``checkify.Error`` of the
checks SCNSim does not own. This module and that one are the only places that
read it.
"""
from __future__ import annotations

import enum

import jax
from jax.experimental import checkify
import numpy as np

from . import certificate_transport


# ---------------------------------------------------------------------------
# Lanes, on the host.
# ---------------------------------------------------------------------------
def lane(evidence, index):
    """The evidence of lane ``index`` of the leading axis, as host arrays."""
    return jax.tree.map(lambda value: np.asarray(value)[index], evidence)


def lane_shapes(evidence) -> tuple[tuple[int, ...], ...]:
    """The lane axes of every entry of ``evidence``, as one shape per entry.

    The entries of a frame that was mapped have the axes of the mapping, in
    order; those of a frame that was not have the shape ``()``. A consumer
    compares them with the locators it is about to attach to the lanes.
    """
    # An entry's failure flag has the lane axes of its frame and no others.
    return tuple(tuple(np.shape(slot.failed)) for slot in evidence.ledger.slots)


# ---------------------------------------------------------------------------
# Inside a traced program.
# ---------------------------------------------------------------------------
def absent(shape):
    """The evidence of a frame that did not run.

    ``shape`` is what ``jax.eval_shape`` returns for the evidence of a checked
    function. No equation and no fact is present in the result, and nothing in
    it has failed.
    """
    return certificate_transport.absent_evidence(shape)


def any_failed(evidence):
    """Whether an equation or a fact of ``evidence`` failed, as a traced boolean.

    A check SCNSim does not own is not counted: the host raises it after the
    call (``raise_foreign``).
    """
    return evidence.ledger.any_failed()


# ---------------------------------------------------------------------------
# Rows and facts, on the host.
# ---------------------------------------------------------------------------
def certificates(evidence, *, basis_kind=None, basis_indices=(), work_index=None,
                 frequency_source_index=None):
    """The certificate rows of ``evidence``, successful equations included.

    A row keeps the lane axes of its frame. Where an equation did not run its
    status is 0, its residual numbers are NaN and ``performed`` is false. The
    locators say which work row, frequency and derivative basis the frame
    belongs to; they are copied onto every row. Rows are in program order and
    ``site`` is a row's position among them (``certificate_transport``).
    """
    return certificate_transport.ledger_certificates(
        evidence.ledger, basis_kind=basis_kind, basis_indices=basis_indices,
        work_index=work_index, frequency_source_index=frequency_source_index)


def availability(evidence):
    """The derivative-availability facts of ``evidence``.

    ``present`` tells where the rule that states a fact ran. Only a fact that
    is present can make a derivative unavailable.
    """
    return certificate_transport.ledger_availability(evidence.ledger)


def after_completed(evidence, completed):
    """The evidence of a frame that continued from the packets of ``completed`` branches.

    ``completed`` holds the evidence each branch's own call returned, in the
    order of the branches. Their rows and facts come before those of the
    frame, and ``site`` counts through all of them. The checks SCNSim does not
    own are the frame's: a branch's were raised when its call returned.
    """
    return certificate_transport.after_completed(evidence, tuple(completed))


# ---------------------------------------------------------------------------
# Raising on the host.
# ---------------------------------------------------------------------------
class FrameKind(enum.Enum):
    """What the caller of ``raise_foreign`` reads from its evidence."""

    # A frame, or lanes of one, read as primal values: only its certificates
    # are read.
    PRIMAL = 'primal'
    # A transformed frame whose projection reads its availability facts too.
    DERIVATIVE = 'derivative'


def raise_foreign(evidence, *, frame: FrameKind) -> None:
    """Raise a failed check that SCNSim does not own, with the check's own message.

    A failed foreign check is raised first, whatever else failed: it means an
    internal invariant broke. The exception is JAX's ``JaxRuntimeError``; in a
    frame with lanes the message is that of the first failing lane. An
    equation failure is evidence and is never raised here: its kind, stage
    and order come from the status reducers of the frame's values. A
    derivative-availability fact is read by the projection of a ``DERIVATIVE``
    frame. A ``PRIMAL`` frame reads no fact, so one that is present and does
    not hold is raised as a ``JaxRuntimeError`` with its reason; no product
    path states a fact in a primal frame.
    """
    if not isinstance(frame, FrameKind):
        raise TypeError('raise_foreign needs the FrameKind of its evidence')
    _raise_failed_foreign_check(evidence)
    if frame is FrameKind.PRIMAL:
        for fact in availability(evidence):
            if np.any(np.asarray(fact.present) & ~np.asarray(fact.available)):
                raise checkify.JaxRuntimeError(fact.reason)


def raise_any_failure(evidence) -> None:
    """Raise the first failure of a frame, an equation failure included.

    For the two frames, both without lanes, whose every failure stops the
    caller: the candidate linearization and the polynomial coefficients of a
    root search. A failed foreign check is raised first. Otherwise the first
    equation or fact in program order that failed is raised. The exception is
    JAX's ``JaxRuntimeError``; an equation's message names its role, status
    and ``site``, a fact's is its reason.
    """
    _raise_failed_foreign_check(evidence)
    for key, slot in evidence.ledger.entries():
        if not np.any(np.asarray(slot.failed)):
            continue
        if isinstance(key, certificate_transport.EquationKey):
            status = np.asarray(slot.values[0])
            raise checkify.JaxRuntimeError(
                f'sparse {key.role} equation status {status} at site {key.site}')
        raise checkify.JaxRuntimeError(key.reason)


def _raise_failed_foreign_check(evidence):
    foreign = evidence.foreign
    if jax.tree.leaves(foreign) and foreign.get() is not None:
        foreign.throw()
