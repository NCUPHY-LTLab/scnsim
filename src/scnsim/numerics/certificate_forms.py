"""The two ways a fact reaches the checked frame without an equation output.

Most certificates leave a compiled program as outputs of SCNSim's equation
primitives. Two kinds of fact have no such output, and the code that states
them uses one of the forms in this module:

- ``derivative_gate`` states, in a derivative rule, whether the derivative of
  one value is available. It returns that value, and the rule goes on with
  the returned value, so the fact travels with the data it is about.
- ``sequential_primal`` maps a scalar primal body (a Newton iteration) lane by
  lane with ``jax.custom_batching.sequential_vmap``, which hides the body from
  the enclosing frame. The body's evidence is attached to the packet the body
  returns, and the enclosing checked frame reads it from there.

Today both forms are backed by the transport in ``native_sparse.py``: the
gate emits exactly the check ``derivative_available`` emits, and the mapped
body is ``checked_sequential_primal`` with its archive. Rows, facts, their
labels and order are the same as before the call sites used these forms. The
last step of Issue 48 gives both forms a body on ``certificate_transport.py``
(``derivative_gate`` and ``certified_sequential_primal``); their callers stay
as they are. A source scan keeps the transport's own names out of every other
module.
"""
from __future__ import annotations


def derivative_gate(value, available, *, dependency, reason):
    """Return ``value`` and state whether its derivative is available.

    Call it in a derivative rule, on a value the rule returns or feeds into
    its tangent equation, and use the returned value: the fact is recorded
    only where the rule ran. ``dependency`` names what the fact is about;
    ``reason`` says why the derivative is unavailable where ``available`` is
    false.
    """
    from .native_sparse import derivative_available
    derivative_available(available, dependency=dependency, reason=reason)
    return value


def sequential_primal(function):
    """Map the scalar primal ``function`` lane by lane and keep its evidence.

    Each lane runs the body on its own, so a Newton loop stops when its own
    lane has converged. The certificates and facts of the body reach the
    enclosing checked frame with their lane axis; a caller outside any checked
    frame gets the packet alone.
    """
    from .native_sparse import checked_sequential_primal
    return checked_sequential_primal(function)
