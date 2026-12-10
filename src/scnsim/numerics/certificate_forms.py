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

Both are the forms of ``certificate_transport.py``. A source scan keeps the
transport's own names out of every other module that states a fact or maps a
body.
"""
from __future__ import annotations

from . import certificate_transport


def derivative_gate(value, available, *, dependency, reason):
    """Return ``value`` and state whether its derivative is available.

    Call it in a derivative rule, on a value the rule returns or feeds into
    its tangent equation, and use the returned value: the fact is recorded
    only where the rule ran. ``available`` is one boolean. ``dependency``
    names what the fact is about; ``reason`` says why the derivative is
    unavailable where ``available`` is false.
    """
    return certificate_transport.derivative_gate(value, available, dependency=dependency,
                                                 reason=reason)


def sequential_primal(function):
    """Map the scalar primal ``function`` lane by lane and keep its evidence.

    Each lane runs the body on its own, so a Newton loop stops when its own
    lane has converged. The certificates and facts of the body reach the
    enclosing checked frame with their lane axis; a caller outside any checked
    frame gets the packet alone.
    """
    return certificate_transport.certified_sequential_primal(function)
