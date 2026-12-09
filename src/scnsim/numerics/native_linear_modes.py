"""Linear-mode leaf of the shared candidate graph: ``K v = ω² C v`` on every node.

The View is the original compiled node basis, so its routed C and K slots are
the original physical stamps relative to ground. C is factored by Cholesky; a
factor that fails is the typed singular-capacitance failure and nothing is
regularized. The zero-frequency count is structural (the inductive islands
that do not reach ground), so no eigenvalue threshold separates zero modes from
the rest; a nonzero mode whose computed eigenvalue is not positive is reported
as unresolved rather than clipped.

The leaf returns one packed real array of shape ``(n + 2, n)``: row 0 holds the
ascending eigenvalues ``ω²`` in rad²/s², row 1 the per-mode backward errors and
rows 2.. the node × mode shapes. Host projection splits it into public fields.
"""
from __future__ import annotations

from .sparse_structure import _block, _dense

CAPACITANCE_NOT_POSITIVE_DEFINITE = 16
NONPOSITIVE_NONZERO_MODE = 17


def compile_linear_modes(view, descriptor):
    count = len(view.node_ids)
    nodes = tuple(range(count))
    c_block, c_slots = _block(view.patterns[0], nodes, nodes)
    k_block, k_slots = _block(view.patterns[1], nodes, nodes)
    zero_modes = descriptor.zero_mode_count

    def value(candidate, prior_status=0):
        import jax.numpy as jnp
        import jax.scipy.linalg as jl
        from .jax_core import first
        model = candidate.views[descriptor.view_index].model
        C = _dense(c_block, model.C[jnp.asarray(c_slots, dtype=jnp.int32)])
        K = _dense(k_block, model.K[jnp.asarray(k_slots, dtype=jnp.int32)])
        factor = jnp.linalg.cholesky(C)
        factored = jnp.all(jnp.isfinite(factor))
        # A failed factor only selects the typed failure; the identity keeps
        # the unused arithmetic below finite and is never published.
        factor = jnp.where(factored, factor, jnp.eye(count, dtype=C.dtype))
        # A = L⁻¹ K L⁻ᵀ is symmetric with the pencil's eigenvalues; v = L⁻ᵀ y
        # then gives vᵀ C v = yᵀ y = 1 for each orthonormal eigenvector y.
        half = jl.solve_triangular(factor, K, lower=True)
        reduced = jl.solve_triangular(factor, half.T, lower=True)
        eigenvalues, vectors = jnp.linalg.eigh(reduced)
        shapes = jl.solve_triangular(factor.T, vectors, lower=False)
        pivot = jnp.argmax(jnp.abs(shapes), axis=0)
        sign = jnp.sign(shapes[pivot, jnp.arange(count)])
        shapes = shapes * jnp.where(sign == 0, 1, sign)
        # Existing ratio-of-maxima backward error, one value per mode.
        numerator = jnp.max(jnp.abs(K @ shapes - (C @ shapes) * eigenvalues), axis=0)
        denominator = jnp.max(jnp.abs(K) @ jnp.abs(shapes)
                              + (jnp.abs(C) @ jnp.abs(shapes)) * jnp.abs(eigenvalues), axis=0)
        residuals = jnp.where(denominator == 0, jnp.where(numerator == 0, 0, jnp.inf),
                              numerator / denominator)
        status = jnp.asarray(prior_status, dtype=jnp.int32)
        status = first(status, ~factored, CAPACITANCE_NOT_POSITIVE_DEFINITE)
        status = first(status, ~jnp.all(eigenvalues[zero_modes:] > 0), NONPOSITIVE_NONZERO_MODE)
        packed = jnp.concatenate((eigenvalues[None, :], residuals[None, :], shapes), axis=0)
        return packed, status
    return value
