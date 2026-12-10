"""SCNSim's native sparse equation primitives and the checked frame that certifies them.

Every equation primitive returns its certificate beside its value: a status,
eta, the residual numerator and denominator, and whether the solve was
performed. Its implicit JVP, transpose and batching rules are SCNSim's own;
JAX owns tracing, differentiation and control flow. Native factors belong to
one host call; primitive parameters hold immutable structure, never points
or tapes.

A checked frame brings the certificates of a complete transformed function,
an executed reverse pullback included, out of the compiled program:

- ``checked_native(function)`` returns a function that gives
  ``(evidence, values)``; ``checked_sequential_primal`` maps a scalar Newton
  body lane by lane and keeps its rows. Both are the pass of
  ``certificate_transport.py``.
- ``sparse_certificates`` and ``derivative_availability`` read the rows and
  facts of returned evidence on the host.
- ``register_equation_certificate`` tells the pass how a primitive lays out its
  certificates, and ``equation_lowering`` lowers an equation only after the
  pass has recorded it.
"""
from __future__ import annotations

from functools import partial
from typing import NamedTuple, Any

import numpy as np
import jax
import jax.numpy as jnp
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from .certificate_transport import (
    DerivativeAvailability, SparseCertificate, certified, certified_sequential_primal,
    ledger_availability, ledger_certificates, refuse_unrecorded, register_equation,
)
from .sparse_solve import SolveAux, SolveOutcome, SparseEquation, _host_solve

__all__ = (
    'DerivativeAvailability', 'NativeSparseAux', 'NativeSparseOutcome', 'SparseCertificate',
    'checked_dense_solve', 'checked_native', 'checked_sequential_primal', 'checked_sparse_solve',
    'derivative_availability', 'equation_lowering', 'register_equation_certificate',
    'sparse_certificates',
)


class NativeSparseAux(NamedTuple):
    status: Any
    eta: Any
    residual_numerator: Any
    residual_denominator: Any
    performed: Any  # Equation attempted; false when prior checked failure skips it.


class NativeSparseOutcome(NamedTuple):
    value: Any
    aux: NativeSparseAux


def checked_native(function):
    """Return a function that gives ``(evidence, values)`` for the complete transformed ``function``.

    Pass the complete transformed body, an executed reverse pullback
    included, so that its tangent and adjoint equations are certified too.
    For a mapped wave apply this wrapper to the transformed single frame
    before mapping: each lane then returns its own evidence.
    """
    return certified(function)


def checked_sequential_primal(function):
    """Map the scalar primal ``function`` lane by lane and keep its certificates.

    Each lane runs the body on its own, so a Newton loop stops when its own
    lane has converged. The body's rows reach the enclosing checked frame
    with their lane axis; a caller outside any checked frame gets the packet
    alone.
    """
    return certified_sequential_primal(function)


def sparse_certificates(evidence, *, basis_kind=None, basis_indices=(), work_index=None,
                        frequency_source_index=None) -> tuple[SparseCertificate, ...]:
    """The certificate rows of returned ``evidence``, successful equations included.

    Rows keep the lane axes of their frame. Where an equation did not run its
    status is 0, its residual numbers are NaN and ``performed`` is false. The
    locators say which work row, frequency and derivative basis the frame
    belongs to; they are copied onto every row.
    """
    return ledger_certificates(evidence.ledger, basis_kind=basis_kind, basis_indices=basis_indices,
                               work_index=work_index, frequency_source_index=frequency_source_index)


def derivative_availability(evidence) -> tuple[DerivativeAvailability, ...]:
    """The derivative-availability facts of returned ``evidence``."""
    return ledger_availability(evidence.ledger)


_solve_p = Primitive('scnsim_checked_sparse_equation')
_solve_p.multiple_results = True
_batch_solve_p = Primitive('scnsim_checked_sparse_equation_batch')
_batch_solve_p.multiple_results = True


def _callback(values, rhs, prior, *, equation, stage, mode, role, recorded=False, backend='sparse', derivative_order=0, dependency=(), parameter_ad_depth=0, frequency_jet=False):
    if backend == 'dense':
        return _dense_equation(values, rhs, prior, equation=equation, stage=stage, mode=mode)
    if backend != 'sparse':
        raise ValueError('unknown checked equation backend')
    rd = jnp.empty((), dtype=rhs.dtype).real.dtype
    shape = SolveOutcome(jax.ShapeDtypeStruct(rhs.shape, rhs.dtype),
                         SolveAux(jax.ShapeDtypeStruct((), jnp.int32),
                                  *(jax.ShapeDtypeStruct((), rd) for _ in range(3))))
    result = equation.call_callback(('native', stage, mode, role), _host_solve, shape,
                                    values, rhs, prior, stage=stage, mode=mode)
    return (result.value, *result.aux, prior == 0)



def _dense_equation(values, rhs, prior, *, equation, stage, mode):
    """Small selected-port equation on device with the existing certificate.

    This shares the equation primitive's implicit AD rules and certificate. Only the
    numerical implementation differs: no host callback or sparse factor is
    needed for the already-small port matrix. Prior failure skips the solve.
    """
    n = equation.pattern.shape[0]
    rd = rhs.real.dtype
    inf = jnp.asarray(jnp.inf, dtype=rd)
    def unavailable(code, performed):
        return jnp.zeros_like(rhs), code, inf, inf, inf, performed
    def attempted(_):
        matrix = jnp.zeros(equation.pattern.shape, dtype=values.dtype).at[
            jnp.asarray(equation.pattern.rows), jnp.asarray(equation.pattern.cols)].set(values)
        actual = matrix if mode == 'N' else matrix.T if mode == 'T' else jnp.conj(matrix.T)
        if n == 0:
            zero = jnp.asarray(0, dtype=rd)
            return jnp.zeros_like(rhs), jnp.int32(0), zero, zero, zero, jnp.bool_(True)
        def finite(_):
            x = jnp.linalg.solve(actual, rhs)
            num = jnp.max(jnp.abs(actual @ x - rhs), initial=0)
            den = jnp.max(jnp.abs(actual) @ jnp.abs(x) + jnp.abs(rhs), initial=0)
            eta = jnp.where(jnp.isfinite(num) & jnp.isfinite(den),
                            jnp.where(den == 0, jnp.where(num == 0, 0, inf), num / den), inf)
            tau = jnp.asarray(256 * (n + 1), dtype=rd) * jnp.finfo(rd).eps
            ok = jnp.all(jnp.isfinite(x)) & jnp.isfinite(eta) & (eta <= tau)
            return x, jnp.where(ok, jnp.int32(0), jnp.int32(stage)), eta, num, den, jnp.bool_(True)
        return jax.lax.cond(jnp.all(jnp.isfinite(values)) & jnp.all(jnp.isfinite(rhs)),
                            finite, lambda _: unavailable(jnp.int32(stage), jnp.bool_(True)), None)
    return jax.lax.cond(prior == 0, attempted,
                        lambda _: unavailable(prior, jnp.bool_(False)), None)


_static = ('equation', 'stage', 'mode', 'role', 'recorded', 'backend', 'derivative_order', 'dependency', 'parameter_ad_depth', 'frequency_jet')
_solve_p.def_impl(partial(jax.jit, static_argnames=_static)(_callback))


def _batch_callback(values, rhs, prior, **params):
    if params.get('backend', 'sparse') == 'dense':
        return jax.vmap(lambda av, bv, code: _dense_equation(av, bv, code,
            equation=params['equation'], stage=params['stage'], mode=params['mode']))(values, rhs, prior)
    if params.get('backend', 'sparse') != 'sparse':
        raise ValueError('unknown checked equation backend')
    from .sparse_solve import _host_solve_batch
    rd = jnp.empty((), dtype=rhs.dtype).real.dtype
    size = rhs.shape[0]
    shape = SolveOutcome(jax.ShapeDtypeStruct(rhs.shape, rhs.dtype),
        SolveAux(jax.ShapeDtypeStruct((size,), jnp.int32),
                 *(jax.ShapeDtypeStruct((size,), rd) for _ in range(3))))
    result = params['equation'].call_callback(
        ('native_batch', params['stage'], params['mode'], params['role']),
        _host_solve_batch, shape, values, rhs, prior,
        stage=params['stage'], mode=params['mode'])
    return (result.value, *result.aux, prior == 0)


_batch_solve_p.def_impl(partial(jax.jit, static_argnames=_static)(_batch_callback))


def _abstract(values, rhs, prior, *, equation, stage, mode, role, recorded=False, backend='sparse', derivative_order=0, dependency=(), parameter_ad_depth=0, frequency_jet=False):
    del stage, mode, role, recorded, backend, derivative_order, dependency, parameter_ad_depth
    if values.shape != (len(equation.pattern.rows),):
        raise TypeError('sparse coefficient shape disagrees with declared CSC pattern')
    if rhs.shape[0] != equation.pattern.shape[0] or rhs.ndim not in (1, 2):
        raise TypeError('sparse RHS requires the declared node axis and optional RHS axis')
    if values.dtype != rhs.dtype or prior.shape != () or prior.dtype != np.dtype('int32'):
        raise TypeError('sparse equation operands require one selected dtype and scalar int32 status')
    rd = np.empty((), dtype=rhs.dtype).real.dtype
    return (rhs, ShapedArray((), np.dtype('int32')),
            *(ShapedArray((), rd) for _ in range(3)), ShapedArray((), np.dtype('bool')))


_solve_p.def_abstract_eval(_abstract)
def equation_lowering(function):
    """Lower owned equations in their tracing precision scope, including dense.

    MLIR invokes lower_fun after a caller's Python precision context exits.
    Keeping this local prevents linalg/callback scaffolding recanonicalizing
    selected64 operands; explicit selected32 operands remain selected32.
    Only an equation the certificate pass has recorded is lowered.
    """
    lowered = mlir.lower_fun(function, multiple_results=True)
    def lower(context, *operands, **params):
        with jax.enable_x64(True):
            return lowered(context, *operands, **params)
    return refuse_unrecorded(lower)


mlir.register_lowering(_solve_p, equation_lowering(_callback))


def _batch_abstract(values, rhs, prior, **params):
    size = values.shape[0]
    if rhs.shape[0] != size or prior.shape != (size,):
        raise TypeError('batched equation operands require the same lane axis')
    avals = _abstract(ShapedArray(values.shape[1:], values.dtype),
                      ShapedArray(rhs.shape[1:], rhs.dtype),
                      ShapedArray(prior.shape[1:], prior.dtype), **params)
    return tuple(ShapedArray((size,) + value.shape, value.dtype) for value in avals)


_batch_solve_p.def_abstract_eval(_batch_abstract)
mlir.register_lowering(_batch_solve_p, equation_lowering(_batch_callback))


def _matmul(equation, values, x, mode):
    rows, cols = equation.pattern.rows, equation.pattern.cols
    if mode != 'N':
        rows, cols = cols, rows
    if mode == 'H':
        values = jnp.conj(values)
    weights = values.reshape((len(rows),) + (1,) * (x.ndim - 1))
    return jnp.zeros_like(x).at[jnp.asarray(rows)].add(weights * x[jnp.asarray(cols)])


def _jvp(primals, tangents, *, primitive=_solve_p, **params):
    values, rhs, prior = primals
    values_dot, rhs_dot, _ = map(ad.instantiate_zeros, tangents)
    primal = primitive.bind(values, rhs, prior, **params)
    product = partial(_matmul, params['equation'], mode=params['mode'])
    if primitive is _batch_solve_p:
        product = jax.vmap(product)
    residual = rhs_dot - product(values_dot, primal[0])
    order = params.get('derivative_order', 0) + 1
    tangent_params = dict(params, stage=4, role='tangent' if order == 1 else 'mixed', derivative_order=order)
    tangent = primitive.bind(values, residual, primal[1], **tangent_params)
    # Each equation's certificate is recorded by the certificate pass; their
    # numerical derivatives are not physical observables.
    return primal, (tangent[0], *(ad.Zero(jax.typeof(x).to_tangent_aval()) for x in primal[1:]))


ad.primitive_jvps[_solve_p] = _jvp
ad.primitive_jvps[_batch_solve_p] = partial(_jvp, primitive=_batch_solve_p)


def _transpose(cotangents, values, rhs, prior, *, primitive=_solve_p, **params):
    if ad.is_undefined_primal(values) or ad.is_undefined_primal(prior):
        raise TypeError('sparse transpose requires the primal matrix and checked status')
    if not ad.is_undefined_primal(rhs):
        return None, None, None
    cotangent = cotangents[0]
    if isinstance(cotangent, ad.Zero):
        return None, ad.Zero(rhs.aval), None
    # JAX encodes a complex cotangent bilinearly. The Hermitian real-loss
    # convention is equivalent after conjugating at that external boundary.
    mode = params['mode']
    if mode == 'H':
        values, mode = jnp.conj(values), 'N'
    else:
        mode = 'T' if mode == 'N' else 'N'
    adjoint = primitive.bind(values, cotangent, prior,
                           **dict(params, stage=4, mode=mode, role='adjoint',
                                  derivative_order=max(1, params.get('derivative_order', 0))))
    return None, adjoint[0], None


ad.primitive_transposes[_solve_p] = _transpose
ad.primitive_transposes[_batch_solve_p] = partial(_transpose, primitive=_batch_solve_p)


def _batch(args, axes, **params):
    size = next(value.shape[axis] for value, axis in zip(args, axes)
                if axis is not None)
    operands = tuple(batching.bdim_at_front(value, axis, size)
                     for value, axis in zip(args, axes))
    result = _batch_solve_p.bind(*operands, **params)
    return result, (0,) * len(result)


batching.primitive_batchers[_solve_p] = _batch


def _nested_batch(args, axes, **params):
    size = next(value.shape[axis] for value, axis in zip(args, axes) if axis is not None)
    operands = tuple(batching.bdim_at_front(value, axis, size) for value, axis in zip(args, axes))
    inner = operands[0].shape[1]
    flat = tuple(value.reshape((size * inner,) + value.shape[2:]) for value in operands)
    result = _batch_solve_p.bind(*flat, **params)
    return tuple(value.reshape((size, inner) + value.shape[1:]) for value in result), (0,) * len(result)


batching.primitive_batchers[_batch_solve_p] = _nested_batch


# Finite directional residual equations have a checked forward prerequisite
# that can itself depend on a direction. Reverse consumes the separately
# retained primal prerequisite, never that nonlinear diagnostic as a linear
# coefficient. Both executions retain their actual owned certificates.
_residual_solve_p = Primitive('scnsim_checked_residual_equation')
_residual_solve_p.multiple_results = True
_batch_residual_solve_p = Primitive('scnsim_checked_residual_equation_batch')
_batch_residual_solve_p.multiple_results = True


def _residual_callback(values, rhs, prior, retained_prior, **params):
    del retained_prior
    return _callback(values, rhs, prior, **params)


def _residual_abstract(values, rhs, prior, retained_prior, **params):
    if retained_prior.shape != prior.shape or retained_prior.dtype != prior.dtype:
        raise TypeError('residual equation requires the retained primal status shape/dtype')
    return _abstract(values, rhs, prior, **params)


def _batch_residual_callback(values, rhs, prior, retained_prior, **params):
    del retained_prior  # retained primal prerequisite remains a PE/transpose operand
    return _batch_callback(values, rhs, prior, **params)


def _batch_residual_abstract(*operands, **params):
    size = operands[0].shape[0]
    result = _residual_abstract(*(ShapedArray(value.shape[1:], value.dtype)
                                  for value in operands), **params)
    return tuple(ShapedArray((size,) + value.shape, value.dtype) for value in result)


for primitive, callback, abstract in (
        (_residual_solve_p, _residual_callback, _residual_abstract),
        (_batch_residual_solve_p, _batch_residual_callback, _batch_residual_abstract)):
    primitive.def_impl(partial(jax.jit, static_argnames=_static)(callback))
    primitive.def_abstract_eval(abstract)
    mlir.register_lowering(primitive, equation_lowering(callback))


def _residual_jvp(primals, tangents, *, primitive=_residual_solve_p, **params):
    depth = params.get('parameter_ad_depth', 0)
    if depth >= 2:
        raise TypeError('finite equation jet supports two parameter directions, not third parameter derivatives')
    values, rhs, prior, retained_prior = primals
    values_dot, rhs_dot, _, _ = map(ad.instantiate_zeros, tangents)
    primal = primitive.bind(*primals, **params)
    product = partial(_matmul, params['equation'], mode=params['mode'])
    if primitive is _batch_residual_solve_p:
        product = jax.vmap(product)
    residual = rhs_dot - product(values_dot, primal[0])
    order = params.get('derivative_order', 0) + 1
    tangent = primitive.bind(values, residual, primal[1], retained_prior,
        **dict(params, stage=4, role='tangent' if order == 1 else 'mixed',
               derivative_order=order, parameter_ad_depth=depth + 1, frequency_jet=False))
    return primal, (tangent[0], *(ad.Zero(jax.typeof(value).to_tangent_aval())
                                   for value in primal[1:]))


def _residual_transpose(cotangents, values, rhs, prior, retained_prior,
                        *, primitive=_residual_solve_p, **params):
    # Forward `prior` still controls the original performed/skip status and
    # keeps its own certificate. There is no forward tangent execution to
    # substitute for an adjoint's own primal prerequisite in reverse mode.
    solve = _batch_solve_p if primitive is _batch_residual_solve_p else _solve_p
    bars = _transpose(cotangents, values, rhs, retained_prior, primitive=solve, **params)
    return bars[0], bars[1], None, None


def _residual_batch(operands, axes, **params):
    size = next(value.shape[axis] for value, axis in zip(operands, axes) if axis is not None)
    values = tuple(batching.bdim_at_front(value, axis, size) for value, axis in zip(operands, axes))
    result = _batch_residual_solve_p.bind(*values, **params)
    return result, (0,) * len(result)


def _residual_nested_batch(operands, axes, **params):
    size = next(value.shape[axis] for value, axis in zip(operands, axes) if axis is not None)
    values = tuple(batching.bdim_at_front(value, axis, size) for value, axis in zip(operands, axes))
    inner = values[0].shape[1]
    flat = tuple(value.reshape((size * inner,) + value.shape[2:]) for value in values)
    result = _batch_residual_solve_p.bind(*flat, **params)
    return tuple(value.reshape((size, inner) + value.shape[1:]) for value in result), (0,) * len(result)


ad.primitive_jvps[_residual_solve_p] = _residual_jvp
ad.primitive_jvps[_batch_residual_solve_p] = partial(_residual_jvp, primitive=_batch_residual_solve_p)
ad.primitive_transposes[_residual_solve_p] = _residual_transpose
ad.primitive_transposes[_batch_residual_solve_p] = partial(_residual_transpose, primitive=_batch_residual_solve_p)
batching.primitive_batchers[_residual_solve_p] = _residual_batch
batching.primitive_batchers[_batch_residual_solve_p] = _residual_nested_batch


def register_equation_certificate(primitive, *, value_count, certificate_groups=()):
    """Register an owned single equation or finite first/mixed equation jet.

    Grouped outputs start with all logical value representation channels, then
    five arrays per ORDERED equation: status, eta, numerator, denominator and
    performed. Each group is an equation of its own with its own certificate
    row. ``None`` metadata inherits the original bind parameter.
    ``derivative``/``next`` denote the next implicit equation role/order.
    Registration stores only finite primitive/schema metadata, never points,
    coefficients, factors, callbacks or derivative tapes.
    """
    register_equation(primitive, value_count=value_count, certificate_groups=certificate_groups)


register_equation_certificate(_solve_p, value_count=1)
register_equation_certificate(_batch_solve_p, value_count=1)
register_equation_certificate(_residual_solve_p, value_count=1)
register_equation_certificate(_batch_residual_solve_p, value_count=1)


def checked_sparse_solve(equation: SparseEquation, values, rhs, *, stage=3,
                         prior_status=0, mode='N', role='primal', derivative_order=0, dependency=()) -> NativeSparseOutcome:
    """Array-only equation; selected precision is the caller's explicit scope."""
    if mode not in ('N', 'T', 'H'):
        raise ValueError('sparse solve mode must be N, T or H')
    dtype = jnp.result_type(values, rhs)
    result = _solve_p.bind(jnp.asarray(values, dtype=dtype), jnp.asarray(rhs, dtype=dtype),
                           jnp.asarray(prior_status, dtype=jnp.int32),
                           equation=equation, stage=stage, mode=mode, role=role, derivative_order=derivative_order, dependency=dependency)
    return NativeSparseOutcome(result[0], NativeSparseAux(*result[1:]))


def checked_dense_solve(equation: SparseEquation, matrix, rhs, *, stage, prior_status=0, mode='N',
                        role='primal', derivative_order=0, dependency=()):
    """Small dense equation using the SAME native implicit rules and certificate.

    The immutable equation pattern must enumerate every matrix entry in CSC
    order. The caller supplies its existing small-port structural equation.
    """
    dtype = jnp.result_type(matrix, rhs)
    matrix, rhs = jnp.asarray(matrix, dtype=dtype), jnp.asarray(rhs, dtype=dtype)
    values = matrix[jnp.asarray(equation.pattern.rows), jnp.asarray(equation.pattern.cols)]
    result = _solve_p.bind(values, rhs, jnp.asarray(prior_status, dtype=jnp.int32),
                           equation=equation, stage=stage, mode=mode, role=role,
                           derivative_order=derivative_order, dependency=dependency, backend='dense')
    return NativeSparseOutcome(result[0], NativeSparseAux(*result[1:]))


# Install finite jet rules after the shared primitive and certificate boundary
# exist. The module contains only static rules, never operation/candidate state.
from . import native_equation_jet as _native_equation_jet
