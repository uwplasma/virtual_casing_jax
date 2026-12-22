"""The dense polar interpolation gives the gather's values and derivatives.

On CPU the singular correction now interpolates the patch to the polar nodes
with one matrix product instead of a gather, because XLA CPU runs the gather
and its reverse-mode scatter-add on a single thread.  Both are the same linear
map, so values and gradients agree to rounding.
"""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from virtual_casing_jax import VirtualCasingJAX, testdata
from virtual_casing_jax.integrals import (
    _resolve_interp_block_size,
    laplace_dx_u_eval_singular,
    laplace_fxd2_u_eval_singular,
    laplace_fxd_u_eval_singular,
)
from virtual_casing_jax.singular_quadrature import precompute_singular
from virtual_casing_jax.surface_ops import grad2d

_NT, _NP, _DIG = 8, 8, 3


def _surface(nt=4 * _NT, npol=4 * _NP):
    X = testdata.surface_coordinates(
        1, False, nt, npol, surf_type=testdata.SurfType.RotatingEllipseNarrow)
    return jnp.asarray(X)


def test_auto_interpolation_is_dense_on_cpu_only():
    assert _resolve_interp_block_size("auto", 2048, "b") == (
        "dense" if jax.default_backend() == "cpu" else 64)
    assert _resolve_interp_block_size("dense", 2048, "gradb") == "dense"
    assert _resolve_interp_block_size(None, 2048, "b") is None
    assert _resolve_interp_block_size(16, 2048, "b") == 16


@pytest.mark.parametrize("kernel, density_shape", [
    (laplace_fxd_u_eval_singular, (4,)),
    (laplace_dx_u_eval_singular, ()),
    (laplace_fxd2_u_eval_singular, ()),
])
def test_dense_interpolation_matches_gather(kernel, density_shape):
    X = _surface()
    dX = grad2d(X, X.shape[1], X.shape[2])
    rng = np.random.default_rng(3)
    density = jnp.asarray(rng.normal(size=density_shape + X.shape[1:]))
    outs = {
        mode: np.asarray(kernel(X, dX, density, _NT, _NP, 1, digits=_DIG,
                                target_chunk_size=16, interp_block_size=mode))
        for mode in (None, 32, "dense")
    }
    scale = np.max(np.abs(outs[None]))
    for mode in (32, "dense"):
        np.testing.assert_allclose(outs[mode], outs[None], rtol=0, atol=1e-10 * scale)


def test_dense_interpolation_with_float32_patch_is_as_accurate_as_the_gather():
    X = _surface()
    dX = grad2d(X, X.shape[1], X.shape[2])
    density = jnp.asarray(np.random.default_rng(4).normal(size=(4,) + X.shape[1:]))

    def run(mode, patch_dtype):
        return np.asarray(laplace_fxd_u_eval_singular(
            X, dX, density, _NT, _NP, 1, digits=_DIG, target_chunk_size=16,
            interp_block_size=mode, patch_dtype=patch_dtype))

    reference = run(None, None)
    gather_error = np.max(np.abs(run(None, jnp.float32) - reference))
    dense_error = np.max(np.abs(run("dense", jnp.float32) - reference))
    assert dense_error <= gather_error


def test_dense_interpolation_gradient_matches_gather_and_finite_differences():
    X = _surface(_NT, _NP)
    B0 = X * 0.02 + jnp.array([0.1, -0.02, 0.05])[:, None, None]

    def vc(Xv):
        out = VirtualCasingJAX()
        out.setup(_DIG, 1, False, _NT, _NP, Xv, _NT, _NP, _NT, _NP)
        return out

    plan = vc(X).plan_precision(digits=_DIG)

    def loss(Xv, mode):
        B = vc(Xv).compute_internal_B(B0, digits=_DIG, precision=plan, interp_block_size=mode)
        return jnp.sum(B ** 2)

    g_dense = np.asarray(jax.grad(loss)(X, "dense"))
    g_gather = np.asarray(jax.grad(loss)(X, None))
    np.testing.assert_allclose(g_dense, g_gather, rtol=0, atol=1e-10 * np.max(np.abs(g_gather)))

    i = (0, _NT // 2, _NP // 2)
    h = 1e-5
    fd = (float(loss(X.at[i].add(h), "dense")) - float(loss(X.at[i].add(-h), "dense"))) / (2 * h)
    assert abs(g_dense[i] - fd) <= 1e-4 * (abs(fd) + 1.0)


_PATCH = 16
_WIDE = [
    (laplace_fxd_u_eval_singular, (4,)),
    (laplace_fxd_u_eval_singular, ()),
    (laplace_dx_u_eval_singular, ()),
    (laplace_fxd2_u_eval_singular, ()),
]


def _wide_patch_field(kernel, mode, nt=64, npol=64):
    def field(X, density):
        return kernel(X, grad2d(X, nt, npol), density, _NT, _NP, 1, patch_dim0=_PATCH,
                      target_chunk_size=16, interp_block_size=mode)
    return field


@pytest.mark.parametrize("kernel, density_shape", _WIDE)
def test_gather_matches_dense_in_value_jvp_and_vjp_at_a_wide_patch(kernel, density_shape):
    # The gathers sum the polar nodes' part against the densities interpolated to the
    # polar nodes, the dense mode maps the polar kernel onto the patch grid: the same
    # linear map, so values and both derivative directions agree to rounding.
    X = _surface(64, 64)
    rng = np.random.default_rng(5)
    density = jnp.asarray(rng.normal(size=density_shape + X.shape[1:]))
    X_dot = jnp.asarray(rng.normal(size=X.shape)) * 1e-3
    density_dot = jnp.asarray(rng.normal(size=density.shape))

    results = {}
    for mode in (64, None, "dense"):
        field = _wide_patch_field(kernel, mode)
        out, out_dot = jax.jvp(field, (X, density), (X_dot, density_dot))
        _, pullback = jax.vjp(field, X, density)
        cotangent = jnp.asarray(np.random.default_rng(6).normal(size=out.shape))
        results[mode] = (out, out_dot) + pullback(cotangent)
    for mode in (64, None):
        for gather, dense in zip(results[mode], results["dense"]):
            dense = np.asarray(dense)
            np.testing.assert_allclose(np.asarray(gather), dense, rtol=0, atol=1e-10 * np.max(np.abs(dense)))


def _array_shapes(jaxpr):
    """Shapes of every array a program computes, its nested programs' included."""
    shapes = set()
    for eqn in jaxpr.eqns:
        shapes |= {v.aval.shape for v in eqn.outvars}
        for param in jax.tree_util.tree_leaves(eqn.params, is_leaf=lambda p: hasattr(p, "eqns") or hasattr(p, "jaxpr")):
            inner = getattr(param, "jaxpr", param)
            if hasattr(inner, "eqns"):
                shapes |= _array_shapes(inner)
    return shapes


@pytest.mark.parametrize("kernel, density_shape", _WIDE)
@pytest.mark.parametrize("mode, dtype, dense", [
    (64, "float64", False), (None, "float64", False), ("dense", "float64", True),
    (64, "float32", True), (None, "float32", True),
])
def test_gathers_form_no_dense_matrix_in_float64(kernel, density_shape, mode, dtype, dense):
    # A sum all in float32 keeps the dense product and the whole gather, which are faster there. In
    # float64 no mode gathers whole stencils: that would hold 144 values per node, field and target.
    ntrg = 16  # targets per chunk
    X = _surface(64, 64).astype(dtype)
    density = jnp.ones(density_shape + X.shape[1:], dtype)
    order = 1
    if kernel is laplace_fxd2_u_eval_singular:
        order = inspect.signature(kernel).parameters["hedgehog_order"].default
    precomp = precompute_singular(_PATCH, int(1.6 * _PATCH), order)

    def field(X, density):
        return kernel(X, grad2d(X, 64, 64), density, _NT, _NP, 1, patch_dim0=_PATCH, target_chunk_size=ntrg,
                      interp_block_size=mode, pou_dtype=dtype)

    shapes = _array_shapes(jax.make_jaxpr(field)(X, density).jaxpr)
    assert ((precomp.npolar, precomp.ngrid) in shapes) is dense
    whole = ntrg * precomp.npolar * 144
    fields = (3, 6, density_shape[0] if density_shape else 1)  # the coordinates, their derivatives, the densities
    gathers_whole = bool({n * whole for n in fields} & {int(np.prod(shape)) for shape in shapes})
    assert gathers_whole is (mode is None and dtype == "float32")
