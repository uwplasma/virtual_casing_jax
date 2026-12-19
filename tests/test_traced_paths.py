"""jax.grad through the paths that take a discrete choice from traced data."""

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_offsurface_level_choice import _rotating_ellipse

from virtual_casing_jax import (
    OffsurfaceConvergenceError,
    VirtualCasingJAX,
    error_estimate,
    functional,
    integrals,
    testdata,
)
from virtual_casing_jax.surface_ops import grad2d, resample

# (nfp, half_period, nt): a full torus and half a field period of a two-period one
SURFACES = pytest.mark.parametrize(
    "nfp, half_period, nt", [(1, False, 8), (2, True, 4)], ids=["full", "half_period"]
)


def _surface(nfp=1, half_period=False, nt=8):
    x = testdata.surface_coordinates(
        nfp, half_period, nt, 8, surf_type=testdata.SurfType.RotatingEllipseNarrow
    )
    x = jnp.asarray(x)
    return x, x * 0.02 + jnp.array([0.1, -0.02, 0.05])[:, None, None]


X, B0 = _surface()


def _weights(shape):
    return jnp.cos(jnp.arange(np.prod(shape), dtype=float)).reshape(shape)


def _vc(x=X, nfp=1, half_period=False):
    nt = x.shape[1]
    vc = VirtualCasingJAX()
    vc.setup(3, nfp, half_period, nt, 8, x, nt, 8, nt, 8)
    return vc


def _check_fd(f, x, grad, rtol):
    """Central differences at two steps; the better one must match ``grad``."""
    v = jnp.asarray(np.random.default_rng(0).standard_normal(x.shape))
    ad = float(jnp.vdot(grad, v))
    errors = [
        abs((float(f(x + h * v)) - float(f(x - h * v))) / (2 * h) - ad) / abs(ad)
        for h in (1e-3, 1e-5)
    ]
    assert np.isfinite(ad) and min(errors) < rtol, errors


@SURFACES
def test_automatic_precision_differentiates_in_the_surface(nfp, half_period, nt):
    x, b0 = _surface(nfp, half_period, nt)

    def internal(x, **kw):
        field = _vc(x, nfp, half_period).compute_internal_B(b0, **kw)
        return jnp.sum(_weights(field.shape) * field)

    grad = jax.grad(internal)(x)
    plan = _vc(x, nfp, half_period).plan_precision()
    explicit = jax.grad(lambda x: internal(x, precision=plan))(x)
    np.testing.assert_allclose(grad, explicit, rtol=1e-12, atol=1e-14)
    _check_fd(internal, x, grad, 1e-6)
    with pytest.raises(jax.errors.ConcretizationTypeError, match="plan_precision"):
        jax.jit(internal)(x)


@SURFACES
def test_functional_patch_size_is_chosen_under_grad(nfp, half_period, nt):
    x, b0 = _surface(nfp, half_period, nt)
    plan = _vc(x, nfp, half_period).plan_precision()
    sizes = {"surf_nt": nt, "src_nt": nt, "trg_nt": nt, "quad_nt": plan.quad_nt}
    sizes |= {"surf_np": 8, "src_np": 8, "trg_np": 8, "quad_np": plan.quad_np}

    def external(x, patch_dim0=None):
        field = functional.compute_external_B_functional(
            x,
            b0,
            digits=3,
            nfp=nfp,
            half_period=half_period,
            patch_dim0=patch_dim0,
            **sizes,
        )
        return jnp.sum(_weights(field.shape) * field)

    grad = jax.grad(external)(x)
    explicit = jax.grad(lambda x: external(x, plan.patch_dim0))(x)
    np.testing.assert_array_equal(grad, explicit)
    _check_fd(external, x, grad, 1e-6)
    with pytest.raises(jax.errors.ConcretizationTypeError, match="patch_dim0"):
        jax.jit(external)(x)


@pytest.mark.parametrize(
    "evaluate, rtol",
    [
        (integrals.laplace_fxd_u_eval_singular, 1e-6),
        (integrals.laplace_dx_u_eval_singular, 1e-6),
        (integrals.laplace_fxd2_u_eval_singular, 3e-5),
    ],
    ids=["fxd_u", "dx_u", "fxd2_u"],
)
def test_singular_evaluators_choose_patch_and_orientation_under_grad(evaluate, rtol):
    def value(x, **kw):
        q = resample(x, 8, 8, 16, 16)
        density = jnp.cos(q[0]) + 0.3 * q[2]
        out = evaluate(q, grad2d(q, 16, 16), density, 8, 8, 1, digits=3, **kw)
        return jnp.sum(_weights(out.shape) * out)

    grad = jax.grad(value)(X)
    q = resample(X, 8, 8, 16, 16)
    patch_dim0 = integrals._patch_dim_from_geom(grad2d(q, 16, 16), 16, 16, 3)
    orient = integrals._raw_orientation(grad2d(q, 16, 16), q)
    explicit = jax.grad(lambda x: value(x, patch_dim0=patch_dim0, orient=orient))(X)
    np.testing.assert_array_equal(grad, explicit)
    # inside jit the orientation stays a traced constant
    jitted = jax.jit(jax.grad(lambda x: value(x, patch_dim0=patch_dim0)))(X)
    scale = float(jnp.max(jnp.abs(grad)))
    np.testing.assert_allclose(jitted, grad, rtol=1e-10, atol=1e-12 * scale)
    _check_fd(value, X, grad, rtol)
    with pytest.raises(jax.errors.ConcretizationTypeError, match="patch_dim0"):
        jax.jit(value)(X)


OFFSURFACE = {
    "B": lambda vc, x, levels: vc.compute_external_B_offsurf(
        B0, X_trg=x, max_levels=levels
    ),
    "gradB": lambda vc, x, levels: vc.compute_external_gradB_offsurf(
        B0, X_trg=x, max_levels=levels, adaptive=True
    ),
}


@pytest.mark.parametrize("quantity", sorted(OFFSURFACE))
def test_adaptive_offsurface_loop_differentiates_and_reports_failure(quantity):
    vc, evaluate = _vc(), OFFSURFACE[quantity]
    targets = jnp.stack([X[0] * 3.0, X[1] * 3.0, X[2]])[:, :2, :3]

    def field(x):
        out = evaluate(vc, x, 3)
        return jnp.sum(_weights(out.shape) * out)

    grad = jax.grad(field)(targets)
    _check_fd(field, targets, grad, 1e-8)
    jitted = jax.jit(jax.grad(field))(targets)
    np.testing.assert_allclose(jitted, grad, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(jax.jit(field)(targets), field(targets), rtol=1e-13)

    near = jnp.stack([X[0] * 1.02, X[1] * 1.02, X[2]])[:, :1, :2]

    def unconverged(x):
        return jnp.sum(evaluate(vc, x, 1))

    with pytest.raises(OffsurfaceConvergenceError, match="did not converge"):
        jax.grad(unconverged)(near)
    assert np.isnan(jax.jit(unconverged)(near))


def _series():
    gamma = _rotating_ellipse(16, 24, 3, tangent_field=True).gamma
    return error_estimate.boundary_series_from_gamma(gamma, 3)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_kst_error_estimate_differentiates_in_the_targets(order):
    series = _series()
    points = jnp.array([[1.45, 0.10, 0.05], [0.2, 1.42, -0.1]])

    def estimate(p):
        return error_estimate.kst_error_estimate(series, p, (16, 24), order, 1.0)

    values, pullback = jax.vjp(estimate, points)
    np.testing.assert_array_equal(values, estimate(np.asarray(points)))
    (grad,) = pullback(jnp.ones_like(values))
    _check_fd(lambda p: jnp.sum(estimate(p)), points, grad, 1e-7)
    jitted = jax.jit(jax.grad(lambda p: jnp.sum(estimate(p))))(points)
    np.testing.assert_allclose(jitted, grad, rtol=1e-10)
    far = jnp.array([[1e4, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.all(np.isfinite(jax.grad(lambda p: jnp.sum(estimate(p)))(far)))


def test_kst_error_estimate_flags_have_zero_derivative(monkeypatch):
    # A low exponent cap pins roots at the ceiling: the far target is reported
    # as 0, the near one as inf, the third keeps a finite estimate.
    monkeypatch.setattr(error_estimate, "_EXPONENT_CAP", 3.0)
    series = _series()
    points = jnp.array([[1e4, 0.0, 0.0], [1.45, 0.10, 0.05], [1.3, 0.0, 0.0]])

    def estimate(p):
        return error_estimate.kst_error_estimate(series, p, (16, 24), 0, 1.0)

    values = estimate(np.asarray(points))
    assert values[0] == 0.0 and np.isposinf(values[1]) and np.isfinite(values[2])
    for grad in (
        jax.grad(lambda p: jnp.sum(estimate(p)[:2]))(points),
        jax.jit(jax.grad(lambda p: jnp.sum(estimate(p)[:2])))(points),
    ):
        np.testing.assert_array_equal(grad, np.zeros_like(points))
    grad = jax.grad(lambda p: jnp.sum(estimate(p)))(points)
    np.testing.assert_array_equal(grad[:2], np.zeros((2, 3)))
    _check_fd(lambda p: estimate(p)[2], points, grad, 1e-7)


def test_sharded_targets_and_surface_differentiate_like_the_unsharded_field():
    code = """
from dataclasses import replace
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from virtual_casing_jax import ExteriorFieldConfig, VirtualCasingExteriorField
from test_offsurface_level_choice import _rotating_ellipse
from test_traced_paths import _check_fd
assert len(jax.devices()) == 2
surface = _rotating_ellipse(16, 24, 3, tangent_field=True)
points = jnp.array([[1.45, 0.10, 0.05], [0.2, 1.42, -0.1], [-1.44, 0.2, 0.0]])
weight = jnp.cos(jnp.arange(points.size)).reshape(points.shape)
def field(stretch):
    scale = jnp.array([1.0, 1.0, 1.0 + stretch])[:, None, None]
    data = replace(surface, gamma=surface.gamma * scale)
    return VirtualCasingExteriorField(data, ExteriorFieldConfig(digits=4))
def sharded(stretch, p):
    return jnp.sum(weight * field(stretch).B_xyz_sharded(p))
def unsharded(stretch, p):
    return jnp.sum(weight * field(stretch).B_xyz(p))
zero = jnp.asarray(0.0)
grads = jax.grad(sharded, argnums=(0, 1))(zero, points)
expected = jax.grad(unsharded, argnums=(0, 1))(zero, points)
np.testing.assert_allclose(grads[1], expected[1], rtol=1e-13, atol=1e-15)
np.testing.assert_allclose(grads[0], expected[0], rtol=1e-14)
jitted = jax.jit(jax.grad(sharded, argnums=(0, 1)))(zero, points)
np.testing.assert_allclose(jitted[0], grads[0], rtol=1e-13)
np.testing.assert_allclose(jitted[1], grads[1], rtol=1e-13)
_check_fd(lambda p: sharded(zero, p), points, grads[1], 1e-7)
_check_fd(lambda s: sharded(s, points), zero, grads[0], 1e-7)
"""
    tests = Path(__file__).resolve().parent
    path = [str(tests.parent), str(tests), os.environ.get("PYTHONPATH", "")]
    env = {
        **os.environ,
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": os.pathsep.join(path),
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
