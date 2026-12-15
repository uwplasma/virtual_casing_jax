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
    functional,
    testdata,
)
from virtual_casing_jax.error_estimate import (
    boundary_series_from_gamma,
    kst_error_estimate,
)

X = jnp.asarray(testdata.surface_coordinates(1, False, 8, 8, surf_type=testdata.SurfType.RotatingEllipseNarrow))
B0 = X * 0.02 + jnp.array([0.1, -0.02, 0.05])[:, None, None]
W = jnp.cos(jnp.arange(X.size, dtype=X.dtype)).reshape(X.shape)
KW = {"digits": 3, "nfp": 1, "half_period": False, "surf_nt": 8, "surf_np": 8,
      "src_nt": 8, "src_np": 8, "trg_nt": 8, "trg_np": 8}


def _vc(x=X):
    vc = VirtualCasingJAX()
    vc.setup(3, 1, False, 8, 8, x, 8, 8, 8, 8)
    return vc


def _check_fd(f, x, grad, rtol):
    """Central differences at two steps; the better one must match ``grad``."""
    v = jnp.asarray(np.random.default_rng(0).standard_normal(x.shape))
    ad = float(jnp.vdot(grad, v))
    errors = [abs((float(f(x + h * v)) - float(f(x - h * v))) / (2 * h) - ad) / abs(ad) for h in (1e-3, 1e-5)]
    assert np.isfinite(ad) and min(errors) < rtol, errors


def test_automatic_precision_differentiates_in_the_surface():
    def internal(x, **kw):
        return jnp.sum(W * _vc(x).compute_internal_B(B0, **kw))

    grad = jax.grad(internal)(X)
    plan = _vc().plan_precision()
    np.testing.assert_allclose(grad, jax.grad(lambda x: internal(x, precision=plan))(X), rtol=1e-12, atol=1e-14)
    _check_fd(internal, X, grad, 1e-6)
    with pytest.raises(jax.errors.ConcretizationTypeError, match="plan_precision"):
        jax.jit(internal)(X)


def test_functional_patch_size_is_chosen_under_grad():
    plan = _vc().plan_precision()

    def external(x, patch_dim0=None):
        return jnp.sum(W * functional.compute_external_B_functional(
            x, B0, quad_nt=plan.quad_nt, quad_np=plan.quad_np, patch_dim0=patch_dim0, **KW))

    grad = jax.grad(external)(X)
    np.testing.assert_array_equal(grad, jax.grad(lambda x: external(x, plan.patch_dim0))(X))
    _check_fd(external, X, grad, 1e-6)
    with pytest.raises(jax.errors.ConcretizationTypeError, match="patch_dim0"):
        jax.jit(external)(X)


def test_adaptive_offsurface_loop_differentiates_and_reports_failure():
    vc = _vc()
    targets = jnp.stack([X[0] * 3.0, X[1] * 3.0, X[2]])[:, :2, :3]
    weight = jnp.cos(jnp.arange(targets.size)).reshape(targets.shape)

    def field(x):
        return jnp.sum(weight * vc.compute_external_B_offsurf(B0, X_trg=x, max_levels=3))

    grad = jax.grad(field)(targets)
    _check_fd(field, targets, grad, 1e-8)
    np.testing.assert_allclose(jax.jit(jax.grad(field))(targets), grad, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(jax.jit(field)(targets), field(targets), rtol=1e-13)

    near = jnp.stack([X[0] * 1.02, X[1] * 1.02, X[2]])[:, :1, :2]

    def unconverged(x):
        return jnp.sum(vc.compute_external_B_offsurf(B0, X_trg=x, max_levels=1))

    with pytest.raises(OffsurfaceConvergenceError, match="did not converge"):
        jax.grad(unconverged)(near)
    assert np.isnan(jax.jit(unconverged)(near))


def test_kst_error_estimate_differentiates_in_the_targets():
    surface = _rotating_ellipse(16, 24, 3, tangent_field=True)
    series = boundary_series_from_gamma(surface.gamma, 3)
    points = jnp.array([[1.45, 0.10, 0.05], [0.2, 1.42, -0.1]])

    def estimate(p):
        return kst_error_estimate(series, p, (16, 24), 0, 1.0)

    values, pullback = jax.vjp(estimate, points)
    np.testing.assert_array_equal(values, estimate(np.asarray(points)))
    (grad,) = pullback(jnp.ones_like(values))
    _check_fd(lambda p: jnp.sum(estimate(p)), points, grad, 1e-7)
    far = jnp.array([[1e4, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.all(np.isfinite(jax.grad(lambda p: jnp.sum(estimate(p)))(far)))


def test_sharded_targets_differentiate_like_the_unsharded_field():
    code = """
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
from virtual_casing_jax import ExteriorFieldConfig, VirtualCasingExteriorField
from test_offsurface_level_choice import _rotating_ellipse
assert len(jax.devices()) == 2
field = VirtualCasingExteriorField(_rotating_ellipse(16, 24, 3, tangent_field=True), ExteriorFieldConfig(digits=4))
points = jnp.array([[1.45, 0.10, 0.05], [0.2, 1.42, -0.1], [-1.44, 0.2, 0.0]])
weight = jnp.cos(jnp.arange(points.size)).reshape(points.shape)
sharded = lambda p: jnp.sum(weight * field.B_xyz_sharded(p))
grad = jax.grad(sharded)(points)
np.testing.assert_array_equal(grad, jax.grad(lambda p: jnp.sum(weight * field.B_xyz(p)))(points))
np.testing.assert_array_equal(jax.jit(jax.grad(sharded))(points), grad)
v = jnp.asarray(np.random.default_rng(0).standard_normal(points.shape))
ad = float(jnp.vdot(grad, v))
errors = [abs((float(sharded(points + h * v)) - float(sharded(points - h * v))) / (2 * h) - ad) / abs(ad)
          for h in (1e-3, 1e-5)]
assert min(errors) < 1e-7, errors
"""
    tests = Path(__file__).resolve().parent
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=2", "JAX_PLATFORMS": "cpu",
           "PYTHONPATH": os.pathsep.join([str(tests.parent), str(tests), os.environ.get("PYTHONPATH", "")])}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600,
                            check=False)
    assert result.returncode == 0, result.stdout + result.stderr
