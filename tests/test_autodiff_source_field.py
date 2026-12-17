"""``compute_external_B_autodiff`` differentiates in the source field ``B0`` as well as in the targets."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from virtual_casing_jax import VirtualCasingJAX, testdata

jax.config.update("jax_enable_x64", True)

_NFP, _HP, _NT, _NP, _DIG = 1, False, 8, 8, 3


def _setup():
    X = jnp.asarray(testdata.surface_coordinates(
        _NFP, _HP, _NT, _NP, surf_type=testdata.SurfType.RotatingEllipseNarrow))
    B0 = X * 0.02 + jnp.array([0.1, -0.02, 0.05])[:, None, None]
    vc = VirtualCasingJAX()
    vc.setup(_DIG, _NFP, _HP, _NT, _NP, X, _NT, _NP, _NT, _NP)
    dB = 0.01 * jnp.sin(jnp.arange(B0.size, dtype=B0.dtype)).reshape(B0.shape)
    weight = jnp.cos(jnp.arange(3 * _NT * _NP, dtype=B0.dtype)).reshape(3, _NT, _NP)
    return vc, X, B0, dB, weight


def test_gradient_in_the_source_field_matches_finite_differences():
    vc, X, B0, dB, weight = _setup()

    def objective(Bext):
        return jnp.sum(weight * Bext) + jnp.sum(Bext**2)

    def loss(B):
        return objective(vc.compute_external_B_autodiff(B, X_trg=X))

    grad = jax.grad(loss)(B0)
    assert np.all(np.isfinite(np.asarray(grad)))
    directional = float(jnp.vdot(grad, dB))
    h = 1e-3
    fd = (float(loss(B0 + h * dB)) - float(loss(B0 - h * dB))) / (2 * h)
    np.testing.assert_allclose(directional, fd, rtol=1e-9)

    # the same derivative as plain autodiff of compute_external_B
    plain = jax.grad(lambda B: objective(vc.compute_external_B(B, X_trg=X)))(B0)
    np.testing.assert_allclose(np.asarray(grad), np.asarray(plain), rtol=1e-12, atol=1e-14)


def test_forward_mode_in_both_inputs_adds_the_two_tangents():
    vc, X, B0, dB, _ = _setup()
    dX = 1e-3 * jnp.cos(jnp.arange(X.size, dtype=X.dtype)).reshape(X.shape)

    def f(B, x):
        return vc.compute_external_B_autodiff(B, X_trg=x)

    value, both = jax.jvp(f, (B0, X), (dB, dX))
    _, in_b = jax.jvp(lambda B: f(B, X), (B0,), (dB,))
    _, in_x = jax.jvp(lambda x: f(B0, x), (X,), (dX,))

    np.testing.assert_array_equal(np.asarray(value), np.asarray(vc.compute_external_B(B0, X_trg=X)))
    np.testing.assert_allclose(np.asarray(both), np.asarray(in_b + in_x), rtol=1e-12, atol=1e-15)
    # the target tangent is still gradB . dX
    gradb = vc.compute_external_gradB(B0)
    np.testing.assert_allclose(np.asarray(in_x), np.asarray(jnp.einsum("kitp,itp->ktp", gradb, dX)), rtol=1e-12, atol=1e-15)
    # Bext is linear in B0
    np.testing.assert_allclose(np.asarray(in_b), np.asarray(vc.compute_external_B(dB, X_trg=X)), rtol=1e-10, atol=1e-15)
