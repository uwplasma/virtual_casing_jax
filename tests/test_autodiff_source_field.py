"""``compute_external_B_autodiff`` differentiates in the source field ``B0`` as well as in the targets."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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


def test_targets_off_the_setup_grid_are_refused():
    """B and gradB belong to the nodes of setup: elsewhere the rule returned the gradB of the nodes."""
    vc, X, B0, _, _ = _setup()

    def f(x):
        return vc.compute_external_B_autodiff(B0, X_trg=x)

    turned = jnp.roll(X, 1, axis=2)  # points of the surface, but not the target of each row
    for targets in (turned, turned.reshape(3, -1), X * (1 + 1e-12)):
        with pytest.raises(ValueError, match="target grid of setup"):
            f(targets)
        with pytest.raises(ValueError, match="target grid of setup"):
            jax.jvp(f, (targets,), (jnp.ones_like(targets),))
    with pytest.raises(ValueError, match="target grid of setup"):
        jax.grad(lambda x: jnp.sum(f(x)))(turned)
    rounded = jnp.nextafter(X, jnp.inf)  # the nodes as another program may round them
    np.testing.assert_allclose(np.asarray(f(rounded)), np.asarray(f(X)), rtol=1e-9, atol=1e-12)
    for bad in (jnp.nan, jnp.inf, 1e200):
        with pytest.raises(ValueError, match="target grid of setup"):
            f(X.at[0, 0, 0].set(bad))
    with pytest.raises(ValueError, match="must have shape"):
        f(jnp.moveaxis(X, 0, -1))
    single = f(X.astype(jnp.float32))  # rounded nodes are still the nodes
    np.testing.assert_allclose(np.asarray(single), np.asarray(f(X)), rtol=1e-4, atol=1e-5)


def test_batched_targets_give_the_values_of_plain_calls():
    """Traced targets are not checked against the nodes; value and gradient stay the same."""
    vc, X, B0, _, weight = _setup()

    def loss(x):
        return jnp.sum(weight * vc.compute_external_B_autodiff(B0, X_trg=x))

    value, grad = jax.vmap(jax.value_and_grad(loss))(X[None])
    plain_value, plain_grad = jax.value_and_grad(loss)(X)
    np.testing.assert_allclose(float(value[0]), float(plain_value), rtol=1e-10)
    np.testing.assert_allclose(np.asarray(grad[0]), np.asarray(plain_grad), rtol=1e-9, atol=1e-12)


def test_half_period_targets_are_the_resampled_nodes():
    """With ``half_period`` the nodes are not the ``X`` of setup, and there B and its derivative hold."""
    nfp, n = 2, 12
    X = jnp.asarray(testdata.surface_coordinates(nfp, True, n, n, surf_type=testdata.SurfType.RotatingEllipseNarrow))
    B0 = X * 0.02 + jnp.array([0.1, -0.02, 0.05])[:, None, None]
    vc = VirtualCasingJAX()
    vc.setup(4, nfp, True, n, n, X, n, n, n, n)
    nodes = vc.target_coords()
    assert nodes.shape == X.shape and 1e-6 < float(jnp.max(jnp.abs(nodes - X))) < 0.05
    with pytest.raises(ValueError, match="half_period=True"):
        vc.compute_external_B_autodiff(B0, X_trg=X)
    value, tangent = jax.jvp(lambda x: vc.compute_external_B_autodiff(B0, X_trg=x), (nodes,), (jnp.ones_like(nodes),))
    np.testing.assert_allclose(np.asarray(value), np.asarray(vc.compute_external_B(B0)), rtol=1e-9, atol=1e-12)
    gradb = vc.compute_external_gradB(B0)
    np.testing.assert_allclose(np.asarray(tangent), np.asarray(jnp.sum(gradb, axis=1)), rtol=1e-9, atol=1e-10)
