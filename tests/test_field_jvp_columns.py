"""The on-surface field and its derivative along many tangents, from per-target rows.

Checked against forward mode one tangent at a time, and against the closed-form field of a
circular loop inside a torus that is lifted, scaled and deformed.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_circular_loop_oracle import loop_field
from test_lasym_exact_equilibrium import field, surface

from virtual_casing_jax import (
    VirtualCasingJAX,
    compute_external_B_functional,
    compute_external_B_jvp_columns_functional,
    compute_internal_B_functional,
    compute_internal_B_jvp_columns_functional,
    functional,
)


def _case(nfp, half_period, nt, npol, digits, X, quad=(2, 2)):
    vc = VirtualCasingJAX()
    vc.setup(digits, nfp, half_period, nt, npol, X, nt, npol, nt, npol)
    plan = vc.plan_precision(digits=digits, quad_nt=quad[0] * vc.nfp_eff * nt, quad_np=quad[1] * npol)
    return dict(digits=digits, nfp=nfp, half_period=half_period, surf_nt=nt, surf_np=npol, src_nt=nt, src_np=npol,
                trg_nt=nt, trg_np=npol, quad_nt=plan.quad_nt, quad_np=plan.quad_np, patch_dim0=plan.patch_dim0,
                patch_idx=plan.patch_idx)


@pytest.mark.parametrize("columns, single", [
    (compute_internal_B_jvp_columns_functional, compute_internal_B_functional),
    (compute_external_B_jvp_columns_functional, compute_external_B_functional),
])
@pytest.mark.parametrize("nfp, half_period, interp", [
    (2, False, "dense"), (2, False, 64), (2, True, "dense"), (2, True, 64),
    (3, False, "dense"),  # with fewer periods the rotation between them equals its transpose
])
def test_columns_match_forward_mode_one_tangent_at_a_time(nfp, half_period, interp, columns, single, monkeypatch):
    nt, npol = 6, 12
    phi = (jnp.arange(nt) + 0.5 * half_period) * jnp.pi / (nt * (1 + half_period))
    X = surface(2 * jnp.pi * jnp.arange(npol)[None] / npol, phi[:, None], 0.2 * (not half_period))
    B0 = field(X, 0.2 * (not half_period))
    # turned about z in proportion to phi, one period of this two-period torus closes after nfp of them
    c, s, o = jnp.cos((2 / nfp - 1) * phi), jnp.sin((2 / nfp - 1) * phi), jnp.zeros(nt)
    turn = jnp.array([[c, -s, o], [s, c, o], [o, o, o + 1]])
    X, B0 = jnp.einsum("ijt,tpj->itp", turn, X), jnp.einsum("ijt,tpj->itp", turn, B0)
    setup = _case(nfp, half_period, nt, npol, 3, X) | dict(interp_block_size=interp)
    rng = np.random.default_rng(0)
    dX, dB = jnp.asarray(rng.normal(size=(2, 7) + X.shape)) * jnp.asarray([1e-2, 1.0])[:, None, None, None, None]
    monkeypatch.setattr(functional, "_JVP_BATCH_BYTES", 2**25)  # several batches, the last one short
    B, dB_columns = jax.jit(lambda *a: columns(*a, **setup))(X, B0, dX, dB)
    f = jax.jit(lambda t, b: jax.jvp(lambda x, y: single(x, y, **setup), (X, B0), (t, b)))
    few = jax.jit(lambda *a: columns(*a, **setup))(X, B0, dX[:6], dB[:6])  # the last count without the rows
    np.testing.assert_allclose(few[0], B, rtol=0, atol=1e-12 * np.max(np.abs(B)))
    np.testing.assert_allclose(few[1], dB_columns[:6], rtol=0, atol=1e-11 * np.max(np.abs(dB_columns)))
    for j in range(7):
        value, tangent = f(dX[j], dB[j])
        np.testing.assert_allclose(B, value, rtol=0, atol=1e-12 * np.max(np.abs(value)))
        np.testing.assert_allclose(dB_columns[j], tangent, rtol=0, atol=1e-11 * np.max(np.abs(tangent)))


def test_columns_match_the_exact_field_of_a_moved_loop():
    # The internal branch returns the loop's own field on the torus around it, so its derivative along a
    # change of the torus and the loop is that of the closed form at the moving points.
    n, R0, a, loop = 32, 3.0, 1.0, (2.9, 0.0, 1.0e6)
    angle = 2 * jnp.pi * jnp.arange(n) / n
    P, T = jnp.meshgrid(angle, angle, indexing="ij")
    X = jnp.stack([(R0 + a * jnp.cos(T)) * jnp.cos(P), (R0 + a * jnp.cos(T)) * jnp.sin(P), a * jnp.sin(T)], -1)

    def moved(p):
        # lift p[0], scaling exp(p[1]), loop current p[3]; torus alone: minor radius p[2, 5, 6], elongation p[4]
        grow = 1 + (p[2] * jnp.cos(T) + p[5] * jnp.cos(2 * T) + p[6] * jnp.sin(T))[..., None]
        stretch = 1 + p[4] * jnp.asarray([0.0, 0.0, 1.0])
        axis = R0 * jnp.stack([jnp.cos(P), jnp.sin(P), 0 * P], -1)
        x = jnp.exp(p[1]) * (axis + grow * stretch * (X - axis)) + jnp.asarray([0.0, 0.0, 1.0]) * p[0]
        b = loop_field(x, jnp.exp(p[1]) * loop[0], p[0], (1 + p[3]) * loop[2])
        return jnp.moveaxis(x, -1, 0), jnp.moveaxis(b, -1, 0)

    x0, b0 = moved(jnp.zeros(7))
    dX, dB = (jnp.moveaxis(t, -1, 0) for t in jax.jacfwd(moved)(jnp.zeros(7)))
    setup = _case(1, False, n, n, 6, x0, quad=(4, 2))
    B, columns = jax.jit(lambda *a: compute_internal_B_jvp_columns_functional(*a, **setup))(x0, b0, dX, dB)
    np.testing.assert_allclose(B, b0, rtol=0, atol=2e-5 * np.max(np.abs(b0)))
    for got, want in zip(columns, dB):
        assert np.max(np.abs(got - want)) < 1e-4 * np.max(np.abs(b0))
    _, fixed = compute_internal_B_jvp_columns_functional(x0, b0, dX, **setup)
    _, zero = compute_internal_B_jvp_columns_functional(x0, b0, dX, 0 * dB, **setup)
    np.testing.assert_array_equal(fixed, zero)


@pytest.mark.parametrize("half_period", [False, True])
@pytest.mark.parametrize("columns", [compute_internal_B_jvp_columns_functional,
                                     compute_external_B_jvp_columns_functional])
@pytest.mark.parametrize("options", [dict(patch_dtype="float32"), dict(pou_dtype="float32")])
def test_scaling_the_surface_keeps_the_field_in_mixed_precision(half_period, columns, options):
    nt, npol = 6, 12
    phi = (jnp.arange(nt) + 0.5 * half_period) * jnp.pi / (nt * (1 + half_period))
    X = surface(2 * jnp.pi * jnp.arange(npol)[None] / npol, phi[:, None], 0.0)
    B0 = jnp.moveaxis(field(X, 0.0), -1, 0)
    X = jnp.moveaxis(X, -1, 0)
    setup = _case(2, half_period, nt, npol, 3, X)
    _, columns_of_scaling = columns(X, B0, jnp.stack([X] * 7), interp_block_size=64, chunk_size=64, **options, **setup)
    assert np.max(np.abs(columns_of_scaling)) < 1e-12 * np.max(np.abs(B0))


@pytest.mark.parametrize("quad", [(26, 24), (24, 25)])
@pytest.mark.parametrize("function", [compute_internal_B_functional, compute_internal_B_jvp_columns_functional,
                                      compute_external_B_jvp_columns_functional])
def test_a_quadrature_grid_without_the_targets_is_refused(quad, function):
    nt, npol = 6, 12
    X = surface(2 * jnp.pi * jnp.arange(npol)[None] / npol, jnp.arange(nt)[:, None] * jnp.pi / nt, 0.0)
    B0, X = jnp.moveaxis(field(X, 0.0), -1, 0), jnp.moveaxis(X, -1, 0)
    setup = _case(2, False, nt, npol, 3, X) | dict(quad_nt=quad[0], quad_np=quad[1])
    tangents = () if function is compute_internal_B_functional else (jnp.stack([X] * 7),)
    with pytest.raises(ValueError, match="must be divisible by"):
        function(X, B0, *tangents, **setup)
