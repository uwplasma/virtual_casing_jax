from __future__ import annotations

import os
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest

from virtual_casing_jax.singular_quadrature import (
    _precompute_singular_host,
    precompute_singular,
)
from virtual_casing_jax.virtual_casing import VirtualCasingJAX

def _case_vc():
    src_nt, src_np = 8, 6
    phi = 2.0 * jnp.pi * jnp.arange(src_nt) / src_nt
    theta = 2.0 * jnp.pi * jnp.arange(src_np) / src_np
    phi2d, theta2d = jnp.meshgrid(phi, theta, indexing="ij")
    X = jnp.stack(
        (
            (2.0 + 0.25 * jnp.cos(theta2d)) * jnp.cos(phi2d),
            (2.0 + 0.25 * jnp.cos(theta2d)) * jnp.sin(phi2d),
            0.25 * jnp.sin(theta2d),
        )
    )
    B0 = 0.05 * X + jnp.array([0.1, -0.03, 0.04])[:, None, None]
    vc = VirtualCasingJAX()
    vc.setup(3, 1, False, src_nt, src_np, X, src_nt, src_np, 4, 4)
    return vc, X, B0, (24, 24)


def test_all_on_surface_jit_wrappers_accept_automatic_quadrature():
    vc, _, B0, _ = _case_vc()

    calls = (
        (vc.compute_external_B, vc.compute_external_B_jit),
        (vc.compute_internal_B, vc.compute_internal_B_jit),
        (vc.compute_external_gradB, vc.compute_external_gradB_jit),
        (vc.compute_internal_gradB, vc.compute_internal_gradB_jit),
    )
    for eager, compiled in calls:
        expected = eager(B0, chunk_size=1024)
        got = compiled(B0, chunk_size=1024)
        np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-10)


def test_jit_first_does_not_leak_tracers_into_eager_calls():
    _precompute_singular_host.cache_clear()
    vc, _, B0, (quad_nt, quad_np) = _case_vc()
    kwargs = dict(quad_nt=quad_nt, quad_np=quad_np, chunk_size=1024)

    compiled = vc.compute_external_B_jit(B0, **kwargs)
    eager = vc.compute_external_B(B0, **kwargs)
    np.testing.assert_allclose(compiled, eager, rtol=1e-8, atol=1e-10)


def test_setup_invalidates_geometry_capturing_jit_closures():
    vc, X, B0, (quad_nt, quad_np) = _case_vc()
    kwargs = dict(quad_nt=quad_nt, quad_np=quad_np, chunk_size=1024)
    old = np.asarray(vc.compute_external_B_jit(B0, **kwargs))

    X_new = np.array(X, copy=True)
    X_new[2] *= 1.2
    vc.setup(5, 1, False, X.shape[1], X.shape[2], X_new, X.shape[1], X.shape[2], 4, 4)
    assert not vc._jit_cache
    eager = np.asarray(vc.compute_external_B(B0, **kwargs))
    compiled = np.asarray(vc.compute_external_B_jit(B0, **kwargs))

    assert np.linalg.norm(compiled - old) > 1e-6
    np.testing.assert_allclose(compiled, eager, rtol=1e-8, atol=1e-10)


def test_on_surface_target_shape_is_explicitly_validated():
    vc, _, B0, (quad_nt, quad_np) = _case_vc()
    with pytest.raises(ValueError, match="use an off-surface API"):
        vc.compute_external_B(
            B0,
            X_trg=np.zeros((3, 3)),
            quad_nt=quad_nt,
            quad_np=quad_np,
        )


def test_host_singular_cache_is_bounded():
    _precompute_singular_host.cache_clear()
    for patch_dim0 in range(6, 16):
        precompute_singular(patch_dim0, 10, hedgehog_order=1)
    assert _precompute_singular_host.cache_info().maxsize == 8
    assert _precompute_singular_host.cache_info().currsize <= 8


def test_float32_high_digits_warn_once_in_fresh_process():
    code = """
import warnings
import jax.numpy as jnp
from virtual_casing_jax.utils import warn_if_x64_needed
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    warn_if_x64_needed(6, jnp.float32)
    warn_if_x64_needed(7, jnp.float32)
messages = [str(item.message) for item in caught]
assert len(messages) == 1, messages
assert "JAX_ENABLE_X64=1" in messages[0]
"""
    env = dict(os.environ)
    env["JAX_ENABLE_X64"] = "0"
    subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        check=True,
    )


@pytest.mark.parametrize("order", [-1, 0, 17])
def test_hedgehog_order_outside_the_node_table_is_rejected(order):
    with pytest.raises(ValueError, match="hedgehog_order"):
        precompute_singular(6, 10, hedgehog_order=order)
    assert precompute_singular(6, 10, hedgehog_order=16).hedgehog_wts.shape == (16,)


def test_patch_dimension_rounds_down_to_a_template_as_documented():
    """BIEST's SetupSingular_ takes the largest template not above floor(1.6 digits cond)."""
    from pathlib import Path

    from virtual_casing_jax.singular_quadrature import select_patch_dim

    templates = [6] + list(range(8, 65, 4))
    for p in range(1, 80):
        assert select_patch_dim(p, 0.6250001) == max(t for t in templates if t <= max(p, 6))
    numerics = (Path(__file__).resolve().parents[1] / "docs" / "numerics.rst").read_text(encoding="utf-8")
    assert "rounded down to the largest supported template" in numerics
