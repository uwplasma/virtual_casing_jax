import jax
import numpy as np
import jax.numpy as jnp

from virtual_casing_jax.integrals import laplace_fxd_u_eval


def test_target_chunk_blocking_matches():
    rng = np.random.default_rng(0)
    X_src = jnp.asarray(rng.normal(size=(3, 6, 5)))
    X_trg = jnp.asarray(rng.normal(size=(3, 4, 3)))
    density = jnp.asarray(rng.normal(size=(6, 5)))
    area_elem = jnp.asarray(np.abs(rng.normal(size=(6, 5))))

    out_full = laplace_fxd_u_eval(
        X_src,
        X_trg,
        density,
        area_elem,
        chunk_size=4,
        target_chunk_size=None,
    )
    out_blocked = laplace_fxd_u_eval(
        X_src,
        X_trg,
        density,
        area_elem,
        chunk_size=4,
        target_chunk_size=2,
    )

    np.testing.assert_allclose(
        np.asarray(out_full),
        np.asarray(out_blocked),
        rtol=1e-10,
        atol=1e-10,
    )


def test_multichannel_laplace_fxd_u_and_grad_match_scalar():
    rng = np.random.default_rng(1)
    X_src = jnp.asarray(rng.normal(size=(3, 8, 6)))
    X_trg = jnp.asarray(rng.normal(size=(3, 4, 3)))
    densities = jnp.asarray(rng.normal(size=(4, 8, 6)))
    area_elem = jnp.asarray(np.abs(rng.normal(size=(8, 6))))

    def scalar_loss(x, d):
        outs = [
            laplace_fxd_u_eval(x, X_trg, d[k], area_elem, chunk_size=16, target_chunk_size=4)
            for k in range(4)
        ]
        return jnp.sum(jnp.stack(outs, axis=0) ** 2)

    def multi_loss(x, d):
        out = laplace_fxd_u_eval(x, X_trg, d, area_elem, chunk_size=16, target_chunk_size=4)
        return jnp.sum(out ** 2)

    v_s, (gx_s, gd_s) = jax.value_and_grad(scalar_loss, argnums=(0, 1))(X_src, densities)
    v_m, (gx_m, gd_m) = jax.value_and_grad(multi_loss, argnums=(0, 1))(X_src, densities)
    np.testing.assert_allclose(np.asarray(v_m), np.asarray(v_s), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(gx_m), np.asarray(gx_s), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(gd_m), np.asarray(gd_s), rtol=1e-12, atol=1e-12)
