import numpy as np
import pytest
import jax
import jax.numpy as jnp

from virtual_casing_jax import integrals
from virtual_casing_jax.integrals import (
    biotsavart_fx_u_eval,
    biotsavart_fxd_u_eval,
    computeB_offsurface_adaptive_schedule,
    computeGradB_offsurface_adaptive_schedule,
    field_period_target_coords,
    laplace_dx_u_eval,
    laplace_fxd2_u_eval,
    laplace_fxd2_u_eval_vec,
    laplace_fxd_u_eval,
    laplace_fxd_u_eval_vec,
)
from virtual_casing_jax.surface_ops import grad2d, surf_normal_area_elem
from virtual_casing_jax.kernels import (
    biotsavart_fx_u,
    biotsavart_fxd_u,
    laplace_dx_u,
    laplace_fxd2_u,
    laplace_fxd_u,
)


def _direct_inputs():
    X_src = jnp.array(
        [
            [[0.0, 0.7, -0.2], [1.1, -0.4, 0.5]],
            [[0.1, -0.3, 0.9], [0.6, 1.2, -0.7]],
            [[-0.5, 0.4, 1.3], [-1.1, 0.8, 0.2]],
        ],
        dtype=jnp.float64,
    )
    X_trg = jnp.array(
        [
            [2.0, -1.5, 0.3, 1.4, -0.8],
            [1.5, 0.8, -1.4, 0.2, -1.1],
            [0.6, -1.2, 1.8, -0.9, 1.0],
        ],
        dtype=jnp.float64,
    )
    density = jnp.array([[0.8, -0.2, 0.5], [1.3, -0.7, 0.4]], dtype=jnp.float64)
    density_vec = jnp.array(
        [
            [[0.3, -0.1, 0.7], [0.2, -0.4, 0.9]],
            [[-0.5, 0.6, 0.1], [0.8, 0.2, -0.3]],
            [[0.4, 0.9, -0.6], [-0.2, 0.5, 0.1]],
        ],
        dtype=jnp.float64,
    )
    normal = jnp.array(
        [
            [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
            [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
        ],
        dtype=jnp.float64,
    )
    area_elem = jnp.array([[0.5, 1.2, 0.7], [1.1, 0.9, 0.4]], dtype=jnp.float64)
    return X_src, X_trg, density, density_vec, normal, area_elem


def _flatten_sources(X_src):
    return jnp.asarray(X_src).reshape((3, -1)).T


def _flatten_targets(X_trg):
    return jnp.asarray(X_trg).reshape((3, -1)).T


def _manual_laplace_fxd(X_src, X_trg, density, area_elem):
    weights = jnp.asarray(density).reshape(-1) * jnp.asarray(area_elem).reshape(-1)
    dx = _flatten_targets(X_trg)[:, None, :] - _flatten_sources(X_src)[None, :, :]
    out = jnp.sum(laplace_fxd_u(dx, weights), axis=1)
    return out.T


def _manual_laplace_fxd2(X_src, X_trg, density, area_elem):
    weights = jnp.asarray(density).reshape(-1) * jnp.asarray(area_elem).reshape(-1)
    dx = _flatten_targets(X_trg)[:, None, :] - _flatten_sources(X_src)[None, :, :]
    out = jnp.sum(laplace_fxd2_u(dx, weights), axis=1)
    return out.reshape((out.shape[0], 9)).T


def _manual_biotsavart_fx(X_src, X_trg, density_vec, area_elem):
    weights = jnp.asarray(density_vec).reshape((3, -1)) * jnp.asarray(area_elem).reshape((1, -1))
    dx = _flatten_targets(X_trg)[:, None, :] - _flatten_sources(X_src)[None, :, :]
    fvec = weights.T[None, :, :]
    out = jnp.sum(biotsavart_fx_u(dx, fvec), axis=1)
    return out.T


def _manual_biotsavart_fxd(X_src, X_trg, density_vec, area_elem):
    weights = jnp.asarray(density_vec).reshape((3, -1)) * jnp.asarray(area_elem).reshape((1, -1))
    dx = _flatten_targets(X_trg)[:, None, :] - _flatten_sources(X_src)[None, :, :]
    fvec = weights.T[None, :, :]
    out = jnp.sum(biotsavart_fxd_u(dx, fvec), axis=1)
    return jnp.transpose(out, (1, 2, 0))


def _manual_laplace_dx(X_src, normal, X_trg, density, area_elem):
    weights = jnp.asarray(density).reshape(-1) * jnp.asarray(area_elem).reshape(-1)
    dx = _flatten_targets(X_trg)[:, None, :] - _flatten_sources(X_src)[None, :, :]
    n = jnp.asarray(normal).reshape((3, -1)).T[None, :, :]
    out = jnp.sum(laplace_dx_u(dx, n, weights), axis=1)
    return out.reshape((1, -1))


@pytest.mark.parametrize(
    "eval_fn,manual_fn,args",
    [
        (
            laplace_fxd_u_eval,
            _manual_laplace_fxd,
            ("X_src", "X_trg", "density", "area_elem"),
        ),
        (
            laplace_fxd2_u_eval,
            _manual_laplace_fxd2,
            ("X_src", "X_trg", "density", "area_elem"),
        ),
        (
            biotsavart_fx_u_eval,
            _manual_biotsavart_fx,
            ("X_src", "X_trg", "density_vec", "area_elem"),
        ),
        (
            biotsavart_fxd_u_eval,
            _manual_biotsavart_fxd,
            ("X_src", "X_trg", "density_vec", "area_elem"),
        ),
        (
            laplace_dx_u_eval,
            _manual_laplace_dx,
            ("X_src", "normal", "X_trg", "density", "area_elem"),
        ),
    ],
)
def test_direct_integral_evaluators_match_explicit_kernel_sums(eval_fn, manual_fn, args):
    X_src, X_trg, density, density_vec, normal, area_elem = _direct_inputs()
    values = {
        "X_src": X_src,
        "X_trg": X_trg,
        "density": density,
        "density_vec": density_vec,
        "normal": normal,
        "area_elem": area_elem,
    }
    call_args = [values[name] for name in args]
    expected = manual_fn(*call_args)

    unchunked = eval_fn(*call_args, chunk_size=None, target_chunk_size=None)
    source_chunked = eval_fn(*call_args, chunk_size=4, target_chunk_size=None)
    target_chunked = eval_fn(*call_args, chunk_size=4, target_chunk_size=2)
    target_only_chunked = eval_fn(*call_args, chunk_size=None, target_chunk_size=2)

    np.testing.assert_allclose(unchunked, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(source_chunked, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(target_chunked, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(target_only_chunked, expected, rtol=1e-12, atol=1e-12)

    # Differentiate geometry, density, area and (for the double layer) normals.
    # The explicit sum is independent of the checkpointed source/target scans.
    directions = tuple(jnp.sin(jnp.arange(x.size).reshape(x.shape) + 0.3)
                       for x in call_args)
    cotangent = jnp.cos(jnp.arange(expected.size).reshape(expected.shape))
    expected_value, expected_jvp = jax.jvp(manual_fn, tuple(call_args), directions)
    _, expected_pullback = jax.vjp(manual_fn, *call_args)
    expected_vjp = expected_pullback(cotangent)
    for source_chunk, target_chunk in ((4, None), (4, 2), (3, 5)):
        def blocked(*xs):
            return eval_fn(*xs, chunk_size=source_chunk, target_chunk_size=target_chunk)

        value, tangent = jax.jit(lambda *xs: jax.jvp(blocked, xs, directions))(*call_args)
        _, pullback = jax.vjp(blocked, *call_args)
        actual_vjp = jax.jit(pullback)(cotangent)
        np.testing.assert_allclose(value, expected_value, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(tangent, expected_jvp, rtol=1e-11, atol=1e-11)
        for actual, reference in zip(actual_vjp, expected_vjp):
            np.testing.assert_allclose(actual, reference, rtol=1e-11, atol=1e-11)

    h = 1e-5
    plus = manual_fn(*(x + h*d for x, d in zip(call_args, directions)))
    minus = manual_fn(*(x - h*d for x, d in zip(call_args, directions)))
    finite_difference = jnp.vdot(cotangent, (plus-minus)/(2*h))
    np.testing.assert_allclose(jnp.vdot(cotangent, expected_jvp), finite_difference,
                               rtol=2e-7, atol=2e-8)


@pytest.mark.parametrize(
    "dtype, tol, platform",
    [
        pytest.param(jnp.float32, 5e-6, None, id="float32-cpu"),
        pytest.param(jnp.float64, 1e-12, None, id="float64-cpu"),
        pytest.param(jnp.float64, 1e-12, "gpu", id="float64-generic"),
    ],
)
def test_multichannel_gradient_matches_source_order_and_layout(dtype, tol, platform, monkeypatch):
    if platform is not None:
        # Exercise the generic dispatch on CI's CPU without requiring CUDA.
        monkeypatch.setattr(integrals, "active_platform", lambda: platform)

    rng = np.random.default_rng(618)
    nsrc, ntrg, width = 258, 64, 64
    source = jnp.asarray(rng.standard_normal((3, nsrc)), dtype=dtype)
    target = jnp.asarray(rng.standard_normal((3, ntrg)), dtype=dtype)
    target = target.at[:, 0].set(source[:, nsrc // 2])
    density = jnp.asarray(rng.standard_normal((2, nsrc)), dtype=dtype)
    area = jnp.asarray(rng.uniform(0.5, 1.5, nsrc), dtype=dtype)
    pad = (-nsrc) % width

    @jax.jit
    def explicit_chunks(xs, xt, dens, area_elem):
        xyz = jnp.pad(xs.T, ((0, pad), (0, 0))).reshape(-1, width, 3)
        weights = jnp.pad(dens * area_elem[None], ((0, 0), (0, pad)))
        weights = weights.reshape(2, -1, width).transpose(1, 0, 2)

        def step(acc, source_block):
            positions, wc = source_block
            dx = xt.T[:, None, :] - positions[None, :, :]
            kernel = laplace_fxd_u(dx, jnp.ones(width, dtype=xs.dtype))
            return acc + jnp.einsum("tsj,ks->ktj", kernel, wc), None

        total, _ = jax.lax.scan(step, jnp.zeros((2, ntrg, 3), xs.dtype), (xyz, weights))
        return total.transpose(0, 2, 1)

    blocked = jax.jit(lambda xs, xt, d, a: laplace_fxd_u_eval(xs, xt, d, a, chunk_size=width))
    inputs = source, target, density, area
    tangents = tuple(jnp.asarray(rng.standard_normal(x.shape), dtype=dtype) for x in inputs)
    with jax.default_device(jax.devices("cpu")[0]):
        inputs = jax.device_put(inputs)
        tangents = jax.device_put(tangents)
        actual = jax.jvp(blocked, inputs, tangents)
        expected = jax.jvp(explicit_chunks, inputs, tangents)
        cotangent = jnp.asarray(rng.standard_normal(actual[0].shape), dtype=dtype)
        _, pullback = jax.vjp(blocked, *inputs)
        actual_grad = pullback(cotangent)
        _, reference_pullback = jax.vjp(explicit_chunks, *inputs)
        expected_grad = reference_pullback(cotangent)

    for value, reference in zip((*actual, *actual_grad), (*expected, *expected_grad), strict=True):
        assert np.isfinite(value).all()
        np.testing.assert_allclose(value, reference, rtol=tol, atol=tol)


def test_direct_integral_evaluators_restore_target_grid_shape():
    X_src, _, density, density_vec, normal, area_elem = _direct_inputs()
    X_trg_grid = jnp.arange(36.0, dtype=jnp.float64).reshape((3, 3, 4)) / 7.0 + 2.0

    laplace = laplace_fxd_u_eval(X_src, X_trg_grid, density, area_elem, chunk_size=4, target_chunk_size=5)
    biot = biotsavart_fx_u_eval(X_src, X_trg_grid, density_vec, area_elem, chunk_size=4, target_chunk_size=5)
    dlayer = laplace_dx_u_eval(X_src, normal, X_trg_grid, density, area_elem, chunk_size=4, target_chunk_size=5)

    assert laplace.shape == (3, 12)
    assert biot.shape == (3, 12)
    assert dlayer.shape == (1, 12)


def test_double_layer_constant_is_solid_angle_indicator_for_torus():
    """The latest BIEST/SCTL convention gives D[1] = -1 inside, 0 outside."""
    nt = npol = 64
    phi = 2.0 * jnp.pi * jnp.arange(nt) / nt
    theta = 2.0 * jnp.pi * jnp.arange(npol) / npol
    phi2d, theta2d = jnp.meshgrid(phi, theta, indexing="ij")
    radius, major_radius = 0.4, 2.0
    X = jnp.stack(
        (
            (major_radius + radius * jnp.cos(theta2d)) * jnp.cos(phi2d),
            (major_radius + radius * jnp.cos(theta2d)) * jnp.sin(phi2d),
            radius * jnp.sin(theta2d),
        )
    )
    dX = grad2d(X, nt, npol)
    normal, area = surf_normal_area_elem(dX, X)
    targets = jnp.array(
        [[major_radius, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=X.dtype
    ).T

    value = laplace_dx_u_eval(
        X,
        normal,
        targets,
        jnp.ones((nt, npol)),
        area,
        chunk_size=256,
        target_chunk_size=2,
    ).reshape(-1)

    # The target inside the tube is only one minor radius from the surface.
    # The 64 x 64 periodic trapezoid rule resolves its solid angle to 4e-5.
    np.testing.assert_allclose(value, [-1.0, 0.0], atol=4e-5, rtol=0.0)


def test_laplace_vector_density_wrappers_match_componentwise_evaluations():
    X_src, X_trg, _, density_vec, _, area_elem = _direct_inputs()

    grad = laplace_fxd_u_eval_vec(X_src, X_trg, density_vec, area_elem, chunk_size=4, target_chunk_size=2)
    hess = laplace_fxd2_u_eval_vec(X_src, X_trg, density_vec, area_elem, chunk_size=4, target_chunk_size=2)

    for component in range(3):
        np.testing.assert_allclose(
            grad[component],
            laplace_fxd_u_eval(X_src, X_trg, density_vec[component], area_elem, chunk_size=4, target_chunk_size=2),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            hess[component],
            laplace_fxd2_u_eval(X_src, X_trg, density_vec[component], area_elem, chunk_size=4, target_chunk_size=2),
            rtol=1e-12,
            atol=1e-12,
        )


def test_field_period_target_coords_selects_first_period_and_validates_divisibility():
    X_quad = jnp.arange(3 * 12 * 6, dtype=jnp.float64).reshape((3, 12, 6))

    got = field_period_target_coords(X_quad, trg_nt=3, trg_np=2, nfp=2)

    np.testing.assert_allclose(got, X_quad[:, ::2, ::3][:, :3, :])
    assert got.shape == (3, 3, 2)

    with pytest.raises(ValueError, match="quad_nt"):
        field_period_target_coords(X_quad, trg_nt=4, trg_np=2, nfp=2)

    with pytest.raises(ValueError, match="quad_np"):
        field_period_target_coords(X_quad, trg_nt=3, trg_np=4, nfp=2)


def test_direct_integral_evaluators_validate_shapes_and_source_weights():
    X_src, X_trg, density, density_vec, normal, area_elem = _direct_inputs()

    with pytest.raises(ValueError, match="X_src and X_trg"):
        laplace_fxd_u_eval(X_src[0], X_trg, density, area_elem)

    with pytest.raises(ValueError, match="density/area_elem"):
        laplace_fxd_u_eval(X_src, X_trg, density[:, :-1], area_elem)

    with pytest.raises(ValueError, match="X_src, X_trg, density_vec"):
        biotsavart_fx_u_eval(X_src, X_trg, density_vec[:2], area_elem)

    with pytest.raises(ValueError, match="area_elem"):
        biotsavart_fxd_u_eval(X_src, X_trg, density_vec, area_elem[:, :-1])

    with pytest.raises(ValueError, match="X_src, X_trg, n_src"):
        laplace_dx_u_eval(X_src, normal[:2], X_trg, density, area_elem)


def test_empty_adaptive_schedules_are_rejected_before_resampling():
    X_src, X_trg, density, density_vec, _, _ = _direct_inputs()

    with pytest.raises(ValueError, match="levels"):
        computeB_offsurface_adaptive_schedule(X_src, density, density_vec, X_trg, levels=())

    with pytest.raises(ValueError, match="levels"):
        computeGradB_offsurface_adaptive_schedule(X_src, density, density_vec, X_trg, levels=())
