# Translated to Python/JAX and modified from:
#  virtual-casing, https://github.com/hiddenSymmetries/virtual-casing
#    include/virtual-casing.txx                 VirtualCasing::Setup, ComputeBext, ComputeGradBext
#                                               Authors: Dhairya Malhotra, Bharat Medasani
#    Copyright (C) 2021-2026 The Simons Foundation, Inc. and the virtual-casing authors
#  BIEST, https://github.com/dmalhotra/BIEST
#    include/biest/boundary_integ_op.txx        FieldPeriodBIOp::SetupSingular (quadrature grid)
#    Copyright (C) 2018-2026 The Simons Foundation, Inc. and the BIEST authors
#    Author: Dhairya Malhotra
# Modifications Copyright (C) 2026 the virtual_casing_jax authors
# SPDX-License-Identifier: Apache-2.0
"""Functional Virtual Casing API with differentiable geometry inputs."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .utils import concrete_value, resolve_chunk_sizes as _resolve_chunk_sizes, warn_if_x64_needed
from .surface_ops import (
    complete_vec_field,
    resample,
    rotate_toroidal,
    grad2d,
    surf_normal_area_elem,
    dot_prod,
    cross_prod,
)
from .integrals import (
    curl_single_layer_gradient,
    laplace_fxd_u_eval_singular,
    laplace_fxd_u_eval_vec_singular,
    laplace_fxd2_u_eval_singular,
    laplace_fxd2_u_eval_vec_singular,
    laplace_fxd_u_eval,
    laplace_fxd2_u_eval,
    laplace_fxd2_u_eval_vec,
    biotsavart_fx_u_eval,
    computeB_offsurface_adaptive,
    _offsurface_adapt_grid,
    _build_patch_indices,
    _fxd_u_patch_correction,
    _surface_cond,
    _target_strides,
    select_patch_dim,
)
from .kernels import laplace_fxd2_u, laplace_fxd_u, same_point_r2
from .singular_quadrature import precompute_singular

#: ``B_i = _CURL_PLUS_GRAD[i, j, k] grad_j G[density_k]`` for the densities ``(J, B.n)``.
_CURL_PLUS_GRAD = np.zeros((3, 3, 4))
for _i in range(3):
    _j, _k = (_i + 1) % 3, (_i + 2) % 3
    _CURL_PLUS_GRAD[_i, _j, _k], _CURL_PLUS_GRAD[_i, _k, _j], _CURL_PLUS_GRAD[_i, _i, 3] = 1.0, -1.0, 1.0
#: Up to this many tangents go through one linearization, beyond it through the rows of :func:`_B_jvp_columns`.
#: The two cost the same at 6 to 7 tangents on a GPU and 2 to 4 on a CPU, where the linearization loses little up to 6.
_FORWARD_COLUMNS = 6
#: Memory, in bytes, of one batch of targets in :func:`_B_jvp_columns`.
_JVP_BATCH_BYTES = 2**28


@dataclass(frozen=True)
class FunctionalSetup:
    """Static quadrature setup for functional API."""

    nfp: int
    nfp_eff: int
    half_period: bool
    surf_nt: int
    surf_np: int
    src_nt: int
    src_np: int
    trg_nt: int
    trg_np: int
    quad_nt: int
    quad_np: int
    patch_dim0: int
    patch_idx: jnp.ndarray
    orient: float


def _validate_on_surface_targets(X_trg, trg_nt: int, trg_np: int):
    if X_trg is None:
        return None
    X_trg = jnp.asarray(X_trg)
    expected = trg_nt * trg_np
    valid = (
        X_trg.ndim in (2, 3)
        and X_trg.shape[0] == 3
        and (
            (X_trg.ndim == 3 and X_trg.shape[1] * X_trg.shape[2] == expected)
            or (X_trg.ndim == 2 and X_trg.shape[1] == expected)
        )
    )
    if not valid:
        raise ValueError(
            "on-surface X_trg must have shape "
            f"(3, {trg_nt}, {trg_np}) or (3, {expected}); "
            "use an off-surface API for arbitrary targets"
        )
    return X_trg




def _resolve_pou_dtype(pou_dtype, value_dtype):
    if pou_dtype is None:
        return None
    if isinstance(pou_dtype, str):
        if pou_dtype.lower() == "auto":
            return jnp.float32 if value_dtype == jnp.float64 else value_dtype
        return jnp.dtype(pou_dtype)
    return jnp.dtype(pou_dtype)


def _resolve_patch_dtype(patch_dtype, value_dtype):
    if patch_dtype is None:
        return None
    if isinstance(patch_dtype, str):
        if patch_dtype.lower() == "auto":
            return jnp.float32 if value_dtype == jnp.float64 else value_dtype
        return jnp.dtype(patch_dtype)
    return jnp.dtype(patch_dtype)


def build_surface_coord(X, nfp: int, half_period: bool, surf_nt: int, surf_np: int, trg_nt: int):
    """Build full-field-period surface coordinates from base grid."""
    X = jnp.asarray(X).reshape((3, surf_nt, surf_np))
    if half_period:
        X0 = complete_vec_field(
            X,
            True,
            half_period,
            nfp,
            surf_nt,
            surf_np,
            -math.pi / (nfp * surf_nt * 2),
        )
        X1 = resample(X0, nfp * 2 * surf_nt, surf_np, nfp * 2 * (surf_nt + 1), surf_np)
        surface_coord = rotate_toroidal(
            X1,
            nfp * 2 * (surf_nt + 1),
            surf_np,
            math.pi / (nfp * trg_nt * 2),
        )
        nfp_eff = nfp * 2
    else:
        surface_coord = complete_vec_field(X, True, half_period, nfp, surf_nt, surf_np, 0.0)
        nfp_eff = nfp
    return surface_coord, int(nfp_eff)


def build_quad_setup(surface_coord, quad_nt: int, quad_np: int, *, orient: float | None = None):
    """Compute quadrature coordinates, derivatives, and normals."""
    surf_nt_full = int(surface_coord.shape[1])
    surf_np_full = int(surface_coord.shape[2])
    quad_coord = resample(surface_coord, surf_nt_full, surf_np_full, quad_nt, quad_np)
    dX = grad2d(quad_coord, quad_nt, quad_np)
    normal, area_elem, orient0 = surf_normal_area_elem(
        dX, quad_coord, return_orientation=True
    )
    if orient is None:
        orient = jax.lax.stop_gradient(orient0)
    else:
        normal = normal * (orient / orient0)
    return quad_coord, dX, normal, area_elem, orient


def build_patch_idx(quad_nt: int, quad_np: int, trg_nt: int, trg_np: int, nfp_eff: int, patch_dim0: int):
    """Build patch indices for singular quadrature."""
    skip_nt, skip_np = _target_strides(quad_nt, quad_np, trg_nt, trg_np, nfp_eff)
    t_idx = jnp.arange(trg_nt) * skip_nt
    p_idx = jnp.arange(trg_np) * skip_np
    tt, pp = jnp.meshgrid(t_idx, p_idx, indexing="ij")
    return _build_patch_indices(
        tt.reshape(-1),
        pp.reshape(-1),
        quad_nt,
        quad_np,
        patch_dim0,
    )


def select_patch_dim_from_geom(dX, quad_nt: int, quad_np: int, digits: int):
    """Select patch_dim0 from the surface condition of the primal geometry.

    The choice is discrete, so it carries no derivative.  It works under
    ``jax.grad``; under ``jax.jit`` or ``jax.vmap`` pass ``patch_dim0``.
    """
    cond = concrete_value(_surface_cond(dX, quad_nt, quad_np),
                          "The patch size is chosen from the surface geometry, which has no value "
                          "inside jax.jit or jax.vmap. Pass patch_dim0, or prepare_functional_setup() "
                          "on a concrete surface.")
    return select_patch_dim(int(digits), float(cond))


def target_surface_normal(
    X,
    *,
    nfp: int,
    half_period: bool,
    surf_nt: int,
    surf_np: int,
    trg_nt: int,
    trg_np: int,
    orient: float | None = None,
):
    """Return unit normals on the virtual-casing target grid."""
    surface_coord, nfp_eff = build_surface_coord(X, nfp, half_period, surf_nt, surf_np, trg_nt)
    surf_nt_full = int(surface_coord.shape[1])
    surf_np_full = int(surface_coord.shape[2])
    trg_coord = resample(
        surface_coord,
        surf_nt_full,
        surf_np_full,
        nfp_eff * trg_nt,
        trg_np,
    )
    dX = grad2d(trg_coord, nfp_eff * trg_nt, trg_np)
    normal, _, orient0 = surf_normal_area_elem(dX, trg_coord, return_orientation=True)
    if orient is not None:
        normal = normal * (orient / orient0)
    return normal[:, :trg_nt, :]


def prepare_functional_setup(
    X,
    *,
    digits: int,
    nfp: int,
    half_period: bool,
    surf_nt: int,
    surf_np: int,
    src_nt: int,
    src_np: int,
    trg_nt: int,
    trg_np: int,
    quad_nt: int,
    quad_np: int,
    patch_dim0: int | None = None,
    orient: float | None = None,
):
    """Prepare static quadrature setup for functional API.

    The patch size, when not provided, and the orientation are discrete
    choices taken from the primal geometry: this works under ``jax.grad`` but
    not inside ``jax.jit`` unless both are passed.
    """
    surface_coord, nfp_eff = build_surface_coord(X, nfp, half_period, surf_nt, surf_np, trg_nt)
    quad_coord, dX, normal, _, orient = build_quad_setup(
        surface_coord, quad_nt, quad_np, orient=orient
    )
    if patch_dim0 is None:
        patch_dim0 = select_patch_dim_from_geom(dX, quad_nt, quad_np, digits)
    patch_idx = build_patch_idx(quad_nt, quad_np, trg_nt, trg_np, nfp_eff, patch_dim0)
    return FunctionalSetup(
        nfp=int(nfp),
        nfp_eff=int(nfp_eff),
        half_period=bool(half_period),
        surf_nt=int(surf_nt),
        surf_np=int(surf_np),
        src_nt=int(src_nt),
        src_np=int(src_np),
        trg_nt=int(trg_nt),
        trg_np=int(trg_np),
        quad_nt=int(quad_nt),
        quad_np=int(quad_np),
        patch_dim0=int(patch_dim0),
        patch_idx=patch_idx,
        orient=float(concrete_value(orient, "Pass orient to prepare_functional_setup() inside jax.jit.")),
    )


def _compute_dtheta(nfp: int, half_period: bool, trg_nt: int, src_nt: int):
    if not half_period:
        return 0.0
    return math.pi * (1.0 / (nfp * trg_nt * 2) - 1.0 / (nfp * src_nt * 2))


def _complete_b0(B0, nfp: int, half_period: bool, src_nt: int, src_np: int, dtheta: float):
    B0 = jnp.asarray(B0).reshape((3, src_nt, src_np))
    return complete_vec_field(B0, False, half_period, nfp, src_nt, src_np, dtheta)


def _quad_geometry(X, *, digits, nfp, half_period, surf_nt, surf_np, trg_nt, trg_np, quad_nt, quad_np,
                   patch_dim0=None, patch_idx=None, orient=None):
    surface_coord, nfp_eff = build_surface_coord(X, nfp, half_period, surf_nt, surf_np, trg_nt)
    _target_strides(quad_nt, quad_np, trg_nt, trg_np, nfp_eff)
    quad_coord, dX, normal, _, orient = build_quad_setup(surface_coord, quad_nt, quad_np, orient=orient)
    if patch_dim0 is None:
        patch_dim0 = select_patch_dim_from_geom(dX, quad_nt, quad_np, digits)
    if patch_idx is None:
        patch_idx = build_patch_idx(quad_nt, quad_np, trg_nt, trg_np, nfp_eff, patch_dim0)
    return quad_coord, dX, normal, orient, nfp_eff, patch_dim0, patch_idx


def _source_densities(B0, quad_coord, normal, *, nfp, nfp_eff, half_period, src_nt, src_np, trg_nt):
    dtheta = _compute_dtheta(nfp, half_period, trg_nt, src_nt)
    B0_complete = _complete_b0(B0, nfp, half_period, src_nt, src_np, dtheta)
    B_quad = resample(B0_complete, nfp_eff * src_nt, src_np, quad_coord.shape[1], quad_coord.shape[2])
    return B0_complete, cross_prod(B_quad, normal), dot_prod(B_quad, normal)


def _B_on_quad(B0, quad_coord, dX, normal, orient, nfp_eff, patch_dim0, patch_idx, *, sign, digits, nfp,
               half_period, src_nt, src_np, trg_nt, trg_np, X_trg=None, jump_weight=0.5, chunk_size="auto",
               target_chunk_size="auto", pou_dtype=None, patch_dtype=None, interp_block_size="auto", remat=None):
    """Signed on-surface B on a built quadrature grid; the class and functional APIs share it."""
    value_dtype = jnp.asarray(B0).dtype
    warn_if_x64_needed(digits, value_dtype)
    X_trg = _validate_on_surface_targets(X_trg, trg_nt, trg_np)  # valid targets number trg_nt * trg_np
    chunk_size, target_chunk_size = _resolve_chunk_sizes(
        "b", chunk_size, target_chunk_size, nsrc=quad_coord.shape[1] * quad_coord.shape[2], ntrg=trg_nt * trg_np
    )
    B0_complete, J, BdotN = _source_densities(B0, quad_coord, normal, nfp=nfp, nfp_eff=nfp_eff,
                                              half_period=half_period, src_nt=src_nt, src_np=src_np, trg_nt=trg_nt)
    gradG = laplace_fxd_u_eval_singular(
        quad_coord, dX, jnp.concatenate((J, BdotN[None, ...]), axis=0), trg_nt, trg_np, nfp_eff, X_trg=X_trg,
        digits=digits, patch_dim0=patch_dim0, chunk_size=chunk_size, target_chunk_size=target_chunk_size,
        patch_idx=patch_idx, orient=orient, pou_dtype=_resolve_pou_dtype(pou_dtype, value_dtype),
        patch_dtype=_resolve_patch_dtype(patch_dtype, value_dtype), interp_block_size=interp_block_size,
        remat=True if remat is None else remat,
    )
    B_on = resample(B0_complete, nfp_eff * src_nt, src_np, nfp_eff * trg_nt, trg_np)[:, :trg_nt, :]
    return sign * (curl_single_layer_gradient(gradG[:3]) + gradG[3]) + jump_weight * B_on


def _compute_B_signed(X, B0, *, sign, digits, nfp, half_period, surf_nt, surf_np, src_nt, src_np, trg_nt, trg_np,
                      quad_nt, quad_np, patch_dim0=None, patch_idx=None, orient=None, **options):
    geometry = _quad_geometry(X, digits=digits, nfp=nfp, half_period=half_period, surf_nt=surf_nt,
                              surf_np=surf_np, trg_nt=trg_nt, trg_np=trg_np, quad_nt=quad_nt, quad_np=quad_np,
                              patch_dim0=patch_dim0, patch_idx=patch_idx, orient=orient)
    return _B_on_quad(B0, *geometry, sign=sign, digits=digits, nfp=nfp, half_period=half_period, src_nt=src_nt,
                      src_np=src_np, trg_nt=trg_nt, trg_np=trg_np, **options)


def compute_external_B_functional(
    X,
    B0,
    *,
    digits: int,
    nfp: int,
    half_period: bool,
    surf_nt: int,
    surf_np: int,
    src_nt: int,
    src_np: int,
    trg_nt: int,
    trg_np: int,
    quad_nt: int,
    quad_np: int,
    patch_dim0: int | None = None,
    patch_idx=None,
    orient: float | None = None,
    X_trg=None,
    chunk_size: int | str | None = "auto",
    target_chunk_size: int | str | None = "auto",
    pou_dtype=None,
    patch_dtype=None,
    interp_block_size: int | str | None = "auto",
    remat: bool | None = None,
):
    """Compute Bext with surface coordinates as differentiable inputs."""
    return _compute_B_signed(
        X,
        B0,
        sign=1.0,
        digits=digits,
        nfp=nfp,
        half_period=half_period,
        surf_nt=surf_nt,
        surf_np=surf_np,
        src_nt=src_nt,
        src_np=src_np,
        trg_nt=trg_nt,
        trg_np=trg_np,
        quad_nt=quad_nt,
        quad_np=quad_np,
        patch_dim0=patch_dim0,
        patch_idx=patch_idx,
        orient=orient,
        X_trg=X_trg,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
        pou_dtype=pou_dtype,
        patch_dtype=patch_dtype,
        interp_block_size=interp_block_size,
        remat=remat,
    )


def compute_external_B_normal_functional(
    X,
    B0,
    *,
    digits: int,
    nfp: int,
    half_period: bool,
    surf_nt: int,
    surf_np: int,
    src_nt: int,
    src_np: int,
    trg_nt: int,
    trg_np: int,
    quad_nt: int,
    quad_np: int,
    patch_dim0: int | None = None,
    patch_idx=None,
    orient: float | None = None,
    chunk_size: int | str | None = "auto",
    target_chunk_size: int | str | None = "auto",
    pou_dtype=None,
    patch_dtype=None,
    interp_block_size: int | str | None = "auto",
    remat: bool | None = None,
):
    """Compute on-surface Bext dot n with differentiable geometry inputs."""
    Bext = compute_external_B_functional(
        X,
        B0,
        digits=digits,
        nfp=nfp,
        half_period=half_period,
        surf_nt=surf_nt,
        surf_np=surf_np,
        src_nt=src_nt,
        src_np=src_np,
        trg_nt=trg_nt,
        trg_np=trg_np,
        quad_nt=quad_nt,
        quad_np=quad_np,
        patch_dim0=patch_dim0,
        patch_idx=patch_idx,
        orient=orient,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
        pou_dtype=pou_dtype,
        patch_dtype=patch_dtype,
        interp_block_size=interp_block_size,
        remat=remat,
    )
    normal = target_surface_normal(
        X,
        nfp=nfp,
        half_period=half_period,
        surf_nt=surf_nt,
        surf_np=surf_np,
        trg_nt=trg_nt,
        trg_np=trg_np,
        orient=orient,
    )
    return dot_prod(Bext, normal)


def _B_jvp_columns(X, B0, X_tangents, B0_tangents, *, sign, digits, nfp, half_period, surf_nt, surf_np, src_nt,
                   src_np, trg_nt, trg_np, quad_nt, quad_np, patch_dim0=None, patch_idx=None, orient=None,
                   pou_dtype=None, patch_dtype=None, interp_block_size="auto", chunk_size="auto",
                   target_chunk_size="auto", remat=None):
    """Signed on-surface B and its derivative along every tangent.

    A target's field has three components, so three reverse passes give its derivative in all the
    source values.  They are formed once per target and multiplied by all the tangents: the kernels
    are not evaluated again for each tangent.  A few tangents go through one linearization of the
    field instead.  Below float64 both would round before they meet the tangents and lose their
    cancellations, so there forward mode takes one tangent at a time.
    """
    X, B0, X_tangents = jnp.asarray(X), jnp.asarray(B0), jnp.asarray(X_tangents)
    ncols = X_tangents.shape[0]
    B0_tangents = (jnp.zeros((ncols,) + B0.shape, B0.dtype) if B0_tangents is None
                   else jnp.asarray(B0_tangents))
    double = X.dtype == B0.dtype == (_resolve_patch_dtype(patch_dtype, B0.dtype) or B0.dtype) == jnp.float64
    if ncols <= _FORWARD_COLUMNS or not double:
        field = partial(
            _compute_B_signed, sign=sign, digits=digits, nfp=nfp, half_period=half_period, surf_nt=surf_nt,
            surf_np=surf_np, src_nt=src_nt, src_np=src_np, trg_nt=trg_nt, trg_np=trg_np, quad_nt=quad_nt,
            quad_np=quad_np, patch_dim0=patch_dim0, patch_idx=patch_idx, orient=orient, pou_dtype=pou_dtype,
            patch_dtype=patch_dtype, interp_block_size=interp_block_size, chunk_size=chunk_size,
            target_chunk_size=target_chunk_size, remat=remat)
        if double:
            B, push = jax.linearize(field, X, B0)
            return B, jax.vmap(push)(X_tangents, B0_tangents)
        columns = jax.lax.map(lambda t: jax.jvp(field, (X, B0), t)[1], (X_tangents, B0_tangents))
        return field(X, B0), columns
    grid = dict(nfp=nfp, half_period=half_period, trg_nt=trg_nt)
    *_, orient, nfp_eff, patch_dim0, patch_idx = _quad_geometry(
        X, digits=digits, surf_nt=surf_nt, surf_np=surf_np, trg_np=trg_np, quad_nt=quad_nt, quad_np=quad_np,
        patch_dim0=patch_dim0, patch_idx=patch_idx, orient=orient, **grid)

    def sources(x, b0):  # on the quadrature grid: x, dx, densities (13, Ns), densities x area (4, Ns); B on the targets
        surface, _ = build_surface_coord(x, nfp, half_period, surf_nt, surf_np, trg_nt)
        coord, dX, normal, area, _ = build_quad_setup(surface, quad_nt, quad_np, orient=orient)
        full, J, BdotN = _source_densities(b0, coord, normal, nfp_eff=nfp_eff, src_nt=src_nt, src_np=src_np, **grid)
        density = jnp.concatenate((J, BdotN[None]))
        B_on = resample(full, nfp_eff * src_nt, src_np, nfp_eff * trg_nt, trg_np)[:, :trg_nt]
        return (jnp.concatenate((coord, dX, density)).reshape(13, -1), (density * area).reshape(4, -1), B_on)

    (patch, charge, B_on), push = jax.linearize(sources, X, B0)
    d_patch, d_charge, dB_on = jax.vmap(push)(X_tangents, B0_tangents)
    nsrc, dtype = patch.shape[1], patch.dtype
    d_patch = d_patch.transpose(2, 1, 0)  # (Ns, 13, ncols)
    # Every field period's sources are the first one's, rotated, so only the first one meets the tangents.
    one = nsrc // nfp
    d_far = jnp.concatenate((d_patch[:one, :3], d_charge.transpose(2, 1, 0)[:one]), axis=1).reshape(-1, ncols)
    angle = 2 * np.pi * np.arange(nfp) / nfp
    c, s, o = np.cos(angle), np.sin(angle), np.zeros(nfp)
    rotation = jnp.asarray(np.array([[c, -s, o], [s, c, o], [o, o, o + 1]]), dtype)

    precomp = precompute_singular(patch_dim0, int(patch_dim0 * 1.6), pou_dtype=_resolve_pou_dtype(pou_dtype, dtype),
                                  patch_dtype=_resolve_patch_dtype(patch_dtype, dtype))
    correction = _fxd_u_patch_correction(precomp, quad_nt, quad_np, dtype, interp_block_size)
    curl = jnp.asarray(_CURL_PLUS_GRAD, dtype)
    charge_curl = jnp.einsum("ijk,ks->sij", curl, charge)
    unit, center = jnp.ones(nsrc, dtype), precomp.ngrid // 2  # the patch's centre is the target itself

    def near(v):
        return jnp.einsum("ijk,kj->i", curl, correction(v[:3], v[3:9], v[9:], v[:3, center]))

    def target(idx):
        value, pullback = jax.vjp(near, patch[:, idx])
        rows, = jax.vmap(pullback)(jnp.eye(3, dtype=dtype))  # (3, 13, Ngrid)
        tangent = jnp.einsum("icg,gcn->in", rows, d_patch[idx])

        dx = patch[:3, idx[center]] - patch[:3].T
        eps = same_point_r2(patch[:3, idx[center]])
        kernel = laplace_fxd_u(dx, unit, eps)
        by_x = charge_curl @ laplace_fxd2_u(dx, unit, eps)  # (Ns, 3, 3): d B_i / d x_target
        by_charge = jnp.einsum("ijk,sj->sik", curl, kernel)

        def fold(r):  # vector rows of all field periods, rotated onto the first
            return jnp.einsum("psib,bap->sia", r.reshape(nfp, one, 3, 3), rotation)

        far = jnp.concatenate((-fold(by_x), fold(by_charge[..., :3]),
                               by_charge[..., 3:].reshape(nfp, one, 3, 1).sum(0)), axis=2)
        tangent = tangent + far.transpose(1, 0, 2).reshape(3, -1) @ d_far + by_x.sum(0) @ d_patch[idx[center], :3]
        return value + jnp.einsum("sij,sj->i", charge_curl, kernel), tangent

    per_target = patch.itemsize * (60 * nsrc + 13 * precomp.ngrid * (ncols + 6))
    batch = min(64, max(1, _JVP_BATCH_BYTES // per_target))
    value, tangent = jax.lax.map(target, patch_idx, batch_size=batch)
    shape = (3, trg_nt, trg_np)
    return (sign * value.T.reshape(shape) + 0.5 * B_on,
            sign * tangent.transpose(2, 1, 0).reshape((ncols,) + shape) + 0.5 * dB_on)


def compute_external_B_jvp_columns_functional(
    X,
    B0,
    X_tangents,
    B0_tangents=None,
    *,
    digits: int,
    nfp: int,
    half_period: bool,
    surf_nt: int,
    surf_np: int,
    src_nt: int,
    src_np: int,
    trg_nt: int,
    trg_np: int,
    quad_nt: int,
    quad_np: int,
    patch_dim0: int | None = None,
    patch_idx=None,
    orient: float | None = None,
    chunk_size: int | str | None = "auto",
    target_chunk_size: int | str | None = "auto",
    pou_dtype=None,
    patch_dtype=None,
    interp_block_size: int | str | None = "auto",
    remat: bool | None = None,
):
    """Return Bext and its derivative along many tangents.

    ``X_tangents`` has shape ``(ncols, 3, surf_nt, surf_np)``.
    ``B0_tangents`` has shape ``(ncols, 3, src_nt, src_np)``; when omitted
    the magnetic-field input is held fixed.  The returned tangent array has
    shape ``(ncols, 3, trg_nt, trg_np)``.

    In float64 and from seven tangents on, three reverse passes per target serve
    every tangent, so the cost hardly grows with ``ncols``.  Targets are then
    batched by memory: ``chunk_size``, ``target_chunk_size`` and ``remat`` act
    only otherwise.
    """
    return _B_jvp_columns(
        X, B0, X_tangents, B0_tangents, sign=1.0, digits=digits, nfp=nfp, half_period=half_period, surf_nt=surf_nt,
        surf_np=surf_np, src_nt=src_nt, src_np=src_np, trg_nt=trg_nt, trg_np=trg_np, quad_nt=quad_nt, quad_np=quad_np,
        patch_dim0=patch_dim0, patch_idx=patch_idx, orient=orient, pou_dtype=pou_dtype, patch_dtype=patch_dtype,
        interp_block_size=interp_block_size, chunk_size=chunk_size, target_chunk_size=target_chunk_size, remat=remat)


def compute_internal_B_jvp_columns_functional(X, B0, X_tangents, B0_tangents=None, **setup):
    """Return Bint and its derivative along many tangents.

    The tangents, the cost and the keywords ``setup`` are those of
    :func:`compute_external_B_jvp_columns_functional`.
    """
    return _B_jvp_columns(X, B0, X_tangents, B0_tangents, sign=-1.0, **setup)


def compute_external_B_normal_jvp_columns_functional(
    X,
    B0,
    X_tangents,
    B0_tangents=None,
    *,
    digits: int,
    nfp: int,
    half_period: bool,
    surf_nt: int,
    surf_np: int,
    src_nt: int,
    src_np: int,
    trg_nt: int,
    trg_np: int,
    quad_nt: int,
    quad_np: int,
    patch_dim0: int | None = None,
    patch_idx=None,
    orient: float | None = None,
    chunk_size: int | str | None = "auto",
    target_chunk_size: int | str | None = "auto",
    pou_dtype=None,
    patch_dtype=None,
    interp_block_size: int | str | None = "auto",
    remat: bool | None = None,
):
    """Return Bext dot n and multiple forward-mode tangent columns.

    ``X_tangents`` has shape ``(ncols, 3, surf_nt, surf_np)``.
    ``B0_tangents`` has shape ``(ncols, 3, src_nt, src_np)``; when omitted
    the magnetic-field input is held fixed.  The returned tangent array has
    shape ``(ncols, trg_nt, trg_np)``.
    """
    X_tangents = jnp.asarray(X_tangents)
    ncols = int(X_tangents.shape[0])
    if B0_tangents is None:
        B0_tangents = jnp.zeros((ncols,) + tuple(jnp.asarray(B0).shape), dtype=X_tangents.dtype)
    else:
        B0_tangents = jnp.asarray(B0_tangents)

    def normal_field(x, b0):
        return compute_external_B_normal_functional(
            x,
            b0,
            digits=digits,
            nfp=nfp,
            half_period=half_period,
            surf_nt=surf_nt,
            surf_np=surf_np,
            src_nt=src_nt,
            src_np=src_np,
            trg_nt=trg_nt,
            trg_np=trg_np,
            quad_nt=quad_nt,
            quad_np=quad_np,
            patch_dim0=patch_dim0,
            patch_idx=patch_idx,
            orient=orient,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
            pou_dtype=pou_dtype,
            patch_dtype=patch_dtype,
            interp_block_size=interp_block_size,
            remat=remat,
        )

    Bnormal, normal_linear = jax.linearize(normal_field, X, B0)
    columns = jax.vmap(normal_linear)(X_tangents, B0_tangents)
    return Bnormal, columns


def compute_internal_B_functional(
    X,
    B0,
    *,
    digits: int,
    nfp: int,
    half_period: bool,
    surf_nt: int,
    surf_np: int,
    src_nt: int,
    src_np: int,
    trg_nt: int,
    trg_np: int,
    quad_nt: int,
    quad_np: int,
    patch_dim0: int | None = None,
    patch_idx=None,
    orient: float | None = None,
    X_trg=None,
    chunk_size: int | str | None = "auto",
    target_chunk_size: int | str | None = "auto",
    pou_dtype=None,
    patch_dtype=None,
    interp_block_size: int | str | None = "auto",
    remat: bool | None = None,
):
    """Compute Bint with surface coordinates as differentiable inputs."""
    return _compute_B_signed(
        X,
        B0,
        sign=-1.0,
        digits=digits,
        nfp=nfp,
        half_period=half_period,
        surf_nt=surf_nt,
        surf_np=surf_np,
        src_nt=src_nt,
        src_np=src_np,
        trg_nt=trg_nt,
        trg_np=trg_np,
        quad_nt=quad_nt,
        quad_np=quad_np,
        patch_dim0=patch_dim0,
        patch_idx=patch_idx,
        orient=orient,
        X_trg=X_trg,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
        pou_dtype=pou_dtype,
        patch_dtype=patch_dtype,
        interp_block_size=interp_block_size,
        remat=remat,
    )


def _gradB_on_quad(B0, quad_coord, dX, normal, orient, nfp_eff, patch_dim0, patch_idx, *, sign, digits, nfp,
                   half_period, src_nt, src_np, trg_nt, trg_np, hedgehog_order=8, chunk_size="auto",
                   target_chunk_size="auto", pou_dtype=None, patch_dtype=None, interp_block_size="auto",
                   remat=None, scan_targets=False):
    """Signed on-surface grad B on a built quadrature grid; the class and functional APIs share it."""
    value_dtype = jnp.asarray(B0).dtype
    warn_if_x64_needed(digits, value_dtype)
    chunk_size, target_chunk_size = _resolve_chunk_sizes(
        "gradb", chunk_size, target_chunk_size, nsrc=quad_coord.shape[1] * quad_coord.shape[2],
        ntrg=trg_nt * trg_np,
    )
    _, J, BdotN = _source_densities(B0, quad_coord, normal, nfp=nfp, nfp_eff=nfp_eff, half_period=half_period,
                                    src_nt=src_nt, src_np=src_np, trg_nt=trg_nt)
    options = {
        "digits": digits, "patch_dim0": patch_dim0, "hedgehog_order": hedgehog_order, "chunk_size": chunk_size,
        "target_chunk_size": target_chunk_size, "patch_idx": patch_idx, "orient": orient,
        "pou_dtype": _resolve_pou_dtype(pou_dtype, value_dtype),
        "patch_dtype": _resolve_patch_dtype(patch_dtype, value_dtype),
        "interp_block_size": interp_block_size, "remat": True if remat is None else remat,
        "scan_targets": scan_targets, "hedgehog_side": "interior" if sign > 0 else "exterior",
    }
    gradG_J = laplace_fxd2_u_eval_vec_singular(quad_coord, dX, J, trg_nt, trg_np, nfp_eff, **options)
    gradgradG_BdotN = laplace_fxd2_u_eval_singular(quad_coord, dX, BdotN, trg_nt, trg_np, nfp_eff, **options)
    gradBvc = curl_single_layer_gradient(jnp.asarray(gradG_J).reshape((3, 3, 3, trg_nt, trg_np)))
    return (gradBvc + jnp.asarray(gradgradG_BdotN).reshape((3, 3, trg_nt, trg_np))) * sign


def _compute_gradB_signed(X, B0, *, sign, digits, nfp, half_period, surf_nt, surf_np, src_nt, src_np, trg_nt,
                          trg_np, quad_nt, quad_np, patch_dim0=None, patch_idx=None, orient=None, **options):
    geometry = _quad_geometry(X, digits=digits, nfp=nfp, half_period=half_period, surf_nt=surf_nt,
                              surf_np=surf_np, trg_nt=trg_nt, trg_np=trg_np, quad_nt=quad_nt, quad_np=quad_np,
                              patch_dim0=patch_dim0, patch_idx=patch_idx, orient=orient)
    return _gradB_on_quad(B0, *geometry, sign=sign, digits=digits, nfp=nfp, half_period=half_period,
                          src_nt=src_nt, src_np=src_np, trg_nt=trg_nt, trg_np=trg_np, **options)


def compute_external_gradB_functional(
    X,
    B0,
    *,
    digits: int,
    nfp: int,
    half_period: bool,
    surf_nt: int,
    surf_np: int,
    src_nt: int,
    src_np: int,
    trg_nt: int,
    trg_np: int,
    quad_nt: int,
    quad_np: int,
    patch_dim0: int | None = None,
    patch_idx=None,
    orient: float | None = None,
    hedgehog_order: int = 8,
    chunk_size: int | str | None = "auto",
    target_chunk_size: int | str | None = "auto",
    pou_dtype=None,
    patch_dtype=None,
    interp_block_size: int | str | None = "auto",
    remat: bool | None = None,
):
    """Compute GradBext with surface coordinates as differentiable inputs."""
    return _compute_gradB_signed(
        X,
        B0,
        sign=1.0,
        digits=digits,
        nfp=nfp,
        half_period=half_period,
        surf_nt=surf_nt,
        surf_np=surf_np,
        src_nt=src_nt,
        src_np=src_np,
        trg_nt=trg_nt,
        trg_np=trg_np,
        quad_nt=quad_nt,
        quad_np=quad_np,
        patch_dim0=patch_dim0,
        patch_idx=patch_idx,
        orient=orient,
        hedgehog_order=hedgehog_order,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
        pou_dtype=pou_dtype,
        patch_dtype=patch_dtype,
        interp_block_size=interp_block_size,
        remat=remat,
    )


def compute_internal_gradB_functional(
    X,
    B0,
    *,
    digits: int,
    nfp: int,
    half_period: bool,
    surf_nt: int,
    surf_np: int,
    src_nt: int,
    src_np: int,
    trg_nt: int,
    trg_np: int,
    quad_nt: int,
    quad_np: int,
    patch_dim0: int | None = None,
    patch_idx=None,
    orient: float | None = None,
    hedgehog_order: int = 8,
    chunk_size: int | str | None = "auto",
    target_chunk_size: int | str | None = "auto",
    pou_dtype=None,
    patch_dtype=None,
    interp_block_size: int | str | None = "auto",
    remat: bool | None = None,
):
    """Compute GradBint with surface coordinates as differentiable inputs."""
    return _compute_gradB_signed(
        X,
        B0,
        sign=-1.0,
        digits=digits,
        nfp=nfp,
        half_period=half_period,
        surf_nt=surf_nt,
        surf_np=surf_np,
        src_nt=src_nt,
        src_np=src_np,
        trg_nt=trg_nt,
        trg_np=trg_np,
        quad_nt=quad_nt,
        quad_np=quad_np,
        patch_dim0=patch_dim0,
        patch_idx=patch_idx,
        orient=orient,
        hedgehog_order=hedgehog_order,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
        pou_dtype=pou_dtype,
        patch_dtype=patch_dtype,
        interp_block_size=interp_block_size,
        remat=remat,
    )


def compute_external_B_offsurf_functional(
    X,
    B0,
    *,
    X_trg,
    digits: int,
    nfp: int,
    half_period: bool,
    surf_nt: int,
    surf_np: int,
    src_nt: int,
    src_np: int,
    trg_nt: int,
    trg_np: int,
    max_Nt: int = -1,
    max_Np: int = -1,
    max_levels: int = 6,
    chunk_size: int | str | None = "auto",
    target_chunk_size: int | str | None = "auto",
    adaptive: bool = True,
):
    """Compute off-surface Bext with differentiable geometry inputs."""
    warn_if_x64_needed(digits, jnp.asarray(B0).dtype)
    surface_coord, nfp_eff = build_surface_coord(X, nfp, half_period, surf_nt, surf_np, trg_nt)
    surf_nt_full = int(surface_coord.shape[1])
    surf_np_full = int(surface_coord.shape[2])
    patch_dim = 13
    base_nt = max(nfp_eff * src_nt, surf_nt_full, patch_dim)
    base_np = max(src_np, surf_np_full, patch_dim)

    X_src = resample(surface_coord, surf_nt_full, surf_np_full, base_nt, base_np)
    dX = grad2d(X_src, base_nt, base_np)
    normal, _ = surf_normal_area_elem(dX, X_src)

    dtheta = _compute_dtheta(nfp, half_period, trg_nt, src_nt)
    B0_complete = _complete_b0(B0, nfp, half_period, src_nt, src_np, dtheta)
    B_quad = resample(B0_complete, nfp_eff * src_nt, src_np, base_nt, base_np)
    J = cross_prod(B_quad, normal)
    BdotN = dot_prod(B_quad, normal)

    X_trg = jnp.asarray(X_trg)
    nsrc = X_src.shape[1] * X_src.shape[2]
    ntrg = X_trg.shape[1] * X_trg.shape[2] if X_trg.ndim == 3 else X_trg.shape[1]
    chunk_size, target_chunk_size = _resolve_chunk_sizes(
        "boff", chunk_size, target_chunk_size, nsrc=nsrc, ntrg=ntrg
    )
    if adaptive:
        out = computeB_offsurface_adaptive(
            X_src,
            BdotN,
            J,
            X_trg,
            digits=digits,
            max_Nt=max_Nt,
            max_Np=max_Np,
            max_levels=max_levels,
            ext=True,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
        )
    else:
        area_elem = surf_normal_area_elem(dX, X_src)[1]
        gradG = laplace_fxd_u_eval(
            X_src, X_trg, BdotN, area_elem, chunk_size=chunk_size, target_chunk_size=target_chunk_size
        )
        bs = biotsavart_fx_u_eval(
            X_src, X_trg, J, area_elem, chunk_size=chunk_size, target_chunk_size=target_chunk_size
        )
        out = gradG + bs
    return out


def compute_external_gradB_offsurf_functional(
    X,
    B0,
    *,
    X_trg,
    digits: int,
    nfp: int,
    half_period: bool,
    surf_nt: int,
    surf_np: int,
    src_nt: int,
    src_np: int,
    trg_nt: int,
    trg_np: int,
    max_Nt: int = -1,
    max_Np: int = -1,
    max_levels: int = 6,
    chunk_size: int | str | None = "auto",
    target_chunk_size: int | str | None = "auto",
    adaptive: bool = False,
):
    """Compute off-surface GradBext with differentiable geometry inputs."""
    warn_if_x64_needed(digits, jnp.asarray(B0).dtype)
    surface_coord, nfp_eff = build_surface_coord(X, nfp, half_period, surf_nt, surf_np, trg_nt)
    surf_nt_full = int(surface_coord.shape[1])
    surf_np_full = int(surface_coord.shape[2])
    patch_dim = 13
    base_nt = max(nfp_eff * src_nt, surf_nt_full, patch_dim)
    base_np = max(src_np, surf_np_full, patch_dim)

    X_src = resample(surface_coord, surf_nt_full, surf_np_full, base_nt, base_np)
    dX = grad2d(X_src, base_nt, base_np)
    normal, area_elem = surf_normal_area_elem(dX, X_src)

    dtheta = _compute_dtheta(nfp, half_period, trg_nt, src_nt)
    B0_complete = _complete_b0(B0, nfp, half_period, src_nt, src_np, dtheta)
    B_quad = resample(B0_complete, nfp_eff * src_nt, src_np, base_nt, base_np)
    J = cross_prod(B_quad, normal)
    BdotN = dot_prod(B_quad, normal)

    X_trg = jnp.asarray(X_trg)
    X_trg_flat = X_trg.reshape((3, -1)) if X_trg.ndim == 3 else X_trg
    nsrc = X_src.shape[1] * X_src.shape[2]
    ntrg = X_trg_flat.shape[1]
    chunk_size, target_chunk_size = _resolve_chunk_sizes(
        "gradb_off", chunk_size, target_chunk_size, nsrc=nsrc, ntrg=ntrg
    )

    def gradient(X_src, BdotN, J, area_elem):
        gradG_J = laplace_fxd2_u_eval_vec(
            X_src,
            X_trg_flat,
            J,
            area_elem,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
        )
        gradG_J = jnp.asarray(gradG_J).reshape((3, 3, 3, X_trg_flat.shape[1]))

        gradgradG_BdotN = laplace_fxd2_u_eval(
            X_src,
            X_trg_flat,
            BdotN,
            area_elem,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
        )
        gradgradG_BdotN = jnp.asarray(gradgradG_BdotN).reshape((3, 3, X_trg_flat.shape[1]))
        return curl_single_layer_gradient(gradG_J) + gradgradG_BdotN

    if adaptive:
        gradB = _offsurface_adapt_grid(
            X_src,
            BdotN,
            J,
            X_trg_flat,
            gradient,
            digits=digits,
            max_Nt=max_Nt,
            max_Np=max_Np,
            max_levels=max_levels,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
        )
    else:
        gradB = gradient(X_src, BdotN, J, area_elem)
    if X_trg.ndim == 3:
        return gradB.reshape((3, 3, X_trg.shape[1], X_trg.shape[2]))
    return gradB
