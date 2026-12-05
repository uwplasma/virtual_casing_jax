# Translated to Python/JAX and modified from:
#  BIEST, https://github.com/dmalhotra/BIEST
#    include/biest/singular_correction.hpp      SingularCorrection::Setup, operator()
#    include/biest/surface_op.txx               SurfaceOp::EvalSurfInteg, SetupSingularCorrection,
#                                               EvalSingularCorrection
#    include/biest/boundary_integ_op.txx        FieldPeriodBIOp::Eval
#    include/biest/vacuum-field.txx             VacuumFieldBase::EvalOffSurface, ExtVacuumField
#    Copyright (C) 2018-2026 The Simons Foundation, Inc. and the BIEST authors
#    Author: Dhairya Malhotra
# Modifications Copyright (C) 2026 the virtual_casing_jax authors
# SPDX-License-Identifier: Apache-2.0
"""Boundary integral evaluation (baseline direct-sum).

Source scan steps are checkpointed so reverse-mode differentiation recomputes
kernel intermediates per tile instead of saving them for every source/target
pair. Forward evaluation and the quadrature/accumulation order are unchanged.
"""
from __future__ import annotations

from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp

from .kernels import laplace_fxd_u, laplace_fxd2_u, biotsavart_fx_u, biotsavart_fxd_u, laplace_dx_u
from .surface_ops import upsample, resample, grad2d, surf_normal_area_elem, normal_orientation
from .singular_quadrature import precompute_singular, select_patch_dim, INTERP_ORDER

def _grid_to_polar(precomp, ngrid, dtype):
    """Dense (npolar, ngrid) Lagrange interpolation from the patch grid to the polar nodes.

    Each (polar node, grid node) pair occurs once, so building it is a scatter without
    collisions, and the polar-to-grid sum in the kernels becomes a matrix product: no
    colliding scatter-add, whose GPU atomics change the summation order run to run.
    """
    rows = jnp.arange(precomp.npolar)[:, None]
    cols = precomp.interp_idx.reshape((precomp.npolar, -1))
    w = precomp.M_G2P.reshape((precomp.npolar, -1))
    return jnp.zeros((precomp.npolar, ngrid), w.dtype).at[rows, cols].add(w).astype(dtype)


class OffsurfaceConvergenceError(RuntimeError):
    """Raised when eager off-surface refinement exhausts its finite budget."""

    def __init__(
        self,
        *,
        tolerance: float,
        achieved_error: float,
        nt: int,
        npol: int,
        levels: int,
    ):
        self.tolerance = float(tolerance)
        self.achieved_error = float(achieved_error)
        self.nt = int(nt)
        self.np = int(npol)
        self.levels = int(levels)
        super().__init__(
            "off-surface quadrature did not converge: "
            f"error={self.achieved_error:.6e}, "
            f"tolerance={self.tolerance:.6e}, "
            f"final_grid=({self.nt}, {self.np}), levels={self.levels}"
        )


def _flatten_soa(x, name: str):
    x = jnp.asarray(x)
    if x.ndim == 3:
        return x.reshape((x.shape[0], -1))
    if x.ndim == 2:
        return x
    raise ValueError(f"{name} must have shape (dof, nt, np) or (dof, n)")


def curl_single_layer_gradient(grad):
    """Assemble ``curl(G[J])`` from ``grad[J_component, derivative]``."""
    return jnp.stack(
        (grad[2, 1] - grad[1, 2], grad[0, 2] - grad[2, 0], grad[1, 0] - grad[0, 1])
    )


def _pad_to_multiple(x, axis: int, chunk: int):
    if chunk is None or chunk <= 0:
        return x, 0
    n = x.shape[axis]
    pad = (-n) % chunk
    if pad:
        pad_width = [(0, 0)] * x.ndim
        pad_width[axis] = (0, pad)
        x = jnp.pad(x, pad_width)
    return x, pad


def field_period_target_coords(X_quad, trg_nt: int, trg_np: int, nfp: int):
    """Select target coordinates used by FieldPeriodBIOp.

    X_quad: (3, quad_nt, quad_np) for the full NFP surface.
    Returns X_trg: (3, trg_nt, trg_np) for the first field period.
    """
    X_quad = jnp.asarray(X_quad)
    quad_nt = X_quad.shape[1]
    quad_np = X_quad.shape[2]
    if quad_nt % (nfp * trg_nt) != 0:
        raise ValueError("quad_nt must be divisible by nfp*trg_nt")
    if quad_np % trg_np != 0:
        raise ValueError("quad_np must be divisible by trg_np")
    skip_nt = quad_nt // (nfp * trg_nt)
    skip_np = quad_np // trg_np
    X_trg_full = X_quad[:, ::skip_nt, ::skip_np]
    return X_trg_full[:, :trg_nt, :]


def laplace_fxd_u_eval(
    X_src,
    X_trg,
    density,
    area_elem,
    *,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
):
    """Evaluate Laplace FxdU (grad single-layer) by direct quadrature.

    X_src: (3, nt, np) or (3, nsrc)
    X_trg: (3, nt, np) or (3, ntrg)
    density: (nt, np), (nsrc,), or multi-channel (K, nt, np) / (K, nsrc)
    area_elem: (nt, np) or (nsrc,)
    Returns: (3, ntrg) for scalar density, or (K, 3, ntrg) for multi-channel.
    """
    X_src = _flatten_soa(X_src, "X_src")
    X_trg = _flatten_soa(X_trg, "X_trg")
    area_elem = jnp.asarray(area_elem).reshape(-1)

    if X_src.shape[0] != 3 or X_trg.shape[0] != 3:
        raise ValueError("X_src and X_trg must be 3D coordinates in SoA layout")

    nsrc = X_src.shape[1]
    ntrg = X_trg.shape[1]
    if area_elem.shape[0] != nsrc:
        raise ValueError("density/area_elem must match source grid size")

    density_arr = jnp.asarray(density)
    multi = (density_arr.ndim == 3) or (
        density_arr.ndim == 2 and density_arr.shape[1] == nsrc and density_arr.size != nsrc
    )
    if multi:
        k_ch = density_arr.shape[0]
        density_flat = density_arr.reshape((k_ch, -1))
        if density_flat.shape[1] != nsrc:
            raise ValueError("density/area_elem must match source grid size")
        weights = density_flat * area_elem[None, :]  # (K, nsrc)
    else:
        density_flat = density_arr.reshape(-1)
        if density_flat.shape[0] != nsrc:
            raise ValueError("density/area_elem must match source grid size")
        weights = density_flat * area_elem  # (nsrc,)

    Xs = jnp.transpose(X_src, (1, 0))  # (nsrc, 3)
    Xt = jnp.transpose(X_trg, (1, 0))  # (ntrg, 3)

    def _tile_sum(dx, wc):
        if multi:
            g = laplace_fxd_u(dx, jnp.ones((dx.shape[1],), dtype=dx.dtype))
            return jnp.einsum("tsj,ks->ktj", g, wc)
        return jnp.sum(laplace_fxd_u(dx, wc), axis=1)

    if chunk_size is None or chunk_size <= 0:
        if target_chunk_size is None or target_chunk_size <= 0:
            dx = Xt[:, None, :] - Xs[None, :, :]
            out = _tile_sum(dx, weights)
            return jnp.transpose(out, (0, 2, 1)) if multi else jnp.transpose(out, (1, 0))
        chunk_size = 0

    # Pad sources to chunk size
    Xs, pad_src = _pad_to_multiple(Xs, 0, chunk_size if chunk_size > 0 else 1)
    if pad_src:
        weights = jnp.pad(weights, ((0, 0), (0, pad_src)) if multi else (0, pad_src))
    nsrc_pad = Xs.shape[0]
    n_chunks = 1 if chunk_size <= 0 else nsrc_pad // chunk_size
    c_len = nsrc_pad if chunk_size <= 0 else chunk_size
    X_chunks = Xs.reshape((n_chunks, c_len, 3))
    w_chunks = (
        weights.reshape((k_ch, n_chunks, c_len)).transpose(1, 0, 2)
        if multi
        else weights.reshape((n_chunks, c_len))
    )

    if target_chunk_size is None or target_chunk_size <= 0:
        @partial(jax.checkpoint, prevent_cse=False)
        def scan_fn(acc, xs):
            Xc, wc = xs
            dx = Xt[:, None, :] - Xc[None, :, :]
            return acc + _tile_sum(dx, wc), None

        init = jnp.zeros((k_ch, ntrg, 3) if multi else (ntrg, 3), dtype=Xs.dtype)
        out, _ = jax.lax.scan(scan_fn, init, (X_chunks, w_chunks))
        return jnp.transpose(out, (0, 2, 1)) if multi else jnp.transpose(out, (1, 0))

    # Target blocking
    Xt, _ = _pad_to_multiple(Xt, 0, target_chunk_size)
    ntrg_pad = Xt.shape[0]
    n_tchunks = ntrg_pad // target_chunk_size
    Xt_chunks = Xt.reshape((n_tchunks, target_chunk_size, 3))

    def eval_chunk(Xt_chunk):
        @partial(jax.checkpoint, prevent_cse=False)
        def scan_fn(acc, xs):
            Xc, wc = xs
            dx = Xt_chunk[:, None, :] - Xc[None, :, :]
            return acc + _tile_sum(dx, wc), None

        init = jnp.zeros((k_ch, target_chunk_size, 3) if multi else (target_chunk_size, 3), dtype=Xs.dtype)
        out, _ = jax.lax.scan(scan_fn, init, (X_chunks, w_chunks))
        return out

    _, outs = jax.lax.scan(lambda c, x: (c, eval_chunk(x)), None, Xt_chunks)
    if multi:
        out = jnp.transpose(outs, (1, 0, 2, 3)).reshape((k_ch, ntrg_pad, 3))[:, :ntrg, :]
        return jnp.transpose(out, (0, 2, 1))
    out = outs.reshape((ntrg_pad, 3))[:ntrg]
    return jnp.transpose(out, (1, 0))


def laplace_fxd2_u_eval(
    X_src,
    X_trg,
    density,
    area_elem,
    *,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
):
    """Evaluate Laplace Fxd2U (second derivatives) by direct quadrature."""
    X_src = _flatten_soa(X_src, "X_src")
    X_trg = _flatten_soa(X_trg, "X_trg")
    density = jnp.asarray(density).reshape(-1)
    area_elem = jnp.asarray(area_elem).reshape(-1)

    if X_src.shape[0] != 3 or X_trg.shape[0] != 3:
        raise ValueError("X_src and X_trg must be 3D in SoA layout")

    nsrc = X_src.shape[1]
    ntrg = X_trg.shape[1]
    if density.shape[0] != nsrc or area_elem.shape[0] != nsrc:
        raise ValueError("density/area_elem must match source grid size")

    weights = density * area_elem
    Xs = jnp.transpose(X_src, (1, 0))
    Xt = jnp.transpose(X_trg, (1, 0))

    if chunk_size is None or chunk_size <= 0:
        if target_chunk_size is None or target_chunk_size <= 0:
            dx = Xt[:, None, :] - Xs[None, :, :]
            contrib = laplace_fxd2_u(dx, weights)
            out = jnp.sum(contrib, axis=1)
            out = out.reshape((ntrg, 9))
            return jnp.transpose(out, (1, 0))
        chunk_size = 0

    Xs, pad_src = _pad_to_multiple(Xs, 0, chunk_size if chunk_size > 0 else 1)
    if pad_src:
        weights = jnp.pad(weights, (0, pad_src))
    nsrc_pad = Xs.shape[0]
    n_chunks = 1 if chunk_size <= 0 else nsrc_pad // chunk_size
    if chunk_size <= 0:
        X_chunks = Xs.reshape((1, nsrc_pad, 3))
        W_chunks = weights.reshape((1, nsrc_pad))
    else:
        X_chunks = Xs.reshape((n_chunks, chunk_size, 3))
        W_chunks = weights.reshape((n_chunks, chunk_size))

    if target_chunk_size is None or target_chunk_size <= 0:
        @partial(jax.checkpoint, prevent_cse=False)
        def scan_fn(acc, xs):
            Xc, Wc = xs
            dx = Xt[:, None, :] - Xc[None, :, :]
            contrib = laplace_fxd2_u(dx, Wc)
            acc = acc + jnp.sum(contrib, axis=1)
            return acc, None

        init = jnp.zeros((ntrg, 3, 3), dtype=Xs.dtype)
        out, _ = jax.lax.scan(scan_fn, init, (X_chunks, W_chunks))
        out = out.reshape((ntrg, 9))
        return jnp.transpose(out, (1, 0))

    Xt, pad_trg = _pad_to_multiple(Xt, 0, target_chunk_size)
    ntrg_pad = Xt.shape[0]
    n_tchunks = ntrg_pad // target_chunk_size
    Xt_chunks = Xt.reshape((n_tchunks, target_chunk_size, 3))

    def eval_chunk(Xt_chunk):
        @partial(jax.checkpoint, prevent_cse=False)
        def scan_fn(acc, xs):
            Xc, Wc = xs
            dx = Xt_chunk[:, None, :] - Xc[None, :, :]
            contrib = laplace_fxd2_u(dx, Wc)
            acc = acc + jnp.sum(contrib, axis=1)
            return acc, None

        init = jnp.zeros((target_chunk_size, 3, 3), dtype=Xs.dtype)
        out, _ = jax.lax.scan(scan_fn, init, (X_chunks, W_chunks))
        out = out.reshape((target_chunk_size, 9))
        return out

    _, outs = jax.lax.scan(lambda c, x: (c, eval_chunk(x)), None, Xt_chunks)
    out = outs.reshape((ntrg_pad, 9))[:ntrg]
    return jnp.transpose(out, (1, 0))


def laplace_fxd2_u_eval_vec(
    X_src,
    X_trg,
    density_vec,
    area_elem,
    *,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
):
    """Vector-density wrapper for Laplace Fxd2U."""
    density_vec = _flatten_soa(density_vec, "density_vec")
    return jax.vmap(
        lambda dens: laplace_fxd2_u_eval(
            X_src,
            X_trg,
            dens,
            area_elem,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
        ),
        in_axes=0,
        out_axes=0,
    )(density_vec)


def laplace_fxd_u_eval_vec(
    X_src,
    X_trg,
    density_vec,
    area_elem,
    *,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
):
    """Vector-density wrapper for Laplace FxdU.

    density_vec: (3, nt, np) or (3, nsrc)
    Returns: (3, 3, ntrg) with first index over density component.
    """
    return laplace_fxd_u_eval(
        X_src,
        X_trg,
        _flatten_soa(density_vec, "density_vec"),
        area_elem,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
    )


def biotsavart_fx_u_eval(
    X_src,
    X_trg,
    density_vec,
    area_elem,
    *,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
):
    """Evaluate Biot-Savart FxU by direct quadrature.

    density_vec: (3, nt, np) or (3, nsrc)
    Returns: (3, ntrg) or (3, nt, np) matching X_trg layout.
    """
    X_src = _flatten_soa(X_src, "X_src")
    X_trg = _flatten_soa(X_trg, "X_trg")
    density_vec = _flatten_soa(density_vec, "density_vec")
    area_elem = jnp.asarray(area_elem).reshape(-1)

    if X_src.shape[0] != 3 or X_trg.shape[0] != 3 or density_vec.shape[0] != 3:
        raise ValueError("X_src, X_trg, density_vec must be 3D in SoA layout")

    nsrc = X_src.shape[1]
    ntrg = X_trg.shape[1]
    if area_elem.shape[0] != nsrc:
        raise ValueError("area_elem must match source grid size")

    weights = density_vec * area_elem[None, :]
    Xs = jnp.transpose(X_src, (1, 0))  # (nsrc, 3)
    Xt = jnp.transpose(X_trg, (1, 0))  # (ntrg, 3)

    if chunk_size is None or chunk_size <= 0:
        if target_chunk_size is None or target_chunk_size <= 0:
            dx = Xt[:, None, :] - Xs[None, :, :]
            fvec = jnp.transpose(weights, (1, 0))[None, :, :]
            contrib = biotsavart_fx_u(dx, fvec)
            out = jnp.sum(contrib, axis=1)
            return jnp.transpose(out, (1, 0))
        chunk_size = 0

    Xs, pad_src = _pad_to_multiple(Xs, 0, chunk_size if chunk_size > 0 else 1)
    if pad_src:
        weights = jnp.pad(weights, ((0, 0), (0, pad_src)))
    nsrc_pad = Xs.shape[0]
    n_chunks = 1 if chunk_size <= 0 else nsrc_pad // chunk_size
    if chunk_size <= 0:
        X_chunks = Xs.reshape((1, nsrc_pad, 3))
        W_chunks = weights.reshape((3, 1, nsrc_pad)).transpose(1, 2, 0)
    else:
        X_chunks = Xs.reshape((n_chunks, chunk_size, 3))
        W_chunks = weights.reshape((3, n_chunks, chunk_size)).transpose(1, 2, 0)

    if target_chunk_size is None or target_chunk_size <= 0:
        @partial(jax.checkpoint, prevent_cse=False)
        def scan_fn(acc, xs):
            Xc, Wc = xs
            dx = Xt[:, None, :] - Xc[None, :, :]
            fvec = Wc[None, :, :]
            contrib = biotsavart_fx_u(dx, fvec)
            acc = acc + jnp.sum(contrib, axis=1)
            return acc, None

        init = jnp.zeros((ntrg, 3), dtype=Xs.dtype)
        out, _ = jax.lax.scan(scan_fn, init, (X_chunks, W_chunks))
        return jnp.transpose(out, (1, 0))

    Xt, pad_trg = _pad_to_multiple(Xt, 0, target_chunk_size)
    ntrg_pad = Xt.shape[0]
    n_tchunks = ntrg_pad // target_chunk_size
    Xt_chunks = Xt.reshape((n_tchunks, target_chunk_size, 3))

    def eval_chunk(Xt_chunk):
        @partial(jax.checkpoint, prevent_cse=False)
        def scan_fn(acc, xs):
            Xc, Wc = xs
            dx = Xt_chunk[:, None, :] - Xc[None, :, :]
            fvec = Wc[None, :, :]
            contrib = biotsavart_fx_u(dx, fvec)
            acc = acc + jnp.sum(contrib, axis=1)
            return acc, None

        init = jnp.zeros((target_chunk_size, 3), dtype=Xs.dtype)
        out, _ = jax.lax.scan(scan_fn, init, (X_chunks, W_chunks))
        return out

    _, outs = jax.lax.scan(lambda c, x: (c, eval_chunk(x)), None, Xt_chunks)
    out = outs.reshape((ntrg_pad, 3))[:ntrg]
    return jnp.transpose(out, (1, 0))


def biotsavart_fxd_u_eval(
    X_src,
    X_trg,
    density_vec,
    area_elem,
    *,
    chunk_size: int = 512,
    target_chunk_size: int | None = None,
):
    """Evaluate Biot-Savart FxdU by direct quadrature.

    density_vec: (3, nt, np) or (3, nsrc)
    Returns: (3, 3, ntrg) or (3, 3, nt, np) matching X_trg layout.
    """
    X_src = _flatten_soa(X_src, "X_src")
    X_trg = _flatten_soa(X_trg, "X_trg")
    density_vec = _flatten_soa(density_vec, "density_vec")
    area_elem = jnp.asarray(area_elem).reshape(-1)

    if X_src.shape[0] != 3 or X_trg.shape[0] != 3 or density_vec.shape[0] != 3:
        raise ValueError("X_src, X_trg, density_vec must be 3D in SoA layout")

    nsrc = X_src.shape[1]
    ntrg = X_trg.shape[1]
    if area_elem.shape[0] != nsrc:
        raise ValueError("area_elem must match source grid size")

    weights = density_vec * area_elem[None, :]
    Xs = jnp.transpose(X_src, (1, 0))  # (nsrc, 3)
    Xt = jnp.transpose(X_trg, (1, 0))  # (ntrg, 3)

    if chunk_size is None or chunk_size <= 0:
        if target_chunk_size is None or target_chunk_size <= 0:
            dx = Xt[:, None, :] - Xs[None, :, :]
            fvec = jnp.transpose(weights, (1, 0))[None, :, :]
            contrib = biotsavart_fxd_u(dx, fvec)
            out = jnp.sum(contrib, axis=1)
            return jnp.transpose(out, (1, 2, 0))
        chunk_size = 0

    Xs, pad_src = _pad_to_multiple(Xs, 0, chunk_size if chunk_size > 0 else 1)
    if pad_src:
        weights = jnp.pad(weights, ((0, 0), (0, pad_src)))
    nsrc_pad = Xs.shape[0]
    n_chunks = 1 if chunk_size <= 0 else nsrc_pad // chunk_size
    if chunk_size <= 0:
        X_chunks = Xs.reshape((1, nsrc_pad, 3))
        W_chunks = weights.reshape((3, 1, nsrc_pad)).transpose(1, 2, 0)
    else:
        X_chunks = Xs.reshape((n_chunks, chunk_size, 3))
        W_chunks = weights.reshape((3, n_chunks, chunk_size)).transpose(1, 2, 0)

    if target_chunk_size is None or target_chunk_size <= 0:
        @partial(jax.checkpoint, prevent_cse=False)
        def scan_fn(acc, xs):
            Xc, Wc = xs
            dx = Xt[:, None, :] - Xc[None, :, :]
            fvec = Wc[None, :, :]
            contrib = biotsavart_fxd_u(dx, fvec)
            acc = acc + jnp.sum(contrib, axis=1)
            return acc, None

        init = jnp.zeros((ntrg, 3, 3), dtype=Xs.dtype)
        out, _ = jax.lax.scan(scan_fn, init, (X_chunks, W_chunks))
        return jnp.transpose(out, (1, 2, 0))

    Xt, pad_trg = _pad_to_multiple(Xt, 0, target_chunk_size)
    ntrg_pad = Xt.shape[0]
    n_tchunks = ntrg_pad // target_chunk_size
    Xt_chunks = Xt.reshape((n_tchunks, target_chunk_size, 3))

    def eval_chunk(Xt_chunk):
        @partial(jax.checkpoint, prevent_cse=False)
        def scan_fn(acc, xs):
            Xc, Wc = xs
            dx = Xt_chunk[:, None, :] - Xc[None, :, :]
            fvec = Wc[None, :, :]
            contrib = biotsavart_fxd_u(dx, fvec)
            acc = acc + jnp.sum(contrib, axis=1)
            return acc, None

        init = jnp.zeros((target_chunk_size, 3, 3), dtype=Xs.dtype)
        out, _ = jax.lax.scan(scan_fn, init, (X_chunks, W_chunks))
        return out

    _, outs = jax.lax.scan(lambda c, x: (c, eval_chunk(x)), None, Xt_chunks)
    out = outs.reshape((ntrg_pad, 3, 3))[:ntrg]
    return jnp.transpose(out, (1, 2, 0))


def laplace_dx_u_eval(
    X_src,
    n_src,
    X_trg,
    density,
    area_elem,
    *,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
):
    """Evaluate Laplace DxU (double-layer) by direct quadrature."""
    X_src = _flatten_soa(X_src, "X_src")
    n_src = _flatten_soa(n_src, "n_src")
    X_trg = _flatten_soa(X_trg, "X_trg")
    density = jnp.asarray(density).reshape(-1)
    area_elem = jnp.asarray(area_elem).reshape(-1)

    if X_src.shape[0] != 3 or X_trg.shape[0] != 3 or n_src.shape[0] != 3:
        raise ValueError("X_src, X_trg, n_src must be 3D in SoA layout")

    nsrc = X_src.shape[1]
    ntrg = X_trg.shape[1]
    if density.shape[0] != nsrc or area_elem.shape[0] != nsrc:
        raise ValueError("density/area_elem must match source grid size")

    weights = density * area_elem
    Xs = jnp.transpose(X_src, (1, 0))
    Ns = jnp.transpose(n_src, (1, 0))
    Xt = jnp.transpose(X_trg, (1, 0))

    if chunk_size is None or chunk_size <= 0:
        if target_chunk_size is None or target_chunk_size <= 0:
            dx = Xt[:, None, :] - Xs[None, :, :]
            n = Ns[None, :, :]
            contrib = laplace_dx_u(dx, n, weights)
            out = jnp.sum(contrib, axis=1)
            return out.reshape((1, ntrg))
        chunk_size = 0

    Xs, pad_src = _pad_to_multiple(Xs, 0, chunk_size if chunk_size > 0 else 1)
    if pad_src:
        Ns = jnp.pad(Ns, ((0, pad_src), (0, 0)))
        weights = jnp.pad(weights, (0, pad_src))
    nsrc_pad = Xs.shape[0]
    n_chunks = 1 if chunk_size <= 0 else nsrc_pad // chunk_size
    if chunk_size <= 0:
        X_chunks = Xs.reshape((1, nsrc_pad, 3))
        N_chunks = Ns.reshape((1, nsrc_pad, 3))
        W_chunks = weights.reshape((1, nsrc_pad))
    else:
        X_chunks = Xs.reshape((n_chunks, chunk_size, 3))
        N_chunks = Ns.reshape((n_chunks, chunk_size, 3))
        W_chunks = weights.reshape((n_chunks, chunk_size))

    if target_chunk_size is None or target_chunk_size <= 0:
        @partial(jax.checkpoint, prevent_cse=False)
        def scan_fn(acc, xs):
            Xc, Nc, Wc = xs
            dx = Xt[:, None, :] - Xc[None, :, :]
            n = Nc[None, :, :]
            contrib = laplace_dx_u(dx, n, Wc)
            acc = acc + jnp.sum(contrib, axis=1)
            return acc, None

        init = jnp.zeros((ntrg,), dtype=Xs.dtype)
        out, _ = jax.lax.scan(scan_fn, init, (X_chunks, N_chunks, W_chunks))
        return out.reshape((1, ntrg))

    Xt, pad_trg = _pad_to_multiple(Xt, 0, target_chunk_size)
    ntrg_pad = Xt.shape[0]
    n_tchunks = ntrg_pad // target_chunk_size
    Xt_chunks = Xt.reshape((n_tchunks, target_chunk_size, 3))

    def eval_chunk(Xt_chunk):
        @partial(jax.checkpoint, prevent_cse=False)
        def scan_fn(acc, xs):
            Xc, Nc, Wc = xs
            dx = Xt_chunk[:, None, :] - Xc[None, :, :]
            n = Nc[None, :, :]
            contrib = laplace_dx_u(dx, n, Wc)
            acc = acc + jnp.sum(contrib, axis=1)
            return acc, None

        init = jnp.zeros((target_chunk_size,), dtype=Xs.dtype)
        out, _ = jax.lax.scan(scan_fn, init, (X_chunks, N_chunks, W_chunks))
        return out

    _, outs = jax.lax.scan(lambda c, x: (c, eval_chunk(x)), None, Xt_chunks)
    out = outs.reshape((ntrg_pad,))[:ntrg]
    return out.reshape((1, ntrg))


def computeB_offsurface_baseline(
    X_src,
    BdotN,
    J,
    Xt,
    upsample_factor: int = 1,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
    ext: bool = True,
):
    """Baseline off-surface evaluation using direct quadrature.

    This mirrors ExtVacuumField behavior (no singular correction) with
    optional upsampling for improved accuracy.
    """
    X_src = jnp.asarray(X_src)
    BdotN = jnp.asarray(BdotN)
    J = jnp.asarray(J)

    nt = X_src.shape[1]
    npol = X_src.shape[2]

    if upsample_factor > 1:
        nt1 = nt * upsample_factor
        np1 = npol * upsample_factor
        X_src = upsample(X_src, nt, npol, nt1, np1)
        BdotN = upsample(BdotN[None, ...], nt, npol, nt1, np1)[0]
        J = upsample(J, nt, npol, nt1, np1)

    dX = grad2d(X_src, X_src.shape[1], X_src.shape[2])
    _, area_elem = surf_normal_area_elem(dX, X_src)

    sign = 1.0 if ext else -1.0
    gradG = laplace_fxd_u_eval(
        X_src,
        Xt,
        BdotN,
        area_elem,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
    )
    bs = biotsavart_fx_u_eval(
        X_src,
        Xt,
        J,
        area_elem,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
    )
    return sign * (gradG + bs)


def computeB_offsurface_adaptive(
    X_src,
    BdotN,
    J,
    Xt,
    digits: int = 5,
    max_Nt: int = -1,
    max_Np: int = -1,
    max_levels: int = 6,
    ext: bool = True,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
):
    """Adaptive off-surface evaluation matching ExtVacuumField logic."""
    X_src, BdotN, J, area_elem = _offsurface_adapt_grid(
        X_src,
        BdotN,
        J,
        Xt,
        digits=digits,
        max_Nt=max_Nt,
        max_Np=max_Np,
        max_levels=max_levels,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
    )

    sign = 1.0 if ext else -1.0
    gradG = laplace_fxd_u_eval(
        X_src,
        Xt,
        BdotN,
        area_elem,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
    )
    bs = biotsavart_fx_u_eval(
        X_src,
        Xt,
        J,
        area_elem,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
    )
    return sign * (gradG + bs)


def source_field_scale(BdotN, J):
    """RMS field magnitude on the source surface.

    ``J = B x n`` and ``BdotN = B . n`` with a unit normal, so
    ``|J|^2 + BdotN^2 = |B|^2``.  Off-surface field differences are divided by
    this to give a dimensionless error estimate comparable with ``10**-digits``.
    """
    return jnp.sqrt(
        jnp.mean(jnp.sum(jnp.asarray(J) ** 2, axis=0) + jnp.asarray(BdotN) ** 2)
    )


def _level_densities(BdotN, J, normal_base, normal_lvl, nt0, np0, nt, npol):
    """Layer densities ``(B . n, B x n)`` on a schedule level.

    Interpolating the products themselves from the base grid leaves a floor of
    about 1e-8 under every finer level: they are exact at the base nodes but
    not band-limited between them.  Recover the field pointwise on the base
    grid, ``B = (B . n) n + n x (B x n)``, interpolate that, and form the
    products with the level's own normal.
    """
    B_base = BdotN[None] * normal_base + jnp.cross(normal_base, J, axis=0)
    B_lvl = resample(B_base, nt0, np0, nt, npol)
    return jnp.sum(B_lvl * normal_lvl, axis=0), jnp.cross(B_lvl, normal_lvl, axis=0)


def _refine_by_estimate(level_result, level_potential, levels, tol, scale_fn):
    """Refine while a calibrated error estimate, not a self-test, exceeds ``tol``.

    The estimate of the level-``k`` result is
    ``max(q_k, (|F_k - F_(k-1)| / scale) ** 2)`` with
    ``q_k = min(|U_k|, |1 + U_k|)``.  ``U_k`` is the double-layer potential of
    a unit density, exactly ``0`` at a target outside the surface and ``-1``
    inside it, so ``q_k`` measures the quadrature error directly on either
    side.  Halving the spacing squares the periodic-trapezoid error factor
    ``exp(-2 pi d / h)``, so the squared relative change between two levels
    extrapolates the finer level's error from the coarser one; it is this term
    that sees how well the layer densities themselves are resolved.
    ``scale_fn(result)`` supplies the denominator that makes the change
    dimensionless: the field schedule divides by the RMS field on the source
    surface, the scale this estimate was calibrated against, while the
    gradient schedule, for which no such absolute scale exists, divides by the
    RMS of its own result over the targets.

    ``q_k`` alone is the double-layer self-test that chose the level before.
    Being side-agnostic is right; relying on it alone was not: it is blind to
    the resolution of the layer densities, and was measured keeping a level
    whose relative error reached 0.3 against a 1e-4 tolerance.

    Derivatives: with a two-level schedule the loop below is empty, so the
    result is unconditionally the finest level -- a fixed function of the
    inputs, whose JVP and VJP are exactly those of that level's quadrature.
    Only schedules of three or more levels introduce an input-dependent branch;
    there the tangent is the selected level's, with no contribution from the
    switching set, and the selection is taken under ``stop_gradient`` so it can
    never pick up a spurious tangent.

    Returns ``(result, estimate)``; the caller reports the estimate instead of
    silently returning the last level when the schedule has not converged.
    """
    def quadrature_error(level):
        potential = level_potential(*level)
        return jnp.minimum(jnp.abs(potential), jnp.abs(1.0 + potential))

    previous = level_result(*levels[0])
    if len(levels) == 1:
        return previous, quadrature_error(levels[0])

    def advance(prior, level):
        current = level_result(*level)
        axes = tuple(range(current.ndim - 1))
        change = jnp.sqrt(jnp.sum((current - prior) ** 2, axis=axes)) / scale_fn(current)
        return current, jnp.maximum(quadrature_error(level), change**2)

    best, estimate = advance(previous, levels[1])
    for level in levels[2:]:

        def update(state, level=level):
            current, current_estimate = state
            candidate, candidate_estimate = advance(current, level)
            refine = jax.lax.stop_gradient(current_estimate) > tol
            mask = refine.reshape((1,) * (candidate.ndim - 1) + refine.shape)
            return (
                jnp.where(mask, candidate, current),
                jnp.where(refine, candidate_estimate, current_estimate),
            )

        best, estimate = jax.lax.cond(
            jnp.any(jax.lax.stop_gradient(estimate) > tol),
            update,
            lambda state: state,
            (best, estimate),
        )
    return best, estimate


def computeB_offsurface_adaptive_schedule(
    X_src,
    BdotN,
    J,
    Xt,
    *,
    levels: tuple[tuple[int, int], ...],
    digits: int = 5,
    ext: bool = True,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
    return_estimate: bool = False,
):
    """JIT-friendly adaptive off-surface evaluation with fixed refinement schedule.

    The refinement schedule is provided as a static tuple of (Nt, Np) pairs.
    Shapes are static per-level, so this function can be JIT-compiled with
    ``levels`` marked static.  The level is chosen by the calibrated estimate of
    :func:`_refine_by_estimate`; ``return_estimate`` also returns that estimate,
    per target and dimensionless, to compare with ``10**-digits``.
    """
    X_src = jnp.asarray(X_src)
    BdotN = jnp.asarray(BdotN)
    J = jnp.asarray(J)
    Xt = jnp.asarray(Xt)

    if len(levels) == 0:
        raise ValueError("levels must contain at least one (Nt, Np) pair")

    nt0 = int(X_src.shape[1])
    np0 = int(X_src.shape[2])
    tol = 10.0 ** (-digits)
    sign = 1.0 if ext else -1.0

    def level_geometry(nt, npol):
        X_lvl = resample(X_src, nt0, np0, nt, npol)
        dX = grad2d(X_lvl, nt, npol)
        normal, area_elem = surf_normal_area_elem(dX, X_lvl)
        return X_lvl, normal, area_elem

    def level_potential(nt, npol):
        X_lvl, normal, area_elem = level_geometry(nt, npol)
        U = laplace_dx_u_eval(
            X_lvl,
            normal,
            Xt,
            jnp.ones((nt, npol), dtype=X_lvl.dtype),
            area_elem,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
        )
        return jnp.asarray(U).reshape(-1)

    normal_base = level_geometry(nt0, np0)[1]

    def level_result(nt, npol):
        X_lvl, normal_lvl, area_elem = level_geometry(nt, npol)
        BdotN_lvl, J_lvl = _level_densities(
            BdotN, J, normal_base, normal_lvl, nt0, np0, nt, npol
        )

        gradG = laplace_fxd_u_eval(
            X_lvl,
            Xt,
            BdotN_lvl,
            area_elem,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
        )
        bs = biotsavart_fx_u_eval(
            X_lvl,
            Xt,
            J_lvl,
            area_elem,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
        )
        return sign * (gradG + bs)

    field_scale = source_field_scale(BdotN, J)
    B_best, estimate = _refine_by_estimate(
        level_result,
        level_potential,
        tuple((int(nt), int(npol)) for nt, npol in levels),
        tol,
        lambda _: field_scale,
    )
    return (B_best, estimate) if return_estimate else B_best


def computeGradB_offsurface_adaptive_schedule(
    X_src,
    BdotN,
    J,
    Xt,
    *,
    levels: tuple[tuple[int, int], ...],
    digits: int = 5,
    ext: bool = True,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
    return_estimate: bool = False,
):
    """JIT-friendly adaptive off-surface GradB evaluation with fixed schedule.

    The level is chosen by the calibrated estimate of
    :func:`_refine_by_estimate`; ``return_estimate`` also returns that estimate,
    per target and dimensionless, to compare with ``10**-digits``.
    """
    X_src = jnp.asarray(X_src)
    BdotN = jnp.asarray(BdotN)
    J = jnp.asarray(J)
    Xt = jnp.asarray(Xt)

    if len(levels) == 0:
        raise ValueError("levels must contain at least one (Nt, Np) pair")

    nt0 = int(X_src.shape[1])
    np0 = int(X_src.shape[2])
    tol = 10.0 ** (-digits)
    sign = 1.0 if ext else -1.0

    def level_geometry(nt, npol):
        X_lvl = resample(X_src, nt0, np0, nt, npol)
        dX = grad2d(X_lvl, nt, npol)
        normal, area_elem = surf_normal_area_elem(dX, X_lvl)
        return X_lvl, normal, area_elem

    def level_potential(nt, npol):
        X_lvl, normal, area_elem = level_geometry(nt, npol)
        U = laplace_dx_u_eval(
            X_lvl,
            normal,
            Xt,
            jnp.ones((nt, npol), dtype=X_lvl.dtype),
            area_elem,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
        )
        return jnp.asarray(U).reshape(-1)

    normal_base = level_geometry(nt0, np0)[1]

    def level_result(nt, npol):
        X_lvl, normal_lvl, area_elem = level_geometry(nt, npol)
        BdotN_lvl, J_lvl = _level_densities(
            BdotN, J, normal_base, normal_lvl, nt0, np0, nt, npol
        )

        gradG_J = laplace_fxd2_u_eval_vec(
            X_lvl,
            Xt,
            J_lvl,
            area_elem,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
        )
        gradG_J = jnp.asarray(gradG_J).reshape((3, 3, 3, Xt.shape[1]))

        gradgradG_BdotN = laplace_fxd2_u_eval(
            X_lvl,
            Xt,
            BdotN_lvl,
            area_elem,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
        )
        gradgradG_BdotN = jnp.asarray(gradgradG_BdotN).reshape((3, 3, Xt.shape[1]))

        gradB = curl_single_layer_gradient(gradG_J) + gradgradG_BdotN
        return gradB * sign

    def gradient_scale(gradB):
        rms = jnp.sqrt(jnp.mean(jnp.sum(gradB**2, axis=(0, 1))))
        return jnp.where(rms > 0.0, rms, 1.0)

    grad_best, estimate = _refine_by_estimate(
        level_result,
        level_potential,
        tuple((int(nt), int(npol)) for nt, npol in levels),
        tol,
        gradient_scale,
    )
    return (grad_best, estimate) if return_estimate else grad_best


def _offsurface_adapt_grid(
    X_src,
    BdotN,
    J,
    Xt,
    *,
    digits: int = 5,
    max_Nt: int = -1,
    max_Np: int = -1,
    max_levels: int = 6,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
):
    """Upsample source grid until the double-layer self-test meets tolerance."""
    X_src = jnp.asarray(X_src)
    BdotN = jnp.asarray(BdotN)
    J = jnp.asarray(J)
    Xt = jnp.asarray(Xt)

    nt = X_src.shape[1]
    npol = X_src.shape[2]
    tol = 10.0 ** (-digits)

    if max_levels < 1:
        raise ValueError("max_levels must be at least 1")

    for level in range(1, max_levels + 1):
        dX = grad2d(X_src, nt, npol)
        normal, area_elem = surf_normal_area_elem(dX, X_src)

        ones = jnp.ones((nt, npol), dtype=X_src.dtype)
        U = laplace_dx_u_eval(
            X_src,
            normal,
            Xt,
            ones,
            area_elem,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
        )
        U = jnp.asarray(U).reshape(-1)
        err = jnp.max(jnp.minimum(jnp.abs(1.0 + U), jnp.abs(U)))

        if err <= tol:
            return X_src, BdotN, J, area_elem

        if level == max_levels:
            raise OffsurfaceConvergenceError(
                tolerance=tol,
                achieved_error=float(err),
                nt=nt,
                npol=npol,
                levels=level,
            )

        nt2 = nt * 2
        np2 = npol * 2
        if max_Nt > 0:
            nt2 = min(nt2, max_Nt)
        if max_Np > 0:
            np2 = min(np2, max_Np)
        if nt2 == nt and np2 == npol:
            raise OffsurfaceConvergenceError(
                tolerance=tol,
                achieved_error=float(err),
                nt=nt,
                npol=npol,
                levels=level,
            )

        X_src = upsample(X_src, nt, npol, nt2, np2)
        BdotN = upsample(BdotN[None, ...], nt, npol, nt2, np2)[0]
        J = upsample(J, nt, npol, nt2, np2)
        nt, npol = nt2, np2


def _surface_cond(dX, nt: int, npol: int):
    dX = jnp.asarray(dX)
    xt = dX[0]
    xp = dX[1]
    yt = dX[2]
    yp = dX[3]
    zt = dX[4]
    zp = dX[5]
    m00 = (xt * xt + yt * yt + zt * zt) / (nt * nt)
    m11 = (xp * xp + yp * yp + zp * zp) / (npol * npol)
    ratio = jnp.sqrt(m00 / m11)
    amin = jnp.min(ratio)
    amax = jnp.max(ratio)
    return jnp.sqrt(amax / amin)


def _build_patch_indices(t_idx, p_idx, nt: int, npol: int, patch_dim0: int):
    patch_dim = 2 * patch_dim0 + 1
    dt = jnp.arange(-patch_dim0, patch_dim0 + 1, dtype=jnp.int32)
    dp = jnp.arange(-patch_dim0, patch_dim0 + 1, dtype=jnp.int32)
    tt = (t_idx[:, None, None] + dt[None, :, None]) % nt
    pp = (p_idx[:, None, None] + dp[None, None, :]) % npol
    idx = (tt * npol + pp).reshape((t_idx.shape[0], patch_dim * patch_dim)).astype(jnp.int32)
    return idx


def _interp_patch(values, precomp):
    # values: (dof, Ngrid)
    dof = values.shape[0]
    idx = precomp.interp_idx.reshape(-1)
    if values.dtype != precomp.M_G2P.dtype:
        values = values.astype(precomp.M_G2P.dtype)
    gathered = jnp.take(values, idx, axis=1)
    gathered = gathered.reshape((dof, precomp.npolar, INTERP_ORDER, INTERP_ORDER))
    weights = precomp.M_G2P[None, ...]
    return jnp.sum(gathered * weights, axis=(2, 3))


def _interp_patch_blocked(values, precomp, block_size: int):
    # values: (dof, Ngrid)
    dof = values.shape[0]
    if values.dtype != precomp.M_G2P.dtype:
        values = values.astype(precomp.M_G2P.dtype)

    npolar = precomp.npolar
    block_size = int(block_size)
    if block_size <= 0 or block_size >= npolar:
        return _interp_patch(values, precomp)

    idx = precomp.interp_idx.reshape((npolar, INTERP_ORDER, INTERP_ORDER))
    weights = precomp.M_G2P

    pad = (-npolar) % block_size
    if pad:
        idx = jnp.pad(idx, ((0, pad), (0, 0), (0, 0)))
        weights = jnp.pad(weights, ((0, pad), (0, 0), (0, 0)))
    npolar_pad = npolar + pad
    nblocks = npolar_pad // block_size

    idx_blocks = idx.reshape((nblocks, block_size, INTERP_ORDER, INTERP_ORDER))
    w_blocks = weights.reshape((nblocks, block_size, INTERP_ORDER, INTERP_ORDER))

    def scan_fn(carry, xs):
        idx_block, w_block = xs
        gathered = jnp.take(values, idx_block, axis=1)
        block_out = jnp.sum(gathered * w_block[None, ...], axis=(2, 3))
        return carry, block_out

    _, blocks = jax.lax.scan(scan_fn, None, (idx_blocks, w_blocks))
    blocks = jnp.transpose(blocks, (1, 0, 2))
    out = blocks.reshape((dof, npolar_pad))[:, :npolar]
    return out


def _resolve_interp_block_size(interp_block_size, npolar: int, mode: str):
    if interp_block_size is None:
        return None
    if isinstance(interp_block_size, str) and interp_block_size.lower() == "auto":
        if npolar <= 256:
            return None
        if mode == "gradb":
            return 32
        return 64
    return int(interp_block_size)


def laplace_fxd_u_eval_singular(
    X_src,
    dX_src,
    density,
    trg_nt: int,
    trg_np: int,
    nfp: int,
    X_trg=None,
    digits: int = 5,
    patch_dim0: int | None = None,
    rad_dim: int | None = None,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
    patch_idx=None,
    orient: float | None = None,
    pou_dtype=None,
    patch_dtype=None,
    interp_block_size: int | str | None = "auto",
    remat: bool = False,
):
    """Evaluate Laplace FxdU with singular correction on surface targets."""
    X_src = jnp.asarray(X_src)
    dX_src = jnp.asarray(dX_src)
    density = jnp.asarray(density)

    nt = X_src.shape[1]
    npol = X_src.shape[2]

    if X_trg is None:
        X_trg = field_period_target_coords(X_src, trg_nt, trg_np, nfp)
    else:
        X_trg = jnp.asarray(X_trg)
    base = laplace_fxd_u_eval(
        X_src,
        X_trg,
        density,
        surf_normal_area_elem(dX_src, X_src)[1],
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
    )

    if patch_dim0 is None:
        cond = _surface_cond(dX_src, nt, npol)
        cond_val = float(cond)
        patch_dim0 = select_patch_dim(digits, cond_val)
    if rad_dim is None:
        rad_dim = int(patch_dim0 * 1.6)

    precomp = precompute_singular(
        patch_dim0,
        rad_dim,
        pou_dtype=pou_dtype,
        patch_dtype=patch_dtype,
    )
    ngrid = precomp.ngrid

    skip_nt = nt // (nfp * trg_nt)
    skip_np = npol // trg_np
    t_idx = jnp.arange(trg_nt) * skip_nt
    p_idx = jnp.arange(trg_np) * skip_np
    tt, pp = jnp.meshgrid(t_idx, p_idx, indexing="ij")
    t_flat = tt.reshape(-1)
    p_flat = pp.reshape(-1)

    if patch_idx is None:
        patch_idx = _build_patch_indices(t_flat, p_flat, nt, npol, patch_dim0)
    X_flat = X_src.reshape((3, -1))
    dX_flat = dX_src.reshape((6, -1))
    multi = density.ndim == 3
    if multi:
        k_ch = density.shape[0]
        dens_flat = density.reshape((k_ch, -1))
    else:
        dens_flat = density.reshape(-1)

    def gather(values, idx):
        return jax.vmap(lambda ii: values[:, ii])(idx)

    if orient is None:
        # orientation of the raw (d/dt x d/dp) normals, which the patch correction rebuilds
        orient = float(surf_normal_area_elem(dX_src, X_src, return_orientation=True)[2])
    invNt = 1.0 / nt
    invNp = 1.0 / npol

    def corr_one(Gi, Ggi, GiF, TrgCoord):
        # Gi: (3, Ngrid), Ggi: (6, Ngrid)
        n0 = Ggi[2] * Ggi[5] - Ggi[3] * Ggi[4]
        n1 = Ggi[4] * Ggi[1] - Ggi[5] * Ggi[0]
        n2 = Ggi[0] * Ggi[3] - Ggi[1] * Ggi[2]
        r = jnp.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
        Ga = r * invNt * invNp

        # scale gradients
        Ggs = Ggi.at[0].multiply(invNt)
        Ggs = Ggs.at[2].multiply(invNt)
        Ggs = Ggs.at[4].multiply(invNt)
        Ggs = Ggs.at[1].multiply(invNp)
        Ggs = Ggs.at[3].multiply(invNp)
        Ggs = Ggs.at[5].multiply(invNp)

        # grid kernel
        dx = TrgCoord[None, :] - Gi.T
        MGrid = laplace_fxd_u(dx, jnp.ones((ngrid,)))
        MGrid = MGrid * (Ga * precomp.Gpou)[:, None]

        # polar interpolation
        if interp_block_size is None:
            P = _interp_patch(Gi, precomp)  # (3, Npolar)
            Pg = _interp_patch(Ggs, precomp)  # (6, Npolar)
        else:
            P = _interp_patch_blocked(Gi, precomp, interp_block_size)
            Pg = _interp_patch_blocked(Ggs, precomp, interp_block_size)
        if P.dtype != TrgCoord.dtype:
            P = P.astype(TrgCoord.dtype)
        if Pg.dtype != TrgCoord.dtype:
            Pg = Pg.astype(TrgCoord.dtype)
        n0p = Pg[2] * Pg[5] - Pg[3] * Pg[4]
        n1p = Pg[4] * Pg[1] - Pg[5] * Pg[0]
        n2p = Pg[0] * Pg[3] - Pg[1] * Pg[2]
        rp = jnp.sqrt(n0p * n0p + n1p * n1p + n2p * n2p)

        dxp = TrgCoord[None, :] - P.T
        MPolar = laplace_fxd_u(dxp, jnp.ones((precomp.npolar,)))
        MPolar = MPolar * (rp * precomp.Ppou)[:, None]

        MGrid = MGrid + G2P.T @ MPolar  # polar contributions on the grid, without a scatter

        if multi:
            return GiF @ MGrid  # (K, 3)
        return jnp.sum(GiF[:, None] * MGrid, axis=0)

    G2P = _grid_to_polar(precomp, ngrid, X_trg.dtype)
    Trg_flat = X_trg.reshape((3, -1)).T
    corr_fn = partial(jax.checkpoint, prevent_cse=False)(corr_one) if remat else corr_one
    interp_block_size = _resolve_interp_block_size(interp_block_size, precomp.npolar, "b")

    if target_chunk_size is None or target_chunk_size <= 0:
        G = gather(X_flat, patch_idx)  # (Ntrg, 3, Ngrid)
        Gg = gather(dX_flat, patch_idx)  # (Ntrg, 6, Ngrid)
        GF = gather(dens_flat, patch_idx) if multi else jax.vmap(lambda idx: dens_flat[idx])(patch_idx)
        corr = jax.vmap(corr_fn)(G, Gg, GF, Trg_flat)
    else:
        ntrg = Trg_flat.shape[0]
        pad = (-ntrg) % target_chunk_size
        if pad:
            patch_idx = jnp.pad(patch_idx, ((0, pad), (0, 0)))
            Trg_flat = jnp.pad(Trg_flat, ((0, pad), (0, 0)))
        ntrg_pad = Trg_flat.shape[0]
        n_chunks = ntrg_pad // target_chunk_size
        patch_chunks = patch_idx.reshape((n_chunks, target_chunk_size, -1))
        trg_chunks = Trg_flat.reshape((n_chunks, target_chunk_size, 3))

        def eval_patch_chunk(xf, dxf, df, pidx_chunk, trg_chunk):
            G = gather(xf, pidx_chunk)
            Gg = gather(dxf, pidx_chunk)
            GF = gather(df, pidx_chunk) if multi else jax.vmap(lambda idx: df[idx])(pidx_chunk)
            return jax.vmap(corr_one)(G, Gg, GF, trg_chunk)

        if remat:
            eval_patch_chunk = partial(jax.checkpoint, prevent_cse=False)(eval_patch_chunk)
        _, corr_chunks = jax.lax.scan(
            lambda c, x: (c, eval_patch_chunk(X_flat, dX_flat, dens_flat, *x)), None, (patch_chunks, trg_chunks)
        )
        corr = corr_chunks.reshape((ntrg_pad, k_ch, 3) if multi else (ntrg_pad, 3))[:ntrg]

    if multi:
        corr = jnp.transpose(corr, (1, 2, 0)).reshape((k_ch, 3, trg_nt, trg_np))
        base = base.reshape((k_ch, 3, trg_nt, trg_np))
        return base + corr

    corr = corr.T.reshape((3, trg_nt, trg_np))
    base = base.reshape((3, trg_nt, trg_np))
    return base + corr


def laplace_fxd_u_eval_vec_singular(
    X_src,
    dX_src,
    density_vec,
    trg_nt: int,
    trg_np: int,
    nfp: int,
    X_trg=None,
    digits: int = 5,
    patch_dim0: int | None = None,
    rad_dim: int | None = None,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
    patch_idx=None,
    orient: float | None = None,
    pou_dtype=None,
    patch_dtype=None,
    interp_block_size: int | str | None = "auto",
    remat: bool = False,
):
    return laplace_fxd_u_eval_singular(
        X_src,
        dX_src,
        jnp.asarray(density_vec),
        trg_nt,
        trg_np,
        nfp,
        X_trg=X_trg,
        digits=digits,
        patch_dim0=patch_dim0,
        rad_dim=rad_dim,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
        patch_idx=patch_idx,
        orient=orient,
        pou_dtype=pou_dtype,
        patch_dtype=patch_dtype,
        interp_block_size=interp_block_size,
        remat=remat,
    )


def laplace_dx_u_eval_singular(
    X_src,
    dX_src,
    density,
    trg_nt: int,
    trg_np: int,
    nfp: int,
    X_trg=None,
    digits: int = 5,
    patch_dim0: int | None = None,
    rad_dim: int | None = None,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
    patch_idx=None,
    orient: float | None = None,
    pou_dtype=None,
    patch_dtype=None,
    interp_block_size: int | str | None = "auto",
    remat: bool = False,
):
    """Evaluate Laplace DxU with singular correction on surface targets."""
    X_src = jnp.asarray(X_src)
    dX_src = jnp.asarray(dX_src)
    density = jnp.asarray(density)

    nt = X_src.shape[1]
    npol = X_src.shape[2]

    normal, area_elem = surf_normal_area_elem(dX_src, X_src)
    if X_trg is None:
        X_trg = field_period_target_coords(X_src, trg_nt, trg_np, nfp)
    else:
        X_trg = jnp.asarray(X_trg)
    base = laplace_dx_u_eval(
        X_src,
        normal,
        X_trg,
        density,
        area_elem,
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
    )

    if patch_dim0 is None:
        cond = _surface_cond(dX_src, nt, npol)
        cond_val = float(cond)
        patch_dim0 = select_patch_dim(digits, cond_val)
    if rad_dim is None:
        rad_dim = int(patch_dim0 * 1.6)

    precomp = precompute_singular(
        patch_dim0,
        rad_dim,
        pou_dtype=pou_dtype,
        patch_dtype=patch_dtype,
    )
    ngrid = precomp.ngrid

    skip_nt = nt // (nfp * trg_nt)
    skip_np = npol // trg_np
    t_idx = jnp.arange(trg_nt) * skip_nt
    p_idx = jnp.arange(trg_np) * skip_np
    tt, pp = jnp.meshgrid(t_idx, p_idx, indexing="ij")
    t_flat = tt.reshape(-1)
    p_flat = pp.reshape(-1)

    if patch_idx is None:
        patch_idx = _build_patch_indices(t_flat, p_flat, nt, npol, patch_dim0)
    X_flat = X_src.reshape((3, -1))
    dX_flat = dX_src.reshape((6, -1))
    dens_flat = density.reshape(-1)

    def gather(values, idx):
        return jax.vmap(lambda ii: values[:, ii])(idx)

    if orient is None:
        # `normal` is already flipped outward; the patch correction needs the raw orientation
        orient = float(surf_normal_area_elem(dX_src, X_src, return_orientation=True)[2])
    invNt = 1.0 / nt
    invNp = 1.0 / npol

    def corr_one(Gi, Ggi, GiF, TrgCoord):
        n0 = Ggi[2] * Ggi[5] - Ggi[3] * Ggi[4]
        n1 = Ggi[4] * Ggi[1] - Ggi[5] * Ggi[0]
        n2 = Ggi[0] * Ggi[3] - Ggi[1] * Ggi[2]
        r = jnp.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
        Ga = r * invNt * invNp
        inv_r = 1.0 / r
        Gn = jnp.stack([n0, n1, n2], axis=0) * inv_r * orient

        # scale gradients
        Ggs = Ggi.at[0].multiply(invNt)
        Ggs = Ggs.at[2].multiply(invNt)
        Ggs = Ggs.at[4].multiply(invNt)
        Ggs = Ggs.at[1].multiply(invNp)
        Ggs = Ggs.at[3].multiply(invNp)
        Ggs = Ggs.at[5].multiply(invNp)

        dx = TrgCoord[None, :] - Gi.T
        MGrid = laplace_dx_u(dx, Gn.T, jnp.ones((ngrid,)))
        MGrid = MGrid * (Ga * precomp.Gpou)
        MGrid = MGrid.reshape((ngrid,))

        if interp_block_size is None:
            P = _interp_patch(Gi, precomp)  # (3, Npolar)
            Pg = _interp_patch(Ggs, precomp)  # (6, Npolar)
        else:
            P = _interp_patch_blocked(Gi, precomp, interp_block_size)
            Pg = _interp_patch_blocked(Ggs, precomp, interp_block_size)
        if P.dtype != TrgCoord.dtype:
            P = P.astype(TrgCoord.dtype)
        if Pg.dtype != TrgCoord.dtype:
            Pg = Pg.astype(TrgCoord.dtype)
        n0p = Pg[2] * Pg[5] - Pg[3] * Pg[4]
        n1p = Pg[4] * Pg[1] - Pg[5] * Pg[0]
        n2p = Pg[0] * Pg[3] - Pg[1] * Pg[2]
        rp = jnp.sqrt(n0p * n0p + n1p * n1p + n2p * n2p)
        inv_rp = 1.0 / rp
        Pn = jnp.stack([n0p, n1p, n2p], axis=0) * inv_rp * orient

        dxp = TrgCoord[None, :] - P.T
        MPolar = laplace_dx_u(dxp, Pn.T, jnp.ones((precomp.npolar,)))
        MPolar = MPolar * (rp * precomp.Ppou)

        MGrid = MGrid + G2P.T @ MPolar  # polar contributions on the grid, without a scatter

        return jnp.sum(GiF * MGrid)

    G2P = _grid_to_polar(precomp, ngrid, X_trg.dtype)
    Trg_flat = X_trg.reshape((3, -1)).T
    corr_fn = jax.checkpoint(corr_one) if remat else corr_one
    interp_block_size = _resolve_interp_block_size(interp_block_size, precomp.npolar, "b")

    if target_chunk_size is None or target_chunk_size <= 0:
        G = gather(X_flat, patch_idx)
        Gg = gather(dX_flat, patch_idx)
        GF = jax.vmap(lambda idx: dens_flat[idx])(patch_idx)
        corr = jax.vmap(corr_fn)(G, Gg, GF, Trg_flat)
    else:
        ntrg = Trg_flat.shape[0]
        pad = (-ntrg) % target_chunk_size
        if pad:
            patch_idx = jnp.pad(patch_idx, ((0, pad), (0, 0)))
            Trg_flat = jnp.pad(Trg_flat, ((0, pad), (0, 0)))
        ntrg_pad = Trg_flat.shape[0]
        n_chunks = ntrg_pad // target_chunk_size
        patch_chunks = patch_idx.reshape((n_chunks, target_chunk_size, -1))
        trg_chunks = Trg_flat.reshape((n_chunks, target_chunk_size, 3))

        def scan_fn(carry, xs):
            pidx_chunk, trg_chunk = xs
            G = gather(X_flat, pidx_chunk)
            Gg = gather(dX_flat, pidx_chunk)
            GF = jax.vmap(lambda idx: dens_flat[idx])(pidx_chunk)
            corr_chunk = jax.vmap(corr_fn)(G, Gg, GF, trg_chunk)
            return carry, corr_chunk

        _, corr_chunks = jax.lax.scan(scan_fn, None, (patch_chunks, trg_chunks))
        corr = corr_chunks.reshape((ntrg_pad,))[:ntrg]

    corr = corr.reshape((1, trg_nt, trg_np))

    base = base.reshape((1, trg_nt, trg_np))
    return base + corr


def laplace_fxd2_u_eval_singular(
    X_src,
    dX_src,
    density,
    trg_nt: int,
    trg_np: int,
    nfp: int,
    X_trg=None,
    digits: int = 5,
    patch_dim0: int | None = None,
    rad_dim: int | None = None,
    hedgehog_order: int = 8,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
    patch_idx=None,
    orient: float | None = None,
    pou_dtype=None,
    patch_dtype=None,
    interp_block_size: int | str | None = "auto",
    remat: bool = False,
    scan_targets: bool = False,
    hedgehog_side: Literal["interior", "exterior"] = "interior",
):
    """Evaluate Laplace Fxd2U with singular correction (Hedgehog).

    Args:
        scan_targets: If True, use a ``lax.scan`` loop over targets instead
            of ``vmap`` in the singular correction. This can reduce peak
            memory by avoiding large broadcasted temporaries, at the cost
            of lower parallelism per chunk.

        hedgehog_side: Side from which the on-surface limit is taken.
    """
    if hedgehog_side not in ("interior", "exterior"):
        raise ValueError("hedgehog_side must be 'interior' or 'exterior'")
    X_src = jnp.asarray(X_src)
    dX_src = jnp.asarray(dX_src)
    density = jnp.asarray(density)

    nt = X_src.shape[1]
    npol = X_src.shape[2]

    if X_trg is None:
        X_trg = field_period_target_coords(X_src, trg_nt, trg_np, nfp)
    else:
        X_trg = jnp.asarray(X_trg)
    base = laplace_fxd2_u_eval(
        X_src,
        X_trg,
        density,
        surf_normal_area_elem(dX_src, X_src)[1],
        chunk_size=chunk_size,
        target_chunk_size=target_chunk_size,
    )

    if patch_dim0 is None:
        cond = _surface_cond(dX_src, nt, npol)
        cond_val = float(cond)
        patch_dim0 = select_patch_dim(digits, cond_val)
    if rad_dim is None:
        rad_dim = int(patch_dim0 * 1.6)

    precomp = precompute_singular(
        patch_dim0,
        rad_dim,
        hedgehog_order,
        pou_dtype=pou_dtype,
        patch_dtype=patch_dtype,
    )
    patch_dim = precomp.patch_dim
    ngrid = precomp.ngrid

    skip_nt = nt // (nfp * trg_nt)
    skip_np = npol // trg_np
    t_idx = jnp.arange(trg_nt) * skip_nt
    p_idx = jnp.arange(trg_np) * skip_np
    tt, pp = jnp.meshgrid(t_idx, p_idx, indexing="ij")
    t_flat = tt.reshape(-1)
    p_flat = pp.reshape(-1)

    if patch_idx is None:
        patch_idx = _build_patch_indices(t_flat, p_flat, nt, npol, patch_dim0)
    X_flat = X_src.reshape((3, -1))
    dX_flat = dX_src.reshape((6, -1))
    dens_flat = density.reshape(-1)

    def gather(values, idx):
        return jax.vmap(lambda ii: values[:, ii])(idx)

    if orient is None:
        # orientation of the raw (d/dt x d/dp) normals, which the patch correction rebuilds
        orient = float(surf_normal_area_elem(dX_src, X_src, return_orientation=True)[2])
    invNt = 1.0 / nt
    invNp = 1.0 / npol

    interp_nds = jnp.arange(1, 17, dtype=X_src.dtype)
    interp_nds = interp_nds[:hedgehog_order]

    def corr_one(Gi, Ggi, GiF, TrgCoord):
        # Gi: (3, Ngrid), Ggi: (6, Ngrid)
        n0 = Ggi[2] * Ggi[5] - Ggi[3] * Ggi[4]
        n1 = Ggi[4] * Ggi[1] - Ggi[5] * Ggi[0]
        n2 = Ggi[0] * Ggi[3] - Ggi[1] * Ggi[2]
        r = jnp.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
        Ga = r * invNt * invNp

        # scale gradients
        Ggs = Ggi.at[0].multiply(invNt)
        Ggs = Ggs.at[2].multiply(invNt)
        Ggs = Ggs.at[4].multiply(invNt)
        Ggs = Ggs.at[1].multiply(invNp)
        Ggs = Ggs.at[3].multiply(invNp)
        Ggs = Ggs.at[5].multiply(invNp)

        # grid kernel
        dx = TrgCoord[None, :] - Gi.T
        MGrid = laplace_fxd2_u(dx, jnp.ones((ngrid,)))
        MGrid = MGrid * (Ga * precomp.Gpou)[:, None, None]
        MGrid = MGrid.reshape((ngrid, 9))

        # polar interpolation
        if interp_block_size is None:
            P = _interp_patch(Gi, precomp)  # (3, Npolar)
            Pg = _interp_patch(Ggs, precomp)  # (6, Npolar)
        else:
            P = _interp_patch_blocked(Gi, precomp, interp_block_size)
            Pg = _interp_patch_blocked(Ggs, precomp, interp_block_size)
        if P.dtype != TrgCoord.dtype:
            P = P.astype(TrgCoord.dtype)
        if Pg.dtype != TrgCoord.dtype:
            Pg = Pg.astype(TrgCoord.dtype)
        n0p = Pg[2] * Pg[5] - Pg[3] * Pg[4]
        n1p = Pg[4] * Pg[1] - Pg[5] * Pg[0]
        n2p = Pg[0] * Pg[3] - Pg[1] * Pg[2]
        rp = jnp.sqrt(n0p * n0p + n1p * n1p + n2p * n2p)

        # hedgehog target coordinates
        ntrg0 = Ggi[2, patch_dim0 * patch_dim + patch_dim0] * Ggi[5, patch_dim0 * patch_dim + patch_dim0] - Ggi[3, patch_dim0 * patch_dim + patch_dim0] * Ggi[4, patch_dim0 * patch_dim + patch_dim0]
        ntrg1 = Ggi[4, patch_dim0 * patch_dim + patch_dim0] * Ggi[1, patch_dim0 * patch_dim + patch_dim0] - Ggi[5, patch_dim0 * patch_dim + patch_dim0] * Ggi[0, patch_dim0 * patch_dim + patch_dim0]
        ntrg2 = Ggi[0, patch_dim0 * patch_dim + patch_dim0] * Ggi[3, patch_dim0 * patch_dim + patch_dim0] - Ggi[1, patch_dim0 * patch_dim + patch_dim0] * Ggi[2, patch_dim0 * patch_dim + patch_dim0]
        rtrg = jnp.sqrt(ntrg0 * ntrg0 + ntrg1 * ntrg1 + ntrg2 * ntrg2)
        side_sign = -1.0 if hedgehog_side == "interior" else 1.0
        scal = (
            jnp.sqrt(rtrg * invNt * invNp)
            * orient
            / rtrg
            * (side_sign * 20.0 / precomp.rad_dim)
        )
        nvec = jnp.array([ntrg0, ntrg1, ntrg2]) * scal
        TrgCoordPolar = TrgCoord[None, :] + interp_nds[:, None] * nvec[None, :]

        dxp = TrgCoordPolar[None, :, :] - P.T[:, None, :]
        MPolar = laplace_fxd2_u(dxp, jnp.ones((precomp.npolar, hedgehog_order)))
        MPolar = MPolar * (rp * precomp.Ppou)[:, None, None, None]
        MPolar = MPolar.reshape((precomp.npolar, hedgehog_order, 9))
        MPolar = jnp.tensordot(MPolar, precomp.hedgehog_wts, axes=(1, 0))

        MGrid = MGrid + G2P.T @ MPolar  # polar contributions on the grid, without a scatter

        return jnp.sum(GiF[:, None] * MGrid, axis=0)

    G2P = _grid_to_polar(precomp, ngrid, X_trg.dtype)
    Trg_flat = X_trg.reshape((3, -1)).T
    corr_fn = jax.checkpoint(corr_one) if remat else corr_one
    interp_block_size = _resolve_interp_block_size(interp_block_size, precomp.npolar, "gradb")

    if target_chunk_size is None or target_chunk_size <= 0:
        G = gather(X_flat, patch_idx)
        Gg = gather(dX_flat, patch_idx)
        GF = jax.vmap(lambda idx: dens_flat[idx])(patch_idx)
        if scan_targets:
            def scan_target(carry, xs):
                Gi, Ggi, GiF, TrgCoord = xs
                return carry, corr_fn(Gi, Ggi, GiF, TrgCoord)

            _, corr = jax.lax.scan(scan_target, None, (G, Gg, GF, Trg_flat))
        else:
            corr = jax.vmap(corr_fn)(G, Gg, GF, Trg_flat)
    else:
        ntrg = Trg_flat.shape[0]
        pad = (-ntrg) % target_chunk_size
        if pad:
            patch_idx = jnp.pad(patch_idx, ((0, pad), (0, 0)))
            Trg_flat = jnp.pad(Trg_flat, ((0, pad), (0, 0)))
        ntrg_pad = Trg_flat.shape[0]
        n_chunks = ntrg_pad // target_chunk_size
        patch_chunks = patch_idx.reshape((n_chunks, target_chunk_size, -1))
        trg_chunks = Trg_flat.reshape((n_chunks, target_chunk_size, 3))

        def scan_fn(carry, xs):
            pidx_chunk, trg_chunk = xs
            G = gather(X_flat, pidx_chunk)
            Gg = gather(dX_flat, pidx_chunk)
            GF = jax.vmap(lambda idx: dens_flat[idx])(pidx_chunk)
            if scan_targets:
                def scan_target(carry_inner, xs_inner):
                    Gi, Ggi, GiF, TrgCoord = xs_inner
                    return carry_inner, corr_fn(Gi, Ggi, GiF, TrgCoord)

                _, corr_chunk = jax.lax.scan(scan_target, None, (G, Gg, GF, trg_chunk))
            else:
                corr_chunk = jax.vmap(corr_fn)(G, Gg, GF, trg_chunk)
            return carry, corr_chunk

        _, corr_chunks = jax.lax.scan(scan_fn, None, (patch_chunks, trg_chunks))
        corr = corr_chunks.reshape((ntrg_pad, -1))[:ntrg]

    corr = corr.T.reshape((9, trg_nt, trg_np))

    base = base.reshape((9, trg_nt, trg_np))
    return base + corr


def laplace_fxd2_u_eval_vec_singular(
    X_src,
    dX_src,
    density_vec,
    trg_nt: int,
    trg_np: int,
    nfp: int,
    X_trg=None,
    digits: int = 5,
    patch_dim0: int | None = None,
    rad_dim: int | None = None,
    hedgehog_order: int = 8,
    chunk_size: int = 1024,
    target_chunk_size: int | None = None,
    patch_idx=None,
    orient: float | None = None,
    pou_dtype=None,
    patch_dtype=None,
    interp_block_size: int | str | None = "auto",
    remat: bool = False,
    scan_targets: bool = False,
    hedgehog_side: Literal["interior", "exterior"] = "interior",
):
    """Vector-density wrapper for Laplace Fxd2U with singular correction.

    Args:
        scan_targets: forwarded to ``laplace_fxd2_u_eval_singular``.

        hedgehog_side: forwarded to ``laplace_fxd2_u_eval_singular``.
    """
    density_vec = jnp.asarray(density_vec)
    return jax.vmap(
        lambda dens: laplace_fxd2_u_eval_singular(
            X_src,
            dX_src,
            dens,
            trg_nt,
            trg_np,
            nfp,
            X_trg=X_trg,
            digits=digits,
            patch_dim0=patch_dim0,
            rad_dim=rad_dim,
            hedgehog_order=hedgehog_order,
            chunk_size=chunk_size,
            target_chunk_size=target_chunk_size,
            patch_idx=patch_idx,
            orient=orient,
            pou_dtype=pou_dtype,
            patch_dtype=patch_dtype,
            interp_block_size=interp_block_size,
            remat=remat,
            scan_targets=scan_targets,
            hedgehog_side=hedgehog_side,
        ),
        in_axes=0,
        out_axes=0,
    )(density_vec)
