"""Ampere's law for the virtual-casing field of a shaped, field-periodic surface.

Outside the surface the virtual-casing field is the field of the plasma currents alone, so on a closed
curve C outside the surface the circulation of B_plasma equals mu0 times the plasma current through C
(Hanson 2015, Plasma Phys. Control. Fusion 57, 115006: a Biot-Savart integration over the current
distribution becomes a surface integral over the boundary). The surface trace is that of a circular
plasma loop plus an external loop and a toroidal-field term, on an nfp = 2 surface with elongation and
helical shaping. The net toroidal current is read from the trace alone, mu0 I = -circulation of B_total
along a poloidal curve of the surface, so the circulation of the off-surface field is checked against data
that never enters the evaluator. A poloidal circle around the surface returns mu0 I; a circle beside it
and toroidal circles return zero.
"""

import jax.numpy as jnp
from test_circular_loop_oracle import MU0, PLASMA, b_external, b_plasma

from virtual_casing_jax import (
    ExteriorFieldConfig,
    VirtualCasingExteriorField,
    VmecSurfaceFieldData,
)

NFP, R0, A0, ELONG, HELIX = 2, 3.0, 1.0, 1.3, 0.12
I_PLASMA = PLASMA[2]


def total(x):
    return b_plasma(x) + b_external(x)


def _spectral_d(f, axis):
    n = f.shape[axis]
    k = jnp.fft.fftfreq(n, 1.0 / n)
    shape = [1] * f.ndim
    shape[axis] = n
    return jnp.fft.ifft(1j * k.reshape(shape) * jnp.fft.fft(f, axis=axis), axis=axis).real


def shaped_surface_data(nphi, ntheta):
    th = jnp.linspace(0.0, 2.0 * jnp.pi, ntheta, endpoint=False)
    ph = jnp.linspace(0.0, 2.0 * jnp.pi / NFP, nphi, endpoint=False)
    T, P = jnp.meshgrid(th, ph)
    R = R0 + A0 * jnp.cos(T) + HELIX * jnp.cos(T - NFP * P)
    Z = ELONG * A0 * jnp.sin(T) - HELIX * jnp.sin(T - NFP * P)
    gamma = jnp.stack([R * jnp.cos(P), R * jnp.sin(P), Z])
    d_th = _spectral_d(gamma, 2)
    # the toroidal derivative is analytic: the surface is periodic over 2 pi / NFP in phi
    dR_dP = NFP * HELIX * jnp.sin(T - NFP * P)
    dZ_dP = NFP * HELIX * jnp.cos(T - NFP * P)
    d_ph = jnp.stack([dR_dP * jnp.cos(P) - R * jnp.sin(P), dR_dP * jnp.sin(P) + R * jnp.cos(P), dZ_dP])
    area = jnp.cross(d_ph, d_th, axis=0)
    normal = area / jnp.linalg.norm(area, axis=0)
    return VmecSurfaceFieldData(
        gamma=gamma, B_total=jnp.moveaxis(total(jnp.moveaxis(gamma, 0, -1)), -1, 0), normal=normal,
        area_vector=area, theta=th, phi=ph, nfp=NFP, stellsym=False, signgs=1), d_th


def circle_integral(field, center, radius, plane_phi=None, n=128, kind="poloidal"):
    """Trapezoid sum of B . dl over a periodic circle; poloidal circles run clockwise in (R, Z), right-handed about +phi."""
    s = 2.0 * jnp.pi * jnp.arange(n) / n
    if kind == "poloidal":
        c, sn = jnp.cos(plane_phi), jnp.sin(plane_phi)
        Rr, zz = center[0] + radius * jnp.cos(s), center[1] - radius * jnp.sin(s)
        pts = jnp.stack([Rr * c, Rr * sn, zz], -1)
        dl = radius * jnp.stack([-jnp.sin(s) * c, -jnp.sin(s) * sn, -jnp.cos(s)], -1)
    else:
        pts = jnp.stack([radius * jnp.cos(s), radius * jnp.sin(s), jnp.full_like(s, center[1])], -1)
        dl = radius * jnp.stack([-jnp.sin(s), jnp.cos(s), jnp.zeros_like(s)], -1)
    B = field.B_plasma_xyz(pts)
    return float(jnp.sum(B * dl) * 2.0 * jnp.pi / n)


def trace_current(data, d_th):
    """Net toroidal current from the surface trace; theta runs anticlockwise in (R, Z), against the right-handed sense about +phi."""
    circ = jnp.mean(jnp.sum(data.B_total * d_th, axis=0), axis=1) * 2.0 * jnp.pi
    return -float(jnp.mean(circ)) / MU0


def test_ampere_law_poloidal_and_toroidal_circles():
    data, d_th = shaped_surface_data(24, 48)
    mu0_I = MU0 * trace_current(data, d_th)
    assert abs(mu0_I - MU0 * I_PLASMA) < 1e-6 * MU0 * I_PLASMA
    field = VirtualCasingExteriorField(data, ExteriorFieldConfig())
    for phi0 in (0.0, 0.4):
        assert abs(circle_integral(field, (R0, 0.0), 2.0, phi0) - mu0_I) < 1e-8 * mu0_I
    assert abs(circle_integral(field, (6.3, 0.0), 0.8, 0.4)) < 1e-8 * mu0_I
    for z, radius in ((2.6, 5.0), (0.0, 0.8)):
        assert abs(circle_integral(field, (0.0, z), radius, kind="toroidal")) < 1e-8 * mu0_I
