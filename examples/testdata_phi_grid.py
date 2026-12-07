#!/usr/bin/env python3
"""
Verify the phi grid layout for VirtualCasingTestData.surface_coordinates.

This mirrors the `test_test_data_phi_grid` check from the original
virtual-casing test suite.
"""
from __future__ import annotations

import jax
import numpy as np

from virtual_casing_jax import SurfType, VirtualCasingTestData


jax.config.update("jax_enable_x64", True)

NFP = 5
NPHI = 30
NTHETA = 25
HALF_PERIODS = (True, False)

for half_period in HALF_PERIODS:
    print(f"Checking the phi grid on {jax.default_backend()} (half_period={half_period})", flush=True)
    X = VirtualCasingTestData.surface_coordinates(
        NFP, half_period, NPHI, NTHETA, SurfType.W7X_
    )
    X = np.asarray(X)

    # X is SoA: (3, NPHI, NTHETA)
    x3d = np.zeros((NPHI, NTHETA, 3))
    for jxyz in range(3):
        x3d[:, :, jxyz] = X[jxyz]

    phi_from_vc = np.arctan2(x3d[:, :, 1], x3d[:, :, 0])

    if half_period:
        phi1d = np.linspace(0, np.pi / NFP, NPHI, endpoint=False)
        phi1d += 0.5 * (phi1d[1] - phi1d[0])
    else:
        phi1d = np.linspace(0, 2 * np.pi / NFP, NPHI, endpoint=False)
    theta1d = np.linspace(0, 2 * np.pi, NTHETA, endpoint=False)

    theta2d, phi2d = np.meshgrid(theta1d, phi1d)

    np.testing.assert_allclose(phi2d, phi_from_vc, atol=1e-14)
    print(f"phi-grid check passed (half_period={half_period})", flush=True)
