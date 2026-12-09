"""Evaluate the virtual-casing plasma field from a VMEX ``wout`` file.

Run from an environment containing VMEX and this package:

    python examples/vmec_extender_python_api.py

Set WOUT below to the path to your VMEC or VMEX equilibrium.
"""

from __future__ import annotations

import os
from pathlib import Path

WOUT = Path("wout_example.nc")
NPHI = 32
NTHETA = 32
DIGITS = 8
TARGET_XYZ = (2.5, 0.0, 0.0)

# VMEX reads this setting when its core is first imported.
os.environ["JAX_ENABLE_X64"] = "1"

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

from vmex import read_wout
from vmex.core.virtual_casing import surface_field_data_from_wout
from virtual_casing_jax import ExteriorFieldConfig, VirtualCasingExteriorField

print(f"Reading {WOUT} and preparing the surface on {jax.default_backend()}")
wout = read_wout(str(WOUT))
surface = surface_field_data_from_wout(
    wout,
    nphi=NPHI,
    ntheta=NTHETA,
)
field = VirtualCasingExteriorField(surface, ExteriorFieldConfig(digits=DIGITS))

target_xyz = np.asarray([TARGET_XYZ])
B, estimate = field.B_plasma_xyz(target_xyz, return_estimate=True)
print("B_plasma_xyz:", np.asarray(B), "relative error estimate:", np.asarray(estimate))
