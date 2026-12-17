"""Utility helpers for virtual_casing_jax."""
from __future__ import annotations

import os
import warnings

import jax
import jax.numpy as jnp
import numpy as np

_precision_warning_emitted = False


def warn_if_x64_needed(digits: int, dtype) -> None:
    """Warn once when requested accuracy is not credible in float32."""
    global _precision_warning_emitted
    if (
        not _precision_warning_emitted
        and int(digits) > 5
        and jnp.dtype(dtype) == jnp.dtype(jnp.float32)
    ):
        remedy = "Use float64 inputs and select float64 in the configuration when a dtype is specified."
        if not jax.config.x64_enabled:
            remedy = "Set JAX_ENABLE_X64=1 before importing JAX. " + remedy
        warnings.warn(
            "The requested virtual-casing accuracy (digits > 5) may exceed float32 precision. " + remedy,
            RuntimeWarning,
            stacklevel=3,
        )
        _precision_warning_emitted = True


def concrete_or_none(x):
    """NumPy value of ``x`` with its derivative dropped, or ``None`` without one.

    Discrete choices (grid sizes, patch sizes, refinement levels) are taken from
    this value.  Under ``jax.grad`` or ``jax.jvp`` the primal is known at trace
    time; under ``jax.jit`` or ``jax.vmap`` it is not.
    """
    if not isinstance(x, jax.core.Tracer):
        return np.asarray(x)
    try:
        return np.asarray(jax.lax.stop_gradient(x))
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return None


def concrete_value(x, remedy: str):
    """As :func:`concrete_or_none`, raising ``ConcretizationTypeError`` with ``remedy``."""
    value = concrete_or_none(x)
    if value is None:
        raise jax.errors.ConcretizationTypeError(jax.lax.stop_gradient(x), remedy)
    return value


def soa_to_array(vec, dof: int, nt: int, npol: int):
    """Convert SoA 1D vector to array with shape (dof, nt, npol)."""
    return jnp.asarray(vec).reshape((dof, nt, npol), order="C")


def array_to_soa(arr):
    """Flatten array with shape (dof, nt, npol) to SoA 1D vector."""
    return jnp.asarray(arr).reshape((-1,), order="C")


def _env_int(name: str):
    val = os.getenv(name)
    if val is None or val == "":
        return None
    try:
        return int(val)
    except ValueError:
        return None


def active_platform() -> str:
    """Platform the next computation runs on: a pinned ``jax.default_device`` wins over the default backend."""
    pinned = jax.config.jax_default_device
    return getattr(pinned, "platform", pinned) or jax.default_backend()


def autotune_chunk_sizes(op: str, nsrc: int, ntrg: int, backend: str | None = None):
    """Heuristic chunk sizes based on op type and the platform that will run it."""
    backend = backend or active_platform()
    op_key = op.lower()

    # Environment overrides
    env_base = f"VCJAX_CHUNK_{op_key.upper()}"
    src_override = _env_int(env_base) or _env_int(f"{env_base}_SRC")
    trg_override = _env_int(f"{env_base}_TRG")

    if backend == "cpu":
        if op_key in ("b", "boff"):
            src = 1024 if nsrc <= 5000 else 512
            trg = 64
        else:
            src = 256 if nsrc >= 2048 else 512
            trg = 32
    else:
        if op_key in ("b", "boff"):
            src = 4096 if nsrc >= 4096 else 1024
            trg = 256
        else:
            src = 1024 if nsrc >= 1024 else 512
            trg = 64

    if (
        trg_override is None
        and backend == "cpu"
        and op_key in ("b", "boff")
        and ntrg <= 256
    ):
        trg = None

    if src_override is not None:
        src = src_override
    if trg_override is not None:
        trg = trg_override

    if nsrc > 0:
        src = min(src, nsrc)
    if ntrg > 0 and trg is not None:
        if ntrg <= trg:
            trg = None
        else:
            trg = min(trg, ntrg)

    return int(src), (None if trg is None else int(trg))


def build_offsurface_levels(
    nt0: int,
    np0: int,
    max_Nt: int = -1,
    max_Np: int = -1,
    max_levels: int = 6,
):
    """Build a doubling refinement schedule for off-surface evaluation."""
    nt = int(nt0)
    npol = int(np0)
    levels = [(nt, npol)]
    for _ in range(max_levels - 1):
        nt2 = nt * 2
        np2 = npol * 2
        if max_Nt > 0:
            nt2 = min(nt2, max_Nt)
        if max_Np > 0:
            np2 = min(np2, max_Np)
        if nt2 == nt and np2 == npol:
            break
        levels.append((int(nt2), int(np2)))
        nt, npol = nt2, np2
    return tuple(levels)


def resolve_chunk_sizes(op: str, chunk_size, target_chunk_size, *, nsrc: int, ntrg: int):
    """Resolve source/target chunk sizes; ``"auto"`` (or ``None`` for the source) asks :func:`autotune_chunk_sizes`."""
    src_auto, trg_auto = autotune_chunk_sizes(op, nsrc, ntrg)
    if chunk_size is None or (isinstance(chunk_size, str) and chunk_size.lower() == "auto"):
        chunk_size = src_auto
    if isinstance(target_chunk_size, str) and target_chunk_size.lower() == "auto":
        target_chunk_size = trg_auto
    if target_chunk_size is not None and not isinstance(target_chunk_size, str):
        target_chunk_size = int(target_chunk_size)
    return int(chunk_size), target_chunk_size
