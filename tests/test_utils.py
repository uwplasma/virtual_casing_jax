from __future__ import annotations

import contextlib
import warnings

import jax
import jax.numpy as jnp
import pytest

import virtual_casing_jax.utils as vc_utils
from virtual_casing_jax.utils import autotune_chunk_sizes, warn_if_x64_needed


def test_cpu_b_autotune_keeps_small_target_grid_unblocked():
    src, trg = autotune_chunk_sizes("b", nsrc=18432, ntrg=144, backend="cpu")

    assert src == 512
    assert trg is None


def test_cpu_b_autotune_blocks_larger_target_grid():
    src, trg = autotune_chunk_sizes("b", nsrc=18432, ntrg=512, backend="cpu")

    assert src == 512
    assert trg == 64


def test_cpu_b_autotune_target_env_override_wins(monkeypatch):
    monkeypatch.setenv("VCJAX_CHUNK_B_TRG", "32")

    src, trg = autotune_chunk_sizes("b", nsrc=18432, ntrg=144, backend="cpu")

    assert src == 512
    assert trg == 32


def test_autotune_follows_a_pinned_default_device(monkeypatch):
    import jax

    # A CPU pin on a GPU host must get the CPU sizes, not those of the default backend.
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert autotune_chunk_sizes("b", nsrc=18432, ntrg=512) == (4096, 256)
    with jax.default_device(jax.devices("cpu")[0]):
        assert autotune_chunk_sizes("b", nsrc=18432, ntrg=512) == (512, 64)


@contextlib.contextmanager
def _x64(enabled):
    # jax.enable_x64 does not exist on JAX 0.6.2, the newest JAX on Python 3.10.
    # The config flag exists on every supported version; restore it afterwards.
    old = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", enabled)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", old)


@pytest.fixture
def fresh_precision_warning(monkeypatch):
    monkeypatch.setattr(vc_utils, "_precision_warning_emitted", False)


@pytest.mark.parametrize("x64_enabled", [False, True])
def test_precision_warning_names_the_remedy_for_the_active_x64_mode(fresh_precision_warning, x64_enabled):
    with _x64(x64_enabled):
        with pytest.warns(RuntimeWarning, match="float32 precision") as caught:
            warn_if_x64_needed(8, jnp.float32)

    message = str(caught[0].message)
    assert "Use float64" in message
    assert ("JAX_ENABLE_X64=1" in message) is (not x64_enabled)


def test_precision_warning_is_emitted_once_per_process(fresh_precision_warning):
    with pytest.warns(RuntimeWarning):
        warn_if_x64_needed(8, jnp.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_if_x64_needed(8, jnp.float32)


@pytest.mark.parametrize("digits,dtype", [(5, jnp.float32), (8, jnp.float64)])
def test_precision_warning_is_silent_when_not_needed(fresh_precision_warning, digits, dtype):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_if_x64_needed(digits, dtype)
