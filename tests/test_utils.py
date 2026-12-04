from __future__ import annotations

from virtual_casing_jax.utils import autotune_chunk_sizes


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
