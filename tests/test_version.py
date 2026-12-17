"""The package reports the version of the installed distribution."""

from importlib.metadata import version

import virtual_casing_jax


def test_version_is_the_installed_distribution_version():
    assert virtual_casing_jax.__version__ == version("virtual_casing_jax")
    assert "__version__" in virtual_casing_jax.__all__
