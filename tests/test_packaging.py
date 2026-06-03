import importlib.metadata as importlib_metadata

import lao
from lao import Layer, ValueFuncLayer, has_cvxpy_fork


def test_public_api_exports():
    assert lao.__version__ == "0.1.0"
    assert ValueFuncLayer is not None
    assert Layer is not None
    assert isinstance(has_cvxpy_fork(), bool)


def test_installed_distribution_matches_package_version():
    dist_version = importlib_metadata.version("lao")
    assert dist_version == lao.__version__
