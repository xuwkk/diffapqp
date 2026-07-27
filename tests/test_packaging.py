import importlib.metadata as importlib_metadata

import diffapqp
import lao
from diffapqp import Layer, SolMapLayer, ValueFuncLayer, has_cvxpy_fork


def test_public_api_exports():
    assert diffapqp.__version__ == "0.2.0"
    assert ValueFuncLayer is not None
    assert Layer is not None
    assert SolMapLayer is Layer
    assert isinstance(has_cvxpy_fork(), bool)


def test_legacy_lao_import_matches_public_api():
    assert lao.__version__ == diffapqp.__version__
    assert lao.Layer is Layer
    assert lao.SolMapLayer is SolMapLayer
    assert lao.ValueFuncLayer is ValueFuncLayer
    assert lao.has_cvxpy_fork is has_cvxpy_fork


def test_installed_distribution_matches_package_version():
    dist_version = importlib_metadata.version("diffapqp")
    assert dist_version == diffapqp.__version__
