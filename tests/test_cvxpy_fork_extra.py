import sys

import pytest


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="cvxpy-fork extra requires Python 3.11+ (xuwkk/cvxpy fork).",
)
def test_cvxpy_fork_detected_when_installed():
    import importlib.metadata as importlib_metadata

    import cvxpy as cp

    from lao.cvxpy_compat import has_cvxpy_fork

    version = importlib_metadata.version("cvxpy")
    assert has_cvxpy_fork(), (
        "Expected fork cvxpy after lao[cvxpy-fork] install; "
        f"got cvxpy {version} / cp.__version__={cp.__version__}"
    )
