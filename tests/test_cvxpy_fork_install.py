import pytest

from lao.cvxpy_compat import has_cvxpy_fork


@pytest.mark.skipif(
    not has_cvxpy_fork(),
    reason="requires the separately installed xuwkk/cvxpy fork",
)
def test_cvxpy_fork_detected_when_installed():
    import importlib.metadata as importlib_metadata

    import cvxpy as cp

    version = importlib_metadata.version("cvxpy")
    assert has_cvxpy_fork(), (
        "Expected the separately installed DiffAPQP CVXPY fork; "
        f"got cvxpy {version} / cp.__version__={cp.__version__}"
    )
