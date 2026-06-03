import warnings

import pytest

from lao.cvxpy_compat import has_cvxpy_fork, warn_missing_cvxpy_fork


def test_has_cvxpy_fork_is_bool():
    assert isinstance(has_cvxpy_fork(), bool)


def test_warn_missing_fork_on_update_without_fork(monkeypatch):
    monkeypatch.setattr("lao.cvxpy_compat.has_cvxpy_fork", lambda: False)
    with pytest.warns(UserWarning, match="lao\\[cvxpy-fork\\]"):
        warn_missing_cvxpy_fork(
            "OSQP",
            warm_start=False,
            update=True,
            warm_start_solution_dict_list=[{}],
        )


def test_no_warn_when_fork_present(monkeypatch):
    monkeypatch.setattr("lao.cvxpy_compat.has_cvxpy_fork", lambda: True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_missing_cvxpy_fork(
            "OSQP",
            warm_start=True,
            update=True,
            warm_start_solution_dict_list=[{"x": [1.0]}],
        )
    assert not caught


def test_no_warn_for_unmodified_solver(monkeypatch):
    monkeypatch.setattr("lao.cvxpy_compat.has_cvxpy_fork", lambda: False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_missing_cvxpy_fork(
            "CLARABEL",
            warm_start=True,
            update=True,
            warm_start_solution_dict_list=[{"x": [1.0]}],
        )
    assert not caught
