import importlib.util
import pathlib
import sys

import cvxpy as cp
import numpy as np
import pytest

pytest.importorskip("cvxpy")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
UTILS_PATH = REPO_ROOT / "lapso" / "utils.py"
spec = importlib.util.spec_from_file_location("lapso_utils", UTILS_PATH)
utils = importlib.util.module_from_spec(spec)
sys.modules["lapso_utils_canon"] = utils
spec.loader.exec_module(utils)


def _to_std_param_value(value):
    arr = np.asarray(value)
    if arr.ndim == 0:
        # Scalar parameters are represented as length-1 vectors in standard form.
        return np.array([arr.item()])
    if arr.ndim == 1:
        return arr
    # CVXPY canonicalization vectorizes matrix parameters in column-major order.
    return arr.reshape(-1, order="F")


def _solve_pair_and_compare(prob, param_values, rtol=1e-4, atol=1e-5):
    # Convert original problem to the extracted/reconstructed standard-form problem.
    std_prob, _, _ = utils.return_standard_form_in_cvxpy(
        prob, sparse=False, canonicalize_solver="OSQP"
    )

    for name, value in param_values.items():
        prob.param_dict[name].value = value
        # Standard-form parameters are flattened vectors.
        std_prob.param_dict[name].value = _to_std_param_value(value)

    solve_kwargs = {"solver": cp.OSQP, "eps_abs": 1e-7, "eps_rel": 1e-7, "max_iter": 20000}
    prob.solve(**solve_kwargs)
    std_prob.solve(**solve_kwargs)

    assert prob.status in ("optimal", "optimal_inaccurate")
    assert std_prob.status in ("optimal", "optimal_inaccurate")
    # Objective value equivalence is the core end-to-end correctness check.
    np.testing.assert_allclose(prob.value, std_prob.value, rtol=rtol, atol=atol)


def test_canonicalization_unconstrained_objective_only_parameters():
    # Regression: parameters that appear only in objective (Q) must be preserved.
    x = cp.Variable(3)
    q = cp.Parameter(3, name="q")
    s = cp.Parameter(name="s")
    objective = cp.Minimize(0.5 * cp.sum_squares(x) + q @ x + s * cp.sum(x))
    prob = cp.Problem(objective, [])

    _solve_pair_and_compare(prob, {"q": np.array([1.0, -2.0, 0.3]), "s": 0.7})


def test_canonicalization_eq_and_ineq_constraints_with_vector_parameters():
    x = cp.Variable(3)
    q = cp.Parameter(3, name="q")
    b = cp.Parameter(1, name="b")
    h = cp.Parameter(3, name="h")

    A = np.array([[1.0, 2.0, -1.0]])
    objective = cp.Minimize(0.5 * cp.sum_squares(x) + q @ x)
    constraints = [A @ x == b, x <= h]
    prob = cp.Problem(objective, constraints)

    _solve_pair_and_compare(
        prob,
        {"q": np.array([0.2, -0.4, 0.1]), "b": np.array([0.5]), "h": np.array([1.2, 1.5, 2.0])},
    )


def test_canonicalization_multiple_variables_multiple_parameters():
    x = cp.Variable(2)
    y = cp.Variable(2)
    p = cp.Parameter(2, name="p")
    q = cp.Parameter(2, name="q")
    d = cp.Parameter(2, name="d")
    u = cp.Parameter(2, name="u")

    objective = cp.Minimize(0.5 * cp.sum_squares(x) + 0.5 * cp.sum_squares(y) + p @ x + q @ y)
    constraints = [x + y == d, x - y <= u]
    prob = cp.Problem(objective, constraints)

    _solve_pair_and_compare(
        prob,
        {
            "p": np.array([0.3, -0.1]),
            "q": np.array([-0.2, 0.6]),
            "d": np.array([1.0, -0.5]),
            "u": np.array([0.4, 0.8]),
        },
    )


def test_canonicalization_2d_variable_and_2d_parameter_objective():
    # Covers 2D variable + 2D objective parameter mapping through standardization.
    X = cp.Variable((2, 2))
    C = cp.Parameter((2, 2), name="C")
    r = cp.Parameter(2, name="r")
    c = cp.Parameter(2, name="c")

    objective = cp.Minimize(0.5 * cp.sum_squares(X) + cp.sum(cp.multiply(C, X)))
    constraints = [cp.sum(X, axis=1) <= r, cp.sum(X, axis=0) == c]
    prob = cp.Problem(objective, constraints)

    _solve_pair_and_compare(
        prob,
        {
            "C": np.array([[0.1, -0.3], [0.7, 0.2]]),
            "r": np.array([1.2, 0.8]),
            "c": np.array([0.6, 0.5]),
        },
    )


def test_canonicalization_2d_parameter_in_constraints():
    # Covers 2D parameter contribution in inequality constraints (H blocks).
    X = cp.Variable((2, 2))
    H = cp.Parameter((2, 2), name="H")
    W = cp.Parameter((2, 2), name="W")

    objective = cp.Minimize(0.5 * cp.sum_squares(X) + cp.sum(cp.multiply(W, X)))
    constraints = [X <= H, X >= -1.0]
    prob = cp.Problem(objective, constraints)

    _solve_pair_and_compare(
        prob,
        {"H": np.array([[0.5, 1.0], [0.2, 0.8]]), "W": np.array([[0.4, -0.2], [0.1, 0.3]])},
    )
