"""
Advanced tutorial demo with multiple QP problem types.

Run from repo root:
    python tutorial/problem_types_demo.py
"""

from __future__ import annotations

import pathlib
import sys

import cvxpy as cp
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lapso.utils import return_standard_form_in_cvxpy


def _to_std_param_value(value):
    arr = np.asarray(value)
    if arr.ndim == 0:
        return np.array([arr.item()])
    if arr.ndim == 1:
        return arr
    return arr.reshape(-1, order="F")


def _assert_standard_constraints_satisfied(std_prob, prob_data, tol=1e-5):
    x = std_prob.variables()[0].value
    if x is None:
        raise AssertionError("Standardized problem has no primal solution.")

    rhs_eq = np.array(prob_data["b"], copy=True)
    rhs_ineq = np.array(prob_data["h"], copy=True)

    for key, mat in prob_data["B"].items():
        rhs_eq = rhs_eq + mat @ std_prob.param_dict[key].value
    for key, mat in prob_data["H"].items():
        rhs_ineq = rhs_ineq + mat @ std_prob.param_dict[key].value

    A = prob_data["A"]
    G = prob_data["G"]

    if A.shape[0] > 0:
        eq_violation = np.linalg.norm(A @ x - rhs_eq, ord=np.inf)
        if eq_violation > tol:
            raise AssertionError(f"Equality violation too large: {eq_violation}")

    if G.shape[0] > 0:
        ineq_violation = np.max(G @ x - rhs_ineq)
        if ineq_violation > tol:
            raise AssertionError(f"Inequality violation too large: {ineq_violation}")


def _solve_and_check(prob, param_values, rtol=1e-4, atol=1e-5):
    for name, value in param_values.items():
        prob.param_dict[name].value = value

    std_prob, _, prob_data = return_standard_form_in_cvxpy(
        prob, sparse=False, canonicalize_solver="OSQP"
    )

    for name, value in param_values.items():
        std_prob.param_dict[name].value = _to_std_param_value(value)

    solve_kwargs = {"solver": cp.OSQP, "eps_abs": 1e-7, "eps_rel": 1e-7, "max_iter": 20000}
    prob.solve(**solve_kwargs)
    std_prob.solve(**solve_kwargs)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise AssertionError(f"Original problem not solved: {prob.status}")
    if std_prob.status not in ("optimal", "optimal_inaccurate"):
        raise AssertionError(f"Standardized problem not solved: {std_prob.status}")

    np.testing.assert_allclose(prob.value, std_prob.value, rtol=rtol, atol=atol)
    _assert_standard_constraints_satisfied(std_prob, prob_data, tol=1e-5)


def case_unconstrained_mixed_parameters():
    X = cp.Variable((2, 2))
    v = cp.Variable(2)
    C = cp.Parameter((2, 2), name="C")
    p = cp.Parameter(2, name="p")
    s = cp.Parameter(name="s")
    objective = cp.Minimize(
        0.5 * cp.sum_squares(X)
        + 0.5 * cp.sum_squares(v)
        + cp.sum(cp.multiply(C, X))
        + p @ v
        + s * cp.sum(v)
    )
    prob = cp.Problem(objective, [])
    _solve_and_check(prob, {"C": np.array([[0.2, -0.3], [0.7, 0.1]]), "p": np.array([0.5, -0.4]), "s": 0.3})


def case_portfolio_like_qp():
    n = 5
    w = cp.Variable(n)
    Sigma = np.array(
        [
            [1.2, 0.2, 0.1, 0.0, 0.1],
            [0.2, 1.1, 0.3, 0.1, 0.0],
            [0.1, 0.3, 1.4, 0.2, 0.1],
            [0.0, 0.1, 0.2, 1.0, 0.2],
            [0.1, 0.0, 0.1, 0.2, 1.3],
        ]
    )
    Sigma = 0.5 * (Sigma + Sigma.T)
    c = cp.Parameter(n, name="c")
    ub = cp.Parameter(n, name="ub")
    objective = cp.Minimize(0.5 * cp.quad_form(w, Sigma) + c @ w)
    constraints = [cp.sum(w) == 1.0, w >= 0.0, w <= ub]
    prob = cp.Problem(objective, constraints)
    _solve_and_check(prob, {"c": np.array([-0.056, -0.035, -0.077, -0.042, -0.049]), "ub": np.array([0.45, 0.50, 0.40, 0.35, 0.30])})


def case_coupled_blocks_shared_parameter():
    x = cp.Variable(3)
    y = cp.Variable(3)
    p = cp.Parameter(3, name="p")
    d = cp.Parameter(3, name="d")
    u = cp.Parameter(3, name="u")
    objective = cp.Minimize(0.5 * cp.sum_squares(x) + 0.5 * cp.sum_squares(y) + p @ (x - y))
    constraints = [x + y == d, x - y <= u, x >= -0.5]
    prob = cp.Problem(objective, constraints)
    _solve_and_check(prob, {"p": np.array([0.2, -0.3, 0.4]), "d": np.array([0.5, -0.2, 1.0]), "u": np.array([0.8, 0.6, 1.2])})


def case_matrix_dispatch_capacity_balance():
    X = cp.Variable((3, 2))
    C = cp.Parameter((3, 2), name="C")
    cap = cp.Parameter((3, 2), name="cap")
    supply = cp.Parameter(3, name="supply")
    demand = cp.Parameter(2, name="demand")
    objective = cp.Minimize(0.5 * cp.sum_squares(X) + cp.sum(cp.multiply(C, X)))
    constraints = [cp.sum(X, axis=1) <= supply, cp.sum(X, axis=0) == demand, X >= 0.0, X <= cap]
    prob = cp.Problem(objective, constraints)
    _solve_and_check(
        prob,
        {
            "C": np.array([[0.6, 0.2], [0.4, 0.7], [0.3, 0.5]]),
            "cap": np.array([[0.9, 0.8], [0.7, 0.9], [0.8, 0.6]]),
            "supply": np.array([1.1, 1.0, 0.9]),
            "demand": np.array([1.4, 1.2]),
        },
    )


def case_parameter_overlap_objective_constraints():
    x = cp.Variable(4)
    p = cp.Parameter(4, name="p")
    objective = cp.Minimize(0.5 * cp.sum_squares(x) + p @ x)
    constraints = [cp.sum(x) == cp.sum(p), x <= p + 0.5, x >= -1.0]
    prob = cp.Problem(objective, constraints)
    _solve_and_check(prob, {"p": np.array([0.1, 0.3, -0.2, 0.4])})


def main():
    cases = [
        ("unconstrained mixed parameters", case_unconstrained_mixed_parameters),
        ("portfolio-like QP", case_portfolio_like_qp),
        ("coupled blocks shared parameter", case_coupled_blocks_shared_parameter),
        ("matrix dispatch capacity balance", case_matrix_dispatch_capacity_balance),
        ("parameter overlap objective/constraints", case_parameter_overlap_objective_constraints),
    ]
    print("Running advanced tutorial cases...")
    for name, fn in cases:
        fn()
        print(f"[OK] {name}")
    print(f"Completed {len(cases)} cases.")


if __name__ == "__main__":
    main()

