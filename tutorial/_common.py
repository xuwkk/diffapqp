"""
Shared helpers for runnable tutorial scripts.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from lao.utils import return_standard_form_in_cvxpy


DEFAULT_SOLVE_KWARGS = {
    "solver": cp.OSQP,
    "eps_abs": 1e-7,
    "eps_rel": 1e-7,
    "max_iter": 20000,
}


def to_std_param_value(value):
    """Map an original parameter value to standardized parameter shape."""
    arr = np.asarray(value)
    if arr.ndim == 0:
        return np.array([arr.item()])
    if arr.ndim == 1:
        return arr
    return arr.reshape(-1, order="F")


def build_demo_problem():
    """Return a tiny parametric QP used by both simple tutorials."""
    x = cp.Variable(2, name="x")
    q = cp.Parameter(2, name="q")
    b = cp.Parameter(1, name="b")
    objective = cp.Minimize(0.5 * cp.sum_squares(x) + q @ x)
    constraints = [cp.sum(x) == b, x >= 0]
    prob = cp.Problem(objective, constraints)
    return prob, x, q, b


def standardize_and_assign(prob, values, canonicalize_solver="OSQP"):
    """Build standardized problem and assign original/standardized parameter values."""
    std_prob, var_size_dict, prob_data = return_standard_form_in_cvxpy(
        prob, sparse=False, canonicalize_solver=canonicalize_solver
    )
    for name, value in values.items():
        prob.param_dict[name].value = value
        std_prob.param_dict[name].value = to_std_param_value(value)
    return std_prob, var_size_dict, prob_data


def solve_original_and_standard(prob, std_prob, solve_kwargs=None):
    """Solve original and standardized problems with shared solver settings."""
    kwargs = dict(DEFAULT_SOLVE_KWARGS if solve_kwargs is None else solve_kwargs)
    prob.solve(**kwargs)
    std_prob.solve(**kwargs)
    return kwargs
