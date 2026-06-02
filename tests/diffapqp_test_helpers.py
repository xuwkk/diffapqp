import cvxpy as cp
import numpy as np


def make_box_qp():
    x = cp.Variable(2, name="x")
    q = cp.Parameter(2, name="q")
    prob = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(x) + q @ x),
        [x >= 0, x <= 10],
    )
    return prob, q


def make_box_lp():
    x = cp.Variable(2, name="x")
    q = cp.Parameter(2, name="q")
    prob = cp.Problem(
        cp.Minimize(q @ x),
        [x >= 0, x <= 1],
    )
    return prob, q


def make_matrix_box_qp():
    X = cp.Variable((2, 2), name="X")
    Q = cp.Parameter((2, 2), name="Q")
    prob = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(X) + cp.sum(cp.multiply(Q, X))),
        [X >= 0, X <= 10],
    )
    return prob, Q


def central_difference(fn, point, direction, eps=1e-5):
    return (fn(point + eps * direction) - fn(point - eps * direction)) / (2 * eps)


def cvxpy_value_fn(prob, param, solver="OSQP"):
    def value_fn(param_value):
        param.value = param_value
        return prob.solve(solver=solver, eps_abs=1e-9, eps_rel=1e-9, polishing=True)

    return value_fn


def cvxpy_solution_sum_fn(prob, param, variable_name, solver="OSQP"):
    def solution_loss_fn(param_value):
        param.value = param_value
        prob.solve(solver=solver, eps_abs=1e-9, eps_rel=1e-9, polishing=True)
        return float(np.sum(prob.var_dict[variable_name].value))

    return solution_loss_fn
