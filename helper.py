"""
Helper functions for testing differentiable QP/LP (cvxpy, cvxpylayers, ValueFuncLayer).
"""

import numpy as np
import torch
from scipy import sparse
import cvxpy as cp
from cvxpylayers.torch import CvxpyLayer

from lapso import ValueFuncLayer, Layer

_SIZE_DIMS = { # (n_vars, n_eq, n_ineq)
    "xsmall": (15, 8, 18),
    "small": (100, 40, 40),
    "medium": (400, 240, 480),
    "large": (1500, 900, 1800),
}


def return_problem_size(size: str):
    """Return (n_vars, n_eq, n_ineq) for the given size preset."""
    if size not in _SIZE_DIMS:
        raise ValueError(f"Invalid size: {size}. Choose from {list(_SIZE_DIMS)}")
    return _SIZE_DIMS[size]


def return_qp_data(
    size,
    sparsity_ratio,
    batch_size,
    random_seed=0,
    is_lp=False,
    n=None,
    m=None,
    p=None,
    dtype="float32",
):
    """Generate random QP (or LP) data: P, q, A, G, b, h, sparse matrices, and a feasible batch."""
    np.random.seed(random_seed)
    if n is None:
        n, m, p = return_problem_size(size)

    if is_lp:
        P_numpy = np.zeros((n, n))
        P_sparse = sparse.csc_matrix(P_numpy.astype(dtype))
    else:
        rng = np.random.default_rng(random_seed)
        P_sparse = sparse.random(n, n, density=1 - sparsity_ratio, data_rvs=rng.standard_normal)
        P_sparse = sparse.triu(P_sparse, k=1) + P_sparse.T
        abs_row_sum = np.abs(P_sparse).sum(axis=1).A.ravel()
        P_sparse = (P_sparse + sparse.diags(abs_row_sum + 1e-2)).tocsc()
        P_numpy = P_sparse.toarray()

    A_numpy = np.random.randn(m, n)
    G_numpy = np.random.randn(p, n)
    A_numpy = np.where(np.random.rand(m, n) < 1 - sparsity_ratio, A_numpy, 0)
    G_numpy = np.where(np.random.rand(p, n) < 1 - sparsity_ratio, G_numpy, 0)
    A_sparse = sparse.csc_matrix(A_numpy.astype(dtype))
    G_sparse = sparse.csc_matrix(G_numpy.astype(dtype))

    x_0_batch = np.random.randn(batch_size, n)
    b_batch = x_0_batch @ A_numpy.T
    h_value_ = x_0_batch @ G_numpy.T
    h_batch = h_value_ + np.abs(h_value_) * np.random.rand(batch_size, p) * 0.1
    q_batch = np.random.randn(batch_size, n)

    print(f"Sparsity P: {1 - P_sparse.nnz / (n * n):.3f}")
    print(f"Sparsity A: {1 - A_sparse.nnz / (m * n):.3f}")
    print(f"Sparsity G: {1 - G_sparse.nnz / (p * n):.3f}")
    print(f"min eig(P): {np.min(np.linalg.eigvals(P_numpy)):.4f}")

    return (
        P_numpy.astype(dtype),
        q_batch.astype(dtype),
        A_numpy.astype(dtype),
        G_numpy.astype(dtype),
        b_batch.astype(dtype),
        h_batch.astype(dtype),
        P_sparse,
        A_sparse,
        G_sparse,
        x_0_batch.astype(dtype),
        (h_batch - h_value_).astype(dtype),
    )


def return_cvxpy_problem(P_sparse, A_sparse, G_sparse, with_binary=False):
    """Build CVXPY problem: min 0.5 x'Px + q'x s.t. Ax=b, Gx<=h (and optionally binary y with y fixed)."""
    n = P_sparse.shape[0]
    m = A_sparse.shape[0]
    p = G_sparse.shape[0]

    if with_binary:
        y = cp.Variable(n, name="y", boolean=True)
        x = cp.Variable(n, name="x")
        b_param = cp.Parameter(m, name="param_b")
        h_param = cp.Parameter(p, name="param_h")
        q_param = cp.Parameter(n, name="param_q")
        prob = cp.Problem(
            cp.Minimize(
                0.5 * cp.quad_form(x, cp.psd_wrap(P_sparse))
                + 0.5 * cp.quad_form(y, cp.psd_wrap(P_sparse))
                + q_param @ x
                + q_param @ y
            ),
            [A_sparse @ (x + y) == b_param, G_sparse @ (x + y) <= h_param],
        )
        x_new = cp.Variable(n, name="x")
        y_new = cp.Variable(n, name="y")
        b_new = cp.Parameter(m, name="param_b")
        h_new = cp.Parameter(p, name="param_h")
        q_new = cp.Parameter(n, name="param_q")
        y_param = cp.Parameter(n, name="param_y")
        prob_fixed_y = cp.Problem(
            cp.Minimize(
                0.5 * cp.quad_form(x_new, cp.psd_wrap(P_sparse))
                + 0.5 * cp.quad_form(y_new, cp.psd_wrap(P_sparse))
                + q_new @ x_new
                + q_new @ y_new
            ),
            [
                A_sparse @ (x_new + y_new) == b_new,
                G_sparse @ (x_new + y_new) <= h_new,
                y_new == y_param,
            ],
        )
        return prob, prob_fixed_y

    x = cp.Variable(n, name="x")
    b_param = cp.Parameter(m, name="param_b")
    h_param = cp.Parameter(p, name="param_h")
    q_param = cp.Parameter(n, name="param_q")
    prob = cp.Problem(
        cp.Minimize(0.5 * cp.quad_form(x, cp.psd_wrap(P_sparse)) + q_param @ x),
        [A_sparse @ x == b_param, G_sparse @ x <= h_param],
    )
    return prob


def quadratic_loss(x, y, P, q):
    """Batch loss 0.5 x'Px + q'x (and same in y if y is not None). x, q: (b, n); P: (n, n)."""
    if y is not None:
        quad_term = (
            0.5 * torch.einsum("bi,ij,bj->b", x, P, x)
            + 0.5 * torch.einsum("bi,ij,bj->b", y, P, y)
        )
        linear_term = torch.einsum("bi,bi->b", x + y, q)
    else:
        quad_term = 0.5 * torch.einsum("bi,ij,bj->b", x, P, x)
        linear_term = torch.einsum("bi,bi->b", x, q)
    return quad_term + linear_term


def cos_sim(x, y):
    """Cosine similarity per batch row; x, y shape (batch, n)."""
    xy = np.einsum("bi,bi->b", x, y)
    nrm = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    return np.where(nrm > 0, xy / nrm, 0.0)


def solve_by_cvxpy(prob, param_value_dict, solver="OSQP", verbose=True):
    """Solve the CVXPY problem with given param values; returns optimal objective value."""
    for key, item in prob.param_dict.items():
        item.value = param_value_dict[key]
    prob.solve(solver=solver)
    if verbose:
        print(f"CVXPY solution: {prob.value}")
    return prob.value


def return_diffapqp_layers(P_sparse, A_sparse, G_sparse, layer_type="value", with_binary=False,
                           max_n_cores: int = -1):
    """Return a differentiable layer (e.g. ValueFuncLayer) for the given QP matrices."""
    out = return_cvxpy_problem(P_sparse, A_sparse, G_sparse, with_binary=with_binary)
    prob = out[0] if with_binary else out
    if layer_type == "value":
        return ValueFuncLayer(prob)
    elif layer_type == "layer":
        return Layer(prob)
    raise ValueError(f"Invalid layer_type: {layer_type}")
    

def return_cvxpylayers(P_sparse, A_sparse, G_sparse, with_binary=False):
    """Build CvxpyLayer for the QP with given sparse matrices (same formulation as return_cvxpy_problem)."""
    n = P_sparse.shape[0]
    m = A_sparse.shape[0]
    p = G_sparse.shape[0]
    b_param = cp.Parameter(m, name="param_b")
    h_param = cp.Parameter(p, name="param_h")
    q_param = cp.Parameter(n, name="param_q")
    x = cp.Variable(n, name="x")

    if with_binary:
        y_param = cp.Parameter(n, name="param_y")
        y = cp.Variable(n, name="y")
        problem = cp.Problem(
            cp.Minimize(
                0.5 * cp.quad_form(x, cp.psd_wrap(P_sparse))
                + 0.5 * cp.quad_form(y, cp.psd_wrap(P_sparse))
                + q_param @ x
                + q_param @ y
            ),
            [
                A_sparse @ (x + y) == b_param,
                G_sparse @ (x + y) <= h_param,
                y == y_param,
            ],
        )
        return CvxpyLayer(problem, parameters=[b_param, h_param, q_param, y_param], variables=[x, y])
    
    # cvxpylayers now supports return dual variables
    
    eq_cons = A_sparse @ x == b_param
    ineq_cons = G_sparse @ x <= h_param
    
    problem = cp.Problem(
        cp.Minimize(0.5 * cp.quad_form(x, cp.psd_wrap(P_sparse)) + q_param @ x),
        [eq_cons, ineq_cons],
    )
    return CvxpyLayer(problem, parameters=[b_param, h_param, q_param], variables=[x, eq_cons.dual_variables[0], 
                                                                                  ineq_cons.dual_variables[0]
                                                                                  ])


def assign_cvxpy_parameters(prob, param_dict):
    """Set prob.param_dict[key].value = param_dict[key] for each key. Modifies prob in place."""
    for key, value in param_dict.items():
        prob.param_dict[key].value = value
    return prob