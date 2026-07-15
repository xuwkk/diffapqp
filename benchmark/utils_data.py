"""
Common data construction utilities for benchmark scripts
"""

import cvxpy as cp
import numpy as np
import scipy.sparse as sp

from lao.utils import get_default_solver_args
import torch

def apply_problem_size(args):
    # n: number of decision variables, m: number of inequality constraints (usually larger than n)
    # p: number of equality constraints (usually smaller than n)
    if args.size == "large":
        args.m, args.n, args.p = 1000, 700, 400
    elif args.size == "medium":
        args.m, args.n, args.p = 700, 490, 280
    elif args.size == "small":
        args.m, args.n, args.p = 250, 175, 100
    elif args.size == "xsmall":
        args.m, args.n, args.p = 100, 70, 40
    else:
        raise ValueError(f"Invalid size: {args.size}. Choose from {['large', 'medium', 'small', 'xsmall']}")


def to_param_dict_torch(q, h, b, requires_grad=False):
    return {
        "q": torch.tensor(q, dtype=torch.float32, requires_grad=requires_grad),
        "h": torch.tensor(h, dtype=torch.float32, requires_grad=requires_grad),
        "b": torch.tensor(b, dtype=torch.float32, requires_grad=requires_grad),
    }

def _matrix_to_format(matrix, matrix_format="dense", density=0.10):
    if matrix_format == "sparse":
        mask = np.random.default_rng(0).random(matrix.shape) < density
        masked = matrix * mask
        return sp.csc_matrix(masked)
    return matrix

def _random_matrix(rng, rows, cols, matrix_format="dense", density=0.10):
    if matrix_format == "sparse":
        return sp.random(
            rows,
            cols,
            density=density,
            format="csc",
            random_state=rng,
            data_rvs=rng.standard_normal,
        )
    return rng.standard_normal((rows, cols))


def _normalize_rows(matrix, eps=1e-12):
    row_norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    row_norms = np.maximum(row_norms, eps)
    return matrix / row_norms


def _well_conditioned_equality_matrix(rng, rows, cols):
    raw = rng.standard_normal((cols, rows))
    q, _ = np.linalg.qr(raw)
    return q.T


def _well_conditioned_inequality_matrix(rng, rows, cols):
    return _normalize_rows(rng.standard_normal((rows, cols)))


def _well_conditioned_spd(rng, n, eig_min=1.0, eig_max=10.0):
    raw = rng.standard_normal((n, n))
    q, _ = np.linalg.qr(raw)
    eigvals = np.linspace(eig_min, eig_max, n)
    return q @ np.diag(eigvals) @ q.T


def _diagonal_psd_matrix(rng, n, data_mode="well_conditioned"):
    if data_mode == "well_conditioned":
        diag = np.linspace(1.0, 10.0, n)
    else:
        diag = 0.5 + np.abs(rng.standard_normal(n))
    return np.diag(diag)

def build_problem(
    seed,
    m,
    n,
    p,
    matrix_format,
    problem_type,
    data_mode,
):
    rng = np.random.default_rng(seed)
    P_matrix = None
    if problem_type == "qp":
        if matrix_format == "sparse":
            P_matrix = _diagonal_psd_matrix(rng, n, data_mode=data_mode)
            P = cp.psd_wrap(sp.diags(np.diag(P_matrix), format="csc"))
        elif matrix_format == "dense":
            if data_mode == "well_conditioned":
                P_matrix = _well_conditioned_spd(rng, n)
            else:
                P_matrix = rng.standard_normal((n, n))
                P_matrix = P_matrix.T @ P_matrix + np.eye(n) * 1e-4
            P = cp.psd_wrap(P_matrix)
        else:
            raise ValueError(f"Unsupported matrix_format={matrix_format}. Choose from ['sparse', 'dense'].")

    if data_mode == "well_conditioned":
        A_dense = _well_conditioned_equality_matrix(rng, p, n)
        G_dense = _well_conditioned_inequality_matrix(rng, m, n)
        A = _matrix_to_format(A_dense, matrix_format=matrix_format)
        G = _matrix_to_format(G_dense, matrix_format=matrix_format)
    else:
        A = _random_matrix(rng, p, n, matrix_format=matrix_format)
        G = _random_matrix(rng, m, n, matrix_format=matrix_format)

    q_param = cp.Parameter(n, name="q")
    h_param = cp.Parameter(m, name="h")
    b_param = cp.Parameter(p, name="b")

    x = cp.Variable(n, name='x')
    if problem_type == "qp":
        objective = cp.Minimize(0.5 * cp.quad_form(x, P) + q_param.T @ x)
    elif problem_type == "lp":
        objective = cp.Minimize(q_param.T @ x)
    else:
        raise ValueError(f"Unsupported problem_type={problem_type}. Choose from ['qp', 'lp'].")

    prob = cp.Problem(objective, [G @ x <= h_param, A @ x == b_param])
    return prob, A, G, P_matrix

def _make_lp_batch(rng, A_dense, G_dense, n, p, n_samples, data_mode):
    m = G_dense.shape[0]
    x_ref = rng.standard_normal((n_samples, n))
    b = np.asarray((A_dense @ x_ref.T).T)

    active_prob = 0.2 if data_mode == "well_conditioned" else 0.25
    active_mask = rng.random((n_samples, m)) < active_prob
    slack = 0.5 + 0.2 * np.abs(rng.standard_normal((n_samples, m)))
    slack[active_mask] = 0.0
    h = np.asarray((G_dense @ x_ref.T).T) + slack

    lam = np.abs(rng.standard_normal((n_samples, m)))
    lam[~active_mask] = 0.0
    nu = rng.standard_normal((n_samples, p))
    q = -(nu @ A_dense + lam @ G_dense)
    return q, h, b, x_ref, slack

def build_dataset(
    A,
    G,
    n,
    p,
    n_samples=256,
    noise_scale=0.2,
    seed=7,
    problem_type="qp",
    data_mode="well_conditioned",
):
    rng = np.random.default_rng(seed)
    
    A_dense = A.toarray() if sp.issparse(A) else np.asarray(A)
    G_dense = G.toarray() if sp.issparse(G) else np.asarray(G)

    if problem_type == "qp":
        q_base = rng.standard_normal((n_samples, n))
        x_ref = rng.standard_normal((n_samples, n))
        b_base = np.asarray((A_dense @ x_ref.T).T)
        slack_base = 0.5 + 0.2 * np.abs(
            rng.standard_normal((n_samples, G_dense.shape[0]))
        )
        h_base = np.asarray((G_dense @ x_ref.T).T) + slack_base

        x_pert = x_ref + noise_scale * rng.standard_normal((n_samples, n))
        q_pert = q_base.copy()
        b_pert = np.asarray((A_dense @ x_pert.T).T)
        if data_mode == "well_conditioned":
            h_pert = np.asarray((G_dense @ x_pert.T).T) + slack_base
        else:
            h_pert = np.asarray((G_dense @ x_pert.T).T) + slack_base
            # h_pert = np.asarray((G_dense @ x_pert.T).T) + 0.5 + 0.2 * np.abs(
            #     rng.standard_normal((n_samples, G_dense.shape[0]))
            # )
        return (q_base, h_base, b_base), (q_pert, h_pert, b_pert)

    if problem_type == "lp":
        q_base, h_base, b_base, x_ref, slack_base = _make_lp_batch(
            rng,
            A_dense,
            G_dense,
            n,
            p,
            n_samples,
            data_mode,
        )
        x_pert = x_ref + noise_scale * rng.standard_normal((n_samples, n))
        q_pert = q_base.copy()
        b_pert = np.asarray((A_dense @ x_pert.T).T)
        h_pert = np.asarray((G_dense @ x_pert.T).T) + slack_base
        return (q_base, h_base, b_base), (q_pert, h_pert, b_pert)

    raise ValueError(f"Unsupported problem_type={problem_type}. Choose from ['qp', 'lp'].")


def prepare_benchmark_inputs(args):
    """Build the optimization problem, synthetic dataset, and default solver inputs once."""
    prob, A, G, P_matrix = build_problem(
        seed=args.seed,
        m=args.m,
        n=args.n,
        p=args.p,
        matrix_format=args.matrix_format,
        problem_type=args.problem_type,
        data_mode=args.data_mode,
    )

    (q_base, h_base, b_base), (q_pert, h_pert, b_pert) = build_dataset(
        A,
        G,
        n=args.n,
        p=args.p,
        n_samples=args.samples,
        noise_scale=args.noise,
        seed=args.seed + 1,
        problem_type=args.problem_type,
        data_mode=args.data_mode,
    )

    base_data = to_param_dict_torch(q_base, h_base, b_base, requires_grad=True)
    pert_data = to_param_dict_torch(q_pert, h_pert, b_pert, requires_grad=True)
    solver_name = args.solver.upper()
    solver_args = get_default_solver_args(solver_name)

    return {
        "prob": prob,
        "A": A,
        "G": G,
        "P_matrix": P_matrix,
        "q_base": q_base,
        "q_pert": q_pert,
        "h_base": h_base,
        "h_pert": h_pert,
        "b_base": b_base,
        "b_pert": b_pert,
        "base_data": base_data,
        "pert_data": pert_data,
        "solver_name": solver_name,
        "solver_args": solver_args,
    }
