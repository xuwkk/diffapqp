"""Shared helpers for tutorial benchmark scripts."""

from __future__ import annotations

import contextlib
import time

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset


@contextlib.contextmanager
def capture_cvxpylayers_solver_kwargs():
    """Capture kwargs forwarded from cvxpylayers to diffcp backend."""
    captured = {}
    try:
        from cvxpylayers.interfaces import diffcp_if
    except Exception:
        yield captured
        return

    original = diffcp_if.diffcp.solve_and_derivative_batch

    def wrapped(*args, **kwargs):
        captured.update(kwargs)
        return original(*args, **kwargs)

    diffcp_if.diffcp.solve_and_derivative_batch = wrapped
    try:
        yield captured
    finally:
        diffcp_if.diffcp.solve_and_derivative_batch = original


def random_matrix(rng, rows, cols, matrix_format="dense", density=0.15):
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


def build_problem(seed=1, m=300, n=200, p=60, matrix_format="dense", problem_type="qp"):
    rng = np.random.default_rng(seed)
    P_dense = None
    if problem_type == "qp":
        P_dense = rng.standard_normal((n, n))
        P_dense = P_dense.T @ P_dense + np.eye(n) * 1e-4
        P = cp.psd_wrap(P_dense)

    A = random_matrix(rng, p, n, matrix_format=matrix_format)
    G = random_matrix(rng, m, n, matrix_format=matrix_format)

    q_param = cp.Parameter(n, name="q")
    h_param = cp.Parameter(m, name="h")
    b_param = cp.Parameter(p, name="b")

    x = cp.Variable(n)
    if problem_type == "qp":
        objective = cp.Minimize(0.5 * cp.quad_form(x, P) + q_param.T @ x)
    elif problem_type == "lp":
        objective = cp.Minimize(q_param.T @ x)
    else:
        raise ValueError(f"Unsupported problem_type={problem_type}. Choose from ['qp', 'lp'].")

    prob = cp.Problem(objective, [G @ x <= h_param, A @ x == b_param])
    return prob, A, G, P_dense


def build_dataset(A, G, n, p, n_samples=256, noise_scale=0.2, seed=7):
    rng = np.random.default_rng(seed)
    q_base = rng.standard_normal((n_samples, n))
    x_ref = rng.standard_normal((n_samples, n))

    # Construct feasible base parameters from a reference x.
    b_base = np.asarray((A @ x_ref.T).T)
    h_base = np.asarray((G @ x_ref.T).T) + 0.5 + 0.2 * np.abs(
        rng.standard_normal((n_samples, G.shape[0]))
    )

    q_pert = q_base + noise_scale * rng.standard_normal((n_samples, n))
    # Keep perturbed inequalities mostly feasible by loosening rhs.
    h_pert = h_base + noise_scale * np.abs(rng.standard_normal((n_samples, h_base.shape[1])))
    b_pert = b_base + noise_scale * rng.standard_normal((n_samples, p))
    return (q_base, h_base, b_base), (q_pert, h_pert, b_pert)


def to_param_dict_torch(q, h, b, requires_grad=False):
    return {
        "q": torch.tensor(q, dtype=torch.float32, requires_grad=requires_grad),
        "h": torch.tensor(h, dtype=torch.float32, requires_grad=requires_grad),
        "b": torch.tensor(b, dtype=torch.float32, requires_grad=requires_grad),
    }


class ParamSampleDataset(Dataset):
    """Dataset that returns (q, h, b, sample_idx) per sample."""

    def __init__(self, param_dict):
        self.q = param_dict["q"]
        self.h = param_dict["h"]
        self.b = param_dict["b"]
        self.sample_idx = torch.arange(self.q.shape[0], dtype=torch.long)

    def __len__(self):
        return self.q.shape[0]

    def __getitem__(self, idx):
        return self.q[idx], self.h[idx], self.b[idx], self.sample_idx[idx]


def print_sample_timing(time_batch):
    sample_time_batch = time_batch.get("sample_times", [])
    if not sample_time_batch:
        return

    worker_total_batch = np.array([t["worker_total_time"] for t in sample_time_batch], dtype=float)
    solve_via_data_batch = np.array([t["solve_via_data_time"] for t in sample_time_batch], dtype=float)
    unpack_batch = np.array([t["unpack_time"] for t in sample_time_batch], dtype=float)
    solver_internal_batch = np.array(
        [
            np.nan if t["solver_internal_run_time"] is None else float(t["solver_internal_run_time"])
            for t in sample_time_batch
        ],
        dtype=float,
    )

    print(
        "Worker timing summary "
        f"| total mean/max: {worker_total_batch.mean():.4f}/{worker_total_batch.max():.4f} "
        f"| solve_via_data mean/max: {solve_via_data_batch.mean():.4f}/{solve_via_data_batch.max():.4f} "
        f"| unpack mean/max: {unpack_batch.mean():.4f}/{unpack_batch.max():.4f}"
    )
    if not np.all(np.isnan(solver_internal_batch)):
        gap_batch = solve_via_data_batch - solver_internal_batch
        print(
            "Solver-vs-wrapper summary "
            f"| internal run mean/max: {np.nanmean(solver_internal_batch):.4f}/{np.nanmax(solver_internal_batch):.4f} "
            f"| wrapper gap mean/max: {np.nanmean(gap_batch):.4f}/{np.nanmax(gap_batch):.4f}"
        )


def relative_error(candidate, reference):
    return float(np.linalg.norm(candidate - reference) / (1.0 + np.linalg.norm(reference)))


def max_abs_error(candidate, reference):
    return float(np.max(np.abs(candidate - reference)))


def cosine_similarity(candidate, reference):
    candidate_flat = candidate.reshape(-1)
    reference_flat = reference.reshape(-1)
    denom = float(np.linalg.norm(candidate_flat) * np.linalg.norm(reference_flat))
    return float(np.dot(candidate_flat, reference_flat) / (denom + 1e-12))


def print_cvxpylayers_comparison_summary(
    target_name,
    candidate_target,
    reference_target,
    candidate_grads,
    reference_grads,
):
    """Print compact cvxpylayers-vs-LAPSO target difference and gradient cosines."""
    target_rel = relative_error(candidate_target, reference_target)
    target_abs = max_abs_error(candidate_target, reference_target)
    cos_q = cosine_similarity(candidate_grads["q"], reference_grads["q"])
    cos_h = cosine_similarity(candidate_grads["h"], reference_grads["h"])
    cos_b = cosine_similarity(candidate_grads["b"], reference_grads["b"])

    print(
        "cvxpylayers comparison summary "
        f"| diff ({target_name}_rel={target_rel:.3e}, {target_name}_abs={target_abs:.3e}) "
        f"| grad_cos_sim (q={cos_q:.6f}, h={cos_h:.6f}, b={cos_b:.6f})"
    )


def run_cvxpylayers_comparison(
    *,
    title,
    prob,
    pert_data,
    solver_name,
    shared_solver_args,
    verbose,
    make_target_and_loss,
    reference_target,
    reference_grads,
    target_name,
):
    """Run shared cvxpylayers plumbing; caller supplies target/loss construction."""
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)

    try:
        from cvxpylayers.torch import CvxpyLayer
    except Exception:
        print("[SKIP] cvxpylayers is not installed.")
        return

    q_param = prob.param_dict["q"]
    h_param = prob.param_dict["h"]
    b_param = prob.param_dict["b"]
    x_var = prob.variables()[0]
    cxl = CvxpyLayer(prob, parameters=[q_param, h_param, b_param], variables=[x_var])
    cxl_solver_args = {"solve_method": solver_name, "verbose": verbose, **shared_solver_args}

    q_cxl = pert_data["q"].detach().clone().to(dtype=torch.float64).requires_grad_(True)
    h_cxl = pert_data["h"].detach().clone().to(dtype=torch.float64).requires_grad_(True)
    b_cxl = pert_data["b"].detach().clone().to(dtype=torch.float64).requires_grad_(True)

    t0 = time.time()
    with capture_cvxpylayers_solver_kwargs() as forwarded_kwargs:
        x_sol, = cxl(q_cxl, h_cxl, b_cxl, solver_args=cxl_solver_args)
    target, loss = make_target_and_loss(x_sol, q_cxl, h_cxl, b_cxl)
    forward_wall = time.time() - t0

    t1 = time.time()
    loss.backward()
    backward_wall = time.time() - t1

    candidate_grads = {
        "q": q_cxl.grad.detach().cpu().numpy(),
        "h": h_cxl.grad.detach().cpu().numpy(),
        "b": b_cxl.grad.detach().cpu().numpy(),
    }

    print(f"{'backend':24s} {'forward(s)':>12s} {'backward(s)':>12s}")
    print(f"{'cvxpylayers':24s} {forward_wall:12.6f} {backward_wall:12.6f}")
    print(f"cvxpylayers solver_args (input): {cxl_solver_args}")
    if len(forwarded_kwargs) > 0:
        print(f"cvxpylayers solver kwargs (forwarded to diffcp): {forwarded_kwargs}")
    else:
        print("cvxpylayers solver kwargs (forwarded to diffcp): unavailable")

    print_cvxpylayers_comparison_summary(
        target_name,
        target.detach().cpu().numpy(),
        reference_target,
        candidate_grads,
        reference_grads,
    )


def add_common_benchmark_args(parser, solver_help):
    parser.add_argument("--solver", type=str, default="OSQP", help=solver_help)
    parser.add_argument("--samples", type=int, default=32, help="Number of dataset samples.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--n-cores", type=int, default=1, help="Number of parallel worker slots.")
    parser.add_argument("--size", type=str, default="small", help="Size of the problem.")
    parser.add_argument(
        "--matrix-format",
        type=str,
        default="dense",
        choices=["dense", "sparse"],
        help="Constraint matrix storage format for A/G.",
    )
    parser.add_argument(
        "--problem-type",
        type=str,
        default="qp",
        choices=["qp", "lp"],
        help="Optimization problem type to benchmark.",
    )
    parser.add_argument("--noise", type=float, default=0.1, help="Perturbation scale.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed.")
    parser.add_argument("--verbose", action="store_true", help="Verbose mode.", default=False)


def apply_problem_size(args):
    if args.size == "large":
        args.m, args.n, args.p = 750, 500, 100
    elif args.size == "medium":
        args.m, args.n, args.p = 300, 200, 60
    elif args.size == "small":
        args.m, args.n, args.p = 100, 80, 20
    elif args.size == "xsmall":
        args.m, args.n, args.p = 50, 40, 10
    else:
        raise ValueError(f"Invalid size: {args.size}. Choose from {['large', 'medium', 'small', 'xsmall']}")
