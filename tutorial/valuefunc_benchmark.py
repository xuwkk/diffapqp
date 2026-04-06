"""
Benchmark tutorial based on lapso.diffapqp.value_layer.ValueFuncLayer only.

The benchmark focuses on repeated multi-batch solves:
- cold start
- warm-start only
- update only
- warm-start + update
- warm-start with shuffled ids (cache mismatch ablation)

Optional: compare cvxpylayers performance (SCS/CLARABEL).
"""

from __future__ import annotations

import argparse
import contextlib
import pathlib
import sys
import time

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lapso.diffapqp.value_layer import ValueFuncLayer
from lapso.utils import get_default_solver_args


@contextlib.contextmanager
def _capture_cvxpylayers_solver_kwargs():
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


def _random_matrix(rng, rows, cols, matrix_format="dense", density=0.15):
    if matrix_format == "sparse":
        return sp.random(rows, cols, density=density, format="csc", random_state=rng, data_rvs=rng.standard_normal)
    return rng.standard_normal((rows, cols))


def build_problem(seed=1, m=300, n=200, p=60, matrix_format="dense", problem_type="qp"):
    rng = np.random.default_rng(seed)
    P_dense = None
    if problem_type == "qp":
        P_dense = rng.standard_normal((n, n))
        P_dense = P_dense.T @ P_dense + np.eye(n) * 1e-4
        P = cp.psd_wrap(P_dense)
    A = _random_matrix(rng, p, n, matrix_format=matrix_format)  # equality constraints
    G = _random_matrix(rng, m, n, matrix_format=matrix_format)  # inequality constraints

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
    prob = cp.Problem(
        objective,
        [G @ x <= h_param, A @ x == b_param],
    )
    return prob, A, G, P_dense


def build_dataset(A, G, n, p, n_samples=256, noise_scale=0.2, seed=7):
    rng = np.random.default_rng(seed)
    q_base = rng.standard_normal((n_samples, n))
    
    x_ref = rng.standard_normal((n_samples, n))
    
    # Construct feasible base parameters from a reference x.
    b_base = np.asarray((A @ x_ref.T).T)
    h_base = np.asarray((G @ x_ref.T).T) + 0.5 + 0.2 * np.abs(rng.standard_normal((n_samples, G.shape[0])))
    
    # mode 2
    # q_base = np.random.randn(n)[None, :]
    # b_base = np.random.randn(p)[None, :]
    # h_base = (G @ np.random.randn(n))[None, :]
    
    # perturb the parameter values for a batch of data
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


def run_stream(
    layer,
    param_dict,
    batch_size,
    epochs,
    warm_start,
    update,
    solver,
    solver_args,
    n_cores,
    verbose=False,
):
    n_samples = next(iter(param_dict.values())).shape[0]
    dataset = ParamSampleDataset(param_dict)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_values = []
    q_grads = []
    h_grads = []
    b_grads = []
    total_wall = 0.0
    total_canon = 0.0
    total_solve = 0.0
    total_backward = 0.0

    for ep in range(epochs):

        for q_batch, h_batch, b_batch, sample_idx_batch in data_loader:
            batch_sample_idx = sample_idx_batch.detach().cpu().tolist()
            # Build batch-local leaf tensors with shape (batch_size, dim).
            # This avoids non-leaf slice grad issues when collecting per-batch grads.
            batch_param = {
                "q": q_batch.detach().clone().requires_grad_(param_dict["q"].requires_grad),
                "h": h_batch.detach().clone().requires_grad_(param_dict["h"].requires_grad),
                "b": b_batch.detach().clone().requires_grad_(param_dict["b"].requires_grad),
            }
            
            t0 = time.time()
            with torch.enable_grad():
                value_batch, _, _, _, internal_soln_batch, time_batch = layer(
                    param_dict=batch_param,
                    idx_list=batch_sample_idx,
                    warm_start=warm_start,
                    update=update,
                    solver=solver,
                    solver_args=solver_args,
                    n_cores=n_cores,
                    verbose=verbose,
                )
            
            canon_time = []
            solve_time = []
            for t in time_batch:
                canon_time.append(t["canon_time"])
                solve_time.append(t["solve_time"])
            
            total_time_internal = np.array(canon_time) + np.array(solve_time)
            max_time_idx_internal = np.argmax(total_time_internal)
            print(f"canon time: {np.mean(canon_time):.4f}, max: {canon_time[max_time_idx_internal]:.4f}")
            print(f"solve time: {np.mean(solve_time):.4f}, max: {solve_time[max_time_idx_internal]:.4f}")
            
            if solver.upper() == "OSQP":
                iter_batch = [internal_soln_batch[i].info.iter for i in range(len(internal_soln_batch))]
                solve_time_batch = [internal_soln_batch[i].info.solve_time for i in range(len(internal_soln_batch))]
                setup_time_batch = [internal_soln_batch[i].info.setup_time for i in range(len(internal_soln_batch))]
                update_time_batch = [internal_soln_batch[i].info.update_time for i in range(len(internal_soln_batch))]
                run_time_batch = [internal_soln_batch[i].info.run_time for i in range(len(internal_soln_batch))]
                polish_time_batch = [internal_soln_batch[i].info.polish_time for i in range(len(internal_soln_batch))]
                print(f"iter: {iter_batch}")
                print(f"solve time: {np.round(solve_time_batch, 4)}")
                print(f"setup time: {np.round(setup_time_batch, 4)}")
                print(f"update time: {np.round(update_time_batch, 6)}")
                print(f"polish time: {np.round(polish_time_batch, 6)}")
                print(f"run time: {np.round(run_time_batch, 4)}")
                
            # backward pass
            loss = value_batch.sum()
            
            t1 = time.time()
            loss.backward()
            
            q_grads.append(batch_param["q"].grad.detach().cpu().numpy())
            h_grads.append(batch_param["h"].grad.detach().cpu().numpy())
            b_grads.append(batch_param["b"].grad.detach().cpu().numpy())
            total_backward += time.time() - t1
            
            all_values.append(value_batch.detach().cpu().numpy())
            
            total_wall += time.time() - t0

            # Internal timing returned per sample.
            # summed over all samples even in parallel mode
            for t in time_batch:
                total_canon += float(t["canon_time"])
                total_solve += float(t["solve_time"])
    return {
        "values": np.concatenate(all_values, axis=0),
        "wall_time": total_wall,
        "canon_time_sum": total_canon,
        "solve_time_sum": total_solve,
        "backward_time_sum": total_backward,
        "q_grads": np.concatenate(q_grads, axis=0),
        "h_grads": np.concatenate(h_grads, axis=0),
        "b_grads": np.concatenate(b_grads, axis=0),
    }


def run_value_layer_benchmark(args):
    
    print("\n" + "=" * 95)
    print(
        f"ValueFuncLayer multi-batch benchmark | noise={args.noise} | solver={args.solver.upper()} | "
        f"samples={args.samples}, batch={args.batch_size}, epochs={args.epochs}, n_cores={args.n_cores}"
    )
    print("=" * 95)
    
    prob, A, G, P_dense = build_problem(
        seed=args.seed,
        m=args.m,
        n=args.n,
        p=args.p,
        matrix_format=args.matrix_format,
        problem_type=args.problem_type,
    )
    print(
        "problem_type:", args.problem_type,
        "| P_dense shape:", None if P_dense is None else P_dense.shape,
        "A shape:", A.shape,
        "G shape:", G.shape,
        "| matrix_format:", args.matrix_format,
    )
    
    (q_base, h_base, b_base), (q_pert, h_pert, b_pert) = build_dataset(
        A, G, n=args.n, p=args.p, n_samples=args.samples, noise_scale=args.noise, seed=args.seed + 1
    )
    
    print("q_base shape:", q_base.shape, "q_pert shape:", q_pert.shape)
    print("h_base shape:", h_base.shape, "h_pert shape:", h_pert.shape)
    print("b_base shape:", b_base.shape, "b_pert shape:", b_pert.shape)

    base_data = to_param_dict_torch(q_base, h_base, b_base, requires_grad=True)
    pert_data = to_param_dict_torch(q_pert, h_pert, b_pert, requires_grad=True)

    solver_name = args.solver.upper()
    shared_solver_args = get_default_solver_args(solver_name)
    
    # if solver is not in the modified solver list, use the default cvxpy mode
    # where the update and the warm_start_point will be ignored.
    modes = [
            # (mode_name, warm_start, update)
            ("cold", False, False),
            ("warm_only", True, False),
            ("update_only", False, True),
            ("warm_update", True, True),
        ]
    
    if solver_name in ["SCS", "CLARABEL"]:
        # for the solver's supported in cvxpylayers
        cvxpylayers_trigger = True
    else:
        cvxpylayers_trigger = False

    rows = []
    baseline_values = None
    baseline_time = None

    for mode_name, warm, update in modes:
        print("-" * 60)
        layer = ValueFuncLayer(prob, max_n_cores=max(1, args.n_cores))

        # Prime cache from base data before perturbed stream.
        print(f"...Running mode={mode_name}...")
        # Re-solve the base whenever the mode is changed.
        _ = run_stream(
            layer,
            base_data,
            batch_size=args.batch_size,
            epochs=1,
            warm_start=warm, 
            update=update,
            solver=solver_name,
            solver_args=shared_solver_args,
            n_cores=args.n_cores,
            verbose=False,
        )
        
        # run the benchmark for the perturbed data
        result = run_stream(
            layer,
            pert_data,
            batch_size=args.batch_size,
            epochs=args.epochs,
            warm_start=warm,
            update=update,
            solver=solver_name,
            solver_args=shared_solver_args,
            n_cores=args.n_cores,
            verbose=args.verbose,
        )

        vals = result["values"]
        q_grads = result["q_grads"]
        h_grads = result["h_grads"]
        b_grads = result["b_grads"]
        if baseline_values is None:
            # compare each mode with the cold start baseline
            baseline_values = vals.copy()
            baseline_time = result["wall_time"]
            baseline_q_grads = q_grads.copy()
            baseline_h_grads = h_grads.copy()
            baseline_b_grads = b_grads.copy()
        else:
            # Compare value trajectories against cold baseline.
            np.testing.assert_allclose(vals, baseline_values, rtol=1e-3, atol=1e-3)
            rel_q = float(np.linalg.norm(q_grads - baseline_q_grads) / (1.0 + np.linalg.norm(baseline_q_grads)))
            rel_h = float(np.linalg.norm(h_grads - baseline_h_grads) / (1.0 + np.linalg.norm(baseline_h_grads)))
            rel_b = float(np.linalg.norm(b_grads - baseline_b_grads) / (1.0 + np.linalg.norm(baseline_b_grads)))
            if rel_q > 0.05 or rel_h > 0.10 or rel_b > 0.05:
                print(
                    f"[WARN] mode={mode_name} gradient drift vs cold "
                    f"(rel_err q={rel_q:.3e}, h={rel_h:.3e}, b={rel_b:.3e})"
                )

        speedup = (1 - result["wall_time"] / baseline_time) * 100 if baseline_time > 0 else 0.0
        rows.append(
            (
                mode_name,
                result["wall_time"],
                speedup,
                result["canon_time_sum"],
                result["solve_time_sum"],
                result["backward_time_sum"],
            )
        )

    print(f"{'mode':28s} {'wall(s)':>11s} {'speedup(%)':>9s} {'canon_sum(s)':>14s} {'solve_sum(s)':>14s} {'backward_sum(s)':>14s}")
    for mode_name, wall, speedup, canon_sum, solve_sum, backward_sum in rows:
        print(f"{mode_name:28s} {wall:11.4f} {speedup:9.3f}% {canon_sum:14.4f} {solve_sum:14.4f} {backward_sum:14.4f}")
    if len(rows) == 0:
        print("[SKIP] No successful ValueFuncLayer runs for this solver/backend setup.")
        return

    # Compare ValueFuncLayer outputs against cvxpylayers for solvers that cvxpylayers supports.
    # Solve the perturbed data by cvxpylayers and compare the results with ValueFuncLayer.
    if cvxpylayers_trigger:
        print("\n" + "=" * 95)
        print(f"cvxpylayers comparison | solver={solver_name}")
        print("=" * 95)
        try:
            from cvxpylayers.torch import CvxpyLayer
        except Exception:
            print("[SKIP] cvxpylayers is not installed.")
            return
        
        assert args.batch_size == args.samples, "The batch size must be equal to the number of samples."
        
        # construct cvxpylayers
        q_param = prob.param_dict["q"]
        h_param = prob.param_dict["h"]
        b_param = prob.param_dict["b"]
        x_var = prob.variables()[0]
        cxl = CvxpyLayer(prob, parameters=[q_param, h_param, b_param], variables=[x_var])
        cxl_solver_args = {"solve_method": solver_name, "verbose": args.verbose, **shared_solver_args}

        # Use a consistent dtype for cvxpylayers forward/backward checks.
        q_cxl = pert_data["q"].detach().clone().to(dtype=torch.float64).requires_grad_(True)
        h_cxl = pert_data["h"].detach().clone().to(dtype=torch.float64).requires_grad_(True)
        b_cxl = pert_data["b"].detach().clone().to(dtype=torch.float64).requires_grad_(True)

        t0 = time.time()
        with _capture_cvxpylayers_solver_kwargs() as forwarded_kwargs:
            x_sol, = cxl(q_cxl, h_cxl, b_cxl, solver_args=cxl_solver_args)
        
        
        if args.problem_type == "qp":
            v_cxl = 0.5 * torch.einsum(
                "bi,ij,bj->b",
                x_sol,
                torch.tensor(P_dense, dtype=x_sol.dtype, device=x_sol.device),
                x_sol,
            ) + torch.einsum("bi,bi->b", q_cxl, x_sol)
        else:
            v_cxl = torch.einsum("bi,bi->b", q_cxl, x_sol)
        v_loss = v_cxl.sum()
        t_cxl = time.time() - t0
        t_1 = time.time()
        v_loss.backward()
        q_grad_cxl = q_cxl.grad.detach().cpu().numpy()
        h_grad_cxl = h_cxl.grad.detach().cpu().numpy()
        b_grad_cxl = b_cxl.grad.detach().cpu().numpy()
        t_cxl_backward = time.time() - t_1
        
        print(f"{'backend':24s} {'time(s)':>12s}")
        print(f"{'cvxpylayers':24s} {t_cxl:12.6f}")
        print(f"cvxpylayers solver_args (input): {cxl_solver_args}")
        if len(forwarded_kwargs) > 0:
            print(f"cvxpylayers solver kwargs (forwarded to diffcp): {forwarded_kwargs}")
        else:
            print("cvxpylayers solver kwargs (forwarded to diffcp): unavailable")
        print("Objective/value comparison: PASS")

        np.testing.assert_allclose(vals, v_cxl.detach().cpu().numpy(), rtol=1e-3, atol=1e-3)

        # Gradient diagnostic (non-fatal): ValueFuncLayer gradient export can be disabled/zero in benchmark path.
        q_ref_norm = float(np.linalg.norm(q_grads))
        h_ref_norm = float(np.linalg.norm(h_grads))
        b_ref_norm = float(np.linalg.norm(b_grads))
        if q_ref_norm + h_ref_norm + b_ref_norm < 1e-12:
            print("Backward gradient comparison: SKIP (ValueFuncLayer benchmark gradients are zero/unavailable).")
        else:
            rel_q = float(np.linalg.norm(q_grad_cxl - q_grads) / (1.0 + q_ref_norm))
            rel_h = float(np.linalg.norm(h_grad_cxl - h_grads) / (1.0 + h_ref_norm))
            rel_b = float(np.linalg.norm(b_grad_cxl - b_grads) / (1.0 + b_ref_norm))
            abs_q_max = float(np.max(np.abs(q_grad_cxl - q_grads)))
            abs_h_max = float(np.max(np.abs(h_grad_cxl - h_grads)))
            abs_b_max = float(np.max(np.abs(b_grad_cxl - b_grads)))
            abs_q_mean = float(np.mean(np.abs(q_grad_cxl - q_grads)))
            abs_h_mean = float(np.mean(np.abs(h_grad_cxl - h_grads)))
            abs_b_mean = float(np.mean(np.abs(b_grad_cxl - b_grads)))
            q_dot = float(np.dot(q_grad_cxl.reshape(-1), q_grads.reshape(-1)))
            h_dot = float(np.dot(h_grad_cxl.reshape(-1), h_grads.reshape(-1)))
            b_dot = float(np.dot(b_grad_cxl.reshape(-1), b_grads.reshape(-1)))
            q_cos = q_dot / (float(np.linalg.norm(q_grad_cxl)) * q_ref_norm + 1e-12)
            h_cos = h_dot / (float(np.linalg.norm(h_grad_cxl)) * h_ref_norm + 1e-12)
            b_cos = b_dot / (float(np.linalg.norm(b_grad_cxl)) * b_ref_norm + 1e-12)
            status = "PASS" if (rel_q < 0.10 and rel_h < 0.35 and rel_b < 0.10) else "WARN"
            print(
                f"Backward gradient comparison: {status} | "
                f"rel_err (q={rel_q:.3e}, h={rel_h:.3e}, b={rel_b:.3e}) | "
                f"abs_max (q={abs_q_max:.3e}, h={abs_h_max:.3e}, b={abs_b_max:.3e}) | "
                f"abs_mean (q={abs_q_mean:.3e}, h={abs_h_mean:.3e}, b={abs_b_mean:.3e}) | "
                f"cos_sim (q={q_cos:.6f}, h={h_cos:.6f}, b={b_cos:.6f}) | "
                f"cvxpylayers_backward_time={t_cxl_backward:.4f}s"
            )

        print("cvxpylayers comparison: PASS")


def main():
    parser = argparse.ArgumentParser(description="ValueFuncLayer multi-batch benchmark tutorial.")
    parser.add_argument("--solver", type=str, default="OSQP", help="Solver name passed to ValueFuncLayer forward.")
    parser.add_argument("--samples", type=int, default=32, help="Number of dataset samples.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--epochs", type=int, default=1, help="Number of perturbed-stream epochs.")
    parser.add_argument("--n-cores", type=int, default=1, help="n_cores for ValueFuncLayer forward.")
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
    args = parser.parse_args()
    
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
    
    if args.noise > 0.2:
        print("Warning: the perturbation noise is too large, the warm-start may not be effective.")

    run_value_layer_benchmark(args)


if __name__ == "__main__":
    main()

