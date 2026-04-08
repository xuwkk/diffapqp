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
import pathlib
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lapso.diffapqp.value_layer import ValueFuncLayer
from lapso.utils import get_default_solver_args
from tutorial.benchmark_common import (
    ParamSampleDataset,
    add_common_benchmark_args,
    apply_problem_size,
    build_dataset,
    build_problem,
    print_sample_timing,
    run_cvxpylayers_comparison,
    to_param_dict_torch,
)


def run_stream(
    layer,
    param_dict,
    batch_size,
    warm_start,
    update,
    solver,
    solver_args,
    verbose=False,
):
    dataset = ParamSampleDataset(param_dict)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_values = []
    q_grads = []
    h_grads = []
    b_grads = []
    
    stream_start = time.time()
    total_canon_time = 0.0
    total_solve_time = 0.0
    total_backward_time = 0.0
    total_forward_time = 0.0
    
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
                verbose=verbose,
            )
        total_forward_time += time.time() - t0
        total_canon_time += time_batch["canon_time"]
        total_solve_time += time_batch["solve_time"]

        print_sample_timing(time_batch)
        # backward pass
        loss = value_batch.sum()
        
        t1 = time.time()
        loss.backward()
        
        q_grads.append(batch_param["q"].grad.detach().cpu().numpy())
        h_grads.append(batch_param["h"].grad.detach().cpu().numpy())
        b_grads.append(batch_param["b"].grad.detach().cpu().numpy())
        total_backward_time += time.time() - t1
        
        all_values.append(value_batch.detach().cpu().numpy())
        
    total_wall = time.time() - stream_start

    return {
        "values": np.concatenate(all_values, axis=0),
        "wall_time": total_wall,
        "canon_time": total_canon_time,
        "solve_time": total_solve_time,
        "forward_time": total_forward_time,
        "backward_time": total_backward_time,
        "q_grads": np.concatenate(q_grads, axis=0),
        "h_grads": np.concatenate(h_grads, axis=0),
        "b_grads": np.concatenate(b_grads, axis=0),
    }


def run_value_layer_benchmark(args):
    
    print("\n" + "=" * 95)
    print(
        f"ValueFuncLayer multi-batch benchmark | noise={args.noise} | solver={args.solver.upper()} | "
        f"samples={args.samples}, batch={args.batch_size}, n_cores={args.n_cores}"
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

    for mode_name, warm, update in modes:
        print("-" * 60)
        layer = ValueFuncLayer(prob, max_n_cores=max(1, args.n_cores))

        # Prime cache from base data before perturbed stream.
        print(f"...Running mode={mode_name}...")
        # Re-solve the base whenever the mode is changed.
        print("> Running base data...")
        _ = run_stream(
            layer,
            base_data,
            batch_size=args.batch_size,
            warm_start=warm, 
            update=update,
            solver=solver_name,
            solver_args=shared_solver_args,
            verbose=False,
        )
        
        # run the benchmark for the perturbed data
        print("> Running perturbed data...")
        result = run_stream(
            layer,
            pert_data,
            batch_size=args.batch_size,
            warm_start=warm,
            update=update,
            solver=solver_name,
            solver_args=shared_solver_args,
            verbose=args.verbose,
        )

        vals = result["values"]
        q_grads = result["q_grads"]
        h_grads = result["h_grads"]
        b_grads = result["b_grads"]
        if baseline_values is None:
            # compare each mode with the cold start baseline
            baseline_values = vals.copy()
            baseline_forward_time = result["forward_time"]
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

        speedup = (1 - result["forward_time"] / baseline_forward_time) * 100 if baseline_forward_time > 0 else 0.0
        rows.append(
            (
                mode_name,
                result["wall_time"],
                speedup,
                result["forward_time"],
                result["canon_time"],
                result["solve_time"],
                result["backward_time"],
            )
        )

    print(f"{'mode':28s} {'wall(s)':>11s} {'speedup(%)':>9s} {'forward_time(s)':>14s} {'canon_time(s)':>14s} {'solve_time(s)':>14s} {'backward_time(s)':>14s}")
    for mode_name, wall, speedup, forward_time, canon_time, solve_time, backward_time in rows:
        print(f"{mode_name:28s} {wall:11.4f} {speedup:9.3f}% {forward_time:14.4f} {canon_time:14.4f} {solve_time:14.4f} {backward_time:14.4f}")
    if len(rows) == 0:
        print("[SKIP] No successful ValueFuncLayer runs for this solver/backend setup.")
        return

    # Compare ValueFuncLayer outputs against cvxpylayers for solvers that cvxpylayers supports.
    # Solve the perturbed data by cvxpylayers and compare the results with ValueFuncLayer.
    if cvxpylayers_trigger:
        assert args.batch_size == args.samples, "The batch size must be equal to the number of samples."

        def make_value_target_and_loss(x_sol, q_cxl, h_cxl, b_cxl):
            if args.problem_type == "qp":
                target = 0.5 * torch.einsum(
                    "bi,ij,bj->b",
                    x_sol,
                    torch.tensor(P_dense, dtype=x_sol.dtype, device=x_sol.device),
                    x_sol,
                ) + torch.einsum("bi,bi->b", q_cxl, x_sol)
            else:
                target = torch.einsum("bi,bi->b", q_cxl, x_sol)
            return target, target.sum()

        run_cvxpylayers_comparison(
            title=f"cvxpylayers comparison | solver={solver_name}",
            prob=prob,
            pert_data=pert_data,
            solver_name=solver_name,
            shared_solver_args=shared_solver_args,
            verbose=args.verbose,
            make_target_and_loss=make_value_target_and_loss,
            reference_target=vals,
            reference_grads={"q": q_grads, "h": h_grads, "b": b_grads},
            target_name="value",
        )


def main():
    parser = argparse.ArgumentParser(description="ValueFuncLayer multi-batch benchmark tutorial.")
    add_common_benchmark_args(parser, "Solver name passed to ValueFuncLayer forward.")
    args = parser.parse_args()
    
    apply_problem_size(args)
    
    if args.noise > 0.2:
        print("Warning: the perturbation noise is too large, the warm-start may not be effective.")

    run_value_layer_benchmark(args)


if __name__ == "__main__":
    main()
