"""
Benchmark tutorial for lapso.diffapqp.layer.Layer.

This mirrors valuefunc_benchmark.py, but differentiates through the solution map
x*(theta) instead of the value function V(theta).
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

from lapso.diffapqp.layer import Layer
from lapso.utils import get_default_solver_args
from tutorial.benchmark_common import (
    ParamSampleDataset,
    add_common_benchmark_args,
    apply_problem_size,
    build_dataset,
    build_problem,
    max_abs_error,
    print_sample_timing,
    relative_error,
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
    reduced_kkt,
    adjoint_mode,
    verbose=False,
):
    dataset = ParamSampleDataset(param_dict)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_solutions = []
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
        batch_param = {
            "q": q_batch.detach().clone().requires_grad_(param_dict["q"].requires_grad),
            "h": h_batch.detach().clone().requires_grad_(param_dict["h"].requires_grad),
            "b": b_batch.detach().clone().requires_grad_(param_dict["b"].requires_grad),
        }

        t_forward = time.time()
        with torch.enable_grad():
            primal_dict, _, _, _, time_batch = layer(
                param_dict=batch_param,
                idx_list=batch_sample_idx,
                warm_start=warm_start,
                update=update,
                solver=solver,
                solver_args=solver_args,
                reduced_kkt=reduced_kkt,
                mode=adjoint_mode,
                verbose=verbose,
            )
        total_forward_time += time.time() - t_forward
        total_canon_time += time_batch["canon_time"]
        total_solve_time += time_batch["solve_time"]
        print_sample_timing(time_batch)

        x_batch = next(iter(primal_dict.values()))
        loss = x_batch.sum()

        t1 = time.time()
        loss.backward()
        total_backward_time += time.time() - t1

        all_solutions.append(x_batch.detach().cpu().numpy())
        q_grads.append(batch_param["q"].grad.detach().cpu().numpy())
        h_grads.append(batch_param["h"].grad.detach().cpu().numpy())
        b_grads.append(batch_param["b"].grad.detach().cpu().numpy())

    return {
        "solutions": np.concatenate(all_solutions, axis=0),
        "wall_time": time.time() - stream_start,
        "canon_time": total_canon_time,
        "solve_time": total_solve_time,
        "forward_time": total_forward_time,
        "backward_time": total_backward_time,
        "q_grads": np.concatenate(q_grads, axis=0),
        "h_grads": np.concatenate(h_grads, axis=0),
        "b_grads": np.concatenate(b_grads, axis=0),
    }


def run_layer_benchmark(args):
    print("\n" + "=" * 95)
    print(
        f"Layer solution-map multi-batch benchmark | noise={args.noise} | solver={args.solver.upper()} | "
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
    adjoint_mode = None if args.adjoint_mode == "auto" else args.adjoint_mode
    print(
        "adjoint:",
        "reduced_kkt=", args.reduced_kkt,
        "| mode=", "auto" if adjoint_mode is None else adjoint_mode,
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
    modes = [
        ("cold", False, False),
        ("warm_only", True, False),
        ("update_only", False, True),
        ("warm_update", True, True),
    ]

    rows = []
    baseline_solution = None
    baseline_forward_time = None
    baseline_q_grads = None
    baseline_h_grads = None
    baseline_b_grads = None
    best_result = None

    for mode_name, warm, update in modes:
        print("-" * 60)
        layer = Layer(prob, max_n_cores=max(1, args.n_cores))
        print(f"...Running mode={mode_name}...")
        print("> Running base data...")
        _ = run_stream(
            layer,
            base_data,
            batch_size=args.batch_size,
            warm_start=warm,
            update=update,
            solver=solver_name,
            solver_args=shared_solver_args,
            reduced_kkt=args.reduced_kkt,
            adjoint_mode=adjoint_mode,
            verbose=False,
        )

        print("> Running perturbed data...")
        result = run_stream(
            layer,
            pert_data,
            batch_size=args.batch_size,
            warm_start=warm,
            update=update,
            solver=solver_name,
            solver_args=shared_solver_args,
            reduced_kkt=args.reduced_kkt,
            adjoint_mode=adjoint_mode,
            verbose=args.verbose,
        )

        if baseline_solution is None:
            baseline_solution = result["solutions"].copy()
            baseline_forward_time = result["forward_time"]
            baseline_q_grads = result["q_grads"].copy()
            baseline_h_grads = result["h_grads"].copy()
            baseline_b_grads = result["b_grads"].copy()
            best_result = result
        else:
            rel_x = relative_error(result["solutions"], baseline_solution)
            abs_x = max_abs_error(result["solutions"], baseline_solution)
            if rel_x > 1e-2 or abs_x > 1e-2:
                print(
                    f"[WARN] mode={mode_name} solution drift vs cold "
                    f"(rel_err x={rel_x:.3e}, abs_max x={abs_x:.3e})"
                )
            rel_q = relative_error(result["q_grads"], baseline_q_grads)
            rel_h = relative_error(result["h_grads"], baseline_h_grads)
            rel_b = relative_error(result["b_grads"], baseline_b_grads)
            if rel_q > 0.15 or rel_h > 0.35 or rel_b > 0.15:
                print(
                    f"[WARN] mode={mode_name} solution-gradient drift vs cold "
                    f"(rel_err q={rel_q:.3e}, h={rel_h:.3e}, b={rel_b:.3e})"
                )
            if result["wall_time"] < best_result["wall_time"]:
                best_result = result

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

    if solver_name in ["SCS", "CLARABEL"] and args.batch_size == args.samples and best_result is not None:
        def make_solution_target_and_loss(x_sol, q_cxl, h_cxl, b_cxl):
            return x_sol, x_sol.sum()

        run_cvxpylayers_comparison(
            title=f"cvxpylayers solution-map comparison | solver={solver_name}",
            prob=prob,
            pert_data=pert_data,
            solver_name=solver_name,
            shared_solver_args=shared_solver_args,
            verbose=args.verbose,
            make_target_and_loss=make_solution_target_and_loss,
            reference_target=best_result["solutions"],
            reference_grads={
                "q": best_result["q_grads"],
                "h": best_result["h_grads"],
                "b": best_result["b_grads"],
            },
            target_name="x",
        )


def main():
    parser = argparse.ArgumentParser(description="Layer solution-map multi-batch benchmark tutorial.")
    add_common_benchmark_args(parser, "Solver name passed to Layer forward.")
    parser.add_argument(
        "--reduced-kkt",
        action="store_true",
        help="Use the reduced active-set KKT system for the Layer adjoint solve.",
        default=False,
    )
    parser.add_argument(
        "--adjoint-mode",
        type=str,
        default="auto",
        choices=["auto", "lsqr", "spsolve", "minres"],
        help="Linear solver for the Layer adjoint system. 'auto' uses Layer defaults.",
    )
    args = parser.parse_args()

    apply_problem_size(args)

    if args.noise > 0.2:
        print("Warning: the perturbation noise is large, so warm-start may be less effective.")

    run_layer_benchmark(args)


if __name__ == "__main__":
    main()
