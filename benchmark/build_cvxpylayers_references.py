"""Build reusable cvxpylayers references for fixed benchmark test cases."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.benchmark_common import (
    ResourceUsageSampler,
    add_common_benchmark_args,
    apply_problem_size,
    capture_cvxpylayers_solver_kwargs,
    objective_loss_batch_from_solution,
    prepare_benchmark_inputs,
)
from lapso.utils import get_default_solver_args


REFERENCE_SOLVERS = ("SCS", "CLARABEL")


def _short_data_mode(data_mode: str) -> str:
    return "well" if data_mode == "well_conditioned" else str(data_mode)


def reference_stem(args, solver_name: str) -> str:
    return "_".join(
        [
            "ref",
            args.problem_type.lower(),
            args.matrix_format,
            _short_data_mode(args.data_mode),
            args.size,
            solver_name.lower(),
        ]
    )


def _to_serializable(value):
    if isinstance(value, dict):
        return {str(k): _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _run_reference(prepared: dict, args, solver_name: str) -> dict | None:
    try:
        from cvxpylayers.torch import CvxpyLayer
    except Exception:
        print("[SKIP] cvxpylayers is not installed.")
        return None

    prob = prepared["prob"]
    pert_data = prepared["pert_data"]
    q_param = prob.param_dict["q"]
    h_param = prob.param_dict["h"]
    b_param = prob.param_dict["b"]
    x_var = prob.variables()[0]
    cxl = CvxpyLayer(prob, parameters=[q_param, h_param, b_param], variables=[x_var])

    solver_args = {
        "solve_method": solver_name,
        "verbose": args.verbose,
        "n_jobs_forward": max(1, args.n_cores),
        "n_jobs_backward": max(1, args.n_cores),
        **get_default_solver_args(solver_name),
    }

    q_cxl = pert_data["q"].detach().clone().to(dtype=torch.float64).requires_grad_(True)
    h_cxl = pert_data["h"].detach().clone().to(dtype=torch.float64).requires_grad_(True)
    b_cxl = pert_data["b"].detach().clone().to(dtype=torch.float64).requires_grad_(True)

    with ResourceUsageSampler() as resource_sampler:
        t0 = time.time()
        with capture_cvxpylayers_solver_kwargs() as forwarded_kwargs:
            x_sol, = cxl(q_cxl, h_cxl, b_cxl, solver_args=solver_args)
        loss_batch = objective_loss_batch_from_solution(
            x_sol,
            q_cxl,
            args.problem_type,
            prepared["P_matrix"],
        )
        loss = loss_batch.mean()
        forward_time = time.time() - t0

        t1 = time.time()
        loss.backward()
        backward_time = time.time() - t1

    resource_stats = resource_sampler.summary()
    return {
        "loss": np.array(loss_batch.detach().cpu().numpy(), copy=True),
        "solution": np.array(x_sol.detach().cpu().numpy(), copy=True),
        "q_grad": np.array(q_cxl.grad.detach().cpu().numpy(), copy=True),
        "h_grad": np.array(h_cxl.grad.detach().cpu().numpy(), copy=True),
        "b_grad": np.array(b_cxl.grad.detach().cpu().numpy(), copy=True),
        "forward_time": np.array([forward_time], dtype=float),
        "backward_time": np.array([backward_time], dtype=float),
        "solver_args_input": np.array(
            [json.dumps(_to_serializable(solver_args), sort_keys=True)]
        ),
        "solver_args_forwarded": np.array(
            [json.dumps(_to_serializable(forwarded_kwargs), sort_keys=True)]
        ),
        **{key: np.array([value], dtype=float) for key, value in resource_stats.items()},
    }


def _metadata_arrays(args, solver_name: str) -> dict:
    return {
        "reference_solver": np.array([solver_name]),
        "data_split": np.array(["perturbed"]),
        "problem_type": np.array([args.problem_type]),
        "matrix_format": np.array([args.matrix_format]),
        "data_mode": np.array([args.data_mode]),
        "size": np.array([args.size]),
        "samples": np.array([args.samples], dtype=int),
        "noise": np.array([args.noise], dtype=float),
        "seed": np.array([args.seed], dtype=int),
        "n_cores": np.array([args.n_cores], dtype=int),
    }


def build_references(args) -> None:
    solver_name = args.solver.upper()
    if solver_name not in REFERENCE_SOLVERS:
        valid = ", ".join(REFERENCE_SOLVERS)
        raise ValueError(f"Invalid cvxpylayers reference solver: {solver_name}. Use one of: {valid}.")

    prepared = prepare_benchmark_inputs(args)
    output_dir = pathlib.Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 95)
    print(
        "cvxpylayers reference "
        f"| solver={solver_name} | problem={args.problem_type} "
        f"| matrix={args.matrix_format} | data={args.data_mode} | size={args.size}"
    )
    print("=" * 95)

    result = _run_reference(prepared, args, solver_name)
    if result is None:
        return

    result.update(_metadata_arrays(args, solver_name))
    forward_time = float(result["forward_time"][0])
    backward_time = float(result["backward_time"][0])
    print(f"Reference timing | forward={forward_time:.6f}s backward={backward_time:.6f}s")
    print(
        "Reference resources "
        f"| mean_cores={float(result['effective_cores_mean'][0]):.3f} "
        f"peak_cores={float(result['effective_cores_peak'][0]):.3f} "
        f"sys_mem={float(result['system_memory_peak_mb'][0]):.1f} MB "
        f"sys_delta={float(result['system_memory_peak_delta_mb'][0]):.1f} MB"
    )

    if not args.save_results:
        return

    result_path = output_dir / f"{reference_stem(args, solver_name)}.npz"
    np.savez_compressed(result_path, **result)
    print(f"Saved {result_path}")


def make_cvxpylayers_reference_parser():
    parser = argparse.ArgumentParser(description="Build cvxpylayers reference files.")
    add_common_benchmark_args(
        parser,
        "cvxpylayers/diffcp solver used for reference generation: SCS or CLARABEL.",
    )
    parser.set_defaults(solver="SCS", results_dir="benchmark/results/references")
    return parser


def main():
    parser = make_cvxpylayers_reference_parser()
    args = parser.parse_args()
    args.solver = args.solver.upper()
    apply_problem_size(args)
    build_references(args)


if __name__ == "__main__":
    main()
