"""
Evaluate CVXPYLayers performance for a single problem and solver settings
"""


import argparse
import pathlib
from utils_cli import add_cvxpylayers_parser
from utils_data import apply_problem_size, prepare_benchmark_inputs
from pprint import pprint
from cvxpylayers.torch import CvxpyLayer
from lao.utils import get_default_solver_args
import torch
from utils_runtime import ResourceUsageSampler, objective_loss_batch_from_solution
import time
import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_cvxpylayers_parser(parser)
    args = parser.parse_args()
    pprint(vars(args))
    
    apply_problem_size(args)
    
    if args.solver.upper() not in ["SCS", "CLARABEL"]:
        raise ValueError(f"Invalid cvxpylayers reference solver: {args.solver.upper()}. \
            Use one of: {['SCS', 'CLARABEL']}.")
    
    data = prepare_benchmark_inputs(args)
    output_dir = pathlib.Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Construct the cvxpylayers problem
    # Because cvxpylayers does not support warm start or update
    # We directly solve the perturbed problem
    prob = data["prob"]
    pert_data = data["pert_data"]
    q_param = prob.param_dict["q"]
    h_param = prob.param_dict["h"]
    b_param = prob.param_dict["b"]
    x_var = prob.variables()[0]
    
    q_cxl = pert_data["q"].detach().clone().to(
        dtype=torch.float64).requires_grad_(True)
    h_cxl = pert_data["h"].detach().clone().to(
        dtype=torch.float64).requires_grad_(True)
    b_cxl = pert_data["b"].detach().clone().to(
        dtype=torch.float64).requires_grad_(True)
    
    # Solver arguments in cvxpylayers format
    solver_args = {
        "solve_method": args.solver.upper(),
        "verbose": args.verbose,
        # "n_jobs_forward": max(1, args.n_cores),
        # "n_jobs_backward": max(1, args.n_cores),
        **get_default_solver_args(args.solver.upper()),
    }
    
    with ResourceUsageSampler() as resource_sampler:
        
        cxl = CvxpyLayer(prob, parameters=[q_param, h_param, b_param], 
                    variables=[x_var])
        
        t0 = time.time()
        # the wrapper checks the internal solver arguments
        x_sol, = cxl(q_cxl, h_cxl, b_cxl, solver_args=solver_args)
        loss_batch = objective_loss_batch_from_solution(
            solution = x_sol, q_batch = q_cxl,
            problem_type = args.problem_type, P_matrix = data["P_matrix"],
        )
        loss = loss_batch.mean()
        forward_time = time.time() - t0

        t1 = time.time()
        loss.backward()
        backward_time = time.time() - t1
    
    # Summarize the cpu and memory usage
    resource_stats = resource_sampler.summary()
    
    summary = {
        "args": vars(args),
        "solver_args_input": solver_args,
        "loss": np.array(loss_batch.detach().cpu().numpy(), copy=True),
        "solution": np.array(x_sol.detach().cpu().numpy(), copy=True),
        "q_grad": np.array(q_cxl.grad.detach().cpu().numpy(), copy=True),
        "h_grad": np.array(h_cxl.grad.detach().cpu().numpy(), copy=True),
        "b_grad": np.array(b_cxl.grad.detach().cpu().numpy(), copy=True),
        "forward_time": np.array([forward_time], dtype=float),
        "backward_time": np.array([backward_time], dtype=float),
        **{key: np.array([value], dtype=float) for key, value in resource_stats.items()},
    }
    
    print(f"Reference timing | forward={forward_time:.6f}s backward={backward_time:.6f}s")
    print(
        "Reference resources "
        f"| mean_cores={float(summary['effective_cores_mean'][0]):.3f} "
        f"peak_memory_delta={float(summary['system_memory_peak_delta_mb'][0]):.1f} MB"
    )
    
    if args.save_results:
        result_path = output_dir / f"{args.solver.upper()}_{args.problem_type}_{args.matrix_format}_{args.data_mode}_{args.size}.npz"
        np.savez_compressed(result_path, **summary)
        print(f"Saved {result_path}")