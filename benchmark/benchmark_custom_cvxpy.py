"""
Compare the default CVXPY warm-start/update checks with custom CVXPY warm-start/update checks.

The problem is running in serial.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from copy import deepcopy
import tqdm

import cvxpy as cp
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lao.utils import get_default_solver_args
from utils_cli import add_custom_cvxpy_parser
from utils_data import apply_problem_size, prepare_benchmark_inputs

# solvers that support custom warm-start and update
CUSTOM_CVXPY_SOLVERS = {"osqp", "scs", "qpalm", "proxqp"}

def assign_parameters(prob, q, h, b):
    prob.param_dict["q"].value = q if q.ndim == 1 else q.flatten()
    prob.param_dict["h"].value = h if h.ndim == 1 else h.flatten()
    prob.param_dict["b"].value = b if b.ndim == 1 else b.flatten()

def get_gurobi_iteration_count(model):
    simplex_iter = getattr(model, "IterCount", 0)
    barrier_iter = getattr(model, "BarIterCount", 0)
    return simplex_iter + barrier_iter

def extract_obj_iter(soln, solver):
    # soln is the internal solver solution object
    if solver == getattr(cp, "OSQP", None):
        return float(soln.info.obj_val), soln.info.iter
    elif solver == getattr(cp, "SCS", None):
        return float(soln["info"]["pobj"]), soln["info"]["iter"]
    elif solver == getattr(cp, "QPALM", None):
        return float(soln.info.objective), soln.info.iter
    elif solver == getattr(cp, "GUROBI", None):
        model = soln["model"]
        return float(model.ObjVal), get_gurobi_iteration_count(model)
    elif solver == getattr(cp, "CLARABEL", None):
        return float(soln.obj_val), soln.iterations
    elif solver == getattr(cp, "PROXQP", None):
        return float(soln.info.objValue), soln.info.iter
    else:
        raise ValueError(f"Unsupported solver: {solver}")

def solve_problem_original(prob, solver, solver_opts, warm_start, verbose=False):
    """solve using default cvxpy interface"""
    external_start = time.time()
    canonical_start = time.time()
    data, chain, _ = prob.get_problem_data(solver=solver)
    canonical_time = time.time() - canonical_start
    
    soln = chain.solve_via_data(
        problem=prob,
        data=data,
        warm_start=warm_start,
        verbose=verbose,
        solver_opts=solver_opts,
    )
    
    wall_time = time.time() - external_start
    obj_val, iter_count = extract_obj_iter(soln, solver)
    
    return obj_val, soln, iter_count, wall_time, canonical_time

def solve_problem_custom(
    prob,
    solver,
    solver_opts,
    warm_start,
    update,
    warm_start_solution_dict=None,
    verbose=False,
):
    """
    Solve the problem with the custom CVXPY fork.
    """
    
    external_start = time.time()
    data, chain, _ = prob.get_problem_data(solver=solver)
    canonical_time = time.time() - external_start
    
    # Custom CVXPY uses the data["warm_start"] and data["update"] to control the behavior.
    # which overrides the warm_start argument passed to solve_via_data.
    # otherwise, it is ignored by the custom cvxpy interface
    data["warm_start"] = warm_start
    data["update"] = update
    
    if warm_start_solution_dict is not None:
        data["warm_start_solution_dict"] = warm_start_solution_dict
    
    soln = chain.solve_via_data(
        problem=prob,
        data=data,
        # for solvers that support custom warm-start and update, the warm_start argument is ignored
        # otherwise, it is used to trigger the default cvxpy warm-start
        warm_start=warm_start, 
        verbose=verbose,
        solver_opts=solver_opts,
    )
    
    wall_time = time.time() - external_start
    
    obj_val, iter_count = extract_obj_iter(soln, solver)
    return obj_val, soln, iter_count, wall_time, canonical_time

def print_mode_result(obj_record, iter_record, wall_time_record, canonical_time_record, key):
    print(f"Solver: {obj_record['solver']}")
    if len(obj_record[key]) == 0:
        print(f"{key}: skipped")
        return
    print(f"Objective value: {np.mean(obj_record[key])}, {np.std(obj_record[key])}")
    print(f"Iteration count: {np.mean(iter_record[key]):.2f}, {np.std(iter_record[key]):.2f}")
    print(f"Wall time: {np.mean(wall_time_record[key]):.2f}, {np.std(wall_time_record[key]):.2f}")
    print(f"Canonical time: {np.mean(canonical_time_record[key]):.2f}, {np.std(canonical_time_record[key]):.2f}")


def save_metric_records(
    args,
    obj_record,
    iter_record,
    wall_time_record,
    canonical_time_record,
):
    metrics = {
        "metadata": {
            "solver": args.solver,
            "samples": args.samples,
            "size": args.size,
            "noise": args.noise,
            "seed": args.seed,
            "matrix_format": args.matrix_format,
            "problem_type": args.problem_type,
            "data_mode": args.data_mode,
        },
        "objective": obj_record,
        "iterations": iter_record,
        "wall_time": wall_time_record,
        "canonical_time": canonical_time_record,
    }
    if args.save_results:
        output_dir = pathlib.Path(args.results_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"metrics_{args.solver}.npy"
        np.save(output_path, metrics, allow_pickle=True)
        print(f"Saved custom CVXPY metrics to {output_path}")


def prepare_fresh_sample(args, sample_idx):
    """Rebuild the problem/data and return one sample for one benchmark mode."""
    data = prepare_benchmark_inputs(args)
    return {
        "prob": data["prob"],
        "q_base": data["q_base"][sample_idx],
        "h_base": data["h_base"][sample_idx],
        "b_base": data["b_base"][sample_idx],
        "q_pert": data["q_pert"][sample_idx],
        "h_pert": data["h_pert"][sample_idx],
        "b_pert": data["b_pert"][sample_idx],
    }


def build_warm_start_dict(solver_name, soln):
    if solver_name == "osqp":
        return {"x": soln.x, "y": soln.y}
    elif solver_name == "scs":
        return {"x": soln["x"], "y": soln["y"], "s": soln["s"]}
    elif solver_name == "qpalm":
        return {"x": soln.solution.x.copy(), "y": soln.solution.y.copy()}
    elif solver_name == "proxqp":
        return {"x": soln.x.copy(), "y": soln.y.copy(), "z": soln.z.copy()}
    else:
        raise ValueError(f"Unsupported solver: {solver_name}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    add_custom_cvxpy_parser(parser)
    args = parser.parse_args()
    
    apply_problem_size(args)
    n, p, m = args.n, args.p, args.m  # no_var, no_eq, no_ineq
    solver_name = args.solver
    
    print(f"Current cvxpy version: {cp.__version__}")
    solver_args = get_default_solver_args(solver_name)
    solver = getattr(cp, solver_name.upper())
    print(f"Solver: {solver_name}; args: {solver_args}")
    
    obj_record = {
        "solver": solver_name,
        "ori_cvxpy_no_warm": [],
        "ori_cvxpy_warm": [],
        "cus_cvxpy_no_warm_no_update": [],
        "cus_cvxpy_warm_no_update": [],
        "cus_cvxpy_no_warm_update": [],
        "cus_cvxpy_warm_update": [],
    }
    
    iter_record = deepcopy(obj_record)
    wall_time_record = deepcopy(obj_record)
    canonical_time_record = deepcopy(obj_record)
    
    print(">>> Perturbed problem: Original CVXPY, No warm start")
    for i in tqdm.tqdm(range(args.samples), desc="Original CVXPY, No warm start"):
        sample = prepare_fresh_sample(args, i)
        prob = sample["prob"]
        assign_parameters(prob, sample["q_pert"], sample["h_pert"], sample["b_pert"])
        obj_val, soln, iter_count, wall_time, canonical_time = solve_problem_original(prob, solver, solver_args, 
                            warm_start=False, verbose=args.verbose)
        obj_record["ori_cvxpy_no_warm"].append(obj_val)
        iter_record["ori_cvxpy_no_warm"].append(iter_count)
        wall_time_record["ori_cvxpy_no_warm"].append(wall_time)
        canonical_time_record["ori_cvxpy_no_warm"].append(canonical_time)
        
    print_mode_result(obj_record, iter_record, wall_time_record, canonical_time_record,
                    "ori_cvxpy_no_warm")
    
    print()
    
    print(">>> Perturbed problem: Original CVXPY, Warm start")
    for i in tqdm.tqdm(range(args.samples), desc="Original CVXPY, Warm start"):
        sample = prepare_fresh_sample(args, i)
        prob = sample["prob"]
        
        # solve the base problem
        assign_parameters(prob, sample["q_base"], sample["h_base"], sample["b_base"])
        _ = solve_problem_original(prob, solver, solver_args, 
                            warm_start=False, verbose=False)
        
        # solve the perturbed problem with warm start
        assign_parameters(prob, sample["q_pert"], sample["h_pert"], sample["b_pert"])
        obj_val, soln, iter_count, wall_time, canonical_time = solve_problem_original(prob, solver, solver_args, 
                            warm_start=True, verbose=args.verbose)
        obj_record["ori_cvxpy_warm"].append(obj_val)
        iter_record["ori_cvxpy_warm"].append(iter_count)
        wall_time_record["ori_cvxpy_warm"].append(wall_time)
        canonical_time_record["ori_cvxpy_warm"].append(canonical_time)
        
    print_mode_result(obj_record, iter_record, wall_time_record, canonical_time_record, 
                    "ori_cvxpy_warm")
    
    print()
    
    print(">>> Perturbed problem: Custom CVXPY, No warm start, No update")
    for i in tqdm.tqdm(range(args.samples), desc="Custom CVXPY, No warm start, No update"):
        sample = prepare_fresh_sample(args, i)
        prob = sample["prob"]
        assign_parameters(prob, sample["q_pert"], sample["h_pert"], sample["b_pert"])
        obj_val, soln, iter_count, wall_time, canonical_time = solve_problem_custom(prob, solver, solver_args, 
                            warm_start=False, update=False, verbose=args.verbose)
        obj_record["cus_cvxpy_no_warm_no_update"].append(obj_val)
        iter_record["cus_cvxpy_no_warm_no_update"].append(iter_count)
        wall_time_record["cus_cvxpy_no_warm_no_update"].append(wall_time)
        canonical_time_record["cus_cvxpy_no_warm_no_update"].append(canonical_time)
        
    print_mode_result(obj_record, iter_record, wall_time_record, canonical_time_record, 
                    "cus_cvxpy_no_warm_no_update")
    
    print()
    
    print(">>> Perturbed problem: Custom CVXPY, Warm start, No update")
    for i in tqdm.tqdm(range(args.samples), desc="Custom CVXPY, Warm start, No update"):
        sample = prepare_fresh_sample(args, i)
        prob = sample["prob"]
        
        # solve the base problem
        assign_parameters(prob, sample["q_base"], sample["h_base"], sample["b_base"])
        _, soln, _, _, _ = solve_problem_custom(prob, solver, solver_args, 
                            warm_start=False, update = False, verbose=False)
        
        # solve the perturbed problem with warm start
        assign_parameters(prob, sample["q_pert"], sample["h_pert"], sample["b_pert"])
        
        # for solvers that support custom warm-start and update, the warm-start solution dict is built
        if solver_name in CUSTOM_CVXPY_SOLVERS:
            warm_start_solution_dict = build_warm_start_dict(solver_name, soln)
        else:
            warm_start_solution_dict = None
        
        obj_val, soln, iter_count, wall_time, canonical_time = solve_problem_custom(prob, solver, solver_args, 
                            warm_start=True, update=False, warm_start_solution_dict=warm_start_solution_dict, 
                            verbose=args.verbose)
        
        obj_record["cus_cvxpy_warm_no_update"].append(obj_val)
        iter_record["cus_cvxpy_warm_no_update"].append(iter_count)
        wall_time_record["cus_cvxpy_warm_no_update"].append(wall_time)
        canonical_time_record["cus_cvxpy_warm_no_update"].append(canonical_time)
        
    print_mode_result(obj_record, iter_record, wall_time_record, canonical_time_record, 
                    "cus_cvxpy_warm_no_update")
    
    print()
    
    print(">>> Perturbed problem: Custom CVXPY, no Warm start, Update")
    
    for i in tqdm.tqdm(range(args.samples), desc="Custom CVXPY, Warm start, Update"):
        sample = prepare_fresh_sample(args, i)
        prob = sample["prob"]
        
        # solve the base problem
        assign_parameters(prob, sample["q_base"], sample["h_base"], sample["b_base"])
        _, soln, _, _, _ = solve_problem_custom(prob, solver, solver_args, 
                        warm_start=False, update=False, verbose=False)
        
        # solve the perturbed problem with warm start and update
        assign_parameters(prob, sample["q_pert"], sample["h_pert"], sample["b_pert"])
        
        obj_val, soln, iter_count, wall_time, canonical_time = solve_problem_custom(prob, solver, solver_args, 
                        warm_start=False, update=True, 
                        verbose=args.verbose)
        
        obj_record["cus_cvxpy_no_warm_update"].append(obj_val)
        iter_record["cus_cvxpy_no_warm_update"].append(iter_count)
        wall_time_record["cus_cvxpy_no_warm_update"].append(wall_time)
        canonical_time_record["cus_cvxpy_no_warm_update"].append(canonical_time)
        
    print_mode_result(obj_record, iter_record, wall_time_record, canonical_time_record, 
                    "cus_cvxpy_no_warm_update")
    
    print()
    
    print(">>> Perturbed problem: Custom CVXPY, Warm start, Update")
    for i in tqdm.tqdm(range(args.samples), desc="Custom CVXPY, Warm start, Update"):
        sample = prepare_fresh_sample(args, i)
        prob = sample["prob"]
        
        # solve the base problem
        assign_parameters(prob, sample["q_base"], sample["h_base"], sample["b_base"])
        _, soln, _, _, _ = solve_problem_custom(prob, solver, solver_args, 
                        warm_start=False, update=False, verbose=False)
        
        # solve the perturbed problem with warm start and update
        assign_parameters(prob, sample["q_pert"], sample["h_pert"], sample["b_pert"])
        
        # for solvers that support custom warm-start and update, the warm-start solution dict is built
        if solver_name in CUSTOM_CVXPY_SOLVERS:
            warm_start_solution_dict = build_warm_start_dict(solver_name, soln)
        else:
            warm_start_solution_dict = None
        
        obj_val, soln, iter_count, wall_time, canonical_time = solve_problem_custom(prob, solver, solver_args, 
                        warm_start=True, update=True, warm_start_solution_dict=warm_start_solution_dict, 
                        verbose=args.verbose)
        
        obj_record["cus_cvxpy_warm_update"].append(obj_val)
        iter_record["cus_cvxpy_warm_update"].append(iter_count)
        wall_time_record["cus_cvxpy_warm_update"].append(wall_time)
        canonical_time_record["cus_cvxpy_warm_update"].append(canonical_time)

                
    print_mode_result(obj_record, iter_record, wall_time_record, canonical_time_record, 
                    "cus_cvxpy_warm_update")

    save_metric_records(
        args,
        obj_record,
        iter_record,
        wall_time_record,
        canonical_time_record,
    )
