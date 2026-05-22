"""
Single-configuration benchmark for a custom CVXPY solver interface.

Compares original CVXPY solves with a custom fork that accepts explicit
warm_start and update flags through solver data. Problems and samples are
generated with benchmark_common.py.
"""

import cvxpy as cp
from benchmark.benchmark_common import build_problem, build_dataset
from lapso.utils import get_default_solver_args
import argparse
import time
from pprint import pprint
import numpy as np
import os

def assign_parameters(prob, q, h, b):
    prob.param_dict["q"].value = q if q.ndim == 1 else q.flatten()
    prob.param_dict["h"].value = h if h.ndim == 1 else h.flatten()
    prob.param_dict["b"].value = b if b.ndim == 1 else b.flatten()

def report_time(soln, solver, canonical_time, external_time):
    """
    Internal solver time allocation:
    OSQP:
        First run: run_time = setup_time + solve_time + polish_time
        Subsequent runs: run_time = update_time + solve_time + polish_time
    """
    
    def report_time_osqp(soln, canonical_time):
        setup_time = soln.info.setup_time
        solve_time = soln.info.solve_time
        update_time = soln.info.update_time
        polish_time = soln.info.polish_time
        run_time = soln.info.run_time
        iter = soln.info.iter
        print(f"Total time (canonical + run): {round(canonical_time + run_time, 5)}")
        print(
            "Canonical: "
            f"{round(canonical_time, 5)}, "
            f"setup: {round(setup_time, 5)}, "
            f"update: {round(update_time, 5)}, "
            f"solve: {round(solve_time, 5)}, "
            f"polish: {round(polish_time, 5)}, "
            f"run: {round(run_time, 5)}, "
            f"iter: {iter}"
        )
        
        return {
            "setup_time": setup_time,
            "update_time": update_time,
            "solve_time": solve_time,
            "polish_time": polish_time,
            "run_time": run_time,
            "iter": iter,
        }

    def report_time_scs(soln, canonical_time):
        solve_time = round(soln["info"]["solve_time"] / 1000, 6)
        setup_time = round(soln["info"]["setup_time"] / 1000, 6)
        cone_time = round(soln["info"]["cone_time"] / 1000, 6)
        accel_time = round(soln["info"]["accel_time"] / 1000, 6)
        lin_sys_time = round(soln["info"]["lin_sys_time"] / 1000, 6)
        iter = soln["info"]["iter"]
        canonical_time = round(canonical_time, 6)
        print(
            f"Total time (canonical + setup + solve): "
            f"{round(canonical_time + setup_time + solve_time, 6)}"
        )
        print(
            "Canonical: "
            f"{canonical_time}, "
            f"setup: {setup_time}, "
            f"solve: {solve_time}, "
            f"cone: {cone_time}, "
            f"accel: {accel_time}, "
            f"linear system: {lin_sys_time}, "
            f"iter: {iter}"
        )
        
        return {
            "setup_time": setup_time,
            "solve_time": solve_time,
            "cone_time": cone_time,
            "accel_time": accel_time,
            "lin_sys_time": lin_sys_time,
            "iter": iter,
        }


    def report_time_qpalm(soln, canonical_time):
        run_time = soln.info.run_time
        setup_time = soln.info.setup_time
        solve_time = soln.info.solve_time
        iter = soln.info.iter
        
        print(f"Total time (canonical + run): {round(canonical_time + run_time, 5)}")
        print(
            "Canonical: "
            f"{round(canonical_time, 5)}, "
            f"setup: {round(setup_time, 5)}, "
            f"solve: {round(solve_time, 5)}, "
            f"run: {round(run_time, 5)}, " # this is the in-solver time
            f"iter: {iter}"
        )
        
        return {
            "setup_time": setup_time,
            "solve_time": solve_time,
            "run_time": run_time,
            "iter": iter,
        }


    def report_time_proxqp(soln, canonical_time):
        # PROXQP timing fields are reported in microseconds.
        run_time = soln.info.run_time / 1e6
        solve_time = soln.info.solve_time / 1e6
        setup_time = run_time - solve_time
        iter = soln.info.iter
        print(f"Total time (canonical + run): {round(canonical_time + run_time, 5)}")
        print(
            "Canonical: "
            f"{round(canonical_time, 5)}, "
            f"setup: {round(setup_time, 5)}, "
            f"solve: {round(solve_time, 5)}, "
            f"run: {round(run_time, 5)}, "
            f"iter: {iter}"
        )
        
        return {
            "setup_time": setup_time,
            "solve_time": solve_time,
            "run_time": run_time,
            "iter": iter,
        }
    
    print(f"External time: {external_time:.6f}")
    
    if solver == cp.OSQP:
        internal_time = report_time_osqp(soln, canonical_time)
    elif solver == cp.SCS:
        internal_time = report_time_scs(soln, canonical_time)
    elif solver == cp.QPALM:
        internal_time = report_time_qpalm(soln, canonical_time)
    else:
        internal_time = report_time_proxqp(soln, canonical_time)
        
    internal_time["external_time"] = external_time
    
    return internal_time

def extract_objective_value(soln, solver):
    # soln is the internal solver solution object
    if solver == cp.OSQP:
        return float(soln.info.obj_val)
    if solver == cp.SCS:
        return float(soln["info"]["pobj"])
    if solver == cp.QPALM:
        return float(soln.info.objective)
    return float(soln.info.objValue)

def print_objective_value(soln, solver):
    obj_val = extract_objective_value(soln, solver)
    print(f"Objective value: {obj_val:.8f}")

def solve_problem_original(prob, solver, solver_opts, warm_start, show_time, verbose=False, print_obj=True):
    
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
    
    external_time = time.time() - external_start
    
    if print_obj:
        print_objective_value(soln, solver)

    if show_time:
        time_record = report_time(soln, solver, canonical_time, external_time)
    else:
        time_record = None
    return soln, time_record


def solve_problem_custom(
    prob,
    solver,
    solver_opts,
    warm_start,
    update,
    warm_start_solution_dict=None,
    show_time=False,
    verbose=False,
    print_obj: bool = True
):
    """
    Solve the problem with the custom CVXPY fork.
    """
    
    external_start = time.time()
    canonical_start = time.time()
    data, chain, _ = prob.get_problem_data(solver=solver)
    canonical_time = time.time() - canonical_start
    
    # Custom CVXPY uses the data["warm_start"] and data["update"] to control the behavior.
    # which overrides the warm_start argument passed to solve_via_data.
    data["warm_start"] = warm_start
    data["update"] = update
    
    if warm_start_solution_dict is not None:
        data["warm_start_solution_dict"] = warm_start_solution_dict
    
    soln = chain.solve_via_data(
        problem=prob,
        data=data,
        warm_start=False, # This argument is ignored in custom mode. Does not matter/
        verbose=verbose,
        solver_opts=solver_opts,
    )
    
    external_time = time.time() - external_start
    
    if print_obj:
        print_objective_value(soln, solver)

    if show_time:
        time_record = report_time(soln, solver, canonical_time, external_time)
    else:
        time_record = None
    return soln, time_record

def build_problem_and_data(n, m, p, matrix_format, problem_type, data_mode, 
                           noise_scale, seed, n_samples):
    prob, A, G, P_matrix = build_problem(seed = seed, m = m, n = n, p = p, 
                                        matrix_format = matrix_format, 
                                        problem_type = problem_type, data_mode = data_mode)
    (q_base, h_base, b_base), (q_pert, h_pert, b_pert) = build_dataset(
        A, G, n = n, p = p, n_samples = n_samples, noise_scale = noise_scale, 
        seed = seed, problem_type = problem_type, data_mode = data_mode
    )
    
    return prob, q_base, h_base, b_base, q_pert, h_pert, b_pert

def build_warm_start_dict(solver_name, soln):
    if solver_name == "osqp":
        return {"x": soln.x, "y": soln.y}
    if solver_name == "scs":
        return {"x": soln["x"], "y": soln["y"], "s": soln["s"]}
    if solver_name == "qpalm":
        return {"x": soln.solution.x.copy(), "y": soln.solution.y.copy()}
    return {"x": soln.x.copy(), "y": soln.y.copy(), "z": soln.z.copy()}

def update_time_record(time_record_all, time_record, type):
    if time_record_all[type] is None:
        time_record_all[type] = {key: [] for key in time_record.keys()}
    for key in time_record.keys():
        time_record_all[type][key].append(time_record[key])
    return time_record_all

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
            "--solver",
            type=str,
            default="osqp",
            choices=["osqp", "scs", "qpalm", "proxqp"],
        )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=10,
    )
    
    args = parser.parse_args()
    solver_name = args.solver
    verbose = args.verbose
    n = 700
    m = 1000
    p = 400
    n_samples = args.n_samples
    matrix_format = "dense"
    problem_type = "qp"
    data_mode = "random"
    noise_scale = 0.2
    seed = 1

    print(f"Current cvxpy version: {cp.__version__}")
    solver_args = get_default_solver_args(solver_name)
    solver = getattr(cp, solver_name.upper())
    print(f"Solver: {solver_name}; args: {solver_args}")

    solution_record = {
        "solver": solver_name,
        "ori_cvxpy_no_warm": None,
        "ori_cvxpy_warm": None,
        "cus_cvxpy_no_warm_no_update": None,
        "cus_cvxpy_warm_no_update": None,
        "cus_cvxpy_warm_update": None,
    }
    
    
    print()

    print(">>> New problem: Original CVXPY, No warm start")
    for i in range(n_samples):
        prob, q_base_b, h_base_b, b_base_b, q_pert_b, h_pert_b, b_pert_b = build_problem_and_data(
            n, m, p, matrix_format, problem_type, data_mode, noise_scale, seed, n_samples
        )
        q_pert, h_pert, b_pert = q_pert_b[i], h_pert_b[i], b_pert_b[i]
        assign_parameters(prob, q_pert, h_pert, b_pert)
        _, time_record = solve_problem_original(prob, solver, solver_args, 
                            warm_start=False, show_time=True, verbose=verbose, print_obj=True)
        solution_record = update_time_record(solution_record, time_record, "ori_cvxpy_no_warm")
    
    print(">>> New problem: Original CVXPY, Warm start")
    
    for i in range(n_samples):
        
        prob, q_base_b, h_base_b, b_base_b, q_pert_b, h_pert_b, b_pert_b = build_problem_and_data(
            n, m, p, matrix_format, problem_type, data_mode, noise_scale, seed, n_samples
        )
        
        # solve the base problem
        q_base, h_base, b_base = q_base_b[i], h_base_b[i], b_base_b[i]
        q_pert, h_pert, b_pert = q_pert_b[i], h_pert_b[i], b_pert_b[i]
        
        assign_parameters(prob, q_base, h_base, b_base)
        solve_problem_original(prob, solver, solver_args, 
                            warm_start=False, show_time=False, verbose=False, print_obj=False)
        # solve the perturbed problem with warm start
        assign_parameters(prob, q_pert, h_pert, b_pert)
        _, time_record = solve_problem_original(prob, solver, solver_args, 
                            warm_start=True, show_time=True, verbose=verbose, print_obj=True)
        solution_record = update_time_record(solution_record, time_record, "ori_cvxpy_warm")
    
    print("=" * 100)
    print()
    
    print(">>> New problem: Custom CVXPY, No warm start, No update")
    
    # solve the base problem
    for i in range(n_samples):
        prob, q_base_b, h_base_b, b_base_b, q_pert_b, h_pert_b, b_pert_b = build_problem_and_data(
            n, m, p, matrix_format, problem_type, data_mode, noise_scale, seed, n_samples
        )
        q_pert, h_pert, b_pert = q_pert_b[i], h_pert_b[i], b_pert_b[i]
        assign_parameters(prob, q_pert, h_pert, b_pert)
        
        _, time_record = solve_problem_custom(prob, solver, solver_args, 
                            warm_start=False, update=False, warm_start_solution_dict=None, 
                            show_time=True, verbose=verbose, print_obj=True)
        solution_record = update_time_record(solution_record, time_record, "cus_cvxpy_no_warm_no_update")
    
    print(">>> New problem: Custom CVXPY, Warm start, No update")
    
    for i in range(n_samples):
        # For each sample, we regenerate the problem and data.
        prob, q_base_b, h_base_b, b_base_b, q_pert_b, h_pert_b, b_pert_b = build_problem_and_data(
            n, m, p, matrix_format, problem_type, data_mode, noise_scale, seed, n_samples
        )
        q_base, h_base, b_base = q_base_b[i], h_base_b[i], b_base_b[i]
        q_pert, h_pert, b_pert = q_pert_b[i], h_pert_b[i], b_pert_b[i]
    
        # solve the base problem
        assign_parameters(prob, q_base, h_base, b_base)
        soln, _ = solve_problem_custom(prob, solver, solver_args, 
                            warm_start=False, update=False, warm_start_solution_dict=None, 
                            show_time=False, verbose=False, print_obj=False)
        # solve the perturbed problem with warm start
        assign_parameters(prob, q_pert, h_pert, b_pert)
        warm_start_solution_dict = build_warm_start_dict(solver_name, soln)
        _, time_record = solve_problem_custom(prob, solver, solver_args, 
                            warm_start=True, update=False, warm_start_solution_dict=warm_start_solution_dict, 
                            show_time=True, verbose=verbose, print_obj=True)
        solution_record = update_time_record(solution_record, time_record, "cus_cvxpy_warm_no_update")
    
    print(">>> New problem: Custom CVXPY, Warm start, Update")
    for i in range(n_samples):
        prob, q_base_b, h_base_b, b_base_b, q_pert_b, h_pert_b, b_pert_b = build_problem_and_data(
            n, m, p, matrix_format, problem_type, data_mode, noise_scale, seed, n_samples
        )
        q_base, h_base, b_base = q_base_b[i], h_base_b[i], b_base_b[i]
        q_pert, h_pert, b_pert = q_pert_b[i], h_pert_b[i], b_pert_b[i]
        # solve the base problem
        assign_parameters(prob, q_base, h_base, b_base)
        soln, _ = solve_problem_custom(prob, solver, solver_args, 
                            warm_start=False, update=False, warm_start_solution_dict=None, 
                            show_time=False, verbose=False, print_obj=False)
        # solve the perturbed problem with warm start
        assign_parameters(prob, q_pert, h_pert, b_pert)
        warm_start_solution_dict = build_warm_start_dict(solver_name, soln)
        _, time_record = solve_problem_custom(prob, solver, solver_args, 
                            warm_start=True, update=True, warm_start_solution_dict=warm_start_solution_dict, 
                            show_time=True, verbose=verbose, print_obj=True)
        solution_record = update_time_record(solution_record, time_record, "cus_cvxpy_warm_update")
    
    for key in solution_record.keys():
        print(f">>> {key}")
        if key != "solver":
            for k in solution_record[key].keys():
                print(f"    {k}: {np.round(np.mean(solution_record[key][k]), 3)}")
            print()
            
    # Save
    dir = f"benchmark/results/custom_cvxpy_benchmark"
    os.makedirs(dir, exist_ok=True)
    np.save(os.path.join(dir, f"solution_record_{solver_name}.npy"), solution_record, allow_pickle=True)
