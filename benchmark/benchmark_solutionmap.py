"""
Run benchmark solution map layer with given problem and solver settings
"""

import argparse
import pathlib
from utils_cli import add_solutionmap_parser
from pprint import pprint
import time
from utils_data import apply_problem_size, prepare_benchmark_inputs
from lao.diffapqp.layer import Layer
from lao.utils import get_default_solver_args
from utils_runtime import ResourceUsageSampler, cosine_similarity_numpy, rel_error_numpy, objective_loss_batch_from_solution
import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_solutionmap_parser(parser)
    args = parser.parse_args()
    pprint(vars(args))
    
    apply_problem_size(args)
    
    data = prepare_benchmark_inputs(args)
    output_dir = pathlib.Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.problem_type == "qp" and args.regularization_eps > 0:
        raise ValueError("Regularization epsilon should only be used for LP problems")
    
    with ResourceUsageSampler() as memory_sampler:
        layer = Layer(problem = data["prob"], 
                    regularization_eps = args.regularization_eps,
                    max_n_cores=max(1, args.n_cores),
                    # ! modify the default active-set tolerance
                    act_ineq_tol = 1e-3, 
                    act_ineq_tol_rel = 0
                    )
    
        # Run the base problem
        base_data = data["base_data"]
        idx_list = [i for i in range(base_data["q"].shape[0])]
        _ = layer.forward(param_dict = base_data,
                        idx_list = idx_list,
                        warm_start = args.warm_start,
                        update = args.update,
                        solver = args.solver,
                        verbose = args.verbose,
                        solver_args = get_default_solver_args(args.solver.upper()),
                        reduced_kkt = args.reduced_kkt,
                        )
        
        with ResourceUsageSampler() as cpu_sampler:
            t0 = time.time()
            # Run the perturbed problem
            pert_data = data["pert_data"]
            (primal_list_per_var_dict, 
            dual_eq_batch, dual_ineq_batch, 
            internal_soln_batch, time_batch) = layer.forward(param_dict = pert_data,
                                                            idx_list = idx_list,
                                                            warm_start = args.warm_start,
                                                            update = args.update,
                                                            solver = args.solver,
                                                            verbose = args.verbose,
                                                            solver_args = get_default_solver_args(args.solver.upper()),
                                                            reduced_kkt = args.reduced_kkt,
                                                            )
            loss_batch = objective_loss_batch_from_solution(
            solution = primal_list_per_var_dict['x'], q_batch = pert_data['q'],
            problem_type = args.problem_type, P_matrix = data["P_matrix"],
            )
            loss = loss_batch.mean()
            forward_time = time.time() - t0
            
            t1 = time.time()
            loss.backward()
            backward_time = time.time() - t1
    
    memory_stats = memory_sampler.summary()
    cpu_stats = cpu_sampler.summary()
    
    summary = {
        "args": vars(args),
        "solver_args_input": get_default_solver_args(args.solver.upper()),
        "loss": np.array(loss_batch.detach().cpu().numpy(), copy=True),
        "solution": np.array(primal_list_per_var_dict['x'].detach().cpu().numpy(), copy=True),
        "q_grad": np.array(pert_data['q'].grad.detach().cpu().numpy(), copy=True),
        "h_grad": np.array(pert_data['h'].grad.detach().cpu().numpy(), copy=True),
        "b_grad": np.array(pert_data['b'].grad.detach().cpu().numpy(), copy=True),
        "forward_time": np.array([forward_time], dtype=float),
        "backward_time": np.array([backward_time], dtype=float),
        **{key: np.array([value], dtype=float) for key, value in memory_stats.items() if "memory" in key},
        **{key: np.array([value], dtype=float) for key, value in cpu_stats.items() if "cpu" in key or "cores" in key},
    }
    
    print(f"Reference timing | forward={forward_time:.6f}s backward={backward_time:.6f}s")
    print(
        "Reference resources "
        f"| mean_cores={float(summary['effective_cores_mean'][0]):.3f} "
        f"peak_memory_delta={float(summary['system_memory_peak_delta_mb'][0]):.1f} MB"
    )
    
    # Load the cvxpylayers benchmark results
    # Compare with both scs and clarabel results
    # ! The comparision is only for better debugging; when evaluating, we compare them again
    cvxpylayers_dir = pathlib.Path(args.results_dir).parent / "cvxpylayers_benchmark"
    for solver in ["SCS", "CLARABEL"]:
        cvxpylayers_path = cvxpylayers_dir / (
            f"{solver}_{args.problem_type}_{args.matrix_format}_"
            f"{args.data_mode}_{args.size}.npz"
        )
        cvxpylayers_results = np.load(cvxpylayers_path, allow_pickle=True)
        q_grad_cxl = cvxpylayers_results["q_grad"]
        h_grad_cxl = cvxpylayers_results["h_grad"]
        b_grad_cxl = cvxpylayers_results["b_grad"]
        loss_cxl = cvxpylayers_results["loss"]
        solution_cxl = cvxpylayers_results["solution"]
        
        print(f"Comparing with cvxpylayers {solver} results")
        print(f"Cosine similarity of q_grad: {cosine_similarity_numpy(q_grad_cxl, summary['q_grad'])}")
        print(f"Cosine similarity of h_grad: {cosine_similarity_numpy(h_grad_cxl, summary['h_grad'])}")
        print(f"Cosine similarity of b_grad: {cosine_similarity_numpy(b_grad_cxl, summary['b_grad'])}")
        
        print(f"Rel error on loss: {rel_error_numpy(reference=loss_cxl, target=loss_batch.detach().cpu().numpy())}")
        print(f"Rel error on solution: {rel_error_numpy(reference=solution_cxl, target=primal_list_per_var_dict['x'].detach().cpu().numpy())}")
        print(f"Rel error on q_grad: {rel_error_numpy(reference=q_grad_cxl, target=summary['q_grad'])}")
        print(f"Rel error on h_grad: {rel_error_numpy(reference=h_grad_cxl, target=summary['h_grad'])}")
        print(f"Rel error on b_grad: {rel_error_numpy(reference=b_grad_cxl, target=summary['b_grad'])}")
    
    if args.save_results:
        result_path = output_dir / f"{args.solver.upper()}_{args.problem_type}_{args.matrix_format}_{args.data_mode}_{args.size}_{args.warm_start}_{args.update}_{args.reduced_kkt}_{args.regularization_eps}.npz"
        np.savez_compressed(result_path, **summary)
        print(f"Saved results to {result_path}")
