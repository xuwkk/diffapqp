"""
Diffapqp.ValueFuncLayer: takes the differentiation of the value function.
For given APQP,
- In the forward pass, it solves the continuous problem,
and outputs the optimal value (value function)
- In the backward pass, it computes the gradients of the VALUE FUNCTION 
with respect to the parameters
"""

import torch
import numpy as np
from ..utils import get_default_solver_args, return_standard_form_in_cvxpy
import cvxpy as cp
from copy import deepcopy
import os
import warnings
import time
from scipy.sparse import bmat, diags
from scipy.sparse.linalg import lsqr, minres, spsolve
from threadpoolctl import threadpool_limits
from multiprocessing.pool import ThreadPool
import multiprocessing as mp


def _flattened_size(shape):
    if len(shape) == 0:
        return 1
    return int(np.prod(shape))


def _flatten_param_sample(value):
    arr = np.asarray(value)
    if arr.ndim == 0:
        return np.array([arr.item()])
    if arr.ndim == 1:
        return arr
    return arr.reshape(-1, order="F")


def _init_worker_backward(prob_data):
    """Broadcast large, read-only data once per worker."""
    global _GLOBAL_PROB_DATA
    _GLOBAL_PROB_DATA = prob_data

class ValueFuncLayer(torch.nn.Module):
    """
    Differentiable value function layer for continuous APQP problems.
    """

    _modified_solver_list = {"SCS", "OSQP", "QPALM", "PROXQP"}
    
    def __init__(self, problem: cp.Problem, max_n_cores: int = os.cpu_count()) -> None:
        """
        Initialize the ValueFuncLayer.
        
        Args:
            problem (cp.Problem): CVXPY problem with named parameters and variables.
                                Must contain only continuous variables.
        """
        super(ValueFuncLayer, self).__init__()
        
        # Validate problem has parameters and variables
        if len(problem.param_dict) < 1:
            raise ValueError("Problem must have at least one parameter.")
        if len(problem.var_dict) < 1:
            raise ValueError("Problem must have at least one variable.")
        
        # Continuous-only layer.
        if any(var.attributes['boolean'] or var.attributes['integer'] for var in problem.variables()):
            raise ValueError(
                "ValueFuncLayer currently supports continuous variables only. "
                "Please relax discrete variables before creating the layer."
            )
            
        self._canonicalize(problem)
        
        # Prepare the forward/backward parallel pool
        if max_n_cores == -1:
            max_n_cores = os.cpu_count()
        if max_n_cores > 1:
            ctx_mp = mp.get_context("fork")  # or "spawn" for better safety on Windows
            self.forward_pool = ThreadPool(processes=max_n_cores)
            self.backward_pool = ctx_mp.Pool(
                processes=max_n_cores, # ! This needs to be modified
                initializer=_init_worker_backward,
                initargs=(self.prob_data,)  # Broadcast once per process
            )
        else:
            self.forward_pool = None
            self.backward_pool = None
        
        self.solution_cache_dict = {}
        self.cvxpy_prob_list = None
            
    def _canonicalize(self, problem: cp.Problem) -> None:
        """
        Convert the problem to standard APQP form.

        Standard form:
        min 1/2 x^T P x + (sum Q_i y_i)^T x
        s.t. Ax == b + sum B_i y_i
             Gx <= h + sum H_i z_i
        """
        # Store original variable and parameter dimensions
        self.ori_var_shape_dict = {var.name(): tuple(var.shape) for var in problem.variables()}
        self.ori_var_size_dict = {var.name(): _flattened_size(var.shape) for var in problem.variables()}
        self.ori_param_shape_dict = {param.name(): tuple(param.shape) for param in problem.parameters()}
        self.ori_param_size_dict = {param.name(): _flattened_size(param.shape) for param in problem.parameters()}

        # Convert to standard form and store the problem data
        self.prob, self.standard_var_size_dict, self.prob_data = return_standard_form_in_cvxpy(problem, sparse=True)
        self.n_eq_standard = self.prob_data["A"].shape[0]
        self.n_ineq_standard = self.prob_data["G"].shape[0]
        
        assert len(self.standard_var_size_dict) == len(self.ori_var_size_dict), "The canonicalization introduces dummy variables. Please reformuate the problem."
    
    def _prepare_forward_data(self, param_dict: dict):
        
        param_dict_numpy = {}
        param_list_tensor = []
        batch_size = None
        
        for key in self.ori_param_size_dict.keys():
            # append the parameter using the problem sequence
            if key not in param_dict:
                raise ValueError(f"Missing parameter '{key}' in input param_dict.")
            if not isinstance(param_dict[key], torch.Tensor):
                raise ValueError(f"Parameter {key} must be a torch.Tensor")
            
            tensor = param_dict[key]
            param_list_tensor.append(tensor)
            tensor_np = tensor.detach().cpu().numpy()
            
            if batch_size is None:
                batch_size = tensor_np.shape[0]
            elif tensor_np.shape[0] != batch_size:
                raise ValueError(f"Inconsistent batch size for parameter '{key}'.")

            # Convert to standardized parameter vectors expected by self.prob.param_dict.
            if tensor_np.ndim == 1:
                # Supports scalar parameters passed as shape (batch,).
                tensor_np = tensor_np.reshape(batch_size, 1)
            elif tensor_np.ndim > 2:
                tensor_np = np.stack(
                    [_flatten_param_sample(tensor_np[i]) for i in range(batch_size)],
                    axis=0,
                )
            param_dict_numpy[key] = tensor_np

        return param_dict_numpy, param_list_tensor, batch_size
    
    # TODO: check
    @staticmethod
    def _ensure_solver_options_in_inverse_data(inverse_data, solver_args: dict) -> None:
        """Fill missing `solver_options` fields expected by some cvxpy solver inversions."""
        if inverse_data is None:
            return
        if isinstance(inverse_data, (list, tuple)):
            for item in inverse_data:
                ValueFuncLayer._ensure_solver_options_in_inverse_data(item, solver_args)
            return
        if hasattr(inverse_data, "solver_options") and getattr(inverse_data, "solver_options") is None:
            inverse_data.solver_options = dict(solver_args) if solver_args is not None else {}

    @staticmethod
    def _prepare_single_sample(
        cvxpy_prob: cp.Problem,
        param_dict: dict,
        warm_start: bool,
        update: bool,
        solver: str,
        warm_start_solution_dict: dict,
    ) -> tuple:
        """Prepare (data, chain, inverse_data) for one sample."""
        for key, value in param_dict.items():
            cvxpy_prob.param_dict[key].value = value
        warm_start_solution_dict = {} if warm_start_solution_dict is None else warm_start_solution_dict

        data, chain, inverse_data = cvxpy_prob.get_problem_data(solver)

        if solver.upper() in ValueFuncLayer._modified_solver_list:
            cache_ready = getattr(cvxpy_prob, "_lapso_update_cache_ready", False)
            data["update"] = bool(update and cache_ready)
            effective_warm_start = warm_start and len(warm_start_solution_dict) > 0
            data["warm_start"] = effective_warm_start
            if effective_warm_start:
                data["warm_start_solution_dict"] = warm_start_solution_dict

        return (
            cvxpy_prob,
            data,
            chain,
            inverse_data,
        )

    @staticmethod
    def _solve_prepared_single_sample(args: tuple) -> tuple:
        """Solve one sample from already-prepared (data, chain, inverse_data)."""
        (
            cvxpy_prob,
            data,
            chain,
            inverse_data,
            solver,
            warm_start,
            verbose,
            solver_args,
        ) = args

        worker_start_time = time.time()

        solve_via_data_start_time = time.time()
        soln = chain.solve_via_data(
            problem=cvxpy_prob,
            data=data,
            warm_start=warm_start,
            verbose=verbose,
            solver_opts=solver_args,
        )
        solve_via_data_time = time.time() - solve_via_data_start_time

        ValueFuncLayer._ensure_solver_options_in_inverse_data(inverse_data, solver_args)

        unpack_start_time = time.time()
        cvxpy_prob.unpack_results(soln, chain, inverse_data)
        unpack_time = time.time() - unpack_start_time

        if solver.upper() in ValueFuncLayer._modified_solver_list:
            cvxpy_prob._lapso_update_cache_ready = True

        if cvxpy_prob.status == "optimal_inaccurate":
            warnings.warn(
                "The problem is solved in an inaccurate way. Please consider using a more accurate solver."
            )
        elif cvxpy_prob.status != "optimal":
            raise ValueError(f"The problem is not solved. Status: {cvxpy_prob.status}")

        worker_total_time = time.time() - worker_start_time
        solver_internal_run_time = getattr(getattr(soln, "info", None), "run_time", None)
        if solver_internal_run_time is not None and solver.upper() == "PROXQP":
            # PROXQP reports run_time in microseconds, unlike OSQP/QPALM.
            solver_internal_run_time = solver_internal_run_time / 1e6

        return (
            cvxpy_prob.variables()[0].value,
            cvxpy_prob.constraints[0].dual_value,
            cvxpy_prob.constraints[1].dual_value,
            cvxpy_prob.value,
            soln,
            {
                "worker_total_time": worker_total_time,
                "solve_via_data_time": solve_via_data_time,
                "unpack_time": unpack_time,
                "solver_internal_run_time": solver_internal_run_time,
            },
        )
    
    @staticmethod
    def _solve_parallel(cvxpy_prob_list: list, # list of standardized cvxpy problems
                        param_dict_list: list, # list of parameter dictionaries of each sample
                        warm_start: bool = True, 
                        update: bool = False,
                        solver: str = "OSQP", 
                        verbose: bool = False, # ? verbose is not part of solver_args
                        solver_args: dict = None,
                        warm_start_solution_dict_list: list = None,
                        pool = None, # thread pool for parallel solving
                        ) -> tuple:
        
        batch_size = len(param_dict_list)
        solver_args = {} if solver_args is None else solver_args

        warm_list = warm_start_solution_dict_list if warm_start_solution_dict_list is not None else [{} for _ in range(batch_size)]
        
        
        start_time = time.time()

        # Phase 1 (serial): prepare problem data for each sample.
        prepared_list = []
        for i in range(batch_size):
            prepared = ValueFuncLayer._prepare_single_sample(
                cvxpy_prob=cvxpy_prob_list[i],
                param_dict=param_dict_list[i],
                warm_start=warm_start,
                update=update,
                solver=solver,
                warm_start_solution_dict=warm_list[i],
            )
            prepared_list.append(
                (
                    prepared[0],
                    prepared[1],
                    prepared[2],
                    prepared[3],
                    solver,
                    warm_start,
                    verbose,
                    solver_args,
                )
            )
        
        canon_time = time.time() - start_time
        
        start_time = time.time()
        # Phase 2 (parallel): solve via prepared data.
        if pool is None:
            results = [ValueFuncLayer._solve_prepared_single_sample(args) for args in prepared_list]
        else:
            with threadpool_limits(limits=1):
                results = pool.map(ValueFuncLayer._solve_prepared_single_sample, prepared_list)
        
        solve_time = time.time() - start_time
        
        return results, canon_time, solve_time # list of tuples of single-forward pass results
    
    def _summarize_results(self, results: list, canon_time: float, solve_time: float):
        
        # results: list of tuples of single_forward pass results, see _solve_single_sample
        
        batch_size = len(results)
        total_x_dim = sum(self.ori_var_size_dict.values())
        
        x_batch = np.zeros((batch_size, total_x_dim))
        dual_eq_batch = np.zeros((batch_size, self.n_eq_standard))
        dual_ineq_batch = np.zeros((batch_size, self.n_ineq_standard))
        optimal_value_batch = []
        internal_soln_batch = []
        sample_time_batch = []
        time_batch = {
            "canon_time": canon_time,
            "solve_time": solve_time,
        }
        
        for i, result in enumerate(results):
            # 0: x, 1: dual_eq, 2: dual_ineq, 3: optimal value, 
            # 4: internal soln, 
            x_batch[i] = result[0]
            dual_eq_batch[i] = result[1]
            dual_ineq_batch[i] = result[2] # (n_ineq, batch_size)
            optimal_value_batch.append(result[3])
            internal_soln_batch.append(result[4])
            sample_time_batch.append(result[5])

        time_batch["sample_times"] = sample_time_batch
        
        return x_batch, dual_eq_batch, dual_ineq_batch, optimal_value_batch, internal_soln_batch, time_batch
    
    def forward_solve(self,
                param_dict: dict,
                idx_list: list=None,
                warm_start: bool = True,
                update: bool = False,
                solver: str = "OSQP",
                n_cores: int = 1,
                verbose: bool = False,
                solver_args: dict = {}
                ):
        
        """
        Solve the problem using the targeted solver in its standard form.

        Args:
            param_dict (dict): Dict of parameters, keys must match self.prob.param_dict, values are torch.Tensors.
            idx_list (list): List of indices of the current batch of samples to solve.
            warm_start (bool): Whether to use warm start.
            update (bool): Whether to update the problem.
            solver (str): The solver to use, default is "OSQP".
            n_cores (int): Number of cores to use; if -1, use all cores; 1 for serial processing, default is 1.
            verbose (bool): Whether to print the solver information.
            solver_args (dict): Additional arguments passed to the solver.

        Returns:
            dict: Primal variables for the original problem.
        """
        
        # param_dict_numpy: {"param_name": param_value_tensor (batch_size, param_size)}
        # param_list_tensor: [param_value_tensor (batch_size, param_size)]
        param_dict_numpy, param_list_tensor, batch_size = self._prepare_forward_data(param_dict)
        
        # Set up solver arguments
        solver = solver.upper()
        solver_args = {**get_default_solver_args(solver), **solver_args} # call the default and overwrite
        
        solution_cache_list = None
        
        # At the first forward pass, the solver for solving the first batch is cached
        
        # For SCS, OSQP, QPALM, PROXQP, it currently supports a better control of warm start and update.
        # When update = True, the cached solver factorization is reused for efficiency.
        # However, maintaining a separate solver cache for each sample is costly, 
        # so only the solver for the first batch is cached.
        # This is true as the update means to reuse the matrix factotrization, etc and 
        # all samples have the same problem structure.
        # When warm_start = True, the solution from the previous iteration for the SAME sample (same index) is used.
        
        # For other solvers, the seperate update trigger is not supported and the warm_start will be used for both 
        # previous functions of warm_start and update.
        # if warm_start = True, it will start from the cached solver
        # but no explicit warm_start is provided. So the solver from the whatever previously cached results.
        
        # Cache the solver for the first batch
        # for both self-implemented cvxpy and original cvxpy
        if self.cvxpy_prob_list is None:
            self.cvxpy_prob_list = [deepcopy(self.prob) for _ in range(batch_size)]
            
        cvxpy_prob_list = self.cvxpy_prob_list[:batch_size] # in case smaller batch size after first run

        if warm_start and solver.upper() in self._modified_solver_list:
            # warm start the solver for the same sample
            assert idx_list is not None, "idx_list must be provided for warm start."
            for idx in idx_list:
                # Initialization the solution cache dict for the current batch
                if idx not in self.solution_cache_dict.keys():
                    self.solution_cache_dict[idx] = {}
            
            # get the solution cache for the current batch
            # the idx_list must match the sequence of the samples in the current batch
            solution_cache_list = [self.solution_cache_dict[idx] for idx in idx_list]
        
        # [{param_name: param_value_tensor (batch_size, param_size)}]
        param_dict_list = [
            {k: v[i] for k, v in param_dict_numpy.items()}
            for i in range(batch_size)
        ]
        if n_cores == -1:
            n_cores = min(batch_size, os.cpu_count())
        use_pool = self.forward_pool if n_cores != 1 else None
        results, canon_time, solve_time = ValueFuncLayer._solve_parallel(
            cvxpy_prob_list,
            param_dict_list,
            warm_start=warm_start,
            update=update,
            solver=solver,
            verbose=verbose,
            solver_args=solver_args,
            warm_start_solution_dict_list=(
                solution_cache_list if solution_cache_list is not None else [{} for _ in range(batch_size)]
            ),
            pool=use_pool,
        )
        
        # results: list of tuples of single_forward pass results, see _solve_single_sample: [(x, y, s, optimal_value, soln, time)]
        # solution_cache_list: list of solution caches for the current batch
        # batch_size: batch size
        # param_list_tensor: [param_value_tensor (batch_size, param_size)]
        # param_dict_numpy: {"param_name": param_value_tensor (batch_size, param_size)}
        
        return results, solution_cache_list, batch_size, param_list_tensor, param_dict_numpy, canon_time, solve_time
    
    def _update_solution_cache(self, solver, batch_size, idx_list, internal_soln_batch):
        for i in range(batch_size):
            idx = idx_list[i]
            # store the internal solution for the canonical form problem
            if solver.upper() == "SCS":
                self.solution_cache_dict[idx] = {
                    "x": internal_soln_batch[i]["x"],
                    "y": internal_soln_batch[i]["y"],
                    "s": internal_soln_batch[i]["s"]
                }
            elif solver.upper() == "OSQP":
                self.solution_cache_dict[idx] = {
                    "x": internal_soln_batch[i].x,
                    "y": internal_soln_batch[i].y
                }
            elif solver.upper() == "QPALM":
                self.solution_cache_dict[idx] = {
                    "x": internal_soln_batch[i].solution.x,
                    "y": internal_soln_batch[i].solution.y
                }
            elif solver.upper() == "PROXQP":
                self.solution_cache_dict[idx] = {
                    "x": internal_soln_batch[i].x,
                    "y": internal_soln_batch[i].y,
                    "z": internal_soln_batch[i].z
                }
            else:
                raise ValueError(f"Solver {solver} is not supported for warm start.")
    
    def forward(self,
                param_dict: dict,
                idx_list: list=None,
                warm_start: bool = False,
                update: bool = False,
                solver: str = "OSQP",
                n_cores: int = 1,
                verbose: bool = False,
                solver_args: dict = {}
                ):
        
        
        (results, solution_cache_list, 
            batch_size, param_list_tensor, param_dict_numpy, canon_time, solve_time) = self.forward_solve(param_dict, 
                                                            idx_list, 
                                                            warm_start, 
                                                            update, 
                                                            solver, 
                                                            n_cores, 
                                                            verbose, 
                                                            solver_args
                                                            )
        
        
        (x_batch, dual_eq_batch, dual_ineq_batch, optimal_value_batch, 
            internal_soln_batch, time_batch) = self._summarize_results(results, canon_time, solve_time)
        if warm_start and solver.upper() in self._modified_solver_list:
            self._update_solution_cache(solver, batch_size, idx_list, internal_soln_batch)
        
        autograd_fn = _apQPLayerFn(
            dual_eq_batch=dual_eq_batch,
            dual_ineq_batch=dual_ineq_batch,
            optimal_value_batch=optimal_value_batch,
            optimal_primal_batch=x_batch,
            H_dict=self.prob_data["H"],
            B_dict=self.prob_data["B"],
            Q_dict=self.prob_data["Q"],
            ori_param_size_dict=self.ori_param_size_dict,
            ori_param_shape_dict=self.ori_param_shape_dict,
        )
        optimal_value_batch = autograd_fn(*param_list_tensor)
        
        # recover the primal variable for the original problem
        primal_dict = {}
        dim = 0
        for key, size in self.ori_var_size_dict.items():
            shape = self.ori_var_shape_dict[key]
            x_slice = x_batch[:, dim:dim+size]
            if len(shape) == 0:
                primal_dict[key] = torch.tensor(x_slice[:, 0])
            elif len(shape) == 1:
                primal_dict[key] = torch.tensor(x_slice)
            else:
                x_reshaped = np.stack(
                    [x_slice[i].reshape(shape, order="F") for i in range(x_slice.shape[0])],
                    axis=0,
                )
                primal_dict[key] = torch.tensor(x_reshaped)
            dim += size
        
        dual_eq_batch = torch.tensor(dual_eq_batch)
        dual_ineq_batch = torch.tensor(dual_ineq_batch)
        
        return optimal_value_batch, primal_dict, dual_eq_batch, dual_ineq_batch, internal_soln_batch, time_batch

def _apQPLayerFn(dual_eq_batch, dual_ineq_batch, optimal_value_batch, optimal_primal_batch,
                 H_dict, B_dict, Q_dict, ori_param_size_dict, ori_param_shape_dict):
    """Define the autograd function for the ValueFuncLayer.
    
    Args:
        dual_eq_batch: Batch of dual variables for equality constraints of the canonical form problem
        dual_ineq_batch: Batch of dual variables for inequality constraints of the canonical form problem
        optimal_value_batch: Batch of optimal objective values
        optimal_primal_batch: Batch of optimal primal variables
        H_dict: Dictionary mapping parameter names to inequality constraint matrices
        B_dict: Dictionary mapping parameter names to equality constraint matrices
        Q_dict: Dictionary mapping parameter names to first order objective vector
        ori_param_size_dict: Dictionary of original parameter sizes
    
    Returns:
        PyTorch autograd function for computing gradients
    """
    class _apQPLayerFnFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *param_list):
            """Forward pass - stores values needed for backward pass.
            
            Args:
                param_list: List of parameter tensors (dummy inputs since forward pass 
                          already computed)
                
            Returns:
                Tensor of optimal objective values
            """
            # Save values needed for backward pass
            ctx.H_dict = H_dict
            ctx.B_dict = B_dict
            ctx.Q_dict = Q_dict
            ctx.dual_ineq_batch = dual_ineq_batch
            ctx.dual_eq_batch = dual_eq_batch
            ctx.ori_param_size_dict = ori_param_size_dict
            ctx.ori_param_shape_dict = ori_param_shape_dict
            
            return torch.tensor(optimal_value_batch)
        
        @staticmethod
        def backward(ctx, *grad_output):
            """Backward pass - computes parameter gradients.
            
            Args:
                grad_output: Gradient of loss (after this layer) with respect to outputs
                
            Returns:
                Tuple of gradients for each parameter
            """
            # Get saved values
            dual_ineq_batch = ctx.dual_ineq_batch  # (batch_size, n_ineq)
            dual_eq_batch = ctx.dual_eq_batch      # (batch_size, n_eq)
            H_dict = ctx.H_dict
            B_dict = ctx.B_dict
            Q_dict = ctx.Q_dict
            ori_param_size_dict = ctx.ori_param_size_dict
            ori_param_shape_dict = ctx.ori_param_shape_dict
            
            # Compute gradients for each parameter
            grad_list = []
            for param_name, param_size in ori_param_size_dict.items():
                grad_flat = torch.einsum(
                    "b, bj->bj",
                    grad_output[0], 
                    torch.as_tensor(
                        -dual_ineq_batch @ H_dict[param_name] - dual_eq_batch @ B_dict[param_name] + optimal_primal_batch @ Q_dict[param_name],
                        dtype=grad_output[0].dtype,
                        device=grad_output[0].device,
                    ),
                )
                param_shape = ori_param_shape_dict[param_name]
                if len(param_shape) == 0:
                    grad_list.append(grad_flat[:, 0])
                elif len(param_shape) == 1:
                    grad_list.append(grad_flat)
                else:
                    grad_np = grad_flat.detach().cpu().numpy()
                    grad_reshaped = np.stack(
                        [grad_np[i].reshape(param_shape, order="F") for i in range(grad_np.shape[0])],
                        axis=0,
                    )
                    grad_list.append(
                        torch.as_tensor(
                            grad_reshaped,
                            dtype=grad_output[0].dtype,
                            device=grad_output[0].device,
                        )
                    )
            
            return tuple(grad_list)

    return _apQPLayerFnFn.apply
