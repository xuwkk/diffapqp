"""
Layer: differentiates the optimizer solution map x*(theta).
"""
import torch
from . import value_layer as value_layer_module
from .value_layer import ValueFuncLayer
from .solve_result import LayerSolveSummary
from ..utils import flatten_fortran_torch_batch, unflatten_fortran_torch_batch
import numpy as np
from scipy.sparse import bmat, diags
from scipy.sparse.linalg import lsqr, minres, spsolve
import warnings
from multiprocessing.pool import ThreadPool

class Layer(ValueFuncLayer):
    
    def _build_solution_summary(self, results: list, param_dict_numpy: dict,
                                canon_time: float, solve_time: float,
                                act_ineq_tol: float, act_ineq_tol_rel: float) -> LayerSolveSummary:
        
        # Reuse the ValueFuncLayer solve path, then identify active inequalities
        # needed by the reduced-KKT adjoint option.
        
        (x_batch, dual_eq_batch, dual_ineq_batch,
         _, internal_soln_batch, time_batch) = self._summarize_results(
             results, canon_time, solve_time
         )
        
        # Standard-form inequality constraints: Gx <= h + sum_i H_i theta_i.
        Gx = self.prob_data["G"] @ x_batch.T # (n_ineq, batch_size)
        h = self.prob_data["h"][:, None].copy()
        for H_key, H_value in self.prob_data["H"].items():
            h = h + H_value @ param_dict_numpy[H_key].T  # h += H_i y_i (n_ineq, batch_size)
        
        batch_size = len(results)
        # Per-sample active inequality indices. The relative tolerance keeps the
        # test scale-aware when right-hand sides have different magnitudes.
        active_ineq_idx_list = [
            np.where(np.abs(Gx[:, i] - h[:, i]) <= np.maximum(
                                                            act_ineq_tol, 
                                                            act_ineq_tol_rel * (1+np.abs(h[:, i]))
                                                        )
                                                    )[0] for i in range(batch_size)]
        
        return LayerSolveSummary(
            primal=x_batch,
            dual_eq=dual_eq_batch,
            dual_ineq=dual_ineq_batch,
            raw_solutions=internal_soln_batch,
            timing=time_batch,
            active_ineq_indices=active_ineq_idx_list,
            inequality_rhs=h,
        )
    
    def forward(self,
                param_dict: dict,
                idx_list: list=None,
                warm_start: bool = False,
                update: bool = False,
                solver: str = "OSQP",
                verbose: bool = False,
                solver_args: dict = {},
                act_ineq_tol: float = 1e-4, 
                act_ineq_tol_rel: float = 1e-5,
                reduced_kkt: bool = False, 
                mode: str = None,
                mode_args: dict = {}
                ):
        
        # `mode=None` chooses a solver based on the KKT system:
        # - reduced KKT is symmetric, so MINRES is a natural iterative default;
        # - full complementarity KKT is generally nonsymmetric, so direct sparse
        #   solve is the more accurate default for medium-size systems.
        # pass the mode_args to the solver

        (results, solution_cache_list, 
         batch_size, param_list_tensor, param_dict_numpy,
         canon_time, solve_time) = self.forward_solve(param_dict, 
                                                             idx_list, 
                                                             warm_start, 
                                                             update, 
                                                             solver, 
                                                             verbose, 
                                                             solver_args
                                                             )
        
        summary = self._build_solution_summary(
            results,
            param_dict_numpy,
            canon_time,
            solve_time,
            act_ineq_tol,
            act_ineq_tol_rel,
        )
         
        # Keep warm-start vectors for solvers with the custom CVXPY warm-start API.
        if warm_start and solver.upper() in self._modified_solver_list:
            self._update_solution_cache(solver, batch_size, idx_list, summary.raw_solutions)
        
        # Automatic mode selection for the adjoint system.
        if mode is None:
            if reduced_kkt:
                mode = "minres"
            else:
                mode = "spsolve"
        elif mode == "minres" and not reduced_kkt:
            raise ValueError("minres mode is only supported for reduced KKT system.")
        elif mode == "lsqr" and reduced_kkt:
            warnings.warn("For the reduced KKT system, minres is usually preferred.")
        
        # Wrap the already-solved primal variables in a custom autograd function.
        autograd_func = _SolutionMapAutogradFn(
            primal_batch=summary.primal,
            dual_ineq_batch=summary.dual_ineq,
            # _compute_adjoint expects one RHS vector per sample.
            h_batch=summary.inequality_rhs.T,
            active_ineq_idx_list_per_sample=summary.active_ineq_indices,
            prob_data=self.prob_data,
            ori_var_size_dict=self.ori_var_size_dict,
            ori_var_shape_dict=self.ori_var_shape_dict,
            ori_param_shape_dict=self.ori_param_shape_dict,
            param_keys=list(self.ori_param_shape_dict.keys()),
            standard_var_size_dict=self.standard_var_size_dict,
            reduced_kkt=reduced_kkt,
            mode=mode,
            mode_args=mode_args,
            pool=self.backward_pool,
            max_n_cores=self.max_n_cores,
        )
        
        primal_list_per_var_tensor = autograd_func(*param_list_tensor)  
        
        # Autograd Functions cannot return dictionaries, so rebuild the public
        # variable-name dictionary here.
        primal_list_per_var_dict = {}
        for idx, key in enumerate(self.ori_var_size_dict.keys()):
            primal_list_per_var_dict[key] = primal_list_per_var_tensor[idx]
        
        return primal_list_per_var_dict, summary.dual_eq, summary.dual_ineq, summary.raw_solutions, summary.timing
        
def _SolutionMapAutogradFn(primal_batch,
                           dual_ineq_batch,
                           h_batch,
                           active_ineq_idx_list_per_sample,
                           prob_data,
                           ori_var_size_dict,
                           ori_var_shape_dict,
                           ori_param_shape_dict,
                           param_keys,
                           standard_var_size_dict,
                           reduced_kkt: bool,
                           mode: str,
                           mode_args: dict,
                           max_n_cores: int,
                           pool: ThreadPool):
    
    """
    Define the custom autograd function for the solution-map Layer.
    
    Args:
        primal_batch: Batch of primal variables
        dual_ineq_batch: Batch of dual variables for inequality constraints  
        h_batch: Batch of right-hand side of inequality constraints
        active_ineq_idx_list_per_sample: List of array of indices of 
                    the active inequality constraints of each sample
        prob_data: Problem data
        ori_var_size_dict: Dictionary of original variable sizes
        ori_var_shape_dict: Dictionary of original variable shapes
        ori_param_shape_dict: Dictionary of original parameter shapes
        param_keys: Parameter names in the same order as the autograd inputs
        standard_var_size_dict: Dictionary of standard-form variable sizes.
        mode: The method to use to solve the adjoint system, default is None. 
            Choose from 
                - "lsqr": least squares method
                - "spsolve": sparse solver,
                - "minres": minimum residual method
        mode_args: Dictionary of arguments for the solver
        max_n_cores: Maximum number of cores to use
        pool: Thread pool for backward pass
    Returns:
        PyTorch autograd function for computing gradients
    """
    
    class _SolutionMapAutogradFnFn(torch.autograd.Function):
        
        """
        The forward signature seen by PyTorch is:
            parameters -> original-shaped primal decision variables.
        """
        
        @staticmethod
        def forward(ctx, *param_list):
            """
            Forward pass
            args:
                - param_list: original problem parameters. The optimization has
                    already been solved before this Function is called; these
                    inputs define the autograd dependency.
            return:
                - x_list: list of primal variables
            """
            ctx.active_ineq_idx_list_per_sample = active_ineq_idx_list_per_sample
            ctx.prob_data = prob_data
            ctx.standard_var_size_dict = standard_var_size_dict
            ctx.ori_var_shape_dict = ori_var_shape_dict
            ctx.ori_param_shape_dict = ori_param_shape_dict
            ctx.param_keys = param_keys
            ctx.reduced_kkt = reduced_kkt
            ctx.batch_size = len(active_ineq_idx_list_per_sample)
            ctx.max_n_cores = max_n_cores
            ctx.primal_batch = primal_batch
            ctx.dual_ineq_batch = dual_ineq_batch
            ctx.h_batch = h_batch
            ctx.mode = mode
            ctx.mode_args = mode_args
            ctx.pool = pool
            # Convert the precomputed NumPy solution to a tensor with the same
            # dtype as the differentiable parameter inputs.
            primal_batch_tensor = torch.from_numpy(primal_batch).to(dtype=param_list[0].dtype)
            
            # Recover original CVXPY variable shapes. CVXPY vectorizes matrices
            # in column-major order, so the shared helper reverses that layout.
            dim = 0
            primal_list_per_var_tensor = []
            output_var_keys = []
            for key, size in standard_var_size_dict.items():
                # The standard-form variable order matches the canonicalized data.
                if key in ori_var_size_dict:
                    # Only expose original user variables.
                    x_slice = primal_batch_tensor[:, dim:dim+size]
                    primal_list_per_var_tensor.append(
                        unflatten_fortran_torch_batch(x_slice, ori_var_shape_dict[key])
                    )
                    output_var_keys.append(key)
                dim += size
            
            ctx.dtype = primal_batch_tensor.dtype
            ctx.output_var_keys = output_var_keys
            
            # Each returned tensor has shape (batch_size, *original_variable_shape).
            return tuple(primal_list_per_var_tensor)  # it does not allow dictionary output
        
        @staticmethod
        def backward(ctx, *grad_output):
            """
            backward pass
            `grad_output` has the same shapes as the original decision-variable
            tensors returned by forward. We flatten them back to the standard
            CVXPY variable order before solving the adjoint system.
            """
            # Retrieve cached solve data and shape metadata.
            active_ineq_idx_list_per_sample = ctx.active_ineq_idx_list_per_sample
            prob_data = ctx.prob_data
            reduced_kkt = ctx.reduced_kkt
            batch_size = ctx.batch_size
            max_n_cores = ctx.max_n_cores
            primal_batch = ctx.primal_batch
            dual_ineq_batch = ctx.dual_ineq_batch
            h_batch = ctx.h_batch
            dtype = ctx.dtype
            mode = ctx.mode
            mode_args = ctx.mode_args
            pool = ctx.pool
            ori_var_shape_dict = ctx.ori_var_shape_dict
            ori_param_shape_dict = ctx.ori_param_shape_dict
            param_keys = ctx.param_keys
            output_var_keys = ctx.output_var_keys
            # Flatten shaped decision-variable gradients back to the standard
            # CVXPY column-major order expected by the adjoint KKT solve.
            grad_output_flat = [
                flatten_fortran_torch_batch(grad, ori_var_shape_dict[key])
                for grad, key in zip(grad_output, output_var_keys)
            ]
            grad_output_tensor = torch.cat(grad_output_flat, dim=1) # (batch_size, sum(dim_i))
            grad_output_numpy = grad_output_tensor.detach().cpu().numpy()
            
            grad_args = [(grad_output_numpy[i],
                          primal_batch[i],
                          dual_ineq_batch[i],         
                          active_ineq_idx_list_per_sample[i],
                          h_batch[i],
                          reduced_kkt,
                          mode,
                          mode_args)
                        for i in range(batch_size)]
            
            # Store problem data in this module for serial execution. Parallel
            # workers get the same data from ValueFuncLayer's pool initializer.
            global _GLOBAL_PROB_DATA
            _GLOBAL_PROB_DATA = prob_data
            
            if max_n_cores == 1 or pool is None:
                grad_params_list = [_compute_adjoint(arg) for arg in grad_args]
            else:
                grad_params_list = pool.map(
                    _compute_adjoint,
                    grad_args,
                    # Control how many samples are handed to each worker.
                    chunksize=max(1, len(grad_args)//(4*max_n_cores))
                )
                
            # Combine gradients across batch dimension
            combined_grads = {}
            grad_param_keys = grad_params_list[0].keys()
            
            for key in grad_param_keys:
                # Stack gradients for each parameter across batch dimension
                combined_grads[key] = torch.from_numpy(
                    np.stack([grad_params[key] for grad_params in grad_params_list])).to(dtype = dtype)
            
            # Return gradients in the same order as input parameters
            grad_list = [
                unflatten_fortran_torch_batch(combined_grads[key], ori_param_shape_dict[key])
                for key in param_keys
            ]
            
            return tuple(grad_list)

    return _SolutionMapAutogradFnFn.apply

def _compute_adjoint(args: tuple) -> dict:
    """
    Compute one sample's adjoint vector and parameter gradients.
    
    To be used in parallel backward pass.

    Args:
        args: Gradient wrt the primal solution, primal solution, inequality
            duals, active inequality indices, inequality RHS, reduced-KKT flag,
            adjoint linear-solver mode, and solver-specific mode kwargs.

    Returns:
        dict: Gradient of the parameters.
    """
    
    # g is dL/dx in the flattened standard-form variable order.
    g, primal, dual_ineq, active_ineq_idx, h, reduced_kkt, mode, mode_args = args
    mode_args = {} if mode_args is None else dict(mode_args)
    try:
        prob_data = _GLOBAL_PROB_DATA
    except NameError:
        # The backward process pool is initialized by ValueFuncLayer, so worker
        # globals live in value_layer.py rather than this module.
        prob_data = value_layer_module._GLOBAL_PROB_DATA
    
    # P, A, and G are sparse standard-form matrices.
    P = prob_data["P"]
    A = prob_data["A"]
    G = prob_data["G"]
    
    if not reduced_kkt:
        # Full complementarity KKT system. This is generally nonsymmetric and
        # can be ill-conditioned when slacks or duals are close to zero.
        K = bmat([
            [P, A.T, G.T],
            [A, None, None],
            [diags(dual_ineq) @ G, None, diags(G @ primal - h)]
        ]).T
        
    else:
        # Reduced active-set KKT system. For QPs this is symmetric and avoids
        # inactive complementarity rows.
        G_act = G[active_ineq_idx, :]
        H_act_dict = {key: value[active_ineq_idx, :] for key, value in prob_data["H"].items()}
        
        if P.nnz:
            K = bmat([
                [P, A.T, G_act.T],
                [A, None, None],
                [G_act, None, None]
            ])
        else:
            # LP special case: with P = 0, solve the rectangular active
            # constraint system for dual adjoints, then pad the missing primal
            # adjoint block below.
            K = bmat([[A], [G_act]]).T
        
    # Add zeros for dual-adjoint components so the RHS matches the KKT unknowns.
    g_ = np.zeros(K.shape[1])
    g_[:len(g)] = g
    
    if not P.nnz and reduced_kkt:
        lsqr_args = {"show": False, "iter_lim": 100000}
        lsqr_args.update(mode_args)
        adjoint = lsqr(K.tocsc(), g, **lsqr_args)[0]
        # Restore the common [primal; equality-dual; inequality-dual] layout.
        adjoint = np.concatenate([np.zeros(P.shape[0]), adjoint])
    
    else:
        if mode == "lsqr":
            # LSQR can be slow or inaccurate on poorly scaled full KKT systems;
            # use it as an iterative fallback when direct solves are too costly.
            lsqr_args = {"show": False, "atol": 1e-9, "btol": 1e-9, "iter_lim": 100000}
            lsqr_args.update(mode_args)
            adjoint = lsqr(K.tocsc(), g_, **lsqr_args)[0]
        elif mode == "spsolve":
            adjoint = spsolve(K.tocsc(), g_, **mode_args)
        elif mode == "minres":
            minres_args = {"show": False, "rtol": 1e-9}
            minres_args.update(mode_args)
            adjoint = minres(K.tocsc(), g_, **minres_args)[0]
    
    # Convert the adjoint vector into gradients for each canonical parameter.
    grad_params = {}
    
    for key, value in prob_data["H"].items():
        if not reduced_kkt:
            # Full KKT data derivative: D_i = [-Q_i; B_i; diag(lambda) H_i].
            D = bmat(
                [
                    [-prob_data['Q'][key]],
                    [prob_data['B'][key]],
                    [diags(dual_ineq) @ value]
                ]
            )
        else:
            # Reduced KKT data derivative: D_i = [-Q_i; B_i; H_active_i].
            D = bmat(
                [
                    [-prob_data['Q'][key]],
                    [prob_data['B'][key]],
                    [H_act_dict[key]]
                ]
            )
        grad_params[key] = D.T @ adjoint
    
    return grad_params
        
        
