"""
Layer: take the full differentiation of the solution map
"""
import torch
from .value_layer import ValueFuncLayer
from ..utils import get_default_solver_args
import numpy as np
from scipy.sparse import bmat, diags
from scipy.sparse.linalg import lsqr, minres, spsolve
from multiprocessing import get_context
import warnings

class Layer(ValueFuncLayer):
    
    def _summarize_results_layer(self, results: list, param_dict_numpy: dict, 
                          act_ineq_tol: float, act_ineq_tol_rel: float):
        
        # Also return the active inequality constraints per sample
        
        (x_batch, dual_eq_batch, dual_ineq_batch, 
         optimal_value_batch, internal_soln_batch, time_batch) = self._summarize_results(results)
        
        # determine the active inequality constraints
        Gx = self.prob_data["G"] @ x_batch.T # (n_ineq, batch_size)
        h = self.prob_data["h"][:, None].copy()
        for H_key, H_value in self.prob_data["H"].items():
            h = h + H_value @ param_dict_numpy[H_key].T  # h += H_i y_i (n_ineq, batch_size)
        
        batch_size = len(results)
        active_ineq_idx_list = [
            np.where(np.abs(Gx[:, i] - h[:, i]) <= np.maximum(
                                                            act_ineq_tol, 
                                                            act_ineq_tol_rel * (1+np.abs(h[:, i]))
                                                        )
                                                    )[0] for i in range(batch_size)]
        
        return (x_batch, dual_eq_batch, dual_ineq_batch, 
                optimal_value_batch, internal_soln_batch, time_batch,
                active_ineq_idx_list, Gx, h)
    
    def forward(self,
                param_dict: dict,
                idx_list: list=None,
                warm_start: bool = False,
                update: bool = False,
                solver: str = "OSQP",
                n_cores: int = 1,
                verbose: bool = False,
                solver_args: dict = {},
                # new for layer
                act_ineq_tol: float = 1e-4, 
                act_ineq_tol_rel: float = 1e-5,
                reduced_kkt: bool = False, 
                mode: str = None,
                ):
        
        # forward to solve
        (results, solution_cache_list, 
         batch_size, param_list_tensor, param_dict_numpy) = self.forward_solve(param_dict, 
                                                             idx_list, 
                                                             warm_start, 
                                                             update, 
                                                             solver, 
                                                             n_cores, 
                                                             verbose, 
                                                             solver_args
                                                             )
        
        # summarize the results
        (x_batch, dual_eq_batch, dual_ineq_batch, 
         optimal_value_batch, internal_soln_batch, time_batch,
         active_ineq_idx_list, Gx, h) = self._summarize_results_layer(results, param_dict_numpy, 
                                                                       act_ineq_tol, act_ineq_tol_rel)
         
        # update solution cache
        self._update_solution_cache(solution_cache_list, warm_start, solver, 
                                    batch_size, idx_list, internal_soln_batch)
        
        # Automatic mode selection for the adjoint system
        if mode is None:
            if reduced_kkt:
                mode = "minres"
            else:
                mode = "lsqr"
        
        # Exception handling
        elif mode == "minres" and not reduced_kkt:
            raise ValueError("minres mode is only supported for reduced KKT system.")
        elif mode == "lsqr" and reduced_kkt:
            warnings.warn("For reduced_KKT system, minres is recommended.")
        
        # Differentiation layer
        autograd_func = _apQPLayerFn(
                    primal_batch = x_batch,  # (batch_size, x_dim)
                    dual_ineq_batch = dual_ineq_batch,  # (batch_size, n_ineq)
                    h_batch = h.T,  # (n_ineq, batch_size)
                    active_ineq_idx_list_per_sample = active_ineq_idx_list,  # list of the index of the active inequality constraints of each sample
                    prob_data = self.prob_data,  # the problem data
                    ori_var_size_dict = self.ori_var_size_dict,  # the size of the original variables: used to recover the primal variable into dictionary
                    standard_var_size_dict = self.standard_var_size_dict,  # the size of the standard variables: used to recover the primal variable into dictionary
                    reduced_kkt = reduced_kkt,  # whether to use the reduced KKT system
                    n_cores = n_cores,
                    mode = mode,
                    pool = self.backward_pool
                        )
        
        primal_list_per_var_tensor = autograd_func(*param_list_tensor)  
        
        # Recover the primal variable for the original problem
        primal_list_per_var_dict = {}
        for idx, key in enumerate(self.ori_var_size_dict.keys()):
            primal_list_per_var_dict[key] = primal_list_per_var_tensor[idx]
        
        return primal_list_per_var_dict, dual_eq_batch, dual_ineq_batch, internal_soln_batch, time_batch
        
def _apQPLayerFn(primal_batch, 
                dual_ineq_batch,
                h_batch,
                active_ineq_idx_list_per_sample, 
                prob_data,
                ori_var_size_dict,
                standard_var_size_dict,
                reduced_kkt: bool,
                n_cores: int,
                mode: str,
                pool):
    
    """
    Define the autograd function for the ValueFuncLayer.
    
    Args:
        primal_batch: Batch of primal variables
        dual_ineq_batch: Batch of dual variables for inequality constraints  
        h_batch: Batch of right-hand side of inequality constraints
        active_ineq_idx_list_per_sample: List of indices of the active inequality constraints of each sample
        prob_data: Problem data
        ori_var_size_dict: Dictionary of original variable sizes
        standard_var_size_dict: Dictionary of standard variable sizes (may contain dummy variables)
        reduced_kkt: Whether to use the reduced KKT system
        n_cores: Number of cores to use
        mode: The method to use to solve the adjoint system, default is None. 
            Choose from 
                - "lsqr": least squares method
                - "spsolve": sparse solver,
                - "minres": minimum residual method
    Returns:
        PyTorch autograd function for computing gradients
    """
    
    # the forward method only accepts list input and output
    # param_list = [params for params in param_batch_dict.values()]
    
    
    class _apQPLayerFnFn(torch.autograd.Function):
        
        """
        forward pass:
            - input: list of parameters in tensor (to take the gradient on)
            - output: list of primal variables in tensor
        """
        
        @staticmethod
        def forward(ctx, *param_list):
            """
            Forward pass
            args:
                - param_list: list of parameters. 
                    This is a dummy parameter as the forward pass has been computed in the layer's forward pass.
                    This allows us to use reuse the cache of the oprtimization solver.
            return:
                - x_list: list of primal variables
            """
            ctx.active_ineq_idx_list_per_sample = active_ineq_idx_list_per_sample
            ctx.prob_data = prob_data
            ctx.standard_var_size_dict = standard_var_size_dict
            ctx.reduced_kkt = reduced_kkt
            ctx.batch_size = len(active_ineq_idx_list_per_sample)
            ctx.n_cores = n_cores
            ctx.primal_batch = primal_batch
            ctx.dual_ineq_batch = dual_ineq_batch
            ctx.h_batch = h_batch
            ctx.mode = mode
            ctx.pool = pool
            # convert to torch tensor
            # numpy_dtype = primal_batch.dtype
            primal_batch_tensor = torch.from_numpy(primal_batch).to(dtype=param_list[0].dtype)
            
            # recover the primal variable for the original problem
            dim = 0
            primal_list_per_var_tensor = []
            for key, size in standard_var_size_dict.items():
                # ! the sequence is consistent
                if key in ori_var_size_dict:
                    # only recover the original variables
                    primal_list_per_var_tensor.append(primal_batch_tensor[:, dim:dim+size])
                dim += size
            
            ctx.dtype = primal_batch_tensor.dtype
            
            # each element is a tensor of the primal variable batch for a given variable name
            # ((batch_size, dim_1), (batch_size, dim_2), ...)
            return tuple(primal_list_per_var_tensor)  # it does not allow dictionary output
        
        @staticmethod
        def backward(ctx, *grad_output):
            """
            backward pass
            ! grad_output is a tuple of solution, e.g. ((batch_size,dim_1), (batch_size,dim_2), ...)
            match with the output of the forward pass
            """
            # Get saved tensors from context
            active_ineq_idx_list_per_sample = ctx.active_ineq_idx_list_per_sample
            prob_data = ctx.prob_data
            reduced_kkt = ctx.reduced_kkt
            batch_size = ctx.batch_size
            n_cores = ctx.n_cores
            primal_batch = ctx.primal_batch
            dual_ineq_batch = ctx.dual_ineq_batch
            h_batch = ctx.h_batch
            dtype = ctx.dtype
            mode = ctx.mode
            pool = ctx.pool
            # concatenate the grad_output
            grad_output_tensor = torch.cat(grad_output, dim=1) # (batch_size, sum(dim_i))
            
            grad_args = [(grad_output_tensor[i],       
                          primal_batch[i],
                          dual_ineq_batch[i],         
                          active_ineq_idx_list_per_sample[i],
                          h_batch[i],
                          reduced_kkt,
                          mode)
                        for i in range(batch_size)]
            
            if n_cores == 1 or pool is None:
                global _GLOBAL_PROB_DATA
                _GLOBAL_PROB_DATA = prob_data
                grad_params_list = [_compute_adjoint(arg) for arg in grad_args]
            else:
                grad_params_list = pool.map(
                    _compute_adjoint,
                    grad_args,
                    chunksize=max(1, len(grad_args)//(4*n_cores))
                )
                
            # Combine gradients across batch dimension
            combined_grads = {}
            param_keys = grad_params_list[0].keys()
            
            for key in param_keys:
                # Stack gradients for each parameter across batch dimension
                combined_grads[key] = torch.from_numpy(
                    np.stack([grad_params[key] for grad_params in grad_params_list])).to(dtype = dtype)
            
            # Return gradients in the same order as input parameters
            grad_list = [combined_grads[key] for key in prob_data['H'].keys()]
            
            return tuple(grad_list)

    return _apQPLayerFnFn.apply

def _compute_adjoint(args: tuple) -> dict:
    """
    Compute the adjoint vector using the optimization method for a SINGLE sample.
    
    To be used in parallel backward pass.

    Args:
        args (tuple): Contains gradient vector, primal variable, dual variable of inequality constraints,
                      indices of active inequality constraints, right-hand side of inequality constraints,
                      problem data, and reduced KKT flag.

    Returns:
        dict: Gradient of the parameters.
    """
    
    # g: gradient vector after the DiffOpt layer
    g, primal, dual_ineq, active_ineq_idx, h, reduced_kkt, mode = args
    prob_data = _GLOBAL_PROB_DATA # todo: check this
    
    P = prob_data["P"]  # P A G are sparse matrices
    A = prob_data["A"]
    G = prob_data["G"]
    
    if not reduced_kkt:
        # full KKT system
        K = bmat([
            [P, A.T, G.T],
            [A, None, None],
            [diags(dual_ineq) @ G, None, np.diag(G@primal - h)]
        ]).T # ! asymmetric case: requires transpose
        
    else:
        # reduced KKT system
        G_act = G[active_ineq_idx, :]
        H_act_dict = {key: value[active_ineq_idx, :] for key, value in prob_data["H"].items()}
        
        # if np.sum(P) != 0:
        if P.nnz:
            K = bmat([
                [P, A.T, G_act.T],
                [A, None, None],
                [G_act, None, None]
            ]) # ! symmetric case: no transpose
        else:
            K = bmat([[A], [G_act]]).T
        
    # Add zeros in g (for the dual variables) to match the size of K
    g_ = np.zeros(K.shape[1])
    g_[:len(g)] = g
    
    if not P.nnz and reduced_kkt:
        adjoint = lsqr(K.tocsc(), g, show = False)[0]
        adjoint = np.concatenate([np.zeros(P.shape[0]), adjoint])
    
    else:
        if mode == "lsqr":
            adjoint = lsqr(K.tocsc(), g_, show = False)[0]
        elif mode == "spsolve":
            adjoint = spsolve(K.tocsc(), g_)
        elif mode == "minres":
            adjoint = minres(K.tocsc(), g_, show = False, rtol = 1e-9)[0]
    
    # obtain the gradient of each parameter index by parameter name
    grad_params = {}
    
    for key, value in prob_data["H"].items():
        if not reduced_kkt:
            # D = [-Q_i; B_i, diag(lambda)@H_i]
            D = bmat(
                [
                    [-prob_data['Q'][key]],
                    [prob_data['B'][key]],
                    [diags(dual_ineq) @ value]
                ]
            )
        else:
            # D = [-Q_i; Bi; H_act_i]
            D = bmat(
                [
                    [-prob_data['Q'][key]],
                    [prob_data['B'][key]],
                    [H_act_dict[key]]
                ]
            )
        grad_params[key] = D.T @ adjoint
    
    return grad_params
        
        