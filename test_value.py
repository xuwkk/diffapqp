import torch
from helper import (return_qp_data, return_cvxpy_problem, 
                    return_diffapqp_layers, return_cvxpylayers, quadratic_loss,
                    cos_sim)
from lapso.utils import get_default_solver_args
import numpy as np

if __name__ == "__main__":
    
    random_seed = 0
    dtype = "float64"
    
    # Changeable parameters
    size = "small"
    sparsity_ratio = 0.0
    batch_size = 10
    with_binary = False
    lr = 1e-2
    n_update = 2
    max_n_cores = batch_size
    solver_valuelayer = "SCS"
    solver_cvxpylayers = "SCS"
    
    solver_args_valuelayer = get_default_solver_args(solver_valuelayer)
    solver_args_cvxpylayers = get_default_solver_args(solver_cvxpylayers)
    solver_args_cvxpylayers["solve_method"] = solver_cvxpylayers
    idx_list = np.arange(batch_size)  # used for warm start in valuelayer
    
    """
    Test on cvxpylayers
    """
    print("Test on cvxpylayers")
    # Get data
    (P_numpy, q_batch, A_numpy, G_numpy, b_batch, h_batch, 
     P_sparse, A_sparse, G_sparse, x0_batch, perturb) = return_qp_data(size, sparsity_ratio, batch_size, random_seed, dtype = dtype)
    
    cvxpylayers_prob = return_cvxpylayers(P_sparse, A_sparse, G_sparse, with_binary = with_binary)
    x0_batch_tensor = torch.tensor(x0_batch, requires_grad = True)
    q_batch_tensor = torch.tensor(q_batch, requires_grad = False)
    
    cvxpylayers_grad_list = []
    cvxpylayers_primal_list = []
    cvxpylayers_dual_eq_list = []
    cvxpylayers_dual_ineq_list = []
    cvxpylayers_loss_list = []
    cvxpylayers_x0_batch_list = []
    
    for i in range(n_update):
        cvxpylayers_x0_batch_list.append(x0_batch_tensor.clone().detach())
        b_batch_tensor = x0_batch_tensor @ torch.tensor(A_numpy, requires_grad = False).T
        h_batch_tensor = x0_batch_tensor @ torch.tensor(G_numpy, requires_grad = False).T
        cvxpylayers_primal, cvxpylayers_dual_eq, cvxpylayers_dual_ineq = cvxpylayers_prob(b_batch_tensor, h_batch_tensor, q_batch_tensor,
                                           solver_args = solver_args_cvxpylayers)
        print(cvxpylayers_primal.shape, cvxpylayers_dual_eq.shape, cvxpylayers_dual_ineq.shape)
        
        cvxpylayers_primal_list.append(cvxpylayers_primal)
        cvxpylayers_dual_eq_list.append(cvxpylayers_dual_eq)
        cvxpylayers_dual_ineq_list.append(cvxpylayers_dual_ineq)
        
        cvxpylayers_loss_batch = quadratic_loss(cvxpylayers_primal, None, torch.tensor(P_numpy, requires_grad = False), 
                                          q_batch_tensor)
        cvxpylayers_loss_batch.sum().backward()
        grad = x0_batch_tensor.grad.clone()
        x0_batch_tensor.data -= lr * grad
        x0_batch_tensor.grad.zero_()
        cvxpylayers_grad_list.append(grad)
        cvxpylayers_loss_list.append(cvxpylayers_loss_batch.detach())
        
    """
    Test on value layer
    """
    print("Test on value layer")
    # Get data
    (P_numpy, q_batch, A_numpy, G_numpy, b_batch, h_batch, 
     P_sparse, A_sparse, G_sparse, x0_batch, perturb) = return_qp_data(size, sparsity_ratio, batch_size, random_seed, dtype = dtype)
    
    value_layer = return_diffapqp_layers(P_sparse, A_sparse, G_sparse, layer_type = "value", with_binary = with_binary,
                                         max_n_cores = max_n_cores)
    x0_batch_tensor = torch.tensor(x0_batch, requires_grad = True)
    
    valuelayer_grad_list = []
    valuelayer_primal_list = []
    valuelayer_dual_eq_list = []
    valuelayer_dual_ineq_list = []
    valuelayer_loss_list = []
    valuelayer_x0_batch_list = []
    
    for i in range(n_update):
        valuelayer_x0_batch_list.append(x0_batch_tensor.clone().detach())
        param_dict = {
            "param_b": x0_batch_tensor @ torch.tensor(A_numpy, requires_grad = False).T,
            "param_h": x0_batch_tensor @ torch.tensor(G_numpy, requires_grad = False).T,
            "param_q": torch.tensor(q_batch, requires_grad = False)
        }
        (valuelayer_value_batch, valuelayer_primal, valuelayer_dual_eq, valuelayer_dual_ineq, 
         valuelayer_internal, valuelayer_time) = value_layer(param_dict, 
                                                             idx_list = None, 
                                                             warm_start = False, 
                                                             update = False, 
                                                             solver = solver_valuelayer, 
                                                             n_cores = 1,
                                                             solver_args = solver_args_valuelayer)
        valuelayer_loss = valuelayer_value_batch.sum()
        valuelayer_loss.backward()
        grad = x0_batch_tensor.grad.clone()
        x0_batch_tensor.data -= lr * grad
        x0_batch_tensor.grad.zero_()
        
        # primal is in original form
        # dual_eq and dual_ineq are in standard form
        valuelayer_primal = [value for value in valuelayer_primal.values()]
        valuelayer_primal = torch.cat(valuelayer_primal, dim = 1)
        
        valuelayer_grad_list.append(grad)
        valuelayer_primal_list.append(valuelayer_primal)
        valuelayer_dual_eq_list.append(valuelayer_dual_eq)
        valuelayer_dual_ineq_list.append(valuelayer_dual_ineq)
        valuelayer_loss_list.append(valuelayer_value_batch.detach())
        # if i == 0:
        #     print("Internal time")
        #     print(valuelayer_time)
    
    """
    Test on layer
    """
    print("Test on layer")
    layer = return_diffapqp_layers(P_sparse, A_sparse, G_sparse, layer_type = "layer", with_binary = with_binary,
                                         max_n_cores = max_n_cores)
    x0_batch_tensor = torch.tensor(x0_batch, requires_grad = True)
    
    layer_grad_list = []
    layer_primal_list = []
    layer_dual_eq_list = []
    layer_dual_ineq_list = []
    layer_loss_list = []
    layer_x0_batch_list = []
    
    for i in range(n_update):
        layer_x0_batch_list.append(x0_batch_tensor.clone().detach())
        param_dict = {
            "param_b": x0_batch_tensor @ torch.tensor(A_numpy, requires_grad = False).T,
            "param_h": x0_batch_tensor @ torch.tensor(G_numpy, requires_grad = False).T,
            "param_q": torch.tensor(q_batch, requires_grad = False)
        }
        (layer_primal, layer_dual_eq, layer_dual_ineq, layer_internal, layer_time) = layer(param_dict, 
                                                             idx_list = None, 
                                                             warm_start = False, 
                                                             update = False, 
                                                             solver = solver_valuelayer, 
                                                             n_cores = 1,
                                                             mode = "spsolve",
                                                             solver_args = solver_args_valuelayer)
        layer_loss_batch = quadratic_loss(layer_primal['x'], None, torch.tensor(P_numpy, requires_grad = False), 
                                          q_batch_tensor)
        
        layer_loss = layer_loss_batch.sum()
        layer_loss.backward()
        grad = x0_batch_tensor.grad.clone()
        x0_batch_tensor.data -= lr * grad
        x0_batch_tensor.grad.zero_()
        
        layer_grad_list.append(grad)
        layer_primal_list.append(layer_primal)
        layer_dual_eq_list.append(layer_dual_eq)
        layer_dual_ineq_list.append(layer_dual_ineq)
        layer_loss_list.append(layer_loss_batch.detach())

    """
    Evalute the gradients
    """
    print("Loss norm difference")
    for i, (x, y, z) in enumerate(zip(cvxpylayers_loss_list, valuelayer_loss_list, layer_loss_list)):
        print(f"Iter. {i+1}: {torch.norm(x - y)}, {torch.norm(x - z)}")
    
    print("Gradient cosine similarity")
    for i, (x, y, z) in enumerate(zip(cvxpylayers_grad_list, valuelayer_grad_list, layer_grad_list)):
        print(f"Iter. {i+1}: {cos_sim(x, y)}, {cos_sim(x, z)}")
    
    exit()
    print("X0 norm difference")
    for i, (x, y, z) in enumerate(zip(cvxpylayers_x0_batch_list, valuelayer_x0_batch_list, layer_x0_batch_list)):
        print(f"Iter. {i+1}: {torch.norm(x - y, dim = 1)}, {torch.norm(x - z, dim = 1)}")
    
    exit()
    print("Solution norm difference")
    for i, (x, y) in enumerate(zip(cvxpylayers_primal_list, valuelayer_primal_list)):
        print(f"Iter. {i+1}: {torch.norm(x - y, dim = 1)}")
    print("Dual_eq norm difference")
    for i, (x, y) in enumerate(zip(cvxpylayers_dual_eq_list, valuelayer_dual_eq_list)):
        print(f"Iter. {i+1}: {torch.norm(x - y, dim = 1)}")
    print("Dual_ineq norm difference")
    for i, (x, y) in enumerate(zip(cvxpylayers_dual_ineq_list, valuelayer_dual_ineq_list)):
        # print(x[0, :10])
        # print(y[0, :10])
        print(f"Iter. {i+1}: {torch.norm(x - y, dim = 1)}")