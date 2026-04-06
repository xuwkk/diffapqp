"""
Test diffenentiable optimization
"""

import torch
from lapso import ValueFuncLayer
import cvxpy as cp
import numpy as np
from cvxpylayers.torch import CvxpyLayer

from helper import return_problem, solve_by_cvxpy, solve_by_cvxpylayers, solve_by_valuelayers

if __name__ == "__main__":
    
    # solve by cvxpy
    prob, P, q, h, b, q_modified, b_modified, h_modified = return_problem()
    
    param_value_dict = {'q': q, 'h': h, 'b': b}
    solution = solve_by_cvxpy(prob, param_value_dict, solver="OSQP")
    
    # solve by cvxpylayers
    prob, P, q, h, b, q_modified, b_modified, h_modified = return_problem()
    loss, param_value_list = solve_by_cvxpylayers(prob, {'q': q, 'h': h, 'b': b}, P, q)

    # solve by value layer
    prob, P, q, h, b, q_modified, b_modified, h_modified = return_problem()
    optimal_value_batch, soln_dict_valuelayers, internal_soln_batch, time_batch = solve_by_valuelayers(prob, {'q': q, 'h': h, 'b': b})
    