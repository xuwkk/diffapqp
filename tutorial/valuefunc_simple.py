"""
User-friendly tutorial: original CVXPY problem -> standardized form.

Run from repo root:
    python tutorial/user_friendly_tutorial.py
"""

from __future__ import annotations

import pathlib
import sys

import cvxpy as cp
import numpy as np

# Ensure local imports work when running this file directly.
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lapso.utils import return_standard_form_in_cvxpy


def _to_std_param_value(value):
    """Map original parameter value to standardized parameter vector."""
    arr = np.asarray(value)
    if arr.ndim == 0:
        return np.array([arr.item()])
    if arr.ndim == 1:
        return arr
    return arr.reshape(-1, order="F")


def _try_compare_with_cvxpylayers(prob, x_var, q_param, b_param, values, ref_value, ref_x):
    """Optional comparison against cvxpylayers output and backward gradients."""
    print("\n== Step 6: Compare with cvxpylayers (optional) ==")
    try:
        import torch
        from cvxpylayers.torch import CvxpyLayer
        from lapso.diffapqp.value_layer import ValueFuncLayer
    except Exception:
        print("Skipped: cvxpylayers/torch (or ValueFuncLayer deps) is not available.")
        return

    layer = CvxpyLayer(prob, parameters=[q_param, b_param], variables=[x_var])

    q_t = torch.tensor(values["q"], dtype=torch.float32).unsqueeze(0)
    b_t = torch.tensor(values["b"], dtype=torch.float32).unsqueeze(0)
    x_sol, = layer(q_t, b_t)
    x_np = x_sol.detach().cpu().numpy()[0]
    obj_val = 0.5 * float(np.dot(x_np, x_np)) + float(np.dot(values["q"], x_np))
    print("cvxpylayers objective:", obj_val)
    np.testing.assert_allclose(obj_val, ref_value, rtol=1e-3, atol=5e-5)
    np.testing.assert_allclose(x_np, ref_x, rtol=1e-3, atol=2e-4)
    print("cvxpylayers check: PASS")

    print("\n== Step 7: Compare backward gradients (ValueFuncLayer vs cvxpylayers) ==")
    # ValueFuncLayer backward on value function.
    vf_layer = ValueFuncLayer(prob, max_n_cores=1)
    q_vf = torch.tensor([[values["q"][0], values["q"][1]]], dtype=torch.float32, requires_grad=True)
    b_vf = torch.tensor([[values["b"][0]]], dtype=torch.float32, requires_grad=True)
    vf_value_batch, *_ = vf_layer(
        {"q": q_vf, "b": b_vf},
        idx_list=[0],
        warm_start=False,
        update=False,
        solver="OSQP",
        n_cores=1,
    )
    vf_value = vf_value_batch.sum()
    vf_value.backward()
    grad_q_vf = q_vf.grad.detach().cpu().numpy()[0]
    grad_b_vf = b_vf.grad.detach().cpu().numpy()[0]

    # cvxpylayers backward on value function built from returned primal solution.
    q_cvx = torch.tensor(values["q"], dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    b_cvx = torch.tensor(values["b"], dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    x_sol, = layer(q_cvx, b_cvx)
    cvx_value = 0.5 * (x_sol ** 2).sum(dim=1) + (q_cvx * x_sol).sum(dim=1)
    cvx_value.sum().backward()
    grad_q_cvx = q_cvx.grad.detach().cpu().numpy()[0]
    grad_b_cvx = b_cvx.grad.detach().cpu().numpy()[0]

    np.testing.assert_allclose(grad_q_vf, grad_q_cvx, rtol=1e-2, atol=2e-3)
    np.testing.assert_allclose(grad_b_vf, grad_b_cvx, rtol=1e-2, atol=2e-3)
    print("Backward gradient check: PASS")


def main():
    print("== Step 1: Build an original parametric QP ==")
    x = cp.Variable(2)
    q = cp.Parameter(2, name="q")
    b = cp.Parameter(1, name="b")

    objective = cp.Minimize(0.5 * cp.sum_squares(x) + q @ x)
    constraints = [cp.sum(x) == b, x >= 0]
    prob = cp.Problem(objective, constraints)

    print("Variables:", [v.name() for v in prob.variables()])
    print("Parameters:", [p.name() for p in prob.parameters()])

    print("\n== Step 2: Convert to standardized problem ==")
    std_prob, var_size_dict, prob_data = return_standard_form_in_cvxpy(
        prob, sparse=False, canonicalize_solver="OSQP"
    )
    print("Standardized variable sizes:", var_size_dict)
    print("P shape:", prob_data["P"].shape, "| A shape:", prob_data["A"].shape, "| G shape:", prob_data["G"].shape)

    print("\n== Step 3: Assign parameter values ==")
    values = {"q": np.array([1.0, -0.5]), "b": np.array([1.2])}
    for name, value in values.items():
        prob.param_dict[name].value = value
        std_prob.param_dict[name].value = _to_std_param_value(value)
    print("Assigned:", {k: np.asarray(v).tolist() for k, v in values.items()})

    print("\n== Step 4: Solve both problems and compare ==")
    solve_kwargs = {"solver": cp.OSQP, "eps_abs": 1e-7, "eps_rel": 1e-7, "max_iter": 20000}
    prob.solve(**solve_kwargs)
    std_prob.solve(**solve_kwargs)

    print("Original status:", prob.status, "| value:", float(prob.value))
    print("Standardized status:", std_prob.status, "| value:", float(std_prob.value))
    np.testing.assert_allclose(prob.value, std_prob.value, rtol=1e-5, atol=1e-6)
    print("Value check: PASS")

    print("\n== Step 5: Inspect the standardized solution ==")
    x_std = std_prob.variables()[0].value
    print("x_std:", x_std)

    _try_compare_with_cvxpylayers(
        prob=prob,
        x_var=x,
        q_param=q,
        b_param=b,
        values=values,
        ref_value=float(prob.value),
        ref_x=np.array(x.value, copy=True),
    )

    print("\nTutorial completed successfully.")


if __name__ == "__main__":
    main()

