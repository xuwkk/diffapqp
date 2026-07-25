"""
User-friendly tutorial: solution-map layer (`SolMapLayer`) quick start.

Run from repo root:
    python tutorial/layer_simple.py
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

# Ensure local imports work when running this file directly.
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from _common import build_demo_problem, solve_original_and_standard, standardize_and_assign


def _try_compare_with_cvxpylayers(prob, x_var, q_param, b_param, values, ref_x):
    """Optional comparison against cvxpylayers output and backward gradients."""
    print("\n== Step 6: Compare solution-map layer with cvxpylayers (optional) ==")
    try:
        import torch
        from cvxpylayers.torch import CvxpyLayer
        from diffapqp import SolMapLayer
    except Exception:
        print("Skipped: cvxpylayers/torch (or solution-map layer deps) is not available.")
        return

    layer = SolMapLayer(prob, max_n_cores=1)
    q_layer = torch.tensor(values["q"], dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    b_layer = torch.tensor(values["b"], dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    primal_dict, *_ = layer(
        {"q": q_layer, "b": b_layer},
        idx_list=[0],
        warm_start=False,
        update=False,
        solver="OSQP",
        reduced_kkt=True,
        mode="minres",
    )
    x_key = x_var.name()
    x_layer = primal_dict[x_key]
    x_layer_np = x_layer.detach().cpu().numpy()[0]

    np.testing.assert_allclose(x_layer_np, ref_x, rtol=1e-3, atol=2e-4)
    print("Solution-map layer forward check vs CVXPY: PASS")

    cxl = CvxpyLayer(prob, parameters=[q_param, b_param], variables=[x_var])
    q_cvx = torch.tensor(values["q"], dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    b_cvx = torch.tensor(values["b"], dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    x_cvx, = cxl(q_cvx, b_cvx)

    np.testing.assert_allclose(
        x_layer_np,
        x_cvx.detach().cpu().numpy()[0],
        rtol=1e-3,
        atol=2e-4,
    )
    print("Solution-map layer forward check vs cvxpylayers: PASS")

    print("\n== Step 7: Compare backward gradients on solution-map loss ==")
    loss_layer = x_layer.sum()
    loss_layer.backward()
    grad_q_layer = q_layer.grad.detach().cpu().numpy()[0]
    grad_b_layer = b_layer.grad.detach().cpu().numpy()[0]

    loss_cvx = x_cvx.sum()
    loss_cvx.backward()
    grad_q_cvx = q_cvx.grad.detach().cpu().numpy()[0]
    grad_b_cvx = b_cvx.grad.detach().cpu().numpy()[0]

    np.testing.assert_allclose(grad_q_layer, grad_q_cvx, rtol=3e-2, atol=5e-3)
    np.testing.assert_allclose(grad_b_layer, grad_b_cvx, rtol=3e-2, atol=5e-3)
    print("Backward gradient check: PASS")


def main():
    print("== Step 1: Build an original parametric QP ==")
    prob, x, q, b = build_demo_problem()
    print("Variables:", [v.name() for v in prob.variables()])
    print("Parameters:", [p.name() for p in prob.parameters()])

    print("\n== Step 2: Convert to standardized problem ==")
    values = {"q": np.array([1.0, -0.5]), "b": np.array([1.2])}
    std_prob, var_size_dict, prob_data = standardize_and_assign(
        prob, values, canonicalize_solver="OSQP"
    )
    print("Standardized variable sizes:", var_size_dict)
    print(
        "P shape:",
        prob_data["P"].shape,
        "| A shape:",
        prob_data["A"].shape,
        "| G shape:",
        prob_data["G"].shape,
    )

    print("\n== Step 3: Assign parameter values ==")
    print("Assigned:", {k: np.asarray(v).tolist() for k, v in values.items()})

    print("\n== Step 4: Solve both problems and compare ==")
    solve_original_and_standard(prob, std_prob)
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
        ref_x=np.array(x.value, copy=True),
    )

    print("\nTutorial completed successfully.")


if __name__ == "__main__":
    main()
