# Learning-Augmented Optimization

This repository is designed for efficient interaction between learning and optimization, such as decision-focused learning and constraint learning. It is developed based on CVXPY and PyTorch.

## Installation

Install the core package (PyPI CVXPY; all solvers work, but flexible warm-start/update is limited):

```bash
pip install lao
```

For training with sample-wise warm-start and in-place problem updates on OSQP, SCS, QPALM, or PROXQP, install the pinned custom CVXPY fork (requires **Python 3.11+**):

```bash
pip install "lao[cvxpy-fork]"
```

For PROXQP, install the optional `proxqp` extra as well.

```bash
pip install "lao[cvxpy-fork,proxqp]"
```

Editable install from a clone:

```bash
pip install -e .
pip install -e ".[cvxpy-fork]"
pip install -e ".[cvxpy-fork,proxqp]"  # include PROXQP support
```

Optional extras:

```bash
pip install "lao[proxqp]"     # PROXQP/proxsuite compatibility extra
pip install "lao[benchmark]"   # cvxpylayers comparisons
pip install "lao[dev]"         # pytest
pip install "lao[docs]"        # mkdocs site
```

Install PyTorch separately first if you need a specific CUDA build, then install `lao`.

 Currently, it has the following submodules:
1. DiffAPQP: differentiable optimization layer for affine-parametric quadratic and linear programs (APQP/APLP).

## DiffAPQP

DiffAPQP is a differentiable optimization layer designed for affine-parametric quadratic and linear programs (APQP/APLP). Similar to [cvxpylayers](https://github.com/cvxpy/cvxpylayers), DiffAPQP allows users to pass native CVXPY problems to the layers without standardization. But, DiffAPQP is designed for more efficient forward and backward passes through optimization solvers.

1. **Flexible solver supports**: DiffAPQP supports all QP solvers (including conic solvers) in CVXPY. Check the [solver support](https://www.cvxpy.org/tutorial/solvers/index.html#choosing-a-solver).
2. **efficient forward pass**: DiffAPQP supports native CVXPY [warm-start](https://www.cvxpy.org/version/1.1/tutorial/advanced/index.html). It also refactors the warm-start and update behavior in CVXPY to reuse solver workspace and update problem data for sample-wise warm-start during training. See Warm-start and Update section.
3. **Differentiation for free**: DiffAPQP provides both value function differentiation (the value-map layer, when the optimal value is part of the loss) and solution map differentiation (the solution-map layer, when the optimal solution is part of the loss).
4. **Efficient backward pass**: For solution-map differentiation, DiffAPQP supports full KKT and reduced KKT adjoint systems, which significantly reduces the backward time.

### Usage

Unlike Cvxpylayers, the varying parameters and all decision variables must be linked with the name when defining the problem. The benefit of this setting is that the output of the layer is a dictionary of primals, which can be called for further usage (e.g., into another layer or into loss function).

Minimal example (cvxpylayers-style setup, but using DiffAPQP layers):

```python
import cvxpy as cp
import torch

from lao import ValueFuncLayer, Layer

n, m = 2, 1
x = cp.Variable(n, name="x")
q = cp.Parameter(n, name="q")
b = cp.Parameter(m, name="b")
prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(x) + q @ x), [cp.sum(x) == b, x >= 0])

# Case 1 (cold start)
q_1 = torch.tensor([[1.0, -0.5]], dtype=torch.float32, requires_grad=True)
b_1 = torch.tensor([[1.2]], dtype=torch.float32, requires_grad=True)

value_layer = ValueFuncLayer(prob, max_n_cores=1)
value_1, primal_1, *_ = value_layer(
    {"q": q_1, "b": b_1},
    idx_list=[0],
    solver="OSQP",
    warm_start=False,
    update=False,
)

# Case 2 (same sample slot, warm-start + update enabled)
# Note: update path requires the custom cvxpy fork (`pip install "lao[cvxpy-fork]"`).
q_2 = torch.tensor([[0.8, -0.3]], dtype=torch.float32, requires_grad=True)
b_2 = torch.tensor([[1.0]], dtype=torch.float32, requires_grad=True)
value_2, primal_2, *_ = value_layer(
    {"q": q_2, "b": b_2},
    idx_list=[0],
    solver="OSQP",
    warm_start=True,
    update=True,
)

# Solution-map layer: returns x*(theta) with differentiable solution map
solution_layer = Layer(prob, max_n_cores=1)
primal_sol_2, *_ = solution_layer(
    {"q": q_2, "b": b_2},
    idx_list=[0],
    solver="OSQP",
    warm_start=True,
    update=True,
    reduced_kkt=True,
)

loss = value_1.sum() + value_2.sum() + primal_sol_2["x"].sum()
loss.backward()
```

Key differences from `cvxpylayers`:

- Flexible solver support through CVXPY's QP/conic solver stack (such as `OSQP` here).
- Built-in warm-start and update controls (`warm_start`, `update`) for
  successive solves; the custom update path is available with
  `pip install "lao[cvxpy-fork]"` (otherwise, the native CVXPY warm-start behaviour is used).
- Inputs are **named dictionaries** (`{"q": q_t, "b": b_t}`), not positional lists.
- Outputs keep variable names (`primal_dict["x"]`), not only positional tuples.
- Two layer types are built in:
  - `ValueFuncLayer` (value-map layer, for `V(theta)`)
  - `Layer` (solution-map layer, for `x*(theta)`)
- `Layer` exposes solution-map adjoint options such as `reduced_kkt=True`.

This minimal example can be found in the [minimal_example.ipynb](minimal_example.ipynb). More complex tutorials can be found in the [tutorial](tutorial) folder.
