# Usage of Layer

`Layer` evaluates the optimizer solution map of a parametric CVXPY problem and
provides gradients of downstream losses with respect to the problem parameters.
It returns the optimal primal variables, not just the optimal value; therfore
implicit differentiation is needed. For "free" differentiation, please check the `ValueFuncLayer` documentation.

## API

```python
Layer(
    problem,
    max_n_cores=os.cpu_count(),
    regularization_eps=0.0,
    act_ineq_tol=None,
    act_ineq_tol_rel=None,
)
```

**Parameters**

`problem` : `cvxpy.Problem`
:   Parametric CVXPY problem to solve. The problem must be a supported
    continuous APQP/APLP problem with named parameters and variables.

`max_n_cores` : `int`, default=`os.cpu_count()`
:   Maximum number of worker slots used for batched solves and backward
    adjoint solves. Use `1` for serial execution. Use `-1` to request all
    available CPU cores.

`regularization_eps` : `float`, default=`0.0`
:   Optional nonnegative quadratic regularization added to all decision
    variables. This can help make LPs or weakly convex problems better behaved
    for differentiating the optimizer map.

`act_ineq_tol` : `float` or `None`, default=`None`
:   Absolute tolerance used to identify active inequality constraints for the
    reduced-KKT backward pass. If `None`, the layer infers a value from the
    solver tolerances when possible.

`act_ineq_tol_rel` : `float` or `None`, default=`None`
:   Relative tolerance used with `act_ineq_tol` for scale-aware active-set
    detection.

Once the layer is initialized, it can be used normally like a PyTorch module.

```python
primal_dict, dual_eq, dual_ineq, raw_solutions, time_batch = layer(
    param_dict,
    idx_list=None,
    warm_start=False,
    update=False,
    solver="OSQP",
    verbose=False,
    solver_args={},
    reduced_kkt=False,
    mode=None,
    mode_args={},
)
```

**Parameters**

`param_dict` : `dict[str, torch.Tensor]`
:   Batched parameter values. Keys must match the original CVXPY parameter
    names. Each tensor must include a leading batch dimension.

`idx_list` : `list[int]`, default=`None`
:   Stable sample identifiers for the current batch. Required when using
    explicit warm starts with the modified solver interfaces.

`warm_start` : `bool`, default=`False`
:   Whether to use cached solver-native iterates as warm starts.

`update` : `bool`, default=`False`
:   Whether to use the modified solver update path when available.

`solver` : `str`, default=`"OSQP"`
:   Solver name passed to CVXPY, such as `"OSQP"`, `"SCS"`, `"QPALM"`, or
    `"PROXQP"`.

`verbose` : `bool`, default=`False`
:   Whether to enable solver verbosity.

`solver_args` : `dict`, default=`{}`
:   Additional solver options. These override the defaults returned by
    `get_default_solver_args(solver)`.

`reduced_kkt` : `bool`, default=`False`
:   Whether to use the reduced active-set KKT system in the backward pass. If
    `False`, the full complementarity KKT system is used.

`mode` : `{None, "lsqr", "spsolve", "minres"}`, default=`None`
:   Linear solver used for the backward adjoint system. If `None`, the layer
    uses `"lsqr"` for the full KKT system and `"minres"` for the reduced KKT
    system. `"minres"` is only supported with `reduced_kkt=True`.

`mode_args` : `dict`, default=`{}`
:   Extra keyword arguments passed to the adjoint linear solver.

**Returns**

`primal_dict` : `dict[str, torch.Tensor]`
:   Optimal primal variables, keyed by original CVXPY variable name and
    reshaped to the original CVXPY variable shapes with a leading batch
    dimension. These tensors participate in PyTorch autograd.

`dual_eq` : `numpy.ndarray`
:   Dual variables for equality constraints in the standard-form problem.

`dual_ineq` : `numpy.ndarray`
:   Dual variables for inequality constraints in the standard-form problem.

`raw_solutions` : `list`
:   Raw solver-native solution objects, one per sample.

`time_batch` : `dict`
:   Timing information for canonicalization, solving, and per-sample worker
    profiling.

### Usage

```python
import cvxpy as cp
import torch

from lapso.diffapqp.layer import Layer


# Build a supported parametric QP.
x = cp.Variable(2, name="x")
q = cp.Parameter(2, name="q")

prob = cp.Problem(
    cp.Minimize(0.5 * cp.sum_squares(x) + q @ x),
    [x >= 0, x <= 10],
)

layer = Layer(prob, max_n_cores=1)

# Parameters are batched torch tensors. Here batch_size = 2.
q_batch = torch.tensor(
    [
        [-1.0, -2.0],
        [0.5, -1.5],
    ],
    dtype=torch.double,
    requires_grad=True,
)

primal_dict, dual_eq, dual_ineq, raw_solutions, time_batch = layer(
    {"q": q_batch},
    solver="OSQP",
    reduced_kkt=True,
)

# Build any differentiable loss from the returned primal variables.
loss = primal_dict["x"].sum()
loss.backward()

print(primal_dict["x"])
print(q_batch.grad)
```

For modified solvers that support explicit warm starts and updates, pass a
stable `idx_list` identifying the samples in the batch:

```python
primal_dict, *_ = layer(
    {"q": q_batch},
    idx_list=[0, 1],
    warm_start=True,
    update=True,
    solver="OSQP",
    reduced_kkt=True,
)
```
