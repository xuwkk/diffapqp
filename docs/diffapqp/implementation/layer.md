# Solution-Map Layer (`Layer`)

`Layer` evaluates the optimizer solution map \\(x^*(\\theta)\\) for a parametric
CVXPY problem and provides gradients of downstream losses with respect to
problem parameters.

## Signature

```python
Layer(
    problem,
    max_n_cores=os.cpu_count(),
    regularization_eps=0.0,
    act_ineq_tol=None,
    act_ineq_tol_rel=None,
)
```

Forward call:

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

## Parameters

### Constructor

`problem` : `cvxpy.Problem`
: Supported continuous APQP/APLP problem with named parameters and variables.

`max_n_cores` : `int`, default `os.cpu_count()`
: Maximum worker slots for batched solves and adjoint solves.

`regularization_eps` : `float`, default `0.0`
: Optional quadratic regularization applied to decision variables.

`act_ineq_tol` : `float | None`, default `None`
: Absolute active-set tolerance for reduced-KKT mode.

`act_ineq_tol_rel` : `float | None`, default `None`
: Relative active-set tolerance for reduced-KKT mode.

### Forward

`param_dict` : `dict[str, torch.Tensor]`
: Batched parameter tensors keyed by CVXPY parameter names.

`idx_list` : `list[int] | None`, default `None`
: Stable sample ids for warm-start cache reuse.

`warm_start`, `update` : `bool`
: Warm-start and update controls for supported solver paths.

`solver` : `str`, default `"OSQP"`
: CVXPY solver name.

`verbose` : `bool`, default `False`
: Enable solver verbosity.

`solver_args` : `dict`, default `{}`
: Extra solver options.

`reduced_kkt` : `bool`, default `False`
: Use reduced active-set KKT adjoint instead of full KKT.

`mode` : `{None, "lsqr", "spsolve", "minres"}`, default `None`
: Adjoint linear solve mode.

`mode_args` : `dict`, default `{}`
: Extra arguments for adjoint linear solver.

## Returns

`primal_dict` : `dict[str, torch.Tensor]`
: Optimal primal variables keyed by original variable name. These tensors are
autograd-connected for solution-map differentiation.

`dual_eq`, `dual_ineq` : `numpy.ndarray`
: Standard-form dual variables.

`raw_solutions` : `list`
: Raw solver-native outputs (one per sample).

`time_batch` : `dict`
: Timing breakdown for canonicalization, solve, and worker profiling.

## Raises and Warnings

- `ValueError` for unsupported/invalid problem structure or failed solver status.
- `UserWarning` when warm-start/update options require custom CVXPY hooks not
  present in the current environment.

## Notes

- Full-KKT and reduced-KKT adjoints trade robustness vs speed depending on
  problem class and conditioning.
- Reduced-KKT mode relies on active-set detection tolerance (`act_ineq_tol`,
  `act_ineq_tol_rel`).
- For sample-wise warm-start/update behavior, keep `idx_list` stable across
  successive calls.

## Examples

```python
import cvxpy as cp
import torch
from lao.diffapqp.layer import Layer

x = cp.Variable(2, name="x")
q = cp.Parameter(2, name="q")
prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(x) + q @ x), [x >= 0, x <= 10])

layer = Layer(prob, max_n_cores=1)
q_batch = torch.tensor([[-1.0, -2.0], [0.5, -1.5]], dtype=torch.double, requires_grad=True)

primal_dict, *_ = layer({"q": q_batch}, solver="OSQP", reduced_kkt=True)
loss = primal_dict["x"].sum()
loss.backward()
```

Warm-start/update pattern:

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

## See also

- [Value-Map Layer](valuelayer.md)
- [API Overview](../api_overview.md)
- [Solution-Map Differentiation Theory](../theory/solution-map.md)
- [Numerical Notes](../theory/numerical-notes.md)

## References

- [CVXPY Problem API](https://www.cvxpy.org/api_reference/cvxpy.problems.html)
