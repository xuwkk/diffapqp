# Value-Map Layer (`ValueFuncLayer`)

`ValueFuncLayer` evaluates the optimal value map \\(V(\\theta)\\) of a
parametric CVXPY problem and exposes gradients with respect to problem
parameters.

## Signature

```python
ValueFuncLayer(problem, max_n_cores=os.cpu_count())
```

Forward call:

```python
value_batch, primal_dict, dual_eq, dual_ineq, raw_solutions, time_batch = layer(
    param_dict,
    idx_list=None,
    warm_start=False,
    update=False,
    solver="OSQP",
    verbose=False,
    solver_args={},
)
```

## Parameters

### Constructor

`problem` : `cvxpy.Problem`
: Parametric continuous APQP/APLP problem with named parameters and variables.

`max_n_cores` : `int`, default `os.cpu_count()`
: Maximum worker slots for batched solves (`1` for serial, `-1` for all cores).

### Forward

`param_dict` : `dict[str, torch.Tensor]`
: Batched parameter tensors keyed by original CVXPY parameter names.

`idx_list` : `list[int] | None`, default `None`
: Stable sample ids used for warm-start cache reuse.

`warm_start` : `bool`, default `False`
: Reuse cached solver-native iterates where available.

`update` : `bool`, default `False`
: Use solver update path where supported by the solver stack.

`solver` : `str`, default `"OSQP"`
: CVXPY solver name.

`verbose` : `bool`, default `False`
: Enable solver verbosity.

`solver_args` : `dict`, default `{}`
: Extra solver options overriding defaults.

## Returns

`value_batch` : `torch.Tensor`, shape `(batch_size,)`
: Optimal value per sample; differentiable in PyTorch.

`primal_dict` : `dict[str, torch.Tensor]`
: Optimal primal variables keyed by variable name, with batch dimension.

`dual_eq`, `dual_ineq` : `torch.Tensor`
: Equality and inequality dual variables in standardized form.

`raw_solutions` : `list`
: Raw solver-native outputs (one per sample).

`time_batch` : `dict`
: Timing breakdown for canonicalization and solve phases.

## Raises and Warnings

- `ValueError` if the problem is unsupported or not solved to an acceptable status.
- `UserWarning` when warm-start/update options require the custom CVXPY fork but
  the current environment appears to use stock CVXPY.

## Notes

- Problem-data preparation is serial; solve stage can be parallelized up to
  `max_n_cores`.
- Nested BLAS/OpenMP threads are internally capped during parallel solve to
  reduce oversubscription.
- For repeated sample-wise warm-start/update, keep `idx_list` stable across
  successive calls.

### `time_batch` fields

```python
{
    "canon_time": float,
    "solve_time": float,
    "sample_times": [
        {
            "worker_total_time": float,
            "get_problem_data_time": float,
            "solve_via_data_time": float,
            "unpack_time": float,
        },
        ...
    ],
}
```

## Examples

```python
import cvxpy as cp
import torch
from lao.diffapqp.value_layer import ValueFuncLayer

x = cp.Variable(2, name="x")
q = cp.Parameter(2, name="q")
prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(x) + q @ x), [x >= 0, x <= 10])

layer = ValueFuncLayer(prob, max_n_cores=1)
q_batch = torch.tensor([[-1.0, -2.0], [0.5, -1.5]], dtype=torch.double, requires_grad=True)

value_batch, primal_dict, *_ = layer({"q": q_batch}, solver="OSQP")
loss = value_batch.sum()
loss.backward()
```

Warm-start/update pattern:

```python
value_batch, *_ = layer(
    {"q": q_batch},
    idx_list=[0, 1],
    warm_start=True,
    update=True,
    solver="OSQP",
)
```

## See also

- [Solution-Map Layer](layer.md)
- [API Overview](../api_overview.md)
- [Value-Map Differentiation Theory](../theory/value-map.md)
- [Numerical Notes](../theory/numerical-notes.md)

## References

- [CVXPY Problem API](https://www.cvxpy.org/api_reference/cvxpy.problems.html)