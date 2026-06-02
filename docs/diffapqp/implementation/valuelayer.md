# Usage of ValueFuncLayer

## ValueFuncLayer

`ValueFuncLayer` evaluates the optimal value of a parametric CVXPY problem and
provides gradients of that value with respect to the problem parameters.

### API

```python
ValueFuncLayer(problem, max_n_cores=os.cpu_count())
```

**Parameters**

`problem` : `cvxpy.Problem`
:   Parametric CVXPY problem to solve. The problem must have at least one named
    parameter and one named variable. It must be a supported continuous APQP/APLP
    problem: parameters may appear in the linear objective term and constraint
    right-hand sides, while the quadratic matrix and constraint matrices remain
    constant.

`max_n_cores` : `int`, default=`os.cpu_count()`
:   Maximum number of worker slots used for batched solves. Use `1` for serial
    execution. Use `-1` to request all available CPU cores.

> In DiffAPQP, `max_n_cores` specifies the maximum number of parallel worker slots used to solve batched samples. Thus, during the solve phase, up to `max_n_cores` samples can be processed concurrently, giving an intended CPU usage of approximately `max_n_cores` cores. Problem-data preparation is performed serially, while nested BLAS/OpenMP threading is limited inside the parallel solve region to reduce oversubscription. This setting controls worker-level parallelism, not strict operating-system CPU affinity.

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

**Parameters**

`param_dict` : `dict[str, torch.Tensor]`
:   Batched parameter values. Keys must match the original CVXPY parameter
    names. Each tensor must include a leading batch dimension. For example, a
    CVXPY parameter with shape `(n,)` should be passed as `(batch_size, n)`.

`idx_list` : `list[int]`, default=`None`
:   Stable sample identifiers for the current batch. Required when using
    explicit warm starts with the modified solver interfaces, because the layer
    stores warm-start vectors by sample id.

`warm_start` : `bool`, default=`False`
:   Whether to use cached solver-native iterates as warm starts. For modified
    solvers, the first call for a sample initializes the cache; later calls with
    the same `idx_list` entries can reuse it.

`update` : `bool`, default=`False`
:   Whether to use the modified solver update path when available. The first
    solve for a batch slot builds the solver workspace; later solves may update
    the existing workspace instead of rebuilding it.

`solver` : `str`, default=`"OSQP"`
:   Solver name passed to CVXPY, such as `"OSQP"`, `"SCS"`, `"QPALM"`, or
    `"PROXQP"`.

`verbose` : `bool`, default=`False`
:   Whether to enable solver verbosity.

`solver_args` : `dict`, default=`{}`
:   Additional solver options. These override the defaults returned by
    `get_default_solver_args(solver)`.

**Returns**

`value_batch` : `torch.Tensor` of shape `(batch_size,)`
:   Optimal value for each sample. This tensor participates in PyTorch
    autograd; its backward pass uses the envelope theorem.

`primal_dict` : `dict[str, torch.Tensor]`
:   Optimal primal variables, keyed by original CVXPY variable name and
    reshaped to the original CVXPY variable shapes with a leading batch
    dimension.

`dual_eq` : `torch.Tensor`
:   Dual variables for equality constraints in the standard-form problem.

`dual_ineq` : `torch.Tensor`
:   Dual variables for inequality constraints in the standard-form problem.

`raw_solutions` : `list`
:   Raw solver-native solution objects, one per sample.

`time_batch` : `dict`
:   Timing information for canonicalization, solving, and per-sample worker
    profiling. See the time breakdown below.

For modified solvers that support explicit warm starts and updates, pass a
stable `idx_list` identifying the samples in the batch. The layer uses these
ids to store and reuse warm-start vectors across calls:

```python
value_batch, *_ = layer(
    {"q": q_batch},
    idx_list=[0, 1],
    warm_start=True,
    update=True,
    solver="OSQP",
)
```

### Time breakdown

After calling `forward()` for either `ValueFuncLayer` or `Layer`, the returned
`time_batch` has the form:

```python
{
    "canon_time":   # total time spent calling CVXPY get_problem_data(...) for all samples;
                    # currently done serially

    "solve_time":   # wall-clock time spent solving all prepared samples;
                    # if parallel, this is elapsed batch time, not the sum of sample times

    "sample_times": [
        {
            "worker_total_time":        # total time inside one worker for one sample;
                                        # roughly solve_via_data_time + unpack_time + small overhead

            "get_problem_data_time":    # time spent preparing solver data for this sample

            "solve_via_data_time":      # time spent in chain.solve_via_data(...);
                                        # includes solver call plus CVXPY/binding overhead

            "unpack_time":              # time spent unpacking the solver result back into CVXPY
        }
    ]
}
```

> `sample_times` is mainly useful for debugging/profiling.

> `get_problem_data`, `solve_via_data`, and `unpack_results` are the low-level route for preparing data, solving through the solving chain, and unpacking the raw solver result back into the CVXPY problem. See [CVXPY documentation](https://www.cvxpy.org/api_reference/cvxpy.problems.html).

### Usage

```python
import cvxpy as cp
import torch

from lapso.diffapqp.value_layer import ValueFuncLayer


# Build a supported parametric QP.
x = cp.Variable(2, name="x")
q = cp.Parameter(2, name="q")

prob = cp.Problem(
    cp.Minimize(0.5 * cp.sum_squares(x) + q @ x),
    [x >= 0, x <= 10],
)

# Create the layer once. max_n_cores=1 runs serially.
layer = ValueFuncLayer(prob, max_n_cores=1)

# Parameters are batched torch tensors. Here batch_size = 2.
q_batch = torch.tensor(
    [
        [-1.0, -2.0],
        [0.5, -1.5],
    ],
    dtype=torch.double,
    requires_grad=True,
)

value_batch, primal_dict, dual_eq, dual_ineq, raw_solutions, time_batch = layer(
    {"q": q_batch},
    solver="OSQP",
)

# value_batch has shape (batch_size,). Backward uses the envelope theorem.
loss = value_batch.sum()
loss.backward()

print(value_batch)
print(primal_dict["x"])
print(q_batch.grad)
```