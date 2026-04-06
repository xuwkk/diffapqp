# Value Function Benchmark Findings

This note summarizes benchmark results for `tutorial/valuefunc_benchmark.py` on the large dense QP setting.

## Configuration

Command template:

```bash
python tutorial/valuefunc_benchmark.py \
  --solver <solver> \
  --n-cores 10 \
  --samples 20 \
  --batch-size 20 \
  --size large \
  --matrix-format dense \
  --problem-type qp \
  --noise 0.1
```

Problem dimensions:

- `P`: `(500, 500)`
- equality matrix `A`: `(100, 500)`
- inequality matrix `G`: `(750, 500)`
- batch size: `20`
- perturbation noise: `0.1`

Modes:

- `cold`: no warm start, no update
- `warm_only`: warm-start solution only
- `update_only`: solver update path only
- `warm_update`: warm start plus solver update

## Runtime Summary

All times are wall-clock seconds from the final mode summary table.

| Solver | Cold | Warm Only | Update Only | Warm + Update | Best Mode |
|---|---:|---:|---:|---:|---|
| OSQP | 21.933 | 21.567 | 1.701 | 1.639 | `warm_update` |
| SCS | 7.312 | 6.160 | 2.784 | 1.946 | `warm_update` |
| QPALM | 18.561 | 3.510 | 18.930 | 4.045 | `warm_only` |
| PROXQP | 5.419 | 3.435 | 4.398 | 4.600 | `warm_only` |
| CLARABEL | 18.546 | 17.057 | 18.381 | 16.589 | `warm_update`, weakly |

## Main Findings

OSQP benefits most from `update=True`. Warm-start alone gives little improvement at `noise=0.1`, but `update_only` and `warm_update` reduce runtime by about `92%` relative to cold mode. The main bottleneck in cold OSQP runs is the Python/CVXPY-to-OSQP setup path and data movement, rather than OSQP's internal iterative solve.

SCS also benefits strongly from `update=True`, though less dramatically than in the `noise=0.0` case. `warm_update` remains the best SCS mode, with about `73%` speedup relative to cold mode.

QPALM is primarily warm-start driven. `warm_only` gives the best result, while `update_only` does not help and is slightly slower than cold mode. Since `ValueFuncLayer` activates the custom QPALM branch, `warm_only` here means explicit warm-starting on a fresh solver object, not the original CVXPY cached-warm-start branch. The timing split suggests QPALM is mostly solver-runtime dominated rather than wrapper-overhead dominated.

PROXQP is also primarily warm-start driven in this benchmark. `warm_only` is best, while `update_only` and `warm_update` are slower. Since `ValueFuncLayer` activates the custom PROXQP branch, `warm_only` here means explicit warm-starting on a fresh solver object. PROXQP reports internal `run_time` in microseconds, so benchmark comparisons normalize it to seconds before computing solver-vs-wrapper gaps.

CLARABEL barely responds to these warm/update modes in the current implementation. This is expected because CLARABEL is not in `ValueFuncLayer._modified_solver_list`, so the explicit `update` and warm-start-solution controls are not passed through in the same way as OSQP, SCS, QPALM, and PROXQP.

## cvxpylayers Comparison

For solvers supported by the comparison path:

| Solver | cvxpylayers Time | cvxpylayers Backward Time |
|---|---:|---:|
| SCS | 19.735 | 21.113 |
| CLARABEL | 40.838 | 24.309 |

The value-function layer is faster in the best modes largely because its backward pass uses the value-gradient formula rather than differentiating the full solution map.

## Practical Takeaways

- Use `warm_update` for OSQP and SCS when the problem structure is unchanged.
- Use `warm_only` for QPALM and PROXQP in this dense large-QP setting.
- Do not expect the current `update` flag to help CLARABEL without a CLARABEL-specific persistent/update interface.
- For OSQP, optimize or avoid repeated cold setup; that is where the largest overhead appears.
- For larger perturbations, warm-start effects are weaker than in the `noise=0.0` case, but update reuse remains very valuable for OSQP and SCS.

## Interpretation With the Custom CVXPY Fork

The benchmark used the custom CVXPY fork at `https://github.com/xuwkk/cvxpy`, installed in the `lapso` environment as:

```text
cvxpy 1.9.0.dev0+0.32227ca
```

The important implementation change in this fork is that several solver interfaces split CVXPY's usual single `warm_start` behavior into two explicit controls:

- `data["update"]`: ask the solver interface to reuse an existing solver/workspace and update problem data in place.
- `data["warm_start"]` plus `data["warm_start_solution_dict"]`: provide a user-controlled primal/dual warm-start point.

`ValueFuncLayer` activates these custom controls only for:

```python
{"SCS", "OSQP", "QPALM", "PROXQP"}
```

CLARABEL is not in this custom-control list, so it uses CVXPY's ordinary cached-solver behavior rather than the explicit `update` and `warm_start_solution_dict` path.

In upstream CVXPY, `warm_start=True` is a broad switch: solver interfaces may reuse cached solver objects, update changed data, and warm-start from previous results through the same flag. In this benchmark, by contrast, `warm_only` and `update_only` are custom ablations for the modified solvers. For QPALM and PROXQP specifically, `warm_only` is not the upstream CVXPY branch; it is the custom branch with `update=False` and an explicit warm-start vector.

### OSQP

OSQP benefits most from `update=True`. In this benchmark, the matrix structure is fixed while parameters modify vector data such as the linear objective and constraint bounds. Mathematically, OSQP repeatedly solves linear systems tied to a quasi-definite KKT matrix whose sparsity pattern and main matrix blocks are unchanged across samples. Reusing the solver workspace and updating `q`, `l`, and `u` avoids much of the setup, data marshaling, and factorization path.

This explains why `update_only` and `warm_update` are about `92%` faster than cold mode at `noise=0.1`, while `warm_only` gives little improvement. The dominant OSQP speedup comes from avoiding repeated setup/update overhead, not from the initial iterate alone.

### SCS

SCS also benefits strongly from `update=True`, and `warm_update` is best. The custom SCS interface reuses the `scs.SCS(...)` solver instance and calls `solver.update(b=..., c=...)` when the cone matrix structure is unchanged. It can also pass explicit `x`, `y`, and `s` warm-start values.

Mathematically, SCS is a first-order method on a fixed cone embedding. If only the RHS/objective vectors change, both workspace reuse and a nearby fixed-point iterate are useful. This explains why `update_only` is strong and `warm_update` is stronger.

### QPALM

QPALM is primarily warm-start driven in this benchmark. The custom interface can update `Q`, `A`, `q`, and bounds, and can warm-start `x` and `y`; however, `update_only` does not improve performance here and is slightly slower than cold mode.

The timing split suggests QPALM is mostly solver-runtime dominated rather than Python-wrapper dominated. Practically, this means reusing a previous primal-dual iterate helps the algorithm converge faster, but the update path alone does not reduce enough work to pay for its overhead in this dense large-QP setting.

The fact that `warm_update` is slower than `warm_only` is plausible. In the custom QPALM path, `warm_update` first performs update checks and may call `update_Q_A`, `update_q`, `update_bounds`, and `update_settings`; only after that does it warm-start from `warm_start_solution_dict`. By contrast, `warm_only` creates a fresh solver object and directly warm-starts it. The benchmark suggests the extra update/settings work is not compensated by better numerical progress. In other words, QPALM's useful signal here is the initial primal-dual point, not explicit persistent-solver update reuse.

### PROXQP

PROXQP is also primarily warm-start driven here. `warm_only` is best, while `update_only` and `warm_update` are slower than `warm_only`. After normalizing PROXQP's reported `run_time` from microseconds to seconds, the benchmark shows that wrapper/unpack overhead is significant relative to PROXQP's small internal solver time.

This suggests the mathematical solver step is not the only bottleneck for PROXQP. The practical cost of Python-side data conversion, dense matrix handling, update checks, and result unpacking can dominate enough that the explicit update path is not beneficial in this benchmark.

The fact that `warm_update` is slower than `warm_only` is also plausible for PROXQP. ProxQP documentation notes that warm-starting from previous results can keep the previous workspace and factorization, but updates involving new matrices or factorization-related parameters can trigger refactorization. In the custom PROXQP path, `warm_update` performs dense matrix conversion, elementwise update checks, setting application, and possible matrix updates before calling `solver.solve(x_ws, y_ws, z_ws)`. If the update path decides that `H`, `A`, or `C` changed, or if update-related settings require a refactorization, that extra work can outweigh the benefit of persistent reuse. This matches the observed result: explicit warm-starting is beneficial, but the current explicit update path does not pay off for this dense benchmark.

### CLARABEL

CLARABEL barely responds to the warm/update modes. This is expected for two reasons.

First, `ValueFuncLayer` does not activate the custom `data["update"]` / `warm_start_solution_dict` path for CLARABEL. Second, CLARABEL is an interior-point solver. Even when data-update APIs exist, warm-start benefits are often weaker than for first-order solvers because each solve follows a barrier/Newton trajectory and repeatedly solves systems affected by current barrier scaling.

Thus, CLARABEL's weak improvement is consistent with both the current implementation and the algorithmic behavior of interior-point methods.

## Overall Conclusion

The benchmark behavior is solver-dependent and consistent with the custom CVXPY implementation:

- OSQP and SCS benefit most from explicit solver update reuse.
- QPALM and PROXQP benefit most from explicit warm-start points; their current explicit update paths can add more overhead than benefit.
- CLARABEL does not materially use the custom controls from `ValueFuncLayer`.
- The value-function layer is much faster than cvxpylayers in the best modes largely because its backward pass uses the value-gradient/envelope formula instead of differentiating the full solution map.
