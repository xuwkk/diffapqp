# Tutorial Demos (User Runnable)

This folder contains user-friendly scripts that can be run directly, without `pytest`.

## Quick Start Tutorial

From repo root:

```bash
python tutorial/user_friendly_tutorial.py
```

Or with your conda env:

```bash
conda run -n lapso python tutorial/user_friendly_tutorial.py
```

This tutorial shows:

1. Build a parametric CVXPY QP.
2. Convert it using `lapso.utils.return_standard_form_in_cvxpy(...)`.
3. Assign parameter values to both original and standardized problems.
4. Solve both and verify objective equivalence.
5. Inspect the standardized solution vector.

## Advanced Multi-Case Demo

For a richer set of problem types (multiple variables/parameters, matrix decision
variables, coupled constraints), run:

```bash
python tutorial/problem_types_demo.py
```

Or:

```bash
conda run -n lapso python tutorial/problem_types_demo.py
```

## Warm-Start / Update Benchmark (Custom CVXPY)

Benchmark timing impact of separate warm-start/update controls for:
- OSQP
- SCS
- QPALM
- PROXQP

This tutorial is inspired by the upstream example:
[xuwkk/cvxpy test_new.py](https://raw.githubusercontent.com/xuwkk/cvxpy/master/test_new.py).

Run one solver:

```bash
python tutorial/warmstart_update_benchmark.py --solver osqp
```

Run all supported solvers:

```bash
python tutorial/warmstart_update_benchmark.py --solver all
```

Optional size controls:

```bash
python tutorial/warmstart_update_benchmark.py --solver osqp --m 300 --n 200 --p 60
```

Compare `cvxpylayers` performance on SCS and CLARABEL as well:

```bash
python tutorial/warmstart_update_benchmark.py --solver all --compare-cvxpylayers
```

## ValueFuncLayer Multi-Batch Benchmark

Benchmark `lapso.diffapqp.value_layer.ValueFuncLayer` in a streaming multi-batch
setting. This differentiates the optimal value `V(theta)`.

This includes:
- cold start
- warm-start only
- update only
- warm-start + update

```bash
python benchmark/benchmark_value_layer.py --solver OSQP --samples 256 --batch-size 32 --n-cores 8 --size small
```

Common options:

```bash
python benchmark/benchmark_value_layer.py --solver OSQP --samples 20 --batch-size 20 --n-cores 10 --size large --matrix-format dense --problem-type qp --noise 0.1 --data-mode well_conditioned
python benchmark/benchmark_value_layer.py --solver SCS --samples 20 --batch-size 20 --n-cores 10 --size large --matrix-format dense --problem-type qp --noise 0.1 --data-mode well_conditioned
python benchmark/benchmark_value_layer.py --solver CLARABEL --samples 20 --batch-size 20 --n-cores 10 --size medium --matrix-format dense --problem-type qp --noise 0.1 --data-mode well_conditioned
```

The speedup column is based on `forward_time(s)`, so it focuses on solver and
canonicalization speed rather than the very small value-function backward pass.
The table still reports `wall(s)`, `canon_time(s)`, `solve_time(s)`, and
`backward_time(s)` for context.

For `--problem-type lp`, the benchmark generator uses primal-dual certified
instances instead of pairing a random linear cost with an arbitrary feasible
polyhedron. That keeps the LP benchmark bounded and avoids accidental
unbounded samples during solver comparisons.

The benchmark generator now supports:
- `--data-mode well_conditioned`
- `--data-mode random`

`well_conditioned` is the tutorial default. It uses a controlled-spectrum `P`
for QPs together with normalized, well-scaled `A`/`G` matrices so that solver
and gradient comparisons are easier to interpret. `random` keeps the older
less-controlled construction and is better treated as a rough stress-test mode.

When `--solver SCS` or `--solver CLARABEL` is used, the benchmark also compares
`ValueFuncLayer` against `cvxpylayers` using the same solver arguments. The
comparison reports the value difference plus cosine similarity for gradients
with respect to `q`, `h`, and `b`.

```bash
python benchmark/benchmark_value_layer.py --solver SCS --samples 32 --batch-size 32 --size small --data-mode well_conditioned
python benchmark/benchmark_value_layer.py --solver CLARABEL --samples 32 --batch-size 32 --size small --data-mode well_conditioned
```

## Layer Solution-Map Multi-Batch Benchmark

Benchmark `lapso.diffapqp.layer.Layer` in the same streaming multi-batch setting,
but differentiate a downstream solution-map loss `sum(x*)` instead of the optimal
value function.

```bash
python benchmark/benchmark_layer.py --solver OSQP --samples 32 --batch-size 32 --n-cores 8 --size small --data-mode well_conditioned
```

The benchmark uses the same warm/update modes as `benchmark_value_layer.py`, but
its backward pass solves an adjoint KKT system for the solution-map loss. The
speedup column is also based on `forward_time(s)` for consistency with the
value-function benchmark; check `backward_time(s)` separately to understand the
adjoint cost.

Use the reduced active-set KKT adjoint system:

```bash
python benchmark/benchmark_layer.py --solver OSQP --samples 32 --batch-size 32 --size small --reduced-kkt --data-mode well_conditioned
```

You can also choose the adjoint linear solve mode explicitly:

```bash
python benchmark/benchmark_layer.py --solver OSQP --samples 32 --batch-size 32 --size small --reduced-kkt --adjoint-mode minres --data-mode well_conditioned
```

Adjoint mode notes:
- `--adjoint-mode auto` uses the `Layer` default.
- Full KKT defaults to `spsolve`, which is usually more accurate for the
  nonsymmetric complementarity KKT system.
- Reduced KKT defaults to `minres`, which matches the symmetric active-set QP
  system.
- `lsqr` is available as an iterative fallback, but it may converge slowly on
  poorly scaled full KKT systems.

When `--solver SCS` or `--solver CLARABEL` is used with a full-batch run, the
benchmark also compares the solution target `x` and solution-map gradients
against `cvxpylayers`. The comparison reports the `x` difference plus cosine
similarity for gradients with respect to `q`, `h`, and `b`.

For LP solution-map experiments, you can optionally add a small quadratic term
through `--regularization-eps` to turn the LP into a nearby strongly convex QP.
This is useful when the exact LP solution map is too ill-conditioned for stable
gradient comparisons.

```bash
python benchmark/benchmark_layer.py --solver SCS --samples 32 --batch-size 32 --size small --data-mode well_conditioned
python benchmark/benchmark_layer.py --solver CLARABEL --samples 32 --batch-size 32 --size small --data-mode well_conditioned
python benchmark/benchmark_layer.py --solver CLARABEL --samples 32 --batch-size 32 --size small --problem-type lp --reduced-kkt --regularization-eps 1e-4 --data-mode well_conditioned
```

## Shared Benchmark Helpers

The two benchmark scripts share common problem generation, dataset generation,
timing summaries, CLI options, and compact `cvxpylayers` comparison formatting
through:

```text
benchmark/benchmark_common.py
```

The benchmark-specific parts remain separate:
- `benchmark_value_layer.py` compares the optimal value `V(theta)`.
- `benchmark_layer.py` compares the solution target `x*(theta)` through the
  downstream loss `sum(x*)`.
