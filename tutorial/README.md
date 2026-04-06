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

Benchmark only `lapso.value_layer.ValueFuncLayer` in a streaming multi-batch setting.
This includes:
- cold start
- warm-start only
- update only
- warm-start + update
- warm-start with shuffled sample IDs (cache mismatch ablation)

```bash
python tutorial/valuefunc_benchmark.py --solver OSQP --samples 256 --batch-size 32 --epochs 3
```

When `--solver SCS` or `--solver CLARABEL` is used, the benchmark also compares
`ValueFuncLayer` results against `cvxpylayers` using the same solver arguments.

```bash
python tutorial/valuefunc_benchmark.py --solver SCS --samples 128 --batch-size 32 --epochs 2
python tutorial/valuefunc_benchmark.py --solver CLARABEL --samples 128 --batch-size 32 --epochs 2
```

