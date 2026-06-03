# Benchmark Guide

This folder contains benchmark entrypoints for:

- custom CVXPY warm-start/update checks
- optional `cvxpylayers` references
- value-map layer (`ValueFuncLayer`)
- solution-map layer (`Layer`)

## Script Map

| Script | Purpose |
| --- | --- |
| `benchmark_value_layer.py` | Single-run value-map benchmark |
| `benchmark_layer.py` | Single-run solution-map benchmark |
| `build_cvxpylayers_references.py` | Build one `ref_*.npz` reference case |
| `experiments_value_layer.py` | Sweep driver for value-map benchmarks |
| `experiments_layer.py` | Sweep driver for solution-map benchmarks |
| `experiments_cvxpylayers_references.py` | Sweep driver for reference generation |
| `analyze_value_layer_results.py` | Aggregate value `.npz` files to CSV |
| `analyze_layer_results.py` | Aggregate layer `.npz` files to CSV |
| `analyze_cvxpylayers_references.py` | Aggregate reference `.npz` files to CSV |
| `plot_value_layer_mode_comparison.py` | Plot value-mode and savings comparisons |
| `plot_layer_end_to_end_comparison.py` | Plot end-to-end layer/value/reference comparisons |
| `custom_cvxpy_benchmark.py` | Original vs custom CVXPY timing benchmark |

## Quick No-Write Smoke Tests

```bash
python benchmark/benchmark_value_layer.py --solver OSQP --size xsmall --samples 4 --n-cores 1 --matrix-format dense --problem-type qp --data-mode well_conditioned
python benchmark/benchmark_layer.py --solver OSQP --size xsmall --samples 4 --n-cores 1 --matrix-format dense --problem-type qp --data-mode well_conditioned
python benchmark/build_cvxpylayers_references.py --solver SCS --size xsmall --samples 4 --n-cores 1 --matrix-format dense --problem-type qp --data-mode well_conditioned

python benchmark/experiments_value_layer.py --dry-run
python benchmark/experiments_layer.py --dry-run
python benchmark/experiments_cvxpylayers_references.py --dry-run
```

## Intentional Save Runs

```bash
python benchmark/benchmark_value_layer.py --solver OSQP --size medium --matrix-format dense --problem-type qp --data-mode well_conditioned --save-results
python benchmark/benchmark_layer.py --solver CLARABEL --size medium --matrix-format dense --problem-type qp --data-mode well_conditioned --reduced-kkt --save-results

python benchmark/benchmark_value_layer.py --solver OSQP --size medium --matrix-format dense --problem-type qp --data-mode well_conditioned --use-cvxpylayers-references --reference-dir benchmark/results/references --save-results
python benchmark/benchmark_layer.py --solver CLARABEL --size medium --matrix-format dense --problem-type qp --data-mode well_conditioned --reduced-kkt --use-cvxpylayers-references --reference-dir benchmark/results/references --save-results
```

## Sweep Workflow

```bash
python benchmark/experiments_cvxpylayers_references.py --dry-run
python benchmark/experiments_value_layer.py --dry-run
python benchmark/experiments_layer.py --dry-run

python benchmark/experiments_cvxpylayers_references.py --size medium --save-results
python benchmark/experiments_value_layer.py --size medium --save-results --use-cvxpylayers-references
python benchmark/experiments_layer.py --size medium --save-results --use-cvxpylayers-references
```

For fair CPU runs, cap BLAS/OpenMP threads (optionally use `taskset`).

```bash
# BLAS/OpenMP thread cap prefix
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Example with CPU affinity on cores 0-19
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
taskset -c 0-19 python benchmark/benchmark_value_layer.py ...
```

## Main CLI Arguments

Common single-run args (`benchmark_value_layer.py`, `benchmark_layer.py`, `build_cvxpylayers_references.py`):

- `--solver`
- `--size` (`xsmall|small|medium|large`)
- `--samples`
- `--n-cores`
- `--noise`
- `--seed`
- `--matrix-format` (`dense|sparse`)
- `--problem-type` (`qp|lp`)
- `--data-mode` (`well_conditioned|random`)
- `--save-results`
- `--results-dir`

Reference args:

- `--use-cvxpylayers-references`
- `--reference-dir` (default `benchmark/results/references`)

`build_cvxpylayers_references.py` restriction:

- `--solver` must be `SCS` or `CLARABEL`.

`benchmark_layer.py` extra args:

- `--reduced-kkt`
- `--adjoint-mode` (`auto|lsqr|spsolve|minres`)
- `--regularization-eps`
- `--act-ineq-tol`, `--act-ineq-tol-rel`
- `--full-mode` (without it, only `warm_update`)

## Outputs

Default roots:

```text
benchmark/results/value_layer/
benchmark/results/layer/
benchmark/results/references/
benchmark/results/custom_cvxpy_benchmark/
```

Naming:

- value-map: `value_<problem>_<solver>_<matrix>_<data>_<size>*.npz`
- solution-map: `layer_<problem>_<solver>_<matrix>_<data>_<size>*.npz`
- references: `ref_<problem>_<matrix>_<data>_<size>_<solver>.npz`

## Analysis and Plotting

```bash
python benchmark/analyze_value_layer_results.py
python benchmark/analyze_layer_results.py
python benchmark/analyze_cvxpylayers_references.py

python benchmark/plot_value_layer_mode_comparison.py --size medium
python benchmark/plot_layer_end_to_end_comparison.py --size medium
```

## Notes

- `cvxpylayers` is a reference baseline, not a warm/update sweep baseline.
- DiffAPQP warm-start/update modes (`cold`, `warm_only`, `warm_update`) are benchmarked in DiffAPQP scripts.
- `custom_cvxpy_benchmark.py` always writes:
  `benchmark/results/custom_cvxpy_benchmark/solution_record_<solver>.npy`.
