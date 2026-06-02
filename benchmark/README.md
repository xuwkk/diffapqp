# Benchmark Scripts

This directory contains shared benchmark helpers and scripts for comparing
DiffAPQP, CVXPY, cvxpylayers, and custom CVXPY solver-interface behavior.

## Quick Start

The benchmark directory has direct-run scripts for one configuration and
experiment scripts for serial sweeps over predefined grids.

| Task | Script | Use case |
| --- | --- |
| Direct `ValueFuncLayer` benchmark | `benchmark_value_layer.py` | Run one optimal-value benchmark configuration. |
| Direct `Layer` benchmark | `benchmark_layer.py` | Run one solution-map benchmark configuration. |
| Direct CVXPY solver-interface benchmark | `custom_cvxpy_benchmark.py` | Compare original CVXPY with the custom warm-start/update solver path. |
| `ValueFuncLayer` experiment sweep | `experiments_value_layer.py` | Run many predefined `ValueFuncLayer` configurations in serial. |
| `Layer` experiment sweep | `experiments_layer.py` | Run many predefined `Layer` configurations in serial. |

### Run individual solver benchmarks

Direct custom-CVXPY solver-interface run:

```bash
python benchmark/custom_cvxpy_benchmark.py --solver osqp --n-samples 10
```

Build a reusable cvxpylayers reference for one fixed test case:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
taskset -c 0-19 \
python benchmark/build_cvxpylayers_references.py \
    --solver CLARABEL \
    --size medium \
    --n-cores 20 \
    --matrix-format sparse \
    --problem-type lp \
    --data-mode well_conditioned \
    --save-results
```

Run the command with `--solver SCS` and `--solver CLARABEL` to build both
references for the same generated test case.

Direct `ValueFuncLayer` run:

```bash
python benchmark/benchmark_value_layer.py \
    --solver OSQP \
    --size medium \
    --matrix-format dense \
    --problem-type qp \
    --data-mode well_conditioned \
    --save-results
```

Direct `ValueFuncLayer` run using saved cvxpylayers references:

```bash
python benchmark/benchmark_value_layer.py \
    --solver OSQP \
    --size medium \
    --matrix-format dense \
    --problem-type qp \
    --data-mode well_conditioned \
    --use-cvxpylayers-references \
    --reference-dir benchmark/results/references \
    --save-results
```

Direct `Layer` run:

```bash
python benchmark/benchmark_layer.py \
    --solver CLARABEL \
    --size medium \
    --matrix-format dense \
    --problem-type qp \
    --data-mode well_conditioned \
    --reduced-kkt \
    --save-results
```

Direct `Layer` run using saved cvxpylayers references:

```bash
python benchmark/benchmark_layer.py \
    --solver CLARABEL \
    --size medium \
    --matrix-format dense \
    --problem-type qp \
    --data-mode well_conditioned \
    --reduced-kkt \
    --use-cvxpylayers-references \
    --reference-dir benchmark/results/references \
    --save-results
```

### Run experiment sweeps (complete experiments in the paper)

Inspect planned experiment sweeps before launching them:

```bash
python benchmark/experiments_value_layer.py --dry-run
python benchmark/experiments_layer.py --dry-run
python benchmark/experiments_cvxpylayers_references.py --dry-run
```

Run the predefined sweeps. Build the cvxpylayers references first, then run
DiffAPQP sweeps with `--use-cvxpylayers-references`:

```bash
python benchmark/experiments_cvxpylayers_references.py --size medium --save-results
python benchmark/experiments_value_layer.py --size medium --save-results --use-cvxpylayers-references
python benchmark/experiments_layer.py --size medium --save-results --use-cvxpylayers-references
```

For fair CPU comparisons, bind the process to the intended CPU set and limit
common BLAS/OpenMP thread pools. For example, to run on cores `0-19` with 20
batch workers:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
taskset -c 0-19 \
python benchmark/experiments_cvxpylayers_references.py --size medium --n-cores 20 --save-results

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
taskset -c 0-19 \
python benchmark/experiments_value_layer.py --size medium --n-cores 20 --save-results --use-cvxpylayers-references

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
taskset -c 0-19 \
python benchmark/experiments_layer.py --size medium --n-cores 20 --save-results --use-cvxpylayers-references
```

Saved benchmark results are written by default to:

```text
benchmark/results/value_layer/
benchmark/results/layer/
benchmark/results/references/
benchmark/results/custom_cvxpy_benchmark/
```

## Benchmark Arguments

The main experiment-defining arguments for `benchmark_value_layer.py` and `benchmark_layer.py` are:

| Argument | Values | Purpose |
| --- | --- | --- |
| `--solver` | `OSQP`, `SCS`, `QPALM`, `PROXQP`, `GUROBI`, `CLARABEL` | Solver used by the layer benchmark. Availability depends on the local installation. |
| `--size` | `xsmall`, `small`, `medium`, `large` | Problem dimension preset. |
| `--matrix-format` | `dense`, `sparse` | Storage format used for generated problem matrices. |
| `--problem-type` | `qp`, `lp` | Benchmark quadratic or linear programs. |
| `--data-mode` | `well_conditioned`, `random` | Generate cleaner well-conditioned data or more generic random data. |

The following arguments are usually held fixed for the benchmark unless doing a sensitivity test:

| Argument | Default | Purpose |
| --- | --- | --- |
| `--samples` | `32` | Number of samples in the benchmark batch. |
| `--n-cores` | `20` | Maximum batch-worker count for DiffAPQP and, when used, diffcp-backed `cvxpylayers`. |
| `--noise` | `0.1` | Perturbation scale between base and perturbed batches. |
| `--seed` | `1` | Random seed. |
| `--save-results` | off | Save one `.npz` result file. |
| `--results-dir` | benchmark-specific | Directory for saved `.npz` files. Direct value-layer benchmarks default to `benchmark/results/value_layer`; direct layer benchmarks default to `benchmark/results/layer`. |

`benchmark_layer.py` also exposes solution-map differentiation options:

| Argument | Purpose |
| --- | --- |
| `--reduced-kkt` | Use the reduced active-set KKT system for the adjoint solve. |
| `--adjoint-mode` | Choose `lsqr`, `spsolve`, or `minres` for the adjoint linear solve. |
| `--regularization-eps` | Add small quadratic regularization, mainly useful for LP solution-map tests. |
| `--act-ineq-tol`, `--act-ineq-tol-rel` | Override active-inequality tolerances. |

The Layer experiment sweep records `--adjoint-mode auto` and `--adjoint-mode spsolve`
as separate configurations; non-`auto` modes are included in the saved filename.

`build_cvxpylayers_references.py` uses the same common benchmark arguments.
For this script, `--solver` must be `SCS` or `CLARABEL`; it selects the
cvxpylayers/diffcp backend used to generate the reference. Use `--save-results`
to write the `.npz` reference file.

`benchmark_value_layer.py` and `benchmark_layer.py` can reuse saved references
with `--use-cvxpylayers-references`. In that mode, the benchmark compares the
DiffAPQP result against both saved cvxpylayers references, `SCS` and
`CLARABEL`, instead of rerunning cvxpylayers inside the DiffAPQP benchmark.
Use `--reference-dir` to point to a non-default reference directory.

The reference filename is determined by the generated test case, not by the
DiffAPQP solver being tested:

```text
ref_<problem>_<matrix>_<data>_<size>_scs.npz
ref_<problem>_<matrix>_<data>_<size>_clarabel.npz
```

For example, a DiffAPQP `OSQP` run on `qp/dense/well/medium` loads both:

```text
benchmark/results/references/ref_qp_dense_well_medium_scs.npz
benchmark/results/references/ref_qp_dense_well_medium_clarabel.npz
```

## Smoke Tests

For a quick smoke test, use an `xsmall` direct run:

```bash
python benchmark/benchmark_value_layer.py \
    --solver OSQP \
    --size xsmall \
    --matrix-format dense \
    --problem-type qp \
    --data-mode well_conditioned
```

## Result Analysis

After running the `ValueFuncLayer` benchmarks, generate a CSV summary with:

```bash
python benchmark/analyze_value_layer_results.py
```

This reads `benchmark/results/value_layer/value_*.npz` and writes:

```text
benchmark/results/value_layer/value_layer_summary.csv
```

After running the `Layer` benchmarks, generate a CSV summary with:

```bash
python benchmark/analyze_layer_results.py
```

This reads `benchmark/results/layer/layer_*.npz` and writes:

```text
benchmark/results/layer/layer_summary.csv
```

After building cvxpylayers references, generate a CSV summary with:

```bash
python benchmark/analyze_cvxpylayers_references.py
```

This reads `benchmark/results/references/ref_*.npz` and writes:

```text
benchmark/results/references/reference_summary.csv
```

cvxpylayers reference files are written to:

```text
benchmark/results/references/ref_<problem>_<matrix>_<data>_<size>_<solver>.npz
```

Each reference file contains the perturbed-batch solution, objective loss,
parameter gradients, forward/backward time, and sampled CPU/memory statistics.

To plot one problem setting from the CSV:

```bash
python benchmark/plot_value_layer_timing.py --problem-type qp --matrix-format dense --data-mode well --size medium
```

To generate one plot for every problem setting in the CSV:

```bash
python benchmark/plot_value_layer_timing.py --all
```

This writes a figure such as:

```text
benchmark/results/value_layer/figures/value_timing_qp_dense_well_medium.pdf
```

The DiffAPQP panel uses stacked bars for canonicalization, solve, and forward
overhead under cold start (`CS`), warm start (`WS`), and warm start plus update
(`WU`). The cvxpylayers panel reports SCS and Clarabel with forward and
backward time stacked separately. The same figure also compares DiffAPQP `WU`
and cvxpylayers for SCS and Clarabel using mean effective cores and system
memory usage.

Recommended workflow:

1. Start with `--dry-run` for sweep scripts to inspect the planned experiment grid.
2. Run `xsmall` or `small` single configurations first to check solver availability.
3. Use `--save-results` for final runs so each configuration writes one `.npz` file.
4. Keep `--samples`, `--seed`, and `--noise` fixed when comparing solvers, sizes,
   matrix formats, problem types, and data modes.

## File Overview

| File | Purpose |
| --- | --- |
| `benchmark_common.py` | Shared problem generation, dataset generation, timing, reporting, result saving, and experiment-grid helpers. |
| `custom_cvxpy_benchmark.py` | Single-script comparison of original CVXPY vs the custom CVXPY warm-start/update solver path. |
| `benchmark_value_layer.py` | Single-configuration benchmark for `ValueFuncLayer`, which differentiates the optimal value. |
| `benchmark_layer.py` | Single-configuration benchmark for `Layer`, which differentiates the optimizer solution map. |
| `build_cvxpylayers_references.py` | Build reusable cvxpylayers reference solutions, losses, and gradients for a fixed generated test case. |
| `experiments_value_layer.py` | Subprocess-based sweep driver for many `benchmark_value_layer.py` configurations. |
| `experiments_layer.py` | Subprocess-based sweep driver for many `benchmark_layer.py` configurations. |
| `experiments_cvxpylayers_references.py` | Subprocess-based sweep driver for cvxpylayers references over SCS/Clarabel, LP/QP, dense/sparse, and well/random cases. |
| `analyze_value_layer_results.py` | Generate a CSV summary from saved `ValueFuncLayer` `.npz` results. |
| `analyze_layer_results.py` | Generate a CSV summary from saved `Layer` `.npz` results. |
| `analyze_cvxpylayers_references.py` | Generate a CSV summary from saved cvxpylayers reference `.npz` files. |
| `plot_value_layer_timing.py` | Plot timing breakdowns from the `ValueFuncLayer` CSV summary. |
| `valuefunc_benchmark_findings.md` | Notes and interpretation for value-function benchmark results. |

## Terminology

- `ValueFuncLayer`: differentiates the optimal value `V(theta)`.
- `Layer`: differentiates the optimizer solution map `x*(theta)`.
- `canon_time`: time spent calling CVXPY `get_problem_data(...)`.
- `solve_time`: wall-clock time spent solving prepared samples.
- `forward_time`: total layer forward time, including canonicalization and solve overhead.
- `backward_time`: PyTorch backward time for the benchmark loss.

## Common Benchmark Utilities

`benchmark_common.py` is the shared helper module used by the benchmark
scripts. It is not primarily intended to be run as a standalone benchmark.

It provides:

- synthetic APQP/APLP problem generation with `build_problem`
- feasible batched parameter data generation with `build_dataset`
- Torch parameter-dictionary conversion for layer benchmarks
- shared benchmark stream execution over mini-batches
- cold/warm/update benchmark modes
- result summaries, timing rows, error metrics, and optional `.npz` summary saving
- optional `cvxpylayers` comparison utilities
- common CLI argument definitions for benchmark entrypoints

The generated CVXPY problem has named parameters:

```text
q : objective linear term
h : inequality right-hand side
b : equality right-hand side
```

and constraints of the form:

```text
G x <= h
A x == b
```

For QPs, the objective is:

```text
1/2 x^T P x + q^T x
```

For LPs, the objective is:

```text
q^T x
```

The dataset contains both base and perturbed parameter batches. For LPs, the
base and perturbed data preserve a primal-dual feasibility construction so the
samples remain controlled.

## Saved Results

`benchmark_value_layer.py` and `benchmark_layer.py` save only compact benchmark
summaries when `--save-results` is enabled. The filename records the defining
experiment settings:

```text
{bench}_{problem_type}_{solver}_{matrix_format}_{data_mode}_{size}.npz
```

For example:

```text
benchmark/results/value_qp_osqp_dense_well_large.npz
benchmark/results/layer_lp_scs_sparse_random_medium_rkkt_reg0p001.npz
```

The saved arrays contain the printed timing summary by mode:

```text
mode
wall_time
speedup_percent
forward_time
canon_time
solve_time
backward_time
effective_cores_mean
effective_cores_peak
system_memory_peak_mb
system_memory_peak_delta_mb
```

They also include the result arrays needed for later accuracy summaries:

```text
{mode}_loss
{mode}_solution
{mode}_q_grad
{mode}_h_grad
{mode}_b_grad
{mode}_cpu_mean_percent
{mode}_cpu_peak_percent
{mode}_system_memory_baseline_mb
{mode}_system_memory_mean_mb
{mode}_system_memory_peak_mb
{mode}_system_memory_mean_delta_mb
{mode}_system_memory_peak_delta_mb
```

If the optional `cvxpylayers` comparison runs, its timing and error-summary
scalars are stored in the same `.npz` file with `cvxpylayers_` prefixes, along
with `cvxpylayers_loss`, `cvxpylayers_solution`, and the corresponding
`cvxpylayers_*_grad` arrays. CPU usage fields are process-level samples:
`effective_cores` is computed as `cpu_percent / 100` and, for DiffAPQP modes,
is measured over the perturbed run used for the timing row. The mean effective
core count is the preferred CPU diagnostic; peak effective cores can spike due
to sampling noise, short solver bursts, and process/thread accounting effects.
Memory fields are system-wide used-memory samples in MB, similar to the memory bar in `htop`.
For DiffAPQP modes, the memory interval covers both the base run and the
perturbed run so cache/workspace allocation is included. For `cvxpylayers`, CPU
and memory are both measured over its forward/backward comparison block.
`system_memory_*_delta_mb` subtracts the system memory used at the start of the
corresponding interval.

## cvxpylayers Baseline

The `cvxpylayers` comparison is used as a differentiable-layer baseline, but it
is not swept over the same warm-start/update modes as DiffAPQP. DiffAPQP exposes
explicit warm-start and solver-data update controls for supported QP backends.
By contrast, the public `cvxpylayers` API mainly exposes solver options through
`solver_args`; its current documented warm-start interface is backend-specific
and is not a general replacement for DiffAPQP's warm-start/update path.

In particular, current `cvxpylayers` documentation describes warm starts for the
Moreau backend, while the lower-level `diffcp` interface supports primal-dual
warm starts only for SCS. `cvxpylayers` does not expose a persistent solver
update API analogous to updating problem data inside OSQP, QPALM, or ProxQP.
For this reason, the benchmark reports `cvxpylayers` as a reference solve and
gradient comparison when supported, while the cold/warm/update mode sweep is
reserved for DiffAPQP.

For fairness in batched comparisons, the benchmark passes `--n-cores` to
diffcp-backed `cvxpylayers` through `n_jobs_forward` and `n_jobs_backward`.
These options control diffcp's batch worker count, not operating-system CPU
affinity. Use external tools such as `taskset` and BLAS/OpenMP environment
variables if a strict process-level CPU limit is required.

## Custom CVXPY Solver Interface Benchmark

`custom_cvxpy_benchmark.py` compares the original CVXPY solver path against a
custom CVXPY fork that exposes explicit `warm_start` and `update` controls
through the solver data dictionary.

It measures five settings:

- original CVXPY, no warm start
- original CVXPY, warm start
- custom CVXPY, no warm start and no update
- custom CVXPY, warm start only
- custom CVXPY, warm start and update

For each setting, the script records timing fields such as:

- external wall time around canonicalization plus solve
- CVXPY canonicalization time
- solver setup/update/solve/run time when exposed by the solver
- solver iteration count

The script regenerates a fresh CVXPY problem for each measured sample so cached
solver state does not leak across samples or settings. Warm-start/update modes
still solve a base instance first, then solve the perturbed instance using the
intended cached state for that same sample.

Supported solver choices are:

```text
osqp, scs, qpalm, proxqp
```

Results are printed to the terminal and saved under:

```text
benchmark/results/custom_cvxpy_benchmark/
```
