# DiffAPQP Benchmark

DiffAPQP has been tested on
- Ubuntu 20.04.6 LTS; two Intel Xeon Gold 6230R processors; 256 GB RAM based on DiffAPQP-v0.1.0
- macOS Tahoe 26.5.2; Apple M1 Pro processor; 32 GB RAM based on DiffAPQP-v0.2.0

## Forward and Backward Parallel Settings

`--n-cores` controls the number of outer workers used by both the forward pass and the solution-map backward pass. Requested worker counts are capped at the number of CPUs reported by the operating system. Linux retains the existing fork-based parallel backward pass. Windows and macOS use shared-memory threads for backward sample parallelism and limit nested BLAS/OpenMP work to one native thread per worker.

### DiffAPQP and CvxpyLayers Parallelism on macOS

For a batch of six samples on a macOS system with at least six available CPUs,
both implementations use six outer workers:

| Implementation | Forward pass | Backward pass |
|---|---|---|
| DiffAPQP with `max_n_cores=6` | 6 threads | 6 threads |
| CvxpyLayers with the default DiffCP worker settings | 6 threads | 6 threads |

The main difference is worker management rather than worker count. DiffAPQP
creates persistent worker pools and reuses them across calls, while DiffCP
creates and closes a thread pool for each forward or backward call. DiffAPQP
uses one `max_n_cores` setting for both passes, whereas DiffCP supports separate
`n_jobs_forward` and `n_jobs_backward` settings.

DiffAPQP limits nested BLAS/OpenMP execution to one native thread per backward
worker. The DiffCP implementation used for these benchmarks applies this limit
to its parallel forward pass but does not explicitly apply the same limit to
its backward thread pool. DiffAPQP also retains a fork-based backward process
pool on Linux while using threads on macOS and Windows; DiffCP uses threads on
all three platforms.

## Dependencies

Use Python 3.11 or later and install the benchmark dependencies from the
repository root:

```bash
python -m pip install -e ".[benchmark]"
python -m pip install finalert matplotlib psutil tqdm
```

The `benchmark` extra installs the CvxpyLayers reference dependency. `psutil`
records CPU and memory usage, `matplotlib` generates figures, `tqdm` reports
progress, and `finalert` provides completion notifications for experiment
sweeps.

Install the
[custom CVXPY fork](https://xuwkk.github.io/diffapqp/installation/#custom-cvxpy-update-support)
for DiffAPQP warm-start/update experiments, together with any optional solver
backends required by the selected experiment. The `nohup` and `taskset`
commands shown below are Linux system utilities rather than Python packages.

## Custom CVXPY Experiments

The custom CVXPY experiments are run by calling the `benchmark_custom_cvxpy.py` script with the following arguments:

```bash
python benchmark/benchmark_custom_cvxpy.py --save-results --solver osqp
```

where `solver` is one of `osqp`, `scs`, `qpalm`, `proxqp`, `gurobi`, or `clarabel`.

The custom CVXPY results will be saved in the `benchmark/results/custom_cvxpy_benchmark` directory.

## CvxpyLayers Experiments

In the paper, the CvxpyLayers experiments are run by sweeping over the following grid:

```
{
    "solver": ["scs", "clarabel"],
    "problem_type": ["qp", "lp"],
    "matrix_format": ["dense", "sparse"],
    "data_mode": ["well_conditioned", "random"],
}
```

The experiments are run by calling the `benchmark_cvxpylayers.py` script with the following arguments:

```bash
mkdir -p benchmark/results/cvxpylayers_benchmark
nohup taskset -c 0-31 python benchmark/exp_cvxpylayers.py --save-results > benchmark/results/cvxpylayers_benchmark/nohup_cvxpylayers.log 2>&1 &
```

The CvxpyLayers results will be saved in the `benchmark/results/cvxpylayers_benchmark` directory and compared to the DiffAPQP solution map and value function map results.

For MacOS, we test the following arguments:
```bash
mkdir -p benchmark/results_macos/cvxpylayers_benchmark
nohup python benchmark/exp_cvxpylayers.py --save-results --results-dir benchmark/results_macos/cvxpylayers_benchmark --samples 6 > benchmark/results_macos/cvxpylayers_benchmark/nohup_cvxpylayers.log 2>&1 &
```

## Value Function Layer Experiments

The Value Function Layer experiments are run by sweeping over the following grid:

```
{
    "problem_type": ["qp", "lp"],
    "solver": ["osqp", "qpalm", "gurobi", "scs", "clarabel"],
    "matrix_format": ["dense", "sparse"],
    "data_mode": ["well_conditioned", "random"],
    # "warm_start": [True, False],
    # "update": [True, False],
}
```

The experiments are run by calling the `benchmark_valuefunc.py` script with the following arguments:

```bash
mkdir -p benchmark/results/valuefunc_benchmark
nohup taskset -c 0-31 python benchmark/exp_valuefunc.py --save-results > benchmark/results/valuefunc_benchmark/nohup_valuefunc.log 2>&1 &
```

The Value Function Layer results will be saved in the `benchmark/results/valuefunc_benchmark` directory and compared to the DiffAPQP solution map and value function map results in the paper

For MacOS, we test the following arguments:
```bash
mkdir -p benchmark/results_macos/valuefunc_benchmark
nohup python benchmark/exp_valuefunc.py --save-results --results-dir benchmark/results_macos/valuefunc_benchmark --samples 6 --n-cores 6 > benchmark/results_macos/valuefunc_benchmark/nohup_valuefunc.log 2>&1 &
```

## Solution Map Layer Experiments

The experiments are run by calling the `benchmark_solutionmap.py` script with the following arguments:

```bash
mkdir -p benchmark/results/solutionmap_benchmark
nohup taskset -c 0-31 python benchmark/exp_solutionmap.py --save-results > benchmark/results/solutionmap_benchmark/nohup_solutionmap.log 2>&1 &
```

The Solution Map Layer results will be saved in the `benchmark/results/solutionmap_benchmark` directory and compared to the DiffAPQP solution map and value function map results.

For MacOS, we test the following arguments:
```bash
mkdir -p benchmark/results_macos/solutionmap_benchmark
nohup python benchmark/exp_solutionmap.py --save-results --results-dir benchmark/results_macos/solutionmap_benchmark --samples 6 --n-cores 6 > benchmark/results_macos/solutionmap_benchmark/nohup_solutionmap.log 2>&1 &
```

This uses 6 shared-memory workers for both the forward and backward passes.

## Plotting Saved Results

The plotting scripts read metrics and gradients directly from the saved `.npz`
files. Select the Linux or macOS result tree with `--results-root`:

```bash
# Linux
python benchmark/plot_solutionmap_comparison.py --results-root benchmark/results
python benchmark/plot_solutionmap_mode_comparison.py --results-root benchmark/results

# macOS
python benchmark/plot_solutionmap_comparison.py --results-root benchmark/results_macos
python benchmark/plot_solutionmap_mode_comparison.py --results-root benchmark/results_macos
```

`plot_solutionmap_comparison.py` derives the `solutionmap_benchmark`,
`valuefunc_benchmark`, and `cvxpylayers_benchmark` directories from the selected
root and computes gradient cosine similarities from their saved arrays.
`plot_solutionmap_mode_comparison.py` uses the corresponding solution-map files
to compare cold-start, warm-start, update-only, and warm-start-plus-update
modes. Figures are saved under
`<results-root>/solutionmap_benchmark/figures` by default.
