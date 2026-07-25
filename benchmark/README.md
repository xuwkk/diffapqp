# DiffAPQP Benchmark

## DiffAPQP

### Dependencies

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

### Custom CVXPY Experiments

The custom CVXPY experiments are run by calling the `benchmark_custom_cvxpy.py` script with the following arguments:

```bash
python benchmark/exp_custom_cvxpy.py --save-results --solver {solver}
```

where `solver` is one of `osqp`, `scs`, `qpalm`, `proxqp`, `gurobi`, or `clarabel`.

The custom CVXPY results will be saved in the `benchmark/results/custom_cvxpy_benchmark` directory.

### CvxpyLayers Experiments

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
nohup taskset -c 0-31 python benchmark/exp_cvxpylayers.py --save-results > benchmark/results/cvxpylayers_benchmark/nohup_cvxpylayers.log 2>&1 &
```

The CvxpyLayers results will be saved in the `benchmark/results/cvxpylayers_benchmark` directory and compared to the DiffAPQP solution map and value function map results.

### Value Function Layer Experiments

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
nohup taskset -c 0-31 python benchmark/exp_valuefunc.py --save-results > benchmark/results/valuefunc_benchmark/nohup_valuefunc.log 2>&1 &
```

The Value Function Layer results will be saved in the `benchmark/results/valuefunc_benchmark` directory and compared to the DiffAPQP solution map and value function map results in the paper


### Solution Map Layer Experiments

The experiments are run by calling the `benchmark_solutionmap.py` script with the following arguments:

```bash
nohup taskset -c 0-31 python benchmark/exp_solutionmap.py --save-results > benchmark/results/solutionmap_benchmark/nohup_solutionmap.log 2>&1 &
```

The Solution Map Layer results will be saved in the `benchmark/results/solutionmap_benchmark` directory and compared to the DiffAPQP solution map and value function map results.
