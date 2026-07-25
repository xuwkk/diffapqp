# DiffAPQP Benchmark

## DiffAPQP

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
