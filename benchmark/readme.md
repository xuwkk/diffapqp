# LAO Benchmark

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
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 0-31 python benchmark/exp_cvxpylayers.py --save-results
```

The CvxpyLayers results will be saved in the `benchmark/results/cvxpylayers_benchmark` directory and compared to the DiffAPQP solution map and value function map results.

### Value Function Layer Experiments

The Value Function Layer experiments are run by sweeping over the following grid:

```
{
    "problem_type": ["qp", "lp"],
    "solver": ["osqp", "qpalm", "proxqp", "gurobi", "scs", "clarabel"],
    "matrix_format": ["dense", "sparse"],
    "data_mode": ["well_conditioned", "random"],
    # "warm_start": [True, False],
    # "update": [True, False],
}
```

The experiments are run by calling the `benchmark_valuefunc.py` script with the following arguments:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 0-31 python benchmark/exp_valuefunc.py --save-results
```

or with nohup:

```bash
nohup env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 0-31 python benchmark/exp_valuefunc.py --save-results --n-cores 32 > benchmark/results/valuefunc_benchmark/nohup_valuefunc.log 2>&1 &
```

The Value Function Layer results will be saved in the `benchmark/results/valuefunc_benchmark` directory and compared to the DiffAPQP solution map and value function map results.

The non-convergences are summarized as follows:


| Solver   | Problem | Matrix | Data mode        | Stage           | Logged issue               |
| -------- | ------- | ------ | ---------------- | --------------- | -------------------------- |
| OSQP     | LP      | dense  | random           | base solve      | `Status: user_limit`       |
| OSQP     | LP      | sparse | random           | base solve      | `Status: user_limit`       |
| QPALM    | LP      | dense  | well_conditioned | perturbed solve | `Status: infeasible`       |
| QPALM    | LP      | dense  | random           | perturbed solve | `Status: infeasible`       |
| PROXQP   | LP      | dense  | well_conditioned | base solve      | `Status: infeasible`       |
| PROXQP   | LP      | dense  | random           | base solve      | `Status: infeasible`       |
| PROXQP   | LP      | sparse | well_conditioned | base solve      | `Status: infeasible`       |
| PROXQP   | LP      | sparse | random           | base solve      | `Status: infeasible`       |
| CLARABEL | LP      | sparse | well_conditioned | base solve      | `Solver 'CLARABEL' failed` |


### Solution Map Layer Experiments

