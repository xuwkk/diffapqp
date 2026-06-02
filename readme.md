# Learning-Augmented Optimization

This repository is designed for efficient interaction between learning and optimization, such as decision-focused learning and constraint learning. It is developed based on CVXPY and PyTorch.

 Currently, it has the following submodules:
1. DiffAPQP: differentiable optimization layer for affine-parametric quadratic and linear programs (APQP/APLP).

## DiffAPQP

DiffAPQP is a differentiable optimization layer designed for affine-parametric quadratic and linear programs (APQP/APLP). Similar to [cvxpylayers](https://github.com/cvxpy/cvxpylayers), DiffAPQP allows users to pass native CVXPY problems to the layers without standardization. But, DiffAPQP is designed for more efficient forward and backward passes.

1. DiffAPQP supports all QP solvers in CVXPY. Check the [solver support](https://www.cvxpy.org/tutorial/solvers/index.html#choosing-a-solver).
2. DiffAPQP supports native CVXPY [warm-start](https://www.cvxpy.org/version/1.1/tutorial/advanced/index.html). It also refactors the warm-start and update behavior in CVXPY to reuse solver workspace and update problem data for sample-wise warm-start during training. See Warm-start and Update section.
3. DiffAPQP provides both value function differentiation (when the optimal value is part of the loss) and optimizer map differentiation (when the optimal solution is part of the loss).
4. For optimizer map differentiation, DiffAPQP supports full KKT and reduced KKT adjoint systems.

### Usage

Unlike Cvxpylayers, the varying parameters and all decision variables must be linked with the name when defining the problem. The benefit of this setting is that the output of the layer is a dictionary of primals, which can be called for further usage (e.g., into another layer or into loss function).

#### Set solver arguments

If not specified, the default solver arguments are used as in [utils.py](lapso/utils.py). You can pass your own settin. For example, for OSQP, you can set

```python
solver_args = {
    "eps_abs": 1e-5,
    "eps_rel": 1e-5,
    "max_iter": 10000,
    "adaptive_rho": True,
}
```

You can find the exact name and meaning of the solver arguments in the documentation of the solver.

#### Warm-start and Update

The flexible warm-start and update modes are only available for the following solvers:
- OSQP
- SCS
- QPALM
- PROXQP

We have implemented the flexible warm-start and update modes for the above solvers in the custom CVXPY fork at `https://github.com/xuwkk/cvxpy`.


## Development plan

For DiffAPQP,
1. Add support for differentiation along the dual variables.
2. Add support for mixed-integer settings.
3. Add flexible warm-start and update modes for more solvers.