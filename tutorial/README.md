# Tutorial Demos (User Runnable)

This folder contains user-friendly scripts that can be run directly, without `pytest`.

## Quick Start Tutorial

Value-function layer tutorial (`ValueFuncLayer`):

From repo root:

```bash
python tutorial/valuefunc_simple.py
```

This script shows:

1. Build a parametric CVXPY QP.
2. Convert it using `lao.utils.return_standard_form_in_cvxpy(...)`.
3. Assign parameter values to both original and standardized problems.
4. Solve both and verify objective equivalence.
5. Inspect the standardized solution vector.

## Solution-Map Tutorial

Solution-map layer tutorial (`SolMapLayer`):

```bash
python tutorial/layer_simple.py
```

This script mirrors the value-function quick start, then compares
solution-map forward/backward behavior against `cvxpylayers` when available.

## Advanced Multi-Case Demo

For a richer set of problem types (multiple variables/parameters, matrix decision
variables, coupled constraints), run:

```bash
python tutorial/problem_types_demo.py
```
