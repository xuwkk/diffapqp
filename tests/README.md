# Test Notes

This folder contains fast regression tests for DiffAPQP behavior plus packaging
and install-surface checks.

## Test modules at a glance

- [tests/test_utils.py](test_utils.py): canonicalization/validation utilities.
- [tests/test_diffapqp_valuefunclayer.py](test_diffapqp_valuefunclayer.py):
  value-function layer (`ValueFuncLayer`) behavior.
- [tests/test_diffapqp_layer.py](test_diffapqp_layer.py):
  solution-map layer (`Layer`) behavior.
- [tests/test_cvxpy_compat.py](test_cvxpy_compat.py):
  custom-CVXPY fork detection and warnings.
- [tests/test_packaging.py](test_packaging.py):
  public API exports and package version metadata.
- [tests/test_cvxpy_fork_install.py](test_cvxpy_fork_install.py):
  separately installed CVXPY-fork detection smoke test.

Shared builders and finite-difference helpers live in
`tests/diffapqp_test_helpers.py`.

## Utils Tests

`test_utils.py` covers the core utility functions that turn a CVXPY problem
into the APQP/APLP standard form used by DiffAPQP.

The file includes:

- APQP/APLP form validation checks, including rejection of unsupported models
  such as left-hand-side parameterized constraints, parameterized quadratic
  matrices, and discrete variables.
- Low-level extraction tests for `return_standard_form`, including parameter
  block slicing, sign conventions, sparse output, and variable-size bookkeeping.
- End-to-end canonicalization checks for `return_standard_form_in_cvxpy`, which
  compare the original CVXPY problem and the reconstructed standard-form problem
  on objective value.

## Problem Coverage

The current utils tests cover several different problem-shape settings:

- Scalar, vector, and matrix shape bookkeeping:
  `_flattened_size` is checked on scalar `()`, vector `(n,)`, and matrix
  `(m, n)` shapes.
- Unconstrained problems:
  tests cover objective-only models with no equality or inequality constraints.
- Vector decision variables and vector parameters:
  tests include standard QP/APLP-style models with vector `x`, vector `q`, and
  vector right-hand-side parameters.
- Multiple variables and multiple parameter blocks:
  tests verify that models with more than one CVXPY variable and more than one
  named parameter block are packed correctly into one standard-form problem.
- Matrix decision variables:
  tests include `X \in \mathbb{R}^{m \times n}` and check the expected
  column-major flattening used by CVXPY canonicalization.
- Matrix parameters:
  tests cover matrix-shaped objective parameters and matrix-shaped inequality
  right-hand-side parameters, again checking the flattened standard-form view.
- Equality and inequality mixes:
  tests include equality-only, inequality-only, and mixed equality/inequality
  formulations.
- Sparse-output mode:
  tests check that `return_standard_form(..., sparse=True)` returns CSC matrices
  for the system blocks and parameter blocks.

## Value-function layer tests

`test_diffapqp_valuefunclayer.py` keeps the value-function layer
(`ValueFuncLayer`) coverage
intentionally small and focused on the essential layer contract:

- forward output shapes for batched matrix-shaped inputs
- value matching against direct CVXPY solves
- gradient matching against finite differences for a small vector QP
- gradient matching against finite differences for a small matrix QP
- thread-only forward parallelism on platforms that do not use `fork`
- preservation of the Linux `fork` process-pool path

## Solution-map layer tests

`test_diffapqp_layer.py` checks the differentiable solution-map layer
(`Layer`):

- gradient matching against finite directional differences for vector QPs
  using both full and reduced KKT backward paths
- gradient matching against finite directional differences for a matrix QP
- LP reduced-KKT behavior on a piecewise-constant box LP solution
- warm-start/update cache reuse
- output and gradient shapes for matrix variables and parameters
- shared-memory thread-parallel gradients for full and reduced KKT systems
- standalone thread-pool execution without a `__main__` entry-point guard

## Packaging and compatibility tests

`test_cvxpy_compat.py` checks:

- `has_cvxpy_fork()` type contract (`bool`)
- warning behavior when warm-start/update custom hooks are requested without
  the custom CVXPY fork
- no-warning behavior when the fork is present or when using a solver that does
  not rely on the custom update path

`test_packaging.py` checks:

- `diffapqp` public API exports (`SolMapLayer`, `Layer`, `ValueFuncLayer`,
  `__version__`, `has_cvxpy_fork`)
- `Layer` is an exact backward-compatible alias of `SolMapLayer`
- the legacy `lao` namespace resolves to the same public classes
- installed distribution version matches `diffapqp.__version__`

`test_cvxpy_fork_install.py` checks:

- environment-level fork detection when the custom CVXPY fork is installed
  separately
- the test is skipped when stock CVXPY is installed

## Running tests

Run the full suite:

```bash
python -m pytest tests/ -q
```

Run all DiffAPQP-focused tests:

```bash
python -m pytest tests/test_utils.py tests/test_diffapqp_valuefunclayer.py tests/test_diffapqp_layer.py -q
```

Run packaging/compatibility tests only:

```bash
python -m pytest tests/test_packaging.py tests/test_cvxpy_compat.py tests/test_cvxpy_fork_install.py -q
```

Run the utils tests:

```bash
python -m pytest tests/test_utils.py -q
```

Run the value-function layer (`ValueFuncLayer`) tests:

```bash
python -m pytest tests/test_diffapqp_valuefunclayer.py -q
```

Run the solution-map layer (`Layer`) tests:

```bash
python -m pytest tests/test_diffapqp_layer.py -q
```

If you want more detail from pytest, drop `-q`:

```bash
python -m pytest tests/test_utils.py
python -m pytest tests/test_diffapqp_valuefunclayer.py
python -m pytest tests/test_diffapqp_layer.py
python -m pytest tests/test_packaging.py
python -m pytest tests/test_cvxpy_compat.py
python -m pytest tests/test_cvxpy_fork_install.py
```
