# Test Notes

This README currently focuses on three fast regression test files:

- [tests/test_utils.py](/home/wx/my_project/lapso/tests/test_utils.py)
- [tests/test_diffapqp_valuefunclayer.py](/home/wx/my_project/lapso/tests/test_diffapqp_valuefunclayer.py)
- [tests/test_diffapqp_layer.py](/home/wx/my_project/lapso/tests/test_diffapqp_layer.py)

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

## Problem Shape Coverage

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

## ValueFuncLayer Tests

`test_diffapqp_valuefunclayer.py` keeps the `ValueFuncLayer` coverage
intentionally small and focused on the essential layer contract:

- forward output shapes for batched matrix-shaped inputs
- value matching against direct CVXPY solves
- gradient matching against finite differences for a small vector QP
- gradient matching against finite differences for a small matrix QP

## Layer Tests

`test_diffapqp_layer.py` checks the differentiable solution-map layer:

- gradient matching against finite directional differences for vector QPs
  using both full and reduced KKT backward paths
- gradient matching against finite directional differences for a matrix QP
- LP reduced-KKT behavior on a piecewise-constant box LP solution
- warm-start/update cache reuse
- output and gradient shapes for matrix variables and parameters

The shared builders and finite-difference helpers live in
`tests/diffapqp_test_helpers.py`. Structural model validation remains covered
by the utils tests.

Run the utils tests with:

```bash
python -m pytest tests/test_utils.py -q
```

Run the `ValueFuncLayer` tests with:

```bash
python -m pytest tests/test_diffapqp_valuefunclayer.py -q
```

Run the `Layer` tests with:

```bash
python -m pytest tests/test_diffapqp_layer.py -q
```

Run all DiffAPQP-focused tests with:

```bash
python -m pytest tests/test_utils.py tests/test_diffapqp_valuefunclayer.py tests/test_diffapqp_layer.py -q
```

If you want more detail from pytest, drop `-q`:

```bash
python -m pytest tests/test_utils.py
python -m pytest tests/test_diffapqp_valuefunclayer.py
python -m pytest tests/test_diffapqp_layer.py
```
