# Test Notes

This directory contains fast regression tests for the CVXPY canonicalization utilities and the differentiable APQP layers.

## DiffAPQP Layer Tests

`test_diffapqp_layers.py` covers both `ValueFuncLayer` and `Layer`.

- Shape/API checks ensure vector and matrix CVXPY variables/parameters are returned with the original shapes, with the batch dimension prepended.
- Value-function gradient checks compare `ValueFuncLayer` autograd gradients against central finite differences for small QP and LP problems.
- Solution-map gradient checks compare `Layer` autograd gradients against central finite differences for small QPs using both full KKT with `spsolve` and reduced KKT.
- Matrix QP gradient checks validate the CVXPY/Fortran-order flattening path numerically, not just by tensor shape.
- LP solution-map coverage is intentionally conservative because LP solution maps can be nonsmooth; the test checks stable execution, expected solution, and finite gradients rather than a fragile finite-difference derivative.
- Cache coverage checks that `warm_start=True, update=True` works when the cache is initially empty and remains consistent on a second reused-cache call.

Run the layer tests with:

```bash
python -m pytest tests/test_diffapqp_layers.py -q
```

Run the full suite with:

```bash
python -m pytest tests -q
```
